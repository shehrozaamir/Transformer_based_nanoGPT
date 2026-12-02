import csv
import os
import random
import re
import time
import torch
import torch.nn as nn
from torch.nn import functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "gpt_qa.pt")
DATA_PATH = os.path.join(BASE_DIR, "S08_question_answer_pairs.txt")

device = "cuda" if torch.cuda.is_available() else "cpu"


def tokenize(text):
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|\n|[^\w\s]", text)


def detokenize(tokens):
    out = []
    for t in tokens:
        if t in ("<pad>", "<unk>"):
            continue
        if t == "\n":
            out.append("\n")
        elif (
            not out
            or out[-1] in ("\n", "(", "[", '"', "'")
            or t in (".", ",", "!", "?", ";", ":", "%", ")", "]")
        ):
            out.append(t)
        else:
            out.append(" " + t)
    return "".join(out)


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, num_heads, head_size, block_size, dropout):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedFoward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
        self.ffwd = FeedFoward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        stop_id,
        temperature=0.45,
        top_k=10,
        banned_ids=(),
    ):
        tokens_generated = 0
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits = self(idx_cond)[:, -1, :] / max(temperature, 1e-5)
            for bid in banned_ids:
                if bid is not None:
                    logits[:, bid] = float("-inf")
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            tokens_generated += 1
            if stop_id is not None and idx_next.item() == stop_id:
                break
        return idx, tokens_generated


app = FastAPI(
    title="TransformerGPT — Neural Q&A Studio",
    description="Decoder-Only Multi-Head Self-Attention Word-Level GPT trained on Question-Answer pairs.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

artifacts = None
cached_examples = None


def load_artifacts():
    global artifacts
    if artifacts is not None:
        return artifacts
    if not os.path.exists(CHECKPOINT_PATH):
        raise RuntimeError(
            "Checkpoint gpt_qa.pt not found. Run 'python gpt.py' first to train and save the model."
        )
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    stoi = ckpt["stoi"]
    itos = ckpt["itos"]
    cfg = ckpt.get(
        "config",
        {
            "tokenizer": "char",
            "vocab_size": len(stoi),
            "block_size": 96,
            "n_embd": 128,
            "n_head": 4,
            "n_layer": 4,
            "dropout": 0.1,
            "pad_id": stoi.get("<pad>", 0),
            "unk_id": stoi.get("<unk>", 1),
            "stop_id": stoi.get("\n"),
        },
    )
    lower_stoi = {}
    for tok, idx in stoi.items():
        lower_stoi.setdefault(tok.lower(), idx)

    model = GPTLanguageModel(
        vocab_size=cfg["vocab_size"],
        block_size=cfg["block_size"],
        n_embd=cfg["n_embd"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    artifacts = {
        "model": model,
        "stoi": stoi,
        "itos": itos,
        "lower_stoi": lower_stoi,
        "config": cfg,
        "total_params": total_params,
    }
    return artifacts


def load_examples():
    global cached_examples
    if cached_examples is not None:
        return cached_examples
    seen = set()
    items = []
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                q = (row.get("Question") or "").strip()
                a = (row.get("Answer") or "").strip()
                topic = (row.get("ArticleTitle") or "").replace("_", " ").strip()
                if q and a and a.upper() != "NULL" and q not in seen:
                    seen.add(q)
                    items.append({"question": q, "topic": topic})
    cached_examples = items
    return cached_examples


@app.on_event("startup")
def on_startup():
    load_examples()
    try:
        load_artifacts()
    except Exception as exc:
        print(f"[!] Startup notice: {exc}")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    max_new_tokens: int = Field(default=40, ge=5, le=90)
    temperature: float = Field(default=0.45, ge=0.1, le=1.5)
    top_k: int = Field(default=10, ge=0, le=80)


@app.get("/api/health")
def health():
    try:
        art = load_artifacts()
        cfg = art["config"]
        tok_mode = cfg.get("tokenizer", "char")
        return {
            "status": "online",
            "model_ready": True,
            "device": device,
            "tokenizer": tok_mode,
            "vocab_size": cfg["vocab_size"],
            "block_size": cfg["block_size"],
            "n_embd": cfg["n_embd"],
            "n_head": cfg["n_head"],
            "n_layer": cfg["n_layer"],
            "total_params": art["total_params"],
            "dataset_questions": len(load_examples()),
            "architecture": f"Decoder-Only {tok_mode.title()}-Level Transformer",
        }
    except Exception as exc:
        return {
            "status": "waiting_for_checkpoint",
            "model_ready": False,
            "device": device,
            "dataset_questions": len(load_examples()),
            "message": str(exc),
        }


@app.get("/api/examples")
def get_examples(count: int = 6):
    items = load_examples()
    if not items:
        return {"examples": []}
    k = min(max(count, 1), len(items), 12)
    return {"examples": random.sample(items, k)}


@app.post("/api/ask")
def ask_question(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        art = load_artifacts()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    model = art["model"]
    stoi = art["stoi"]
    itos = art["itos"]
    lower_stoi = art["lower_stoi"]
    cfg = art["config"]
    tok_mode = cfg.get("tokenizer", "char")
    pad_id = cfg.get("pad_id", 0)
    unk_id = cfg.get("unk_id")
    stop_id = cfg.get("stop_id", stoi.get("\n"))
    block_size = cfg["block_size"]

    prompt = f"Question: {question}\nAnswer:"
    if tok_mode == "word":
        prompt_ids = [
            stoi.get(t, lower_stoi.get(t.lower(), unk_id)) for t in tokenize(prompt)
        ]
    else:
        prompt_ids = [stoi[c] for c in prompt if c in stoi]

    if not prompt_ids:
        raise HTTPException(
            status_code=400,
            detail="Question contains no tokens supported by the model vocabulary.",
        )

    prompt_slice = prompt_ids[-block_size:]
    context = torch.tensor([prompt_slice], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    generated, tokens_generated = model.generate(
        context,
        max_new_tokens=req.max_new_tokens,
        stop_id=stop_id,
        temperature=req.temperature,
        top_k=req.top_k,
        banned_ids=(pad_id, unk_id),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    answer_ids = generated[0].tolist()[len(prompt_slice) :]
    if tok_mode == "word":
        answer = detokenize([itos[i] for i in answer_ids]).strip()
    else:
        answer = "".join(itos[i] for i in answer_ids if i != pad_id).strip()

    tok_per_sec = (tokens_generated / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

    return {
        "status": "success",
        "question": question,
        "answer": answer or "(no output generated)",
        "tokens_generated": tokens_generated,
        "elapsed_ms": round(elapsed_ms, 1),
        "tokens_per_sec": round(tok_per_sec, 1),
        "temperature": req.temperature,
        "top_k": req.top_k,
    }


os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return HTMLResponse("<h1>TransformerGPT Studio is running! Static UI not found.</h1>")
