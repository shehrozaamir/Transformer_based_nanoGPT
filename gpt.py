import csv
import random
import re
import torch
import torch.nn as nn
from torch.nn import functional as F

batch_size = 32
block_size = 96
max_iters = 600
eval_interval = 100
learning_rate = 5e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 10
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.1

torch.manual_seed(1337)

def tokenize(text):
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|\n|[^\w\s]", text)

def detokenize(tokens):
    out = []
    for t in tokens:
        if t in ('<pad>', '<unk>'):
            continue
        if t == '\n':
            out.append('\n')
        elif not out or out[-1] in ('\n', '(', '[', '"', "'") or t in ('.', ',', '!', '?', ';', ':', '%', ')', ']'):
            out.append(t)
        else:
            out.append(' ' + t)
    return ''.join(out)

pairs = []
with open('S08_question_answer_pairs.txt', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        q = (row.get('Question') or '').strip()
        a = (row.get('Answer') or '').strip()
        if q and a and a.upper() != 'NULL':
            pairs.append((f"Question: {q}\nAnswer:", f" {a}\n"))

all_tokens = []
for p, a in pairs:
    all_tokens.extend(tokenize(p))
    all_tokens.extend(tokenize(a))

vocab = ['<pad>', '<unk>'] + sorted(list(set(all_tokens)))
vocab_size = len(vocab)
stoi = {tok: i for i, tok in enumerate(vocab)}
itos = {i: tok for i, tok in enumerate(vocab)}
lower_stoi = {}
for tok, i in stoi.items():
    lower_stoi.setdefault(tok.lower(), i)

pad_id = stoi['<pad>']
unk_id = stoi['<unk>']
stop_id = stoi['\n']

def encode(s):
    return [stoi.get(t, lower_stoi.get(t.lower(), unk_id)) for t in tokenize(s)]

def decode(ids):
    return detokenize([itos[i] for i in ids])

encoded_pairs = []
for prompt, answer in pairs:
    p_ids = encode(prompt)
    a_ids = encode(answer)
    if len(p_ids) < block_size - 1 and len(a_ids) > 0:
        full_ids = (p_ids + a_ids)[:block_size + 1]
        encoded_pairs.append((full_ids, len(p_ids)))

random.Random(1337).shuffle(encoded_pairs)
n = int(0.9 * len(encoded_pairs))
train_data = encoded_pairs[:n]
val_data = encoded_pairs[n:]

def get_batch(split):
    dataset = train_data if split == 'train' else val_data
    ix = torch.randint(len(dataset), (batch_size,))
    max_len = max(len(dataset[i][0]) for i in ix) - 1
    x = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    y = torch.full((batch_size, max_len), -100, dtype=torch.long)
    for b, idx in enumerate(ix):
        full_ids, prompt_len = dataset[idx]
        seq_len = len(full_ids) - 1
        x[b, :seq_len] = torch.tensor(full_ids[:-1], dtype=torch.long)
        targets = torch.tensor(full_ids[1:], dtype=torch.long)
        targets[:prompt_len - 1] = -100
        y[b, :seq_len] = targets
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):

    def __init__(self, n_embd):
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

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets, ignore_index=-100)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if idx_next.item() == stop_id:
                break
        self.train()
        return idx

def answer_question(question, max_new_tokens=40):
    prompt = f"Question: {question.strip()}\nAnswer:"
    prompt_ids = encode(prompt)
    if not prompt_ids:
        return ""
    context = torch.tensor([prompt_ids[-block_size:]], dtype=torch.long, device=device)
    generated = m.generate(context, max_new_tokens=max_new_tokens)[0].tolist()
    return decode(generated[len(prompt_ids[-block_size:]):]).strip()

model = GPTLanguageModel()
m = model.to(device)
print(sum(p.numel() for p in m.parameters()) / 1e6, 'M parameters')

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

torch.save({
    'model': m.state_dict(),
    'stoi': stoi,
    'itos': itos,
    'config': {
        'tokenizer': 'word',
        'vocab_size': vocab_size,
        'block_size': block_size,
        'n_embd': n_embd,
        'n_head': n_head,
        'n_layer': n_layer,
        'dropout': dropout,
        'pad_id': pad_id,
        'unk_id': unk_id,
        'stop_id': stop_id,
    },
}, 'gpt_qa.pt')

sample_q = "Was Abraham Lincoln the sixteenth President of the United States?"
print("Q:", sample_q)
print("A:", answer_question(sample_q))

while True:
    try:
        user_q = input("\nQuestion (or 'exit'): ").strip()
    except EOFError:
        break
    if not user_q or user_q.lower() == 'exit':
        break
    print("Answer:", answer_question(user_q))




    
