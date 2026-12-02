# TransformerGPT — Neural Q&A Studio

A **Decoder-Only Multi-Head Self-Attention Transformer** built from scratch in **PyTorch**, trained with **Masked Question-Answer Loss** on `S08_question_answer_pairs.txt`, and deployed with **FastAPI** + an interactive **Neural Q&A Studio** web interface.

---

## Key Features

- **Pure PyTorch Transformer Architecture**: Implemented from scratch with `Head` (causal masked self-attention), `MultiHeadAttention`, `FeedFoward`, `Block` (Pre-LayerNorm + residual connections), and `GPTLanguageModel`.
- **Word-Level Tokenization**: Uses regex-based word/punctuation tokenization (`3,504` token vocabulary with `<pad>` and `<unk>` plus lowercase fallback lookup) so the model outputs clean English words instead of broken character sequences.
- **Masked Q&A Training (`ignore_index=-100`)**: Prompts (`Question: ...\nAnswer:`) and right-side padding are masked with `-100` in the target tensor so cross-entropy loss focuses strictly on predicting the answer tokens.
- **CPU-Optimized Configuration**: Tuned to run smoothly on standard CPUs (`~1.70M` parameters, `block_size=96`, `batch_size=32`).
- **FastAPI Backend**: Exposes `/api/ask`, `/api/examples`, `/api/health`, and interactive Swagger documentation at `/docs`.
- **Quantum Dark Studio UI**: Glassmorphic frontend featuring shuffled dataset quick-prompts, Temperature & Top-K sampling sliders, live latency/throughput telemetry, typewriter response streaming, Copy & Read Aloud actions, and a live architecture pipeline view.

---

## Project Structure

```text
GPT/
├── app.py                         # FastAPI inference server & static file host
├── gpt.py                         # Training script (word-level Transformer + checkpoint export)
├── gpt_qa.pt                      # Saved PyTorch checkpoint (weights, vocab, model config)
├── S08_question_answer_pairs.txt  # Tab-separated Question-Answer dataset
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── static/
    ├── index.html                 # Neural Q&A Studio layout
    ├── style.css                  # Quantum Dark glassmorphism styling
    ├── script.js                  # API integration, typewriter stream & telemetry
    └── favicon.svg                # Custom neural graph icon
```

---

## Model & Training Specs

| Component | Value |
| :--- | :--- |
| Architecture | Decoder-Only Word-Level Transformer |
| Parameters | `1,704,624` (`~1.70M`) |
| Layers (`n_layer`) | `4` |
| Attention Heads (`n_head`) | `4` (`32` dim per head) |
| Embedding Dim (`n_embd`) | `128` |
| Context Window (`block_size`) | `96` tokens |
| Vocabulary Size (`vocab_size`) | `3,504` tokens (`<pad>`, `<unk>`, words & punctuation) |
| Optimizer / LR | `AdamW` (`5e-4`), `dropout = 0.1` |
| Training Iterations | `600` steps (`batch_size = 32`) |
| Dataset | `1,475` valid non-`NULL` Q&A pairs (`918` unique questions) |

---

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run the FastAPI Server
A trained checkpoint (`gpt_qa.pt`) is already included, so you can launch the web app directly:
```powershell
uvicorn app:app --reload
```

Open in your browser:
- **Studio UI:** `http://127.0.0.1:8000`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`

### 3. (Optional) Re-Train the Model
To re-train from scratch on CPU and regenerate `gpt_qa.pt` (also starts an interactive terminal Q&A prompt after training):
```powershell
python gpt.py
```

---

## API Reference

### `GET /api/health`
Returns model readiness, device, parameter count, and Transformer configuration.

### `GET /api/examples?count=6`
Returns random sample questions and topic labels from `S08_question_answer_pairs.txt`.

### `POST /api/ask`
Generates an answer for a given question using Temperature and Top-K sampling.

**Request Body:**
```json
{
  "question": "Was Abraham Lincoln the sixteenth President of the United States?",
  "max_new_tokens": 40,
  "temperature": 0.45,
  "top_k": 10
}
```

**Sample Response:**
```json
{
  "status": "success",
  "question": "Was Abraham Lincoln the sixteenth President of the United States?",
  "answer": "Yes.",
  "tokens_generated": 3,
  "elapsed_ms": 36.1,
  "tokens_per_sec": 83.2,
  "temperature": 0.45,
  "top_k": 10
}
```

---

## Notes & Scope

- This model is trained from scratch exclusively on `S08_question_answer_pairs.txt` (~1,475 Q&A pairs) without external pre-training.
- It performs best on topics present in the dataset (use the **Dataset Quick Questions** chips in the UI to explore) and will generate best-guess responses for unseen out-of-domain questions.
