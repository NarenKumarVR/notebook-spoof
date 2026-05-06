# 📓 Notebook RAG

A lightweight, fully local RAG (Retrieval-Augmented Generation) app — inspired by Google NotebookLM.  
Upload a PDF, ask questions, get answers grounded in your document. **No API keys. No cloud. Free.**

---

## How it works

```
PDF → extract text → split into chunks → embed (sentence-transformers)
                                                │
                                           FAISS index

Question → embed → find top-K similar chunks → send to Ollama LLM → answer
```

---

## Stack

| Layer | Library |
|---|---|
| PDF parsing | PyMuPDF |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector search | FAISS (in-memory) |
| LLM | Ollama (local — `llama3.2` by default) |
| UI | Streamlit |

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

---

## Quickstart

```bash
# 1. Clone the repo
git clone <repo-url>
cd notebook-spoof

# 2. Install dependencies + pull the LLM model
make setup

# 3. Start Ollama (in a separate terminal)
ollama serve

# 4. Install deps & launch the app
make backend
```

App opens at **http://localhost:8501**

---

## Usage

1. **Upload a PDF** using the sidebar
2. Click **Process PDF** — the doc is chunked and indexed
3. **Ask questions** in the chat input
4. The answer is generated from your document only
5. Expand **Source chunks** under any answer to see exactly what the LLM used

---

## Configuration (sidebar)

| Setting | Default | Description |
|---|---|---|
| Ollama model | `llama3.2` | Any model pulled via `ollama pull <model>` |
| Retrieved chunks | `5` | How many chunks are passed to the LLM per question |

---

## Project structure

```
notebook-spoof/
├── app.py                  # Streamlit UI
├── requirements.txt
├── Makefile
└── rag/
    ├── pdf_loader.py       # PDF extraction + chunking
    ├── embedder.py         # sentence-transformers wrapper
    ├── vector_store.py     # FAISS index
    └── qa_chain.py         # Ollama prompt + answer
```

---

## Switching LLM

The LLM is only used in `rag/qa_chain.py`. To use a different Ollama model:

```bash
ollama pull mistral
```

Then set **Ollama model** to `mistral` in the sidebar — no code changes needed.

To swap to a different provider (Groq, Gemini, etc.) edit `rag/qa_chain.py`.

---

## Make targets

| Command | Description |
|---|---|
| `make backend` | Create venv, install missing deps, launch app |
| `make setup` | Full setup: venv + deps + pull Ollama model (does **not** launch app) |
| `make pull-model` | Pull Ollama model only |
| `make clean` | Remove `.venv` and cache files |

---

## Troubleshooting

| Error | Fix |
|---|---|
| `Could not connect to Ollama` | Run `ollama serve` in a separate terminal |
| `Model 'llama3.2' not found` | Run `ollama pull llama3.2` |
| `No text extracted from PDF` | PDF may be image-based (scanned) — OCR not supported yet |
| Proxy install error | Unset proxy: `unset http_proxy https_proxy` then `make backend` |

---

## License

MIT
