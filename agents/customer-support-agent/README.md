# Customer Support Agent

A LangChain-powered customer service agent that combines **tool calling** with **Retrieval-Augmented Generation (RAG)** to handle both order actions and policy questions.

---

## What it does

The agent acts as a Walmart customer service assistant. It decides which tool to use based on the customer's question:

| Customer asks… | Tool used |
|---|---|
| "What is the refund policy?" | `answer_query` → RAG knowledge base |
| "What's the status of order 123?" | `get_order_details` → Orders API |
| "Cancel order 456" | `cancel_order` → Orders API |
| "Issue a refund for order 789" | `issue_refund_order` → Orders API |
| "I forgot my password" | `answer_query` → RAG knowledge base |

---

## Architecture

```
User
 │
 ▼
support-agent.py  (LangChain + LangGraph ReAct Agent)
 │
 ├──► orders_backend.py   (port 8000)  — get / cancel / refund orders
 │
 └──► rag_backend.py      (port 8001)  — search knowledge base (ChromaDB + RAG)
```

---

## Files

| File | Description |
|---|---|
| `support-agent.py` | Main agent (CLI) — LangGraph ReAct + Azure OpenAI + 4 tools |
| `app.py` | Same agent, Streamlit chat UI instead of the CLI loop |
| `orders_backend.py` | Mock Orders REST API (FastAPI, port 8000) |
| `rag_backend.py` | RAG Knowledge Base API (FastAPI, port 8001) — self-contained, persistent ChromaDB |
| `requirements.txt` | Python dependencies |
| `chroma_support_kb/` | Auto-created on first upload — ChromaDB persistent store (survives restarts) |

---

## Prerequisites

- Python 3.10+ — works on **macOS, Linux, and Windows**
- Element LLM Gateway API key (from PassPass)
- `ca-bundle.crt` present two levels up (`../../ca-bundle.crt` relative to this folder)

> **Why ChromaDB?** The RAG backend uses ChromaDB for the vector store because it runs natively on all platforms including Windows. Milvus Lite (used elsewhere in this repo) is not supported on Windows.

### Install dependencies

```bash
cd agents/customer-support-agent

# Walmart internal PyPI mirror
pip install -r requirements.txt

# Or public PyPI
pip3 install -r requirements.txt
```

---

## Setup

### 1. Set your API key

Both `rag_backend.py` and `support-agent.py` read the key from a `.env` file in this folder. Create `agents/customer-support-agent/.env`:

```
ELEMENT_API_KEY=your_key_here
```

Both scripts call `load_dotenv()` on startup and will raise a clear error if `ELEMENT_API_KEY` is missing.

---

## Running

You need **three terminals** running simultaneously.

### Terminal 1 — Orders API (port 8000)

```bash
cd agents/customer-support-agent
uvicorn orders_backend:app --reload --port 8000
```

### Terminal 2 — RAG Knowledge Base API (port 8001)

```bash
cd agents/customer-support-agent
uvicorn rag_backend:app --reload --port 8001
```

The RAG database persists in `chroma_support_kb/` — documents you upload survive restarts.

### Terminal 3 — Agent

CLI:

```bash
cd agents/customer-support-agent
python3 support-agent.py
```

Type your questions at the `User:` prompt. Type `exit` to quit.

Or Streamlit chat UI (same agent/tools, browser-based):

```bash
cd agents/customer-support-agent
streamlit run app.py
```

---

## Uploading documents to the knowledge base

Before the agent can answer policy questions, upload your PDFs to the RAG backend:

```bash
curl -X POST http://localhost:8001/upload \
  -F "files=@/path/to/your/document.pdf"
```

Or upload multiple files at once:

```bash
curl -X POST http://localhost:8001/upload \
  -F "files=@policy1.pdf" \
  -F "files=@policy2.pdf"
```

You can also check how many chunks are indexed:

```bash
curl http://localhost:8001/
```

> The `retrieval-augmented-generation/data/pdf-docs/` folder contains 10 ready-to-use customer support PDFs covering returns, payments, products, store operations, and account management.

---

## Example Conversation

```
User: What is the return policy?
→ [answer_query] searches knowledge base → returns policy details

User: What's the status of order 99?
→ [get_order_details] calls orders API → returns order info

User: Cancel order 99
→ [cancel_order] cancels the order → asks if refund is needed

User: I can't log in to my account
→ [answer_query] searches knowledge base → returns account help
```

---

## Exercises

- Modify the system prompt to change the agent's tone or restrict its scope
- Add a new tool (e.g. `track_shipment`, `update_address`)
- Test edge cases — what happens with ambiguous or off-topic questions?
- Upload different PDFs and observe how answers change
- Add error handling for when both services are down simultaneously
- Replace the mock orders backend with a real database
