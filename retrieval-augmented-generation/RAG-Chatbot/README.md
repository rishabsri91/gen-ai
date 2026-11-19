# RAG Chatbot — ChromaDB

Full-stack RAG application using **ChromaDB** as the vector store.

> **Works on Mac and Windows** — no Docker required.

## Architecture

```
Streamlit frontend (streamlit.py)
        │  HTTP
FastAPI backend (main.py)
        │
ChromaStore (store.py)        ← chromadb.PersistentClient (local ./chroma_db/)
        │
Azure OpenAI (ai.py)          ← embeddings + generation via Element Gateway
```

## Setup

### 1. Install dependencies

```bash
cd retrieval-augmented-generation/RAG-Chatbot
pip3 install -r requirements.txt
```

### 2. Add your API key to `.env`

```
AZURE_OPENAI_API_KEY=your_api_key_here
```

All other values are pre-configured.

### 3. Run

```bash
uvicorn main:app --reload          # Terminal 1 — backend  (port 8000)
streamlit run streamlit.py         # Terminal 2 — frontend (port 8501)
```

