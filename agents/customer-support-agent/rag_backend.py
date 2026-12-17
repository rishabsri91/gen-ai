"""
RAG Knowledge Base Backend
===========================
Self-contained FastAPI service that embeds PDF documents into a persistent
ChromaDB vector store and answers natural-language questions via RAG.

Runs on port 8001 alongside orders_backend.py (port 8000).
Used by the support-agent.py `answer_query` tool.

Set ELEMENT_API_KEY in a .env file next to this script, then run:
    uvicorn rag_backend:app --reload --port 8001
"""

import os
import ssl
from typing import List

import httpx
import PyPDF2
import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import AzureOpenAI
from pydantic import BaseModel

# ─── CONFIG ───────────────────────────────────────────────────────────────────

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "..", "..", "ca-bundle.crt")

load_dotenv(os.path.join(SCRIPT_DIR, ".env"))

GATEWAY_URL           = "https://<your-llm-gateway-endpoint>"
EMBEDDING_DEPLOYMENT  = "text-embedding-3-small"
GENERATION_DEPLOYMENT = "gpt-4o-mini@2024-07-18"
API_VERSION           = "2024-10-21"

# ChromaDB persists to this folder — survives restarts
CHROMA_DB_PATH  = os.path.join(SCRIPT_DIR, "chroma_support_kb")
COLLECTION_NAME = "support_docs"
TOP_K           = 3

ELEMENT_API_KEY = os.getenv("ELEMENT_API_KEY", "")  # set in .env next to this script
if not ELEMENT_API_KEY:
    raise RuntimeError(
        "ELEMENT_API_KEY is not set. Add ELEMENT_API_KEY=<your key> to a .env "
        f"file in {SCRIPT_DIR}."
    )

# ─── CLIENTS ──────────────────────────────────────────────────────────────────

_ssl_ctx = ssl.create_default_context()
_ssl_ctx.load_verify_locations(WMT_CA_PATH)

_http = httpx.Client(
    verify=_ssl_ctx,
    headers={"X-Api-Key": ELEMENT_API_KEY, "Content-Type": "application/json"},
)

embedding_client = AzureOpenAI(
    api_key="<ignored>",
    http_client=_http,
    azure_endpoint=GATEWAY_URL,
    azure_deployment=EMBEDDING_DEPLOYMENT,
    api_version=API_VERSION,
)

generation_client = AzureOpenAI(
    api_key="<ignored>",
    http_client=_http,
    azure_endpoint=GATEWAY_URL,
    azure_deployment=GENERATION_DEPLOYMENT,
    api_version=API_VERSION,
)

# ─── CHROMADB — persistent across restarts ────────────────────────────────────

chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)

# ─── PYDANTIC MODELS ──────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str
    content: str

class ChatPayload(BaseModel):
    messages: List[Message]

# ─── EMBED HELPER ─────────────────────────────────────────────────────────────

def embed(text: str) -> list[float]:
    """Generate an embedding vector for the given text."""
    return (
        embedding_client.embeddings.create(input=text, model=EMBEDDING_DEPLOYMENT)
        .data[0]
        .embedding
    )

# ─── FASTAPI APP ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG Knowledge Base API",
    description=(
        "Embeds PDF documents into a persistent ChromaDB store and answers "
        "questions via Retrieval-Augmented Generation. "
        "Companion service to orders_backend.py."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── ENDPOINTS ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Health check — returns how many document chunks are currently indexed."""
    return {
        "status": "ok",
        "message": "RAG Knowledge Base API is running",
        "indexed_chunks": collection.count(),
    }


@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    """
    Upload one or more PDF files to the knowledge base.

    Each page is extracted with PyPDF2, embedded, and upserted into ChromaDB.
    Re-uploading the same file overwrites its existing pages — no duplicates.
    The database persists on disk; documents survive server restarts.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    processed = []
    upload_dir = os.path.join(SCRIPT_DIR, "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    try:
        for file in files:
            if not file.filename:
                continue

            # Save temporarily so PyPDF2 can open it
            tmp_path = os.path.join(upload_dir, file.filename)
            with open(tmp_path, "wb") as f:
                f.write(await file.read())

            pages_indexed = 0
            with open(tmp_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page_num, page in enumerate(reader.pages, start=1):
                    text = page.extract_text()
                    if not text or not text.strip():
                        continue

                    # Deterministic ID → upsert overwrites on re-upload
                    doc_id = f"{file.filename}__page_{page_num}"

                    collection.upsert(
                        ids=[doc_id],
                        embeddings=[embed(text.strip())],
                        documents=[text.strip()],
                        metadatas=[{
                            "file_name": file.filename,
                            "page_number": page_num,
                        }],
                    )
                    pages_indexed += 1

            processed.append({
                "filename": file.filename,
                "pages_indexed": pages_indexed,
            })

        return {
            "message": f"{len(processed)} file(s) uploaded and indexed successfully.",
            "files": processed,
            "total_chunks_in_db": collection.count(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload error: {str(e)}")

    finally:
        # Remove temp files
        for item in processed:
            tmp = os.path.join(upload_dir, item["filename"])
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass


@app.post("/chat")
async def chat(payload: ChatPayload):
    """
    Answer a question using the indexed knowledge base.

    Accepts the same payload format as RAG-Chatbot/main.py so support-agent.py
    requires no changes:
        POST /chat  {"messages": [{"role": "user", "content": "..."}]}
        → {"data": "<answer with source citations>"}
    """
    if not payload.messages:
        raise HTTPException(status_code=400, detail="No messages provided.")

    user_message = next(
        (m for m in reversed(payload.messages) if m.role == "user"), None
    )
    if not user_message:
        raise HTTPException(status_code=400, detail="No user message found.")

    # Guard: empty knowledge base
    if collection.count() == 0:
        return {
            "data": (
                "The knowledge base is empty. "
                "Please upload PDF documents via POST /upload first."
            )
        }

    # Retrieve the most relevant chunks
    results = collection.query(
        query_embeddings=[embed(user_message.content)],
        n_results=min(TOP_K, collection.count()),
    )

    docs      = results["documents"][0]
    metadatas = results["metadatas"][0]

    context = "\n\n".join(docs)

    # Build conversation history string for the prompt
    history_text = "\n".join(
        f"{m.role.capitalize()}: {m.content}"
        for m in payload.messages[:-1]
    )

    system_prompt = (
        "You are an AI assistant for Walmart customer support. "
        "Answer questions using only the context provided. "
        "If the answer is not in the context, say \"I don't know\"."
    )

    user_prompt = f"""Use the following pieces of information enclosed in <context> tags to provide an answer to the question enclosed in <question> tags.
<history>
{history_text}
</history>
<context>
{context}
</context>
<question>
{user_message.content}
</question>

If the answer cannot be found in the context, respond with "I don't know"."""

    response = generation_client.chat.completions.create(
        model=GENERATION_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    )

    answer = response.choices[0].message.content

    # Append source citations
    sources = "\n".join(
        f"- Page {m.get('page_number', '?')} — {m.get('file_name', 'unknown')}"
        for m in metadatas
    )
    answer += f"\n\nSources:\n{sources}"

    return {"data": answer}
