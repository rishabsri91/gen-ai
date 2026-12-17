"""
FastAPI backend for the shopping bot. Stateless per the RAG-Chatbot template
pattern (../RAG-Chatbot/main.py) — the client sends the full message history
each turn, and we use everything but the last (user) message as conversation
context for generate_grounded(), enabling follow-ups like "show me cheaper
ones" or "in red instead".
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import catalog
import retrieval
import store
from models import ChatPayload, ChatResponse, Product

app = FastAPI(
    title="Shopping Bot API",
    description="Chatbot over the Walmart shopping catalog — richer product-card "
                "embeddings, query expansion/decomposition, attribute filters, "
                "hybrid BM25+dense search (RRF), grounded generation with dedup.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    store.build_once()


@app.get("/")
async def root():
    return {"status": "ok", "message": "Shopping Bot API is running",
             "catalog_size": len(catalog.catalog)}


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatPayload):
    if not payload.messages:
        raise HTTPException(status_code=400, detail="No messages provided")

    user_message = next((m for m in reversed(payload.messages) if m.role == "user"), None)
    if not user_message:
        raise HTTPException(status_code=400, detail="No user message found in the payload")

    # rewrite_query() (inside retrieval.answer) filters this down to user-only
    # turns itself — prior assistant answers carry SKU/price lines that could
    # otherwise leak into the rewrite as constraints the shopper never stated.
    history = [{"role": m.role, "content": m.content} for m in payload.messages[:-1]]

    try:
        text, sku_ids, variants, rewritten_query = retrieval.answer(
            user_message.content, history=history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {e}")

    products = []
    for sku in sku_ids:
        p = catalog.catalog_by_sku.get(sku, {})
        attrs = p.get("attributes", {})
        products.append(Product(
            sku_id=sku,
            title=p.get("title", "?"),
            subcategory=p.get("subcategory", ""),
            price=float(p.get("price", 0)),
            attrs=", ".join(f"{k}={v}" for k, v in attrs.items()),
            variants=variants.get(sku, []) or None,
        ))

    rewritten = rewritten_query if rewritten_query != user_message.content else None
    return ChatResponse(answer=text, products=products, rewritten_query=rewritten)
