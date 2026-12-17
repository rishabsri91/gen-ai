"""
Vector store (Chroma, replaces the notebook's Milvus collection) + BM25 index.

Milvus (advanced_rag_shopping.ipynb, cell 9eee3c0e) stored dense AND sparse
vectors together and fused them server-side via hybrid_search(). Chroma has
no sparse-vector index, so this module keeps the dense side in Chroma and
keeps BM25 sparse vectors in-process (see bm25.py) — retrieval.py fuses the
two ranked lists itself with RRF, which is what Milvus's RRFRanker was doing
under the hood anyway (rank-based fusion, not raw-score blending).

Chroma quirks vs. Milvus, handled below:
  - `where` filters need explicit operators ($eq/$lte) and must combine
    multiple conditions under "$and" — a bare multi-key dict is rejected.
  - Metadata values must be scalar (str/int/float/bool), never None — missing
    color/size are stored as "" exactly like the Milvus schema did.
  - query() distance is COSINE DISTANCE (lower = closer), the opposite sense
    of Milvus's COSINE metric (higher = closer). We never compare these
    distances across dense vs. BM25 (RRF is rank-based, not score-based), so
    this only matters for display — see retrieval.py's similarity_pct().
  - n_results must be clamped to collection.count(), or Chroma errors.
"""
import chromadb

import ai
import catalog
import config
from bm25 import BM25

client = chromadb.PersistentClient(path=config.CHROMA_PATH)
collection = client.get_or_create_collection(
    name=config.COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def _metadata_for(p):
    attrs = p.get("attributes", {})
    return {
        "subcategory": p.get("subcategory", "") or "",
        "color": attrs.get("color", "") or "",
        "size": str(attrs.get("size", "") or ""),
        "price": float(p.get("price", 0) or 0),
        "in_stock": bool(p.get("in_stock", True)),
    }


def build_once():
    """Idempotent — matches the notebook's `if milvus.has_collection(col): return`
    guard, but keyed on row count so a partially-built collection (the exact
    bug we hit earlier with 'shopping_desc exists (0 docs)') gets rebuilt
    instead of silently treated as done."""
    n_expected = len(catalog.catalog)
    if collection.count() == n_expected:
        print(f"  '{config.COLLECTION_NAME}' exists ({n_expected} docs) ✓")
        return

    if collection.count() > 0:
        print(f"  '{config.COLLECTION_NAME}' has {collection.count()} docs, "
              f"expected {n_expected} — rebuilding")
        client.delete_collection(config.COLLECTION_NAME)
        globals()["collection"] = client.get_or_create_collection(
            name=config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    texts = [catalog.product_card_text(p) for p in catalog.catalog]
    print(f"  Embedding {len(texts)} docs for '{config.COLLECTION_NAME}' "
          f"(cache-backed — no new API calls expected) ...")
    vecs = ai.embed(texts)

    ids = [p["sku_id"] for p in catalog.catalog]
    metadatas = [_metadata_for(p) for p in catalog.catalog]
    for s in range(0, len(ids), 200):
        e = s + 200
        collection.upsert(
            ids=ids[s:e],
            embeddings=vecs[s:e].tolist(),
            documents=texts[s:e],
            metadatas=metadatas[s:e],
        )
    print(f"  ✅ '{config.COLLECTION_NAME}' ready ({len(ids)} docs)")


def build_where(filters):
    """Chroma equivalent of the notebook's build_filter_expr(). `.title()`
    on color to match the Title-cased values stored in metadata (same
    normalisation the notebook applied before comparing against Milvus)."""
    conds = []
    if "color" in filters:
        conds.append({"color": {"$eq": str(filters["color"]).title()}})
    if "size" in filters:
        conds.append({"size": {"$eq": str(filters["size"])}})
    if "price_max" in filters:
        conds.append({"price": {"$lte": float(filters["price_max"])}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def dense_search(query_vec, top_k, where=None):
    """Returns [(sku_id, distance), ...] sorted best-first (ascending distance)."""
    n = collection.count()
    if n == 0:
        return []
    kw = {"where": where} if where else {}
    res = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=min(top_k, n),
        include=["distances"],
        **kw,
    )
    ids = res["ids"][0]
    dists = res["distances"][0]
    return list(zip(ids, dists))


# ── BM25 sparse index — pure Python, refit at process start (cheap, no API) ─
bm25 = BM25().fit([catalog.product_card_text(p) for p in catalog.catalog])
_doc_sparse_vecs = bm25.encode_docs()          # index-aligned with catalog.catalog
_index_to_sku = [p["sku_id"] for p in catalog.catalog]


def bm25_search(query, top_k):
    """Returns [(sku_id, score), ...] sorted best-first (descending score)."""
    scores = bm25.score_all(_doc_sparse_vecs, query)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [(_index_to_sku[i], s) for i, s in ranked]
