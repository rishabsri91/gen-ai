# Shopping Bot

A proper multi-turn chatbot version of `../improving-rag/advanced_rag_shopping.ipynb`
— same catalog, same product-card embeddings, but a real FastAPI + Streamlit
app instead of one-off notebook cells, and **ChromaDB** instead of Milvus.

## Architecture

```
Streamlit frontend (app.py)
        │  HTTP
FastAPI backend (main.py)
        │
retrieval.py   ← M2 expand/decompose, M3 filters, M4 hybrid RRF, M6 dedup+generate
        │
store.py (Chroma, dense) + bm25.py (sparse, in-process)
        │
ai.py          ← Azure OpenAI via Element Gateway, disk-cached embed() + llm()
```

## Concepts ported from the notebook

| Module | Notebook cell | This app |
|--------|---------------|----------|
| M1 — richer product card | `9eee3c0e` | `catalog.py: product_card_text()` |
| M2 — query expansion + decomposition | `fc46c8fd` | `retrieval.py: expand_query() / decompose_query()` |
| M3 — attribute extraction → filters | `7b54f297` | `retrieval.py: extract_filters()` + `store.py: build_where()` |
| M4 — hybrid BM25 + dense (RRF) | `b3a30f91` | `retrieval.py: retrieve_hybrid()` |
| M6 — grounded generation + dedup | `b502fe4e` | `retrieval.py: deduplicate() / generate_grounded()` |

**Not ported:** M0 (baseline, superseded by M1) and M5 (LLM reranking) — out of scope for this app.

## Why Chroma instead of Milvus

Milvus stored dense *and* sparse vectors together and fused them server-side
via `hybrid_search()` + `RRFRanker`. Chroma has no sparse-vector index, so:

- **Dense** search stays in Chroma (`store.py: dense_search()`), filtered via
  Chroma's `where` clause (`store.py: build_where()` — the equivalent of the
  notebook's `build_filter_expr()`, translated to Chroma's `$eq`/`$lte`/`$and` syntax).
- **Sparse** (BM25) stays in-process, pure Python (`bm25.py`, unchanged from
  the notebook) — Chroma never sees it.
- The two ranked lists are fused with **Reciprocal Rank Fusion** in
  `retrieval.py: _rrf_fuse()` — same rank-based math Milvus's `RRFRanker`
  used, just computed in application code instead of server-side.

**Zero new embedding cost.** All 618 product-card texts were already embedded
and cached (`session-data/embeddings_cache.pkl`, copied from `improving-rag/`)
during the notebook session. `store.build_once()` reuses that cache, so
building the Chroma collection makes zero new calls to the embedding API —
verified before this app was built (`618/618` cache hits).

## Two intentional differences from the notebook

The notebook has known gaps found while building it — this app fixes both,
since it's meant to run as a real chatbot rather than a one-shot demo cell.
If you're comparing behavior side-by-side with the notebook, expect these
to diverge:

1. **Filter relax-retry.** The notebook's `retrieve_hybrid` had no fallback
   when `extract_filters()` produced a color/size/price filter that matched
   nothing — it silently returned `[]`. Here, `retrieval.retrieve_hybrid()`
   retries without `price_max`, then with no filter at all, before giving up.
2. **LLM response caching.** `expand_query`/`decompose_query`/`extract_filters`
   hit the LLM on every call with no caching in the notebook, which caused
   two identical calls to return different results (nondeterministic filter
   extraction occasionally zeroed out retrieval). `ai.llm()` now caches by
   prompt hash (`session-data/llm_cache.pkl`), so a given query resolves
   consistently for the life of the process.

## Setup

### 1. Install dependencies

```bash
cd retrieval-augmented-generation/shopping-bot
pip install -r requirements.txt
```

### 2. `.env`

Already copied from `../improving-rag/.env` with your API key. If missing,
copy `.env.example` and fill in `WMT_LLM_API_KEY` (see PassPass: "Element LLM Gateway").

### 3. Run

```bash
uvicorn main:app --reload          # Terminal 1 — backend  (port 8000)
                                    # First startup builds the Chroma collection
                                    # (cache-backed, no embedding API calls).
streamlit run app.py               # Terminal 2 — frontend (port 8501)
```

### Try it

- `"what should I wear to my friend's wedding, I'm a guy"` — vocab-gap query, needs expansion (M2)
- `"red running shoes under $50 in size 10"` — attribute filters (M3)
- `"RN-4412"` — exact style code, needs BM25 (M4), expansion auto-skipped
- `"I need a suit and shoes for my wedding"` — multi-intent, needs decomposition (M2)
- `"plain cotton t shirt for men"` — near-duplicate colorways, needs dedup (M6)
- Follow up with `"show me cheaper ones"` after any of the above — multi-turn context
