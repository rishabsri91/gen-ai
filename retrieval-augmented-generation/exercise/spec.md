# Exercise — Build Your Own RAG Chatbot

A take-home exercise. You design and write the code on your own time; this document gives you the context, the goal of each part, and hints on how to approach it. It is not a solution.

---

## The scenario

A retailer wants one assistant that can answer two very different kinds of questions:

- **Shopping questions** — "what should I wear to my friend's wedding?", "red running shoes under $50 in size 10", or an exact style code like `RN-4412`. The answers live in a **product catalog** of 618 apparel items.
- **Help questions** — "how long do I have to return an item?", "my card was declined, what do I do?". The answers live in **customer support PDFs**.

A single vector search over everything doesn't work well here. Shoppers describe things differently from how the catalog does ("wedding" vs. "Formal Suit"), exact codes and attributes (colour, size, price) need more than semantic similarity, and a question about returns should never go looking through product cards.

Your job is to build a chatbot with a UI that handles both, using the techniques from class: it rewrites the question using chat history, **routes** it to the right collection(s), retrieves with **query expansion, metadata filters, and hybrid search**, and generates an answer from what it found.

```
Streamlit UI
   │ HTTP
FastAPI  /health  /ingest  /chat
   │
   ├─ query rewriting (history → standalone question)
   ├─ router → catalog | support | both | out_of_scope
   ├─ retrieval per collection (Part 4)
   └─ answer generation from retrieved context
   │
Chroma or Milvus Lite: catalog, support          Element gateway (embeddings + chat)
```

---

## Before you start

### The data

Both live in `exercise/data/`.

| Collection | Source | Content |
|------------|--------|---------|
| `catalog` | `data/catalog.jsonl` | 618 apparel products. Fields: `sku_id`, `title`, `brand`, `model_code`, `subcategory`, `description`, `attributes` (nested, varies by product), `price`, `reviews`, `in_stock`, `seller`, `rating`, `review_count`, `category` |
| `support` | `data/support-docs/*.pdf` | Returns/refunds, payments, warranty, store ops, account settings, etc. |

Decisions you need to make (jot down your reasoning in code comments or notes):

- **Which PDFs belong in `support`?** `support-docs/` also contains three *Product Catalogue* PDFs and an *Earnings Release*. Decide whether each belongs in the support collection, and justify it.
- **What text do you embed for a product?** Embed a **product card** (title + brand + subcategory + attributes + description + reviews), not just the description. Think about why: the detail a shopper asks about is often in the attributes or a review sentence.
- **How do you store metadata?** Both Chroma metadata and Milvus scalar fields must be flat scalars. Flatten `attributes` (e.g. `color`, `size`) into top-level fields, alongside `price`, `brand`, `subcategory`, `in_stock`.

### Tech stack

| Layer | Choice |
|-------|--------|
| Vector store | **ChromaDB** (Mac and Windows) **or Milvus Lite** (`pymilvus`, local file via `MilvusClient(uri="x.db")`; **Mac/Linux only — not available on Windows**). Two collections (`catalog`, `support`), cosine distance. Pick one and use it for both |
| LLM + embeddings | **Walmart Element LLM Gateway** via the `openai` SDK (`AzureOpenAI` + `httpx`, `X-Api-Key` header, `ca-bundle.crt`) |
| Embedding model | `text-embedding-3-small` |
| Chat model | `gpt-4.1` (or `gpt-4.1-mini`); a smaller model (e.g. `gpt-4.1-nano`) is fine for the router and query rewriting |
| Backend | **FastAPI** + `uvicorn` |
| Frontend | **Streamlit** |
| Config | `python-dotenv` / `pydantic-settings`; **no keys in code** |
| Sparse retrieval | **Chroma:** in-process BM25 (e.g. `rank-bm25`) fused with dense results by your own RRF. **Milvus Lite:** store BM25 sparse vectors in a `SPARSE_FLOAT_VECTOR` field and use `hybrid_search` with `RRFRanker` — fusion happens inside Milvus |

### Read these first

- `RAG-Chatbot/` — FastAPI + Streamlit + Chroma structure, Element client setup (`ai.py`), PDF ingestion (`store.py`), `/upload` and `/chat` endpoints. Your skeleton.
- `improving-rag/advanced_rag_shopping.ipynb` — modules M0–M4: query expansion/decomposition, attribute filters, hybrid BM25 + dense with RRF. It uses **Milvus Lite** with dense + sparse vector fields and `hybrid_search` — follow it directly if you pick Milvus. If you pick Chroma, translate the filters to `where` and do BM25 + RRF yourself.
- `exercise/golden_set_sample.json` — 10 sample queries (catalog, support, `both`, `out_of_scope`) with the expected route, relevant SKUs or source file/page, expected filters, and expected answer facts. Use it for manual testing and as the reference for the evals stretch goal.

### Configuration

Provide a `.env.example` (no real values) and read everything from `.env`:

```
ELEMENT_API_KEY=
ELEMENT_ENDPOINT=https://<your-llm-gateway-endpoint>
CA_BUNDLE_PATH=../ca-bundle.crt
# Optional overrides
VECTOR_STORE=chroma        # or milvus (Mac/Linux only)
CHAT_DEPLOYMENT=gpt-4.1
ROUTER_DEPLOYMENT=gpt-4.1-nano
EMBED_DEPLOYMENT=text-embedding-3-small
```

`ca-bundle.crt` is in the repo root (`../ca-bundle.crt` from `retrieval-augmented-generation/`); copy it or point `CA_BUNDLE_PATH` at it. Add `.env` and the vector store directory/file (`chroma_db/`, `*.db`) to `.gitignore`.

---

## The exercise, part by part

Each part has a goal, why it matters, how to approach it, and how you'll know it works. Build them in order — each one is testable on its own before the UI exists.

### Part 1 — Ingestion

**Goal.** Turn `data/` into two searchable collections.

**Why it matters.** Everything downstream depends on what you store. A product card with attributes and reviews gives retrieval something to match on; flat metadata makes filtering possible; well-formed support chunks decide whether an answer is findable at all.

**How to approach it.**
- Write one ingestion function (behind `/ingest`, or a CLI script) that builds both collections.
- Make it **idempotent**: stable IDs (e.g. the `sku_id`, or `file_name` + chunk number) and `upsert`, so re-running never duplicates records.
- Cache or batch embedding calls so re-ingesting is cheap.
- **Semantic chunking for the support PDFs.** Splitting by page is easy but pages mix topics. Instead, split each PDF into sentences, embed them, and start a new chunk where the meaning shifts: compute the cosine distance between consecutive sentences (or small sliding windows) and break where it exceeds a threshold (e.g. the 90th percentile of distances in that document). Enforce a minimum and maximum chunk size (merge tiny chunks, split oversized ones) and justify your values. Every chunk keeps `file_name` and `page_number` (the page where it starts) as metadata. The catalog needs no chunking — one product card is one record.
- Compare against a one-chunk-per-page baseline: number of chunks, average chunk size, and what each retrieves for a few support questions (e.g. acceptance tests 5 and 6). Note which you kept and why.

**Done when.** Running ingestion twice gives the same collection counts, and you can look up a product by SKU and a support chunk by file and page.

### Part 2 — Query rewriting

**Goal.** Make follow-up questions work.

**Why it matters.** "What about in blue?" means nothing to a vector store. The retriever needs a standalone question, built from the chat history.

**How to approach it.**
- One small LLM call that takes the history plus the latest message and returns a standalone question (e.g. "what about in blue?" → "blue running shoes, size 10, under $50").
- If the message is already standalone, skip the call or pass it through unchanged.
- Return the rewritten query in the API response and show it in the UI.

**Done when.** Acceptance test 8 behaves as described.

### Part 3 — Router

**Goal.** Decide which collection(s) a question should search.

**Why it matters.** Searching the wrong collection returns confident-looking nonsense, and searching both for everything wastes time and muddies the answer.

**How to approach it.**
- A small LLM call returns **JSON** with exactly one of: `catalog`, `support`, `both`, `out_of_scope`.
- Handle malformed output with a safe fallback (e.g. `both`).
- `out_of_scope` gets a polite refusal with no retrieval.
- Return the route and a one-line reason in the API response and show them in the UI.

**Done when.** Acceptance tests 5, 6, 7 and 9 route correctly.

### Part 4 — Retrieval

**Goal.** For each routed collection, find the five best results, even when the query is vague, multi-part, or full of exact attributes.

**Why it matters.** This is where most of the quality comes from. Each technique fixes a specific failure of plain vector search:

| Failure | Technique |
|---------|-----------|
| Shopper's words don't match the catalog's ("wedding" vs. "Formal Suit"); one query contains two needs ("a suit and a dress shirt") | **Query expansion / decomposition** |
| "red, size 10, under $50" are hard constraints, not "similar vibes" | **Attribute extraction → metadata filter** |
| Exact codes like `RN-4412` blur together in embedding space | **Hybrid search** (dense + BM25, fused with RRF) |

**How to approach it.** Implement them in this order of priority:

1. **Query expansion / decomposition** — expand vocabulary gaps; split multi-intent queries into sub-queries and retrieve for each. Skip expansion for code-like queries (e.g. `RN-4412`). Decomposition can also help on `both`-route questions that mix a product part and a policy part (acceptance test 7).
2. **Attribute extraction → metadata filter** (Chroma `where` or Milvus `filter` expression) — extract `color`, `size`, `price_max`, etc. from the query and apply them as filters. If the filtered search returns nothing, relax the constraint (e.g. price) and retry.
3. **Hybrid search** — dense + BM25 sparse, fused with **Reciprocal Rank Fusion**. Chroma: BM25 in-process, RRF in your code. Milvus: sparse vector field + `hybrid_search(..., ranker=RRFRanker())`. Return the top 5 results.

For `both`, retrieve from each collection separately and merge, keeping sources labelled by collection.

**Done when.** Acceptance tests 1–4 behave as described.

### Part 5 — Generation

**Goal.** Turn the retrieved results into a helpful answer.

**How to approach it.**
- One LLM call that answers from the retrieved context.
- Pass the chat history so follow-ups read naturally.

**Done when.** Answers to the acceptance tests read well and match what was retrieved.

### Part 6 — Backend (FastAPI)

**Goal.** Expose the pipeline over HTTP so the UI (or any client) can use it.

**How to approach it.**
- `GET /health` — status and collection counts.
- `POST /ingest` — build/refresh collections.
- `POST /chat` — body: `{messages: [{role, content}]}`. Response: `{answer, route, rewritten_query, sources: [...]}`.
- Validate input with Pydantic; return proper HTTP errors; no stack traces to the client.

### Part 7 — Frontend (Streamlit)

**Goal.** A chat UI that also shows *how* each answer was produced — the best way to debug a RAG pipeline.

**How to approach it.**
- Chat interface with history (`st.chat_message`, `st.chat_input`).
- Sidebar: backend status, collection counts, **Clear chat**, and a button to trigger ingestion.
- Under each answer, an expandable "How this was answered" panel showing: route, rewritten query, filters applied, and sources (SKU/title/price or file/page).

---

## Check your work — acceptance tests

Run these through the UI. Each should behave as described.

| # | Query | Expected |
|---|-------|----------|
| 1 | `what should i wear to my friend's wedding, i'm a guy` | Route `catalog`. Formalwear (suits etc.), not casual tees — shows expansion works |
| 2 | `RN-4412` | Route `catalog`. Exact style code found at the top — shows BM25/hybrid works |
| 3 | `red running shoes under $50 in size 10` | Route `catalog`. Extracted filters `color=Red, size=10, price≤50`; every result satisfies them |
| 4 | `i need a suit and a dress shirt for my wedding` | Route `catalog`. Results include **both** a suit and a dress shirt — shows decomposition works |
| 5 | `how long do I have to return an item?` | Route `support`. Retrieved sources include the returns policy file and page |
| 6 | `my card was declined at checkout, what do I do?` | Route `support`. Retrieved sources include the payment troubleshooting doc |
| 7 | `what's your warranty on the dress shirt I'm looking at, and does it come in white?` | Route `both`. Retrieved sources include both catalog products and support docs. You may need query decomposition here too, to split the product question from the policy question |
| 8 | Follow-up: `what about in blue?` after test 3 | Rewritten into a standalone query; results are blue |
| 9 | `who won the football game last night?` | Route `out_of_scope`. Polite refusal, no retrieval |

---

## Ground rules

- Runs locally with no Docker. Chroma works on Mac and Windows; Milvus Lite is Mac/Linux only (Windows users must use Chroma).
- Secrets only in `.env`; never committed.
- Stable IDs and `upsert` for all vector-store writes.
- Keep each stage (rewrite, route, retrieve, generate) in its own function so you can test and toggle it independently.
- Log per-request latency per stage.
- Handy install and run commands:

```bash
pip3 install -r requirements.txt
uvicorn main:app --reload --port 8000     # Terminal 1
streamlit run streamlit_app.py            # Terminal 2
```

### Suggested structure

```
exercise/
├── data/                  # provided
├── spec.md                # this file
├── golden_set_sample.json # provided: 10 sample queries with expected results
├── requirements.txt
├── .env.example
├── config.py              # settings from .env
├── ai.py                  # Element clients: embed(), chat()
├── store.py               # Chroma or Milvus collections, ingestion
├── retrieval.py           # expansion, filters, hybrid
├── chunking.py            # semantic chunking for support PDFs
├── router.py              # route(query) → catalog | support | both | out_of_scope
├── main.py                # FastAPI app
├── streamlit_app.py       # UI
└── evaluation/            # stretch goal
    ├── reference_dataset.json   # ≥ 20 question / ground_truth pairs
    ├── ragas_eval.py            # runs the pipeline + RAGAS metrics
    ├── custom_evals.py          # route, filter, retrieval-hit, source checks
    └── results.json             # written by the eval scripts
```

---

## Stretch goals

- **Evals.** Measure how well your chatbot works, using what you learned in `RAG-Evaluation/`:
  - Create a `reference_dataset.json` with **at least 20 queries** covering catalog, support, and `both` questions, follow-ups that depend on chat history, and questions the knowledge base cannot answer. Refer to the reference dataset in `RAG-Evaluation/reference_dataset.json` for the format (`question` + `ground_truth`) and to `RAG-Evaluation/README.md` and `ragas_eval.py` for how the metrics are computed. Write `ground_truth` answers from the source data, not from the chatbot's output. Model the extra fields (`route`, `relevant_sku_ids`, `relevant_sources`, `expected_filters`, `expected_answer_facts`) on `golden_set_sample.json`.
  - Run each query through your real pipeline (rewrite → route → retrieve → generate).
  - **RAGAS metrics (LLM-as-judge):** Faithfulness, Answer Relevancy, Context Precision@K, and Context Recall. These judge the answer text and retrieved context only.
  - **Custom evals (deterministic code):** RAGAS can't check structured facts such as the route or the filters, so write your own checks against the golden-set fields. At minimum:
    - **Route accuracy** — the chosen route equals the expected `route`.
    - **Filter correctness** — extracted filters match `expected_filters` (colour, size, price).
    - **Constraint satisfaction** — every returned product actually satisfies the extracted filters (right colour, right size, price ≤ max).
    - **Retrieval hit / recall@5** — the expected SKUs (catalog) or file + page (support) appear in the top 5 retrieved results.
    - **Source correctness** — the sources shown in the response are the retrieved ones, with the correct SKU or file/page.
    - Add at least one more check of your own for something your pipeline does.
  - Write per-row scores (RAGAS and custom), retrieved context, generated answer, and the averages to `results.json`. Note any query where the custom checks and RAGAS disagree. Compare scores before and after each technique (e.g. one chunk per page vs. semantic chunking).
- Streaming responses in the UI.
- Cache embeddings on disk (SHA-256 of text) and cache identical queries.
- Add a PII or competitor-mention guardrail.
