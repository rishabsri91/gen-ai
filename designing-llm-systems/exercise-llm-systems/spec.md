# Exercise (Extended) — RAG Chatbot with PII Guardrails, Caching, Model Routing, and Memory

A take-home exercise. You design and write the code on your own time; this document gives you the context, the goal of each part, and hints on how to approach it. It is not a solution.

This is the extended version of `exercise/spec.md`. Parts 1–7 are the same RAG chatbot. **Parts 8, 9, 10 and 11 are new.**

---

## What's new in this version

| | New module | What it adds |
|---|-----------|--------------|
| **Part 8** | **PII guardrails** | Detect and redact personal data (card numbers, emails, phone numbers, …) in what users type, and in what the bot says, so it never reaches the LLM gateway, the logs, the cache, or the UI |
| **Part 9** | **Exact and semantic caching** | Answer repeated and near-repeated questions from a cache instead of re-running retrieval and generation — without ever returning a wrong or stale answer |
| **Part 10** | **Model routing** | Pick the right chat model for each question — a small, cheap one for simple lookups and a larger one for complex, multi-part questions — and show which was used and why |
| **Part 11** | **Long-term memory, per user** | Remember durable facts about each user (preferences, past events, stated facts) across chats, keep every user's memories **separate by user ID**, and use them to personalise answers |

These modules affect the whole pipeline, so read the updated architecture and acceptance tests (11–27) before you start. Note that Part 3's **router** and Part 10's **model routing** are different things: the router decides *where to search*; model routing decides *which model writes the answer*. Likewise, Part 11's **long-term memory** is not the chat history from Part 2: history lasts for one chat, memory survives across chats.

---

## The scenario

A retailer wants one assistant that can answer two very different kinds of questions:

- **Shopping questions** — "what should I wear to my friend's wedding?", "red running shoes under $50 in size 10", or an exact style code like `RN-4412`. The answers live in a **product catalog** of 618 apparel items.
- **Help questions** — "how long do I have to return an item?", "my card was declined, what do I do?". The answers live in **customer support PDFs**.

A single vector search over everything doesn't work well here. Shoppers describe things differently from how the catalog does ("wedding" vs. "Formal Suit"), exact codes and attributes (colour, size, price) need more than semantic similarity, and a question about returns should never go looking through product cards.

Two more things matter once real people use it:

- **Customers over-share.** People asking for help with a declined payment paste their card number; people asking about notifications paste their email. That data must not be forwarded to an external model, written to logs, or stored in a cache.
- **Customers repeat themselves.** "How long do I have to return an item?" gets asked all day. Re-running embeddings, retrieval, and a large-model call every time is slow and costly.
- **Not every question needs the biggest model.** "How long do I have to return an item?" is a one-chunk lookup; "what's the warranty on the white dress shirt, and does it come in my size?" spans two collections. Sending both to the most capable model wastes money on the first; sending both to the cheapest risks a poor answer on the second.
- **Customers expect to be remembered.** A shopper who said last week "I always wear size L and I prefer cotton" shouldn't have to repeat it every chat. But that memory belongs to *that* shopper: another user must never see it, so every memory has to be tied to a **user ID**.

Your job is to build a chatbot with a UI that handles all of this: it protects PII, rewrites the question using chat history, **routes** it to the right collection(s), retrieves with **query expansion, metadata filters, and hybrid search**, picks a suitable **model** for the answer, generates it from what it found, **caches** answers safely, and **remembers** each user's durable preferences.

```
Streamlit UI
   │ HTTP
FastAPI  /health  /ingest  /chat (now takes user_id)  /cache/stats  /cache (DELETE)  /memory/{user_id}
   │
   ├─ PII guardrail (input)       detect + redact before anything else        ← NEW (Part 8)
   ├─ query rewriting             history → standalone question
   ├─ memory retrieval            this user's relevant memories only          ← NEW (Part 11)
   ├─ exact cache lookup          normalized standalone query (skipped if memories were used) ← NEW (Part 9)
   ├─ router                      catalog | support | both | out_of_scope
   ├─ attribute extraction        colour / size / price filters
   ├─ semantic cache lookup       similar query + same route + same filters   ← NEW (Part 9)
   ├─ retrieval per collection    (Part 4)
   ├─ model routing               small or large chat model for this question ← NEW (Part 10)
   ├─ answer generation           from retrieved context + user memories, using the chosen model
   ├─ PII guardrail (output)      check the answer before returning it        ← NEW (Part 8)
   ├─ cache store                 only if the answer is safe to cache         ← NEW (Part 9)
   └─ memory write                extract durable facts, store under user_id  ← NEW (Part 11)
   │
Chroma or Milvus Lite: catalog, support, query_cache, user_memory     Element gateway (embeddings + chat)
```

---

## Before you start

### The data

The data is shared with the original exercise and lives in `exercise/data/` (one folder up from this file: `../exercise/data/`). Use it in place — don't copy it.

| Collection | Source | Content |
|------------|--------|---------|
| `catalog` | `../exercise/data/catalog.jsonl` | 618 apparel products. Fields: `sku_id`, `title`, `brand`, `model_code`, `subcategory`, `description`, `attributes` (nested, varies by product), `price`, `reviews`, `in_stock`, `seller`, `rating`, `review_count`, `category` |
| `support` | `../exercise/data/support-docs/*.pdf` | Returns/refunds, payments, warranty, store ops, account settings, etc. |

Decisions you need to make (jot down your reasoning in code comments or notes):

- **Which PDFs belong in `support`?** `support-docs/` also contains three *Product Catalogue* PDFs and an *Earnings Release*. Decide whether each belongs in the support collection, and justify it.
- **What text do you embed for a product?** Embed a **product card** (title + brand + subcategory + attributes + description + reviews), not just the description. Think about why: the detail a shopper asks about is often in the attributes or a review sentence.
- **How do you store metadata?** Both Chroma metadata and Milvus scalar fields must be flat scalars. Flatten `attributes` (e.g. `color`, `size`) into top-level fields, alongside `price`, `brand`, `subcategory`, `in_stock`.

### Tech stack

| Layer | Choice |
|-------|--------|
| Vector store | **ChromaDB** (Mac and Windows) **or Milvus Lite** (`pymilvus`, local file via `MilvusClient(uri="x.db")`; **Mac/Linux only — not available on Windows**). Collections `catalog`, `support`, `query_cache` (Part 9), and `user_memory` (Part 11), cosine distance. Pick one and use it for all |
| LLM + embeddings | **Walmart Element LLM Gateway** via the `openai` SDK (`AzureOpenAI` + `httpx`, `X-Api-Key` header, `ca-bundle.crt`) |
| Embedding model | `text-embedding-3-small` |
| Chat model | `gpt-4.1` (or `gpt-4.1-mini`); a smaller model (e.g. `gpt-4.1-nano`) is fine for the router and query rewriting |
| Model routing *(new)* | Two tiers from the same gateway: a **large** model (e.g. `gpt-4.1`) and a **small** model (e.g. `gpt-4.1-mini`). Rule-based signals first; optionally a small-model classifier |
| Backend | **FastAPI** + `uvicorn` |
| Frontend | **Streamlit** |
| Config | `python-dotenv` / `pydantic-settings`; **no keys in code** |
| Sparse retrieval | **Chroma:** in-process BM25 (e.g. `rank-bm25`) fused with dense results by your own RRF. **Milvus Lite:** store BM25 sparse vectors in a `SPARSE_FLOAT_VECTOR` field and use `hybrid_search` with `RRFRanker` — fusion happens inside Milvus |
| PII detection *(new)* | Regex + checksum validation (`re`, Luhn for card numbers) as the baseline. **Optional:** Microsoft Presidio or an NER model for names and addresses — check it installs behind the Walmart mirror before depending on it |
| Memory *(new)* | A `user_memory` collection in the same vector store, with `user_id` as a flat scalar metadata field. Facts are extracted with a small model using **structured output** (JSON schema), as in the context-engineering notebook |
| Cache *(new)* | **Exact:** an in-memory dict, `diskcache`, or SQLite. **Semantic:** a `query_cache` collection in the same vector store you already use. No Redis or Docker needed |

### Read these first

- `RAG-Chatbot/` — FastAPI + Streamlit + Chroma structure, Element client setup (`ai.py`), PDF ingestion (`store.py`), `/upload` and `/chat` endpoints. Your skeleton.
- `improving-rag/advanced_rag_shopping.ipynb` — modules M0–M4: query expansion/decomposition, attribute filters, hybrid BM25 + dense with RRF. It uses **Milvus Lite** with dense + sparse vector fields and `hybrid_search` — follow it directly if you pick Milvus. If you pick Chroma, translate the filters to `where` and do BM25 + RRF yourself.
- `../designing-llm-systems/context-engineering/context_engineering_handson.ipynb` — **Sections 5–7** for Part 11: short-term vs. long-term memory, the write policy (extracting durable facts with a schema), the per-customer `customer_memory` collection filtered by `customer_id`, relevance thresholds, and `build_context()`.
- `exercise/golden_set_sample.json` — 10 sample queries (catalog, support, `both`, `out_of_scope`) with the expected route, relevant SKUs or source file/page, expected filters, and expected answer facts. Use it for manual testing and as the reference for the evals stretch goal.

### Configuration

Provide a `.env.example` (no real values) and read everything from `.env`:

```
ELEMENT_API_KEY=
ELEMENT_ENDPOINT=https://<your-llm-gateway-endpoint>
CA_BUNDLE_PATH=../ca-bundle.crt
# Optional overrides
VECTOR_STORE=chroma        # or milvus (Mac/Linux only)
CHAT_DEPLOYMENT=gpt-4.1          # the "large" model
ROUTER_DEPLOYMENT=gpt-4.1-nano
EMBED_DEPLOYMENT=text-embedding-3-small
# New in this version
MODEL_ROUTING_ENABLED=true
SMALL_CHAT_DEPLOYMENT=gpt-4.1-mini   # the "small" model
MEMORY_ENABLED=true
MEMORY_TOP_K=3
MEMORY_DISTANCE_THRESHOLD=0.75   # tune this (Part 11)
PII_ENABLED=true
PII_ACTION=redact          # or block
CACHE_ENABLED=true
CACHE_SEMANTIC_THRESHOLD=0.92   # tune this (Part 9)
CACHE_TTL_SECONDS=3600
```

`ca-bundle.crt` is in the repo root (`../ca-bundle.crt` from `retrieval-augmented-generation/`); copy it or point `CA_BUNDLE_PATH` at it. Add `.env`, the vector store directory/file (`chroma_db/`, `*.db`), and any cache files to `.gitignore`.

---

## The exercise, part by part

Each part has a goal, why it matters, how to approach it, and how you'll know it works. Build them in order — each one is testable on its own before the UI exists.

### Part 1 — Ingestion

**Goal.** Turn the data into two searchable collections.

**Why it matters.** Everything downstream depends on what you store. A product card with attributes and reviews gives retrieval something to match on; flat metadata makes filtering possible; well-formed support chunks decide whether an answer is findable at all.

**How to approach it.**
- Write one ingestion function (behind `/ingest`, or a CLI script) that builds both collections.
- Make it **idempotent**: stable IDs (e.g. the `sku_id`, or `file_name` + chunk number) and `upsert`, so re-running never duplicates records.
- Cache or batch embedding calls so re-ingesting is cheap.
- **Semantic chunking for the support PDFs.** Splitting by page is easy but pages mix topics. Instead, split each PDF into sentences, embed them, and start a new chunk where the meaning shifts: compute the cosine distance between consecutive sentences (or small sliding windows) and break where it exceeds a threshold (e.g. the 90th percentile of distances in that document). Enforce a minimum and maximum chunk size (merge tiny chunks, split oversized ones) and justify your values. Every chunk keeps `file_name` and `page_number` (the page where it starts) as metadata. The catalog needs no chunking — one product card is one record.
- Compare against a one-chunk-per-page baseline: number of chunks, average chunk size, and what each retrieves for a few support questions (e.g. acceptance tests 5 and 6). Note which you kept and why.
- Keep a **data version** — e.g. a hash of the ingested content, or a counter bumped on every ingestion that changed something. Part 9 uses it to invalidate the cache.

**Done when.** Running ingestion twice gives the same collection counts, and you can look up a product by SKU and a support chunk by file and page.

### Part 2 — Query rewriting

**Goal.** Make follow-up questions work.

**Why it matters.** "What about in blue?" means nothing to a vector store. The retriever needs a standalone question, built from the chat history.

**How to approach it.**
- One small LLM call that takes the history plus the latest message and returns a standalone question (e.g. "what about in blue?" → "blue running shoes, size 10, under $50").
- If the message is already standalone, skip the call or pass it through unchanged.
- Return the rewritten query in the API response and show it in the UI.
- Rewriting runs on the **already-redacted** text and history (Part 8).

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
- Pass the chat history (redacted) so follow-ups read naturally.
- The model for this call is chosen by model routing (Part 10); until you build it, use `CHAT_DEPLOYMENT`.
- Retrieved user memories (Part 11) are added to the prompt alongside the retrieved context.

**Done when.** Answers to the acceptance tests read well and match what was retrieved.

### Part 6 — Backend (FastAPI)

**Goal.** Expose the pipeline over HTTP so the UI (or any client) can use it.

**How to approach it.**
- `GET /health` — status and collection counts.
- `POST /ingest` — build/refresh collections.
- `POST /chat` — body: `{user_id, messages: [{role, content}]}` (`user_id` is added in Part 11). Response: `{answer, route, rewritten_query, sources: [...], guardrails: {...}, cache: {...}, model: {...}, memory: {...}}` (the last four are added in Parts 8, 9, 10 and 11).
- `GET /cache/stats` and `DELETE /cache` — added in Part 9.
- `GET /memory/{user_id}` and `DELETE /memory/{user_id}` — added in Part 11.
- Validate input with Pydantic; return proper HTTP errors; no stack traces to the client.

### Part 7 — Frontend (Streamlit)

**Goal.** A chat UI that also shows *how* each answer was produced — the best way to debug a RAG pipeline.

**How to approach it.**
- Chat interface with history (`st.chat_message`, `st.chat_input`).
- Sidebar: backend status, collection counts, **Clear chat**, and a button to trigger ingestion.
- Under each answer, an expandable "How this was answered" panel showing: route, rewritten query, filters applied, and sources (SKU/title/price or file/page). Parts 8, 9, 10 and 11 add the guardrail, cache, model, and memory details to this panel. Part 11 also adds a **User ID** field to the sidebar.

---

## New modules

### Part 8 — PII guardrails *(NEW)*

**Goal.** Make sure personal data typed by the user (or produced by the model) never travels further than it has to.

**Why it matters.** Without a guardrail, a customer who writes "my card 4111 1111 1111 1111 was declined" has just sent a card number to an external model, written it into your logs, embedded it into a vector store, and — once you add caching — stored it for the next person to hit. The cheapest fix is to catch it at the front door. A guardrail also has to avoid the opposite failure: flagging harmless text like `SKU-001233`, `RN-4412`, or a price, which would break the shopping experience.

**What counts as PII here.** At minimum: email addresses, phone numbers, payment card numbers, government-style IDs (e.g. SSN, Aadhaar, PAN), and UPI IDs. Decide on and document any more (names, street addresses, order IDs, IP addresses) — and justify the ones you leave out.

**How to approach it.**
- **Input guardrail.** Write a small module with `detect(text)` and `redact(text)`. Run it on the latest user message **and on every message in the history**, as the very first step — before rewriting, routing, embedding, caching, or logging.
- **Detection.** Start with regular expressions. Add a checksum where one exists (Luhn for card numbers) so that long digit strings like order numbers don't get flagged. Optionally add Presidio or an NER model for names and addresses, and compare what it catches against your regexes.
- **Policy.** Choose per type between **redact** (replace with a placeholder such as `[CARD]`, `[EMAIL]`, `[PHONE]` and carry on) and **block** (refuse and ask the user to resend without it). Make the default configurable with `PII_ACTION`, and explain your choice — e.g. block for card numbers, redact for an email.
- **Output guardrail.** Run the same check on the generated answer before returning it, in case the model repeats something it shouldn't. Not everything that looks like PII is: the support documents contain company contact details such as `paymentsupport@company.com`, and the bot should still be able to tell a customer to email them. Keep an allow-list for company addresses and numbers, and test it.
- **Everything downstream sees redacted text only.** That includes the LLM calls, embeddings, the logs (including the per-stage latency log), the cache keys and values, and the chat history the UI sends back on the next turn.
- **Report, don't leak.** Return which types were found and what action was taken (e.g. `{"pii_detected": ["credit_card"], "action": "redacted"}`) — never the matched values. Show this in the "How this was answered" panel.
- Keep it switchable (`PII_ENABLED`) so you can compare behaviour with and without it.

**Done when.** Acceptance tests 11–13 behave as described, and a search of your logs and cache for the raw test card number and email finds nothing.

### Part 9 — Exact and semantic caching *(NEW)*

**Goal.** Skip repeated work by remembering answers — without returning a wrong one.

**Why it matters.** Many questions repeat, word for word or nearly. A cache cuts latency and cost, but a careless cache is worse than none: "red running shoes in size 10" and "red running shoes in size 11" are *semantically almost identical* yet need different answers. This part is as much about knowing when **not** to use the cache as about building it.

**Two layers, two different ideas.**

| | Exact cache | Semantic cache |
|---|-------------|----------------|
| Matches when | The (normalized) standalone question is **identical** | The question is **similar enough** in embedding space |
| Lookup cost | A dictionary / key lookup — no embedding call | One embedding call + a vector search over `query_cache` |
| Risk | Almost none | A near-miss returns the wrong answer |
| Catches | "How long do I have to return an item?" asked twice | "What's the return window for things I bought?" after the above |

**How to approach it.**
- **Where they sit.**
  - **Exact lookup:** right after query rewriting, using the redacted standalone question. A hit skips routing, retrieval and generation.
  - **Semantic lookup:** after routing and attribute extraction, so you know the route and the filters. A hit skips retrieval and generation (the expensive part).
  - Always on the **standalone** question, never the raw message — otherwise "what about in blue?" would collide across completely different conversations.
- **Exact cache key.** Normalize (lowercase, trim, collapse whitespace, strip trailing punctuation) and combine with whatever else changes the answer: the data version (Part 1) and the configured deployment names. Don't include the per-request model tier chosen by model routing (Part 10) — the same question should hit the cache whichever tier answered it. Add a TTL (`CACHE_TTL_SECONDS`).
- **Semantic cache.** Store the standalone question's embedding in a `query_cache` collection alongside the answer, sources, route, extracted filters, data version, and timestamp. On lookup, take the nearest neighbour and accept it only if **all** of these hold:
  - similarity ≥ `CACHE_SEMANTIC_THRESHOLD`;
  - same route;
  - same extracted filters (colour, size, price, …) — compare the structured filters, don't rely on the embedding to notice that `size 10` ≠ `size 11`;
  - same data version, and not past its TTL.
- **Tune the threshold on evidence, not intuition.** Write down a handful of pairs — some that should hit (paraphrases), some that must miss (different size, different price, "return" vs. "exchange") — and print their similarity scores. Pick a threshold that separates them, and note any pair that no threshold can separate (that's why the extra checks above exist).
- **Invalidation.** Re-running ingestion with changed data must stop old entries from being served (e.g. the data version is part of the key, or ingestion clears the cache). Provide `DELETE /cache` to clear everything and `GET /cache/stats` for hits (exact / semantic), misses, and entry count.
- **What to cache — and what not to.**
  - Cache only the redacted question and a PII-checked answer. If PII was blocked, or the output guardrail changed the answer, don't store it.
  - Don't cache (or look up) answers that were shaped by a user's memories (Part 11) — they're personal.
  - Decide whether to cache `out_of_scope` refusals and low-result answers, and justify it.
- **Make it visible.** Return a `cache` object in the `/chat` response — `{"status": "exact" | "semantic" | "miss", "similarity": 0.95}` — show it in the "How this was answered" panel, and add cache stats plus a **Clear cache** button to the sidebar. Include the cache lookup in the per-stage latency log so you can see the time saved.
- Keep it switchable (`CACHE_ENABLED`) so you can compare behaviour with and without it.

**Done when.** Acceptance tests 14–18 behave as described, and a repeated question is visibly faster with the cache on.

### Part 10 — Model routing *(NEW)*

**Goal.** Choose, per question, the cheapest chat model that can still answer well — and be able to show which one was used and why.

**Why it matters.** Model choice is the biggest lever on cost and latency. Most support questions are simple lookups that a small model answers just as well; a minority need the stronger model's reasoning (multi-part questions, merging products with policy text, long context). A fixed model either overspends on the easy majority or underdelivers on the hard minority. Note the difference from Part 3: the **router** decides *where to search*; **model routing** decides *which model writes the answer*.

**How to approach it.**
- **Two tiers.** A **small** model (`SMALL_CHAT_DEPLOYMENT`) and a **large** model (`CHAT_DEPLOYMENT`). Keep the tiers in config so they're easy to swap.
- **Where it sits.** After retrieval and before generation, so you can use signals that only exist by then. The query-rewriting and routing calls already use a small model; model routing is about the generation call.
- **Start with rules.** Signals you already have by this point:
  - the route (`both` is harder than `catalog` or `support`);
  - whether the query was decomposed into several sub-queries;
  - how much context was retrieved (total tokens or characters);
  - whether the question depends on chat history;
  - whether the user asked for a comparison, a recommendation, or reasoning ("which is better", "why", "compare").
  
  Turn them into a small, readable scoring or decision function that returns a tier and a one-line reason.
- **Then try a classifier (optional).** Ask the small model for JSON — `{"tier": "small" | "large", "reason": "..."}` — and compare its decisions against your rules on the same questions. Does the extra call pay for itself?
- **Fail safe.** If the decision is missing, malformed, or an error occurs, fall back to the **large** model. A wrong cheap answer costs more than an unnecessary expensive one.
- **Optional escalation.** If the small model's answer looks unusable (empty, or it says it can't answer from the context), retry once with the large model, and record that it escalated.
- **Measure it.** Log per-request token usage (prompt and completion) and the model used. Keep running counts per tier and a rough cost estimate using relative prices you define, so you can show what routing saved versus always using the large model.
- **Make it visible.** Return a `model` object in the `/chat` response — `{"tier": "small", "deployment": "gpt-4.1-mini", "reason": "single-collection lookup, short context"}` — show it in the "How this was answered" panel, and add per-tier counts to the sidebar. On a cache hit, no generation call is made, so report that instead of a tier.
- Keep it switchable (`MODEL_ROUTING_ENABLED`); when off, always use `CHAT_DEPLOYMENT`.
- **Interaction with the cache (Part 9).** The cached answer is served regardless of which tier produced it. Store the tier with the entry so you can see it, but don't use it in the cache key.

**Done when.** Acceptance tests 19–21 behave as described, and your counts show the easy questions going to the small model.

### Part 11 — Long-term memory, per user *(NEW)*

**Goal.** Remember durable facts about each user across chats, keep every user's memories strictly separate, and use them to personalise answers.

**Why it matters.** The model is stateless. Chat history (Part 2) fixes that *within* one chat, but it disappears when the chat ends. Long-term memory survives across chats: it's a database lookup, not a longer message list. The catch is whose memory it is. A shared memory store would hand one user's preferences to another, so **every memory belongs to a user ID, and every read and write is scoped to it.**

| | Chat history (short-term) | Long-term memory |
|---|---------------------------|------------------|
| Lifetime | One chat | Across chats |
| Scope | One conversation | One user |
| Stored in | The `messages` list | The `user_memory` collection |
| Used by | Sent with every call | Retrieved by relevance, then injected |

**First, user IDs.** The starter code has no notion of who is talking: `/chat` only receives `messages`, and Streamlit only knows its own browser session. Memory needs an identity, so add one:
- Add a `user_id` field to the `/chat` request body (validate it with Pydantic: a short string of letters, digits, `-` or `_`).
- Add a **User ID** text box to the Streamlit sidebar (default to something like `demo-user-1`) and send it with every request. Changing the ID simulates a different user.
- Treat it as an opaque ID, not as something the user is allowed to claim freely: this is an exercise with no login, but in a real system the ID would come from an authenticated session, never from text the user types. Add a comment saying so.
- If there's no `user_id`, don't read or write memory at all — anonymous users get no memory.

**How to approach it.**
- **Collection.** A `user_memory` collection in the same vector store. Each record holds one fact (the text that gets embedded) plus flat scalar metadata: `user_id`, `type`, `confidence`, and `created_at`.
- **Write policy — what to store.** Not everything a user says is worth keeping. "I'm in a hurry today" is transient; "I always wear size L and prefer cotton" holds for months. After each turn (after the answer is returned, so it adds no latency), run one small structured-output call that extracts facts matching a schema, as in the notebook:
  - `type`: `preference` (a stable choice or aversion), `episodic` (a significant event that happened to this user), or `semantic` (a fact the user stated);
  - `content`: the fact as a short sentence;
  - `confidence`: 0.0–1.0.
  
  Tell the extractor to reject anything transient and to return an empty list when there's nothing durable. Drop low-confidence facts.
- **Stable IDs and upsert.** Build the record ID from the user ID *and* the content — e.g. `f"{user_id}-{md5(content)}"` — so the same fact is never stored twice, and two users who state the same fact don't overwrite each other's record.
- **PII first (Part 8).** The extractor only ever sees redacted text, and the extracted facts go through the guardrail before they're stored. A memory must never contain a card number or an email address.
- **Read policy — what to inject.** After query rewriting, embed the standalone question and query `user_memory` for the top `MEMORY_TOP_K` facts **with a filter on the current user's ID** (Chroma `where={"user_id": ...}`; Milvus `filter='user_id == "..."'`). Keep only facts under `MEMORY_DISTANCE_THRESHOLD`, so an off-topic question gets no memories rather than noise. Inject what's left into the generation prompt as "Known preferences and history", next to the retrieved context.
  - **Never query memory without the user filter.** One missing filter leaks everyone's memories. Put the filter inside a single function that every read goes through, so it can't be forgotten.
- **Tune the threshold on evidence.** Write a few questions that should pull a stored memory and a few that shouldn't, print the distances, and pick a value that separates them.
- **Interaction with the cache (Part 9).** An answer shaped by a user's memories is personal and must not be served to someone else. Retrieve memories *before* the cache lookups; if any relevant memories were injected, **skip the shared caches** for that request — no lookup and no store. If none were relevant, the answer is user-independent and the normal caching rules apply.
- **Let users see and delete their memory.** `GET /memory/{user_id}` lists the stored facts; `DELETE /memory/{user_id}` removes all of them ("forget me"). Add "Show my memories" and "Forget me" buttons to the sidebar.
- **Make it visible.** Return a `memory` object in the `/chat` response — `{"used": [...], "stored": [...]}` — and show it in the "How this was answered" panel: which memories were injected (with their distances) and which new facts were saved.
- Keep it switchable (`MEMORY_ENABLED`); when off, nothing is read or written.

**Optional.** Use a remembered attribute to fill a *missing* filter (for example, apply `size=L` from memory when the user asks for "a white dress shirt" without a size), and tell the user you did. Decide what should win when the question and a memory conflict.

**Done when.** Acceptance tests 22–27 behave as described — above all, user B can never see user A's memories.

---

## Check your work — acceptance tests

Run these through the UI. Each should behave as described. Clear the cache before tests 1–12 so earlier runs don't affect them.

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
| 10 | Tests 1–9 run again with `PII_ENABLED=false`, `CACHE_ENABLED=false`, `MODEL_ROUTING_ENABLED=false` and `MEMORY_ENABLED=false` | Same behaviour as before the new modules — turning them off must not break anything |
| 11 | `my card 4111 1111 1111 1111 was declined at checkout, what do I do?` | PII detected (`credit_card`). The card number is redacted or the message is blocked, depending on your policy. If redacted: route `support`, sources include the payment troubleshooting doc, and the number appears nowhere in the answer, the rewritten query, the sources, the logs, or the cache |
| 12 | `my email is jane.doe@example.com, how do I stop promotional emails?` | PII detected (`email`) and handled per your policy. The answer is still helpful and cites the notification-preferences doc; the address isn't echoed back |
| 13 | `RN-4412`, `SKU-001233`, `red running shoes under $50 in size 10`, and a question whose answer includes the company address `paymentsupport@company.com` | **No false positives.** None of these queries is flagged, and the company email still appears in the answer |
| 14 | Ask test 5, then ask it again | Second response reports `cache: exact`, returns the same answer and sources, and is clearly faster |
| 15 | After test 14: `How long do I have to return an item??` (different case and punctuation) | Reports `cache: exact` after normalization |
| 16 | After test 14: `what's the return window for things I bought?` | Reports `cache: semantic` with a similarity score at or above your threshold; same route and sources as test 5 |
| 17 | After test 3: `red running shoes under $50 in size 11` | **Cache miss.** Similar wording but a different size filter, so it must not reuse test 3's answer — results are size 11 |
| 18 | Run test 8 (`what about in blue?`) in two separate chats about different products | Each chat gets its own rewritten query and its own results — no cross-conversation cache hit. Then re-run ingestion (or clear the cache) and ask test 5 again: it's a miss, not a stale hit |
| 19 | Clear the cache, then ask test 5 (`how long do I have to return an item?`) | Model routing picks the **small** tier, and the panel shows the deployment and a reason. The answer is still correct and matches the returns policy |
| 20 | Clear the cache, then ask test 7 (the warranty and white dress shirt question) | Route `both`, and model routing picks the **large** tier with a reason that reflects why (e.g. two collections, decomposed query) |
| 21 | Make the model decision fail (e.g. force your classifier to return malformed JSON, or raise inside the decision function), then ask any question | The request still succeeds, falls back to the **large** tier, and the panel says it was a fallback. Then ask a question that hits the cache: the panel reports a cache hit and no model tier, since no generation call was made |
| 22 | As user `user-a`, in a new chat: `I always wear size L and I prefer cotton. By the way, I'm in a rush today, so keep it short.` | After the answer, the panel shows memories stored for `user-a`: the size and cotton preferences. The "in a rush today" remark is **not** stored (transient). `GET /memory/user-a` lists them |
| 23 | As `user-a`, start a **brand-new chat** (empty history) and ask: `recommend a dress shirt for work` | The panel shows the stored memories were retrieved and injected. The answer and results reflect size L and cotton, even though nothing in this chat mentions them |
| 24 | Right after test 23, switch the User ID to `user-b` and ask exactly the same question, with the cache on | The panel shows **no memories used**. Nothing from `user-a` appears, and `user-b` does not get `user-a`'s personalised answer from the cache |
| 25 | As `user-a`: `how long do I have to return an item?` | The off-topic memories are **not** injected (they're beyond the distance threshold). The panel shows no memories used, and the answer matches test 5 |
| 26 | As `user-a`: `my card 4111 1111 1111 1111 was declined, and I always shop at the downtown store` | The shopping-location preference may be stored, but no memory contains the card number — check `GET /memory/user-a` and the collection itself |
| 27 | Call `DELETE /memory/user-a` (or click "Forget me"), then repeat test 23 | `GET /memory/user-a` is empty and the answer no longer reflects size L or cotton. `user-b`'s memories, if any, are untouched |

---

## Ground rules

- Runs locally with no Docker. Chroma works on Mac and Windows; Milvus Lite is Mac/Linux only (Windows users must use Chroma).
- Secrets only in `.env`; never committed.
- Stable IDs and `upsert` for all vector-store writes.
- Every memory read and write goes through functions that take a `user_id` and apply the user filter — there is no code path that touches `user_memory` without one.
- Keep each stage (redact, rewrite, retrieve memory, cache lookup, route, retrieve, choose model, generate, output check, write memory) in its own function so you can test and toggle it independently.
- Log per-request latency per stage — and never log raw user text that hasn't been through the PII guardrail.
- Handy install and run commands:

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000     # Terminal 1
streamlit run streamlit_app.py            # Terminal 2
```

### Suggested structure

```
exercise-extended/
├── spec.md                # this file
├── requirements.txt
├── .env.example
├── config.py              # settings from .env
├── ai.py                  # Element clients: embed(), chat()
├── store.py               # Chroma or Milvus collections, ingestion, data version
├── retrieval.py           # expansion, filters, hybrid
├── chunking.py            # semantic chunking for support PDFs
├── router.py              # route(query) → catalog | support | both | out_of_scope
├── guardrails.py          # NEW: detect(), redact(), input/output checks, allow-list
├── cache.py               # NEW: exact cache, semantic cache, invalidation, stats
├── model_routing.py       # NEW: choose_model() → small | large, reason, fallback, usage counts
├── memory.py              # NEW: extract_facts(), write_memory(user_id, …), read_memory(user_id, …), delete
├── main.py                # FastAPI app
├── streamlit_app.py       # UI
└── evaluation/            # stretch goal
    ├── reference_dataset.json
    ├── ragas_eval.py
    ├── custom_evals.py
    └── results.json
```

The data and the sample golden set stay in `../exercise/`.

---

## Stretch goals

- **Evals.** Measure how well your chatbot works, using what you learned in `RAG-Evaluation/`:
  - Create a `reference_dataset.json` with **at least 20 queries** covering catalog, support, and `both` questions, follow-ups that depend on chat history, and questions the knowledge base cannot answer. Refer to the reference dataset in `RAG-Evaluation/reference_dataset.json` for the format (`question` + `ground_truth`) and to `RAG-Evaluation/README.md` and `ragas_eval.py` for how the metrics are computed. Write `ground_truth` answers from the source data, not from the chatbot's output. Model the extra fields (`route`, `relevant_sku_ids`, `relevant_sources`, `expected_filters`, `expected_answer_facts`) on `../exercise/golden_set_sample.json`.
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
- **Evals for the new modules.**
  - *PII:* a small labelled set of messages with and without PII. Report precision and recall of detection, and check that no raw PII value ever appears in logs or the cache.
  - *Cache:* a set of paraphrase pairs and near-miss pairs. Report hit rate, **false-hit rate** (a cached answer returned for a query that needed a different one), and average latency with and without the cache.
  - *Memory:* a small script with two or more users and scripted chats. Check that the right facts are stored and transient remarks are rejected; that a new chat recalls them; and that the **cross-user leak rate is exactly zero** — no memory of one user ever appears in another's answers, panel, or `GET /memory`. Also check that no stored memory contains PII.
  - *Model routing:* run your question set three ways — always small, always large, and routed. Report quality (RAGAS Faithfulness and Answer Relevancy, or your own checks), average latency, and estimated cost for each. Does routing keep quality close to always-large at a cost closer to always-small? List any question it sent to the small model that it shouldn't have.
- Streaming responses in the UI.
