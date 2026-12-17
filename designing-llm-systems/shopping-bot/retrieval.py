"""
The retrieval + generation pipeline — ports M1-M4 and M6 from
advanced_rag_shopping.ipynb into one combined function the chatbot calls
per turn. (M0 baseline and M5 LLM-rerank are intentionally not ported —
not in scope.)

  M1  richer product card embeddings  -> catalog.product_card_text(), store.py
  M2  query expansion + decomposition -> expand_query(), decompose_query()
  M3  attribute extraction -> filters -> extract_filters(), store.build_where()
  M4  hybrid dense + BM25 (RRF)       -> retrieve_hybrid()
  M6  grounded generation + dedup     -> deduplicate(), generate_grounded()

Plus one layer the notebook never needed, since it only ever ran standalone
demo queries: conversational query rewriting (rewrite_query()), which
resolves follow-ups like "what about size 9?" into a standalone query
("red running shoes under $50 in size 9") before retrieval runs. Without
this, retrieval only ever sees the raw fragment of the current turn and
silently drops constraints from earlier turns.

Three deliberate departures from the notebook (all flagged during the
notebook build session and applied here since this is meant to run as a
real chatbot, not a one-shot demo cell):

  1. Filter relax-retry. The notebook's retrieve_hybrid had no fallback when
     extract_filters()'s color/size/price filter matched nothing — it just
     returned []. Here, retrieve_hybrid() retries without price_max, then
     without any filter, before giving up.
  2. LLM response caching. expand_query/decompose_query/extract_filters hit
     the LLM on every call with no caching in the notebook — this caused
     two identical calls to retrieve_hybrid(same query) to occasionally
     return different results (one clean, one empty) because the LLM's
     filter-extraction call isn't perfectly deterministic even at
     temperature=0. ai.llm() now caches by prompt hash, so a given query
     resolves to the same filters/expansions for the life of the process.
  3. Conversational query rewriting (see rewrite_query() below) — new
     functionality, not a fix to something the notebook had.
"""
import json
import re

import ai
import catalog
import config
import store

_CODE_RE = re.compile(r"^[A-Za-z]{1,4}-?\d{2,6}$")


# ── Conversational query rewriting (not in the notebook — the notebook only
# ever ran single, standalone demo queries; this app is multi-turn) ─────────
def rewrite_query(query, history=None):
    """Turn a context-dependent follow-up ("what about size 9?") into a
    standalone, fully-specified query ("red running shoes under $50 in size
    9") before it ever reaches extract_filters/decompose_query/retrieve_hybrid.
    Without this, a follow-up like "size 9" alone would extract_filters()
    into just {"size": "9"} and drop the color/price constraints from
    earlier turns.

    Only prior USER turns are used as context — prior assistant answers
    contain SKU lists and prices that can leak into the rewrite as
    hallucinated constraints the shopper never stated. generate_grounded()
    still gets the full history (including assistant turns) separately, for
    conversational tone.

    Empty history short-circuits with zero LLM calls — a first-turn query is
    always already standalone.
    """
    user_turns = [h["content"] for h in (history or []) if h.get("role") == "user"]
    if not user_turns:
        return query

    convo = "\n".join(f"Shopper: {t}" for t in user_turns[-5:])
    content = ai.llm([
        {"role": "system", "content":
            "Rewrite the shopper's latest message into a standalone, "
            "fully-specified product search query, using the earlier turns "
            "for context (product type, color, size, price, etc.). Carry "
            "forward constraints from earlier turns unless the latest "
            "message clearly replaces one (e.g. 'in blue instead' replaces "
            "color; 'what about size 9' keeps everything else and only "
            "changes size). If the latest message is already standalone, "
            "return it unchanged. Return valid JSON only: "
            '{"rewritten_query": "..."}'},
        {"role": "user", "content": f"Earlier turns:\n{convo}\n\nLatest message: {query}"},
    ], max_tokens=100)
    try:
        data = json.loads(content[content.find("{"):content.rfind("}") + 1])
        rewritten = (data.get("rewritten_query") or "").strip()
        return rewritten or query
    except Exception:
        return query


# ── M2 — query understanding ─────────────────────────────────────────────────
def should_expand(query):
    """Skip expansion for short, code-like queries (e.g. 'RN-4412') — expanding
    an exact token adds noise instead of bridging vocabulary."""
    q = query.strip()
    return not bool(_CODE_RE.match(q.replace(" ", "")))


def expand_query(query, n=3):
    """Return [original_query, *n synonym/paraphrase variants]."""
    content = ai.llm([
        {"role": "system", "content":
            f"Generate {n} short alternate search phrasings for the shopper query "
            "that bridge casual language to retail/catalog vocabulary (e.g. "
            "'wedding' -> 'formal wear'). Return valid JSON only: "
            '{"variants": ["...", "...", "..."]}'},
        {"role": "user", "content": f"Query: {query}"},
    ], max_tokens=150)
    try:
        data = json.loads(content[content.find("{"):content.rfind("}") + 1])
        variants = [v for v in data.get("variants", []) if v]
        return [query] + variants[:n]
    except Exception:
        return [query]


def decompose_query(query):
    """Split a multi-intent query into separate sub-queries. Returns [query]
    unchanged when there's a single intent."""
    content = ai.llm([
        {"role": "system", "content":
            "If this shopper query asks for more than one distinct product type, "
            "split it into separate short search queries, one per product. "
            "If it's a single intent, return just the one query unchanged. "
            'Return valid JSON only: {"sub_queries": ["...", ...]}'},
        {"role": "user", "content": f"Query: {query}"},
    ], max_tokens=100)
    try:
        data = json.loads(content[content.find("{"):content.rfind("}") + 1])
        sub_qs = [s for s in data.get("sub_queries", []) if s]
        return sub_qs if sub_qs else [query]
    except Exception:
        return [query]


# ── M3 — attribute extraction -> filters ─────────────────────────────────────
def extract_filters(query):
    content = ai.llm([
        {"role": "system", "content":
            "Extract product filters as JSON. Keys: color(str), size(str), price_max(num). "
            "Omit missing keys. Return valid JSON only."},
        {"role": "user", "content": f"Query: {query}"},
    ], max_tokens=80)
    try:
        raw = json.loads(content[content.find("{"):content.rfind("}") + 1])
        return {k: v for k, v in raw.items() if k in ("color", "size", "price_max") and v}
    except Exception:
        return {}


def _passes_filters(p, filters):
    """Applied to BM25 candidates, which (unlike Chroma's dense search) have
    no built-in `where` clause — this keeps the hard-filter guarantee
    symmetric across both retrieval channels, matching what Milvus did by
    applying `expr` to both the dense AND sparse AnnSearchRequest."""
    attrs = p.get("attributes", {})
    if "color" in filters and str(attrs.get("color", "")).lower() != str(filters["color"]).lower():
        return False
    if "size" in filters and str(attrs.get("size", "")) != str(filters["size"]):
        return False
    if "price_max" in filters and float(p.get("price", 0)) > float(filters["price_max"]):
        return False
    return True


# ── M4 — hybrid dense + BM25, fused with RRF ─────────────────────────────────
def _rrf_fuse(rank_lists, k=config.RRF_K):
    scores = {}
    for ranked in rank_lists:
        for rank, sku in enumerate(ranked):
            scores[sku] = scores.get(sku, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def _attempt(query, filters, top_k, candidate_k):
    where = store.build_where(filters)
    sub_qs = decompose_query(query)
    multi = len(sub_qs) > 1

    rank_lists = []
    for sq in sub_qs:
        variants = [sq] if multi else (expand_query(sq) if should_expand(sq) else [sq])
        for variant in variants:
            q_vec = ai.embed([variant])[0]

            dense_hits = store.dense_search(q_vec, candidate_k, where=where)
            if dense_hits:
                rank_lists.append([sku for sku, _ in dense_hits])

            sparse_hits = store.bm25_search(variant, candidate_k * 3)
            sparse_hits = [
                (sku, s) for sku, s in sparse_hits
                if _passes_filters(catalog.catalog_by_sku.get(sku, {}), filters)
            ][:candidate_k]
            if sparse_hits:
                rank_lists.append([sku for sku, _ in sparse_hits])

    fused = _rrf_fuse(rank_lists)
    return [sku for sku, _ in fused[:top_k]]


def retrieve_hybrid(query, top_k=config.TOP_K, candidate_k=config.CANDIDATE_K):
    filters = extract_filters(query)
    filter_attempts = [filters]
    if "price_max" in filters:
        filter_attempts.append({k: v for k, v in filters.items() if k != "price_max"})
    if filters:
        filter_attempts.append({})

    for f in filter_attempts:
        result = _attempt(query, f, top_k, candidate_k)
        if result:
            return result
    return []


# ── M6 — dedup + grounded generation ────────────────────────────────────────
def deduplicate(sku_ids):
    seen, deduped, variants = {}, {}, {}
    for sku in sku_ids:
        p = catalog.catalog_by_sku.get(sku, {})
        key = p.get("brand", "") + "|" + p.get("subcategory", "") + "|" + p.get("title", "").split(",")[0]
        attrs = p.get("attributes", {})
        if key not in seen:
            seen[key] = sku
            deduped[sku] = True
            variants[sku] = []
        else:
            variants.setdefault(seen[key], []).append(f"{attrs.get('color', '')}/{attrs.get('size', '')}")
    return list(deduped), variants


def generate_grounded(query, sku_ids, variants=None, history=None):
    if not sku_ids:
        return "No matching products found in our catalog.", True
    variants = variants or {}
    lines = []
    for i, sku in enumerate(sku_ids, 1):
        p = catalog.catalog_by_sku.get(sku, {})
        v = " [also: " + ", ".join((variants.get(sku, []))[:3]) + "]" if variants.get(sku) else ""
        lines.append(
            f"{i}. SKU {sku} — {p.get('title', '?')} — ${p.get('price', 0):.2f}{v}\n"
            f"   {p.get('description', '')[:180]}"
        )

    messages = [
        {"role": "system", "content":
            "Walmart shopping assistant. ONLY recommend listed products. "
            "Always cite SKU ID. Refuse if nothing fits. Be concise."},
    ]
    for turn in (history or [])[-6:]:  # last 3 exchanges, keep the prompt bounded
        messages.append(turn)
    messages.append({
        "role": "user",
        "content": f"Question: {query}\n\nProducts:\n" + "\n\n".join(lines),
    })

    answer = ai.llm(messages, max_tokens=400)
    return answer, False


def answer(query, top_k=config.TOP_K, candidate_k=config.CANDIDATE_K, history=None):
    """Single entry point the chatbot calls per turn: rewrite -> M2+M3+M4
    retrieval, M6 dedup + grounded generation.

    The rewritten query drives retrieval (extract_filters/decompose_query/
    retrieve_hybrid) so follow-ups inherit prior constraints. generate_grounded
    still gets the shopper's ORIGINAL wording as "Question:" — answering the
    rewritten version instead would read as robotic on turns where the
    rewrite over-specifies what the shopper actually typed.

    Returns (answer_text, sku_ids, variants, rewritten_query).
    """
    rewritten = rewrite_query(query, history=history)
    candidates = retrieve_hybrid(rewritten, top_k=top_k * 4, candidate_k=candidate_k)
    deduped, var_map = deduplicate(candidates)
    final = deduped[:top_k]
    text, _refused = generate_grounded(query, final, var_map, history=history)
    return text, final, var_map, rewritten
