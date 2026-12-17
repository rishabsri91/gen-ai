"""
LLM + embedding clients, plus disk-cached embed() and llm() helpers.

embed() uses the exact SHA-256 disk-cache pattern from the notebook
(improving-rag/advanced_rag_shopping.ipynb, cell f0481630) — and points at
the SAME cache file copied from that folder, so every "card" text is
already a cache hit. Building the Chroma collection costs zero new
embedding API calls.

llm() adds a cache the notebook did NOT have: expand_query/decompose_query/
extract_filters call the LLM on every invocation with no caching, which is
both wasteful and a source of nondeterminism (two calls to the same prompt
can yield different JSON, occasionally producing a bogus filter that zeroes
out retrieval — this bit us in the notebook: identical retrieve_hybrid(query)
calls returned 5 results once and 0 the next). Caching by (messages, model)
hash makes the same query always resolve to the same filters/expansions
within a session.
"""
import hashlib
import pickle
import ssl

import httpx
import numpy as np
from openai import AzureOpenAI

import config

_ssl_ctx = ssl.create_default_context()
_ssl_ctx.load_verify_locations(config.WMT_CA_BUNDLE)
_http = httpx.Client(verify=_ssl_ctx, headers={
    "X-Api-Key": config.WMT_LLM_API_KEY,
    "Content-Type": "application/json",
})

embedding_client = AzureOpenAI(
    api_key="<ignored>", http_client=_http,
    azure_endpoint=config.WMT_LLM_ENDPOINT,
    azure_deployment=config.EMBEDDING_DEPLOYMENT,
    api_version=config.API_VERSION,
)
chat_client = AzureOpenAI(
    api_key="<ignored>", http_client=_http,
    azure_endpoint=config.WMT_LLM_ENDPOINT,
    azure_deployment=config.CHAT_DEPLOYMENT,
    api_version=config.API_VERSION,
)

# ── Embedding cache (SHA-256 of text -> vector) ──────────────────────────────
_embed_cache = (
    pickle.load(open(config.EMBEDDING_CACHE_PATH, "rb"))
    if config.EMBEDDING_CACHE_PATH.exists() else {}
)


def embed(texts, batch_size=100):
    hashes = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    misses = [i for i, h in enumerate(hashes) if h not in _embed_cache]
    for s in range(0, len(misses), batch_size):
        idx = misses[s:s + batch_size]
        resp = embedding_client.embeddings.create(
            input=[texts[i] for i in idx], model=config.EMBEDDING_DEPLOYMENT)
        for j, e in enumerate(resp.data):
            _embed_cache[hashes[idx[j]]] = np.array(e.embedding, dtype=np.float32)
    if misses:
        pickle.dump(_embed_cache, open(config.EMBEDDING_CACHE_PATH, "wb"))
    return np.array([_embed_cache[h] for h in hashes])


# ── Chat cache (hash of messages+max_tokens -> content string) ──────────────
_llm_cache_path = config.SESSION_DIR / "llm_cache.pkl"
_llm_cache = pickle.load(open(_llm_cache_path, "rb")) if _llm_cache_path.exists() else {}


def llm(messages, max_tokens=400):
    key = hashlib.sha256(
        repr((messages, max_tokens)).encode()
    ).hexdigest()
    if key in _llm_cache:
        return _llm_cache[key]
    r = chat_client.chat.completions.create(
        model=config.CHAT_MODEL, messages=messages,
        max_tokens=max_tokens, temperature=0)
    content = r.choices[0].message.content
    _llm_cache[key] = content
    pickle.dump(_llm_cache, open(_llm_cache_path, "wb"))
    return content
