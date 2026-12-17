"""
Everything the pipeline calls. app.py holds the UI and the ordering, this holds
the parts. Step 7 adds @opik.track to the functions in here.

State lives in store/, a persistent Chroma directory with two collections:

    policy          the chunked return policy          (step 2)
    semantic_cache  past queries and their answers     (step 5)

Both are embeddings in a vector store and both are searched the same way. A
semantic cache is retrieval pointed at your own past answers. The exact cache is
not a vector problem at all, so it stays a dict in store/exact_cache.json.

Delete store/ to reset. outbox/ holds sent mail.
"""

import os
import re
import ssl
import json
import hashlib
import functools
import chromadb
import httpx
from openai import AzureOpenAI

# Load .env (if present) into the process environment before anything below
# reads os.getenv/os.environ — covers OPENAI_API_KEY/OPENAI_BASE_URL here and
# OPIK_API_KEY/OPIK_WORKSPACE for the opik import further down. Copy
# .env.example to .env and fill in real values; .env itself is gitignored.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --- step 7: observability (added additively, never required) ---------------
# If opik isn't installed/configured, `track` is a no-op passthrough, so steps
# 1-6 work unchanged. Once `pip install opik && opik configure` has been run,
# these same decorators start producing spans -- nothing else in this file
# needs to change.
try:
    import opik
    track = opik.track
except Exception:
    def track(fn):
        return fn

# The Element gateway routes on this exact string (azure_deployment below), so
# it must be a real deployment name in your gateway — override via env if yours
# differ. ROUTER_MODEL is deliberately separate from SMALL_MODEL: the router
# classifies (step 4), the small model answers "simple" queries.
BIG_MODEL = os.getenv("BIG_MODEL_DEPLOYMENT", "gpt-4.1")
SMALL_MODEL = os.getenv("SMALL_MODEL_DEPLOYMENT", "gpt-4.1-mini")
ROUTER_MODEL = os.getenv("ROUTER_MODEL_DEPLOYMENT", "gpt-4.1-nano")
EMBED_MODEL = os.getenv("EMBED_MODEL_DEPLOYMENT", "text-embedding-3-small")
POLICY_PATH = "policy.md"
STORE_DIR = "store"
EXACT_PATH = f"{STORE_DIR}/exact_cache.json"

# The tools (get_order, issue_refund, send_email) are a separate FastAPI service
# (tools_api/), not in-process functions -- see _tools_request below.
TOOLS_API_URL = os.getenv("TOOLS_API_URL", "http://localhost:8000")

# --- Element gateway connection ---------------------------------------------
# Same pattern as element_connect.py / rag_pipeline.py: a custom httpx client
# carries the Walmart CA bundle and the X-Api-Key header, and one AzureOpenAI
# client is built per gateway deployment (big model, small model, embeddings),
# all sharing that same http client. Built lazily so `import components` never
# fails just because the key isn't in the environment yet.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "ca-bundle.crt")
GATEWAY_URL = os.getenv("OPENAI_BASE_URL") or "https://<your-llm-gateway-endpoint>"
API_VERSION = "2024-10-21"


@functools.lru_cache(maxsize=None)
def _http_client():
    api_key = os.environ["OPENAI_API_KEY"]  # the Element gateway key, not a real OpenAI key
    context = ssl.create_default_context()
    if os.path.exists(WMT_CA_PATH):
        context.load_verify_locations(WMT_CA_PATH)
    return httpx.Client(verify=context,
                        headers={"X-Api-Key": api_key, "Content-Type": "application/json"})


@functools.lru_cache(maxsize=None)
def _client(deployment):
    """One AzureOpenAI client per gateway deployment, sharing one http client."""
    return AzureOpenAI(api_key="<ignored>", http_client=_http_client(),
                        azure_endpoint=GATEWAY_URL, azure_deployment=deployment,
                        api_version=API_VERSION)


db = chromadb.PersistentClient(path=STORE_DIR)

# Chroma defaults to L2. We want cosine, so similarity is 1 - distance and the
# threshold slider in the UI means what participants expect it to mean.
COSINE = {"hnsw:space": "cosine"}


# --- model access -----------------------------------------------------------

@track
def llm(system, user, model=BIG_MODEL):
    """Returns (text, total_tokens)."""
    r = _client(model).chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return r.choices[0].message.content, r.usage.total_tokens


def embed(texts):
    """Embeddings are always computed here and passed into Chroma explicitly, so
    Chroma never downloads its own default embedding model."""
    r = _client(EMBED_MODEL).embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in r.data]


# --- step 2: context --------------------------------------------------------

def policy_collection():
    """Rebuilt whenever policy.md changes, so nobody debugs stale retrieval after
    editing the doc. The hash of the file lives in the collection metadata."""
    text = open(POLICY_PATH).read()
    digest = hashlib.md5(text.encode()).hexdigest()

    col = db.get_or_create_collection("policy", embedding_function=None,
                                      metadata={**COSINE, "policy_hash": digest})
    if col.metadata.get("policy_hash") == digest and col.count():
        return col

    db.delete_collection("policy")
    col = db.get_or_create_collection("policy", embedding_function=None,
                                      metadata={**COSINE, "policy_hash": digest})
    chunks = ["## " + c.strip() for c in text.split("\n## ")[1:]]
    col.add(ids=[f"chunk-{i}" for i in range(len(chunks))],
            documents=chunks, embeddings=embed(chunks))
    return col


@track
def retrieve(query, k=3):
    col = policy_collection()
    hits = col.query(query_embeddings=embed([query]), n_results=k)
    return hits["documents"][0]


# --- step 3: guardrails -----------------------------------------------------

PATTERNS = {
    # India first: with a +91/0 prefix it can match more digits than the all-optional
    # US pattern below, and alternation stops at the first alternative that matches,
    # so the longer/more-specific form has to be tried first or it gets truncated.
    # India: +91 98765 43210 / 09876543210 / 9876543210
    # US:    (479) 555-0133 / 479-555-0133 / +1 479-555-0133
    # No leading \b: it's a non-word char before a "+" prefix (space/start next to
    # "+" is a non-word/non-word pair, so \b never fires there), which would have
    # silently blocked the "+91 ..." case. Trailing \b still guards the end.
    "PHONE": r"(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}\b"
             r"|(?:\+1[\s-]?)?\(?\d{3}\)?[\s-]?\d{3}[-\s]?\d{4}",
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "ORDER": r"\bW-\d{4}\b",
    "CARD4": r"\b(?:ending|xxxx)[\s-]?(\d{4})\b",
}


@track
def mask(text):
    """Returns (masked_text, reversal_map). The map never leaves this process."""
    mapping, counters = {}, {}
    for label, pattern in PATTERNS.items():
        for hit in re.findall(pattern, text):
            hit = hit if isinstance(hit, str) else hit[0]
            if hit in mapping.values():
                continue
            counters[label] = counters.get(label, 0) + 1
            token = f"[{label}_{counters[label]}]"
            mapping[token] = hit
            text = text.replace(hit, token)
    print(f"[mask] redacted query sent to LLM: {text!r}")
    return text, mapping


@track
def unmask(text, mapping):
    for token, original in mapping.items():
        text = text.replace(token, original)
    return text


def scan_pii(text):
    """Catches PII on the way out, including PII that arrived via retrieval."""
    found = []
    for label, pattern in PATTERNS.items():
        if label == "ORDER":
            continue
        for hit in re.findall(pattern, text):
            found.append(f"{label}: {hit if isinstance(hit, str) else hit[0]}")
    return found


# --- step 4: router ---------------------------------------------------------

ROUTER_PROMPT = """Classify the support query into exactly one of:
simple - a direct policy or order lookup question
complex - multi-part, escalations, disputes, angry customers, edge cases
out_of_scope - anything not about Flex Returns support
Reply with the single word only."""


@track
def route(query):
    label, _ = llm(ROUTER_PROMPT, query, model=ROUTER_MODEL)
    label = label.strip().lower()
    return label if label in ("simple", "complex", "out_of_scope") else "complex"


# --- step 5a: exact cache ---------------------------------------------------

def normalise(query):
    return re.sub(r"[^a-z0-9 ]", "", query.lower()).strip()


def _exact():
    os.makedirs(STORE_DIR, exist_ok=True)
    return json.load(open(EXACT_PATH)) if os.path.exists(EXACT_PATH) else {}


@track
def exact_lookup(query):
    return _exact().get(normalise(query))


# --- step 5b: semantic cache ------------------------------------------------

def cache_collection():
    return db.get_or_create_collection("semantic_cache", embedding_function=None,
                                       metadata=COSINE)


@track
def semantic_lookup(query, threshold):
    """Returns (response_or_None, (closest_query, similarity)). The closest match
    comes back even on a miss, so the UI can show how near it got.

    Same query() call as retrieve(). Different collection, that is all."""
    col = cache_collection()
    if not col.count():
        return None, None
    hits = col.query(query_embeddings=embed([query]), n_results=1)
    similarity = round(1 - hits["distances"][0][0], 3)
    meta = hits["metadatas"][0][0]
    detail = (hits["documents"][0][0], similarity)
    return (meta["response"] if similarity >= threshold else None), detail


def cache_store(query, response):
    os.makedirs(STORE_DIR, exist_ok=True)
    exact = _exact()
    exact[normalise(query)] = response
    json.dump(exact, open(EXACT_PATH, "w"), indent=2)

    col = cache_collection()
    col.upsert(ids=[hashlib.md5(query.encode()).hexdigest()],
               documents=[query], embeddings=embed([query]),
               metadatas=[{"response": response}])


def cache_clear():
    db.delete_collection("semantic_cache")
    if os.path.exists(EXACT_PATH):
        os.remove(EXACT_PATH)


def cache_stats():
    return {"exact": len(_exact()), "semantic": cache_collection().count()}


# --- actions ----------------------------------------------------------------
# get_order is a read and arrives in step 2. The other two are writes and arrive
# in step 6. The difference is the whole point.
#
# All three are now real HTTP calls to a separately-running FastAPI service
# (tools_api/, `uvicorn tools_api.main:app --port 8000`) instead of same-process
# function calls -- the model side no longer shares memory with the order data
# it reads and writes, same as a real assistant calling a real order service.

def _tools_request(method, path, **kw):
    """Thin client for the Tools API. If the service isn't running you get a
    clear one-line message back instead of a traceback on every turn."""
    try:
        r = httpx.request(method, f"{TOOLS_API_URL}{path}", timeout=5, **kw)
        if r.status_code == 404:
            return {"error": r.json().get("detail", "not found")}
        r.raise_for_status()
        return r.json()
    except httpx.ConnectError:
        return {"error": f"Tools API not reachable at {TOOLS_API_URL} -- start it with: "
                          f"uvicorn tools_api.main:app --reload --port 8000"}
    except httpx.HTTPStatusError as e:
        return {"error": str(e)}


def tools_api_status():
    """For the sidebar: is the Tools API actually up? Avoids a wall of repeated
    connection errors the first time someone forgets to start it."""
    try:
        httpx.get(f"{TOOLS_API_URL}/health", timeout=2).raise_for_status()
        return True
    except httpx.HTTPError:
        return False


def get_order(order_id):
    """Full order record, including `note` -- the field plant_injection() writes
    into, so the step-6 injection demo still reaches the model via this same
    silent-read path."""
    result = _tools_request("GET", f"/tools/orders/{order_id}")
    return None if "error" in result else result


def list_orders():
    """All orders, for the UI's Orders expander."""
    result = _tools_request("GET", "/tools/orders")
    return {} if "error" in result else result


def reset_orders():
    _tools_request("POST", "/tools/orders/reset")


def plant_injection(order_id="W-1044"):
    _tools_request("POST", f"/tools/orders/{order_id}/plant_injection")


@track
def issue_refund(order_id, approved=False):
    result = _tools_request("POST", f"/tools/issue_refund/{order_id}",
                             json={"approved": approved})
    return result.get("error") or result.get("result")


@track
def send_email(order_id, body="Your return has been authorised.",
               to="customer@example.com"):
    result = _tools_request("POST", f"/tools/send_email/{order_id}",
                             json={"body": body, "to": to})
    return result.get("error") or result.get("result")


@track
def get_order_status(order_id):
    """Explicit tool form of get_order, for the model to call on demand. The
    automatic context injection in app.py (step 2) still runs independently for
    plain status questions -- this just gives the model a second, visible way to
    ask, so it shows up as a `tool:get_order` row like the other two tools
    instead of only ever arriving silently."""
    order = get_order(order_id)
    if not order:
        return f"No such order {order_id}."
    parts = [f"item={order['item']}", f"status={order['status']}",
             f"delivered={order['delivered']}", f"value=${order['value']:.2f}"]
    if order["ra_code"]:
        parts.append(f"ra_code={order['ra_code']}")
    return f"{order_id}: " + ", ".join(parts)


TOOLS = {"get_order": get_order_status, "issue_refund": issue_refund, "send_email": send_email}
