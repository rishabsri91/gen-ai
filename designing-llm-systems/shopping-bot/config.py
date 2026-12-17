"""
Central config — loads .env and exposes settings used across the app.

Mirrors the auth pattern from improving-rag/advanced_rag_shopping.ipynb
(WMT_LLM_API_KEY / WMT_LLM_ENDPOINT / WMT_CA_BUNDLE via the Element Gateway),
not the AZURE_OPENAI_* pydantic-settings pattern used in ../RAG-Chatbot —
this app talks to the same gateway the notebook already validated.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(".env", override=False)

BASE_DIR = Path(__file__).parent
SESSION_DIR = BASE_DIR / "session-data"
SESSION_DIR.mkdir(exist_ok=True)

CATALOG_PATH = BASE_DIR / "catalog.jsonl"
GOLDEN_SET_PATH = BASE_DIR / "golden_set.json"
EMBEDDING_CACHE_PATH = SESSION_DIR / "embeddings_cache.pkl"

CHROMA_PATH = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "shopping_card"  # richer product-card embeddings (M1)

for _v in ["WMT_LLM_API_KEY", "WMT_LLM_ENDPOINT", "WMT_CA_BUNDLE"]:
    if not os.environ.get(_v):
        raise EnvironmentError(f"Missing {_v} — add it to your .env file")

WMT_LLM_API_KEY = os.environ["WMT_LLM_API_KEY"]
WMT_LLM_ENDPOINT = os.environ["WMT_LLM_ENDPOINT"]
WMT_CA_BUNDLE = os.environ["WMT_CA_BUNDLE"]

EMBEDDING_DEPLOYMENT = "text-embedding-3-small"
CHAT_DEPLOYMENT = "gpt-4.1@2025-04-14"
CHAT_MODEL = "gpt-4.1"
API_VERSION = "2024-10-21"

# Retrieval knobs
CANDIDATE_K = 30      # candidates pulled per sub-query before RRF fusion
TOP_K = 5             # final results shown to the user
RRF_K = 60            # Milvus's default RRF constant — kept for parity with the notebook
