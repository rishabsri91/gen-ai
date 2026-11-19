"""
Web Search Tool — Element LLM Gateway (Responses API)
======================================================
Calls the Azure OpenAI Responses API through Walmart's Element gateway
with the web_search_preview built-in tool enabled.

The Responses API lives at its own endpoint (NOT the legacy /v1/openai task path):
    POST /wmtllmgateway/v1/responses?api-version=preview

Two usage modes are shown:
  1. REST API  — raw requests, full visibility into the wire format
  2. OpenAI SDK — cleaner, uses openai.OpenAI with a custom base_url

Run:
    pip3 install -r requirements.txt
    python3 web_search_tool.py
"""

import os
import ssl
from pathlib import Path

from dotenv import load_dotenv

# ─── SETUP ────────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "ca-bundle.crt")

GATEWAY_BASE = "https://<your-llm-gateway-endpoint>"
API_VERSION = "preview"

load_dotenv(Path(__file__).with_name(".env"))

# SSL env vars picked up by requests / anthropic / google-genai
os.environ["SSL_CERT_FILE"] = WMT_CA_PATH
os.environ["REQUESTS_CA_BUNDLE"] = WMT_CA_PATH

# ─── CONFIGURE HERE ───────────────────────────────────────────────────────────
# Edit these values, then run: python3 web_search_tool.py

MODEL = "gpt-5.6-luna"          # e.g. gpt-4o, gpt-4o-mini, gpt-4.1
#QUERY = "What are the recent developments over the last month in the world of AI"
QUERY = "What is the current Walmart share price. How has it moved in the last 6 months."


# ─── OPENAI SDK ───────────────────────────────────────────────────────────────

def demo_sdk(api_key: str, query: str, model: str) -> None:
    """Call the Responses API with web search via the openai Python SDK."""
    import httpx
    from openai import OpenAI

    print("\n" + "=" * 64)
    print("Mode: OpenAI SDK (openai.OpenAI + httpx)")
    print("=" * 64)

    ssl_context = ssl.create_default_context()
    ssl_context.load_verify_locations(WMT_CA_PATH)

    # Use the standard OpenAI client (not AzureOpenAI) because the Element
    # Responses endpoint mirrors the OpenAI API path (/v1/responses), not the
    # Azure deployment path (/openai/deployments/{name}/responses).
    client = OpenAI(
        api_key="<ignored>",
        base_url=f"{GATEWAY_BASE}/v1",
        default_headers={"X-Api-Key": api_key},
        default_query={"api-version": API_VERSION},
        http_client=httpx.Client(verify=ssl_context),
    )

    print(f"Model : {model}")
    print(f"Query : {query}\n")

    response = client.responses.create(
        model=model,
        input=query,
        tools=[{"type": "web_search_preview"}],
    )

    _print_sdk_response(response)


# ─── OUTPUT HELPERS ───────────────────────────────────────────────────────────

def _print_sdk_response(response) -> None:
    """Parse and pretty-print an openai SDK Response object."""
    print("\n─── ANSWER " + "─" * 53)
    # output_text is a convenience property that concatenates all text blocks
    print(response.output_text)

    # Surface citations from output items
    citations = []
    for item in response.output:
        if hasattr(item, "content"):
            for block in item.content:
                if hasattr(block, "annotations"):
                    for ann in block.annotations:
                        if getattr(ann, "type", "") == "url_citation":
                            citations.append({
                                "title": getattr(ann, "title", ""),
                                "url": getattr(ann, "url", ""),
                            })

    if citations:
        print("\n─── SOURCES " + "─" * 52)
        for i, c in enumerate(citations, 1):
            title = c["title"] or "(no title)"
            print(f"  [{i}] {title}")
            print(f"       {c['url']}")

    usage = getattr(response, "usage", None)
    if usage:
        print(f"\n─── USAGE ─────────────────────────────────────────────────")
        print(f"  input_tokens  : {getattr(usage, 'input_tokens', 'n/a')}")
        print(f"  output_tokens : {getattr(usage, 'output_tokens', 'n/a')}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def get_api_key() -> str:
    api_key = os.getenv("ELEMENT_API_KEY")
    if not api_key:
        raise RuntimeError("ELEMENT_API_KEY is not set. Add it to prompt-engineering/.env or your environment.")
    return api_key


def main() -> None:
    try:
        demo_sdk(get_api_key(), QUERY, MODEL)
    except Exception as exc:
        print(f"\n✗ ERROR: {exc}")
        raise SystemExit(1)

    print("\n" + "=" * 64)
    print("Done.")
    print("=" * 64)


if __name__ == "__main__":
    main()
