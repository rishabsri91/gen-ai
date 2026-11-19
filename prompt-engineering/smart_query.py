"""
Smart Query — Element LLM Gateway (Responses API)
==================================================
The model picks ONE tool based on the question:
  - get_store_hours / get_product_price / get_order_status  (internal stubs)
  - web_search_preview                                       (anything else)

Run:  python3 smart_query.py
"""

import json
import os
import ssl
from pathlib import Path

from dotenv import load_dotenv

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "ca-bundle.crt")
GATEWAY_BASE = "https://<your-llm-gateway-endpoint>"
API_VERSION  = "preview"
load_dotenv(Path(__file__).with_name(".env"))
os.environ["SSL_CERT_FILE"] = os.environ["REQUESTS_CA_BUNDLE"] = WMT_CA_PATH

# ─── CONFIGURE ────────────────────────────────────────────────────────────────

MODEL = "gpt-5.6-luna"

# Try these to see routing in action:
# QUERY = "What are the store hours for the Walmart in Austin?"   # → internal
# QUERY = "What is the price of Great Value whole milk?"          # → internal
# QUERY = "Who won the 2026 FIFA World Cup?"                      # → web search
#QUERY = "What are the store hours for the Walmart in Austin?"

QUERY = "What was Walmart's revenue in the previous quarter."


# ─── INTERNAL TOOL STUBS ──────────────────────────────────────────────────────

def get_store_hours(city: str) -> dict:
    db = {
        "austin":  {"weekdays": "6am–11pm", "weekends": "6am–11pm"},
        "dallas":  {"weekdays": "6am–midnight", "weekends": "6am–midnight"},
        "chicago": {"weekdays": "7am–10pm", "weekends": "7am–11pm"},
    }
    return db.get(city.lower(), {"error": "City not found"})

def get_product_price(product_name: str) -> dict:
    db = {
        "great value whole milk":  {"price": "$3.48", "unit": "gallon"},
        "great value large eggs":  {"price": "$4.68", "unit": "dozen"},
        "marketside fresh broccoli": {"price": "$1.98", "unit": "bunch"},
    }
    for k, v in db.items():
        if product_name.lower() in k:
            return {"product": k, **v}
    return {"error": "Product not found"}

def get_order_status(order_id: str) -> dict:
    db = {
        "WM-10023": {"status": "Delivered",        "date": "Aug 10, 2026"},
        "WM-10045": {"status": "Out for delivery", "date": "Aug 13, 2026"},
        "WM-10067": {"status": "Processing",       "date": "Expected Aug 15, 2026"},
    }
    return db.get(order_id.upper(), {"error": "Order not found"})

TOOLS = {
    "get_store_hours":   get_store_hours,
    "get_product_price": get_product_price,
    "get_order_status":  get_order_status,
}

# ─── TOOL SCHEMAS ─────────────────────────────────────────────────────────────

TOOL_SCHEMAS = [
    {
        "type": "function", "name": "get_store_hours",
        "description": "Get Walmart store hours by city. Use for store hours questions.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
    {
        "type": "function", "name": "get_product_price",
        "description": "Get Walmart product price by name. Use for pricing questions.",
        "parameters": {"type": "object", "properties": {"product_name": {"type": "string"}}, "required": ["product_name"]},
    },
    {
        "type": "function", "name": "get_order_status",
        "description": "Get order status by order ID (format: WM-XXXXX).",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    },
    {"type": "web_search_preview"},
]

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    import httpx
    from openai import OpenAI

    api_key = os.getenv("ELEMENT_API_KEY")
    if not api_key:
        raise RuntimeError("ELEMENT_API_KEY is not set. Add it to prompt-engineering/.env or your environment.")

    ssl_context = ssl.create_default_context()
    ssl_context.load_verify_locations(WMT_CA_PATH)

    client = OpenAI(
        api_key="<ignored>",
        base_url=f"{GATEWAY_BASE}/v1",
        default_headers={"X-Api-Key": api_key},
        default_query={"api-version": API_VERSION},
        http_client=httpx.Client(verify=ssl_context),
    )

    print(f"\nQuery: {QUERY}")

    # Step 1: ask the model — it picks a tool
    response = client.responses.create(
        model=MODEL,
        instructions="You are a Walmart assistant. Prefer internal tools when they can answer the question. Use web_search_preview only for general/external questions.",
        input=QUERY,
        tools=TOOL_SCHEMAS,
    )

    # Step 2: if it called an internal function, execute it and get the final answer
    function_calls = [item for item in response.output if getattr(item, "type", None) == "function_call"]

    if function_calls:
        call = function_calls[0]
        print(f"→ Internal tool: {call.name}({call.arguments})")
        result = TOOLS[call.name](**json.loads(call.arguments))
        print(f"  Result: {result}")

        # Send the tool result back to get a natural language answer.
        # Must include ALL output items from the first response (reasoning +
        # function_call together) — the gateway rejects a function_call without
        # its paired reasoning item.
        response = client.responses.create(
            model=MODEL,
            input=[
                {"role": "user", "content": QUERY},
                *response.output,
                {"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)},
            ],
            tools=TOOL_SCHEMAS,
        )
    else:
        print("→ Web search")

    print(f"\nAnswer: {response.output_text}")

if __name__ == "__main__":
    main()
