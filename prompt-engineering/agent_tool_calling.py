"""
Agentic Tool Calling with OpenAI
================================

Shows how a tool-calling loop turns a chat completion into a small agent.
The agent repeatedly:
  1. Sends the conversation and available tools to the model.
  2. Executes every tool call returned by the model.
  3. Adds the tool results to the conversation.
  4. Calls the model again until it returns a final answer.

Examples:
  1. Weather and currency tools
  2. Retail order, inventory, and store-hours tools

Run from this directory:
    python3 agent_tool_calling.py

Set ELEMENT_API_KEY in .env or in the process environment before running.
"""

import json
import os
import ssl
from pathlib import Path
from typing import Any, Callable

import httpx
from dotenv import load_dotenv
from openai import AzureOpenAI

# ─── SETUP ────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
WMT_CA_PATH = SCRIPT_DIR / "ca-bundle.crt"
GATEWAY_URL = "https://<your-llm-gateway-endpoint>"
MODEL = "gpt-4o"
MAX_TURNS = 8

load_dotenv(SCRIPT_DIR / ".env")

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


def get_api_key() -> str:
    api_key = os.getenv("ELEMENT_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ELEMENT_API_KEY is not set. Add it to prompt-engineering/.env "
            "or your environment."
        )
    return api_key


def build_client(api_key: str) -> AzureOpenAI:
    """Build an Element Gateway client with Walmart's CA bundle."""
    ssl_context = ssl.create_default_context()
    ssl_context.load_verify_locations(WMT_CA_PATH)

    http_client = httpx.Client(
        verify=ssl_context,
        headers={
            "X-Api-Key": api_key,
            "Content-Type": "application/json",
        },
    )

    return AzureOpenAI(
        api_key="<ignored>",
        http_client=http_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment="gpt-4.1-mini@2025-04-14",
        api_version="2024-10-21",
    )


def section(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print("=" * 72)


def run_agent_loop(
    client: AzureOpenAI,
    user_query: str,
    tools: list[dict[str, Any]],
    handlers: dict[str, ToolHandler],
    instructions: str,
    max_turns: int = MAX_TURNS,
) -> None:
    """Run tool calls until the model returns an answer or the limit is reached."""
    messages: list[Any] = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": user_query},
    ]

    for turn in range(1, max_turns + 1):
        print(f"\nAgent turn {turn}")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        assistant_message = response.choices[0].message
        messages.append(assistant_message.model_dump(exclude_none=True))

        if not assistant_message.tool_calls:
            print(f"\nAgent: {assistant_message.content}")
            return

        tool_messages = []
        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            arguments: dict[str, Any] = {}
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
                handler = handlers[tool_name]
                result = handler(arguments)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                result = {"ok": False, "error": f"Tool call failed: {exc}"}

            print(f"  Tool: {tool_name}({json.dumps(arguments, sort_keys=True)})")
            print(f"  Result: {json.dumps(result, sort_keys=True)}")

            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": json.dumps(result),
                }
            )

        # The assistant tool-call message must come before its tool results.
        messages.extend(tool_messages)

    print(f"\nAgent stopped after reaching the {max_turns}-turn limit.")


# ─── EXAMPLE 1: WEATHER AND CURRENCY ─────────────────────────────────────────

WEATHER_CURRENCY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, for example Paris",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Get the exchange rate between two currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {
                        "type": "string",
                        "description": "Three-letter source currency code, for example USD",
                    },
                    "target": {
                        "type": "string",
                        "description": "Three-letter destination currency code, for example EUR",
                    },
                },
                "required": ["base", "target"],
            },
        },
    },
]


def get_weather(arguments: dict[str, Any]) -> dict[str, Any]:
    weather_data = {
        "Paris": {"temperature_c": 18, "conditions": "partly cloudy"},
        "London": {"temperature_c": 16, "conditions": "rainy"},
        "New York": {"temperature_c": 22, "conditions": "sunny"},
    }
    city = arguments["city"].strip().title()
    weather = weather_data.get(city)
    if weather is None:
        return {"ok": False, "error": f"Weather data unavailable for {city}"}
    return {"ok": True, "city": city, **weather}


def get_exchange_rate(arguments: dict[str, Any]) -> dict[str, Any]:
    rates = {
        ("USD", "EUR"): 0.92,
        ("USD", "INR"): 83.10,
        ("EUR", "INR"): 90.15,
    }
    base = arguments["base"].strip().upper()
    target = arguments["target"].strip().upper()
    rate = rates.get((base, target))
    if rate is None:
        return {"ok": False, "error": f"Rate unavailable for {base}->{target}"}
    return {"ok": True, "base": base, "target": target, "rate": rate}


def example_1_weather_and_currency(client: AzureOpenAI) -> None:
    section("Example 1: Agent with Weather and Currency Tools")
    user_query = (
        "I am planning a trip to Paris. Check the current weather there, "
        "then tell me how much 100 USD is worth in EUR."
    )

    run_agent_loop(
        client=client,
        user_query=user_query,
        tools=WEATHER_CURRENCY_TOOLS,
        handlers={
            "get_weather": get_weather,
            "get_exchange_rate": get_exchange_rate,
        },
        instructions=(
            "You are a travel assistant. Use the available tools for factual "
            "lookups. You may call tools over multiple turns. Once you have "
            "enough information, answer the user directly."
        ),
    )


# ─── EXAMPLE 2: RETAIL OPERATIONS ─────────────────────────────────────────────

RETAIL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get the current status and ETA for a customer order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID, for example ORD123",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_inventory",
            "description": "Check whether a product is in stock at a store.",
            "parameters": {
                "type": "object",
                "properties": {
                    "store_id": {"type": "string", "description": "Store ID"},
                    "product_id": {"type": "string", "description": "Product SKU"},
                },
                "required": ["store_id", "product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_store_hours",
            "description": "Get store opening and closing hours for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_order",
            "description": "Place a customer order for a product that is currently in stock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "store_id": {"type": "string", "description": "Store ID"},
                    "product_id": {"type": "string", "description": "Product SKU"},
                    "quantity": {"type": "integer", "description": "Quantity to order"},
                },
                "required": ["store_id", "product_id", "quantity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "raise_procurement_request",
            "description": "Raise a procurement request when a product is out of stock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "store_id": {"type": "string", "description": "Store ID"},
                    "product_id": {"type": "string", "description": "Product SKU"},
                    "quantity": {"type": "integer", "description": "Quantity requested"},
                    "reason": {"type": "string", "description": "Reason for procurement"},
                },
                "required": ["store_id", "product_id", "quantity", "reason"],
            },
        },
    },
]

RETAIL_INVENTORY = {
    ("STORE001", "SKU222"): {"name": "Smartphone", "quantity": 0},
    ("STORE001", "SKU333"): {"name": "Laptop", "quantity": 8},
}


def get_order_status(arguments: dict[str, Any]) -> dict[str, Any]:
    orders = {
        "ORD123": {"status": "Shipped", "eta": "2025-09-07"},
        "ORD456": {"status": "Processing", "eta": "2025-09-10"},
    }
    order_id = arguments["order_id"].strip().upper()
    details = orders.get(order_id)
    if details is None:
        return {"ok": False, "error": f"Order not found: {order_id}"}
    return {"ok": True, "order_id": order_id, **details}


def get_inventory(arguments: dict[str, Any]) -> dict[str, Any]:
    store_id = arguments["store_id"].strip().upper()
    product_id = arguments["product_id"].strip().upper()
    details = RETAIL_INVENTORY.get((store_id, product_id))
    if details is None:
        return {"ok": False, "error": f"Inventory not found for {product_id} at {store_id}"}
    return {"ok": True, "store_id": store_id, "product_id": product_id, **details}


def place_order(arguments: dict[str, Any]) -> dict[str, Any]:
    store_id = arguments["store_id"].strip().upper()
    product_id = arguments["product_id"].strip().upper()
    quantity = int(arguments["quantity"])
    details = RETAIL_INVENTORY.get((store_id, product_id))

    if quantity <= 0:
        return {"ok": False, "error": "Order quantity must be greater than zero"}
    if details is None:
        return {"ok": False, "error": f"Product not found at {store_id}: {product_id}"}
    if details["quantity"] < quantity:
        return {
            "ok": False,
            "error": f"Only {details['quantity']} units available for {product_id}",
        }

    return {
        "ok": True,
        "order_id": f"NEW-{store_id}-{product_id}",
        "store_id": store_id,
        "product_id": product_id,
        "quantity": quantity,
        "status": "Placed",
    }


def raise_procurement_request(arguments: dict[str, Any]) -> dict[str, Any]:
    store_id = arguments["store_id"].strip().upper()
    product_id = arguments["product_id"].strip().upper()
    quantity = int(arguments["quantity"])
    reason = arguments["reason"].strip()

    if quantity <= 0:
        return {"ok": False, "error": "Procurement quantity must be greater than zero"}

    return {
        "ok": True,
        "request_id": f"PR-{store_id}-{product_id}",
        "store_id": store_id,
        "product_id": product_id,
        "quantity": quantity,
        "reason": reason,
        "status": "Pending approval",
    }


def get_store_hours(arguments: dict[str, Any]) -> dict[str, Any]:
    hours = {
        "Austin": {"weekdays": "6am-11pm", "weekends": "6am-11pm"},
        "Dallas": {"weekdays": "6am-midnight", "weekends": "6am-midnight"},
    }
    city = arguments["city"].strip().title()
    schedule = hours.get(city)
    if schedule is None:
        return {"ok": False, "error": f"Store hours unavailable for {city}"}
    return {"ok": True, "city": city, **schedule}


def example_2_retail_operations(client: AzureOpenAI) -> None:
    section("Example 2: Agent with Retail Operations Tools")
    user_query = (
        "For store STORE001, check the status of order ORD123. I need 2 units of "
        "SKU333 and 4 units of SKU222. Check inventory for both products. If a "
        "product has enough inventory, place the order; otherwise raise a procurement "
        "request. Also tell me the store hours in Austin."
    )

    run_agent_loop(
        client=client,
        user_query=user_query,
        tools=RETAIL_TOOLS,
        handlers={
            "get_order_status": get_order_status,
            "get_inventory": get_inventory,
            "get_store_hours": get_store_hours,
            "place_order": place_order,
            "raise_procurement_request": raise_procurement_request,
        },
        instructions=(
            "You are a retail operations assistant. Use the available tools for "
            "orders, inventory, store hours, fulfillment, and procurement. For "
            "each requested product, always check inventory before taking action. "
            "If enough units are available, call place_order. If the product is "
            "out of stock or inventory is insufficient, call "
            "raise_procurement_request instead. Never call both actions for the "
            "same product. Call every tool needed, then provide a concise summary."
        ),
    )


# ─── MAIN ─────────────────────────────────────────────────────────────────────


def main() -> None:
    client = build_client(get_api_key())
    example_1_weather_and_currency(client)
    example_2_retail_operations(client)


if __name__ == "__main__":
    main()
