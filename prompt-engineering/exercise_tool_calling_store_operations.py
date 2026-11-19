"""
Exercise: Store Operations Dashboard — Tool Calling
=====================================================
A store manager asks an AI assistant questions about their store's
daily operations. The assistant has access to three tools:

  1. get_daily_sales(store_id, date)    — revenue and units sold
  2. get_low_stock_alerts(store_id)     — SKUs below reorder threshold
  3. get_staff_schedule(store_id, date) — shift coverage for the day

YOUR TASK:
----------
The three backend functions below are already written for you.
Your job is to complete the TODOs:
  - Step 1: Define the tool schemas (JSON Schema format)
  - Step 2: Call the model with the tools available
  - Step 3: Detect which tools the model wants to call
  - Step 4: Run the matching Python function and collect results
  - Step 5: Send the results back to the model for a final answer

Run:
  cd prompt-engineering
  python3 exercise_store_operations.py
"""

import getpass
import json
import ssl

import httpx
from openai import AzureOpenAI

# ─── SETUP ───────────────────────────────────────────────────────────────────

GATEWAY_URL = "https://<your-llm-gateway-endpoint>"
WMT_CA_PATH = "ca-bundle.crt"
MODEL       = "gpt-4.1-mini@2025-04-14"


def build_client(api_key: str) -> AzureOpenAI:
    context = ssl.create_default_context()
    context.load_verify_locations(WMT_CA_PATH)
    http_client = httpx.Client(
        verify=context,
        headers={"X-Api-Key": api_key, "Content-Type": "application/json"},
    )
    return AzureOpenAI(
        api_key="<ignored>",
        http_client=http_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment="gpt-4.1-mini@2025-04-14",
        api_version="2024-10-21",
    )


# ─── BACKEND FUNCTIONS (already implemented — do not modify) ──────────────────

def get_daily_sales(store_id: str, date: str) -> dict:
    """Returns revenue and units sold for a store on a given date."""
    sales_data = {
        ("STORE001", "2025-09-10"): {"revenue": 52340.75, "units_sold": 1823, "top_category": "Grocery"},
        ("STORE001", "2025-09-11"): {"revenue": 48920.00, "units_sold": 1650, "top_category": "Electronics"},
        ("STORE002", "2025-09-10"): {"revenue": 31200.50, "units_sold": 980,  "top_category": "Apparel"},
        ("STORE002", "2025-09-11"): {"revenue": 29800.00, "units_sold": 910,  "top_category": "Grocery"},
    }
    result = sales_data.get((store_id, date))
    if result:
        return {"ok": True, "store_id": store_id, "date": date, **result}
    return {"ok": False, "error": f"No sales data found for store {store_id} on {date}"}


def get_low_stock_alerts(store_id: str) -> dict:
    """Returns a list of SKUs that have fallen below the reorder threshold."""
    alerts = {
        "STORE001": [
            {"sku": "SKU-4421", "name": "Great Value Milk 1gal",   "current_stock": 12, "reorder_threshold": 50},
            {"sku": "SKU-8832", "name": "Bounty Paper Towels 6pk", "current_stock": 5,  "reorder_threshold": 30},
            {"sku": "SKU-2291", "name": "Tide Pods 42ct",          "current_stock": 18, "reorder_threshold": 40},
        ],
        "STORE002": [
            {"sku": "SKU-1190", "name": "Lay's Classic Chips",     "current_stock": 8,  "reorder_threshold": 25},
            {"sku": "SKU-3374", "name": "Coca-Cola 12pk",          "current_stock": 22, "reorder_threshold": 60},
        ],
    }
    items = alerts.get(store_id, [])
    return {"ok": True, "store_id": store_id, "alerts": items, "total_alerts": len(items)}


def get_staff_schedule(store_id: str, date: str) -> dict:
    """Returns the shift coverage breakdown for a store on a given date."""
    schedules = {
        ("STORE001", "2025-09-10"): {
            "total_staff": 34,
            "shifts": [
                {"shift": "Morning (6am–2pm)",   "headcount": 14, "departments": ["Grocery", "Produce", "Deli"]},
                {"shift": "Afternoon (2pm–10pm)", "headcount": 12, "departments": ["Electronics", "Apparel", "Checkout"]},
                {"shift": "Overnight (10pm–6am)", "headcount": 8,  "departments": ["Stocking", "Maintenance"]},
            ],
        },
        ("STORE001", "2025-09-11"): {
            "total_staff": 28,
            "shifts": [
                {"shift": "Morning (6am–2pm)",   "headcount": 10, "departments": ["Grocery", "Produce"]},
                {"shift": "Afternoon (2pm–10pm)", "headcount": 11, "departments": ["Electronics", "Checkout"]},
                {"shift": "Overnight (10pm–6am)", "headcount": 7,  "departments": ["Stocking"]},
            ],
        },
        ("STORE002", "2025-09-10"): {
            "total_staff": 22,
            "shifts": [
                {"shift": "Morning (6am–2pm)",   "headcount": 9,  "departments": ["Grocery", "Deli"]},
                {"shift": "Afternoon (2pm–10pm)", "headcount": 8,  "departments": ["Apparel", "Checkout"]},
                {"shift": "Overnight (10pm–6am)", "headcount": 5,  "departments": ["Stocking"]},
            ],
        },
    }
    result = schedules.get((store_id, date))
    if result:
        return {"ok": True, "store_id": store_id, "date": date, **result}
    return {"ok": False, "error": f"No schedule found for store {store_id} on {date}"}


# ─── TOOL DISPATCHER ─────────────────────────────────────────────────────────
# This routes a tool call from the model to the right Python function.
# You will use this in Step 4.

def run_tool(tool_name: str, args: dict) -> dict:
    if tool_name == "get_daily_sales":
        return get_daily_sales(args["store_id"], args["date"])
    elif tool_name == "get_low_stock_alerts":
        return get_low_stock_alerts(args["store_id"])
    elif tool_name == "get_staff_schedule":
        return get_staff_schedule(args["store_id"], args["date"])
    else:
        return {"ok": False, "error": f"Unknown tool: {tool_name}"}


# ─── EXERCISE: YOUR CODE GOES HERE ───────────────────────────────────────────

def store_operations_assistant(client: AzureOpenAI) -> None:
    """
    Build a store operations assistant that uses all three tools.

    The manager's question is already set below. Your job is to:
      1. Define the tool schemas
      2. Call the model with the tools
      3. Handle tool calls returned by the model
      4. Run the matching backend function(s)
      5. Send the results back for a final answer
    """

    user_query = (
        "Hey, can you pull up a summary for store STORE001 for September 10, 2025? "
        "I want to know how sales went, which items are running low, "
        "and how many staff we had on that day."
    )

    print("\n" + "=" * 60)
    print("  Store Operations Dashboard Exercise")
    print("=" * 60)
    print(f"\nManager: {user_query}\n")

    # ── STEP 1: Define your tools ──────────────────────────────────────────────
    # Define a list called `tools` containing three tool schemas.
    # Each tool schema follows this structure:
    #
    # {
    #     "type": "function",
    #     "function": {
    #         "name": "<function_name>",
    #         "description": "<what this tool does>",
    #         "parameters": {
    #             "type": "object",
    #             "properties": {
    #                 "<param_name>": {
    #                     "type": "string",
    #                     "description": "<what this param is>",
    #                 },
    #                 ...
    #             },
    #             "required": ["<required_param_names>"],
    #         },
    #     },
    # }
    #
    # Tools to define:
    #   - get_daily_sales    → params: store_id (string), date (string, format YYYY-MM-DD)
    #   - get_low_stock_alerts → params: store_id (string)
    #   - get_staff_schedule → params: store_id (string), date (string, format YYYY-MM-DD)

    tools = [
        # TODO: Define get_daily_sales tool schema here

        # TODO: Define get_low_stock_alerts tool schema here

        # TODO: Define get_staff_schedule tool schema here
    ]

    # ── STEP 2: Call the model with the tools ─────────────────────────────────
    # Use client.chat.completions.create() with:
    #   - model=MODEL
    #   - messages=[{"role": "user", "content": user_query}]
    #   - tools=tools
    #   - tool_choice="auto"   ← let the model decide which tools to call
    #
    # Hint: set tool_choice="required" to force the model to always use a tool.

    # TODO: Make the first API call here
    # initial_response = ...

    # TODO: Extract the assistant message
    # assistant_message = ...

    print("First response from model:")
    # print(assistant_message)   # uncomment once you have assistant_message

    # ── STEP 3 & 4: Detect tool calls and run matching functions ──────────────
    # Check if assistant_message.tool_calls is not empty.
    # For each tool_call in assistant_message.tool_calls:
    #   - Get the function name:  tool_call.function.name
    #   - Parse the arguments:    json.loads(tool_call.function.arguments)
    #   - Call run_tool(name, args) to get the result
    #   - Append a tool message to a list called `tool_messages`:
    #     {
    #         "role":         "tool",
    #         "tool_call_id": tool_call.id,
    #         "name":         <function_name>,
    #         "content":      json.dumps(result),
    #     }

    tool_messages = []

    # TODO: Loop through tool calls, run them, and populate tool_messages

    print(f"\nTool results collected: {len(tool_messages)}")
    # print(tool_messages)   # uncomment to inspect

    # ── STEP 5: Send tool results back for a final answer ────────────────────
    # Call the model again with the full message history:
    #   messages = [
    #       {"role": "user", "content": user_query},
    #       assistant_message,
    #       *tool_messages,
    #   ]
    # Print the final response content.

    # TODO: Make the second API call and print the final answer
    # final_response = ...
    # print("\nAssistant:", final_response.choices[0].message.content)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main() -> None:
    api_key = getpass.getpass("Enter your Element Gateway API key: ")
    client = build_client(api_key)
    store_operations_assistant(client)


if __name__ == "__main__":
    main()
