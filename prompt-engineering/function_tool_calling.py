"""
Function / Tool Calling with OpenAI
=====================================
Demonstrates how to connect LLMs to external tools and APIs.

Examples covered:
  1. Defining and using a simple tool
  2. Handling a tool call with a dummy function
  3. Parallel tool calls (compare two cities)
  4. Real API – Open-Meteo weather
  5. Multiple tools – dummy weather + dummy FX
  6. Multiple tools – real weather (Open-Meteo) + real FX (exchangerate.host)
  7. Retail example – order status + stock lookup

Run:
  cd prompt-engineering
  Install libraries
    pip3 install --upgrade openai pydantic httpx
    # pip install openai pydantic httpx OR pip3 install openai pydantic httpx
  python function_tool_calling.py OR python3 function_tool_calling.py
"""

import json
import os
import ssl
from pathlib import Path

import httpx
import requests
from dotenv import load_dotenv
from openai import AzureOpenAI

# ─── 0) SETUP ────────────────────────────────────────────────────────────────

GATEWAY_URL = "https://<your-llm-gateway-endpoint>"
WMT_CA_PATH = "ca-bundle.crt"
MODEL       = "gpt-4o"

load_dotenv(Path(__file__).with_name(".env"))


def get_api_key() -> str:
    api_key = os.getenv("ELEMENT_API_KEY")
    if not api_key:
        raise RuntimeError("ELEMENT_API_KEY is not set. Add it to prompt-engineering/.env or your environment.")
    return api_key


def build_client(api_key: str) -> AzureOpenAI:
    # If you are using ServiceRegistry - adjust the headers accordingly
    headers = {
        "X-Api-Key": api_key,
        "Content-Type": "application/json",
    }
    # Create an SSL context using the provided CA bundle
    # Build a custom client with Walmart CAs and Headers built into it
    context = ssl.create_default_context()
    context.load_verify_locations(WMT_CA_PATH)
    http_client = httpx.Client(verify=context, headers=headers)

    # Initialize the Azure OpenAI client
    return AzureOpenAI(
        api_key="<ignored>",
        http_client=http_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment="gpt-4.1-mini@2025-04-14",
        api_version="2024-10-21",
    )


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


# ─── 1) DEFINING AND USING A SIMPLE TOOL ─────────────────────────────────────
# This example shows the basics of function calling with an LLM.
# 1. Define a tool schema — tell the model what function exists (get_weather),
#    what it does, and the arguments it requires (JSON Schema).
# 2. Call the model with the tool available.
# 3. Inspect the response — if the model chooses to call the tool, the call
#    appears in response.choices[0].message.tool_calls.

def example_1_simple_tool(client: AzureOpenAI) -> None:
    section("1) Defining and Using a Simple Tool")

    # ---------- 1) Define the tool schema ----------
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "City for which to get the current weather, e.g. Paris",
                        }
                    },
                    "required": ["city"],
                },
            },
        }
    ]

    # ---------- 2) Model call ----------
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is weather in Paris?"}],
        tools=tools,
    )

    print(response)

    # ---------- 3) Inspect the result ----------
    print(response.choices[0].message)

    # ---------- 4) Model call with a query that doesn't require a tool ----------
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is language spoken in Paris?"}],
        tools=tools,
    )

    print(response)
    
    # ---------- 5) Inspect the result ----------
    print(response.choices[0].message)


# ─── 2) HANDLING A TOOL CALL WITH A DUMMY FUNCTION ───────────────────────────
# In the previous step the model could decide to call a tool.
# Now we simulate a backend by:
# 1. Defining a simple Python function that returns static results.
# 2. Detecting when the model calls the tool.
# 3. Running our dummy function to produce the output.
# 4. Sending the tool's result back to the model for a final answer.

def example_2_dummy_backend(client: AzureOpenAI) -> None:
    section("2) Handling a Tool Call with a Dummy Function")

    # ---------- 1) Define a dummy weather lookup ----------
    def get_weather(city: str) -> str:
        weather_data = {
            "Paris":    "15°C, cloudy",
            "London":   "10°C, rainy",
            "New York": "22°C, sunny",
        }
        return weather_data.get(city, "Weather data not available")

    # ---------- 2) Ask the model ----------
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "City for which to get the current weather, e.g. Paris",
                        }
                    },
                    "required": ["city"],
                },
            },
        }
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is weather in Paris?"}],
        tools=tools,
    )

    print("Response of the first LLM call")
    print(response)

    # ---------- 3) Inspect if tool was called ----------
    message = response.choices[0].message

    if message.tool_calls:
        for tool_call in message.tool_calls:
            if tool_call.function.name == "get_weather":
                args = json.loads(tool_call.function.arguments)
                city = args["city"]

                # Run the dummy function
                result = get_weather(city)
                print("Result of the tool call:")
                print(result)

                # ---------- 4) Send the result back to the model ----------
                followup = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "user", "content": "What is weather in Paris?"},
                        message,  # include the original tool call
                        {
                            "role":         "tool",
                            "tool_call_id": tool_call.id,
                            "content":      result,
                        },
                    ],
                )

                print(followup.choices[0].message.content)


# ─── 3) PARALLEL TOOL CALLS (Comparing Cities) ───────────────────────────────
# The model isn't limited to calling a tool once — it can request multiple
# tool calls in parallel.

def example_3_parallel_tool_calls(client: AzureOpenAI) -> None:
    section("3) Parallel Tool Calls (Comparing Cities)")

    # ---------- 1) Define a dummy weather lookup ----------
    def get_weather(city: str) -> str:
        weather_data = {
            "Paris":    "15°C, cloudy",
            "London":   "10°C, rainy",
            "New York": "22°C, sunny",
        }
        return weather_data.get(city, "Weather data not available")

    # --- Tool schema ---
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name, e.g., Paris"}
                    },
                    "required": ["city"],
                },
            },
        }
    ]

    # --- Initial prompt: compare two cities and recommend one for a picnic ---
    user_prompt = "Compare Paris vs London weather and recommend one for a picnic."

    # First call: let the model decide to call the tool (likely twice: Paris & London)
    messages = [{"role": "user", "content": user_prompt}]
    first = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)

    print("Response of the first LLM call")
    print(first)

    msg = first.choices[0].message
    messages.append(msg)  # keep transcript

    # If the model made tool calls, run them and add results to the transcript
    if msg.tool_calls:
        for call in msg.tool_calls:
            if call.function.name == "get_weather":
                args = json.loads(call.function.arguments or "{}")
                city = args.get("city", "")
                result = get_weather(city)
                messages.append({
                    "role":         "tool",
                    "tool_call_id": call.id,
                    "name":         "get_weather",
                    "content":      result,
                })

    print("Input to second call:", messages)

    # Second call: model reads tool outputs and gives a natural-language recommendation
    final = client.chat.completions.create(model=MODEL, messages=messages)
    print(final.choices[0].message.content)


# ─── 4) USING A REAL API — WEATHER (Open-Meteo) ──────────────────────────────
# Connect a tool to a real API. The model calls get_weather(city), which:
# 1. Uses Open-Meteo's geocoding API to find latitude/longitude.
# 2. Calls Open-Meteo's forecast API to get the current weather.
# 3. Returns structured JSON (temperature, windspeed, etc.).

def example_4_real_weather_api(client: AzureOpenAI) -> None:
    section("4) Using a Real API — Weather (Open-Meteo)")

    # ---------- 1) Define a real weather lookup ----------
    def get_weather(city: str):
        # Step 1: Convert city name → coordinates
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
        ).json()
        if not geo_resp.get("results"):
            return {"ok": False, "error": "City not found"}

        lat = geo_resp["results"][0]["latitude"]
        lon = geo_resp["results"][0]["longitude"]

        # Step 2: Fetch current weather for that location
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lon, "current_weather": True},
        ).json()

        return {
            "ok": True,
            "city": city,
            "current_weather": weather_resp.get("current_weather", {}),
        }

    # ---------- 2) Define tool schema ----------
    tools_weather = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    # ---------- 3) Ask the model ----------
    user_query = "What's the weather in Bangalore right now?"

    initial_response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": user_query}],
        tools=tools_weather,
        # tool_choice options:
        # - "auto" (default): model decides whether to call a tool or answer directly
        # - "none": model is not allowed to call any tools
        # - force a specific tool: {"type": "function", "function": {"name": "get_weather"}}
        tool_choice="auto",
    )

    assistant_message = initial_response.choices[0].message

    # ---------- 4) Handle tool call if present ----------
    if assistant_message.tool_calls:
        tool_call = assistant_message.tool_calls[0]
        call_args = json.loads(tool_call.function.arguments)

        # Run the real API function
        tool_output = get_weather(call_args["city"])

        # Create a tool message with the API result
        tool_message = {
            "tool_call_id": tool_call.id,
            "role":         "tool",
            "name":         "get_weather",
            "content":      json.dumps(tool_output),
        }

        # ---------- 5) Send API result back to model ----------
        final_response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": user_query},
                assistant_message,
                tool_message,
            ],
        )

        print(final_response.choices[0].message.content)


# ─── 5) MULTIPLE TOOLS — MODEL CHOOSES (Dummy Weather + Dummy FX) ────────────
# Expose two tools at once and ask a question that needs both.
# The model decides which tool(s) to call.

def example_5_multi_tool_dummy(client: AzureOpenAI) -> None:
    section("5) Multiple Tools — Model Chooses (Dummy Weather + Dummy FX)")

    # ---------- 1) Dummy weather lookup ----------
    def get_weather(city: str):
        weather_data = {
            "Paris":    "18°C, partly cloudy",
            "London":   "16°C, rainy",
            "New York": "22°C, sunny",
        }
        return {"ok": True, "city": city, "weather": weather_data.get(city, "Weather data not available")}

    # ---------- 2) Dummy FX lookup ----------
    def get_exchange_rate(base: str, target: str):
        fx_data = {
            ("USD", "EUR"): 0.92,
            ("USD", "INR"): 83.10,
            ("EUR", "INR"): 90.15,
        }
        rate = fx_data.get((base, target))
        return {"ok": True, "base": base, "target": target, "rate": rate or "Rate not available"}

    # ---------- 3) Define tool schemas ----------
    tools_multi = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City, e.g., Paris"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_exchange_rate",
                "description": "Get the current exchange rate between two currencies",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "base":   {"type": "string", "description": "Base currency, e.g., USD"},
                        "target": {"type": "string", "description": "Target currency, e.g., EUR"},
                    },
                    "required": ["base", "target"],
                },
            },
        },
    ]

    # ---------- 4) Ask a question needing both ----------
    user_query = (
        "I am planning to visit Paris. How is the weather there currently? "
        "If the weather is greater than 10 degrees. tell me the exchange rate from USD to EUR? I have 100 USD." 
    )

    initial_response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": user_query}],
        tools=tools_multi,
        tool_choice="auto",   # model chooses which tool(s) to call
    )

    assistant_message = initial_response.choices[0].message
    print("Output of first call:", assistant_message)

    # ---------- 5) Execute any/all tool calls ----------
    tool_messages = []
    if assistant_message.tool_calls:
        for tool_call in assistant_message.tool_calls:
            fn   = tool_call.function.name
            args = json.loads(tool_call.function.arguments or "{}")

            if fn == "get_weather":
                result = get_weather(args.get("city", ""))
            elif fn == "get_exchange_rate":
                result = get_exchange_rate(args.get("base", ""), args.get("target", ""))
            else:
                result = {"ok": False, "error": f"Unknown tool: {fn}"}

            tool_messages.append({
                "role":         "tool",
                "tool_call_id": tool_call.id,
                "name":         fn,
                "content":      json.dumps(result),
            })

    print("Tool messages:", tool_messages)

    # ---------- 6) Send all tool results back ----------
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": user_query}, assistant_message, *tool_messages],
    )

    print("Output of second call:", assistant_message)
    print(final_response.choices[0].message.content)


# ─── 6) MULTIPLE TOOLS — MODEL CHOOSES (Real Weather + Real FX) ──────────────
# Expose two real tools: Open-Meteo weather and exchangerate.host FX.
# Ask a single question that needs both.

def example_6_multi_tool_real(client: AzureOpenAI) -> None:
    section("6) Multiple Tools — Model Chooses (Real Weather + Real FX)")

    # ---------- 1) Real weather lookup (Open-Meteo) ----------
    def get_weather(city: str):
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
        ).json()
        if not geo_resp.get("results"):
            return {"ok": False, "error": "City not found"}
        lat = geo_resp["results"][0]["latitude"]
        lon = geo_resp["results"][0]["longitude"]
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lon, "current_weather": True},
        ).json()
        return {"ok": True, "city": city, "current_weather": weather_resp.get("current_weather", {})}

    # ---------- 2) FX rate lookup (ExchangeRate-API) with dummy fallback ----------
    def get_exchange_rate_live(base: str, target: str, timeout: int = 5):
        try:
            url  = f"https://api.exchangerate.host/convert?from={base}&to={target}"
            resp = requests.get(url, timeout=timeout)
            data = resp.json()
            if resp.status_code == 200 and data.get("result"):
                return {"ok": True, "base": base, "target": target,
                        "rate": data["result"], "source": "live"}
            return {"ok": False, "error": f"Unexpected API response: {data}"}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def get_exchange_rate_dummy(base: str, target: str):
        fx_data = {
            ("USD", "EUR"): 0.92,
            ("USD", "INR"): 83.10,
            ("EUR", "INR"): 90.15,
        }
        rate = fx_data.get((base, target))
        if rate is None:
            return {"ok": False, "base": base, "target": target,
                    "error": f"No dummy rate available for {base}->{target}"}
        return {"ok": True, "base": base, "target": target, "rate": rate, "source": "dummy"}

    def get_exchange_rate(base: str, target: str):
        """Try live API first, fallback to dummy if API fails."""
        live = get_exchange_rate_live(base, target)
        if live["ok"]:
            return live
        dummy = get_exchange_rate_dummy(base, target)
        if dummy["ok"]:
            dummy["note"] = f"Live API failed, fallback used. Error: {live['error']}"
        return dummy

    # ---------- 3) Declare BOTH tools to the model ----------
    tools_multi = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City, e.g., Paris"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_exchange_rate",
                "description": "Get the current exchange rate between two currencies",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "base":   {"type": "string", "description": "Base currency code, e.g., USD"},
                        "target": {"type": "string", "description": "Target currency code, e.g., EUR"},
                    },
                    "required": ["base", "target"],
                },
            },
        },
    ]

    # ---------- 4) Ask a single question that needs both tools ----------
    user_query = (
        "I am planning to visit Paris. How is the weather there currently? "
        "And what's the exchange rate from USD to EUR? I have 100 USD."
    )

    initial_response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": user_query}],
        tools=tools_multi,
        tool_choice="auto",
    )

    assistant_message = initial_response.choices[0].message

    # ---------- 5) Execute any/all tool calls ----------
    tool_messages = []
    if assistant_message.tool_calls:
        for tool_call in assistant_message.tool_calls:
            fn   = tool_call.function.name
            args = json.loads(tool_call.function.arguments or "{}")

            if fn == "get_weather":
                result = get_weather(args.get("city", ""))
            elif fn == "get_exchange_rate":
                result = get_exchange_rate(args.get("base", ""), args.get("target", ""))
            else:
                result = {"ok": False, "error": f"Unknown tool: {fn}"}

            tool_messages.append({
                "role":         "tool",
                "tool_call_id": tool_call.id,
                "name":         fn,
                "content":      json.dumps(result),
            })

    # ---------- 6) Send all tool results back ----------
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": user_query}, assistant_message, *tool_messages],
    )

    print(final_response.choices[0].message.content)


# ─── 7) RETAIL FUNCTION CALLING EXAMPLE ──────────────────────────────────────
# The assistant can fetch information from two functions:
# 1. get_order_status → Returns the current status and ETA of an order.
# 2. get_stock        → Returns stock availability for a given product.

def example_7_retail_tools(client: AzureOpenAI) -> None:
    section("7) Retail Function Calling Example")

    # ---------- 1) Dummy Order Lookup ----------
    def get_order_status(order_id: str):
        order_data = {
            "ORD123": {"status": "Shipped",    "eta": "2025-09-07"},
            "ORD456": {"status": "Processing", "eta": "2025-09-10"},
            "ORD789": {"status": "Delivered",  "eta": "2025-09-02"},
        }
        return {"ok": True, "order_id": order_id,
                "details": order_data.get(order_id, "Order not found")}

    # ---------- 2) Dummy Stock Lookup ----------
    def get_stock(product_id: str):
        stock_data = {
            "SKU111": {"name": "Wireless Headphones", "stock": 25},
            "SKU222": {"name": "Smartphone",          "stock": 0},
            "SKU333": {"name": "Laptop",              "stock": 8},
        }
        return {"ok": True, "product_id": product_id,
                "details": stock_data.get(product_id, "Product not found")}

    # ---------- 3) Define tool schemas ----------
    tools_multi = [
        {
            "type": "function",
            "function": {
                "name": "get_order_status",
                "description": "Get the current status and ETA of an order",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "Order ID, e.g., ORD123"}
                    },
                    "required": ["order_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_stock",
                "description": "Get the current stock availability for a product",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "product_id": {"type": "string", "description": "Product ID, e.g., SKU111"}
                    },
                    "required": ["product_id"],
                },
            },
        },
    ]

    # ---------- 4) Ask a question needing both ----------
    user_query = (
        "Can you check the status of my order ORD123? "
        "Also, is the product SKU222 in stock right now?"
    )

    initial_response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": user_query}],
        tools=tools_multi,
        tool_choice="auto",
    )

    assistant_message = initial_response.choices[0].message
    print("Output of first call:", assistant_message)

    # ---------- 5) Execute any/all tool calls ----------
    tool_messages = []
    if assistant_message.tool_calls:
        for tool_call in assistant_message.tool_calls:
            fn   = tool_call.function.name
            args = json.loads(tool_call.function.arguments or "{}")

            if fn == "get_order_status":
                result = get_order_status(args.get("order_id", ""))
            elif fn == "get_stock":
                result = get_stock(args.get("product_id", ""))
            else:
                result = {"ok": False, "error": f"Unknown tool: {fn}"}

            tool_messages.append({
                "role":         "tool",
                "tool_call_id": tool_call.id,
                "name":         fn,
                "content":      json.dumps(result),
            })

    print("Tool messages:", tool_messages)

    # ---------- 6) Send all tool results back ----------
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": user_query}, assistant_message, *tool_messages],
    )

    print("Output of second call:", assistant_message)
    print(final_response.choices[0].message.content)


# ─── 8) SEQUENTIAL TOOL CALLING ───────────────────────────────────────────────
# Keep sending the conversation back to the model until it stops requesting
# tools. The loop is generic: it does not assume which tool comes first.


def example_8_sequential_calling(client: AzureOpenAI) -> None:
    section("8) Sequential Tool Calling (Generic Agent Loop)")

    def get_weather(city: str) -> dict:
        weather_data = {
            "Paris": {"temperature_c": 15, "conditions": "cloudy"},
            "London": {"temperature_c": 22, "conditions": "sunny"},
            "New York": {"temperature_c": 18, "conditions": "clear"},
        }
        normalized_city = city.strip().title()
        weather = weather_data.get(normalized_city)
        if weather is None:
            return {"ok": False, "error": f"Weather data unavailable for {normalized_city}"}
        return {"ok": True, "city": normalized_city, **weather}

    def get_exchange_rate(base: str, target: str) -> dict:
        rates = {
            ("USD", "EUR"): 0.92,
            ("USD", "INR"): 83.10,
            ("EUR", "INR"): 90.15,
        }
        normalized_base = base.strip().upper()
        normalized_target = target.strip().upper()
        rate = rates.get((normalized_base, normalized_target))
        if rate is None:
            return {
                "ok": False,
                "error": f"Rate unavailable for {normalized_base}->{normalized_target}",
            }
        return {
            "ok": True,
            "base": normalized_base,
            "target": normalized_target,
            "rate": rate,
        }

    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather and temperature for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"],
            },
        },
    }
    exchange_rate_tool = {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Get the exchange rate between two currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {"type": "string", "description": "Source currency code"},
                    "target": {"type": "string", "description": "Destination currency code"},
                },
                "required": ["base", "target"],
            },
        },
    }

    user_query = (
        "What is the weather in Paris? If the temperature is more than 10 degrees "
        "Celsius, I want to go, so tell me the exchange rate from USD to EUR."
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a travel assistant. Use the available tools as needed. Make sure you run the tools sequentially. So you only call the tool needed for that run. "
                "After receiving tool results, decide whether another tool call is "
                "needed. Stop and answer when you have enough information."
            ),
        },
        {"role": "user", "content": user_query},
    ]
    handlers = {
        "get_weather": lambda args: get_weather(args.get("city", "")),
        "get_exchange_rate": lambda args: get_exchange_rate(
            args.get("base", "USD"), args.get("target", "EUR")
        ),
    }

    max_rounds = 8
    for round_number in range(1, max_rounds + 1):
        print(f"\nAgent round {round_number}")
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=[weather_tool, exchange_rate_tool],
            tool_choice="auto",
        )
        assistant_message = response.choices[0].message
        messages.append(assistant_message.model_dump(exclude_none=True))

        if not assistant_message.tool_calls:
            print(f"Final answer: {assistant_message.content}")
            return

        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            arguments = {}
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("tool arguments must be a JSON object")
                result = handlers[tool_name](arguments)
            except (TypeError, ValueError, KeyError) as exc:
                result = {"ok": False, "error": f"Tool call failed: {exc}"}

            print(f"Tool: {tool_name}({json.dumps(arguments, sort_keys=True)})")
            print(f"Result: {json.dumps(result, sort_keys=True)}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": json.dumps(result),
                }
            )

    print(f"Agent stopped after reaching the {max_rounds}-round limit.")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main() -> None:
    client = build_client(get_api_key())


    #example_1_simple_tool(client)
    #example_2_dummy_backend(client)
    #example_3_parallel_tool_calls(client)
    #example_4_real_weather_api(client) #this might not work because Walmart proxy will block this
    #example_5_multi_tool_dummy(client)
 #   #example_6_multi_tool_real(client) #this might not work because Walmart proxy will block this
   # example_7_retail_tools(client)
    example_8_sequential_calling(client)


if __name__ == "__main__":
    main()
