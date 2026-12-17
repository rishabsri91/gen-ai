
# SQL Agent — updated to use LangGraph (replaces removed LangChain agent APIs)
#
# Changes from SQL_Agent.py:
# - langgraph.prebuilt.create_react_agent replaces the removed create_openai_tools_agent + AgentExecutor
# - langchain_core.tools.tool replaces the removed langchain.agents.tool
# - Removed deprecated format_to_openai_tool_messages and OpenAIToolsAgentOutputParser
# - SYSTEM_PROMPT passed directly as string (no ChatPromptTemplate / MessagesPlaceholder needed)
# - Chat history passed as messages list to agent_executor.invoke()
# - API key via getpass (no hardcoding)
# - CA bundle path resolved relative to this file (no hardcoded absolute/relative paths)
# - asyncio.get_running_loop() replaces deprecated asyncio.get_event_loop()
# - Removed unused imports: AzureOpenAI, json, textwrap, re, time, tiktoken, requests

import os
import asyncio
import getpass

import httpx
import ssl

from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage
from langchain_community.utilities import SQLDatabase
from langgraph.prebuilt import create_react_agent

# ─── CONFIG ───────────────────────────────────────────────────────────────────

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "..", "..", "ca-bundle.crt")
GATEWAY_URL = "https://<your-llm-gateway-endpoint>"

# Path to the SQLite database file (adjust if your data.db lives elsewhere)
DB_PATH = os.path.join(SCRIPT_DIR, "data.db")

# ─── DATABASE ─────────────────────────────────────────────────────────────────

db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")

# ─── CLIENT SETUP ─────────────────────────────────────────────────────────────

api_key = getpass.getpass("Paste your Element API key from PassPass: ")

context = ssl.create_default_context()
context.load_verify_locations(WMT_CA_PATH)

http_client = httpx.Client(
    verify=context,
    headers={"X-Api-Key": api_key, "Content-Type": "application/json"},
)

llm = AzureChatOpenAI(
    api_key="<ignored>",
    http_client=http_client,
    azure_endpoint=GATEWAY_URL,
    azure_deployment="gpt-4o-mini@2024-07-18",
    api_version="2024-10-21",
)

# ─── TOOLS ────────────────────────────────────────────────────────────────────
# Print each tool call and its output immediately as it happens, instead of
# batching them into a summary printed only after the whole turn finishes.

@tool
def execute_sql(query: str) -> str:
    """Execute a read-only SQLite SELECT query and return the results."""
    print(f"\n  Tool call: execute_sql, Input: {query}")
    try:
        result = db.run(query)
    except Exception as e:
        result = f"Error: {e}"
    print(f"  Tool output: {result}")
    return result

# ─── SYSTEM PROMPT ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a careful SQLite analyst.

Rules:
- Think step-by-step.
- When you need data, call the tool `execute_sql` with ONE SELECT query.
- Read-only only; no INSERT/UPDATE/DELETE/ALTER/DROP/CREATE/REPLACE/TRUNCATE.
- Limit to 5 rows of output unless the user explicitly asks otherwise.
- If the tool returns 'Error:', revise the SQL and try again.
- Prefer explicit column lists; avoid SELECT *.

The tables in the database are: products, users, orders.

The schema for the table products is:
product_id, Product Name, Category, SKU, Units Sold, Revenue, AOV, Conversion Rate (%), Stock Level, Turnover Rate, Days Stock, Reorder Status, Rating, Reviews, Return Rate (%), Profit Margin (%), Warehouse, Top Region

The schema for the table users is:
user_id, name, email, phone, city, preferred_payment_mode, account_created_at, total_orders, total_order_value

The schema for the table orders is:
order_id, user_id, product_id, quantity, order_value, payment_mode, order_date, status, delivery_city, SKU

"""

# ─── AGENT (LangGraph create_react_agent) ────────────────────────────────────

tools = [execute_sql]

# create_react_agent handles the tool-calling loop internally.
# 'prompt' sets the system message; chat history is passed as the 'messages' list at invoke time.
agent_executor = create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)

# ─── MAIN LOOP ────────────────────────────────────────────────────────────────

async def main() -> None:
    chat_history: list = []

    while True:
        print("Enter question or type exit to quit")
        user_input = input("User: ").strip()

        if user_input.lower() in ("exit", "quit"):
            print("Exiting the chat.")
            break

        result = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: agent_executor.invoke(
                # Pass full history + new user message as a messages list
                {"messages": chat_history + [HumanMessage(content=user_input)]}
            ),
        )

        # LangGraph returns all messages; the final one is the AI response
        response = result["messages"][-1].content

        chat_history.extend(
            [
                HumanMessage(content=user_input),
                AIMessage(content=response),
            ]
        )

        print(f"\nMessage:\n{response}")


if __name__ == "__main__":
    asyncio.run(main())
