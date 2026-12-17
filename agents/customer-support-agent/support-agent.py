# Adding RAG (Retrieval-Augmented Generation) capability to the customer service agent
# This enhancement allows the agent to search a knowledge base for answers to general questions about:
# - Company policies (refund, return, shipping)
# - Procedures and guidelines
# - Product information
# - Store policies and general Walmart information
#
# The agent now uses the answer_query tool to retrieve accurate information from the knowledge base
# in addition to performing actions.
# The RAG API service should be running on port 8001 and the code can be found at ../../retrieval-augmented-generation/RAG-Chatbot/
# The orders API service should be running on port 8000 and can be found at orders_backend.py
#
# Updated to use LangGraph (replaces removed LangChain agent APIs):
# - langgraph.prebuilt.create_react_agent replaces the removed create_openai_tools_agent + AgentExecutor
# - langchain_core.tools.tool replaces the removed langchain.agents.tool
# - System prompt passed as a plain string (no ChatPromptTemplate / MessagesPlaceholder needed)
# - Chat history passed as a messages list directly to agent_executor.invoke()

import os
import asyncio
from typing import Any

import httpx
import ssl
import requests
from dotenv import load_dotenv

from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

# ─── CONFIG ───────────────────────────────────────────────────────────────────

BASE_URL = "http://localhost:8000"   # Orders API
RAG_URL  = "http://localhost:8001"   # RAG API

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH  = os.path.join(SCRIPT_DIR, "..", "..", "ca-bundle.crt")
GATEWAY_URL  = "https://<your-llm-gateway-endpoint>"

load_dotenv(os.path.join(SCRIPT_DIR, ".env"))

# ─── CLIENT SETUP ─────────────────────────────────────────────────────────────

api_key = os.getenv("ELEMENT_API_KEY", "")
if not api_key:
    raise RuntimeError(
        "ELEMENT_API_KEY is not set. Add ELEMENT_API_KEY=<your key> to a .env "
        f"file in {SCRIPT_DIR}."
    )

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

# ─── TOOL USAGE LOGGER ────────────────────────────────────────────────────────

tool_usage_log: list[dict] = []

def log_tool_usage(tool_name: str, input_data: Any) -> None:
    """Logs the tool used and its input."""
    tool_usage_log.append({"tool": tool_name, "input": input_data})

# ─── TOOLS ────────────────────────────────────────────────────────────────────

@tool
def get_order_details(id: str) -> str:
    """Returns the details of an order by calling backend API"""
    log_tool_usage("get_order_details", id)
    try:
        response = requests.get(f"{BASE_URL}/order/{id}")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return f"Error fetching order details: {str(e)}"


@tool
def cancel_order(id: str) -> str:
    """Cancels an order via backend API"""
    log_tool_usage("cancel_order", id)
    try:
        response = requests.post(f"{BASE_URL}/order/{id}/cancel")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return f"Error cancelling order: {str(e)}"


@tool
def issue_refund_order(id: str) -> str:
    """Issues refund for an order via backend API"""
    log_tool_usage("issue_refund_order", id)
    try:
        response = requests.post(f"{BASE_URL}/order/{id}/refund")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return f"Error issuing refund: {str(e)}"


@tool
def answer_query(question: str) -> str:
    """Searches the knowledge base to answer questions about:
    - Refund policies and procedures
    - Return policies
    - Shipping information
    - Product information
    - Store policies
    - General Walmart procedures
    - Any company policy or documentation questions

    Use this tool for any informational questions that are NOT about a specific order ID.
    Examples: "What is the refund policy?", "How do returns work?", "What are shipping options?"
    """
    log_tool_usage("answer_query", question)
    try:
        payload = {"messages": [{"role": "user", "content": question}]}
        response = requests.post(
            f"{RAG_URL}/chat",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30,
        )
        response.raise_for_status()
        return response.json().get("data", "No answer found in knowledge base.")
    except requests.exceptions.ConnectionError:
        return "Error: Knowledge base service is not running. Please ensure the RAG API is running on port 8001."
    except requests.exceptions.Timeout:
        return "Error: Knowledge base search timed out. Please try again."
    except Exception as e:
        return f"Error querying knowledge base: {str(e)}"


# ─── SYSTEM PROMPT ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful customer service assistant at Walmart. Always be polite and respectful.

IMPORTANT INSTRUCTIONS:
- For questions about policies (refund, payment options, return, shipping, etc.), ALWAYS use the answer_query tool first
- For questions about specific orders (with order IDs), use the order management tools
- When asked "what is the refund policy?" or similar policy questions, use answer_query tool
- Do NOT try to answer policy questions from memory - ALWAYS use the answer_query tool

You have access to:
1. answer_query - Use for ALL policy, procedure, account related and informational questions
2. get_order_details - Use when customer provides an order ID
3. cancel_order - Use to cancel a specific order
4. issue_refund_order - Use to refund a specific order

Examples:
- "What is the refund policy?" → Use answer_query
- "How do I return items?" → Use answer_query
- "What's the status of order 123?" → Use get_order_details
- "Cancel order 456" → Use cancel_order
- "i forgot my password" → Use answer_query

If someone has issues or problems, be apologetic. Don't ask if they want a refund or to cancel unless
explicitly told to. Even if they say they want to cancel, ask them one more time if they are sure.  Do not cancel the first time. THIS IS VERY IMPORTANT. If someone asks to cancel an order, cancel the
order and ask them whether they want a refund. For refund related questions, first go and find the eligibility inside the policies to see if we can refund. And then proceed.

You are only supposed to answer questions related to orders and Walmart information.
Do not answer anything else. Instead say - I am sorry, I can not help with that.
Also never answer questions related to competitors like Target/Amazon/ebay etc."""

# ─── AGENT (LangGraph create_react_agent) ────────────────────────────────────

tools = [get_order_details, cancel_order, issue_refund_order, answer_query]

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

        # Clear the per-turn log before each invocation
        tool_usage_log.clear()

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

        print("\nTools Used:")
        for usage in tool_usage_log:
            print(f"  Tool: {usage['tool']}, Input: {usage['input']}")

        print(f"\nMessage:\n{response}")


if __name__ == "__main__":
    asyncio.run(main())


"""
Some experiments to try:
- Modify the system prompt to change the agent's behavior
- Add more tools for different functionalities
- Test with different types of questions
- Use the agent to handle more complex customer service scenarios
- Integrate with a real database or API for order management
- Implement error handling for tool failures
"""
