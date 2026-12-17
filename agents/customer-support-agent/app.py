"""
Streamlit front-end for the customer support agent.

Same agent, same tools, same backends as support-agent.py — just a chat UI
instead of a terminal loop. Run alongside orders_backend.py (port 8000) and
rag_backend.py (port 8001):

    streamlit run app.py

Setup/config is duplicated from support-agent.py rather than imported from it,
since "support-agent.py" (hyphenated) isn't a valid Python module name.
"""

import os
import ssl
from typing import Any

import httpx
import requests
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

# ─── CONFIG ───────────────────────────────────────────────────────────────────

BASE_URL = "http://localhost:8000"   # Orders API
RAG_URL  = "http://localhost:8001"   # RAG API

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "..", "..", "ca-bundle.crt")
GATEWAY_URL = "https://<your-llm-gateway-endpoint>"

load_dotenv(os.path.join(SCRIPT_DIR, ".env"))

st.set_page_config(page_title="Customer Support Agent", page_icon="🎧", layout="wide")

api_key = os.getenv("ELEMENT_API_KEY", "")
if not api_key:
    st.error(
        "ELEMENT_API_KEY is not set. Add ELEMENT_API_KEY=<your key> to a .env "
        f"file in {SCRIPT_DIR}, then restart."
    )
    st.stop()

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

# ─── AGENT (LangGraph create_react_agent) — built once per session ───────────

@st.cache_resource
def build_agent():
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

    tools = [get_order_details, cancel_order, issue_refund_order, answer_query]
    return create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)


agent_executor = build_agent()

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("System Status")

    if st.button("Check Orders API (8000)"):
        try:
            r = requests.get(f"{BASE_URL}/", timeout=2)
            st.success("✅ Orders API is online")
        except Exception:
            st.error("❌ Cannot connect. Run `uvicorn orders_backend:app --reload --port 8000`.")

    if st.button("Check RAG API (8001)"):
        try:
            r = requests.get(f"{RAG_URL}/", timeout=2)
            chunks = r.json().get("indexed_chunks", "?")
            st.success(f"✅ RAG API is online — {chunks} chunks indexed")
        except Exception:
            st.error("❌ Cannot connect. Run `uvicorn rag_backend:app --reload --port 8001`.")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.session_state.lc_history = []
        st.rerun()

    st.header("Tools")
    st.markdown("""
    - **answer_query** — RAG knowledge base (policies, procedures)
    - **get_order_details** — order lookup
    - **cancel_order** — cancel an order
    - **issue_refund_order** — issue a refund
    """)

# ─── CHAT STATE ───────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []       # dicts for rendering: role, content, tools
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []     # HumanMessage/AIMessage objects for the agent

st.title("🎧 Customer Support Agent")
st.caption("Ask about an order (\"what's the status of order 123?\") or a policy "
           "(\"what is the refund policy?\").")


def render_tools(tools_used: list[dict]) -> None:
    if not tools_used:
        return
    with st.expander(f"Tools used ({len(tools_used)})"):
        for t in tools_used:
            st.markdown(f"**{t['tool']}** — input: `{t['input']}`")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_tools(m.get("tools", []))

# ─── NEW TURN ─────────────────────────────────────────────────────────────────

if prompt := st.chat_input("Type your question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Thinking...")

        tool_usage_log.clear()
        try:
            result = agent_executor.invoke(
                {"messages": st.session_state.lc_history + [HumanMessage(content=prompt)]}
            )
            response = result["messages"][-1].content or (
                "(No response generated — the agent's last action was a tool call "
                "with no follow-up message. Try rephrasing.)"
            )
        except Exception as e:
            response = f"An error occurred: {e}"

        tools_used = list(tool_usage_log)

        st.session_state.lc_history.extend(
            [HumanMessage(content=prompt), AIMessage(content=response)]
        )

        placeholder.markdown(response)
        render_tools(tools_used)

    st.session_state.messages.append(
        {"role": "assistant", "content": response, "tools": tools_used}
    )
