"""
SQL Agent — Streamlit chatbot
==============================
Same ReAct agent as SQL_Agent.py (LangGraph create_react_agent + one
execute_sql tool over data.db), wrapped in a chat UI instead of a terminal
loop. Every SQL query the agent runs — and its result — is shown under the
assistant's answer, plus a quick chart when the result is chartable.

Setup:
  cp .env.example .env      # fill in WMT_LLM_API_KEY (PassPass -> "Element LLM Gateway")
  streamlit run app.py

Requires (already in the repo-root requirements.txt):
  streamlit, langchain-openai, langgraph, pandas, httpx, python-dotenv
"""

import os
import sqlite3
import ssl
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

# ─── CONFIG ───────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
load_dotenv(SCRIPT_DIR / ".env", override=False)

GATEWAY_URL = os.environ.get("WMT_LLM_ENDPOINT", "https://<your-llm-gateway-endpoint>")
CA_BUNDLE = os.environ.get("WMT_CA_BUNDLE", str(SCRIPT_DIR.parent.parent / "ca-bundle.crt"))
API_KEY = os.environ.get("WMT_LLM_API_KEY", "")

CHAT_DEPLOYMENT = "gpt-4o-mini@2024-07-18"
API_VERSION = "2024-10-21"

DB_PATH = SCRIPT_DIR / "data.db"

st.set_page_config(page_title="SQL Agent", page_icon="🗃️", layout="wide")

if not API_KEY:
    st.error(
        f"WMT_LLM_API_KEY is not set. Copy .env.example to .env in {SCRIPT_DIR} "
        "and add your Element Gateway API key (PassPass → 'Element LLM Gateway')."
    )
    st.stop()


@st.cache_resource
def build_agent():
    context = ssl.create_default_context()
    context.load_verify_locations(CA_BUNDLE)
    http_client = httpx.Client(
        verify=context,
        headers={"X-Api-Key": API_KEY, "Content-Type": "application/json"},
    )
    llm = AzureChatOpenAI(
        api_key="<ignored>",
        http_client=http_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment=CHAT_DEPLOYMENT,
        api_version=API_VERSION,
    )
    return create_react_agent(llm, [execute_sql], prompt=SYSTEM_PROMPT)


# ─── DB ACCESS ────────────────────────────────────────────────────────────────
# sqlite3's own read-only URI mode is a free, code-level safety net — separate
# from (and no substitute for) the SQL-linting exercise in exercise_sql_agent.md,
# which also has to catch stacked statements and non-SELECT statements that a
# read-only *connection* wouldn't stop on its own (e.g. PRAGMA/ATTACH tricks).

def run_query(query: str) -> pd.DataFrame:
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        return pd.read_sql_query(query, conn)


def list_tables() -> list[str]:
    df = run_query("SELECT name FROM sqlite_master WHERE type='table'")
    return df["name"].tolist()

# ─── TOOL ─────────────────────────────────────────────────────────────────────
# A previous version of this tool logged each call into a module-level
# `query_log` list, cleared/read once per turn — but `build_agent()` is
# @st.cache_resource'd, so the *specific* execute_sql closure LangGraph ends
# up holding can end up bound from an earlier script run than the one
# currently clearing/reading that list, silently disconnecting the two.
# Fix: don't log through a side channel at all. `execute_sql` is now a pure
# function (only touches the read-only DB), and app.py instead recovers every
# call made this turn straight from LangGraph's own returned message list
# (see extract_turn_queries below) — no shared mutable state, so there's
# nothing for a stale closure to get disconnected from.
#
# The print()s are for terminal-side verification: run `streamlit run app.py`
# from a terminal and every query (and its result) prints there live, so you
# can independently confirm the tool is actually being called, regardless of
# what the UI shows.

@tool
def execute_sql(query: str) -> str:
    """Execute a read-only SQLite SELECT query and return the results."""
    print(f"\n[execute_sql] query: {query}")
    try:
        df = run_query(query)
        result_str = df.to_string(index=False) if not df.empty else "(no rows returned)"
    except Exception as e:
        result_str = f"Error: {e}"
    print(f"[execute_sql] result:\n{result_str}")
    return result_str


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

agent_executor = build_agent()


def extract_turn_queries(messages: list, start_idx: int) -> list[dict]:
    """Recover every execute_sql call made during this turn straight from the
    agent's own returned message list (messages[start_idx:] — everything new
    since the human message that started this turn), instead of trusting a
    side-channel log. execute_sql only returns a string, not a DataFrame, so
    each recovered query is re-run (read-only, deterministic) to get a proper
    DataFrame for st.dataframe/charting."""
    pending: dict[str, str] = {}
    queries: list[dict] = []
    for msg in messages[start_idx:]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc["name"] == "execute_sql":
                    pending[tc["id"]] = tc["args"].get("query", "")
        elif isinstance(msg, ToolMessage) and msg.tool_call_id in pending:
            query = pending.pop(msg.tool_call_id)
            entry = {"query": query, "df": None, "error": None}
            try:
                entry["df"] = run_query(query)
            except Exception as e:
                entry["error"] = str(e)
            queries.append(entry)
    return queries


# ─── CHART HELPER ─────────────────────────────────────────────────────────────

def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Best-effort: a column that's stored as TEXT but looks like a number once
    you strip currency formatting (e.g. products."Revenue" = "$89,200") gets
    parsed into a real numeric dtype. Without this, that column is invisible
    to select_dtypes("number") and nothing gets charted, silently — exactly
    the products.Revenue trap called out in sql_agent_flow.md."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            cleaned = df[col].astype(str).str.replace(r"[\$,]", "", regex=True)
            numeric = pd.to_numeric(cleaned, errors="coerce")
            if numeric.notna().all():
                df[col] = numeric
    return df


def render_chart(df: pd.DataFrame | None) -> None:
    """Bar chart for a labeled result (e.g. 'top N products by revenue');
    a real binned histogram for a single raw numeric column across many rows.
    Explains itself (instead of silently rendering nothing) when there's
    genuinely nothing chartable.

    Integer id columns (product_id, user_id, ...) are numeric dtype but are
    labels, not values — e.g. "product_id, SUM(order_value)" should bar-chart
    revenue by product_id, not histogram two 5-row numeric columns together.
    """
    if df is None or df.empty:
        return

    df = coerce_numeric(df)
    is_id_col = lambda c: c.lower() == "id" or c.lower().endswith("_id")
    numeric_cols = [c for c in df.select_dtypes("number").columns if not is_id_col(c)]
    if not numeric_cols:
        st.caption("_(nothing numeric in this result to chart)_")
        return

    value_col = numeric_cols[-1]
    label_cols = [c for c in df.columns if c != value_col and c not in numeric_cols]

    if label_cols and len(df) > 1:
        label_col = label_cols[0]
        st.caption(f"📊 {value_col} by {label_col}")
        st.bar_chart(df[[label_col, value_col]].set_index(label_col))
    elif len(df) > 1:
        counts, bin_edges = np.histogram(df[value_col].dropna(), bins=10)
        labels = [f"{bin_edges[i]:.0f}–{bin_edges[i + 1]:.0f}" for i in range(len(counts))]
        st.caption(f"📊 Distribution of {value_col}")
        st.bar_chart(pd.DataFrame({value_col: counts}, index=labels))


CHART_HINTS = ("histogram", "chart", "graph", "plot", "visualiz")


def last_known_df(messages: list[dict], upto_idx: int) -> pd.DataFrame | None:
    """Most recent successful query result at or before messages[upto_idx] —
    used to answer a chart request on a turn that didn't run a new query."""
    for m in reversed(messages[: upto_idx + 1]):
        for q in reversed(m.get("queries", [])):
            if q.get("df") is not None:
                return q["df"]
    return None


def render_turn(messages: list[dict], idx: int) -> None:
    """Renders one assistant turn: the SQL-executed expander (if any query ran
    this turn) and a chart. If NO query ran this turn, that's shown explicitly
    (instead of silently rendering nothing) — and if the user's question looks
    like a chart request ("show as a histogram"), falls back to the most
    recent earlier result instead of having nothing to chart."""
    queries = messages[idx].get("queries", [])
    user_prompt = messages[idx - 1]["content"] if idx > 0 else ""

    if queries:
        with st.expander(f"SQL executed ({len(queries)} quer{'y' if len(queries) == 1 else 'ies'})"):
            for q in queries:
                st.code(q["query"], language="sql")
                if q["error"]:
                    st.error(q["error"])
                elif q["df"] is not None:
                    st.dataframe(q["df"], use_container_width=True)
        chart_df = next((q["df"] for q in reversed(queries) if q["df"] is not None), None)
    else:
        st.caption("_(answered without running a new query)_")
        chart_df = None
        if any(k in user_prompt.lower() for k in CHART_HINTS):
            chart_df = last_known_df(messages, idx - 1)
            if chart_df is None:
                st.info("Asked for a chart, but there's no earlier query result yet to chart — ask a data question first.")

    render_chart(chart_df)


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Database")
    try:
        st.caption(f"`{DB_PATH.name}` — tables: {', '.join(list_tables())}")
    except Exception as e:
        st.error(f"Could not read database: {e}")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.lc_history = []
        st.rerun()

# ─── CHAT STATE ───────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []      # [{role, content, queries}] for rendering
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []    # HumanMessage/AIMessage list for the agent

st.title("🗃️ SQL Agent")
st.caption("Ask a question about the database. Every SQL query the agent runs, and its result, shows up below the answer.")

for idx, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_turn(st.session_state.messages, idx)

# ─── NEW TURN ─────────────────────────────────────────────────────────────────

if prompt := st.chat_input("e.g. \"which product made the most revenue?\""):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Thinking...")

        start_idx = len(st.session_state.lc_history) + 1  # skip history + this turn's new HumanMessage
        try:
            result = agent_executor.invoke(
                {"messages": st.session_state.lc_history + [HumanMessage(content=prompt)]}
            )
            response = result["messages"][-1].content
            turn_queries = extract_turn_queries(result["messages"], start_idx)
        except Exception as e:
            response = f"An error occurred: {e}"
            turn_queries = []

        st.session_state.lc_history.extend(
            [HumanMessage(content=prompt), AIMessage(content=response)]
        )
        st.session_state.messages.append(
            {"role": "assistant", "content": response, "queries": turn_queries}
        )

        placeholder.markdown(response)
        render_turn(st.session_state.messages, len(st.session_state.messages) - 1)
