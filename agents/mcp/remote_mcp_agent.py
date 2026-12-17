"""
Remote MCP Agent
================
Learn: An LLM-driven agent that reasons over tools from REMOTE MCP servers,
the same way mcp_agent.py reasons over LOCAL stdio servers.

remote_mcp_demo.py proved the connection works by calling one tool directly.
This file goes further: it wires the remote tools into a LangGraph
create_react_agent so an LLM decides which server/tool to call based on
the user's question — no hardcoded tool name.

Three public, no-API-key remote MCP servers (all verified reachable from
here — see notes per server below):
- DeepWiki   — ask questions / read docs about any public GitHub repo
- Context7   — look up up-to-date library/framework documentation
- HuggingFace — search models/datasets/spaces on the Hub

Run:
    cd agents/mcp
    python3 remote_mcp_agent.py
"""

import os
import asyncio
import getpass
import ssl

import httpx
import nest_asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import ToolMessage, AIMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

nest_asyncio.apply()

# ─── CONFIG ───────────────────────────────────────────────────────────────────

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "..", "..", "ca-bundle.crt")
GATEWAY_URL = "https://<your-llm-gateway-endpoint>"


def _wmt_http_client_factory(headers=None, timeout=None, auth=None) -> httpx.AsyncClient:
    """httpx.AsyncClient factory for reaching public internet MCP servers
    from inside Walmart's network.

    Two things plain httpx (default trust_env) gets wrong here:
    1. TLS: Zscaler re-signs every outbound HTTPS connection with its own
       CA, so the default trust store rejects it as self-signed. Fix:
       load the Walmart CA bundle explicitly.
    2. Proxy: some shells (VSCode's integrated terminal, notably) don't
       inherit $HTTPS_PROXY even though it's set at the OS/login level.
       Without it, the client tries to resolve the public hostname
       directly and fails with a DNS error. Fix: set `proxy` explicitly
       with a hardcoded fallback instead of trusting env inheritance.
    """
    context = ssl.create_default_context()
    context.load_verify_locations(WMT_CA_PATH)
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None
    kwargs = {"verify": context, "follow_redirects": True, "proxy": proxy}
    if headers is not None:
        kwargs["headers"] = headers
    if timeout is not None:
        kwargs["timeout"] = timeout
    if auth is not None:
        kwargs["auth"] = auth
    return httpx.AsyncClient(**kwargs)


# All three are remote (transport="streamable_http" + "url") — contrast with
# mcp_agent.py's local servers (transport="stdio" + "command"/"args").
# Note: *.walmart.com traffic must NOT go through this proxy (it's in
# NO_PROXY) — that's why the Azure gateway client below uses its own
# httpx.AsyncClient without a proxy, instead of reusing this factory.
MCP_SERVERS = {
    "deepwiki": {
        "transport": "streamable_http",
        "url": "https://mcp.deepwiki.com/mcp",
        "httpx_client_factory": _wmt_http_client_factory,
    },
    "context7": {
        "transport": "streamable_http",
        "url": "https://mcp.context7.com/mcp",
        "httpx_client_factory": _wmt_http_client_factory,
    },
    "huggingface": {
        "transport": "streamable_http",
        "url": "https://hf.co/mcp",
        "httpx_client_factory": _wmt_http_client_factory,
    },
}

# ─── HELPERS ──────────────────────────────────────────────────────────────────

def print_agent_steps(messages) -> None:
    """Print tool calls and results from agent messages."""
    tool_calls = []

    for msg in messages:
        if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_calls.append({"name": tool_call["name"], "args": tool_call["args"]})
        elif isinstance(msg, ToolMessage):
            if tool_calls:
                tc = tool_calls.pop(0)
                print(f"   🔧 Tool: {tc['name']}")
                print(f"      Parameters: {tc['args']}")
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                result_preview = content[:150] + "..." if len(content) > 150 else content
                print(f"      Result: {result_preview}")

# ─── DEMO MODE ────────────────────────────────────────────────────────────────

async def demo_mode(llm) -> None:
    """Run pre-defined queries against the remote MCP servers."""
    print("=" * 80)
    print("REMOTE MCP AGENT — DeepWiki + Context7 + HuggingFace")
    print("=" * 80)
    print("Learning: an LLM choosing tools across multiple REMOTE MCP servers")
    print()

    print("🔄 Connecting to 3 remote MCP servers over HTTP...")
    mcp_client = MultiServerMCPClient(MCP_SERVERS)
    mcp_tools = await mcp_client.get_tools()
    print(f"✅ Loaded {len(mcp_tools)} tools from 3 remote servers:\n")

    for t in mcp_tools:
        print(f"   • {t.name}")

    agent = create_react_agent(
        llm,
        mcp_tools,
        prompt=(
            "You are a developer research assistant with access to remote tools for: "
            "DeepWiki (ask questions about public GitHub repos), Context7 (look up "
            "current library/framework documentation), and HuggingFace (search "
            "models/datasets/spaces). Choose the right tool for each question."
        ),
    )

    print("\n" + "=" * 80)
    print("🤖 Demo: Cross-Server Queries")
    print("=" * 80)

    queries = [
        "What does the langchain project do?",
        "Find a popular BERT model on HuggingFace and tell me its download count.",
    ]

    for i, query in enumerate(queries, 1):
        print(f"\n{'='*80}")
        print(f"{i}. 👤 User: {query}")
        print("=" * 80)

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": query}]}
        )

        print("\n   📋 Tool Execution:")
        print_agent_steps(result["messages"])

        print(f"\n   💬 Final Answer:")
        print(f"   {result['messages'][-1].content}")

    print("\n" + "=" * 80)
    print("✨ What just happened:")
    print("   ✅ Agent coordinated across 3 different REMOTE MCP servers")
    print("   ✅ No subprocess spawned for any of them — pure HTTP")
    print("   ✅ LLM picked the right tool per question automatically")
    print("=" * 80)

# ─── INTERACTIVE MODE ─────────────────────────────────────────────────────────

async def interactive_mode(llm) -> None:
    """Interactive multi-turn chat with the remote-server agent."""
    print("\n" + "=" * 80)
    print("🎮 INTERACTIVE MODE - Remote MCP Servers")
    print("=" * 80)
    print("Ask about GitHub repos, library docs, or HuggingFace models")
    print("Type 'quit' to exit\n")

    mcp_client = MultiServerMCPClient(MCP_SERVERS)
    mcp_tools = await mcp_client.get_tools()
    print(f"✅ Connected to 3 remote servers with {len(mcp_tools)} total tools\n")

    agent = create_react_agent(
        llm,
        mcp_tools,
        prompt=(
            "You are a helpful developer research assistant. "
            "Use the available tools to answer clearly and concisely."
        ),
    )

    chat_history: list = []

    while True:
        user_input = input("👤 You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("\n👋 Goodbye!")
            break

        result = await agent.ainvoke(
            {"messages": chat_history + [HumanMessage(content=user_input)]}
        )

        response = result["messages"][-1].content

        chat_history.extend([
            HumanMessage(content=user_input),
            AIMessage(content=response),
        ])

        print("\n📋 Tool Execution:")
        print_agent_steps(result["messages"])

        print(f"\n🤖 Agent: {response}\n")

# ─── MAIN ─────────────────────────────────────────────────────────────────────

async def main() -> None:
    # Prompted here (not at import time) so importing this module never
    # blocks on stdin.
    api_key = getpass.getpass("Paste your Element API key from PassPass: ")

    # Separate client from the remote-MCP one above: *.walmart.com is in
    # NO_PROXY, so this must NOT go through the corporate proxy — only
    # needs the Walmart CA bundle for TLS.
    context = ssl.create_default_context()
    context.load_verify_locations(WMT_CA_PATH)
    async_client = httpx.AsyncClient(
        verify=context,
        headers={"X-Api-Key": api_key, "Content-Type": "application/json"},
        timeout=60.0,
    )

    llm = AzureChatOpenAI(
        api_key="<ignored>",
        http_async_client=async_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment="gpt-4o-mini@2024-07-18",
        api_version="2024-10-21",
    )

    try:
        await demo_mode(llm)

        choice = input("\nWant to try interactive mode? (y/n): ")
        if choice.lower() == "y":
            await interactive_mode(llm)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        await async_client.aclose()
        print("\n✅ Connections closed")


if __name__ == "__main__":
    asyncio.run(main())
