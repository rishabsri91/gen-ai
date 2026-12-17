"""
Level 3: Multiple MCP Servers & Tools
======================================
Learn: Coordinating multiple MCP servers
- Multiple servers running simultaneously
- Agent coordinates across all tools
- Complex multi-domain queries
- Real-world enterprise pattern

Updated to use LangGraph (replaces removed LangChain agent APIs):
- langgraph.prebuilt.create_react_agent replaces the removed langchain.agents.create_agent
- MultiServerMCPClient used without context manager (required as of langchain-mcp-adapters 0.1.0+)
- API key via getpass (no hardcoding)
- CA bundle path resolved relative to this file
- Chat history added to interactive mode for proper multi-turn conversations
"""

import os
import asyncio
import getpass

import httpx
import ssl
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

# MCP server definitions — all three servers in one place for easy editing
MCP_SERVERS = {
    "inventory": {
        "transport": "stdio",
        "command": "python3",
        "args": ["inventory_server.py"],
    },
    "customer": {
        "transport": "stdio",
        "command": "python3",
        "args": ["customer_server.py"],
    },
    "order": {
        "transport": "stdio",
        "command": "python3",
        "args": ["order_server.py"],
    },
}

# ─── CLIENT SETUP ─────────────────────────────────────────────────────────────

api_key = getpass.getpass("Paste your Element API key from PassPass: ")

context = ssl.create_default_context()
context.load_verify_locations(WMT_CA_PATH)

async_client = httpx.AsyncClient(verify=context, headers={"X-Api-Key": api_key, "Content-Type": "application/json"}, timeout=60.0)

llm = AzureChatOpenAI(
    api_key="<ignored>",
    http_async_client=async_client,
    azure_endpoint=GATEWAY_URL,
    azure_deployment="gpt-4o-mini@2024-07-18",
    api_version="2024-10-21",
)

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
                result_preview = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
                print(f"      Result: {result_preview}")

# ─── DEMO MODE ────────────────────────────────────────────────────────────────

async def demo_mode() -> None:
    """Run pre-defined multi-server queries."""
    print("=" * 80)
    print("LEVEL 3: Multiple MCP Servers & Cross-Domain Queries")
    print("=" * 80)
    print("Learning: Enterprise multi-system coordination")
    print()

    print("🔄 Connecting to multiple MCP servers...")

    # As of langchain-mcp-adapters 0.1.0, MultiServerMCPClient cannot be used
    # as a context manager. Use client = MultiServerMCPClient(...) + get_tools().
    mcp_client = MultiServerMCPClient(MCP_SERVERS)
    mcp_tools = await mcp_client.get_tools()
    print(f"✅ Loaded {len(mcp_tools)} tools from 3 servers:\n")

    # Group tools by domain for display
    inventory_tools = [t for t in mcp_tools if any(k in t.name for k in ("inventory", "stock", "price", "product"))]
    customer_tools  = [t for t in mcp_tools if any(k in t.name for k in ("customer", "tier"))]
    order_tools     = [t for t in mcp_tools if "order" in t.name]

    print("📦 Inventory Server Tools:")
    for t in inventory_tools:
        print(f"   • {t.name}")

    print("\n👥 Customer Server Tools:")
    for t in customer_tools:
        print(f"   • {t.name}")

    print("\n🛒 Order Server Tools:")
    for t in order_tools:
        print(f"   • {t.name}")

    # create_react_agent replaces the removed create_agent from langchain.agents
    agent = create_react_agent(
        llm,
        mcp_tools,
        prompt=(
            "You are a business operations assistant with access to inventory, "
            "customer, and order management systems. Help users by coordinating "
            "information across all systems."
        ),
    )

    print("\n" + "=" * 80)
    print("🤖 Demo: Cross-Domain Queries")
    print("=" * 80)
    print("Notice how the agent coordinates across multiple servers automatically!\n")

    queries = [
        # Single-server queries
        "What products do we have available?",
        "Show me all customers",
        # Multi-server queries
        "What's the stock and price for SKU123?",
        "Get customer CUST001's information and their orders",
        "What is the total value of all orders for Gold tier customers?",
        # Complex cross-domain query
        "Check if we have enough stock of SKU123 to fulfill order ORD001",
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
    print("   ✅ Agent coordinated across 3 different MCP servers")
    print("   ✅ Automatically chose which tools to use")
    print("   ✅ You saw each tool call with parameters")
    print("   ✅ Combined data from multiple systems")
    print("   ✅ Performed multi-step reasoning")
    print("=" * 80)

# ─── INTERACTIVE MODE ─────────────────────────────────────────────────────────

async def interactive_mode() -> None:
    """Interactive multi-turn chat with the multi-server agent."""
    print("\n" + "=" * 80)
    print("🎮 INTERACTIVE MODE - Multi-Server Operations")
    print("=" * 80)
    print("Ask complex questions that span inventory, customers, and orders")
    print("Type 'quit' to exit\n")

    # As of langchain-mcp-adapters 0.1.0, MultiServerMCPClient cannot be used
    # as a context manager. Use client = MultiServerMCPClient(...) + get_tools().
    mcp_client = MultiServerMCPClient(MCP_SERVERS)
    mcp_tools = await mcp_client.get_tools()
    print(f"✅ Connected to 3 servers with {len(mcp_tools)} total tools\n")

    agent = create_react_agent(
        llm,
        mcp_tools,
        prompt=(
            "You are a helpful business operations assistant. "
            "Provide clear, concise answers by using the available tools."
        ),
    )

    print("💡 Try questions like:")
    print("   • 'What's customer CUST001's tier and recent orders?'")
    print("   • 'Can we fulfill all pending orders with current inventory?'")
    print("   • 'Show me Gold tier customers and their order history'\n")

    # Maintain chat history for proper multi-turn conversation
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

        # Update history with the new turn
        chat_history.extend([
            HumanMessage(content=user_input),
            AIMessage(content=response),
        ])

        print("\n📋 Tool Execution:")
        print_agent_steps(result["messages"])

        print(f"\n🤖 Agent: {response}\n")

# ─── MAIN ─────────────────────────────────────────────────────────────────────

async def main() -> None:
    try:
        await demo_mode()

        choice = input("\nWant to try interactive multi-server mode? (y/n): ")
        if choice.lower() == "y":
            await interactive_mode()

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        await async_client.aclose()
        print("\n✅ All servers stopped, connections closed")


if __name__ == "__main__":
    asyncio.run(main())
