"""
Remote MCP Server Demo
======================
Learn: Connecting to a remote (network-hosted) MCP server, as opposed to
the local stdio servers used in mcp_agent.py (inventory_server.py,
customer_server.py, order_server.py).

Key difference vs. local servers:
- Local servers  -> transport="stdio", the client SPAWNS a subprocess
                    (command + args) and talks to it over stdin/stdout.
- Remote servers -> transport="streamable_http" (or "sse"), the client
                    makes HTTP requests to a URL. No subprocess, no local
                    code — the server is owned/run by someone else.

This demo uses DeepWiki's public MCP server (https://mcp.deepwiki.com/mcp),
which requires no API key, so it runs standalone without any Walmart
gateway/API-key setup.

Run:
    cd agents/mcp
    python3 remote_mcp_demo.py
"""

import asyncio
import os
import ssl

import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient

# ─── CONFIG ───────────────────────────────────────────────────────────────────

# Walmart's network sits behind a TLS-inspecting proxy (Zscaler), which
# re-signs every outbound HTTPS connection with its own CA. Plain httpx
# (default trust store) rejects that as "self-signed certificate in
# certificate chain". Point httpx at the Walmart CA bundle so it trusts it —
# same fix mcp_agent.py applies for its Azure OpenAI gateway calls.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "..", "..", "ca-bundle.crt")


def _wmt_http_client_factory(headers=None, timeout=None, auth=None) -> httpx.AsyncClient:
    """httpx.AsyncClient factory that trusts the Walmart CA bundle.

    Explicitly sets `proxy` instead of relying on httpx's default
    trust_env=True picking up $HTTPS_PROXY — VSCode's integrated terminal
    (and some other shells) don't inherit that env var even though it's
    set at the OS/login level, which surfaces as a DNS resolution error
    (the client tries to reach the host directly instead of via the proxy).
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


# Only one server here, and it's remote — note "streamable_http" + "url"
# instead of "stdio" + "command"/"args". "httpx_client_factory" is passed
# straight through to the MCP streamable-http session so it uses our
# CA-aware client instead of the library default.
MCP_SERVERS = {
    "deepwiki": {
        "transport": "streamable_http",
        "url": "https://mcp.deepwiki.com/mcp",
        "httpx_client_factory": _wmt_http_client_factory,
    },
}


async def main() -> None:
    print("=" * 80)
    print("REMOTE MCP SERVER DEMO — DeepWiki")
    print("=" * 80)

    print("\n🔄 Connecting to remote MCP server over HTTP...")
    # Same MultiServerMCPClient used for local servers — it doesn't care
    # whether a server is a local subprocess or a remote HTTP endpoint,
    # it just reads the "transport" key per server and connects accordingly.
    mcp_client = MultiServerMCPClient(MCP_SERVERS)
    tools = await mcp_client.get_tools()

    print(f"✅ Connected. Server advertised {len(tools)} tool(s):\n")
    for t in tools:
        print(f"   • {t.name} — {t.description}")

    # Call one tool directly (no LLM/agent needed to prove the connection works)
    ask_tool = next((t for t in tools if t.name == "ask_wiki_question"), None)
    if ask_tool is None:
        print("\n⚠️  'ask_wiki_question' tool not found — printing raw tool list only.")
        return

    repo = "langchain-ai/langchain"
    question = "What is this repository about?"
    print(f"\n🔧 Calling tool: ask_wiki_question")
    print(f"   Parameters: repoName={repo!r}, question={question!r}")

    result = await ask_tool.ainvoke({"repoName": repo, "question": question})
    # result is a list of MCP content blocks, e.g. [{"type": "text", "text": "..."}]
    answer = result[0]["text"] if isinstance(result, list) else str(result)

    print("\n💬 Result:")
    print(f"   {answer[:500]}{'...' if len(answer) > 500 else ''}")

    print("\n" + "=" * 80)
    print("✨ What just happened:")
    print("   ✅ Connected to a THIRD-PARTY server over HTTP — no local process spawned")
    print("   ✅ Same MultiServerMCPClient API as the local stdio servers")
    print("   ✅ Called a remote tool and got a real answer back")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
