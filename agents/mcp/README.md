# Multi-Server MCP Agent

A hands-on example of the **Model Context Protocol (MCP)** showing how an AI agent can coordinate across multiple specialized backend servers simultaneously — a common pattern in enterprise systems.

---

## What This Is

This demo runs **three MCP servers** in parallel, each owning a different business domain. A LangChain agent connects to all three at once and automatically routes questions to the right server(s) — including complex queries that require combining data from multiple domains.

```
┌─────────────────────────────────────────────────────────┐
│                    mcp_connect.py                       │
│              (LangChain Agent + AzureOpenAI)            │
└────────────────────┬────────────────────────────────────┘
                     │  MultiServerMCPClient (stdio)
        ┌────────────┼────────────┐
        ▼            ▼            ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│inventory_    │ │customer_     │ │order_        │
│server.py     │ │server.py     │ │server.py     │
│              │ │              │ │              │
│ Tools:       │ │ Tools:       │ │ Tools:       │
│ • check_     │ │ • get_       │ │ • get_order_ │
│   inventory  │ │   customer_  │ │   details    │
│ • get_price  │ │   info       │ │ • get_       │
│ • get_       │ │ • search_    │ │   customer_  │
│   product_   │ │   customer_  │ │   orders     │
│   info       │ │   by_email   │ │ • list_all_  │
│ • list_all_  │ │ • get_       │ │   orders     │
│   products   │ │   customer_  │ │              │
│              │ │   tier       │ │              │
│              │ │ • list_all_  │ │              │
│              │ │   customers  │ │              │
└──────────────┘ └──────────────┘ └──────────────┘
```

---

## Files

| File | Description |
|---|---|
| `mcp_agent.py` | Main script — connects to all 3 servers, runs demo + interactive mode |
| `inventory_server.py` | MCP server: product SKUs, stock levels, prices |
| `customer_server.py` | MCP server: customer profiles, tiers, emails |
| `order_server.py` | MCP server: orders, statuses, order history |
| `requirements.txt` | Python dependencies |

---

## Setup

### 1. Create a virtual environment

```bash
cd agents/mcp
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```
### 3. Add your Element API key

Open `mcp_connect.py` and update the `headers` dict near the top of the file:

```python
headers = {
    "X-Api-Key": "YOUR_API_KEY_HERE",   # ← paste your key from PassPass
    "Content-Type": "application/json"
}
```

> **Note:** Get your API key from your provider. Never commit it to git.

### 4. Check the CA bundle path

The script loads the Walmart SSL certificate:

```python
context.load_verify_locations("../../ca-bundle.crt")
```

This path assumes you're running from the `agents/mcp/` directory. If you run from a different location, update the path to point to `prompt-engineering/ca-bundle.crt` in the repo root.

---

## Running

Make sure your virtual environment is active, then run from the `agents/mcp/` directory:

```bash
cd agents/mcp
python3 mcp_agent.py
```

The script runs in two phases:

### Phase 1 — Demo Mode (automatic)

Runs a set of pre-defined queries that show off single-server and cross-domain lookups:

| Query | Servers Used |
|---|---|
| "What products do we have available?" | Inventory |
| "Show me all customers" | Customer |
| "What's the stock and price for SKU123?" | Inventory |
| "Get customer CUST001's info and their orders" | Customer + Order |
| "Total value of orders for Gold tier customers?" | Customer + Order |
| "Can we fulfill order ORD001 with current stock?" | Inventory + Order |

### Phase 2 — Interactive Mode (optional)

After the demo, you'll be prompted:

```
Want to try interactive multi-server mode? (y/n):
```

Type `y` to enter a live chat loop. Ask anything — the agent will pick the right tools automatically. Type `quit` to exit.

**Example questions to try:**
- `What's customer CUST001's tier and recent orders?`
- `Can we fulfill all pending orders with current inventory?`
- `Show me Gold tier customers and their order history`
- `What is the price and stock of SKU999?`
- `Which orders have been delivered?`

---

## How It Works

1. `MultiServerMCPClient` spawns all 3 server processes via `stdio` transport
2. Each server advertises its tools via the MCP `list_tools` protocol
3. The LangChain agent is given all tools from all servers at once
4. When you ask a question, the LLM decides which tool(s) to call
5. Tool results are returned from the appropriate server and combined into a final answer

The agent prints each tool call with its parameters and result so you can follow the reasoning step by step.

---

## Sample Data

The servers use in-memory fixture data — no database required.

**Inventory** — SKUs: `SKU123`, `SKU456`, `SKU789`, `SKU999`

**Customers** — IDs: `CUST001` (Gold), `CUST002` (Silver), `CUST003` (Bronze)

**Orders** — IDs: `ORD001` (shipped), `ORD002` (pending), `ORD003` (delivered)
