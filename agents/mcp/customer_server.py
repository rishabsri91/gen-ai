import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

app = Server("customer-mcp")

CUSTOMERS = {
    "CUST001": {"name": "Alice Johnson", "email": "alice@example.com", "tier": "Gold", "orders": 25},
    "CUST002": {"name": "Bob Smith", "email": "bob@example.com", "tier": "Silver", "orders": 10},
    "CUST003": {"name": "Carol White", "email": "carol@example.com", "tier": "Bronze", "orders": 3},
}

@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="get_customer_info",
            description="Get customer information by ID",
            inputSchema={
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"]
            }
        ),
        Tool(
            name="search_customer_by_email",
            description="Find customer by email",
            inputSchema={
                "type": "object",
                "properties": {"email": {"type": "string"}},
                "required": ["email"]
            }
        ),
        Tool(
            name="get_customer_tier",
            description="Get loyalty tier for a customer",
            inputSchema={
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"]
            }
        ),
        Tool(
            name="list_all_customers",
            description="List all customers",
            inputSchema={"type": "object", "properties": {}}
        ),
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "get_customer_info":
        cid = arguments.get("customer_id")
        if cid in CUSTOMERS:
            info = CUSTOMERS[cid]
            result = f"{info['name']} ({cid}): {info['email']}, {info['tier']} tier, {info['orders']} orders"
            return [TextContent(type="text", text=result)]
        return [TextContent(type="text", text=f"Customer {cid} not found")]
    
    elif name == "search_customer_by_email":
        email = arguments.get("email")
        for cid, info in CUSTOMERS.items():
            if info["email"] == email:
                return [TextContent(type="text", text=f"Found: {cid} - {info['name']} ({info['tier']} tier)")]
        return [TextContent(type="text", text=f"No customer with email {email}")]
    
    elif name == "get_customer_tier":
        cid = arguments.get("customer_id")
        if cid in CUSTOMERS:
            return [TextContent(type="text", text=f"{CUSTOMERS[cid]['tier']} tier")]
        return [TextContent(type="text", text=f"Customer {cid} not found")]
    
    elif name == "list_all_customers":
        customers = [f"{cid}: {info['name']} ({info['tier']} tier)" 
                    for cid, info in CUSTOMERS.items()]
        return [TextContent(type="text", text="\n".join(customers))]
    
    raise ValueError(f"Unknown tool: {name}")

async def main():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())