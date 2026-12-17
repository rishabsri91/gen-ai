import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

app = Server("order-mcp")

ORDERS = {
    "ORD001": {"customer_id": "CUST001", "items": ["SKU123", "SKU789"], "total": 49.98, "status": "shipped"},
    "ORD002": {"customer_id": "CUST002", "items": ["SKU456"], "total": 49.99, "status": "pending"},
    "ORD003": {"customer_id": "CUST003", "items": ["SKU123", "SKU123"], "total": 59.98, "status": "delivered"},
}

@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="get_order_details",
            description="Get order details by order ID",
            inputSchema={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"]
            }
        ),
        Tool(
            name="get_customer_orders",
            description="Get all orders for a customer",
            inputSchema={
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"]
            }
        ),
        Tool(
            name="list_all_orders",
            description="List all orders",
            inputSchema={"type": "object", "properties": {}}
        ),
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "get_order_details":
        oid = arguments.get("order_id")
        if oid in ORDERS:
            order = ORDERS[oid]
            result = f"{oid}: Customer {order['customer_id']}, Items: {', '.join(order['items'])}, Total: ${order['total']}, Status: {order['status']}"
            return [TextContent(type="text", text=result)]
        return [TextContent(type="text", text=f"Order {oid} not found")]
    
    elif name == "get_customer_orders":
        cid = arguments.get("customer_id")
        orders = [f"{oid}: {info['status']} - ${info['total']}" 
                 for oid, info in ORDERS.items() if info['customer_id'] == cid]
        if orders:
            return [TextContent(type="text", text="\n".join(orders))]
        return [TextContent(type="text", text=f"No orders for {cid}")]
    
    elif name == "list_all_orders":
        orders = [f"{oid}: Customer {info['customer_id']}, ${info['total']}, {info['status']}" 
                 for oid, info in ORDERS.items()]
        return [TextContent(type="text", text="\n".join(orders))]
    
    raise ValueError(f"Unknown tool: {name}")

async def main():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())