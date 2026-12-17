import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

app = Server("inventory-mcp")

INVENTORY = {
    "SKU123": {"stock": 10, "price": 29.99, "name": "Widget A"},
    "SKU456": {"stock": 0, "price": 49.99, "name": "Gadget B"},
    "SKU789": {"stock": 42, "price": 19.99, "name": "Tool C"},
    "SKU999": {"stock": 5, "price": 99.99, "name": "Premium X"},
}

@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="check_inventory",
            description="Check stock count for a SKU",
            inputSchema={
                "type": "object",
                "properties": {"sku": {"type": "string"}},
                "required": ["sku"]
            }
        ),
        Tool(
            name="get_price",
            description="Get price for a SKU",
            inputSchema={
                "type": "object",
                "properties": {"sku": {"type": "string"}},
                "required": ["sku"]
            }
        ),
        Tool(
            name="get_product_info",
            description="Get full product info (name, price, stock)",
            inputSchema={
                "type": "object",
                "properties": {"sku": {"type": "string"}},
                "required": ["sku"]
            }
        ),
        Tool(
            name="list_all_products",
            description="List all available products",
            inputSchema={"type": "object", "properties": {}}
        ),
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "check_inventory":
        sku = arguments.get("sku")
        if sku in INVENTORY:
            return [TextContent(type="text", text=f"Stock: {INVENTORY[sku]['stock']} units")]
        return [TextContent(type="text", text=f"SKU {sku} not found")]
    
    elif name == "get_price":
        sku = arguments.get("sku")
        if sku in INVENTORY:
            return [TextContent(type="text", text=f"Price: ${INVENTORY[sku]['price']}")]
        return [TextContent(type="text", text=f"SKU {sku} not found")]
    
    elif name == "get_product_info":
        sku = arguments.get("sku")
        if sku in INVENTORY:
            info = INVENTORY[sku]
            result = f"{info['name']} ({sku}): ${info['price']}, {info['stock']} in stock"
            return [TextContent(type="text", text=result)]
        return [TextContent(type="text", text=f"SKU {sku} not found")]
    
    elif name == "list_all_products":
        products = [f"{sku}: {info['name']} (${info['price']}, {info['stock']} units)" 
                   for sku, info in INVENTORY.items()]
        return [TextContent(type="text", text="\n".join(products))]
    
    raise ValueError(f"Unknown tool: {name}")

async def main():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())