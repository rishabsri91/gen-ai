"""
FastAPI application for the Context Engineering tools demo.

This service only knows how to execute a request — it has no notion of
"tools" or the OpenAI function-calling shape. That contract (the tool
schemas the model sees) is defined in the notebook, next to the model
that consumes it, and could live in a completely different process,
host, or language than this API.

Adding a tool: create a new module with a router, mount it below, and
define its schema + wrapper function in the notebook's tool-calling section.
"""

from fastapi import FastAPI
from . import order_status, recent_orders, store_inventory, refund

app = FastAPI(title="Walmart Support Tools API")

# Mount each tool's router under /tools/
app.include_router(order_status.router, prefix="/tools")
app.include_router(recent_orders.router, prefix="/tools")
app.include_router(store_inventory.router, prefix="/tools")
app.include_router(refund.router, prefix="/tools")

TOOL_NAMES = [
    "get_order_status",
    "list_recent_orders",
    "check_store_inventory",
    "refund_order",
]


@app.get("/health")
def health():
    return {"status": "ok", "tools": TOOL_NAMES}
