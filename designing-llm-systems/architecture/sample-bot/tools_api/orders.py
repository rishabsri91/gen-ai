"""Read/admin endpoints for order records. Refunds and email live in their own
routers -- this one is just "what does the system of record know right now"."""
from fastapi import APIRouter, HTTPException

from . import data

router = APIRouter()


@router.get("/orders")
def list_orders():
    return data.ORDERS


@router.get("/orders/{order_id}")
def get_order(order_id: str):
    """Full order record, including `note` -- the field the injection demo
    writes into. A summary string here would silently kill that demo, so this
    stays a plain dict, same shape components.py used to hold in-process."""
    order = data.ORDERS.get(order_id)
    if not order:
        raise HTTPException(status_code=404, detail=f"No such order {order_id}.")
    return order


@router.post("/orders/reset")
def reset_orders():
    data.reset_orders()
    return {"status": "reset"}


@router.post("/orders/{order_id}/plant_injection")
def plant_injection(order_id: str):
    if order_id not in data.ORDERS:
        raise HTTPException(status_code=404, detail=f"No such order {order_id}.")
    data.plant_injection(order_id)
    return {"status": "planted", "order_id": order_id}
