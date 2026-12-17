"""GET order status by order_id."""

from fastapi import APIRouter
from pydantic import BaseModel
from .data import ORDERS

router = APIRouter()


class OrderStatusRequest(BaseModel):
    order_id: str


@router.post("/get_order_status")
def get_order_status(req: OrderStatusRequest):
    order = ORDERS.get(req.order_id)
    if not order:
        return {"error": f"Order {req.order_id!r} not found.", "order_id": req.order_id}
    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "order_date": order["order_date"],
        "delivery_date": order["delivery_date"],
        "payment_method": order["payment_method"],
        "items": order["items"],
        "refunds": order["refunds"],
    }
