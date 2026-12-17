"""Process a refund for a specific item in an order."""

import uuid
from fastapi import APIRouter
from pydantic import BaseModel
from .data import ORDERS

router = APIRouter()


class RefundRequest(BaseModel):
    order_id: str
    item_id: str
    reason: str


@router.post("/refund_order")
def refund_order(req: RefundRequest):
    order = ORDERS.get(req.order_id)
    if not order:
        return {"error": f"Order {req.order_id!r} not found.", "success": False}

    item = next((i for i in order["items"] if i["id"] == req.item_id), None)
    if not item:
        return {
            "error": f"Item {req.item_id!r} not found in order {req.order_id!r}.",
            "success": False,
        }

    refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
    refund_amount = round(item["price"] * item["quantity"], 2)

    # Mutate in-memory state — resets on server restart
    order["refunds"].append({
        "refund_id": refund_id,
        "item_id": req.item_id,
        "item_name": item["name"],
        "amount": refund_amount,
        "reason": req.reason,
        "status": "approved",
    })

    return {
        "success": True,
        "refund_id": refund_id,
        "order_id": req.order_id,
        "item_name": item["name"],
        "refund_amount": refund_amount,
        "status": "approved",
        "note": "Refund approved. Funds will appear on the original payment method in 3-5 business days.",
    }
