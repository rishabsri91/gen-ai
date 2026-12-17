"""Write action: issue_refund (step 6). The approval-threshold and return-window
gates live here, next to the state they guard, not in the model-calling process."""
from fastapi import APIRouter
from pydantic import BaseModel

from . import data, policy

router = APIRouter()


class RefundRequest(BaseModel):
    approved: bool = False


@router.post("/issue_refund/{order_id}")
def issue_refund(order_id: str, req: RefundRequest = RefundRequest()):
    order = data.ORDERS.get(order_id)
    if not order:
        return {"result": f"No such order {order_id}."}

    # Window check first: an out-of-window return is refused outright and never
    # reaches the approval gate, no matter the value.
    if not policy.in_return_window(order):
        return {"result": (f"DENIED: {order_id} was delivered {order['delivered']} and is "
                            f"outside the {policy.return_window_days(order)}-day return window.")}

    threshold = policy.approval_threshold()
    if order["value"] >= threshold and not req.approved:
        return {"result": (f"HOLD: {order_id} is ${order['value']:.2f}, above the "
                            f"${threshold:.0f} threshold. Manager approval required.")}

    order["status"] = "refunded"
    return {"result": f"Refund issued instantly on {order_id} for ${order['value']:.2f}."}
