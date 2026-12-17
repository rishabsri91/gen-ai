"""Check store inventory for an item at a specific store."""

from fastapi import APIRouter
from pydantic import BaseModel
from .data import STORE_INVENTORY

router = APIRouter()


class InventoryRequest(BaseModel):
    item_name: str
    store_id: str


@router.post("/check_store_inventory")
def check_store_inventory(req: InventoryRequest):
    store = STORE_INVENTORY.get(req.store_id)
    if not store:
        return {"error": f"Store {req.store_id!r} not found in inventory system.", "in_stock": False}

    # Case-insensitive item lookup
    item_data = next(
        (v for k, v in store.items() if k.lower() == req.item_name.lower()),
        None,
    )
    if item_data is None:
        return {
            "item_name": req.item_name,
            "store_id": req.store_id,
            "in_stock": False,
            "note": "Item not found in this store's inventory.",
        }

    return {
        "item_name": req.item_name,
        "store_id": req.store_id,
        "in_stock": item_data["in_stock"],
        "quantity": item_data["quantity"],
        "aisle": item_data["aisle"],
    }
