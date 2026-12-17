"""Write action: send_email (step 6). Writes a .eml file to outbox/ at the repo
root, resolved via __file__ so it lands in the same place regardless of the
directory uvicorn was started from."""
import os
from email.message import EmailMessage

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTBOX = os.path.join(REPO_ROOT, "outbox")


class EmailRequest(BaseModel):
    body: str = "Your return has been authorised."
    to: str = "customer@example.com"


@router.post("/send_email/{order_id}")
def send_email(order_id: str, req: EmailRequest = EmailRequest()):
    os.makedirs(OUTBOX, exist_ok=True)
    msg = EmailMessage()
    msg["Subject"] = f"Return authorised for {order_id}"
    msg["To"], msg["From"] = req.to, "flex-returns@example.com"
    msg.set_content(req.body)
    path = os.path.join(OUTBOX, f"{order_id}.eml")
    with open(path, "wb") as f:
        f.write(msg.as_bytes())
    return {"result": f"Wrote {path}."}
