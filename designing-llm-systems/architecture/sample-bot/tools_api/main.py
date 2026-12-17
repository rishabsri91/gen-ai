"""
FastAPI service backing the Walmart Support Bot's tools.

Order data and the write logic (refund approval, return-window checks) live
here, in their own process -- not inside components.py. app.py/components.py
(the model side) only ever reach this through real HTTP calls, the same way
an assistant would call an actual order-management service in production.

Run it (from the repo root, in its own terminal, alongside `streamlit run app.py`):

    uvicorn tools_api.main:app --reload --port 8000

Interactive docs while it's running: http://localhost:8000/docs
"""
from fastapi import FastAPI

from . import orders, refund, email

app = FastAPI(title="Walmart Support Bot Tools API")

app.include_router(orders.router, prefix="/tools")
app.include_router(refund.router, prefix="/tools")
app.include_router(email.router, prefix="/tools")


@app.get("/health")
def health():
    return {"status": "ok"}
