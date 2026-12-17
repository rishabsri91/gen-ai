from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import json, requests, os, textwrap, httpx, ssl
from wsgiref import headers
from openai import AzureOpenAI
import streamlit as st
from openai import OpenAI


# FastAPI app
app = FastAPI(
    title="Order Management API",
    description="API for managing customer orders, including details, cancellation, and refunds.",
    version="1.0.0",
)


@app.get("/")
async def read_root():
    return {"message": "Backend API is running"}


@app.get("/order/{order_id}")
async def get_order_details(order_id: str):
    """Dummy endpoint to fetch order details."""
    return {
        "order_id": order_id,
        "status": "Delivered",
        "items": [
            {"item_id": "123", "name": "Laptop", "qty": 1},
            {"item_id": "124", "name": "Mouse", "qty": 2},
        ],
        "message": "Order details fetched successfully"
    }


@app.post("/order/{order_id}/cancel")
async def cancel_order(order_id: str):
    """Dummy endpoint to cancel an order."""
    return {
        "order_id": order_id,
        "status": "Cancelled",
        "message": "Order has been successfully cancelled"
    }


@app.post("/order/{order_id}/refund")
async def issue_refund_order(order_id: str):
    """Dummy endpoint to issue refund."""
    return {
        "order_id": order_id,
        "status": "Refund Initiated",
        "refund_amount": 150.00,
        "message": "Refund has been initiated successfully"
    }