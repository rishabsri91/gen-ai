from typing import List, Optional

from pydantic import BaseModel


class Message(BaseModel):
    role: str
    content: str


class ChatPayload(BaseModel):
    messages: List[Message]


class Product(BaseModel):
    sku_id: str
    title: str
    subcategory: str
    price: float
    attrs: str
    variants: Optional[List[str]] = None


class ChatResponse(BaseModel):
    answer: str
    products: List[Product]
    rewritten_query: Optional[str] = None
