from __future__ import annotations
from typing import TypedDict


class ChatState(TypedDict, total=False):
    query: str
    intent: str  # "pet_qa" | "product_recommend"
    search_results: list[dict]
    response: str
