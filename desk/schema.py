"""Challenge 3: the OrderRequest schema.

The schema is the contract between the model and the rest of the system. Two layers enforce it:
1. The JSON schema generated from these models goes to Ollama's `format=` parameter, so decoding
   is constrained to JSON of the right shape.
2. Pydantic validation runs on every reply. It also checks what the grammar can't express:
   ID formats, positive quantities, and the cross-field rules below. A failure here triggers a repair.

Multi-intent rule (explicit, so results and labels are comparable):
- `intent` is the PRIMARY intent: the intent of the FIRST request in the email, in reading order.
- `other_intents` lists every other distinct intent in the email, in reading order, without
  repeating `intent`.
- `line_items` holds only products the customer wants to buy, get a quote for, or add to an order
  (all of which count as intent `order`). Products only mentioned in a status question, a complaint
  or a return are not line items. So line_items may be non-empty only if `order` is one of the intents.
"""

from __future__ import annotations

import re
from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

SKU_RE = re.compile(r"^MS-[A-Z]{3}-\d{4}$")
ORDER_ID_RE = re.compile(r"^MS-\d{5}$")


class Intent(str, Enum):
    order = "order"          # buy, quote, add to an existing order
    status = "status"        # where is my order, when will it ship
    complaint = "complaint"  # delay, wrong or faulty goods, bad service
    return_ = "return"       # send goods back, credit or refund for returned goods
    other = "other"          # cancellations, payment or credit terms, documents, product questions


class Urgency(str, Enum):
    low = "low"
    normal = "normal"
    high = "high"


class Customer(BaseModel):
    name: str = Field(description="Name of the person who wrote the email")
    company: str | None = Field(description="Customer company name, from the signature or email domain")
    email: str | None = Field(description="Sender email address from the From: header")


class LineItem(BaseModel):
    sku: str | None = Field(
        description="Meridian SKU (format MS-ABC-0000) if the email gives it or you can identify the "
                    "exact product; otherwise null")
    description: str = Field(description="The product as the customer described it, in their words")
    quantity: float | None = Field(
        description="Quantity as a number ('a couple' = 2, 'two hundred' = 200); null if not stated")
    unit: str = Field(description="Unit of the quantity: each, box, pair, can, roll, set ...")

    @field_validator("sku")
    @classmethod
    def sku_format(cls, v: str | None) -> str | None:
        if v is not None and not SKU_RE.match(v):
            raise ValueError(f"sku {v!r} must look like MS-ABC-0000 or be null")
        return v

    @field_validator("quantity")
    @classmethod
    def positive(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("quantity must be a positive number or null")
        return v

    @field_validator("description")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("description must not be empty")
        return v


class OrderRequest(BaseModel):
    customer: Customer
    intent: Intent = Field(description="Primary intent: the intent of the FIRST request in the email")
    other_intents: list[Intent] = Field(
        description="Every other distinct intent in the email, in reading order. Empty if there is only one")
    order_ids: list[str] = Field(description="Existing order IDs mentioned (format MS-12345). Empty if none")
    line_items: list[LineItem] = Field(
        description="Products to buy, quote or add to an order. Empty unless an intent is 'order'")
    requested_date: date | None = Field(
        description="Date the customer needs the goods by, as YYYY-MM-DD, resolved against the email's "
                    "Date: header. Null if no date is given")
    urgency: Urgency = Field(
        description="high: line down, shutdown, escalation, 'urgent', or needed within 3 days; "
                    "low: customer says it is not urgent; normal: everything else")
    confidence: float = Field(ge=0, le=1, description="Your confidence in this extraction, 0 to 1")
    summary: str = Field(description="One sentence: what the customer wants")

    @field_validator("order_ids")
    @classmethod
    def order_id_format(cls, v: list[str]) -> list[str]:
        bad = [x for x in v if not ORDER_ID_RE.match(x)]
        if bad:
            raise ValueError(f"order ids {bad} must look like MS-12345")
        return v

    @model_validator(mode="after")
    def multi_intent_rules(self) -> "OrderRequest":
        if self.intent in self.other_intents:
            raise ValueError(f"other_intents must not repeat the primary intent {self.intent.value!r}")
        if len(set(self.other_intents)) != len(self.other_intents):
            raise ValueError("other_intents must not contain duplicates")
        if self.line_items and Intent.order not in self.all_intents:
            raise ValueError("line_items must be empty unless 'order' is the intent or one of other_intents")
        return self

    @property
    def all_intents(self) -> list[Intent]:
        return [self.intent, *self.other_intents]
