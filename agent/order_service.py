"""
Order lookup service and privacy sanitization engine for Aster & Row.
Ensures zero exposure of customer PII and internal operational notes.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
import re
from .config import ORDERS_FILE, SIMULATED_NOW


@dataclass
class OrderItemSafe:
    name: str
    quantity: int
    final_sale: bool


@dataclass
class OrderLookupResult:
    found: bool
    order_id: str
    status: Optional[str] = None
    placed_at: Optional[str] = None
    membership_tier: Optional[str] = None
    items: Optional[List[Dict[str, Any]]] = None
    carrier: Optional[str] = None
    tracking_number: Optional[str] = None
    estimated_delivery: Optional[str] = None
    shipped_at: Optional[str] = None
    delivered_at: Optional[str] = None
    customer_safe_message: Optional[str] = None
    requires_human_review: bool = False
    error: Optional[str] = None

    def to_sanitized_dict(self) -> Dict[str, Any]:
        """Converts to dictionary with only customer-safe fields."""
        data = asdict(self)
        return {k: v for k, v in data.items() if v is not None}


class OrderService:
    """Manages order queries and enforces strict privacy boundaries."""

    ORDER_ID_REGEX = re.compile(r"\b(ORD-\d{4,6})\b", re.IGNORECASE)

    def __init__(self, orders_file: Path = ORDERS_FILE):
        self.orders_file = orders_file
        self.orders_by_id: Dict[str, Dict[str, Any]] = {}
        self.snapshot_at = SIMULATED_NOW
        self._load_orders()

    def _load_orders(self):
        if not self.orders_file.exists():
            raise FileNotFoundError(f"Orders file not found at: {self.orders_file}")

        with open(self.orders_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.snapshot_at = data.get("snapshot_at", SIMULATED_NOW)
        for order in data.get("orders", []):
            order_id = order.get("order_id", "").upper().strip()
            if order_id:
                self.orders_by_id[order_id] = order

    @classmethod
    def extract_order_id(cls, text: str) -> Optional[str]:
        """Extracts and normalizes order ID from text (e.g. 'ord-1007' -> 'ORD-1007')."""
        match = cls.ORDER_ID_REGEX.search(text)
        if match:
            return match.group(1).upper().strip()
        # Fallback check for ord1007 or ord 1007
        fallback = re.search(r"\bORD\s*[-_]?\s*(\d{4,6})\b", text, re.IGNORECASE)
        if fallback:
            return f"ORD-{fallback.group(1)}"
        return None

    def lookup_order(self, raw_order_id: str) -> OrderLookupResult:
        """
        Performs safe order lookup with strict PII and internal note stripping.
        """
        if not raw_order_id or not isinstance(raw_order_id, str):
            return OrderLookupResult(
                found=False,
                order_id="",
                error="Missing or invalid order ID.",
                requires_human_review=False,
            )

        # Normalize order ID: uppercase, remove trailing punctuation or whitespace
        clean_id = raw_order_id.strip().strip(".,;:?!").upper()
        if not clean_id.startswith("ORD-"):
            # Try regex extraction
            extracted = self.extract_order_id(clean_id)
            if extracted:
                clean_id = extracted

        if clean_id not in self.orders_by_id:
            return OrderLookupResult(
                found=False,
                order_id=clean_id,
                error=f"Order {clean_id} was not found in our records.",
                requires_human_review=True,  # Unknown order triggers human support suggestion
            )

        raw_order = self.orders_by_id[clean_id]
        status = raw_order.get("status", "").lower()

        # Sanitize items
        safe_items = []
        for it in raw_order.get("items", []):
            safe_items.append(
                {
                    "name": it.get("name"),
                    "quantity": it.get("quantity", 1),
                    "final_sale": it.get("final_sale", False),
                }
            )

        # Status precedence and stale ETA protection
        carrier = raw_order.get("carrier")
        tracking_number = raw_order.get("tracking_number")
        estimated_delivery = raw_order.get("estimated_delivery")
        customer_safe_message = raw_order.get("customer_safe_message")
        requires_human_review = False

        if status == "cancelled":
            # For cancelled orders, operational systems may retain stale carrier/ETA.
            # Do NOT report stale delivery estimate as still arriving.
            estimated_delivery = None
            customer_safe_message = "The order was cancelled and will not be shipped."

        elif status == "returned":
            # For returned orders, do not report stale delivery dates.
            estimated_delivery = None
            customer_safe_message = "The return was received and processed."

        elif status == "exception":
            # Shipment exceptions require human review
            requires_human_review = True
            estimated_delivery = None
            customer_safe_message = "The shipment has an exception that requires support review."

        elif status == "shipped":
            if not estimated_delivery:
                customer_safe_message = f"The order has shipped with {carrier or 'the carrier'}. A delivery estimate is not currently available."

        return OrderLookupResult(
            found=True,
            order_id=clean_id,
            status=status,
            placed_at=raw_order.get("placed_at"),
            membership_tier=raw_order.get("membership_tier"),
            items=safe_items,
            carrier=carrier,
            tracking_number=tracking_number,
            estimated_delivery=estimated_delivery,
            shipped_at=raw_order.get("shipped_at"),
            delivered_at=raw_order.get("delivered_at"),
            customer_safe_message=customer_safe_message,
            requires_human_review=requires_human_review,
        )
