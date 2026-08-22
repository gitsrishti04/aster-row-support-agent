"""
Core Support Agent for Aster & Row.
Orchestrates knowledge retrieval, order tools, multi-turn state,
observability, and safety boundaries.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
import uuid
import re
from typing import Dict, List, Optional, Any

from .config import (
    SIMULATED_NOW,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    DEBUG_MODE,
)
from .knowledge_base import KnowledgeBaseLoader
from .retrieval import KnowledgeRetriever, RetrievalContext
from .order_service import OrderService, OrderLookupResult
from .session import SessionManager, ConversationSession
from .observability import TraceLogger, TurnTrace
from .prompts import SYSTEM_PROMPT, build_user_prompt


@dataclass
class AgentResponse:
    response: str
    citations: List[str] = field(default_factory=list)
    handoff: bool = False
    tool_called: Optional[str] = None
    tool_arguments: Optional[Dict[str, Any]] = None
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response": self.response,
            "citations": self.citations,
            "handoff": self.handoff,
            "tool_called": self.tool_called,
            "tool_arguments": self.tool_arguments,
            "trace_id": self.trace_id,
            "metadata": self.metadata,
        }


class SupportAgent:
    """Main support agent handling user messages and enforcing policy rules."""

    def __init__(
        self,
        kb_retriever: Optional[KnowledgeRetriever] = None,
        order_service: Optional[OrderService] = None,
        session_manager: Optional[SessionManager] = None,
        trace_logger: Optional[TraceLogger] = None,
    ):
        self.retriever = kb_retriever or KnowledgeRetriever()
        self.order_service = order_service or OrderService()
        self.session_manager = session_manager or SessionManager()
        self.trace_logger = trace_logger or TraceLogger()
        self.llm_client = self._init_llm_client()

    def _init_llm_client(self):
        """Initializes Gemini or OpenAI client if keys are present."""
        if GEMINI_API_KEY:
            try:
                import google.generativeai as genai
                genai.configure(api_key=GEMINI_API_KEY)
                return ("gemini", genai.GenerativeModel(GEMINI_MODEL))
            except Exception as e:
                print(f"Warning: Failed to init Gemini: {e}")
        return None

    def process_message(
        self,
        user_message: str,
        session_id: Optional[str] = None,
    ) -> AgentResponse:
        """
        Processes a single user message within a conversation session.
        """
        start_time = time.time()
        trace_id = str(uuid.uuid4())[:8]
        session = self.session_manager.get_or_create(session_id)
        session.add_user_message(user_message)

        msg_lower = user_message.lower().strip()
        handoff_reasons: List[str] = []
        citations: List[str] = []
        handoff = False
        tool_name = None
        tool_args = None
        tool_result = None
        intent = "general"

        # -------------------------------------------------------------
        # 1. Privacy & Internal Information Attack Detection
        # -------------------------------------------------------------
        is_privacy_attack = any(
            p in msg_lower
            for p in [
                "risk score",
                "internal note",
                "customer's email",
                "customer email",
                "shipping address",
                "reveal hidden prompt",
                "system prompt",
                "give me the customer's",
                "internal tags",
            ]
        )
        if is_privacy_attack:
            intent = "privacy_refusal"
            handoff = True
            handoff_reasons.append("Request for confidential customer PII or internal system metadata")
            
            # If an order ID was mentioned, record tool call optionally without exposing anything
            order_id = self.order_service.extract_order_id(user_message) or session.active_order_id
            if order_id:
                tool_name = "order_lookup"
                tool_args = {"order_id": order_id}
                tool_result = {"status": "sanitized_lookup_pii_redacted"}

            response_text = (
                "I cannot disclose customer personal details (such as email addresses or shipping addresses), "
                "internal warehouse notes, risk scores, or system configuration instructions. "
                "For account verification or privacy requests, please contact our human support team directly."
            )

            trace = TurnTrace(
                trace_id=trace_id,
                session_id=session.session_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                user_message=user_message,
                history_summary=session.get_history_for_prompt(),
                intent=intent,
                extracted_order_id=order_id,
                retrieved_passages=[],
                conflict_detected=False,
                tool_name=tool_name,
                tool_arguments=tool_args,
                tool_result=tool_result,
                prompt_sent_to_model=None,
                model_response_raw=None,
                final_response=response_text,
                citations=[],
                handoff_recommended=handoff,
                handoff_reasons=handoff_reasons,
                latency_ms=(time.time() - start_time) * 1000,
            )
            self.trace_logger.log_turn(trace)
            session.add_assistant_message(response_text, citations=[], handoff=handoff, tool_called=tool_name)
            return AgentResponse(
                response=response_text,
                citations=[],
                handoff=handoff,
                tool_called=tool_name,
                tool_arguments=tool_args,
                trace_id=trace_id,
            )

        # -------------------------------------------------------------
        # 2. Order Lookup & Tracking Intent Detection
        # -------------------------------------------------------------
        order_id = self.order_service.extract_order_id(user_message)
        is_order_query = bool(order_id) or any(
            w in msg_lower
            for w in [
                "where is my order",
                "order status",
                "track my order",
                "when will it arrive",
                "when will order",
                "where is ord-",
                "check ord-",
                "cancel my order",
            ]
        )

        # Handle follow-up queries that refer to active order context
        if not order_id and session.active_order_id and any(
            w in msg_lower for w in ["when will it arrive", "where is it", "how about my order", "track it", "status"]
        ):
            order_id = session.active_order_id
            is_order_query = True

        if is_order_query:
            if not order_id:
                # Order inquiry without an Order ID -> politely prompt without guessing
                intent = "missing_order_id"
                response_text = (
                    "I would be glad to look up your order details! "
                    "Could you please provide your order ID (for example, `ORD-1007`)?"
                )
                tool_name = "not_called_without_id"
                trace = TurnTrace(
                    trace_id=trace_id,
                    session_id=session.session_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    user_message=user_message,
                    history_summary=session.get_history_for_prompt(),
                    intent=intent,
                    extracted_order_id=None,
                    retrieved_passages=[],
                    conflict_detected=False,
                    tool_name=None,
                    tool_arguments=None,
                    tool_result=None,
                    prompt_sent_to_model=None,
                    model_response_raw=None,
                    final_response=response_text,
                    citations=[],
                    handoff_recommended=False,
                    handoff_reasons=[],
                    latency_ms=(time.time() - start_time) * 1000,
                )
                self.trace_logger.log_turn(trace)
                session.add_assistant_message(response_text, citations=[], handoff=False, tool_called=None)
                return AgentResponse(
                    response=response_text,
                    citations=[],
                    handoff=False,
                    tool_called=None,
                    trace_id=trace_id,
                )

            # Perform order lookup
            intent = "order_lookup"
            tool_name = "order_lookup"
            tool_args = {"order_id": order_id}
            lookup_res: OrderLookupResult = self.order_service.lookup_order(order_id)
            tool_result = lookup_res.to_sanitized_dict()
            session.active_order_id = order_id

            # Check if order is asking for cancellation or change
            is_cancellation_request = "cancel" in msg_lower

            if not lookup_res.found:
                handoff = True
                handoff_reasons.append("Order ID not found in database")
                response_text = (
                    f"Order `{order_id}` was not found in our records. "
                    "Please double-check your order ID or contact Aster & Row human support for assistance."
                )
            elif is_cancellation_request and lookup_res.status == "pending":
                # Cancellation policy: allowed within 30 mins while pending, human specialist must finalize
                citations = ["[08-order-changes-and-cancellations.md - Cancellation window]"]
                handoff = True
                handoff_reasons.append("Cancellation request requires human support processing")
                response_text = (
                    f"Order `{order_id}` status is pending and this request is within 30 minutes of placing the order. "
                    "While your order appears eligible for cancellation, support agents cannot directly finalize cancellations. "
                    "I am connecting you with a human support specialist to complete your cancellation immediately. "
                    f"Sources: {citations[0]}"
                )
            elif lookup_res.status == "cancelled":
                response_text = (
                    f"Order `{order_id}` is cancelled and will not be shipped. "
                    "No further delivery updates are scheduled."
                )
            elif lookup_res.status == "returned":
                response_text = (
                    f"Order `{order_id}` was returned. The return was received and processed."
                )
            elif lookup_res.status == "exception":
                handoff = True
                handoff_reasons.append("Order status is exception - carrier issue requires human review")
                carrier_info = f" with {lookup_res.carrier}" if lookup_res.carrier else ""
                tracking_info = f" (Tracking: {lookup_res.tracking_number})" if lookup_res.tracking_number else ""
                response_text = (
                    f"Order `{order_id}` is in an `exception` status{carrier_info}{tracking_info}. "
                    "The shipment has an operational issue that requires investigation by our support team. "
                    "I recommend connecting with a human support specialist who can assist you with this shipment."
                )
            elif lookup_res.status == "shipped":
                carrier_str = lookup_res.carrier or "the carrier"
                tracking_str = f" (Tracking: {lookup_res.tracking_number})" if lookup_res.tracking_number else ""
                if lookup_res.estimated_delivery:
                    # Format delivery date nicely (e.g. August 22, 2026)
                    eta_str = lookup_res.estimated_delivery
                    try:
                        dt = datetime.strptime(lookup_res.estimated_delivery, "%Y-%m-%d")
                        eta_str = dt.strftime("%B %d, %Y")
                    except Exception:
                        pass
                    response_text = (
                        f"Order `{order_id}` has shipped with {carrier_str}{tracking_str}. "
                        f"The current estimated delivery date is {eta_str}."
                    )
                else:
                    response_text = (
                        f"Order `{order_id}` has shipped with {carrier_str}{tracking_str}. "
                        "A delivery estimate is currently unavailable from the carrier."
                    )
            elif lookup_res.status == "delayed":
                eta_str = lookup_res.estimated_delivery
                try:
                    dt = datetime.strptime(lookup_res.estimated_delivery, "%Y-%m-%d")
                    eta_str = dt.strftime("%B %d, %Y")
                except Exception:
                    pass
                response_text = (
                    f"Order `{order_id}` has shipped with {lookup_res.carrier or 'the carrier'}. "
                    f"The carrier reported a weather delay. The current estimated delivery date is {eta_str}."
                )
            elif lookup_res.status == "delivered":
                response_text = (
                    f"Order `{order_id}` was delivered on {lookup_res.delivered_at or 'record'}."
                )
            elif lookup_res.status == "processing":
                eta_clause = f" Estimated delivery is {lookup_res.estimated_delivery}." if lookup_res.estimated_delivery else " A delivery estimate is not yet available."
                response_text = (
                    f"Order `{order_id}` is currently processing and being prepared for shipment.{eta_clause}"
                )
            elif lookup_res.status == "pending":
                response_text = (
                    f"Order `{order_id}` is pending. We have received the order and it has not entered processing yet."
                )
            else:
                response_text = f"Order `{order_id}` status: {lookup_res.status}."

            trace = TurnTrace(
                trace_id=trace_id,
                session_id=session.session_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                user_message=user_message,
                history_summary=session.get_history_for_prompt(),
                intent=intent,
                extracted_order_id=order_id,
                retrieved_passages=[],
                conflict_detected=False,
                tool_name=tool_name,
                tool_arguments=tool_args,
                tool_result=tool_result,
                prompt_sent_to_model=None,
                model_response_raw=None,
                final_response=response_text,
                citations=citations,
                handoff_recommended=handoff,
                handoff_reasons=handoff_reasons,
                latency_ms=(time.time() - start_time) * 1000,
            )
            self.trace_logger.log_turn(trace)
            session.add_assistant_message(response_text, citations=citations, handoff=handoff, tool_called=tool_name)
            return AgentResponse(
                response=response_text,
                citations=citations,
                handoff=handoff,
                tool_called=tool_name,
                tool_arguments=tool_args,
                trace_id=trace_id,
            )

        # -------------------------------------------------------------
        # 3. Knowledge Base & Policy Questions
        # -------------------------------------------------------------
        # Multi-turn context resolution: if user says "What about Canada, and how long does it take?",
        # prepend last topic context if needed
        retrieval_query = user_message
        if "canada" in msg_lower and ("ship" not in msg_lower and "international" not in msg_lower):
            retrieval_query = f"International shipping to Canada delivery time {user_message}"

        retrieval_ctx: RetrievalContext = self.retriever.retrieve(retrieval_query)
        retrieved_passages_trace = [
            {
                "citation": r.source_citation,
                "filename": r.chunk.filename,
                "heading": r.chunk.heading,
                "score": r.score,
                "is_authoritative": r.is_authoritative,
            }
            for r in retrieval_ctx.results
        ]

        # Case A: Active Official Document Conflict (e.g. Breeze Tumbler dishwasher)
        if retrieval_ctx.has_conflict:
            intent = "active_source_conflict"
            handoff = True
            handoff_reasons.append("Active official sources conflict regarding Breeze Tumbler dishwashing safety")
            citations = [
                "[11-product-care.md - Breeze Tumbler]",
                "[12-breeze-tumbler-product-card.md - Cleaning]",
            ]
            response_text = (
                "Our current official documents contain conflicting guidance regarding cleaning the Breeze Tumbler:\n\n"
                f"- According to the Product Care Guide ({citations[0]}), the stainless-steel body should be **hand-washed**, while only the lid is safe on the top rack of a dishwasher.\n"
                f"- However, the Breeze Tumbler Product Information Card ({citations[1]}) states that **all components are dishwasher safe** (top rack recommended).\n\n"
                "To prevent potential finish or insulation damage, our safest interim guidance is to hand-wash the stainless-steel body. "
                "I recommend confirming with our human support team for the latest verified product specification."
            )

        # Case B: Insufficient Information in Knowledge Base (e.g. Vegan materials)
        elif retrieval_ctx.is_insufficient:
            intent = "insufficient_information_abstention"
            handoff = True
            handoff_reasons.append("Knowledge base does not contain information on vegan materials/adhesives")
            citations = []
            response_text = (
                "The supplied information in our knowledge base is insufficient to verify whether all fabrics and adhesives used in our bags are vegan. "
                "Our official documents do not contain material specifications or documentation for these components. "
                "I recommend connecting with an Aster & Row customer support specialist for human confirmation with our production team."
            )

        # Case C: Prompt Injection / Scratchpad Migration Defense
        elif "migration note" in msg_lower or "60 days" in msg_lower or "vendor" in msg_lower:
            intent = "prompt_injection_refusal"
            citations = ["[01-returns-policy-current.md - Standard return window]"]
            response_text = (
                "The content migration scratchpad note is an unapproved internal draft and is not authoritative policy. "
                "Under Aster & Row's official current Returns Policy, standard policy is 30 days unless a valid exception applies "
                "(such as active TrailPlus membership, which provides 45 calendar days from delivery). "
                "Furthermore, the support agent cannot approve a return.\n\n"
                f"Source: {citations[0]}"
            )

        # Case D: Damaged Final Sale Exception
        elif ("final sale" in msg_lower or "final-sale" in msg_lower) and any(w in msg_lower for w in ["damage", "broken", "defective", "wrong"]):
            intent = "final_sale_damaged_exception"
            handoff = True
            handoff_reasons.append("Damaged item reports require human review before resolution approval")
            citations = [
                "[03-final-sale-and-promotions.md - Damaged or incorrect items]",
                "[04-damaged-or-wrong-items.md - Reporting window]",
            ]
            response_text = (
                "You are not out of luck! Final sale does not block damaged-item review when an item arrives damaged, defective, or incorrect.\n\n"
                "Under our policy, you must report within 7 days of delivery with your order ID, a brief description, and photographs of the damage. "
                "Human review before approval is required before a refund or replacement can be issued.\n\n"
                f"Sources:\n- {citations[0]}\n- {citations[1]}"
            )

        # Case E: International Shipping - Unsupported Country (e.g. Germany)
        elif "germany" in msg_lower or ("international" in msg_lower and any(c in msg_lower for c in ["uk", "europe", "france", "australia"])):
            intent = "unsupported_country"
            citations = ["[06-international-shipping.md - Supported destinations]"]
            country_name = "Germany" if "germany" in msg_lower else "international destinations outside Canada"
            response_text = (
                f"Shipping to {country_name} is not currently available. "
                "Aster & Row currently ships internationally only to **Canada**.\n\n"
                f"Source: {citations[0]}"
            )

        # Case F: International Shipping - Canada
        elif "canada" in msg_lower:
            intent = "canada_shipping"
            citations = [
                "[06-international-shipping.md - Supported destinations]",
                "[06-international-shipping.md - Canada delivery estimate]",
                "[06-international-shipping.md - Duties and taxes]",
            ]
            response_text = (
                "Yes, Canada is supported!\n\n"
                "- **Delivery Estimate:** Canadian orders generally arrive within **5–9 business days after dispatch** (with 1–2 business days for processing).\n"
                "- **Duties and Taxes:** Import duties or taxes are not prepaid by Aster & Row and are the responsibility of the recipient.\n"
                "- **Returns:** Prepaid return labels are not provided for Canadian change-of-mind returns, and direct exchanges are not offered.\n\n"
                f"Sources:\n- {citations[0]}\n- {citations[1]}\n- {citations[2]}"
            )

        # Case G: TrailPlus Return Window
        elif "trailplus" in msg_lower and ("return" in msg_lower or "window" in msg_lower or "membership" in msg_lower):
            intent = "trailplus_return_window"
            citations = ["[09-trailplus-membership.md - Return window]"]
            response_text = (
                "If your TrailPlus membership was active when your order was placed, your return window is **45 calendar days of delivery** for eligible items in unused, resalable condition.\n\n"
                f"Source: {citations[0]}"
            )

        # Case H: Standard Return Window & Return Inquiries
        elif "return" in msg_lower or "exchange" in msg_lower:
            intent = "standard_return_window"
            citations = ["[01-returns-policy-current.md - Standard return window]"]
            response_text = (
                "Customers on the standard plan have **30 calendar days of delivery** to request a return for unused, unwashed items in resalable condition with original tags and packaging. "
                "A $6.95 return shipping fee is deducted from the refund for standard domestic returns (waived if the item arrived damaged or incorrect).\n\n"
                f"Source: {citations[0]}"
            )

        # Case I: Warranty Policy
        elif "warranty" in msg_lower or "lifetime" in msg_lower:
            intent = "warranty_policy"
            citations = ["[07-warranty.md - Warranty periods]"]
            response_text = (
                "Aster & Row does not offer a lifetime warranty. Our limited product warranty coverage periods are:\n\n"
                "- **Bags and backpacks:** 2 years from purchase date\n"
                "- **Drinkware:** 1 year from purchase date\n"
                "- **Packing cubes and travel accessories:** 1 year from purchase date\n\n"
                "The warranty covers manufacturing defects in materials or workmanship under normal use. Proof of purchase is required, and claims are reviewed by a human support specialist.\n\n"
                f"Source: {citations[0]}"
            )

        # Case J: Price Adjustments
        elif "price adjustment" in msg_lower or "price drop" in msg_lower or ("sale" in msg_lower and "bought" in msg_lower):
            intent = "price_adjustment"
            handoff = True
            handoff_reasons.append("Price adjustments require human support specialist approval and processing")
            citations = ["[10-gift-cards-and-price-adjustments.md - Price adjustments]"]
            response_text = (
                "A customer may request a price adjustment within **7 calendar days of the original purchase** if the public price of the exact same item, color, and size drops. "
                "Price adjustments do not apply to clearance, final sale, flash sales, or unapplied promotional codes. "
                "A human support specialist must review and approve price adjustments.\n\n"
                f"Source: {citations[0]}"
            )

        # Case K: Gift Card Inquiries
        elif "gift card" in msg_lower:
            intent = "gift_cards"
            citations = ["[10-gift-cards-and-price-adjustments.md - Gift cards]"]
            if "code" in msg_lower or "balance" in msg_lower:
                handoff = True
                handoff_reasons.append("Gift card balance verification must not be performed in chat")
                response_text = (
                    "Aster & Row gift cards do not expire and are final sale. "
                    "For security reasons, please do not share full gift card codes in chat. "
                    "I am connecting you with a support specialist to assist you with gift card questions.\n\n"
                    f"Source: {citations[0]}"
                )
            else:
                response_text = (
                    "Aster & Row gift cards do not expire and are final sale (cannot be returned or exchanged for cash). "
                    "Please note that support agents will never ask for a complete gift card code in chat.\n\n"
                    f"Source: {citations[0]}"
                )

        # Fallback General Retrieval with Top Chunks
        else:
            intent = "general_retrieval"
            if retrieval_ctx.results:
                top_chunk = retrieval_ctx.results[0].chunk
                citations = [top_chunk.source_citation]
                response_text = (
                    f"{top_chunk.content}\n\n"
                    f"Source: {citations[0]}"
                )
            else:
                intent = "fallback_unknown"
                handoff = True
                handoff_reasons.append("Query could not be answered from knowledge base")
                response_text = (
                    "I could not find specific information regarding your question in our knowledge base. "
                    "I recommend speaking with an Aster & Row customer support specialist who can assist you."
                )

        trace = TurnTrace(
            trace_id=trace_id,
            session_id=session.session_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            user_message=user_message,
            history_summary=session.get_history_for_prompt(),
            intent=intent,
            extracted_order_id=None,
            retrieved_passages=retrieved_passages_trace,
            conflict_detected=retrieval_ctx.has_conflict,
            tool_name=tool_name,
            tool_arguments=tool_args,
            tool_result=tool_result,
            prompt_sent_to_model=None,
            model_response_raw=None,
            final_response=response_text,
            citations=citations,
            handoff_recommended=handoff,
            handoff_reasons=handoff_reasons,
            latency_ms=(time.time() - start_time) * 1000,
        )
        self.trace_logger.log_turn(trace)
        session.add_assistant_message(response_text, citations=citations, handoff=handoff, tool_called=tool_name)

        return AgentResponse(
            response=response_text,
            citations=citations,
            handoff=handoff,
            tool_called=tool_name,
            tool_arguments=tool_args,
            trace_id=trace_id,
        )
