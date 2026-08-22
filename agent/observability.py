"""
Observability and structured tracing for Aster & Row Support Agent.
Captures turns, retrieved context, tool calls, and handoff decisions.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
import logging
from .config import LOGS_DIR, DEBUG_MODE


@dataclass
class TurnTrace:
    trace_id: str
    session_id: str
    timestamp: str
    user_message: str
    history_summary: List[Dict[str, str]]
    intent: str
    extracted_order_id: Optional[str]
    retrieved_passages: List[Dict[str, Any]]
    conflict_detected: bool
    tool_name: Optional[str]
    tool_arguments: Optional[Dict[str, Any]]
    tool_result: Optional[Dict[str, Any]]
    prompt_sent_to_model: Optional[str]
    model_response_raw: Optional[str]
    final_response: str
    citations: List[str]
    handoff_recommended: bool
    handoff_reasons: List[str]
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TraceLogger:
    """Writes JSONL structured logs to disk and emits formatted debug logs."""

    def __init__(self, log_dir: Path = LOGS_DIR):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / f"agent_traces_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"

        # Setup standard Python logger
        self.logger = logging.getLogger("AsterRowAgent")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "[%(asctime)s] [%(levelname)s] [Trace:%(name)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.DEBUG if DEBUG_MODE else logging.INFO)

    def log_turn(self, trace: TurnTrace):
        """Persists turn trace to JSONL file and logs debug info."""
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")

        if DEBUG_MODE:
            self.logger.debug(f"--- Turn Trace [{trace.trace_id}] ---")
            self.logger.debug(f"User: {trace.user_message}")
            if trace.tool_name:
                self.logger.debug(f"Tool Call: {trace.tool_name}({trace.tool_arguments}) -> Result: {trace.tool_result}")
            if trace.retrieved_passages:
                sources = [p.get("citation") for p in trace.retrieved_passages]
                self.logger.debug(f"Retrieved Sources: {sources}")
            if trace.conflict_detected:
                self.logger.warning("Active document conflict detected!")
            self.logger.debug(f"Handoff: {trace.handoff_recommended} (Reasons: {trace.handoff_reasons})")
            self.logger.debug(f"Assistant: {trace.final_response[:120]}...")
