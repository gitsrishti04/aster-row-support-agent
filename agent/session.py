"""
Conversation session management and context tracking across turns.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any
import uuid


@dataclass
class Message:
    role: str  # 'user' | 'assistant' | 'system'
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    citations: List[str] = field(default_factory=list)
    handoff: bool = False
    tool_called: Optional[str] = None


@dataclass
class ConversationSession:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    messages: List[Message] = field(default_factory=list)
    active_order_id: Optional[str] = None
    last_topic: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add_user_message(self, content: str) -> Message:
        msg = Message(role="user", content=content)
        self.messages.append(msg)
        return msg

    def add_assistant_message(
        self,
        content: str,
        citations: Optional[List[str]] = None,
        handoff: bool = False,
        tool_called: Optional[str] = None,
    ) -> Message:
        msg = Message(
            role="assistant",
            content=content,
            citations=citations or [],
            handoff=handoff,
            tool_called=tool_called,
        )
        self.messages.append(msg)
        return msg

    def get_history_for_prompt(self, max_turns: int = 5) -> List[Dict[str, str]]:
        """Returns recent message history formatted for model context."""
        recent = self.messages[-max_turns * 2 :]
        return [{"role": m.role, "content": m.content} for m in recent]


class SessionManager:
    """Stores and retrieves active conversation sessions."""

    def __init__(self):
        self._sessions: Dict[str, ConversationSession] = {}

    def get_or_create(self, session_id: Optional[str] = None) -> ConversationSession:
        if not session_id:
            session = ConversationSession()
            self._sessions[session.session_id] = session
            return session
        if session_id not in self._sessions:
            session = ConversationSession(session_id=session_id)
            self._sessions[session_id] = session
            return session
        return self._sessions[session_id]

    def reset_session(self, session_id: str):
        if session_id in self._sessions:
            del self._sessions[session_id]
