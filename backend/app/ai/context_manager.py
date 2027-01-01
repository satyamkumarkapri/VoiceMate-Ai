"""Conversation context-window manager ensuring user/conversation isolation."""
from typing import Dict, List


class ContextManager:
    """Builds bounded, isolated multi-turn message lists without cross-chat leakage."""

    def build_history_window(
        self,
        messages: List[Dict],
        max_turns: int = 8,
        max_chars_per_msg: int = 1600,
    ) -> List[Dict[str, str]]:
        window: List[Dict[str, str]] = []
        for m in messages[-max_turns:]:
            role = m.get("role", "user")
            if role not in ("user", "assistant", "system"):
                role = "user"
            content = (m.get("content") or "")[:max_chars_per_msg]
            if content.strip():
                window.append({"role": role, "content": content})
        return window


context_manager = ContextManager()
