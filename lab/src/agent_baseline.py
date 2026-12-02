from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting for one turn."""

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline baseline: within-session memory only, no compaction."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        lowered = message.strip().casefold()
        is_question = lowered.endswith("?") or any(
            kw in lowered
            for kw in (
                "tên gì",
                "ở đâu",
                "nghề gì",
                "là gì",
                "con gì",
                "nhắc lại",
                "như thế nào",
                "có biết",
            )
        )

        if is_question:
            prior_user_msgs = [
                m["content"] for m in session.messages[:-1] if m.get("role") == "user"
            ]
            if prior_user_msgs:
                response_text = f"Trong phiên hiện tại, bạn có nhắc: {prior_user_msgs[-1]}"
            else:
                response_text = "Mình chưa có thông tin này vì mình chỉ nhớ được trong phiên hiện tại."
        else:
            response_text = "Mình đã ghi nhận thông tin trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
