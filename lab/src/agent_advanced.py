from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with within-session, persistent User.md, and compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path combining User.md + compact memory."""

        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        response_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(thread_id, "assistant", response_text)
        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "compactions": self.compaction_count(thread_id),
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context tokens from User.md + compact summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary_text = str(ctx.get("summary", ""))
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        recent_tokens = sum(estimate_tokens(m.get("content", "")) for m in recent_messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted User.md and compact memory."""

        facts = self.profile_store.facts(user_id)
        lowered = message.strip().casefold()

        is_recall = lowered.endswith("?") or any(
            kw in lowered
            for kw in (
                "nhắc lại",
                "tóm tắt",
                "mô tả ngắn",
                "hiện tại mình",
                "tên gì",
                "ở đâu",
                "nghề gì",
                "làm gì",
                "đồ uống",
                "món ăn",
                "nuôi",
                "có biết",
                "mối quan tâm",
                "style trả lời",
            )
        )

        if not is_recall:
            return "Mình đã ghi nhận thông tin và cập nhật bộ nhớ dài hạn."

        requested_keys: list[str] = []
        if any(k in lowered for k in ("tên", "là ai", "có biết", "tóm tắt", "mô tả")):
            requested_keys.append("name")
        if any(k in lowered for k in ("ở đâu", "nơi ở", "còn ở", "đang sống")):
            requested_keys.append("location")
        if any(k in lowered for k in ("nghề", "làm gì", "tóm tắt", "mô tả")):
            requested_keys.append("profession")
        if any(k in lowered for k in ("style", "kiểu trả lời", "trả lời")):
            requested_keys.append("response_style")
        if any(k in lowered for k in ("quan tâm", "kỹ thuật", "tóm tắt", "mô tả")):
            requested_keys.append("interests")
        if any(k in lowered for k in ("đồ uống", "uống")):
            requested_keys.append("favorite_drink")
        if any(k in lowered for k in ("món ăn", "ăn")):
            requested_keys.append("favorite_food")
        if any(k in lowered for k in ("nuôi", "con gì", "thú cưng")):
            requested_keys.append("pet")

        selected_items: list[tuple[str, str]] = []
        for key in requested_keys:
            if key in facts:
                selected_items.append((PROFILE_FIELDS.get(key, key), facts[key]))

        if not selected_items and facts:
            for key, value in facts.items():
                selected_items.append((PROFILE_FIELDS.get(key, key), value))

        if selected_items:
            style_val = facts.get("response_style", "").casefold()
            if "bullet" in style_val:
                lines = [f"- {label}: {val}" for label, val in selected_items[:3]]
                if len(selected_items) > 3:
                    extra = "; ".join(f"{label}: {val}" for label, val in selected_items[3:])
                    lines[-1] = f"{lines[-1]}; {extra}"
                return "\n".join(lines)
            return "Thông tin đã nhớ: " + "; ".join(f"{label}: {val}" for label, val in selected_items) + "."

        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx.get("summary", "")).strip()
        if summary:
            return f"Tóm tắt phiên hiện tại:\n{summary}"
        return "Mình chưa có thông tin đã lưu cho câu hỏi này."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
