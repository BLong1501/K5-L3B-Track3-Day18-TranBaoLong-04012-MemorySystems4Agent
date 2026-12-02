from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_QUESTION_MARKERS = (
    "tên gì",
    "ở đâu",
    "làm nghề gì",
    "nghề gì",
    "là gì",
    "như thế nào",
    "thế nào",
    "con gì",
    "phải không",
    "đúng không",
    "nhắc lại giúp",
    "nhắc lại xem",
    "đâu mới là",
)

_NOISE_MARKERS = (
    "chỉ là câu đùa",
    "chỉ đùa",
    "đùa với",
    "đùa thôi",
    "ví dụ cũ",
    "đừng lấy nó làm",
    "không phải nơi ở hiện tại",
    "không sống ở đó",
)

_NON_LOCATION_TRIP_MARKERS = (
    "đi họp",
    "bay ra họp",
    "ra họp",
    "công tác",
    "du lịch",
    "đi chơi",
)

_NEGATED_LOCATION_RE = re.compile(
    r"(?:không\s+còn\s+ở|không\s+ở|chứ\s+không\s+còn\s+ở|trước\s+đó\s+có\s+nhắc|từ)\s+([^,.!?]+)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` files."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", (user_id or "").strip()).strip("_")
        if not safe_id:
            safe_id = "default_user"
        return self.root_dir / safe_id / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- **Label** (`key`): value` lines from `User.md`."""

        content = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in content.splitlines():
            match = re.match(r"^- \*\*[^*]+\*\*\s*\(`([^`]+)`\):\s*(.+)$", line.strip())
            if match:
                key, value = match.group(1).strip(), match.group(2).strip()
                if value:
                    parsed[key] = value
        return parsed

    def upsert_fact(self, user_id: str, key: str, value: str) -> Path:
        return self.upsert_facts(user_id, {key: value})

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge updated profile facts into `User.md` without duplicating stale keys."""

        current_facts = self.facts(user_id)
        for key, value in updates.items():
            cleaned = normalize_text(value)
            if not cleaned:
                continue
            if key == "interests" and key in current_facts:
                existing_items = [x.strip() for x in current_facts[key].split(",") if x.strip()]
                new_items = [x.strip() for x in cleaned.split(",") if x.strip()]
                merged = list(existing_items)
                existing_lower = {x.casefold() for x in existing_items}
                for item in new_items:
                    if item.casefold() not in existing_lower:
                        merged.append(item)
                        existing_lower.add(item.casefold())
                current_facts[key] = ", ".join(merged)
            else:
                current_facts[key] = cleaned

        lines = [f"# User Profile: {user_id}", ""]
        for key, label in PROFILE_FIELDS.items():
            if key in current_facts:
                lines.append(f"- **{label}** (`{key}`): {current_facts[key]}")
        for key, value in current_facts.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- **{key}** (`{key}`): {value}")
        lines.append("")
        return self.write_text(user_id, "\n".join(lines))


def _is_question(sentence: str) -> bool:
    norm = normalize_text(sentence)
    lowered = norm.casefold()
    if norm.endswith("?"):
        return True
    return any(marker in lowered for marker in _QUESTION_MARKERS)


def _has_noise(sentence: str) -> bool:
    lowered = normalize_text(sentence).casefold()
    return any(marker in lowered for marker in _NOISE_MARKERS)


def _clean_extracted_value(value: str) -> str:
    cleaned = normalize_text(value).strip(" .,:;!?\"'")
    cleaned = re.sub(r"\s+(?:nhé|nha|ạ|nữa|đâu cả)$", "", cleaned, flags=re.IGNORECASE).strip(" .,:;!?")
    return cleaned


def _extract_location_from_sentence(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if any(marker in lowered for marker in _NON_LOCATION_TRIP_MARKERS):
        if "không phải nơi ở" in lowered or "họp" in lowered:
            return None

    locations = find_known_locations(sentence)
    if not locations:
        return None

    negated_spans: list[tuple[int, int]] = []
    for match in _NEGATED_LOCATION_RE.finditer(sentence):
        negated_spans.append((match.start(1), match.end(1)))

    positive_locs: list[str] = []
    for loc_name, pos in locations:
        in_negated = any(start <= pos <= end for start, end in negated_spans)
        if in_negated:
            continue
        prefix = sentence[max(0, pos - 16) : pos].casefold()
        if "không còn ở" in prefix or "không ở" in prefix or "từ " in prefix:
            continue
        positive_locs.append(loc_name)

    if not positive_locs:
        return None
    return positive_locs[-1]


def _extract_profession_from_sentence(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if "đừng nói" in lowered and "nữa" in lowered:
        return None

    patterns = (
        r"(?:chuyển\s+sang|làm\s+nghề|nghề\s+nghiệp(?:\s+hiện\s+tại)?(?:\s+vẫn)?\s+là|nghề(?:\s+của\s+mình)?(?:\s+hiện\s+tại)?(?:\s+vẫn)?\s+là)\s*[:\-]?\s*([a-zA-ZÀ-ỹ0-9_+\- ]{2,45})",
        r"(?:^|(?:mình|hiện|và)\s+)đang\s+làm\s+([a-zA-ZÀ-ỹ0-9_+\- ]{2,40}?)(?:\s+(?:cho|tại|ở|nữa|chứ)\b|[,.!?]|$)",
        r"mình\s+làm\s+([a-zA-ZÀ-ỹ0-9_+\- ]{2,40}?)(?:\s+(?:cho|tại|ở|nữa|chứ)\b|[,.!?]|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = _clean_extracted_value(match.group(1))
        cand_lower = candidate.casefold()
        if not candidate or cand_lower.startswith(("việc", "sạch", "gì", "sao", "như", "mới", "cũ", "và ", "sống")):
            continue
        if "không đổi" in cand_lower or "ổn định" in cand_lower:
            continue
        candidate = re.split(
            r"\s+(?:cho|tại|ở|với|nữa|chứ|không\s+đổi|nhé)\b",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" ,.:;!?")
        if candidate and len(candidate) >= 3:
            if any(loc.casefold() == candidate.casefold() for loc, _ in find_known_locations(candidate)):
                return None
            return candidate
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts keyed by `PROFILE_FIELDS`."""

    updates: dict[str, str] = {}
    for raw_sent in split_sentences(message):
        sent = normalize_text(raw_sent)
        if not sent or _is_question(sent) or _has_noise(sent):
            continue
        lowered_sent = sent.casefold()
        if lowered_sent.startswith(("tóm tắt", "thông tin ổn định gồm", "nhớ ưu tiên", "bạn thử nhớ")):
            continue

        # 1. Name (avoid matching pet names like "corgi tên Bơ")
        if not re.search(r"\b(?:corgi|chó|mèo|bé|con)\s+tên\b", lowered_sent):
            name_match = re.search(
                r"(?:mình\s+tên\s+là|tên\s+mình\s+là|tên\s+là|tên)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
                sent,
            )
            if name_match:
                candidate_name = _clean_extracted_value(name_match.group(1))
                if candidate_name and candidate_name.casefold() not in {"gì", "của mình"}:
                    updates["name"] = candidate_name

        # 2. Location (handles corrections & excludes trip/meeting noise)
        loc = _extract_location_from_sentence(sent)
        if loc:
            updates["location"] = loc

        # 3. Profession (handles corrections & excludes jokes)
        prof = _extract_profession_from_sentence(sent)
        if prof:
            updates["profession"] = prof

        # 4. Response style
        style_match = re.search(
            r"(?:trả\s+lời(?:\s+theo\s+dạng|\s+thành)?|style\s+trả\s+lời[^:]*?(?:là|vẫn\s+giữ\s+nguyên)?\s*[:\-]?|giải\s+thích)\s+([^.!?]{4,90})",
            sent,
            flags=re.IGNORECASE,
        )
        if style_match:
            style_val = _clean_extracted_value(style_match.group(1))
            style_lower = style_val.casefold()
            if any(k in style_lower for k in ("ngắn", "bullet", "ví dụ", "cấu trúc", "trade-off", "định lượng")):
                updates["response_style"] = style_val

        # 5. Technical interests
        interest_match = re.search(
            r"(?:quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)|mình\s+(?:vẫn\s+)?thích)\s+([^.!?]{3,90})",
            sent,
            flags=re.IGNORECASE,
        )
        if interest_match:
            raw_interest = _clean_extracted_value(interest_match.group(1))
            lowered_int = raw_interest.casefold()
            if any(k in lowered_int for k in ("python", "ai", "mlops", "agent", "memory", "benchmark", "rag")):
                cleaned_int = re.sub(r",?\s*và\s+cà\s+phê[^,.!?]*", "", raw_interest, flags=re.IGNORECASE)
                cleaned_int = _clean_extracted_value(cleaned_int)
                if cleaned_int:
                    updates["interests"] = cleaned_int

        # 6. Favorite drink
        drink_match = re.search(
            r"(?:đồ\s+uống\s+yêu\s+thích\s+là|(?:vẫn\s+)?uống)\s+([^,.!?]{3,50})",
            sent,
            flags=re.IGNORECASE,
        )
        if drink_match:
            drink_val = _clean_extracted_value(drink_match.group(1))
            drink_val = re.split(r"\s+(?:nhưng|như\s+cũ)\b", drink_val, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if drink_val and not drink_val.casefold().startswith(("của ", "và ")) and "gì" not in drink_val.casefold():
                updates["favorite_drink"] = drink_val
        elif "cà phê sữa đá" in sent.casefold():
            updates["favorite_drink"] = "cà phê sữa đá"

        # 7. Favorite food
        food_match = re.search(
            r"(?:món\s+ăn\s+yêu\s+thích(?:\s+là)?|món\s+ruột(?:\s+là)?)\s+([^,.!?]{3,50})",
            sent,
            flags=re.IGNORECASE,
        )
        if food_match:
            food_val = _clean_extracted_value(food_match.group(1))
            if food_val and "gì" not in food_val.casefold():
                updates["favorite_food"] = food_val
        else:
            eat_match = re.search(r"ăn\s+([^,.!?]{3,40}?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột", sent, flags=re.IGNORECASE)
            if eat_match:
                updates["favorite_food"] = _clean_extracted_value(eat_match.group(1))

        # 8. Pet
        pet_match = re.search(
            r"nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^.!?]{3,50})",
            sent,
            flags=re.IGNORECASE,
        )
        if pet_match:
            pet_val = _clean_extracted_value(pet_match.group(1))
            if pet_val and "con gì" not in pet_val.casefold():
                updates["pet"] = pet_val

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact deterministic summary of older conversation messages."""

    if not messages or max_items <= 0:
        return ""
    if len(messages) <= max_items:
        selected = messages
    else:
        selected = messages[:2] + messages[-(max_items - 2) :]
    lines: list[str] = []
    for msg in selected:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        snippet = content if len(content) <= 140 else content[:137].rstrip() + "..."
        lines.append(f"- [{role}] {snippet}")
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory manager that keeps recent messages and summarizes older ones."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(thread_state["summary"])
        total_tokens = estimate_tokens(summary) + sum(
            estimate_tokens(m.get("content", "")) for m in messages
        )
        if total_tokens > self.threshold_tokens and len(messages) > max(0, self.keep_messages):
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            older_summary = summarize_messages(older)
            combined_lines = [line for line in summary.splitlines() if line.strip()]
            for line in older_summary.splitlines():
                if line.strip() and line not in combined_lines:
                    combined_lines.append(line)
            if len(combined_lines) > 8:
                combined_lines = combined_lines[:2] + combined_lines[-6:]
            thread_state["summary"] = "\n".join(combined_lines)
            thread_state["messages"] = recent
            thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread_state = self._ensure_thread(thread_id)
        return {
            "messages": list(thread_state["messages"]),  # type: ignore[arg-type]
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self._ensure_thread(thread_id)["compactions"])
