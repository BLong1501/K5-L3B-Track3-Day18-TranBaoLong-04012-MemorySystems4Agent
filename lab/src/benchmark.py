from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from vi_text import normalize_text


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_answer = normalize_text(answer).casefold()
    hits = sum(1 for item in expected if normalize_text(item).casefold() in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight 0-5 quality score for offline mode."""

    norm_answer = normalize_text(answer)
    lowered = norm_answer.casefold()
    if not norm_answer:
        return 0.0

    if expected:
        hits = sum(1 for item in expected if normalize_text(item).casefold() in lowered)
        score = 3.5 * (hits / len(expected))
    else:
        score = 3.5

    if "chưa có thông tin" not in lowered:
        score += 0.5
    if 15 <= len(norm_answer) <= 450:
        score += 0.5
    if any(sep in answer for sep in ("- ", "\n", "; ")):
        score += 0.5

    return round(min(5.0, score), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations."""

    total_agent_tokens = 0
    total_prompt_tokens = 0
    total_compactions = 0
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    seen_users: set[str] = set()

    for conv in conversations:
        user_id = str(conv["user_id"])
        thread_id = str(conv["id"])
        seen_users.add(user_id)

        for turn in conv.get("turns", []):
            agent.reply(user_id, thread_id, turn)

        total_agent_tokens += agent.token_usage(thread_id)
        total_prompt_tokens += agent.prompt_token_usage(thread_id)
        total_compactions += agent.compaction_count(thread_id)

        for idx, rq in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{thread_id}_recall_{idx}"
            result = agent.reply(user_id, recall_thread, rq["question"])
            answer = str(result.get("response", ""))
            expected = list(rq.get("expected_contains", []))

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

            total_agent_tokens += agent.token_usage(recall_thread)
            total_prompt_tokens += agent.prompt_token_usage(recall_thread)
            total_compactions += agent.compaction_count(recall_thread)

    memory_growth = sum(agent.memory_file_size(uid) for uid in sorted(seen_users))
    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=round(avg_recall, 3),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown table."""

    headers = (
        "| Agent | Agent tokens only | Prompt tokens processed | "
        "Cross-session recall | Response quality | Memory growth (bytes) | Compactions |"
    )
    divider = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [headers, divider]
    for r in rows:
        lines.append(
            f"| {r.agent_name} | {r.agent_tokens_only} | {r.prompt_tokens_processed} | "
            f"{r.recall_score:.3f} | {r.response_quality:.2f} | {r.memory_growth_bytes} | {r.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, data_path: Path, base_config) -> None:
    conversations = load_conversations(data_path)
    with tempfile.TemporaryDirectory() as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(config=suite_config, force_offline=True)
        advanced = AdvancedAgent(config=suite_config, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    print(f"\n### {title}\n")
    print(format_rows(rows))


def main() -> None:
    """Run both Standard Benchmark and Long-Context Stress Benchmark."""

    config = load_config(Path(__file__).resolve().parents[2])
    _run_suite("Standard Benchmark", config.data_dir / "conversations.json", config)
    _run_suite("Long-Context Stress Benchmark", config.data_dir / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()
