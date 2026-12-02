from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import UserProfileStore


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated offline config for tests with a low compact threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    return replace(
        base,
        state_dir=tmp_path,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, edited, and measured in bytes."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("user_a") == ""
    assert store.file_size("user_a") == 0

    path = store.write_text("user_a", "# User Profile\n- **Tên** (`name`): Bảo Long\n")
    assert path.exists()
    assert path.name == "User.md"
    assert "Bảo Long" in store.read_text("user_a")
    assert store.file_size("user_a") > 0

    changed = store.edit_text("user_a", "Bảo Long", "Trần Bảo Long")
    assert changed is True
    assert "Trần Bảo Long" in store.read_text("user_a")
    assert store.edit_text("user_a", "Không tồn tại", "X") is False


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and keep recent messages bounded."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(config=cfg, force_offline=True)

    for idx in range(8):
        agent.reply(
            "user_compact",
            "thread_long",
            f"Lượt hội thoại số {idx}: Đây là đoạn văn bản đủ dài để kiểm tra cơ chế nén lịch sử hội thoại khi vượt ngưỡng token.",
        )

    assert agent.compaction_count("thread_long") >= 1
    ctx = agent.compact_memory.context("thread_long")
    assert len(ctx["messages"]) <= cfg.compact_keep_messages
    assert str(ctx["summary"]).strip() != ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent recalls facts across threads while BaselineAgent forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(config=cfg, force_offline=True)
    advanced = AdvancedAgent(config=cfg, force_offline=True)

    intro = "Mình tên là Bảo Long, hiện ở Hà Nội và đang làm AI engineer."
    baseline.reply("long_user", "session_1", intro)
    advanced.reply("long_user", "session_1", intro)

    question = "Mình tên gì, đang ở đâu và làm nghề gì?"
    base_ans = baseline.reply("long_user", "session_2", question)["response"]
    adv_ans = advanced.reply("long_user", "session_2", question)["response"]

    assert "Bảo Long" not in base_ans
    assert baseline.memory_file_size("long_user") == 0

    assert "Bảo Long" in adv_ans
    assert "Hà Nội" in adv_ans
    assert "AI engineer" in adv_ans
    assert advanced.memory_file_size("long_user") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt token load of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(config=cfg, force_offline=True)
    advanced = AdvancedAgent(config=cfg, force_offline=True)

    long_turn = (
        "Trong hệ thống agent thực tế, việc giữ nguyên toàn bộ lịch sử hội thoại qua nhiều lượt "
        "sẽ làm số lượng prompt token tăng theo cấp số cộng nếu không có cơ chế compact memory."
    )
    for idx in range(14):
        msg = f"Lượt {idx}: {long_turn}"
        baseline.reply("stress_user", "long_thread", msg)
        advanced.reply("stress_user", "long_thread", msg)

    assert advanced.compaction_count("long_thread") >= 1
    assert baseline.compaction_count("long_thread") == 0
    assert advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_correction_and_noise_filtering_outside_dataset(tmp_path: Path) -> None:
    """Verify corrections overwrite stale facts and jokes/trips/questions are ignored."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(config=cfg, force_offline=True)

    agent.reply("lan_anh", "t1", "Mình tên là Lan Anh. Mình ở Cần Thơ và đang làm kỹ sư dữ liệu.")
    agent.reply("lan_anh", "t2", "À, mình không còn ở Cần Thơ nữa, giờ chuyển sang Hải Phòng.")
    agent.reply(
        "lan_anh",
        "t3",
        "Singapore chỉ là nơi mình bay ra họp hai ngày. Hay là chuyển sang làm ca sĩ nhưng chỉ là câu đùa.",
    )
    agent.reply("lan_anh", "t4", "Đồ uống yêu thích là trà ô long?")

    ans = agent.reply("lan_anh", "t5", "Mình tên gì, hiện ở đâu và làm nghề gì?")["response"]
    assert "Lan Anh" in ans
    assert "Hải Phòng" in ans
    assert "Cần Thơ" not in ans
    assert "Singapore" not in ans
    assert "kỹ sư dữ liệu" in ans
    assert "ca sĩ" not in ans
    assert "trà ô long" not in agent.profile_store.facts("lan_anh").get("favorite_drink", "")


def test_baseline_within_session_only(tmp_path: Path) -> None:
    """Verify BaselineAgent recalls within the same thread but forgets in a new thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(config=cfg, force_offline=True)

    baseline.reply("u_base", "same_thread", "Mình thích đọc sách kỹ thuật.")
    same_res = baseline.reply("u_base", "same_thread", "Mình vừa nhắc lại gì?")["response"]
    new_res = baseline.reply("u_base", "other_thread", "Mình vừa nhắc lại gì?")["response"]

    assert "sách kỹ thuật" in same_res
    assert "sách kỹ thuật" not in new_res
