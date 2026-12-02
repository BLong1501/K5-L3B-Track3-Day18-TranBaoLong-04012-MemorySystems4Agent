# Báo cáo cá nhân — Day 18 Track 3: Memory Systems for AI Agent

- **Họ và tên:** Trần Bảo Long
- **Mã sinh viên:** 2A202604012

---

## 1. Cách chạy kiểm thử và benchmark

Chạy từ thư mục gốc repository ở chế độ **offline** (deterministic, không cần API key):

```powershell
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
```

---

## 2. Thiết kế hệ thống 3 lớp memory

| Lớp memory | Phạm vi lưu trữ | Agent sử dụng | Vai trò & hành vi |
|---|---|---|---|
| **Short-term memory** | Trong cùng `thread_id` | `BaselineAgent`, `AdvancedAgent` | Lưu lịch sử hội thoại của phiên hiện tại. `BaselineAgent` chỉ có lớp này nên quên hoàn toàn khi sang `thread_id` mới. |
| **Persistent memory (`User.md`)** | Theo `user_id` (`state_dir/profiles/<user_id>/User.md`) | `AdvancedAgent` | Lưu các fact ổn định theo 8 trường `PROFILE_FIELDS` (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`). Hỗ trợ đọc/ghi/sửa, đính chính (correction) và lọc nhiễu (câu hỏi, câu đùa, chuyến đi họp ngắn ngày). |
| **Compact memory** | Theo `thread_id` (`CompactMemoryManager`) | `AdvancedAgent` | Giữ nguyên `keep_messages` tin nhắn gần nhất; khi tổng token vượt `threshold_tokens`, tóm tắt các tin nhắn cũ vào `summary` (giữ lại cả ý đầu tiên và các ý gần nhất để không mất fact sớm qua nhiều lần nén) và tăng bộ đếm `compactions`. |

### Công thức `heuristic_quality` (thang `0–5`)

$$\text{quality} = \min\left(5.0,\; 3.5 \times \frac{\text{hits}}{\text{len(expected)}} + B_{\text{known}} + B_{\text{concise}} + B_{\text{struct}}\right)$$

* `hits / len(expected)` (`0–3.5` điểm): tỷ lệ fact kỳ vọng có mặt trong câu trả lời (sau chuẩn hóa Unicode NFC).
* `B_known` (`+0.5`): câu trả lời không rơi vào fallback `"chưa có thông tin"`.
* `B_concise` (`+0.5`): độ dài câu trả lời trong khoảng `15–450` ký tự.
* `B_struct` (`+0.5`): câu trả lời có cấu trúc phân tách rõ (`- `, `\n`, hoặc `; `).

---

## 3. Kết quả kiểm tra & Benchmark

* `python lab/tools/check_frozen.py`: **`FROZEN OK: 39/39 protected files match.`**
* `lab/tests/autograder`: **`27 passed in 0.23s`** (`lab/results/pytest-core.txt`)
* `lab/tests/student`: **`6 passed in 0.12s`** (`lab/results/pytest-student.txt`)

### Standard Benchmark (`lab/raw-data/conversations.json`)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3214 | 14227 | 0.000 | 0.57 | 0 | 0 |
| Advanced | 3541 | 28108 | 0.893 | 4.59 | 642 | 0 |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json`)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2914 | 22159 | 0.000 | 0.50 | 0 | 0 |
| Advanced | 2809 | 10796 | 1.000 | 5.00 | 585 | 21 |

---

## 4. Phân tích Trade-off & Giới hạn

1. **Cross-session recall:** `Baseline` đạt `0.000` vì cô lập hoàn toàn theo `thread_id`. `Advanced` đọc lại từ `User.md` theo `user_id` nên đạt `0.893` (Standard) và `1.000` (Stress).
2. **Chi phí token trên hội thoại ngắn vs dài:**
   * Trên hội thoại ngắn (`Standard Benchmark`, `Compactions = 0`), `Advanced` tốn nhiều `Prompt tokens processed` hơn `Baseline` (`28,108` vs `14,227`) do phải nạp thêm `User.md` vào ngữ cảnh ở mỗi lượt.
   * Trên hội thoại dài (`Long-Context Stress Benchmark`), `Baseline` phải mang toàn bộ lịch sử chưa nén (`22,159` prompt tokens), trong khi `Advanced` nén **21 lần** và kéo giảm `Prompt tokens processed` xuống `10,796` (**giảm ~51.3%**) mà vẫn giữ `Cross-session recall = 1.000`.
3. **Tăng trưởng `User.md` & rủi ro:** Việc cập nhật có cấu trúc (`upsert_facts`) giữ `User.md` gọn ở mức `585–642 bytes` và tránh trùng lặp fact cũ khi có đính chính. Tuy nhiên, chế độ offline dùng rule-based extraction nên vẫn có giới hạn nếu người dùng diễn đạt quá gián tiếp ngoài mẫu câu phổ biến.
