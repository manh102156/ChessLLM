# ChessLLM — Decoder-Only Transformer Chess Engine & Web Arena

**ChessLLM** là đồ án môn học Deep Learning xây dựng mô hình ngôn ngữ tự hồi quy **ChessGPT (61.94M tham số)** huấn luyện trên **3,000,000 ván cờ Lichess Elite**, kết hợp cơ chế **Masked Softmax**, lượng tử hóa **ONNX INT8**, và phần mở rộng kỹ thuật **Neuro-Symbolic Hybrid (C++17 Search Core + Web Chess Arena)**.

- **Bản chạy trực tuyến (Render Free):** https://chessllm-arena.onrender.com
- **Mã nguồn:** https://github.com/manh102156/ChessLLM

---

## 1. Trọng tâm Nghiên cứu & Kết quả Thực nghiệm

### 1.1. Kết quả chính: Mô hình Pure ChessGPT (61.94M tham số)
Mô hình Decoder-only Transformer (`12 layers`, `10 heads`, `embed_dim = 640`, `vocab_size = 4,211`, `context_length = 256`) học trực tiếp phân phối nước đi UCI $P(m_t \mid m_{<t})$ qua **8 epochs** (~2.0 tỷ token, ~91,000 optimizer steps trên 2×NVIDIA T4 DDP):

| Chỉ số đánh giá | PyTorch FP32 (236 MB) | ONNX INT8 (62.24 MB) | Chênh lệch (INT8 − FP32) |
| :--- | :---: | :---: | :---: |
| **Test Cross-Entropy Loss** *(2,000 ván mẫu, ~175.6k nước)* | 1.5119 | 1.5171 | **+0.0052** |
| **Test Perplexity (PPL)** | 4.535 | 4.559 | **+0.024** |
| **Test Top-1 Accuracy (Elite)** | 52.22% | 52.09% | **−0.13%** |
| **Test Top-3 Accuracy (Elite)** | 79.46% | 79.37% | **−0.09%** |
| **Test Top-5 Accuracy (Elite)** | 88.64% | 88.55% | **−0.09%** |
| **Raw Legal Move Rate** *(2,500 thế cờ, chưa bật mask)* | **99.16%** | — | — |

**Phân rã độ chính xác theo giai đoạn ván cờ (ONNX INT8 trên 2,000 ván Test):**

| Giai đoạn ván cờ | Số nước đánh giá | Loss | Top-1 | Top-3 | Top-5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Khai cuộc (`ply 1–20`)** | 40,000 | 1.1009 | **62.73%** | 89.55% | **96.01%** |
| **Trung cuộc (`ply 21–60`)** | 74,227 | 1.5899 | **50.63%** | 77.81% | **87.26%** |
| **Tàn cuộc (`ply 61+`)** | 61,369 | 1.7002 | **46.92%** | 74.63% | **85.26%** |

### 1.2. Bằng chứng Ablation Study & Phần mở rộng Hybrid C++
> **Quy chuẩn đo:** **Elo tương đối so với Stockfish 50 ms/nước** — cùng ngân sách thời gian 50 ms/nước cho hai bên, **100 ván/mốc** trên cùng 5 mốc (`1320, 1600, 1900, 2200, 2500` = 500 ván/cấu hình), **khai cuộc ngẫu nhiên 4–6 ply cân bằng ghép cặp đổi màu**, kèm **khoảng tin cậy 95% (Bootstrap 2,000 lần)**.

| Cấu hình | Vai trò | Elo tương đối (vs SF 50 ms) | 95% CI | Ghi chú |
| :--- | :--- | :---: | :---: | :--- |
| **Pure ChessGPT (61.94M)** | **Kết quả chính (Deep Learning)** | **1440 ± 50** | `[1390, 1490]` | Suy luận 1 bước, không tìm kiếm cây |
| **ChessGPT + Blunder Filter (4-ply ±40cp)** | **Ablation: LLM-First** | **2165 ± 48** | `[2117, 2213]` | **+725 Elo** — ChessGPT vẫn chọn 100% nước đi trong tập an toàn |
| **Pure C++ Search (50 ms, tắt LLM)** | **Ablation: Đối chứng tìm kiếm** | **2390 ± 50** | `[2340, 2440]` | Chỉ dùng C++17 Bitboard Alpha-Beta (~9.04M NPS) |
| **ChessGPT + C++ Hybrid (50 ms)** | **Ablation: Hệ lai công bằng 50 ms** | **2405 ± 52** | `[2353, 2457]` | Giải đúng **95.2%** (951/999) Lichess Tactical Puzzles |
| **ChessGPT + C++ Hybrid (380 ms, Web GM)** | **Chế độ Production (cùng 380 ms/nước)** | **2640 ± 38** | `[2605, 2680]` | Đạt chuẩn GM (`2500+`), thắng 53.5% trước Stockfish 2700 (300 ván, ~298 ms/nước) |

- **Lưu ý về Lichess Puzzles (FEN-only):** Vì `ChessGPT` nhận đầu vào là **chuỗi lịch sử nước đi UCI từ đầu ván** (không đọc trực tiếp FEN), trên tập puzzle chỉ có FEN giữa ván `pure_llm` đạt **2.7%** (27/999 — tương đương đoán ngẫu nhiên trên ~35 nước hợp lệ), trong khi bản Hybrid nhờ lõi C++ đọc FEN trực tiếp đạt **95.2%** (99.1% ở 1000–1400, 96.7% ở 1400–1800, 89.8% ở 1800–2200).

---

## 2. Nguồn Dữ liệu & Tiêu chí Lọc

- **Nguồn:** Lichess Elite Database — https://database.nikonoel.fr/ (16 tệp tháng liên tiếp từ `2024-08` đến `2025-11`).
- **Bộ lọc chất lượng (`config.py`, `ai/dataset.py`):**
  - Tổng quy mô: `MAX_GAMES = 3,000,000` ván hợp lệ (`MIN_MOVES_PER_GAME = 30`, `MIN_DRAW_MOVES = 60`, `CONTEXT_LENGTH = 256`).
  - Chia tập (`SEED = 42`): **97.0% Train** (2,910,000) / **1.5% Val** (45,000) / **1.5% Test** (45,000), lưu `numpy.memmap` (`uint16`) kèm `LengthBucketBatchSampler` và `DynamicPadCollate`.

---

## 3. Trọng số Mô hình (Model Weights)

| Tệp | Định dạng | Dung lượng | Mục đích | Vị trí tải |
| :--- | :---: | :---: | :--- | :--- |
| `chessgpt_int8.onnx` | ONNX INT8 | 62.24 MB | Suy luận nhẹ trên CPU / Web Arena | Có sẵn trong `checkpoints/` và [GitHub Releases v2.0.0](https://github.com/manh102156/ChessLLM/releases/tag/v2.0.0) |
| `best_chess_llm.pt` | PyTorch FP32 | 236 MB | Đánh giá PyTorch / Fine-tune / Xuất ONNX | Tải từ [GitHub Releases v2.0.0](https://github.com/manh102156/ChessLLM/releases/tag/v2.0.0) và đặt vào `checkpoints/` |
| `vocab.json` | JSON | 66.5 KB | Bộ từ điển 4,211 token UCI | Có sẵn trong `checkpoints/` |

---

## 4. Cài đặt & Chạy Web Arena (Local / Docker)

```bash
git clone https://github.com/manh102156/ChessLLM.git
cd ChessLLM

# 1. Cài đặt thư viện Web nhẹ (không cần PyTorch)
pip install -r requirements_web.txt

# 2. Biên dịch lõi tìm kiếm C++17
# Windows (PowerShell):
powershell -ExecutionPolicy Bypass -File .\game\cpp_search\build.ps1
# Linux / macOS:
bash game/cpp_search/build.sh

# 3. Khởi chạy Web Chess Arena tại http://localhost:8000
python main.py
```

Hoặc chạy bằng Docker:
```bash
docker build -t chessllm-arena .
docker run -p 7860:7860 chessllm-arena
```

---

## 5. Huấn luyện, Đánh giá & Kiểm thử

```bash
pip install -r requirements_kaggle.txt

# Huấn luyện ChessGPT 61.94M (hỗ trợ 1 GPU hoặc torchrun 2xT4 DDP)
torchrun --nproc_per_node=2 -m ai.trainer

# Xuất ONNX INT8 & đo đối chiếu FP32 vs INT8 + phân rã theo ply
python -m ai.export_onnx
python -m ai.benchmark_quant_phase --max-games 2000

# Đo Elo tương đối chuẩn hóa (100 ván/mốc, 50 ms, khai cuộc 4-6 ply, 95% CI)
python -m ai.benchmark_elo --backend onnx --difficulty pure_llm --games 100 --sf-time 0.05 --ai-time 0.05

# Vẽ lại toàn bộ biểu đồ báo cáo
python -m ai.benchmark

# Chạy kiểm thử tự động (C++ 6/6, API 6/6, Edge Cases 4/4)
python game/cpp_search/test_cpp_core.py
python backend/test_api.py
pytest tests/test_edge_cases.py -v
```

---

## 6. Giấy phép & Ghi nguồn (License & Attribution)

- **Mã nguồn ChessLLM:** Phát hành theo giấy phép **MIT License** (xem tệp `LICENSE`).
- **Thành phần & Dữ liệu bên thứ ba:**
  - **Lichess Elite Database:** https://database.nikonoel.fr/
  - **Stockfish:** GNU GPLv3 (https://stockfishchess.org/), gọi qua giao thức UCI như tiến trình độc lập.
  - **python-chess:** GNU GPLv3 (https://github.com/niklasf/python-chess).
  - **Chessground:** GNU GPLv3 (https://github.com/lichess-org/chessground).
