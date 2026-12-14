# ChessLLM — Decoder-Only Transformer Chess Engine & Web Arena

**ChessLLM** là đồ án môn học Deep Learning xây dựng mô hình ngôn ngữ tự hồi quy **ChessGPT (61.94M tham số)** huấn luyện trên **3,000,000 ván cờ Lichess Elite**, kết hợp cơ chế **Masked Softmax**, lượng tử hóa **ONNX INT8**, và phần mở rộng kỹ thuật **Neuro-Symbolic Hybrid (C++17 Search Core + Web Chess Arena)**.

- **Bản chạy trực tuyến (Render Free):** https://chessllm-arena.onrender.com
- **Mã nguồn:** https://github.com/manh102156/ChessLLM

---

## 1. Trọng tâm Nghiên cứu & Kết quả chính

### 1.1. Kết quả chính: Mô hình Pure ChessGPT (61.94M tham số)
Mô hình Decoder-only Transformer (`12 layers`, `10 heads`, `embed_dim = 640`, `vocab_size = 4,211`, `context_length = 256`) học trực tiếp phân phối nước đi UCI $P(m_t \mid m_{<t})$ qua **8 epochs** (~2.0 tỷ token, ~91,000 optimizer steps trên 2×NVIDIA T4 DDP):

| Chỉ số đánh giá | Tập Test (45,000 ván) | Tập mẫu Masked/Legal (2,500 thế cờ) |
| :--- | :---: | :---: |
| **Cross-Entropy Loss** | **1.5102** | — |
| **Perplexity (PPL)** | **4.53** | — |
| **Raw Legal Move Rate** *(không bật mask)* | — | **99.16%** |
| **Top-1 Accuracy (Elite)** | **52.45%** | **51.88%** *(Masked)* |
| **Top-3 Accuracy (Elite)** | **79.56%** | **81.00%** *(Masked)* |
| **Top-5 Accuracy (Elite)** | **88.71%** | **89.12%** *(Masked)* |

### 1.2. Bằng chứng thực nghiệm (Ablation Study) & Phần mở rộng Hybrid C++
> **Lưu ý phương pháp đo:** Kết quả dưới đây là **Elo tương đối so với Stockfish (`UCI_LimitStrength`, 50 ms/nước)** ở phiên bản đo v2.0 (20 ván/mốc). Phiên bản v2.1 đang chuẩn hóa tiếp thang đo cùng thời gian $\ge 100$ ván/mốc kèm khoảng tin cậy 95%.

| Cấu hình | Vai trò trong nghiên cứu | Elo tương đối (vs SF 50 ms) | Ghi chú |
| :--- | :--- | :---: | :--- |
| **Pure ChessGPT (61.94M)** | **Kết quả chính (Deep Learning)** | **~1455** | Suy luận 1 bước (~21 ms/nước), không tìm kiếm cây |
| **ChessGPT + Blunder Filter (4-ply ±40cp)** | **Ablation: LLM-First** | **~2265** (+810) | ChessGPT chọn 100% nước đi trong tập an toàn (~26 ms/nước) |
| **Pure C++ Search (12-ply, tắt LLM)** | **Ablation: Đối chứng tìm kiếm** | **~2580** | Chỉ dùng C++17 Bitboard Alpha-Beta (~9.04M NPS) |
| **ChessGPT + C++ Hybrid (12-ply)** | **Phần mở rộng ứng dụng (GM)** | **~2760** (+180 vs Pure C++) | Kết hợp ChessGPT Policy Move Ordering; giải đúng **97.9%** (981/1,002) Lichess Puzzles |

---

## 2. Nguồn Dữ liệu & Tiêu chí Lọc

- **Nguồn:** Lichess Elite Database — https://database.nikonoel.fr/ (16 tệp tháng liên tiếp từ `2024-08` đến `2025-11`).
- **Bộ lọc chất lượng (`config.py`, `ai/dataset.py`):**
  - Tổng quy mô lấy mẫu: `MAX_GAMES = 3,000,000` ván hợp lệ.
  - Loại bỏ ván quá ngắn: `MIN_MOVES_PER_GAME = 30` plies.
  - Loại bỏ ván hòa sớm ít nội dung chiến thuật: `MIN_DRAW_MOVES = 60` plies.
  - Cắt ngữ cảnh tối đa: `CONTEXT_LENGTH = 256` token/ván.
  - Tỷ lệ chia tập cố định (`SEED = 42`): **97.0% Train** (2,910,000) / **1.5% Val** (45,000) / **1.5% Test** (45,000), lưu định dạng nhị phân `numpy.memmap` (`uint16`) kèm `LengthBucketBatchSampler` và `DynamicPadCollate`.

---

## 3. Trọng số Mô hình (Model Weights)

| Tệp | Định dạng | Dung lượng | Mục đích | Vị trí tải |
| :--- | :---: | :---: | :--- | :--- |
| `chessgpt_int8.onnx` | ONNX INT8 | 62.24 MB | Suy luận nhẹ trên CPU / Web Arena | Có sẵn trong `checkpoints/` và [GitHub Releases v2.0.0](https://github.com/manh102156/ChessLLM/releases/tag/v2.0.0) |
| `best_chess_llm.pt` | PyTorch FP32 | 236 MB | Đánh giá PyTorch / Fine-tune / Xuất ONNX | Tải từ [GitHub Releases v2.0.0](https://github.com/manh102156/ChessLLM/releases/tag/v2.0.0) và đặt vào `checkpoints/` |
| `vocab.json` | JSON | < 100 KB | Bộ từ điển 4,211 token UCI | Có sẵn trong `checkpoints/` |

---

## 4. Cài đặt & Chạy Web Arena (Local / Docker)

### 4.1. Chạy trực tiếp trên máy (không cần PyTorch)
```bash
git clone https://github.com/manh102156/ChessLLM.git
cd ChessLLM

# 1. Cài đặt thư viện Web nhẹ (FastAPI + ONNX Runtime + python-chess)
pip install -r requirements_web.txt

# 2. Biên dịch lõi tìm kiếm C++17
# Windows (PowerShell):
powershell -ExecutionPolicy Bypass -File .\game\cpp_search\build.ps1
# Linux / macOS:
bash game/cpp_search/build.sh

# 3. (Tùy chọn) Đặt stockfish.exe ở thư mục gốc (Windows) hoặc cài `stockfish` (Linux)
# để bật tính năng Phân tích sau ván đấu và đấu với Stockfish

# 4. Khởi chạy Web Chess Arena tại http://localhost:8000
python main.py
```

### 4.2. Chạy bằng Docker
```bash
docker build -t chessllm-arena .
docker run -p 7860:7860 chessllm-arena
```
Mở trình duyệt tại `http://localhost:7860`.

---

## 5. Huấn luyện, Xuất ONNX & Kiểm thử

```bash
# Cài thêm PyTorch (theo CUDA của máy) và thư viện tiền xử lý/huấn luyện
pip install -r requirements_kaggle.txt

# 1. Huấn luyện ChessGPT 61.94M (hỗ trợ 1 GPU hoặc torchrun 2xT4 DDP)
python main.py --mode train
# Hoặc DDP 2 GPU:
torchrun --nproc_per_node=2 -m ai.trainer

# 2. Xuất trọng số PyTorch sang ONNX INT8
python -m ai.export_onnx

# 3. Vẽ lại biểu đồ từ kết quả JSON trong checkpoints/benchmarks/
python -m ai.benchmark

# 4. Chạy bộ kiểm thử tự động (C++ 6/6, API 6/6, Edge Cases 4/4)
python game/cpp_search/test_cpp_core.py
python backend/test_api.py
pytest tests/test_edge_cases.py -v
```

---

## 6. Cấu trúc Thư mục Chính

```text
ChessLLM/
├── config.py                     # Cấu hình trung tâm (dữ liệu, kiến trúc 62M, DDP)
├── main.py                       # Entrypoint chạy Web Arena hoặc huấn luyện
├── ai/                           # ChessGPT, Tokenizer, Memmap Dataset, Trainer, ONNX, Benchmark, Analyzer
├── game/
│   ├── tactical_ai.py            # Điều phối 6 mức AI (LLM-First + Blunder Filter / Hybrid)
│   └── cpp_search/               # Lõi tìm kiếm Bitboard Alpha-Beta C++17 (~9.04M NPS)
├── backend/                      # FastAPI REST/WebSocket, PvP Rooms, SQLite DB
├── frontend/                     # Giao diện SPA bàn cờ Chessground & Review phân tích ván đấu
├── checkpoints/                  # Trọng số ONNX INT8, vocab.json, benchmarks JSON & biểu đồ PNG
├── tests/                        # Kiểm thử tự động edge cases & WebSocket
├── Dockerfile                    # Đóng gói triển khai Production (không kéo PyTorch)
├── LICENSE                       # Giấy phép MIT cho mã nguồn ChessLLM
└── README.md
```

---

## 7. Giấy phép & Ghi nguồn (License & Attribution)

- **Mã nguồn ChessLLM:** Phát hành theo giấy phép **MIT License** (xem tệp `LICENSE`).
- **Thành phần & Dữ liệu bên thứ ba:**
  - **Lichess Elite Database:** Cung cấp bởi https://database.nikonoel.fr/ (tổng hợp từ dữ liệu mở Lichess).
  - **Stockfish:** Công cụ cờ vua mã nguồn mở theo giấy phép **GNU GPLv3** (https://stockfishchess.org/), được gọi như tiến trình độc lập qua giao thức UCI.
  - **python-chess:** Thư viện xử lý luật cờ vua Python theo giấy phép **GNU GPLv3** (https://github.com/niklasf/python-chess).
  - **Chessground:** Thành phần bàn cờ giao diện web của Lichess theo giấy phép **GNU GPLv3** (https://github.com/lichess-org/chessground).
