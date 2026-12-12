import os
import shutil
import chess

try:
    import torch as _torch

    _HAS_CUDA = _torch.cuda.is_available()
except ImportError:
    _HAS_CUDA = False


# Kiểm tra môi trường chạy trên Kaggle Notebook
def _is_kaggle() -> bool:
    return os.path.exists("/kaggle/working")


# Xác định thư mục chứa dữ liệu PGN đầu vào
def _default_data_dir(base_dir: str) -> str:
    env_dir = os.environ.get("CHESSLLM_DATA_DIR")
    if env_dir:
        return env_dir
    if _is_kaggle():
        return "/kaggle/input/chessllm-pgn-data"
    return os.path.join(base_dir, "data")


# Xác định thư mục lưu trọng số mô hình và kết quả đánh giá
def _default_checkpoint_dir(base_dir: str) -> str:
    env_dir = os.environ.get("CHESSLLM_CHECKPOINT_DIR")
    if env_dir:
        return env_dir
    if _is_kaggle():
        return "/kaggle/working/checkpoints"
    return os.path.join(base_dir, "checkpoints")


# Xác định thư mục lưu dữ liệu nhị phân memmap đã mã hóa
def _default_processed_dir(checkpoint_dir: str) -> str:
    env_dir = os.environ.get("CHESSLLM_PROCESSED_DIR")
    if env_dir:
        return env_dir
    return os.path.join(checkpoint_dir, "processed")


# Xác định đường dẫn tệp thực thi Stockfish theo hệ điều hành
def _default_stockfish_path(base_dir: str) -> str:
    env_path = os.environ.get("CHESSLLM_STOCKFISH_PATH")
    if env_path:
        return env_path
    win_local = os.path.join(base_dir, "stockfish.exe")
    if os.path.exists(win_local):
        return win_local
    return shutil.which("stockfish") or win_local


# Cấu hình trung tâm v2 cho đường dẫn dữ liệu, kiến trúc ChessGPT 62M và huấn luyện 2xT4 DDP
class Config:
    IS_KAGGLE = _is_kaggle()

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = _default_data_dir(BASE_DIR)
    CHECKPOINT_DIR = _default_checkpoint_dir(BASE_DIR)
    PROCESSED_DIR = _default_processed_dir(CHECKPOINT_DIR)
    BENCHMARKS_DIR = os.path.join(CHECKPOINT_DIR, "benchmarks")
    BENCHMARK_PLOTS_DIR = os.path.join(CHECKPOINT_DIR, "benchmark_plots")

    VOCAB_PATH = os.path.join(PROCESSED_DIR, "vocab.json")
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_chess_llm.pt")
    LAST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pt")
    RESUME_CHECKPOINT_PATH = os.environ.get("CHESSLLM_RESUME_PATH", "")
    ONNX_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "chessgpt.onnx")
    ONNX_INT8_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "chessgpt_int8.onnx")
    METRICS_PATH = os.path.join(CHECKPOINT_DIR, "benchmark_metrics.json")
    STOCKFISH_PATH = _default_stockfish_path(BASE_DIR)

    # Tham số tiền xử lý tập dữ liệu PGN quy mô 3 triệu ván và độ dài ngữ cảnh T=256
    MAX_GAMES = 3000000
    MIN_MOVES_PER_GAME = 30
    MIN_DRAW_MOVES = 60
    CONTEXT_LENGTH = 256
    TRAIN_RATIO = 0.97
    VAL_RATIO = 0.015

    # Siêu tham số kiến trúc Decoder-only Transformer ChessGPT v2 (~62M tham số)
    EMBED_DIM = 640
    NUM_HEADS = 10
    NUM_LAYERS = 12
    DROPOUT = 0.05

    # Siêu tham số huấn luyện 2xT4 DDP (32 x 4 x 2 GPU = 256 chuỗi/step, giới hạn phiên 10.5 giờ)
    BATCH_SIZE = 32
    GRAD_ACCUM_STEPS = 4
    LEARNING_RATE = 3e-4
    WARMUP_STEPS = 1000
    WEIGHT_DECAY = 0.01
    EPOCHS = 8
    MAX_TRAIN_HOURS = 10.5
    NUM_WORKERS = 2 if IS_KAGGLE else 0
    PIN_MEMORY = _HAS_CUDA
    DEVICE = "cuda" if _HAS_CUDA else "cpu"
    SEED = 42

    # Bảng giá trị quân cờ cơ bản dùng cho lượng giá thế cờ
    PIECE_VALUES = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.1,
        chess.BISHOP: 3.3,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
        chess.KING: 0.0,
    }

    # Khởi tạo các thư mục ghi được khi hệ thống bắt đầu chạy
    @classmethod
    def ensure_dirs(cls):
        for path in (
            cls.CHECKPOINT_DIR,
            cls.BENCHMARKS_DIR,
            cls.BENCHMARK_PLOTS_DIR,
            cls.DATA_DIR,
            cls.PROCESSED_DIR,
        ):
            if path and not path.startswith("/kaggle/input"):
                os.makedirs(path, exist_ok=True)
