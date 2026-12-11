import os
import shutil
import chess

try:
    import torch as _torch

    _HAS_CUDA = _torch.cuda.is_available()
except ImportError:
    _HAS_CUDA = False


def _is_kaggle() -> bool:
    return os.path.exists("/kaggle/working")


def _default_data_dir(base_dir: str) -> str:
    env_dir = os.environ.get("CHESSLLM_DATA_DIR")
    if env_dir:
        return env_dir
    if _is_kaggle():
        return "/kaggle/input/chessllm-pgn-data"
    return os.path.join(base_dir, "data")


def _default_checkpoint_dir(base_dir: str) -> str:
    env_dir = os.environ.get("CHESSLLM_CHECKPOINT_DIR")
    if env_dir:
        return env_dir
    if _is_kaggle():
        return "/kaggle/working/checkpoints"
    return os.path.join(base_dir, "checkpoints")


def _default_processed_dir(checkpoint_dir: str) -> str:
    env_dir = os.environ.get("CHESSLLM_PROCESSED_DIR")
    if env_dir:
        return env_dir
    return os.path.join(checkpoint_dir, "processed")


def _default_stockfish_path(base_dir: str) -> str:
    env_path = os.environ.get("CHESSLLM_STOCKFISH_PATH")
    if env_path:
        return env_path
    win_local = os.path.join(base_dir, "stockfish.exe")
    if os.path.exists(win_local):
        return win_local
    return shutil.which("stockfish") or win_local


# Cấu hình trung tâm cho đường dẫn dữ liệu, siêu tham số mạng ChessGPT và thông số hệ thống
class Config:
    IS_KAGGLE = _is_kaggle()

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = _default_data_dir(BASE_DIR)
    CHECKPOINT_DIR = _default_checkpoint_dir(BASE_DIR)
    PROCESSED_DIR = _default_processed_dir(CHECKPOINT_DIR)
    BENCHMARK_PLOTS_DIR = os.path.join(CHECKPOINT_DIR, "benchmark_plots")
    SAVED_GAMES_DIR = os.path.join(BASE_DIR, "saved_games")

    VOCAB_PATH = os.path.join(PROCESSED_DIR, "vocab.json")
    PROCESSED_DATA_PATH = os.path.join(CHECKPOINT_DIR, "processed_games.pt")
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_chess_llm.pt")
    LAST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pt")
    RESUME_CHECKPOINT_PATH = os.environ.get("CHESSLLM_RESUME_PATH", "")
    ONNX_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "chessgpt.onnx")
    ONNX_INT8_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "chessgpt_int8.onnx")
    METRICS_PATH = os.path.join(CHECKPOINT_DIR, "benchmark_metrics.json")
    STOCKFISH_PATH = _default_stockfish_path(BASE_DIR)

    # Tham số tiền xử lý dữ liệu PGN và độ dài ngữ cảnh chuỗi nước đi (T=256)
    MAX_GAMES = 800000
    MIN_MOVES_PER_GAME = 30
    MIN_DRAW_MOVES = 60
    CONTEXT_LENGTH = 256
    TRAIN_RATIO = 0.96
    VAL_RATIO = 0.02

    # Siêu tham số kiến trúc Transformer Decoder-only ChessGPT (~40M tham số)
    EMBED_DIM = 512
    NUM_HEADS = 8
    NUM_LAYERS = 12
    DROPOUT = 0.1

    # Siêu tham số huấn luyện Học sâu (Effective Batch Size = 64 * 4 = 256)
    BATCH_SIZE = 32
    GRAD_ACCUM_STEPS = 8
    LEARNING_RATE = 4e-4
    WEIGHT_DECAY = 0.01
    EPOCHS = 10
    NUM_WORKERS = 2 if IS_KAGGLE else 0
    PIN_MEMORY = _HAS_CUDA
    DEVICE = "cuda" if _HAS_CUDA else "cpu"
    SEED = 42

    # Bảng giá trị quân cờ chuẩn dùng cho hàm đánh giá thế cờ và chiến thuật
    PIECE_VALUES = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.1,
        chess.BISHOP: 3.3,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
        chess.KING: 0.0,
    }

    # Tự động khởi tạo các thư mục ghi được khi khởi chạy
    @classmethod
    def ensure_dirs(cls):
        for path in (cls.CHECKPOINT_DIR, cls.BENCHMARK_PLOTS_DIR, cls.SAVED_GAMES_DIR):
            if path and not path.startswith("/kaggle/input"):
                os.makedirs(path, exist_ok=True)
        if cls.DATA_DIR and not cls.DATA_DIR.startswith("/kaggle/input"):
            os.makedirs(cls.DATA_DIR, exist_ok=True)
        if cls.PROCESSED_DIR and not cls.PROCESSED_DIR.startswith("/kaggle/input"):
            os.makedirs(cls.PROCESSED_DIR, exist_ok=True)
