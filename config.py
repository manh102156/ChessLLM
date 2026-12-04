import os
import torch
import chess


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


# Lớp cấu hình toàn cục chứa đường dẫn, siêu tham số Học sâu (Transformer) và thiết lập trò chơi
class Config:
    IS_KAGGLE = _is_kaggle()

    # Đường dẫn các thư mục gốc lưu trữ dữ liệu PGN, trọng số huấn luyện và biên bản ván đấu
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = _default_data_dir(BASE_DIR)
    CHECKPOINT_DIR = _default_checkpoint_dir(BASE_DIR)
    PROCESSED_DIR = _default_processed_dir(CHECKPOINT_DIR)
    BENCHMARK_PLOTS_DIR = os.path.join(CHECKPOINT_DIR, "benchmark_plots")
    SAVED_GAMES_DIR = os.path.join(BASE_DIR, "saved_games")

    # Đường dẫn lưu từ điển token, dữ liệu memmap, trọng số mô hình, ONNX và kết quả đánh giá
    VOCAB_PATH = os.path.join(PROCESSED_DIR, "vocab.json")
    PROCESSED_DATA_PATH = os.path.join(CHECKPOINT_DIR, "processed_games.pt")
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_chess_llm.pt")
    LAST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "last_checkpoint.pt")
    RESUME_CHECKPOINT_PATH = os.environ.get("CHESSLLM_RESUME_PATH", "")
    ONNX_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "chessgpt.onnx")
    ONNX_INT8_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "chessgpt_int8.onnx")
    METRICS_PATH = os.path.join(CHECKPOINT_DIR, "benchmark_metrics.json")
    STOCKFISH_PATH = os.environ.get(
        "CHESSLLM_STOCKFISH_PATH", os.path.join(BASE_DIR, "stockfish.exe")
    )

    # Siêu tham số lọc dữ liệu PGN, độ dài chuỗi ngữ cảnh tối đa (T=256) và tỷ lệ chia tập Train/Val/Test
    MAX_GAMES = 800000
    MIN_MOVES_PER_GAME = 30
    MIN_DRAW_MOVES = 60
    CONTEXT_LENGTH = 256
    TRAIN_RATIO = 0.96
    VAL_RATIO = 0.02

    # Siêu tham số kiến trúc mạng ChessGPT (GĐ1 Kaggle GPU 16GB: ~25M tham số)
    # Nếu chạy lại cấu hình nhỏ local (4GB VRAM): 256 / 8 / 8
    EMBED_DIM = 384
    NUM_HEADS = 8
    NUM_LAYERS = 12
    DROPOUT = 0.1

    # Siêu tham số huấn luyện Học sâu: Effective Batch = BATCH_SIZE * GRAD_ACCUM_STEPS = 256
    BATCH_SIZE = 64
    GRAD_ACCUM_STEPS = 4
    LEARNING_RATE = 6e-4
    WEIGHT_DECAY = 0.01
    EPOCHS = 15
    NUM_WORKERS = 2 if IS_KAGGLE else 0
    PIN_MEMORY = torch.cuda.is_available()
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    # Tham số điều khiển phản hồi trong game
    HINT_TIMEOUT_SEC = 10
    BOT_DELAY_MS = 500

    # Bảng giá trị quân cờ chuẩn dùng chung cho toàn bộ hệ thống đánh giá và chiến thuật
    PIECE_VALUES = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.1,
        chess.BISHOP: 3.3,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
        chess.KING: 0.0,
    }

    # Phương thức lớp kiểm tra và tự động khởi tạo các thư mục ghi được (bỏ qua /kaggle/input chỉ đọc)
    @classmethod
    def ensure_dirs(cls):
        for path in (
            cls.CHECKPOINT_DIR,
            cls.BENCHMARK_PLOTS_DIR,
            cls.SAVED_GAMES_DIR,
        ):
            if path and not path.startswith("/kaggle/input"):
                os.makedirs(path, exist_ok=True)
        if cls.DATA_DIR and not cls.DATA_DIR.startswith("/kaggle/input"):
            os.makedirs(cls.DATA_DIR, exist_ok=True)
        if cls.PROCESSED_DIR and not cls.PROCESSED_DIR.startswith("/kaggle/input"):
            os.makedirs(cls.PROCESSED_DIR, exist_ok=True)


# Chuyển mã màu HEX (#RRGGBB) sang tuple RGB cho Pillow và BGR cho OpenCV
def hex_to_rgb(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def hex_to_bgr(hex_color: str) -> tuple:
    r, g, b = hex_to_rgb(hex_color)
    return (b, g, r)


# Bảng token thiết kế tập trung: màu sắc, khoảng cách, cỡ chữ và kích thước thành phần UI
class UITheme:
    BG_HEX = "#26211D"
    PANEL_HEX = "#312A24"
    PANEL_SEC_HEX = "#3B332C"
    BORDER_HEX = "#695A4C"
    DIVIDER_HEX = "#50443A"
    ROW_ALT_HEX = "#362F28"
    ROW_HOVER_HEX = "#493F36"
    ROW_SELECTED_HEX = "#5B4C32"
    ROW_CURRENT_HEX = "#455537"

    TEXT_PRIMARY_HEX = "#F8F4EC"
    TEXT_SECONDARY_HEX = "#D8CEC0"
    TEXT_MUTED_HEX = "#ADA293"
    TEXT_DARK_HEX = "#1A1613"

    ACCENT_GOLD_HEX = "#EBC058"
    ACCENT_GOLD_HOVER_HEX = "#F5CE6E"
    ACCENT_GOLD_PRESSED_HEX = "#D4A741"
    ACCENT_GOLD_BORDER_HEX = "#E5C06E"
    ACCENT_OLIVE_HEX = "#A2B66A"
    ACCENT_OLIVE_HOVER_HEX = "#B3C77C"
    ACCENT_OLIVE_PRESSED_HEX = "#8C9F58"
    ACCENT_OLIVE_BORDER_HEX = "#A6B477"

    SUCCESS_HEX = "#74D48D"
    WARNING_HEX = "#EBC058"
    DANGER_HEX = "#DF796D"
    DANGER_BG_HEX = "#AE564C"
    DANGER_HOVER_HEX = "#C46358"
    DANGER_PRESSED_HEX = "#95463E"

    LIGHT_SQ_HEX = "#DDD8C2"
    DARK_SQ_HEX = "#718B56"
    BOARD_BORDER_HEX = "#847160"
    COORD_TEXT_HEX = "#DDD3C5"

    WHITE_PIECE_FILL_BGR = hex_to_bgr("#FDFBF5")
    WHITE_PIECE_OUTLINE_BGR = hex_to_bgr("#241E19")
    WHITE_PIECE_INNER_BGR = hex_to_bgr("#9E9283")
    BLACK_PIECE_FILL_BGR = hex_to_bgr("#25211D")
    BLACK_PIECE_OUTLINE_BGR = hex_to_bgr("#0D0B09")
    BLACK_PIECE_INNER_BGR = hex_to_bgr("#CCC2B4")

    BG_RGB = hex_to_rgb(BG_HEX)
    PANEL_RGB = hex_to_rgb(PANEL_HEX)
    PANEL_SEC_RGB = hex_to_rgb(PANEL_SEC_HEX)
    BORDER_RGB = hex_to_rgb(BORDER_HEX)
    DIVIDER_RGB = hex_to_rgb(DIVIDER_HEX)
    ROW_ALT_RGB = hex_to_rgb(ROW_ALT_HEX)
    ROW_HOVER_RGB = hex_to_rgb(ROW_HOVER_HEX)
    ROW_SELECTED_RGB = hex_to_rgb(ROW_SELECTED_HEX)
    ROW_CURRENT_RGB = hex_to_rgb(ROW_CURRENT_HEX)

    TEXT_PRIMARY_RGB = hex_to_rgb(TEXT_PRIMARY_HEX)
    TEXT_SECONDARY_RGB = hex_to_rgb(TEXT_SECONDARY_HEX)
    TEXT_MUTED_RGB = hex_to_rgb(TEXT_MUTED_HEX)
    TEXT_DARK_RGB = hex_to_rgb(TEXT_DARK_HEX)

    ACCENT_GOLD_RGB = hex_to_rgb(ACCENT_GOLD_HEX)
    ACCENT_GOLD_HOVER_RGB = hex_to_rgb(ACCENT_GOLD_HOVER_HEX)
    ACCENT_GOLD_PRESSED_RGB = hex_to_rgb(ACCENT_GOLD_PRESSED_HEX)
    ACCENT_GOLD_BORDER_RGB = hex_to_rgb(ACCENT_GOLD_BORDER_HEX)
    ACCENT_OLIVE_RGB = hex_to_rgb(ACCENT_OLIVE_HEX)
    ACCENT_OLIVE_HOVER_RGB = hex_to_rgb(ACCENT_OLIVE_HOVER_HEX)
    ACCENT_OLIVE_PRESSED_RGB = hex_to_rgb(ACCENT_OLIVE_PRESSED_HEX)
    ACCENT_OLIVE_BORDER_RGB = hex_to_rgb(ACCENT_OLIVE_BORDER_HEX)

    SUCCESS_RGB = hex_to_rgb(SUCCESS_HEX)
    WARNING_RGB = hex_to_rgb(WARNING_HEX)
    DANGER_RGB = hex_to_rgb(DANGER_HEX)
    DANGER_BG_RGB = hex_to_rgb(DANGER_BG_HEX)
    DANGER_HOVER_RGB = hex_to_rgb(DANGER_HOVER_HEX)
    DANGER_PRESSED_RGB = hex_to_rgb(DANGER_PRESSED_HEX)
    BOARD_BORDER_RGB = hex_to_rgb(BOARD_BORDER_HEX)
    COORD_TEXT_RGB = hex_to_rgb(COORD_TEXT_HEX)

    BTN_DISABLED_BG_RGB = hex_to_rgb("#2C2621")
    BTN_DISABLED_BORDER_RGB = hex_to_rgb("#493F36")
    BTN_PRESSED_RGB = hex_to_rgb("#25201B")
    SCROLL_TRACK_RGB = hex_to_rgb("#29231F")
    SCROLL_THUMB_IDLE_RGB = hex_to_rgb("#52473D")
    SHADOW_RGB = hex_to_rgb("#14110E")

    BG_BGR = hex_to_bgr(BG_HEX)
    LIGHT_SQ_BGR = hex_to_bgr(LIGHT_SQ_HEX)
    DARK_SQ_BGR = hex_to_bgr(DARK_SQ_HEX)
    ACCENT_GOLD_BGR = hex_to_bgr(ACCENT_GOLD_HEX)
    ACCENT_OLIVE_BGR = hex_to_bgr(ACCENT_OLIVE_HEX)
    DANGER_BGR = hex_to_bgr(DANGER_HEX)
    LEGAL_INDICATOR_BGR = hex_to_bgr("#1E1A16")

    ARROW_COLORS_BGR = [
        (hex_to_bgr("#6AD187"), hex_to_bgr("#2B6B3E")),
        (hex_to_bgr("#8CB6D1"), hex_to_bgr("#3E637D")),
        (hex_to_bgr("#EDC053"), hex_to_bgr("#8A661A")),
    ]
    SUGGESTION_COLORS_RGB = [
        hex_to_rgb("#6AD187"),
        hex_to_rgb("#8CB6D1"),
        hex_to_rgb("#EDC053"),
    ]

    PANEL_PADDING = 16
    COLUMN_GAP = 20
    SECTION_GAP = 12
    BOARD_RADIUS = 3
    BUTTON_RADIUS = 5
    PROMO_RADIUS = 5
    BUTTON_HEIGHT = 42
    BUTTON_GAP = 8
    HISTORY_ROW_H = 34
    SCROLLBAR_W = 6

    FONT_TITLE = 28
    FONT_SECTION = 17
    FONT_BODY = 15
    FONT_NOTATION = 17
    FONT_ANALYSIS = 16
    FONT_MOVE_NUM = 15
    FONT_COORD = 16
    FONT_CAPTION = 14


# Hệ thống nhãn giao diện tiếng Việt thống nhất, giữ nguyên ký hiệu cờ vua quốc tế
class UIText:
    WINDOW_TITLE = "ChessLLM"
    APP_TITLE = "ChessLLM"

    OPPONENT_NAMES = ["Người", "Random Bot", "Greedy Bot", "Stockfish 1320"]
    PGN_FOLDERS = ["vsHuman", "vsRandomBot", "vsGreedyBot", "vsStockfish"]
    STATUS_LABELS = {
        "SETUP": "Chuẩn bị",
        "PLAYING": "Đang thi đấu",
        "PAUSED": "Tạm dừng",
        "GAME_OVER": "Kết thúc",
    }

    HISTORY_TITLE = "Lịch sử nước đi"
    COL_NUM = "#"
    COL_WHITE = "Trắng"
    COL_BLACK = "Đen"

    SUGGESTIONS_TITLE = "Gợi ý ChessLLM"
    ANALYSIS_TIME_FMT = "Thời gian phân tích: {elapsed:.1f}s"
    WAITING_HINT_TEXT = "Đang phân tích thế cờ..."
    GAME_OVER_HINT_TEXT = "Ván đấu đã kết thúc"
    SETUP_HINT_TEXT = "Nhấn Bắt đầu để nhận gợi ý"
    PAUSED_HINT_TEXT = "Ván đấu đang tạm dừng"
    NO_HISTORY_TEXT = "Chưa có nước đi nào"
    VIEWING_PLY_FMT = "Xem nước {ply}/{total}"

    BTN_START = "Bắt đầu"
    BTN_PAUSE = "Tạm dừng"
    BTN_RESUME = "Tiếp tục"
    BTN_PLAY_AGAIN = "Chơi lại"
    BTN_SIDE_WHITE = "Quân: Trắng"
    BTN_SIDE_BLACK = "Quân: Đen"
    BTN_HINT_ON = "Gợi ý: Bật"
    BTN_HINT_OFF = "Gợi ý: Tắt"
    BTN_UNDO = "Hoàn tác"
    BTN_RESIGN = "Đầu hàng"
    BTN_RESET = "Trận mới"

    HOTKEYS_TITLE = "Phím tắt điều khiển"
    HOTKEYS_LIST = [
        ("Space", "Bắt đầu / Tạm dừng / Chơi lại"),
        ("1 - 4", "Chọn chế độ đối thủ (khi Chuẩn bị)"),
        ("C", "Đổi màu quân Trắng / Đen"),
        ("F", "Bật / Tắt gợi ý ChessLLM"),
        ("Z", "Hoàn tác lượt đi"),
        ("G", "Đầu hàng"),
        ("R", "Tạo trận mới"),
        ("W / S", "Cuộn lịch sử lên / xuống"),
        ("Esc", "Thoát chương trình"),
    ]
