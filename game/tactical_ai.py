import ctypes
import platform
import random
import threading
import time
from pathlib import Path

import chess
import chess.polyglot

# 6 cấp độ chơi chuẩn từ Beginner (1200) đến GM (2700) + 2 chế độ Ablation Study
DIFFICULTY_PROFILES = {
    "beginner": {
        "id": "beginner",
        "label": "Beginner",
        "elo_target": 1200,
        "elo_estimate": "~1200 Elo SF",
        "description": "Thuần ChessGPT, đi đúng luật tự nhiên, phù hợp người mới.",
        "temperature": 1.00,
        "top_k": 6,
        "search_mode": "none",
        "max_depth": 0,
        "time_budget": 0.03,
        "policy_weight_cp": 0,
        "public": True,
    },
    "casual": {
        "id": "casual",
        "label": "Casual",
        "elo_target": 1500,
        "elo_estimate": "~1500 Elo SF",
        "description": "ChessGPT chọn nước chính, C++ lọc blunder nặng (2-ply, ngưỡng 1.4 tốt).",
        "temperature": 0.70,
        "top_k": 20,
        "search_mode": "llm_guarded",
        "max_depth": 2,
        "blunder_margin_cp": 140,
        "time_budget": 0.04,
        "policy_weight_cp": 0,
        "public": True,
    },
    "club": {
        "id": "club",
        "label": "Club",
        "elo_target": 1850,
        "elo_estimate": "~1850 Elo SF",
        "description": "ChessGPT quyết định nước đi trong vùng an toàn 3-ply (ngưỡng 0.8 tốt).",
        "temperature": 0.35,
        "top_k": 24,
        "search_mode": "llm_guarded",
        "max_depth": 3,
        "blunder_margin_cp": 80,
        "time_budget": 0.06,
        "policy_weight_cp": 0,
        "public": True,
    },
    "advanced": {
        "id": "advanced",
        "label": "Expert",
        "elo_target": 2150,
        "elo_estimate": "~2150 Elo SF",
        "description": "ChessGPT dẫn dắt chiến lược, C++ chặn blunder 4-ply (ngưỡng 0.4 tốt).",
        "temperature": 0.20,
        "top_k": 28,
        "search_mode": "llm_guarded",
        "max_depth": 4,
        "blunder_margin_cp": 40,
        "time_budget": 0.12,
        "policy_weight_cp": 0,
        "public": True,
    },
    "master": {
        "id": "master",
        "label": "Master",
        "elo_target": 2400,
        "elo_estimate": "~2400 Elo SF",
        "description": "Hệ lai 6-ply + ChessGPT Policy Ordering, áp lực tàn cuộc mạnh.",
        "temperature": 0.18,
        "top_k": 12,
        "search_mode": "cpp_hybrid",
        "max_depth": 6,
        "time_budget": 0.22,
        "policy_weight_cp": 25,
        "public": True,
    },
    "gm": {
        "id": "gm",
        "label": "GM",
        "elo_target": 2650,
        "elo_estimate": "~2650 Elo SF",
        "description": "Toàn lực hệ lai ChessGPT ONNX + C++17 Search Core (độ sâu 8-12 ply).",
        "temperature": 0.15,
        "top_k": 12,
        "search_mode": "cpp_hybrid",
        "max_depth": 12,
        "time_budget": 0.38,
        "policy_weight_cp": 25,
        "public": True,
    },
    # Chế độ Ablation Study cho báo cáo học thuật
    "pure_llm": {
        "id": "pure_llm",
        "label": "Ablation: Pure ChessGPT",
        "elo_target": 1500,
        "elo_estimate": "~1500 Elo SF",
        "description": "Thuần ChessGPT 62M (argmax, không search).",
        "temperature": 0.15,
        "top_k": 1,
        "search_mode": "argmax_llm",
        "max_depth": 0,
        "time_budget": 0.03,
        "policy_weight_cp": 0,
        "public": False,
    },
    "llm_guarded": {
        "id": "llm_guarded",
        "label": "Ablation: ChessGPT + Guardrail",
        "elo_target": 2165,
        "elo_estimate": "~2165 Elo SF",
        "description": "ChessGPT 62M chọn nước 100% trong tập an toàn (C++ 4-ply chặn blunder ±40cp).",
        "temperature": 0.15,
        "top_k": 32,
        "search_mode": "llm_guarded",
        "max_depth": 4,
        "blunder_margin_cp": 40,
        "time_budget": 0.12,
        "policy_weight_cp": 0,
        "public": False,
    },
    "pure_search": {
        "id": "pure_search",
        "label": "Ablation: Pure C++ Search",
        "elo_target": 2390,
        "elo_estimate": "~2390 Elo SF",
        "description": "Chỉ C++ Search Core (tắt ChessGPT policy).",
        "temperature": 0.15,
        "top_k": 0,
        "search_mode": "cpp_only",
        "max_depth": 12,
        "time_budget": 0.38,
        "policy_weight_cp": 0,
        "public": False,
    },
}

# Bí danh ánh xạ tên cấp độ tương thích cho công cụ dòng lệnh
DIFFICULTY_ALIASES = {
    "max": "gm",
}

def resolve_difficulty(difficulty: str) -> str:
    key = (difficulty or "gm").strip().lower()
    key = DIFFICULTY_ALIASES.get(key, key)
    return key if key in DIFFICULTY_PROFILES else "gm"

def get_public_difficulty_profiles() -> list:
    order = ["beginner", "casual", "club", "advanced", "master", "gm"]
    return [
        {
            "id": DIFFICULTY_PROFILES[k]["id"],
            "label": DIFFICULTY_PROFILES[k]["label"],
            "elo_target": DIFFICULTY_PROFILES[k]["elo_target"],
            "elo_estimate": DIFFICULTY_PROFILES[k]["elo_estimate"],
            "description": DIFFICULTY_PROFILES[k]["description"],
        }
        for k in order
    ]

# Cầu nối ctypes an toàn đa luồng tới lõi C++ (search_core.dll / .so)
class _CppSearchBridge:
    def __init__(self):
        self._lock = threading.Lock()
        self._lib = None
        self._has_root_scorer = False
        self._load_error = None
        self._try_load()

    def _try_load(self):
        base_dir = Path(__file__).resolve().parent / "cpp_search"
        lib_name = "search_core.dll" if platform.system() == "Windows" else "search_core.so"
        lib_path = base_dir / lib_name
        if not lib_path.exists():
            self._load_error = f"Không tìm thấy {lib_path}"
            return
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.search_best_move.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.search_best_move.restype = ctypes.c_int
            self._has_root_scorer = hasattr(lib, "score_root_moves")
            if self._has_root_scorer:
                lib.score_root_moves.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                lib.score_root_moves.restype = ctypes.c_int
            self._lib = lib
            self._load_error = None
        except Exception as exc:
            self._lib = None
            self._load_error = str(exc)

    @property
    def available(self) -> bool:
        return self._lib is not None

    @property
    def load_error(self):
        return self._load_error

    def search(
        self,
        board: chess.Board,
        prob_map: dict,
        max_depth: int,
        time_ms: int,
        policy_weight_cp: int,
    ):
        if self._lib is None:
            return None

        root_fen = board.root().fen()
        history_uci = " ".join(m.uci() for m in board.move_stack)
        policy_csv = ",".join(f"{uci}:{prob:.5f}" for uci, prob in prob_map.items())

        out_uci = ctypes.create_string_buffer(16)
        out_score = ctypes.c_int(0)
        out_depth = ctypes.c_int(0)
        out_nodes = ctypes.c_uint64(0)

        with self._lock:
            rc = self._lib.search_best_move(
                root_fen.encode("utf-8"),
                history_uci.encode("utf-8"),
                policy_csv.encode("utf-8"),
                int(max_depth),
                int(max(1, time_ms)),
                int(max(0, policy_weight_cp)),
                out_uci,
                ctypes.byref(out_score),
                ctypes.byref(out_depth),
                ctypes.byref(out_nodes),
            )

        if rc != 0:
            return None

        uci_str = out_uci.value.decode("utf-8", errors="ignore").strip().lower()
        if len(uci_str) < 4 or uci_str == "0000":
            return None

        try:
            mv = chess.Move.from_uci(uci_str)
        except ValueError:
            return None

        if mv not in board.legal_moves:
            return None
        return mv

    def score_root_moves(
        self,
        board: chess.Board,
        max_depth: int,
        time_ms: int,
        blunder_margin_cp: int,
    ):
        if self._lib is None or not self._has_root_scorer:
            return None

        root_fen = board.root().fen()
        history_uci = " ".join(m.uci() for m in board.move_stack)
        out_buf = ctypes.create_string_buffer(4096)
        out_depth = ctypes.c_int(0)
        out_nodes = ctypes.c_uint64(0)

        with self._lock:
            rc = self._lib.score_root_moves(
                root_fen.encode("utf-8"),
                history_uci.encode("utf-8"),
                int(max_depth),
                int(max(1, time_ms)),
                int(max(0, blunder_margin_cp)),
                out_buf,
                4096,
                ctypes.byref(out_depth),
                ctypes.byref(out_nodes),
            )

        if rc != 0:
            return None

        raw = out_buf.value.decode("utf-8", errors="ignore").strip()
        if not raw:
            return None

        scores = {}
        for item in raw.split(","):
            if ":" not in item:
                continue
            uci, sc_str = item.split(":", 1)
            try:
                scores[uci.strip().lower()] = int(sc_str)
            except ValueError:
                continue
        return scores if scores else None

_CPP_BRIDGE = _CppSearchBridge()

def is_cpp_search_available() -> bool:
    return _CPP_BRIDGE.available

# Dự phòng Python v2 (PeSTO + Iterative Deepening Alpha-Beta) nếu chưa build C++
_MG_PAWN = [
      0,   0,   0,   0,   0,   0,   0,   0,
    -35,  -1, -20, -23, -15,  24,  38, -22,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -14,  13,   6,  21,  23,  12,  17, -23,
     -6,   7,  26,  31,  65,  56,  25, -20,
     98, 134,  61,  95,  68, 126,  34, -11,
      0,   0,   0,   0,   0,   0,   0,   0,
]

_EG_PAWN = [
      0,   0,   0,   0,   0,   0,   0,   0,
     13,   8,   8,  10,  13,   0,   2,  -7,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
     32,  24,  13,   5,  -2,   4,  17,  17,
     94, 100,  85,  67,  56,  53,  82,  84,
    178, 173, 158, 134, 147, 132, 165, 187,
      0,   0,   0,   0,   0,   0,   0,   0,
]

_MG_KNIGHT = [
   -105, -21, -58, -33, -17, -28, -19, -23,
    -29, -53, -12,  -3,  -1,  18, -14, -19,
    -23,  -9,  12,  10,  19,  17,  25, -16,
    -13,   4,  16,  13,  28,  19,  21,  -8,
     -9,  17,  19,  53,  37,  69,  18,  22,
    -47,  60,  37,  65,  84, 129,  73,  44,
    -73, -41,  72,  36,  23,  62,   7, -17,
   -167, -89, -34, -49,  61, -97, -15,-107,
]

_EG_KNIGHT = [
    -29, -51, -23, -15, -22, -18, -50, -64,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -58, -38, -13, -28, -31, -27, -63, -99,
]

_MG_BISHOP = [
    -33,  -3, -14, -21, -13, -12, -39, -21,
      4,  15,  16,   0,   7,  21,  33,   1,
      0,  15,  15,  15,  14,  27,  18,  10,
     -6,  13,  13,  26,  34,  12,  10,   4,
     -4,   5,  19,  50,  37,  37,   7,  -2,
    -16,  37,  43,  40,  35,  50,  37,  -2,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -29,   4, -82, -37, -25, -42,   7,  -8,
]

_EG_BISHOP = [
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
     -3,   9,  12,   9,  14,  10,   3,   2,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
]

_MG_ROOK = [
    -19, -13,   1,  17,  16,   7, -37, -26,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -24, -11,   7,  26,  24,  35,  -8, -20,
     -5,  19,  26,  36,  17,  45,  61,  16,
     27,  32,  58,  62,  80,  67,  26,  44,
     32,  42,  32,  51,  63,   9,  31,  43,
]

_EG_ROOK = [
     -9,   2,   3,  -1,  -5, -13,   4, -20,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
      4,   3,  13,   1,   2,   1,  -1,   2,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
     11,  13,  13,  11,  -3,   3,   8,   3,
     13,  10,  18,  15,  12,  12,   8,   5,
]

_MG_QUEEN = [
     -1, -18,  -9,  10, -15, -25, -31, -50,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -28,   0,  29,  12,  59,  44,  43,  45,
]

_EG_QUEEN = [
    -33, -28, -22, -43,  -5, -32, -20, -41,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -18,  28,  19,  47,  31,  34,  39,  23,
      3,  22,  24,  45,  57,  40,  57,  36,
    -20,   6,   9,  49,  47,  35,  19,   9,
    -17,  20,  32,  41,  58,  25,  30,   0,
     -9,  22,  22,  27,  27,  19,  10,  20,
]

_MG_KING = [
    -15,  36,  12, -54,   8, -28,  24,  14,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -14, -14, -22, -46, -44, -30, -15, -27,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -17, -20, -12, -27, -30, -25, -14, -36,
     -9,  24,   2, -16, -20,   6,  22, -22,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
    -65,  23,  16, -15, -56, -34,   2,  13,
]

_EG_KING = [
    -53, -34, -21, -11, -28, -14, -24, -43,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -18,  -4,  21,  24,  27,  23,   9, -11,
     -8,  22,  24,  27,  26,  33,  26,   3,
     10,  17,  23,  15,  20,  45,  44,  13,
    -12,  17,  14,  17,  17,  38,  23,  11,
    -74, -35, -18, -18, -11,  15,   4, -17,
]

_MG_VAL = {chess.PAWN: 82, chess.KNIGHT: 337, chess.BISHOP: 365, chess.ROOK: 477, chess.QUEEN: 1025, chess.KING: 0}
_EG_VAL = {chess.PAWN: 94, chess.KNIGHT: 281, chess.BISHOP: 297, chess.ROOK: 512, chess.QUEEN: 936, chess.KING: 0}
_PHASE_INC = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0}
_MAT_SIMPLE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

_MG_RAW = {
    chess.PAWN: _MG_PAWN, chess.KNIGHT: _MG_KNIGHT, chess.BISHOP: _MG_BISHOP,
    chess.ROOK: _MG_ROOK, chess.QUEEN: _MG_QUEEN, chess.KING: _MG_KING,
}
_EG_RAW = {
    chess.PAWN: _EG_PAWN, chess.KNIGHT: _EG_KNIGHT, chess.BISHOP: _EG_BISHOP,
    chess.ROOK: _EG_ROOK, chess.QUEEN: _EG_QUEEN, chess.KING: _EG_KING,
}

_MG_TABLE_W = {pt: [_MG_VAL[pt] + _MG_RAW[pt][sq] for sq in range(64)] for pt in _MG_RAW}
_MG_TABLE_B = {pt: [_MG_VAL[pt] + _MG_RAW[pt][chess.square_mirror(sq)] for sq in range(64)] for pt in _MG_RAW}
_EG_TABLE_W = {pt: [_EG_VAL[pt] + _EG_RAW[pt][sq] for sq in range(64)] for pt in _EG_RAW}
_EG_TABLE_B = {pt: [_EG_VAL[pt] + _EG_RAW[pt][chess.square_mirror(sq)] for sq in range(64)] for pt in _EG_RAW}

_FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]
_PASSED_MASK_W = [0] * 64
_PASSED_MASK_B = [0] * 64
for _sq in range(64):
    _f, _r = chess.square_file(_sq), chess.square_rank(_sq)
    _adj_files = _FILE_MASKS[_f]
    if _f > 0:
        _adj_files |= _FILE_MASKS[_f - 1]
    if _f < 7:
        _adj_files |= _FILE_MASKS[_f + 1]
    _ahead_w = 0
    for _rr in range(_r + 1, 8):
        _ahead_w |= chess.BB_RANKS[_rr]
    _ahead_b = 0
    for _rr in range(0, _r):
        _ahead_b |= chess.BB_RANKS[_rr]
    _PASSED_MASK_W[_sq] = _adj_files & _ahead_w
    _PASSED_MASK_B[_sq] = _adj_files & _ahead_b

_PASSED_BONUS_EG = [0, 10, 18, 32, 55, 95, 155, 0]
_MATE_SCORE = 100000
_TT_EXACT, _TT_LOWER, _TT_UPPER = 0, 1, 2

def chebyshev_dist(sq1: int, sq2: int) -> int:
    return max(
        abs(chess.square_file(sq1) - chess.square_file(sq2)),
        abs(chess.square_rank(sq1) - chess.square_rank(sq2)),
    )

def center_manhattan_dist(sq: int) -> int:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return max(3 - f, f - 4, 0) + max(3 - r, r - 4, 0)

def evaluate_board_cp(board: chess.Board) -> int:
    mg_w = mg_b = eg_w = eg_b = 0
    phase = 0

    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]
    w_pawns_bb = board.pawns & w_occ
    b_pawns_bb = board.pawns & b_occ

    for pt, bb_all in (
        (chess.PAWN, board.pawns),
        (chess.KNIGHT, board.knights),
        (chess.BISHOP, board.bishops),
        (chess.ROOK, board.rooks),
        (chess.QUEEN, board.queens),
        (chess.KING, board.kings),
    ):
        inc = _PHASE_INC[pt]
        mg_tw, eg_tw = _MG_TABLE_W[pt], _EG_TABLE_W[pt]
        mg_tb, eg_tb = _MG_TABLE_B[pt], _EG_TABLE_B[pt]

        bb_w = bb_all & w_occ
        while bb_w:
            lsb = bb_w & -bb_w
            sq = lsb.bit_length() - 1
            mg_w += mg_tw[sq]
            eg_w += eg_tw[sq]
            phase += inc
            bb_w ^= lsb

        bb_b = bb_all & b_occ
        while bb_b:
            lsb = bb_b & -bb_b
            sq = lsb.bit_length() - 1
            mg_b += mg_tb[sq]
            eg_b += eg_tb[sq]
            phase += inc
            bb_b ^= lsb

    if (board.bishops & w_occ).bit_count() >= 2:
        mg_w += 30
        eg_w += 40
    if (board.bishops & b_occ).bit_count() >= 2:
        mg_b += 30
        eg_b += 40

    bb = w_pawns_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        if not (_PASSED_MASK_W[sq] & b_pawns_bb):
            r = sq >> 3
            mg_w += _PASSED_BONUS_EG[r] >> 1
            eg_w += _PASSED_BONUS_EG[r]
        bb ^= lsb

    bb = b_pawns_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        if not (_PASSED_MASK_B[sq] & w_pawns_bb):
            r = 7 - (sq >> 3)
            mg_b += _PASSED_BONUS_EG[r] >> 1
            eg_b += _PASSED_BONUS_EG[r]
        bb ^= lsb

    bb = board.rooks & w_occ
    while bb:
        lsb = bb & -bb
        f_mask = _FILE_MASKS[(lsb.bit_length() - 1) & 7]
        if not (w_pawns_bb & f_mask):
            bonus = 22 if not (b_pawns_bb & f_mask) else 10
            mg_w += bonus
            eg_w += bonus >> 1
        bb ^= lsb

    bb = board.rooks & b_occ
    while bb:
        lsb = bb & -bb
        f_mask = _FILE_MASKS[(lsb.bit_length() - 1) & 7]
        if not (b_pawns_bb & f_mask):
            bonus = 22 if not (w_pawns_bb & f_mask) else 10
            mg_b += bonus
            eg_b += bonus >> 1
        bb ^= lsb

    mg_phase = 24 if phase > 24 else phase
    eg_phase = 24 - mg_phase
    score = ((mg_w - mg_b) * mg_phase + (eg_w - eg_b) * eg_phase) // 24

    if eg_phase >= 14 and abs(score) >= 350:
        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        if wk is not None and bk is not None:
            if score > 0:
                score += center_manhattan_dist(bk) * 14 + (8 - chebyshev_dist(wk, bk)) * 8
            else:
                score -= center_manhattan_dist(wk) * 14 + (8 - chebyshev_dist(wk, bk)) * 8

    return score if board.turn == chess.WHITE else -score

class _SearchTimeout(Exception):
    pass

class _HybridSearcher:
    def __init__(self, time_budget: float = 0.45, max_depth: int = 6):
        self.time_budget = time_budget
        self.max_depth = max_depth
        self.tt = {}
        self.killers = [[None, None] for _ in range(32)]
        self.history = {}
        self.nodes = 0
        self.deadline = 0.0

    def _check_time(self):
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() >= self.deadline:
            raise _SearchTimeout()

    def _order_moves(self, board: chess.Board, moves: list, ply: int, tt_move=None) -> list:
        k1, k2 = self.killers[ply] if ply < 32 else (None, None)
        scored = []
        for mv in moves:
            if mv == tt_move:
                sc = 1_000_000
            elif mv.promotion == chess.QUEEN:
                sc = 900_000
            elif board.is_capture(mv):
                victim = board.piece_at(mv.to_square)
                attacker = board.piece_at(mv.from_square)
                v_val = _MAT_SIMPLE.get(victim.piece_type, 100) if victim else 100
                a_val = _MAT_SIMPLE.get(attacker.piece_type, 100) if attacker else 100
                sc = 100_000 + 10 * v_val - a_val
            elif mv == k1:
                sc = 60_000
            elif mv == k2:
                sc = 50_000
            else:
                sc = self.history.get((board.turn, mv.from_square, mv.to_square), 0)
            scored.append((sc, mv))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [mv for _, mv in scored]

    def _quiesce(self, board: chess.Board, alpha: int, beta: int, q_depth: int) -> int:
        self._check_time()
        stand_pat = evaluate_board_cp(board)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
        if q_depth <= 0 or stand_pat + 950 < alpha:
            return alpha

        captures = [
            m for m in board.legal_moves if board.is_capture(m) or m.promotion == chess.QUEEN
        ]
        if not captures:
            return alpha

        captures = self._order_moves(board, captures, ply=31)
        for mv in captures:
            board.push(mv)
            try:
                score = -self._quiesce(board, -beta, -alpha, q_depth - 1)
            finally:
                board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _negamax(self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int, allow_null: bool = True) -> int:
        self._check_time()
        if ply > 0:
            if board.is_repetition(2) or board.is_insufficient_material() or board.can_claim_fifty_moves():
                return 0

        in_check = board.is_check()
        if in_check and ply < 14:
            depth += 1
        if depth <= 0:
            return self._quiesce(board, alpha, beta, q_depth=4)

        alpha_orig = alpha
        z_hash = chess.polyglot.zobrist_hash(board)
        tt_entry = self.tt.get(z_hash)
        tt_move = None
        if tt_entry is not None:
            tt_depth, tt_flag, tt_score, tt_move = tt_entry
            if tt_depth >= depth and ply > 0:
                if tt_flag == _TT_EXACT:
                    return tt_score
                elif tt_flag == _TT_LOWER and tt_score > alpha:
                    alpha = tt_score
                elif tt_flag == _TT_UPPER and tt_score < beta:
                    beta = tt_score
                if alpha >= beta:
                    return tt_score

        if allow_null and depth >= 3 and not in_check and ply > 0:
            us_occ = board.occupied_co[board.turn]
            if bool(us_occ & (board.knights | board.bishops | board.rooks | board.queens)):
                board.push(chess.Move.null())
                try:
                    null_score = -self._negamax(board, depth - 3, -beta, -beta + 1, ply + 1, allow_null=False)
                finally:
                    board.pop()
                if null_score >= beta:
                    return beta

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return (-_MATE_SCORE + ply) if in_check else 0

        ordered = self._order_moves(board, legal_moves, ply, tt_move=tt_move)
        best_score = -_MATE_SCORE - 100
        best_move = ordered[0]

        for idx, mv in enumerate(ordered):
            is_capture = board.is_capture(mv)
            is_quiet = (not is_capture) and (mv.promotion is None)
            board.push(mv)
            try:
                if idx == 0:
                    score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1, allow_null=True)
                else:
                    reduction = 1 if (depth >= 3 and idx >= 4 and is_quiet and not in_check and not board.is_check()) else 0
                    score = -self._negamax(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, allow_null=True)
                    if score > alpha and reduction > 0:
                        score = -self._negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, allow_null=True)
                    if alpha < score < beta:
                        score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1, allow_null=True)
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_move = mv
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if is_quiet and ply < 32:
                    if self.killers[ply][0] != mv:
                        self.killers[ply][1] = self.killers[ply][0]
                        self.killers[ply][0] = mv
                    h_key = (board.turn, mv.from_square, mv.to_square)
                    self.history[h_key] = self.history.get(h_key, 0) + depth * depth
                break

        if len(self.tt) < 120_000:
            flag = _TT_UPPER if best_score <= alpha_orig else (_TT_LOWER if best_score >= beta else _TT_EXACT)
            self.tt[z_hash] = (depth, flag, best_score, best_move)

        return best_score

    def search(self, board: chess.Board, prob_map: dict, policy_weight_cp: int = 25):
        work_board = board.copy(stack=True)
        legal_moves = list(work_board.legal_moves)
        if not legal_moves:
            return None
        if len(legal_moves) == 1:
            return legal_moves[0]

        for mv in legal_moves:
            work_board.push(mv)
            is_mate = work_board.is_checkmate()
            work_board.pop()
            if is_mate:
                return mv

        self.deadline = time.perf_counter() + self.time_budget
        self.nodes = 0
        root_moves = sorted(
            legal_moves,
            key=lambda m: (
                prob_map.get(m.uci(), 0.0) * 500.0
                + (200.0 if work_board.is_capture(m) or m.promotion == chess.QUEEN else 0.0)
            ),
            reverse=True,
        )
        best_move = root_moves[0]
        prev_score = 0

        for depth in range(1, min(self.max_depth, 6) + 1):
            try:
                cur_best_move = root_moves[0]
                cur_best_score = -_MATE_SCORE - 100
                scored_root = []
                alpha, beta = -_MATE_SCORE - 100, _MATE_SCORE + 100
                a = alpha
                for idx, mv in enumerate(root_moves):
                    bonus = int(round(prob_map.get(mv.uci(), 0.0) * policy_weight_cp)) if policy_weight_cp > 0 else 0
                    work_board.push(mv)
                    try:
                        if idx == 0:
                            sc = -self._negamax(work_board, depth - 1, -beta, -a, ply=1, allow_null=True)
                            is_beat = True
                        else:
                            thresh = (a - bonus) if abs(a) < _MATE_SCORE - 1000 else a
                            sc = -self._negamax(work_board, depth - 1, -thresh - 1, -thresh, ply=1, allow_null=True)
                            is_beat = False
                            if sc > thresh:
                                sc = -self._negamax(work_board, depth - 1, -beta, -thresh, ply=1, allow_null=True)
                                if sc > thresh:
                                    is_beat = True
                    finally:
                        work_board.pop()

                    if is_beat:
                        adj_sc = (sc + bonus) if abs(sc) < _MATE_SCORE - 1000 else sc
                        scored_root.append((adj_sc, sc, mv))
                        if adj_sc > cur_best_score:
                            cur_best_score = adj_sc
                            cur_best_move = mv
                        if adj_sc > a:
                            a = adj_sc

                best_move = cur_best_move
                prev_score = cur_best_score
                if scored_root:
                    scored_root.sort(key=lambda item: item[0], reverse=True)
                    pv_moves = [mv for _, _, mv in scored_root]
                    rest = [mv for mv in root_moves if mv not in pv_moves]
                    root_moves = pv_moves + rest
                if abs(prev_score) >= _MATE_SCORE - 100:
                    break
            except _SearchTimeout:
                break

        return best_move

def _select_beginner_move(board: chess.Board, engine, top_k: int, temperature: float):
    candidates = engine.get_top_legal_moves(board, top_k=top_k, temperature=temperature)
    if not candidates:
        return next(iter(board.legal_moves), None)
    moves = [chess.Move.from_uci(uci) for uci, _, _ in candidates]
    weights = [max(prob, 0.01) for _, _, prob in candidates]
    return random.choices(moves, weights=weights, k=1)[0]

def _select_argmax_llm_move(board: chess.Board, engine, temperature: float = 0.15):
    candidates = engine.get_top_legal_moves(board, top_k=1, temperature=temperature)
    if not candidates:
        return next(iter(board.legal_moves), None)
    return chess.Move.from_uci(candidates[0][0])

# Cơ chế LLM-First + Blunder Filter: C++ chỉ loại nước blunder, LLM quyết định nước đi trong vùng an toàn
def _select_llm_guarded_move(
    board: chess.Board,
    engine,
    max_depth: int,
    time_budget: float,
    blunder_margin_cp: int,
    top_k: int,
    temperature: float,
    allow_sampling: bool = False,
):
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None
    if len(legal_moves) == 1:
        return legal_moves[0]

    llm_candidates = engine.get_top_legal_moves(board, top_k=max(top_k, len(legal_moves)), temperature=temperature)
    prob_map = {uci: prob for uci, _, prob in llm_candidates}

    scores = None
    if _CPP_BRIDGE.available:
        scores = _CPP_BRIDGE.score_root_moves(
            board=board,
            max_depth=max_depth,
            time_ms=int(round(time_budget * 1000)),
            blunder_margin_cp=blunder_margin_cp,
        )

    if scores:
        best_sc = max(scores.values())
        safe_ucis = [
            uci for uci, sc in scores.items()
            if sc >= best_sc - blunder_margin_cp
        ]
        valid_safe = []
        for uci in safe_ucis:
            try:
                mv = chess.Move.from_uci(uci)
                if mv in board.legal_moves:
                    valid_safe.append((mv, prob_map.get(uci, 0.0), scores[uci]))
            except ValueError:
                continue

        if valid_safe:
            if allow_sampling and len(valid_safe) > 1:
                valid_safe.sort(key=lambda item: (item[1], item[2]), reverse=True)
                pool = valid_safe[:4]
                weights = [max(item[1], 0.02) for item in pool]
                return random.choices([item[0] for item in pool], weights=weights, k=1)[0]
            best_item = max(valid_safe, key=lambda item: (item[1], item[2]))
            return best_item[0]

    # Dự phòng khi chưa biên dịch lại DLL hoặc không có C++
    if _CPP_BRIDGE.available:
        mv = _CPP_BRIDGE.search(
            board=board,
            prob_map=prob_map,
            max_depth=max_depth,
            time_ms=int(round(time_budget * 1000)),
            policy_weight_cp=max(30, blunder_margin_cp // 2),
        )
        if mv is not None:
            return mv
    searcher = _HybridSearcher(time_budget=time_budget, max_depth=min(max_depth, 4))
    return searcher.search(board, prob_map, policy_weight_cp=max(30, blunder_margin_cp // 2))

# Hàm điều phối chọn nước đi cho 6 mức độ khó (beginner | casual | club | advanced | master | gm)
def select_tactical_move(
    board: chess.Board,
    engine,
    difficulty: str = "gm",
    time_budget: float = None,
    policy_weight_cp: int = None,
):
    resolved = resolve_difficulty(difficulty)
    profile = DIFFICULTY_PROFILES[resolved]
    mode = profile["search_mode"]
    temp = profile["temperature"]
    top_k = profile["top_k"]

    if mode == "none":
        return _select_beginner_move(board, engine, top_k=top_k, temperature=temp)
    if mode == "argmax_llm":
        return _select_argmax_llm_move(board, engine, temperature=temp)
    if mode == "llm_guarded":
        budget = time_budget if time_budget is not None else profile["time_budget"]
        return _select_llm_guarded_move(
            board=board,
            engine=engine,
            max_depth=profile.get("max_depth", 3),
            time_budget=budget,
            blunder_margin_cp=profile.get("blunder_margin_cp", 80),
            top_k=top_k,
            temperature=temp,
            allow_sampling=(resolved == "casual"),
        )

    budget = time_budget if time_budget is not None else profile["time_budget"]
    max_depth = profile.get("max_depth", 10)
    eff_policy_weight = (
        policy_weight_cp if policy_weight_cp is not None else profile.get("policy_weight_cp", 25)
    )

    if mode == "cpp_only":
        prob_map = {}
        eff_policy_weight = 0
    else:
        eff_temp = 0.45 if (len(board.move_stack) < 8 and resolved in ("master", "gm")) else temp
        llm_candidates = engine.get_top_legal_moves(board, top_k=top_k, temperature=eff_temp)
        prob_map = {uci: prob for uci, _, prob in llm_candidates}

    if _CPP_BRIDGE.available:
        mv = _CPP_BRIDGE.search(
            board=board,
            prob_map=prob_map,
            max_depth=max_depth,
            time_ms=int(round(budget * 1000)),
            policy_weight_cp=eff_policy_weight,
        )
        if mv is not None:
            return mv

    # Tự động chuyển sang bộ tìm kiếm Python khi chưa có thư viện C++
    searcher = _HybridSearcher(time_budget=budget, max_depth=min(max_depth, 6))
    return searcher.search(board, prob_map, policy_weight_cp=eff_policy_weight)
