from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

# Bảng cấu hình các thể thức đồng hồ của Web Chess Arena
TIME_CONTROLS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "id": "standard",
        "label": "Standard 60+30",
        "initial_sec": 3600,
        "increment_sec": 30,
        "unlimited": False,
        "description": "Cờ tiêu chuẩn — 60 phút + 30 giây/nước.",
    },
    "rapid": {
        "id": "rapid",
        "label": "Rapid 15+10",
        "initial_sec": 900,
        "increment_sec": 10,
        "unlimited": False,
        "description": "Cờ nhanh — 15 phút + 10 giây/nước.",
    },
    "blitz": {
        "id": "blitz",
        "label": "Blitz 3+2",
        "initial_sec": 180,
        "increment_sec": 2,
        "unlimited": False,
        "description": "Cờ chớp — 3 phút + 2 giây/nước.",
    },
    "unlimited": {
        "id": "unlimited",
        "label": "Unlimited",
        "initial_sec": 0,
        "increment_sec": 0,
        "unlimited": True,
        "description": "Không giới hạn thời gian — tắt tính năng gợi ý.",
    },
}

DifficultyLiteral = Literal[
    "beginner", "casual", "club", "advanced", "master", "gm", "max"
]
TimeControlLiteral = Literal["standard", "rapid", "blitz"]
ColorChoiceLiteral = Literal["white", "black", "random"]


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=20)
    password: str = Field(..., min_length=6, max_length=72)


class UserPublic(BaseModel):
    id: str
    username: str
    elo: int
    games_played: int
    wins: int
    draws: int
    losses: int
    created_at: str


class AuthResponse(BaseModel):
    token: str
    user: UserPublic


class AIMoveRequest(BaseModel):
    moves: List[str] = Field(default_factory=list, description="Danh sách nước đi UCI từ đầu ván")
    fen: Optional[str] = Field(default=None, description="FEN xuất phát (bỏ trống nếu từ thế cờ chuẩn)")
    difficulty: DifficultyLiteral = Field(default="club", description="Cấp độ AI (beginner..gm)")


class AIMoveResponse(BaseModel):
    uci: str
    san: str
    fen: str
    difficulty: str
    elapsed_ms: float
    game_over: bool
    result: Optional[str] = None
    termination: Optional[str] = None


class HintRequest(BaseModel):
    moves: List[str] = Field(default_factory=list)
    fen: Optional[str] = None
    difficulty: DifficultyLiteral = Field(default="club", description="Cấp độ gợi ý (đồng bộ độ mạnh Máy)")
    top_k: int = Field(default=3, ge=1, le=5)
    temperature: float = Field(default=0.5, gt=0.01, le=2.0)


class StockfishMoveRequest(BaseModel):
    moves: List[str] = Field(default_factory=list)
    fen: Optional[str] = None
    elo: int = Field(default=1800, ge=1320, le=3000, description="Mức Elo Stockfish (1320..3000)")
    time_limit: float = Field(default=0.05, ge=0.01, le=1.0)


class HintItem(BaseModel):
    uci: str
    san: str
    prob: float


class HintResponse(BaseModel):
    hints: List[HintItem]
    elapsed_ms: float


class AnalyzeRequest(BaseModel):
    pgn: Optional[str] = Field(default=None, description="Chuỗi PGN hoàn chỉnh")
    moves: Optional[List[str]] = Field(default=None, description="Danh sách nước đi UCI")
    game_id: Optional[str] = Field(default=None, description="ID ván trong CSDL để lưu cache phân tích")
    depth: int = Field(default=12, ge=6, le=18)
    time_per_move: float = Field(default=0.05, ge=0.01, le=0.5)
    with_llm: bool = Field(default=True, description="Gắn gợi ý Top-3 ChessLLM tại các nước sai lầm")


class CreateRoomRequest(BaseModel):
    time_control: TimeControlLiteral = Field(default="blitz")
    creator_color: ColorChoiceLiteral = Field(default="white")
    creator_name: str = Field(default="Người chơi 1", max_length=18)


class CreateRoomResponse(BaseModel):
    room_id: str
    invite_url: str
    time_control: str
    time_control_label: str
    initial_sec: int
    creator_color: str
    player_token: str


class SaveGameRequest(BaseModel):
    mode: Literal["ai", "pvp", "sf_vs_llm"] = "ai"
    white_name: str = Field(default="Người chơi", max_length=60)
    black_name: str = Field(default="ChessLLM", max_length=60)
    difficulty: Optional[str] = None
    time_control: str = "blitz"
    result: str = "*"
    termination: str = "unknown"
    moves: List[str] = Field(default_factory=list)
    pgn: Optional[str] = None
    player_color: Optional[Literal["white", "black"]] = None


class GameSummary(BaseModel):
    id: str
    mode: str
    white_name: str
    black_name: str
    difficulty: Optional[str]
    time_control: str
    result: str
    termination: str
    plies: int
    has_analysis: bool
    white_elo_delta: Optional[int] = None
    black_elo_delta: Optional[int] = None
    created_at: str


class GameDetail(GameSummary):
    pgn: str
    moves_uci: List[str]
    analysis: Optional[Dict[str, Any]] = None
