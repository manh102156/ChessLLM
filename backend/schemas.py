from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# 3 thể thức đồng hồ đếm ngược chính thức của Web Chess Arena
TIME_CONTROLS: Dict[str, Dict[str, Any]] = {
    "standard": {
        "id": "standard",
        "label": "Standard 60p",
        "initial_sec": 3600,
        "increment_sec": 0,
        "description": "Cờ tiêu chuẩn — mỗi bên 60 phút đếm ngược.",
    },
    "rapid": {
        "id": "rapid",
        "label": "Rapid 30p",
        "initial_sec": 1800,
        "increment_sec": 0,
        "description": "Cờ nhanh — mỗi bên 30 phút đếm ngược.",
    },
    "blitz": {
        "id": "blitz",
        "label": "Blitz 10p",
        "initial_sec": 600,
        "increment_sec": 0,
        "description": "Cờ chớp — mỗi bên 10 phút đếm ngược.",
    },
}

DifficultyLiteral = Literal[
    "beginner", "casual", "club", "advanced", "master", "gm", "amateur", "max"
]
TimeControlLiteral = Literal["standard", "rapid", "blitz"]
ColorChoiceLiteral = Literal["white", "black", "random"]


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
    top_k: int = Field(default=3, ge=1, le=5)
    temperature: float = Field(default=0.35, gt=0.01, le=2.0)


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
    game_id: Optional[str] = Field(default=None, description="ID ván trong SQLite để lưu cache phân tích")
    depth: int = Field(default=12, ge=6, le=18)
    time_per_move: float = Field(default=0.05, ge=0.01, le=0.5)
    with_llm: bool = Field(default=True, description="Gắn gợi ý Top-3 ChessLLM tại các nước sai lầm")


class CreateRoomRequest(BaseModel):
    time_control: TimeControlLiteral = Field(default="blitz")
    creator_color: ColorChoiceLiteral = Field(default="white")
    creator_name: str = Field(default="Người chơi 1", max_length=40)


class CreateRoomResponse(BaseModel):
    room_id: str
    invite_url: str
    time_control: str
    time_control_label: str
    initial_sec: int
    creator_color: str
    player_token: str


class SaveGameRequest(BaseModel):
    mode: Literal["ai", "pvp"] = "ai"
    white_name: str = Field(default="Người chơi", max_length=60)
    black_name: str = Field(default="ChessLLM", max_length=60)
    difficulty: Optional[str] = None
    time_control: str = "blitz"
    result: str = "*"
    termination: str = "unknown"
    moves: List[str] = Field(default_factory=list)
    pgn: Optional[str] = None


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
    created_at: str


class GameDetail(GameSummary):
    pgn: str
    moves_uci: List[str]
    analysis: Optional[Dict[str, Any]] = None
