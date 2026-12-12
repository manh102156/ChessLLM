import asyncio
import io
import os
import re
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Tuple

import chess
import chess.engine
import chess.pgn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from config import Config
from ai.analyzer import PostGameAnalyzer
from ai.onnx_engine import ChessONNXEngine
from game.tactical_ai import (
    get_public_difficulty_profiles,
    is_cpp_search_available,
    resolve_difficulty,
    select_tactical_move,
)
from backend.db import GameDB
from backend.rooms import RoomManager
from backend.schemas import (
    AIMoveRequest,
    AIMoveResponse,
    AnalyzeRequest,
    CreateRoomRequest,
    CreateRoomResponse,
    GameDetail,
    GameSummary,
    HintItem,
    HintRequest,
    HintResponse,
    SaveGameRequest,
    StockfishMoveRequest,
    TIME_CONTROLS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

class AppState:
    engine: Optional[ChessONNXEngine] = None
    db: Optional[GameDB] = None
    rooms: Optional[RoomManager] = None
    analyze_sem: Optional[asyncio.Semaphore] = None
    stockfish_path: Optional[str] = None

STATE = AppState()

def _detect_stockfish() -> Optional[str]:
    sf = getattr(Config, "STOCKFISH_PATH", "")
    if sf and os.path.exists(sf):
        return sf
    return shutil.which("stockfish")

def _rebuild_board(moves: List[str], fen: Optional[str] = None) -> chess.Board:
    try:
        board = chess.Board(fen) if fen else chess.Board()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"FEN không hợp lệ: {exc}")

    for idx, uci in enumerate(moves):
        try:
            mv = chess.Move.from_uci(uci.strip().lower())
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Nước đi thứ {idx + 1} sai định dạng UCI: '{uci}'")
        if mv not in board.legal_moves:
            raise HTTPException(status_code=400, detail=f"Nước đi thứ {idx + 1} bất hợp lệ: '{uci}'")
        board.push(mv)
    return board

def _game_over_info(board: chess.Board):
    if board.is_checkmate():
        winner = "0-1" if board.turn == chess.WHITE else "1-0"
        return True, winner, "checkmate"
    if board.is_stalemate():
        return True, "1/2-1/2", "stalemate"
    if board.is_insufficient_material():
        return True, "1/2-1/2", "insufficient_material"
    if board.can_claim_threefold_repetition():
        return True, "1/2-1/2", "threefold_repetition"
    if board.can_claim_fifty_moves():
        return True, "1/2-1/2", "fifty_move_rule"
    return False, None, None

_UCI_TOKEN_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.IGNORECASE)

def _extract_moves_from_pgn_text(raw_pgn: str) -> Tuple[List[str], dict]:
    cleaned = raw_pgn.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        raise ValueError("Biên bản ván cờ đang trống.")

    # 1) Ưu tiên parser PGN chuẩn của python-chess (hỗ trợ Lichess, Chess.com, comment, biến thể)
    game = chess.pgn.read_game(io.StringIO(cleaned))
    if game is not None:
        uci_moves = [m.uci() for m in game.mainline_moves()]
        if uci_moves:
            return uci_moves, dict(game.headers)

    # 2) Fallback cho danh sách nước đi UCI hoặc SAN thuần không có header
    no_comments = re.sub(r"\{[^}]*\}", " ", cleaned)
    no_headers = "\n".join(
        line for line in no_comments.splitlines() if not line.strip().startswith("[")
    )
    tokens = [
        t for t in re.split(r"\s+", no_headers.strip())
        if t and not re.match(r"^\d+\.+$", t) and t not in ("1-0", "0-1", "1/2-1/2", "*")
    ]
    if not tokens:
        raise ValueError("Không tìm thấy nước đi hợp lệ trong biên bản .pgn.")

    board = chess.Board()
    parsed_uci: List[str] = []
    for tok in tokens:
        tok_clean = re.sub(r"^\d+\.+", "", tok).rstrip("!?")
        if not tok_clean:
            continue
        if _UCI_TOKEN_RE.match(tok_clean):
            mv = chess.Move.from_uci(tok_clean.lower())
            if mv not in board.legal_moves:
                raise ValueError(f"Nước đi UCI không hợp lệ: '{tok_clean}'.")
        else:
            try:
                mv = board.parse_san(tok_clean)
            except ValueError:
                raise ValueError(f"Không nhận diện được nước đi '{tok_clean}' trong biên bản.")
        board.push(mv)
        parsed_uci.append(mv.uci())

    if not parsed_uci:
        raise ValueError("Không trích xuất được nước đi hợp lệ từ biên bản.")
    return parsed_uci, {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE.db = GameDB(db_path=str(PROJECT_ROOT / "data" / "chessllm_arena.db"))
    STATE.rooms = RoomManager(db=STATE.db)
    STATE.analyze_sem = asyncio.Semaphore(2)
    STATE.stockfish_path = _detect_stockfish()

    try:
        STATE.engine = ChessONNXEngine()
    except Exception as exc:
        print(f"[WARN] Không thể nạp ChessONNXEngine khi khởi động: {exc}")
        STATE.engine = None

    print(
        f"[Startup] ONNX={'OK' if STATE.engine else 'MISSING'} | "
        f"C++ Search={'ACTIVE' if is_cpp_search_available() else 'FALLBACK'} | "
        f"Stockfish={'OK' if STATE.stockfish_path else 'MISSING'}"
    )
    yield

app = FastAPI(
    title="ChessLLM Web Arena API",
    version="3.0.0",
    description="Backend FastAPI cho Web Chess Arena (ChessGPT ONNX + C++17 Search Core + PvP WebSocket + Stockfish Analyzer)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "onnx_loaded": STATE.engine is not None,
        "cpp_search_active": is_cpp_search_available(),
        "stockfish_available": STATE.stockfish_path is not None,
        "active_pvp_rooms": STATE.rooms.active_count() if STATE.rooms else 0,
    }

@app.get("/api/meta")
async def get_arena_metadata():
    return {
        "difficulties": [
            {**d, "label": "Expert"} if (d.get("id") == "advanced" or d.get("label") == "Advanced") else d
            for d in get_public_difficulty_profiles()
        ],
        "time_controls": [
            TIME_CONTROLS["standard"],
            TIME_CONTROLS["rapid"],
            TIME_CONTROLS["blitz"],
        ],
        "ai_time_controls": [
            TIME_CONTROLS["standard"],
            TIME_CONTROLS["rapid"],
            TIME_CONTROLS["blitz"],
            TIME_CONTROLS["unlimited"],
        ],
    }

@app.post("/api/ai-move", response_model=AIMoveResponse)
async def api_ai_move(req: AIMoveRequest):
    if STATE.engine is None:
        raise HTTPException(status_code=503, detail="Mô hình ONNX chưa sẵn sàng trên server.")

    board = _rebuild_board(req.moves, req.fen)
    resolved_diff = resolve_difficulty(req.difficulty)
    over, res, term = _game_over_info(board)
    if over:
        return AIMoveResponse(
            uci="",
            san="",
            fen=board.fen(),
            difficulty=resolved_diff,
            elapsed_ms=0.0,
            game_over=True,
            result=res,
            termination=term,
        )
    t0 = time.perf_counter()
    move = await asyncio.to_thread(select_tactical_move, board, STATE.engine, resolved_diff)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if move is None or move not in board.legal_moves:
        raise HTTPException(status_code=500, detail="AI không tìm được nước đi hợp lệ.")

    san = board.san(move)
    board.push(move)
    game_over, result, termination = _game_over_info(board)

    return AIMoveResponse(
        uci=move.uci(),
        san=san,
        fen=board.fen(),
        difficulty=resolved_diff,
        elapsed_ms=elapsed_ms,
        game_over=game_over,
        result=result,
        termination=termination,
    )

@app.post("/api/hint", response_model=HintResponse)
async def api_hint(req: HintRequest):
    if STATE.engine is None:
        raise HTTPException(status_code=503, detail="Mô hình ONNX chưa sẵn sàng trên server.")

    board = _rebuild_board(req.moves, req.fen)
    if board.is_game_over():
        return HintResponse(hints=[], elapsed_ms=0.0)

    resolved_diff = resolve_difficulty(req.difficulty)
    t0 = time.perf_counter()

    def _compute_tactical_hints():
        best_move = select_tactical_move(board, STATE.engine, resolved_diff)
        raw_hints = STATE.engine.get_top_legal_moves(
            board, top_k=max(req.top_k + 1, 4), temperature=req.temperature
        )
        if best_move is not None and (not raw_hints or raw_hints[0][0] != best_move.uci()):
            best_uci = best_move.uci()
            others = [(u, s, p) for u, s, p in raw_hints if u != best_uci][: req.top_k - 1]
            p1 = min(0.92, (raw_hints[0][2] if raw_hints else 0.5) + 0.18)
            scale = (1.0 - p1) / (sum(p for _, _, p in others) or 1.0)
            merged = [(best_uci, board.san(best_move), p1)] + [
                (u, s, p * scale) for u, s, p in others
            ]
            return merged[: req.top_k]
        return raw_hints[: req.top_k]

    merged = await asyncio.to_thread(_compute_tactical_hints)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    hints = [
        HintItem(uci=u, san=s, prob=round(p * 100.0, 1))
        for u, s, p in merged
    ]
    return HintResponse(hints=hints, elapsed_ms=elapsed_ms)

@app.post("/api/stockfish-move", response_model=AIMoveResponse)
async def api_stockfish_move(req: StockfishMoveRequest):
    if not STATE.stockfish_path:
        raise HTTPException(status_code=503, detail="Không tìm thấy Stockfish trên server.")

    board = _rebuild_board(req.moves, req.fen)
    over, res, term = _game_over_info(board)
    if over:
        return AIMoveResponse(
            uci="",
            san="",
            fen=board.fen(),
            difficulty=f"stockfish_{req.elo}",
            elapsed_ms=0.0,
            game_over=True,
            result=res,
            termination=term,
        )

    def _run_sf():
        sf = chess.engine.SimpleEngine.popen_uci(STATE.stockfish_path)
        try:
            sf.configure({"UCI_LimitStrength": True, "UCI_Elo": int(req.elo)})
            res_play = sf.play(board, chess.engine.Limit(time=float(req.time_limit)))
            return res_play.move
        finally:
            sf.quit()

    t0 = time.perf_counter()
    move = await asyncio.to_thread(_run_sf)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if move is None or move not in board.legal_moves:
        raise HTTPException(status_code=500, detail="Stockfish không tìm được nước đi hợp lệ.")

    san = board.san(move)
    board.push(move)
    game_over, result, termination = _game_over_info(board)

    return AIMoveResponse(
        uci=move.uci(),
        san=san,
        fen=board.fen(),
        difficulty=f"stockfish_{req.elo}",
        elapsed_ms=elapsed_ms,
        game_over=game_over,
        result=result,
        termination=termination,
    )

@app.post("/api/analyze")
async def api_analyze(req: AnalyzeRequest):
    if not STATE.stockfish_path:
        raise HTTPException(status_code=503, detail="Không tìm thấy Stockfish trên server để phân tích.")

    if not req.pgn and not req.moves:
        raise HTTPException(status_code=400, detail="Cần cung cấp chuỗi 'pgn' hoặc danh sách 'moves'.")

    # Nếu đã có cache trong SQLite theo game_id thì trả về ngay
    if req.game_id and STATE.db:
        existing = await asyncio.to_thread(STATE.db.get_game, req.game_id)
        if existing and existing.get("analysis"):
            return {"cached": True, "game_id": req.game_id, **existing["analysis"]}

    def _run_analysis():
        analyzer = PostGameAnalyzer(
            stockfish_path=STATE.stockfish_path,
            llm_engine=STATE.engine if req.with_llm else None,
            depth=req.depth,
            time_per_move=req.time_per_move,
        )
        if req.pgn:
            uci_moves, headers = _extract_moves_from_pgn_text(req.pgn)
            report = analyzer.analyze_uci_moves(uci_moves)
            report["headers"] = headers
            return report
        return analyzer.analyze_uci_moves(req.moves or [])

    assert STATE.analyze_sem is not None
    async with STATE.analyze_sem:
        try:
            report = await asyncio.to_thread(_run_analysis)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    if req.game_id and STATE.db:
        await asyncio.to_thread(STATE.db.update_analysis, req.game_id, report)

    return {"cached": False, "game_id": req.game_id, **report}

@app.post("/api/rooms", response_model=CreateRoomResponse)
async def api_create_room(req: CreateRoomRequest):
    assert STATE.rooms is not None
    room = STATE.rooms.create_room(
        time_control=req.time_control,
        creator_color=req.creator_color,
        creator_name=req.creator_name,
    )
    tc_meta = TIME_CONTROLS[room.time_control]
    return CreateRoomResponse(
        room_id=room.room_id,
        invite_url=f"/room/{room.room_id}",
        time_control=room.time_control,
        time_control_label=tc_meta["label"],
        initial_sec=tc_meta["initial_sec"],
        creator_color=room.creator_color,
        player_token=room.creator_token,
    )

@app.get("/api/rooms/{room_id}")
async def api_get_room_info(room_id: str):
    assert STATE.rooms is not None
    room = STATE.rooms.get_room(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy phòng '{room_id}'.")
    return room.snapshot()

@app.websocket("/ws/room/{room_id}")
async def ws_pvp_room(
    websocket: WebSocket,
    room_id: str,
    token: Optional[str] = Query(default=None),
    name: Optional[str] = Query(default=None),
):
    assert STATE.rooms is not None
    room = STATE.rooms.get_room(room_id)
    if room is None:
        await websocket.close(code=4004, reason="Room not found")
        return

    await websocket.accept()
    join_info = await room.join(websocket, token=token, name=name)
    role = join_info["role"]

    try:
        while True:
            payload = await websocket.receive_json()
            await room.handle_message(websocket, role, payload)
    except WebSocketDisconnect:
        await room.handle_disconnect(websocket, role)
    except Exception:
        await room.handle_disconnect(websocket, role)

@app.get("/api/games", response_model=List[GameSummary])
async def api_list_games(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    mode: Optional[str] = Query(default=None),
):
    assert STATE.db is not None
    return await asyncio.to_thread(STATE.db.list_games, limit, offset, mode)

@app.get("/api/games/{game_id}", response_model=GameDetail)
async def api_get_game(game_id: str):
    assert STATE.db is not None
    game = await asyncio.to_thread(STATE.db.get_game, game_id)
    if game is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ván đấu '{game_id}'.")
    return game

@app.post("/api/games")
async def api_save_game(req: SaveGameRequest):
    assert STATE.db is not None
    tc_sec = TIME_CONTROLS.get(req.time_control, TIME_CONTROLS["blitz"])["initial_sec"]
    game_id = await asyncio.to_thread(
        STATE.db.save_game,
        req.mode,
        req.white_name,
        req.black_name,
        req.difficulty,
        req.time_control,
        req.result,
        req.termination,
        req.moves,
        req.pgn,
        tc_sec,
    )
    return {"id": game_id, "status": "saved"}

@app.delete("/api/games/{game_id}")
async def api_delete_game(game_id: str):
    assert STATE.db is not None

    def _delete():
        if hasattr(STATE.db, "delete_game"):
            return STATE.db.delete_game(game_id)
        import sqlite3
        db_path = getattr(STATE.db, "db_path", None)
        if not db_path:
            return False
        with sqlite3.connect(str(db_path)) as conn:
            cur = conn.execute("DELETE FROM games WHERE id = ?", (game_id,))
            conn.commit()
            return cur.rowcount > 0

    deleted = await asyncio.to_thread(_delete)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ván đấu '{game_id}'.")
    return {"id": game_id, "status": "deleted"}

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)

@app.get("/")
@app.get("/room/{room_id}")
async def serve_spa(room_id: Optional[str] = None):
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse(
        {
            "message": "ChessLLM Web Arena Backend (Phase 3) đang hoạt động.",
            "docs": "/docs",
            "health": "/api/health",
            "meta": "/api/meta",
        }
    )
