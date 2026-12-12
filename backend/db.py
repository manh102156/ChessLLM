import datetime
import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import chess
import chess.pgn


def build_pgn_from_uci(
    moves_uci: List[str],
    white_name: str = "White",
    black_name: str = "Black",
    result: str = "*",
    event: str = "ChessLLM Web Arena",
    time_control_sec: int = 600,
) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = event
    game.headers["Site"] = "ChessLLM Web Arena"
    game.headers["Date"] = datetime.datetime.now().strftime("%Y.%m.%d")
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = result
    game.headers["TimeControl"] = f"{time_control_sec}+0"

    board = chess.Board()
    node = game
    for uci in moves_uci:
        try:
            mv = chess.Move.from_uci(uci)
            if mv in board.legal_moves:
                board.push(mv)
                node = node.add_variation(mv)
            else:
                break
        except ValueError:
            break

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)


# Quản lý lưu trữ SQLite cho lịch sử ván đấu và cache phân tích Stockfish
class GameDB:
    def __init__(self, db_path: str = "data/chessllm_arena.db"):
        self.db_path = str(Path(db_path))
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS games (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    white_name TEXT NOT NULL,
                    black_name TEXT NOT NULL,
                    difficulty TEXT,
                    time_control TEXT NOT NULL,
                    result TEXT NOT NULL,
                    termination TEXT NOT NULL,
                    plies INTEGER NOT NULL,
                    pgn TEXT NOT NULL,
                    moves_uci TEXT NOT NULL,
                    analysis_json TEXT,
                    created_at TEXT NOT NULL
                )
                """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_games_created_at ON games(created_at DESC)"
            )
            conn.commit()

    def save_game(
        self,
        mode: str,
        white_name: str,
        black_name: str,
        difficulty: Optional[str],
        time_control: str,
        result: str,
        termination: str,
        moves_uci: List[str],
        pgn: Optional[str] = None,
        time_control_sec: int = 600,
    ) -> str:
        game_id = uuid.uuid4().hex[:10]
        created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        final_pgn = pgn or build_pgn_from_uci(
            moves_uci=moves_uci,
            white_name=white_name,
            black_name=black_name,
            result=result,
            event=f"ChessLLM Arena ({mode.upper()})",
            time_control_sec=time_control_sec,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO games (
                    id, mode, white_name, black_name, difficulty, time_control,
                    result, termination, plies, pgn, moves_uci, analysis_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    game_id,
                    mode,
                    white_name,
                    black_name,
                    difficulty,
                    time_control,
                    result,
                    termination,
                    len(moves_uci),
                    final_pgn,
                    json.dumps(moves_uci),
                    created_at,
                ),
            )
            conn.commit()
        return game_id

    def list_games(
        self, limit: int = 50, offset: int = 0, mode: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        query = (
            "SELECT id, mode, white_name, black_name, difficulty, time_control, "
            "result, termination, plies, (analysis_json IS NOT NULL) AS has_analysis, created_at "
            "FROM games "
        )
        params: list = []
        if mode in ("ai", "pvp", "sf_vs_llm"):
            query += "WHERE mode = ? "
            params.append(mode)
        query += "ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            {
                "id": r["id"],
                "mode": r["mode"],
                "white_name": r["white_name"],
                "black_name": r["black_name"],
                "difficulty": r["difficulty"],
                "time_control": r["time_control"],
                "result": r["result"],
                "termination": r["termination"],
                "plies": r["plies"],
                "has_analysis": bool(r["has_analysis"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_game(self, game_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM games WHERE id = ?", (game_id,)).fetchone()
        if r is None:
            return None
        return {
            "id": r["id"],
            "mode": r["mode"],
            "white_name": r["white_name"],
            "black_name": r["black_name"],
            "difficulty": r["difficulty"],
            "time_control": r["time_control"],
            "result": r["result"],
            "termination": r["termination"],
            "plies": r["plies"],
            "has_analysis": r["analysis_json"] is not None,
            "created_at": r["created_at"],
            "pgn": r["pgn"],
            "moves_uci": json.loads(r["moves_uci"]),
            "analysis": json.loads(r["analysis_json"]) if r["analysis_json"] else None,
        }

    def update_analysis(self, game_id: str, analysis_data: Dict[str, Any]) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE games SET analysis_json = ? WHERE id = ?",
                (json.dumps(analysis_data, ensure_ascii=False), game_id),
            )
            conn.commit()
            return cur.rowcount > 0
