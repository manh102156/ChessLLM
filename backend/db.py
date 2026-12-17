import datetime
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import chess
import chess.pgn

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover - local dev không cài psycopg vẫn chạy SQLite bình thường
    psycopg = None
    dict_row = None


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


# Quản lý lưu trữ song song: PostgreSQL (Neon Cloud khi có DATABASE_URL) và SQLite WAL (local)
class GameDB:
    def __init__(
        self,
        db_path: str = "data/chessllm_arena.db",
        database_url: Optional[str] = None,
    ):
        self.db_path = str(Path(db_path))
        raw_url = (
            database_url
            if database_url is not None
            else os.environ.get("DATABASE_URL", "")
        ).strip()
        if raw_url.startswith("postgres://"):
            raw_url = "postgresql://" + raw_url[len("postgres://") :]

        self.database_url = raw_url
        self._is_pg = bool(
            self.database_url.startswith("postgresql://") and psycopg is not None
        )
        self.backend_name = "postgresql" if self._is_pg else "sqlite"

        if not self._is_pg:
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        if self._is_pg:
            assert psycopg is not None
            conn = psycopg.connect(self.database_url, row_factory=dict_row)
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self._is_pg else query

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    username_lower TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    elo INTEGER NOT NULL DEFAULT 1200,
                    games_played INTEGER NOT NULL DEFAULT 0,
                    wins INTEGER NOT NULL DEFAULT 0,
                    draws INTEGER NOT NULL DEFAULT 0,
                    losses INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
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
                    white_user_id TEXT,
                    black_user_id TEXT,
                    white_elo_delta INTEGER,
                    black_elo_delta INTEGER,
                    created_at TEXT NOT NULL
                )
                """
            )
            # Nâng cấp an toàn cho file SQLite cũ chưa có 4 cột user_id / elo_delta
            if not self._is_pg:
                cols = {
                    r["name"]
                    for r in conn.execute("PRAGMA table_info(games)").fetchall()
                }
                migrations = [
                    ("white_user_id", "TEXT"),
                    ("black_user_id", "TEXT"),
                    ("white_elo_delta", "INTEGER"),
                    ("black_elo_delta", "INTEGER"),
                ]
                for col_name, col_type in migrations:
                    if col_name not in cols:
                        conn.execute(
                            f"ALTER TABLE games ADD COLUMN {col_name} {col_type}"
                        )

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_games_created_at ON games(created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_games_white_user ON games(white_user_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_games_black_user ON games(black_user_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_users_elo ON users(elo DESC)"
            )

    # ===== QUẢN LÝ NGƯỜI DÙNG & HỒ SƠ ELO =====

    @staticmethod
    def _row_to_user(row: Any, include_hash: bool = False) -> Dict[str, Any]:
        data = {
            "id": row["id"],
            "username": row["username"],
            "elo": int(row["elo"]),
            "games_played": int(row["games_played"]),
            "wins": int(row["wins"]),
            "draws": int(row["draws"]),
            "losses": int(row["losses"]),
            "created_at": row["created_at"],
        }
        if include_hash:
            data["password_hash"] = row["password_hash"]
        return data

    def create_user(self, username: str, password_hash: str) -> Dict[str, Any]:
        user_id = "u_" + uuid.uuid4().hex[:10]
        created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        username_lower = username.lower()
        with self._connect() as conn:
            existing = conn.execute(
                self._sql("SELECT id FROM users WHERE username_lower = ?"),
                (username_lower,),
            ).fetchone()
            if existing is not None:
                raise ValueError("Tên đăng nhập đã tồn tại.")

            conn.execute(
                self._sql(
                    """
                    INSERT INTO users (
                        id, username, username_lower, password_hash,
                        elo, games_played, wins, draws, losses, created_at
                    ) VALUES (?, ?, ?, ?, 1200, 0, 0, 0, 0, ?)
                    """
                ),
                (user_id, username, username_lower, password_hash, created_at),
            )
        return {
            "id": user_id,
            "username": username,
            "elo": 1200,
            "games_played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "created_at": created_at,
        }

    def get_user_by_username(
        self, username: str, include_hash: bool = False
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                self._sql("SELECT * FROM users WHERE username_lower = ?"),
                (username.strip().lower(),),
            ).fetchone()
        return self._row_to_user(row, include_hash=include_hash) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                self._sql("SELECT * FROM users WHERE id = ?"), (user_id,)
            ).fetchone()
        return self._row_to_user(row, include_hash=False) if row else None

    def update_user_after_game(
        self, user_id: str, elo_delta: int, outcome: str
    ) -> Optional[Dict[str, Any]]:
        win_inc = 1 if outcome == "win" else 0
        draw_inc = 1 if outcome == "draw" else 0
        loss_inc = 1 if outcome == "loss" else 0
        with self._connect() as conn:
            row = conn.execute(
                self._sql("SELECT * FROM users WHERE id = ?"), (user_id,)
            ).fetchone()
            if row is None:
                return None
            new_elo = max(400, int(row["elo"]) + int(elo_delta))
            conn.execute(
                self._sql(
                    """
                    UPDATE users
                    SET elo = ?,
                        games_played = games_played + 1,
                        wins = wins + ?,
                        draws = draws + ?,
                        losses = losses + ?
                    WHERE id = ?
                    """
                ),
                (new_elo, win_inc, draw_inc, loss_inc, user_id),
            )
            updated = conn.execute(
                self._sql("SELECT * FROM users WHERE id = ?"), (user_id,)
            ).fetchone()
        return self._row_to_user(updated, include_hash=False) if updated else None

    def list_leaderboard(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                self._sql(
                    """
                    SELECT * FROM users
                    ORDER BY elo DESC, wins DESC, created_at ASC
                    LIMIT ?
                    """
                ),
                (limit,),
            ).fetchall()
        return [self._row_to_user(r, include_hash=False) for r in rows]

    # ===== QUẢN LÝ LỊCH SỬ VÁN ĐẤU & CACHE PHÂN TÍCH =====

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
        white_user_id: Optional[str] = None,
        black_user_id: Optional[str] = None,
        white_elo_delta: Optional[int] = None,
        black_elo_delta: Optional[int] = None,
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
                self._sql(
                    """
                    INSERT INTO games (
                        id, mode, white_name, black_name, difficulty, time_control,
                        result, termination, plies, pgn, moves_uci, analysis_json,
                        white_user_id, black_user_id, white_elo_delta, black_elo_delta,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                    """
                ),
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
                    white_user_id,
                    black_user_id,
                    white_elo_delta,
                    black_elo_delta,
                    created_at,
                ),
            )
        return game_id

    def list_games(
        self,
        limit: int = 50,
        offset: int = 0,
        mode: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = (
            "SELECT id, mode, white_name, black_name, difficulty, time_control, "
            "result, termination, plies, (analysis_json IS NOT NULL) AS has_analysis, "
            "white_elo_delta, black_elo_delta, created_at "
            "FROM games "
        )
        clauses: List[str] = []
        params: List[Any] = []
        if mode in ("ai", "pvp", "sf_vs_llm"):
            clauses.append("mode = ?")
            params.append(mode)
        if user_id:
            clauses.append("(white_user_id = ? OR black_user_id = ?)")
            params.extend([user_id, user_id])
        if clauses:
            query += "WHERE " + " AND ".join(clauses) + " "
        query += "ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(self._sql(query), params).fetchall()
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
                "plies": int(r["plies"]),
                "has_analysis": bool(r["has_analysis"]),
                "white_elo_delta": r["white_elo_delta"],
                "black_elo_delta": r["black_elo_delta"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_game(self, game_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute(
                self._sql("SELECT * FROM games WHERE id = ?"), (game_id,)
            ).fetchone()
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
            "plies": int(r["plies"]),
            "has_analysis": r["analysis_json"] is not None,
            "white_elo_delta": r["white_elo_delta"],
            "black_elo_delta": r["black_elo_delta"],
            "created_at": r["created_at"],
            "pgn": r["pgn"],
            "moves_uci": json.loads(r["moves_uci"]),
            "analysis": json.loads(r["analysis_json"]) if r["analysis_json"] else None,
        }

    def update_analysis(self, game_id: str, analysis_data: Dict[str, Any]) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                self._sql("UPDATE games SET analysis_json = ? WHERE id = ?"),
                (json.dumps(analysis_data, ensure_ascii=False), game_id),
            )
            return cur.rowcount > 0

    def delete_game(self, game_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                self._sql("DELETE FROM games WHERE id = ?"), (game_id,)
            )
            return cur.rowcount > 0
