import asyncio
import secrets
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import chess
from fastapi import WebSocket

from backend.auth import calculate_elo_delta
from backend.db import GameDB
from backend.schemas import TIME_CONTROLS

_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
RECONNECT_GRACE_SEC = 30

def _gen_room_code(length: int = 6) -> str:
    return "".join(secrets.choice(_CODE_ALPHABET) for _ in range(length))

def _gen_token() -> str:
    return secrets.token_urlsafe(12)

@dataclass
class PlayerSlot:
    color: str  # "white" | "black"
    token: str = ""
    name: str = ""
    user_id: Optional[str] = None
    ws: Optional[WebSocket] = None
    connected: bool = False
    ready: bool = False
    disconnect_task: Optional[asyncio.Task] = None

class PvPRoom:
    def __init__(
        self,
        room_id: str,
        time_control: str,
        creator_color: str,
        creator_name: str,
        db: GameDB,
    ):
        self.room_id = room_id
        self.time_control = time_control if time_control in TIME_CONTROLS else "blitz"
        tc_meta = TIME_CONTROLS[self.time_control]
        self.initial_sec = int(tc_meta["initial_sec"])
        self.increment_sec = int(tc_meta["increment_sec"])
        self.db = db

        self.board = chess.Board()
        self.moves_uci: List[str] = []
        self.moves_san: List[str] = []

        self.status = "waiting"  # waiting | ready_check | active | finished
        self.result: Optional[str] = None
        self.termination: Optional[str] = None
        self.saved_game_id: Optional[str] = None
        self.draw_offer_from: Optional[str] = None  # "white" | "black"

        self.clocks: Dict[str, float] = {
            "white": float(self.initial_sec),
            "black": float(self.initial_sec),
        }
        self.last_turn_ts: Optional[float] = None
        self.clock_task: Optional[asyncio.Task] = None

        self.players: Dict[str, PlayerSlot] = {
            "white": PlayerSlot(color="white"),
            "black": PlayerSlot(color="black"),
        }
        self.spectators: Set[WebSocket] = set()
        self.lock = asyncio.Lock()

        # Gán ghế cho người tạo phòng
        chosen = creator_color
        if chosen == "random":
            chosen = secrets.choice(["white", "black"])
        creator_token = _gen_token()
        self.players[chosen].token = creator_token
        self.players[chosen].name = creator_name or "Người chơi 1"
        self.creator_color = chosen
        self.creator_token = creator_token

    def _current_clocks(self) -> Dict[str, float]:
        w = self.clocks["white"]
        b = self.clocks["black"]
        if self.status == "active" and self.last_turn_ts is not None:
            elapsed = max(0.0, time.monotonic() - self.last_turn_ts)
            if self.board.turn == chess.WHITE:
                w = max(0.0, w - elapsed)
            else:
                b = max(0.0, b - elapsed)
        return {"white": round(w, 1), "black": round(b, 1)}

    def _sync_active_clock(self) -> Optional[str]:
        if self.status != "active" or self.last_turn_ts is None:
            return None
        now = time.monotonic()
        elapsed = max(0.0, now - self.last_turn_ts)
        turn_key = "white" if self.board.turn == chess.WHITE else "black"
        self.clocks[turn_key] = max(0.0, self.clocks[turn_key] - elapsed)
        self.last_turn_ts = now
        if self.clocks[turn_key] <= 0.0:
            return turn_key
        return None

    def snapshot(self) -> dict:
        return {
            "type": "state",
            "room_id": self.room_id,
            "status": self.status,
            "time_control": self.time_control,
            "time_control_label": TIME_CONTROLS[self.time_control]["label"],
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "moves_uci": self.moves_uci,
            "moves_san": self.moves_san,
            "clocks": self._current_clocks(),
            "players": {
                "white": {
                    "name": self.players["white"].name or "Đang chờ...",
                    "joined": bool(self.players["white"].token),
                    "connected": self.players["white"].connected,
                    "ready": self.players["white"].ready,
                },
                "black": {
                    "name": self.players["black"].name or "Đang chờ...",
                    "joined": bool(self.players["black"].token),
                    "connected": self.players["black"].connected,
                    "ready": self.players["black"].ready,
                },
            },
            "draw_offer_from": self.draw_offer_from,
            "result": self.result,
            "termination": self.termination,
            "saved_game_id": self.saved_game_id,
        }

    def _all_sockets(self) -> List[WebSocket]:
        socks = []
        for slot in self.players.values():
            if slot.ws is not None and slot.connected:
                socks.append(slot.ws)
        socks.extend(list(self.spectators))
        return socks

    async def broadcast(self, payload: dict):
        dead = []
        for ws in self._all_sockets():
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.spectators.discard(ws)

    def _start_clock_loop(self):
        if self.clock_task is None or self.clock_task.done():
            self.clock_task = asyncio.create_task(self._clock_loop())

    async def _clock_loop(self):
        try:
            while self.status == "active":
                await asyncio.sleep(1.0)
                async with self.lock:
                    if self.status != "active":
                        break
                    flagged = self._sync_active_clock()
                    if flagged is not None:
                        res = "0-1" if flagged == "white" else "1-0"
                        await self._finish_game_locked(res, "timeout")
                        break
                    await self.broadcast(
                        {
                            "type": "clock",
                            "clocks": self._current_clocks(),
                            "turn": "white" if self.board.turn == chess.WHITE else "black",
                        }
                    )
        except asyncio.CancelledError:
            return

    async def _finish_game_locked(self, result: str, termination: str):
        if self.status == "finished":
            return
        self.status = "finished"
        self.result = result
        self.termination = termination
        self.draw_offer_from = None
        if self.clock_task and not self.clock_task.done():
            self.clock_task.cancel()
        for slot in self.players.values():
            if slot.disconnect_task and not slot.disconnect_task.done():
                slot.disconnect_task.cancel()

        # Lưu tự động ván PvP vào CSDL và cập nhật Elo nếu người chơi có đăng nhập
        white_uid = self.players["white"].user_id
        black_uid = self.players["black"].user_id
        elo_deltas: Dict[str, Optional[int]] = {"white": None, "black": None}
        if self.moves_uci and self.saved_game_id is None:
            def _persist_pvp():
                w_delta: Optional[int] = None
                b_delta: Optional[int] = None
                if result in ("1-0", "0-1", "1/2-1/2") and (white_uid or black_uid):
                    w_user = self.db.get_user_by_id(white_uid) if white_uid else None
                    b_user = self.db.get_user_by_id(black_uid) if black_uid else None
                    w_elo = w_user["elo"] if w_user else 1200
                    b_elo = b_user["elo"] if b_user else 1200
                    w_score = 1.0 if result == "1-0" else (0.5 if result == "1/2-1/2" else 0.0)
                    b_score = 1.0 - w_score
                    if w_user and (not b_user or w_user["id"] != b_user["id"]):
                        w_delta = calculate_elo_delta(w_elo, b_elo, w_score)
                        w_out = "win" if w_score == 1.0 else ("draw" if w_score == 0.5 else "loss")
                        self.db.update_user_after_game(w_user["id"], w_delta, w_out)
                    if b_user and (not w_user or w_user["id"] != b_user["id"]):
                        b_delta = calculate_elo_delta(b_elo, w_elo, b_score)
                        b_out = "win" if b_score == 1.0 else ("draw" if b_score == 0.5 else "loss")
                        self.db.update_user_after_game(b_user["id"], b_delta, b_out)
                gid = self.db.save_game(
                    mode="pvp",
                    white_name=self.players["white"].name or "Trắng",
                    black_name=self.players["black"].name or "Đen",
                    difficulty=None,
                    time_control=self.time_control,
                    result=result,
                    termination=termination,
                    moves_uci=list(self.moves_uci),
                    pgn=None,
                    time_control_sec=self.initial_sec,
                    white_user_id=white_uid,
                    black_user_id=black_uid,
                    white_elo_delta=w_delta,
                    black_elo_delta=b_delta,
                )
                return gid, w_delta, b_delta

            self.saved_game_id, elo_deltas["white"], elo_deltas["black"] = (
                await asyncio.to_thread(_persist_pvp)
            )

        await self.broadcast(
            {
                "type": "game_over",
                "result": self.result,
                "termination": self.termination,
                "saved_game_id": self.saved_game_id,
                "elo_deltas": elo_deltas,
                "state": self.snapshot(),
            }
        )

    async def join(
        self,
        ws: WebSocket,
        token: Optional[str] = None,
        name: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> dict:
        async with self.lock:
            role = "spectator"
            assigned_token = ""
            if token:
                for color, slot in self.players.items():
                    if slot.token == token:
                        role = color
                        assigned_token = token
                        slot.ws = ws
                        slot.connected = True
                        if user_id:
                            slot.user_id = user_id
                        if slot.disconnect_task and not slot.disconnect_task.done():
                            slot.disconnect_task.cancel()
                            slot.disconnect_task = None
                            await self.broadcast(
                                {"type": "opponent_reconnected", "color": color}
                            )
                        break
            if role == "spectator":
                for color in ("white", "black"):
                    slot = self.players[color]
                    if not slot.token:
                        role = color
                        assigned_token = _gen_token()
                        slot.token = assigned_token
                        slot.name = (name or "").strip()[:18] or (
                            "Người chơi 2" if color == "black" else "Người chơi 1"
                        )
                        slot.ws = ws
                        slot.connected = True
                        if user_id:
                            slot.user_id = user_id
                        break

            if role == "spectator":
                self.spectators.add(ws)

            # Chuyển sang xác nhận sẵn sàng khi cả 2 ghế đã có người
            if (
                self.status == "waiting"
                and self.players["white"].token
                and self.players["black"].token
            ):
                self.status = "ready_check"
                self.players["white"].ready = False
                self.players["black"].ready = False

            welcome = {
                "type": "joined",
                "role": role,
                "player_token": assigned_token,
                "state": self.snapshot(),
            }
            await ws.send_json(welcome)
            await self.broadcast(self.snapshot())
            return {"role": role, "token": assigned_token}

    async def handle_disconnect(self, ws: WebSocket, role: str):
        async with self.lock:
            if role == "spectator":
                self.spectators.discard(ws)
                return
            slot = self.players.get(role)
            if not slot or slot.ws is not ws:
                return
            slot.connected = False
            slot.ws = None

            if self.status == "ready_check":
                slot.ready = False
                await self.broadcast(self.snapshot())
                return

            if self.status == "active":
                await self.broadcast(
                    {
                        "type": "opponent_disconnected",
                        "color": role,
                        "grace_sec": RECONNECT_GRACE_SEC,
                    }
                )
                slot.disconnect_task = asyncio.create_task(
                    self._disconnect_timeout(role)
                )

    async def _disconnect_timeout(self, color: str):
        try:
            await asyncio.sleep(RECONNECT_GRACE_SEC)
            async with self.lock:
                slot = self.players[color]
                if not slot.connected and self.status == "active":
                    res = "0-1" if color == "white" else "1-0"
                    await self._finish_game_locked(res, "abandonment")
        except asyncio.CancelledError:
            return

    async def handle_message(self, ws: WebSocket, role: str, data: dict):
        msg_type = data.get("type", "")
        if msg_type == "ping":
            await ws.send_json({"type": "pong", "clocks": self._current_clocks()})
            return

        if role not in ("white", "black"):
            await ws.send_json({"type": "error", "message": "Khán giả không thể đi quân."})
            return

        async with self.lock:
            if self.status == "ready_check":
                if msg_type == "ready":
                    self.players[role].ready = True
                    if self.players["white"].ready and self.players["black"].ready:
                        self.status = "active"
                        self.last_turn_ts = time.monotonic()
                        self._start_clock_loop()
                        await self.broadcast(
                            {"type": "match_started", "state": self.snapshot()}
                        )
                    else:
                        await self.broadcast(self.snapshot())
                    return
                if msg_type == "cancel_ready":
                    leaving = self.players[role]
                    leaving.token = ""
                    leaving.name = ""
                    leaving.ws = None
                    leaving.connected = False
                    leaving.ready = False
                    other_color = "black" if role == "white" else "white"
                    self.players[other_color].ready = False
                    self.status = "waiting"
                    await self.broadcast(
                        {
                            "type": "ready_cancelled",
                            "by": role,
                            "state": self.snapshot(),
                        }
                    )
                    return
                await ws.send_json(
                    {"type": "error", "message": "Ván đấu đang chờ cả hai người chơi xác nhận Sẵn sàng."}
                )
                return

            if self.status != "active":
                await ws.send_json({"type": "error", "message": "Ván đấu chưa bắt đầu hoặc đã kết thúc."})
                return

            if msg_type == "move":
                expected_turn = "white" if self.board.turn == chess.WHITE else "black"
                if role != expected_turn:
                    await ws.send_json({"type": "error", "message": "Chưa đến lượt của bạn."})
                    return

                flagged = self._sync_active_clock()
                if flagged is not None:
                    res = "0-1" if flagged == "white" else "1-0"
                    await self._finish_game_locked(res, "timeout")
                    return

                uci = str(data.get("uci", "")).strip().lower()
                try:
                    mv = chess.Move.from_uci(uci)
                except ValueError:
                    await ws.send_json({"type": "error", "message": f"Nước đi sai định dạng: {uci}"})
                    return

                if mv not in self.board.legal_moves:
                    await ws.send_json({"type": "error", "message": f"Nước đi bất hợp lệ: {uci}"})
                    return

                san = self.board.san(mv)
                self.board.push(mv)
                self.moves_uci.append(uci)
                self.moves_san.append(san)
                self.clocks[role] += float(self.increment_sec)
                self.last_turn_ts = time.monotonic()
                self.draw_offer_from = None

                await self.broadcast(
                    {
                        "type": "move_applied",
                        "uci": uci,
                        "san": san,
                        "by": role,
                        "state": self.snapshot(),
                    }
                )

                if self.board.is_checkmate():
                    res = "1-0" if role == "white" else "0-1"
                    await self._finish_game_locked(res, "checkmate")
                elif self.board.is_stalemate():
                    await self._finish_game_locked("1/2-1/2", "stalemate")
                elif self.board.is_insufficient_material():
                    await self._finish_game_locked("1/2-1/2", "insufficient_material")
                elif self.board.can_claim_threefold_repetition():
                    await self._finish_game_locked("1/2-1/2", "threefold_repetition")
                elif self.board.can_claim_fifty_moves():
                    await self._finish_game_locked("1/2-1/2", "fifty_move_rule")

            elif msg_type == "resign":
                res = "0-1" if role == "white" else "1-0"
                await self._finish_game_locked(res, "resign")

            elif msg_type == "offer_draw":
                self.draw_offer_from = role
                await self.broadcast({"type": "draw_offered", "from": role})

            elif msg_type == "accept_draw":
                if self.draw_offer_from and self.draw_offer_from != role:
                    await self._finish_game_locked("1/2-1/2", "draw_agreement")

            elif msg_type == "decline_draw":
                if self.draw_offer_from and self.draw_offer_from != role:
                    self.draw_offer_from = None
                    await self.broadcast({"type": "draw_declined", "by": role})

class RoomManager:
    def __init__(self, db: GameDB):
        self.db = db
        self.rooms: Dict[str, PvPRoom] = {}

    def create_room(
        self, time_control: str, creator_color: str, creator_name: str
    ) -> PvPRoom:
        for _ in range(20):
            code = _gen_room_code(6)
            if code not in self.rooms:
                room = PvPRoom(
                    room_id=code,
                    time_control=time_control,
                    creator_color=creator_color,
                    creator_name=creator_name,
                    db=self.db,
                )
                self.rooms[code] = room
                return room
        raise RuntimeError("Không thể sinh mã phòng duy nhất.")

    def get_room(self, room_id: str) -> Optional[PvPRoom]:
        return self.rooms.get((room_id or "").strip().upper())

    def active_count(self) -> int:
        return sum(1 for r in self.rooms.values() if r.status in ("waiting", "ready_check", "active"))
