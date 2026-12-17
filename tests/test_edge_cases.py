import sys
import time
from pathlib import Path

import chess
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from backend.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# Kiểm tra các nước đi biên hợp lệ: nhập thành ngắn/dài, bắt tốt qua đường và phong cấp 4 quân
def test_chess_edge_moves_api(client):
    # Nhập thành ngắn Trắng (O-O: e1g1)
    castling_fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
    r1 = client.post(
        "/api/ai-move",
        json={"fen": castling_fen, "moves": ["e1g1"], "difficulty": "club"},
    )
    assert r1.status_code == 200, r1.text
    assert r1.json()["uci"]

    # Bắt tốt qua đường (En Passant: e5d6)
    ep_fen = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"
    r2 = client.post(
        "/api/ai-move", json={"fen": ep_fen, "moves": ["e5d6"], "difficulty": "club"}
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["uci"]

    # Phong cấp đủ 4 quân: Hậu (q), Xe (r), Tượng (b), Mã (n)
    promo_fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    for piece in ("q", "r", "b", "n"):
        rp = client.post(
            "/api/ai-move",
            json={
                "fen": promo_fen,
                "moves": [f"a7a8{piece}"],
                "difficulty": "beginner",
            },
        )
        assert rp.status_code == 200, f"Lỗi phong cấp {piece}: {rp.text}"
        board_after = chess.Board(rp.json()["fen"])
        assert board_after.is_valid()


# Kiểm tra trạng thái hòa lặp lại thế cờ 3 lần và luật 50 nước trả về 200 OK (không lỗi 400)
def test_draw_rules_threefold_and_fifty_moves(client):
    rep_moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
    r_rep = client.post("/api/ai-move", json={"moves": rep_moves, "difficulty": "club"})
    assert r_rep.status_code == 200, r_rep.text
    data_rep = r_rep.json()
    assert data_rep["game_over"] is True
    assert data_rep["result"] == "1/2-1/2"
    assert data_rep["termination"] == "threefold_repetition"

    fifty_fen = "8/8/4k3/8/8/4K3/8/7R w - - 100 60"
    r_50 = client.post(
        "/api/ai-move", json={"fen": fifty_fen, "moves": [], "difficulty": "club"}
    )
    assert r_50.status_code == 200, r_50.text
    data_50 = r_50.json()
    assert data_50["game_over"] is True
    assert data_50["result"] == "1/2-1/2"
    assert data_50["termination"] == "fifty_move_rule"


# Kiểm tra độ trễ AI (< 500ms/nước sau warm-up) và tốc độ phân tích ván 40 nước (< 5 giây)
def test_performance_latency(client):
    opening = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]
    # Warm-up 1 nước
    client.post("/api/ai-move", json={"moves": opening, "difficulty": "club"})

    for diff in ("beginner", "casual", "club", "advanced", "master"):
        r = client.post("/api/ai-move", json={"moves": opening, "difficulty": diff})
        assert r.status_code == 200, r.text
        assert (
            r.json()["elapsed_ms"] < 500.0
        ), f"{diff} quá chậm: {r.json()['elapsed_ms']} ms"

    health = client.get("/api/health").json()
    if health["stockfish_available"]:
        sample_40_plies = [
            "e2e4",
            "e7e5",
            "g1f3",
            "b8c6",
            "f1b5",
            "a7a6",
            "b5a4",
            "g8f6",
            "e1g1",
            "f8e7",
            "f1e1",
            "b7b5",
            "a4b3",
            "d7d6",
            "c2c3",
            "e8g8",
            "h2h3",
            "c6b8",
            "d2d4",
            "b8d7",
            "b1d2",
            "c8b7",
            "b3c2",
            "f8e8",
            "d2f1",
            "e7f8",
            "f1g3",
            "g7g6",
            "a2a4",
            "c7c5",
            "d4d5",
            "c5c4",
            "c1g5",
            "h7h6",
            "g5e3",
            "d7c5",
            "d1d2",
            "g8h7",
            "f3h2",
            "d8c7",
        ]
        t0 = time.perf_counter()
        ra = client.post(
            "/api/analyze",
            json={
                "moves": sample_40_plies,
                "depth": 8,
                "time_per_move": 0.03,
                "with_llm": False,
            },
        )
        elapsed = time.perf_counter() - t0
        assert ra.status_code == 200, ra.text
        assert ra.json()["total_plies"] == 40
        assert elapsed < 5.0, f"Phân tích 40 nước mất {elapsed:.2f}s (> 5s)"


def _recv_until(ws, expected_type: str, cond=None, max_msgs: int = 12) -> dict:
    for _ in range(max_msgs):
        msg = ws.receive_json()
        if msg.get("type") == expected_type and (cond is None or cond(msg)):
            return msg
    raise AssertionError(
        f"Không nhận được thông điệp '{expected_type}' sau {max_msgs} lần đọc"
    )


# Kiểm tra vòng đời PvP WebSocket: ready_check, bắt đầu và reconnect giữ nguyên trạng thái
def test_pvp_ready_check_and_reconnect(client):
    rc = client.post(
        "/api/rooms",
        json={
            "time_control": "blitz",
            "creator_color": "white",
            "creator_name": "Host",
        },
    )
    assert rc.status_code == 200
    room_id = rc.json()["room_id"]
    w_token = rc.json()["player_token"]

    with client.websocket_connect(f"/ws/room/{room_id}?token={w_token}") as ws_w:
        assert _recv_until(ws_w, "joined")["role"] == "white"
        assert _recv_until(ws_w, "state")["status"] == "waiting"

        with client.websocket_connect(f"/ws/room/{room_id}?name=Guest") as ws_b:
            b_join = _recv_until(ws_b, "joined")
            assert b_join["role"] == "black"
            b_token = b_join["player_token"]
            assert (
                _recv_until(ws_b, "state", lambda m: m.get("status") == "ready_check")[
                    "status"
                ]
                == "ready_check"
            )
            assert (
                _recv_until(ws_w, "state", lambda m: m.get("status") == "ready_check")[
                    "status"
                ]
                == "ready_check"
            )

            ws_w.send_json({"type": "ready"})
            _recv_until(ws_w, "state")
            _recv_until(ws_b, "state")

            ws_b.send_json({"type": "ready"})
            assert _recv_until(ws_w, "match_started")["type"] == "match_started"
            assert _recv_until(ws_b, "match_started")["type"] == "match_started"

            ws_w.send_json({"type": "move", "uci": "e2e4"})
            assert _recv_until(ws_w, "move_applied")["san"] == "e4"
            assert _recv_until(ws_b, "move_applied")["san"] == "e4"

        # Ngắt kết nối Đen rồi kết nối lại bằng token cũ -> giữ nguyên nước đi e2e4
        assert _recv_until(ws_w, "opponent_disconnected")["color"] == "black"
        with client.websocket_connect(f"/ws/room/{room_id}?token={b_token}") as ws_b2:
            rejoin = _recv_until(ws_b2, "joined")
            assert rejoin["role"] == "black"
            assert rejoin["state"]["moves_uci"] == ["e2e4"]

            ws_b2.send_json({"type": "resign"})
            over_w = _recv_until(ws_w, "game_over")
            over_b = _recv_until(ws_b2, "game_over")
            assert over_w["result"] == "1-0" and over_b["result"] == "1-0"
            if over_w.get("saved_game_id"):
                client.delete(f"/api/games/{over_w['saved_game_id']}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_auth_profile_elo_and_personal_games(tmp_path):
    """Kiểm thử đăng ký, đăng nhập, cập nhật Elo tự động và lọc ván đấu cá nhân (v2.2)."""
    from fastapi.testclient import TestClient
    import backend.app as app_module
    from backend.db import GameDB

    with TestClient(app_module.app) as client:
        # Dùng DB tạm riêng cho test để không làm bẩn data local
        orig_db = app_module.STATE.db
        app_module.STATE.db = GameDB(
            db_path=str(tmp_path / "test_v22.db"), database_url=""
        )
        try:
            # 1. Đăng ký thành công
            r_reg = client.post(
                "/api/auth/register",
                json={"username": "Manh_Tester", "password": "secret123"},
            )
            assert r_reg.status_code == 200, r_reg.text
            reg_data = r_reg.json()
            token = reg_data["token"]
            assert reg_data["user"]["username"] == "Manh_Tester"
            assert reg_data["user"]["elo"] == 1200

            # 2. Trùng tên đăng nhập (không phân biệt hoa thường) bị từ chối 409
            r_dup = client.post(
                "/api/auth/register",
                json={"username": "manh_tester", "password": "secret123"},
            )
            assert r_dup.status_code == 409

            # 3. Đăng nhập đúng & sai mật khẩu
            assert (
                client.post(
                    "/api/auth/login",
                    json={"username": "Manh_Tester", "password": "wrongpass"},
                ).status_code
                == 401
            )
            r_login = client.post(
                "/api/auth/login",
                json={"username": "Manh_Tester", "password": "secret123"},
            )
            assert r_login.status_code == 200
            headers = {"Authorization": f"Bearer {token}"}

            # 4. /api/auth/me trả về đúng hồ sơ
            r_me = client.get("/api/auth/me", headers=headers)
            assert r_me.status_code == 200
            assert r_me.json()["elo"] == 1200

            # 5. Lưu ván thắng trước AI Beginner (~1200) -> Elo tăng +16
            r_save = client.post(
                "/api/games",
                headers=headers,
                json={
                    "mode": "ai",
                    "white_name": "Manh_Tester",
                    "black_name": "ChessLLM (Beginner)",
                    "difficulty": "beginner",
                    "time_control": "blitz",
                    "result": "1-0",
                    "termination": "checkmate",
                    "moves": ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"],
                    "player_color": "white",
                },
            )
            assert r_save.status_code == 200, r_save.text
            saved = r_save.json()
            assert saved["elo_delta"] == 16
            assert saved["user"]["elo"] == 1216
            assert saved["user"]["wins"] == 1
            game_id = saved["id"]

            # 6. Lưu thêm 1 ván ẩn danh (guest) để kiểm tra bộ lọc mine=true
            client.post(
                "/api/games",
                json={
                    "mode": "ai",
                    "white_name": "Khách",
                    "black_name": "ChessLLM (Club)",
                    "difficulty": "club",
                    "time_control": "blitz",
                    "result": "0-1",
                    "termination": "resignation",
                    "moves": ["e2e4", "e7e5"],
                },
            )
            all_games = client.get("/api/games").json()
            my_games = client.get("/api/games?mine=true", headers=headers).json()
            assert len(all_games) == 2
            assert len(my_games) == 1
            assert my_games[0]["id"] == game_id

            # 7. Bảng xếp hạng & xóa ván
            lb = client.get("/api/leaderboard").json()
            assert len(lb) == 1 and lb[0]["elo"] == 1216
            assert client.delete(f"/api/games/{game_id}").status_code == 200
        finally:
            app_module.STATE.db = orig_db
