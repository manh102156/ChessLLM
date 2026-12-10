import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from backend.app import app

# Kiểm thử tự động REST API, 6 cấp độ AI, gợi ý, PvP WebSocket (ready_check), SQLite và Analyzer
def run_tests():
    with TestClient(app) as client:
        print("[1/6] Kiểm tra GET /api/health & GET /api/meta...")
        r = client.get("/api/health")
        assert r.status_code == 200, r.text
        health = r.json()
        assert health["onnx_loaded"], "ONNX engine chưa nạp được!"
        assert health["cpp_search_active"], "C++ Search Core chưa active!"

        meta = client.get("/api/meta").json()
        diff_ids = [d["id"] for d in meta["difficulties"]]
        tc_ids = [t["id"] for t in meta["time_controls"]]
        assert diff_ids == ["beginner", "casual", "club", "advanced", "master", "gm"]
        assert tc_ids == ["standard", "rapid", "blitz"]

        print("[2/6] Kiểm tra POST /api/ai-move trên 6 cấp độ Elo...")
        opening = ["e2e4", "e7e5", "g1f3"]
        for d in diff_ids:
            resp = client.post("/api/ai-move", json={"moves": opening, "difficulty": d})
            assert resp.status_code == 200, f"Lỗi {d}: {resp.text}"
            data = resp.json()
            print(f"  - {d:<10} -> {data['san']:<6} ({data['uci']}) | {data['elapsed_ms']} ms")

        print("[3/6] Kiểm tra POST /api/hint...")
        rh = client.post("/api/hint", json={"moves": opening, "top_k": 3})
        assert rh.status_code == 200, rh.text
        assert len(rh.json()["hints"]) == 3

        print("[4/6] Kiểm tra WebSocket PvP (ready_check -> active -> resign -> lưu SQLite)...")
        rc = client.post(
            "/api/rooms",
            json={"time_control": "blitz", "creator_color": "white", "creator_name": "TestWhite"},
        )
        assert rc.status_code == 200, rc.text
        room_id = rc.json()["room_id"]
        w_token = rc.json()["player_token"]

        with client.websocket_connect(f"/ws/room/{room_id}?token={w_token}") as ws_w:
            assert ws_w.receive_json()["role"] == "white"
            _ = ws_w.receive_json()

            with client.websocket_connect(f"/ws/room/{room_id}?name=TestBlack") as ws_b:
                assert ws_b.receive_json()["role"] == "black"
                st_b = ws_b.receive_json()
                st_w = ws_w.receive_json()
                assert st_b["status"] == "ready_check" and st_w["status"] == "ready_check"

                ws_w.send_json({"type": "ready"})
                _ = ws_w.receive_json()
                _ = ws_b.receive_json()

                ws_b.send_json({"type": "ready"})
                start_w = ws_w.receive_json()
                start_b = ws_b.receive_json()
                assert start_w["type"] == "match_started" and start_b["type"] == "match_started"

                ws_w.send_json({"type": "move", "uci": "e2e4"})
                assert ws_w.receive_json()["san"] == "e4"
                assert ws_b.receive_json()["san"] == "e4"

                ws_b.send_json({"type": "move", "uci": "e7e5"})
                assert ws_w.receive_json()["san"] == "e5"
                assert ws_b.receive_json()["san"] == "e5"

                ws_b.send_json({"type": "resign"})
                over_w = ws_w.receive_json()
                _ = ws_b.receive_json()
                assert over_w["type"] == "game_over" and over_w["result"] == "1-0"
                saved_id = over_w["saved_game_id"]
                assert saved_id is not None

        print("[5/6] Kiểm tra GET/DELETE /api/games...")
        gl = client.get("/api/games").json()
        assert any(g["id"] == saved_id for g in gl)
        gd = client.get(f"/api/games/{saved_id}").json()
        assert gd["moves_uci"] == ["e2e4", "e7e5"]

        print("[6/6] Kiểm tra POST /api/analyze & dọn ván test...")
        if health["stockfish_available"]:
            ra = client.post(
                "/api/analyze",
                json={"moves": ["e2e4", "e7e5", "g1f3", "b8c6"], "game_id": saved_id, "depth": 8, "time_per_move": 0.03},
            )
            assert ra.status_code == 200, ra.text
            ra2 = client.post("/api/analyze", json={"moves": ["e2e4", "e7e5", "g1f3", "b8c6"], "game_id": saved_id})
            assert ra2.json().get("cached") is True

        rd = client.delete(f"/api/games/{saved_id}")
        assert rd.status_code == 200
        print("PASS 6/6 bài test Backend.")

if __name__ == "__main__":
    run_tests()
