"""
Kiểm thử tự động toàn bộ Phase 3 Backend (REST API + 6 cấp độ AI + Hint + PvP WebSocket + SQLite + Analyzer).
Chạy từ thư mục gốc dự án:
    python backend/test_api.py
"""
import sys
from pathlib import Path

# Đảm bảo import được từ thư mục gốc dự án
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from backend.app import app


def run_tests():
    with TestClient(app) as client:
        print("[1/6] Kiểm tra GET /api/health & GET /api/meta...")
        r = client.get("/api/health")
        assert r.status_code == 200, r.text
        health = r.json()
        print("  - Health:", health)
        assert health["onnx_loaded"], "ONNX engine chưa nạp được!"
        assert health["cpp_search_active"], "C++ Search Core chưa active!"

        meta = client.get("/api/meta").json()
        diff_ids = [d["id"] for d in meta["difficulties"]]
        tc_ids = [t["id"] for t in meta["time_controls"]]
        print("  - 6 cấp độ:", diff_ids)
        print("  - 3 thể thức:", tc_ids)
        assert diff_ids == ["beginner", "casual", "club", "advanced", "master", "gm"]
        assert tc_ids == ["standard", "rapid", "blitz"]

        print("\n[2/6] Kiểm tra POST /api/ai-move trên đủ 6 mức Elo (1200 -> 2700)...")
        opening = ["e2e4", "e7e5", "g1f3"]
        for d in diff_ids:
            resp = client.post("/api/ai-move", json={"moves": opening, "difficulty": d})
            assert resp.status_code == 200, f"Lỗi {d}: {resp.text}"
            data = resp.json()
            print(f"  - {d:<10} -> {data['san']:<6} ({data['uci']}) | {data['elapsed_ms']} ms")

        print("\n[3/6] Kiểm tra POST /api/hint (Top-3 tức thì)...")
        rh = client.post("/api/hint", json={"moves": opening, "top_k": 3})
        assert rh.status_code == 200, rh.text
        hdata = rh.json()
        print("  - Top-3 Hints:", hdata["hints"], f"| {hdata['elapsed_ms']} ms")
        assert len(hdata["hints"]) == 3

        print("\n[4/6] Kiểm tra POST /api/rooms + WebSocket PvP 2 người chơi (Blitz 10p)...")
        rc = client.post(
            "/api/rooms",
            json={"time_control": "blitz", "creator_color": "white", "creator_name": "Manh"},
        )
        assert rc.status_code == 200, rc.text
        room_info = rc.json()
        room_id = room_info["room_id"]
        w_token = room_info["player_token"]
        print(f"  - Tạo phòng: {room_id} ({room_info['time_control_label']}, {room_info['initial_sec']}s)")

        with client.websocket_connect(f"/ws/room/{room_id}?token={w_token}") as ws_w:
            w_join = ws_w.receive_json()
            assert w_join["type"] == "joined" and w_join["role"] == "white"
            _ = ws_w.receive_json()  # state broadcast

            with client.websocket_connect(f"/ws/room/{room_id}?name=BanBe") as ws_b:
                b_join = ws_b.receive_json()
                assert b_join["type"] == "joined" and b_join["role"] == "black"
                _ = ws_b.receive_json()  # state broadcast
                _ = ws_w.receive_json()  # state broadcast when black joined

                # Trắng đi 1. e4
                ws_w.send_json({"type": "move", "uci": "e2e4"})
                m1_w = ws_w.receive_json()
                m1_b = ws_b.receive_json()
                assert m1_w["type"] == "move_applied" and m1_w["san"] == "e4"
                assert m1_b["type"] == "move_applied" and m1_b["san"] == "e4"

                # Đen đi 1... e5
                ws_b.send_json({"type": "move", "uci": "e7e5"})
                m2_w = ws_w.receive_json()
                m2_b = ws_b.receive_json()
                assert m2_w["san"] == "e5" and m2_b["san"] == "e5"

                # Đen đầu hàng -> kiểm tra tự động lưu SQLite
                ws_b.send_json({"type": "resign"})
                over_w = ws_w.receive_json()
                over_b = ws_b.receive_json()
                assert over_w["type"] == "game_over" and over_w["result"] == "1-0"
                saved_id = over_w["saved_game_id"]
                assert saved_id is not None
                print(f"  - Ván PvP kết thúc chuẩn & tự lưu SQLite id={saved_id}")

        print("\n[5/6] Kiểm tra GET /api/games & GET /api/games/{id}...")
        gl = client.get("/api/games").json()
        assert any(g["id"] == saved_id for g in gl)
        gd = client.get(f"/api/games/{saved_id}").json()
        assert gd["moves_uci"] == ["e2e4", "e7e5"] and gd["result"] == "1-0"
        print(f"  - Kho SQLite trả về đúng PGN ({gd['plies']} plies).")

        print("\n[6/6] Kiểm tra POST /api/analyze (Stockfish + cache SQLite)...")
        if health["stockfish_available"]:
            ra = client.post(
                "/api/analyze",
                json={"moves": ["e2e4", "e7e5", "g1f3", "b8c6"], "game_id": saved_id, "depth": 8, "time_per_move": 0.03},
            )
            assert ra.status_code == 200, ra.text
            adata = ra.json()
            print(
                f"  - Phân tích xong {adata['total_plies']} plies | "
                f"White Acc: {adata['summary']['white']['accuracy']}% | "
                f"Black Acc: {adata['summary']['black']['accuracy']}%"
            )
            # Kiểm tra cache lần 2
            ra2 = client.post(
                "/api/analyze",
                json={"moves": ["e2e4", "e7e5", "g1f3", "b8c6"], "game_id": saved_id},
            )
            assert ra2.json().get("cached") is True
            print("  - Cache SQLite hoạt động chính xác (cached=True)!")
        else:
            print("  - Bỏ qua /api/analyze vì không tìm thấy Stockfish.")

        print("\n========================================================")
        print("TAT CA 6/6 BAI TEST PHASE 3 BACKEND DA PASS HOAN HAO!")
        print("========================================================")


if __name__ == "__main__":
    run_tests()
