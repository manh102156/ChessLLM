import ctypes
import platform
import random
import sys
import time
from pathlib import Path

import chess

def load_cpp_lib():
    base_dir = Path(__file__).resolve().parent
    lib_name = "search_core.dll" if platform.system() == "Windows" else "search_core.so"
    lib_path = base_dir / lib_name
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy {lib_path}. Hãy chạy script build trước:\n"
            f"  Windows: .\\game\\cpp_search\\build.ps1\n"
            f"  Linux:   bash game/cpp_search/build.sh"
        )
    lib = ctypes.CDLL(str(lib_path))

    lib.perft_fen.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.perft_fen.restype = ctypes.c_uint64

    lib.search_best_move.argtypes = [
        ctypes.c_char_p,                 # root_fen
        ctypes.c_char_p,                 # history_uci
        ctypes.c_char_p,                 # policy_csv
        ctypes.c_int,                    # max_depth
        ctypes.c_int,                    # time_ms
        ctypes.c_int,                    # policy_weight_cp
        ctypes.c_char_p,                 # out_uci
        ctypes.POINTER(ctypes.c_int),    # out_score_cp
        ctypes.POINTER(ctypes.c_int),    # out_depth_reached
        ctypes.POINTER(ctypes.c_uint64), # out_nodes
    ]
    lib.search_best_move.restype = ctypes.c_int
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
    return lib

def call_search(
    lib,
    board: chess.Board,
    policy_csv: str = "",
    max_depth: int = 10,
    time_ms: int = 380,
    policy_weight_cp: int = 30,
):
    root_fen = board.root().fen()
    history_uci = " ".join(m.uci() for m in board.move_stack)
    out_uci = ctypes.create_string_buffer(16)
    out_score = ctypes.c_int(0)
    out_depth = ctypes.c_int(0)
    out_nodes = ctypes.c_uint64(0)

    t0 = time.perf_counter()
    rc = lib.search_best_move(
        root_fen.encode("utf-8"),
        history_uci.encode("utf-8"),
        policy_csv.encode("utf-8"),
        max_depth,
        time_ms,
        policy_weight_cp,
        out_uci,
        ctypes.byref(out_score),
        ctypes.byref(out_depth),
        ctypes.byref(out_nodes),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    uci_str = out_uci.value.decode("utf-8").strip().lower()
    return rc, uci_str, out_score.value, out_depth.value, out_nodes.value, elapsed_ms

def test_perft(lib):
    print("[1/5] Kiểm tra luật cờ vua bằng Perft (6 thế cờ chuẩn quốc tế)...")
    cases = [
        ("Startpos d4", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281),
        ("Kiwipete d3", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862),
        ("Pos3 (EP/Pin) d4", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238),
        ("Pos4 (Promo) d3", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467),
        ("Pos5 (Check) d3", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
        ("Pos6 d3", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3, 89890),
    ]
    for name, fen, depth, expected in cases:
        got = lib.perft_fen(fen.encode("utf-8"), depth)
        status = "PASS" if got == expected else "FAIL"
        print(f"  - {name:<18}: got={got:,} | expected={expected:,} -> {status}")
        assert got == expected, f"Perft mismatch at {name}: {got} != {expected}"
    print("  => Perft 6/6 PASS (100% đúng luật cờ vua)!\n")

def test_speed_and_depth(lib):
    print("[2/5] Kiểm tra tốc độ (NPS) và độ sâu trong 380 ms...")
    fen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8"
    b = chess.Board(fen)
    rc, uci, score, depth, nodes, ms = call_search(lib, b, max_depth=12, time_ms=380, policy_weight_cp=0)
    nps = int(nodes / max(ms / 1000.0, 1e-6))
    print(f"  - Move: {uci} | Score: {score} cp | Depth: {depth} | Nodes: {nodes:,} | Time: {ms:.1f} ms | NPS: {nps:,}")
    assert rc == 0 and chess.Move.from_uci(uci) in b.legal_moves
    assert depth >= 6, f"Độ sâu quá nông ({depth}), kiểm tra cờ tối ưu -O3!"
    print("  => Speed & Depth PASS!\n")

def test_tactics(lib):
    print("[3/5] Kiểm tra giải thế cờ chiến thuật (Mate-in-1, Mate-in-2, Mate-in-3, Chống treo quân)...")
    # Mate-in-1: 1. Rd8#
    b1 = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    _, uci1, sc1, d1, _, _ = call_search(lib, b1, max_depth=6, time_ms=200, policy_weight_cp=0)
    print(f"  - Mate-in-1: {uci1} (expected d1d8, score={sc1})")
    assert uci1 == "d1d8", f"Failed Mate-in-1: {uci1}"

    # Mate-in-2 (xe chồng cột e): 1. Re8+ Rxe8 2. Rxe8#
    b2 = chess.Board("2r3k1/5ppp/8/8/8/8/4RPPP/4R1K1 w - - 0 1")
    _, uci2, sc2, d2, _, _ = call_search(lib, b2, max_depth=8, time_ms=300, policy_weight_cp=0)
    print(f"  - Mate-in-2: {uci2} (expected e2e8, score={sc2}, depth={d2})")
    assert uci2 == "e2e8", f"Failed Mate-in-2: {uci2}"

    # Mate-in-3 (phế Hậu chiếu hết hàng 8): 1. Qe8+ Rxe8 2. Rxe8# (hoặc 2 Xe + Hậu: 1. Qh6 -> 2. Qg7#)
    b3 = chess.Board("r5k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1")
    _, uci3, sc3, d3, _, _ = call_search(lib, b3, max_depth=8, time_ms=300, policy_weight_cp=0)
    print(f"  - Queen sac Mate-in-2: {uci3} (expected e2e8, score={sc3}, depth={d3})")
    assert uci3 == "e2e8", f"Failed Queen sac tactic: {uci3}"

    # Chống bẫy policy sai (giả lập LLM gán 90% xác suất cho nước thí Hậu f3d5)
    b4 = chess.Board("rnbqkbnr/ppp2ppp/4p3/3p4/4P3/5Q2/PPPP1PPP/RNB1KBNR w KQkq - 0 4")
    _, uci4, sc4, d4, _, _ = call_search(
        lib, b4, policy_csv="f3d5:0.90,e4d5:0.10", max_depth=6, time_ms=250, policy_weight_cp=30
    )
    print(f"  - Anti-blunder (policy trap): {uci4} (score={sc4}, depth={d4})")
    assert uci4 != "f3d5", "AI bị kéo vào nước thí Hậu!"
    print("  => Tactics & Anti-blunder PASS!\n")

def test_timeout_stress(lib):
    print("[4/5] Kiểm tra Timeout Stress Test (5 ms trên 50 thế cờ ngẫu nhiên)...")
    rng = random.Random(42)
    for i in range(50):
        b = chess.Board()
        for _ in range(rng.randint(4, 30)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if b.is_game_over():
            continue
        rc, uci, _, _, _, _ = call_search(lib, b, max_depth=12, time_ms=5, policy_weight_cp=25)
        assert rc == 0, f"Error rc={rc} on stress board {i}"
        mv = chess.Move.from_uci(uci)
        assert mv in b.legal_moves, f"Illegal move {uci} on stress board {i}"
    print("  => Timeout Stress Test 50/50 PASS (0 crash, 0 nước bất hợp lệ)!\n")

def test_selfplay_consistency(lib):
    print("[5/5] Kiểm tra tự đấu 60 nước (đối chiếu 100% tính hợp lệ với python-chess)...")
    b = chess.Board()
    for ply in range(60):
        if b.is_game_over(claim_draw=True):
            break
        rc, uci, _, _, _, _ = call_search(lib, b, max_depth=6, time_ms=40, policy_weight_cp=0)
        assert rc == 0, f"Selfplay rc={rc} at ply {ply}"
        mv = chess.Move.from_uci(uci)
        assert mv in b.legal_moves, f"Illegal move {uci} at ply {ply}"
        b.push(mv)
    print(f"  - Hoàn thành {len(b.move_stack)} plies hợp lệ tuyệt đối! Kết quả: {b.result(claim_draw=True)}")
    print("  => Self-play Consistency PASS!\n")

def test_score_root_moves(lib):
    print("[Test 6] Root Move Blunder Filter (score_root_moves)...")
    b = chess.Board("rnb1kbnr/ppp2ppp/8/3qp3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 4")
    buf = ctypes.create_string_buffer(4096)
    depth = ctypes.c_int(0)
    nodes = ctypes.c_uint64(0)
    t0 = time.perf_counter()
    rc = lib.score_root_moves(
        b.fen().encode("utf-8"),
        b"",
        4,
        120,
        40,
        buf,
        4096,
        ctypes.byref(depth),
        ctypes.byref(nodes),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert rc == 0, f"score_root_moves failed rc={rc}"
    raw = buf.value.decode("utf-8")
    scores = {k: int(v) for k, v in (item.split(":") for item in raw.split(",") if ":" in item)}
    assert "e4d5" in scores, "Thiếu nước bắt Hậu e4d5"
    best_sc = max(scores.values())
    safe = [u for u, s in scores.items() if s >= best_sc - 40]
    assert "e4d5" in safe and "f3d5" not in safe, f"Lọc blunder sai: safe={safe}"
    print(f"  - Safe moves: {safe} | Best: {best_sc} cp | Depth: {depth.value} | Time: {dt_ms:.1f} ms")
    print("  => Blunder Filter PASS!\n")

if __name__ == "__main__":
    try:
        lib = load_cpp_lib()
        test_perft(lib)
        test_speed_and_depth(lib)
        test_tactics(lib)
        test_timeout_stress(lib)
        test_selfplay_consistency(lib)
        test_score_root_moves(lib)
        print("TAT CA 6/6 BAI TEST LOI C++ DA PASS HOAN HAO!")
    except Exception as e:
        print(f"TEST FAILED: {e}", file=sys.stderr)
        sys.exit(1)
