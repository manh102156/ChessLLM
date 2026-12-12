import os
import csv
import json
import time
import argparse
import chess
from tqdm import tqdm

from config import Config
from ai.engine import ChessLLMEngine, OpponentBot
from game.tactical_ai import select_tactical_move, is_cpp_search_available

def estimate_elo_logistic(ladder_results: list) -> dict:
    if not ladder_results:
        return {"estimated_elo": None, "method": "logistic_mle"}

    def expected_score(r_model: float, r_opp: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((r_opp - r_model) / 400.0))

    best_elo = 1500.0
    best_loss = float("inf")
    for cand in range(600, 2801, 5):
        loss = 0.0
        for row in ladder_results:
            n = max(row["games"], 1)
            obs = (row["wins"] + 0.5 * row["draws"]) / n
            exp = expected_score(float(cand), float(row["stockfish_elo"]))
            loss += n * ((obs - exp) ** 2)
        if loss < best_loss:
            best_loss = loss
            best_elo = float(cand)

    return {
        "estimated_elo": int(round(best_elo)),
        "method": "logistic_weighted_l2",
        "rungs_evaluated": len(ladder_results),
    }

def run_elo_ladder(
    engine,
    elo_levels=(1320, 1500, 1700, 1900, 2100),
    games_per_level: int = 20,
    difficulty: str = "max",
    sf_time_limit: float = 0.05,
    max_plies: int = 160,
    policy_weight_cp: int = None,
):
    results = []
    for sf_elo in elo_levels:
        bot = OpponentBot(
            mode="stockfish", stockfish_elo=sf_elo, time_limit=sf_time_limit
        )
        if bot.sf_engine is None:
            raise FileNotFoundError(
                f"Không tìm thấy Stockfish tại '{Config.STOCKFISH_PATH}'. "
                "Đảm bảo stockfish.exe nằm ở thư mục gốc hoặc cấu hình CHESSLLM_STOCKFISH_PATH."
            )

        wins, draws, losses, total_plies = 0, 0, 0, 0
        total_move_ms = 0.0
        llm_moves_count = 0

        try:
            pbar = tqdm(
                range(games_per_level),
                desc=f"Vs Stockfish {sf_elo} ({difficulty})",
                leave=False,
            )
            for g_idx in pbar:
                board = chess.Board()
                llm_color = chess.WHITE if (g_idx % 2 == 0) else chess.BLACK

                while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
                    if board.turn == llm_color:
                        t0 = time.perf_counter()
                        move = select_tactical_move(
                            board,
                            engine,
                            difficulty=difficulty,
                            policy_weight_cp=policy_weight_cp,
                        )
                        total_move_ms += (time.perf_counter() - t0) * 1000.0
                        llm_moves_count += 1
                    else:
                        move = bot.select_move(board)

                    if move is None or move not in board.legal_moves:
                        break
                    board.push(move)

                total_plies += len(board.move_stack)
                res = board.result(claim_draw=True)
                if res == "1-0":
                    if llm_color == chess.WHITE:
                        wins += 1
                    else:
                        losses += 1
                elif res == "0-1":
                    if llm_color == chess.BLACK:
                        wins += 1
                    else:
                        losses += 1
                else:
                    if len(board.move_stack) >= max_plies and not board.is_game_over(claim_draw=True):
                        w_mat = sum(len(board.pieces(pt, chess.WHITE)) * v for pt, v in Config.PIECE_VALUES.items())
                        b_mat = sum(len(board.pieces(pt, chess.BLACK)) * v for pt, v in Config.PIECE_VALUES.items())
                        diff = (w_mat - b_mat) if llm_color == chess.WHITE else (b_mat - w_mat)
                        if diff >= 3.0:
                            wins += 1
                        elif diff <= -3.0:
                            losses += 1
                        else:
                            draws += 1
                    else:
                        draws += 1
        finally:
            bot.close()

        score_rate = round(((wins + 0.5 * draws) / max(games_per_level, 1)) * 100.0, 1)
        avg_ms = round(total_move_ms / max(llm_moves_count, 1), 1)
        row = {
            "stockfish_elo": sf_elo,
            "games": games_per_level,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score_rate": score_rate,
            "avg_plies": round(total_plies / max(games_per_level, 1), 1),
            "avg_llm_move_ms": avg_ms,
        }
        results.append(row)
        print(
            f"[Ladder] Stockfish {sf_elo}: W {wins} / D {draws} / L {losses} "
            f"(Score: {score_rate:.1f}% | Avg plies: {row['avg_plies']:.1f} | Avg time: {avg_ms:.1f} ms)"
        )

    elo_summary = estimate_elo_logistic(results)
    print(f"--> Elo ước lượng ({difficulty}): ~{elo_summary['estimated_elo']} Elo")
    return results, elo_summary

def run_puzzle_benchmark(
    engine,
    puzzle_csv_path: str,
    max_per_band: int = 334,
    difficulty: str = "max",
    policy_weight_cp: int = None,
):
    if not os.path.exists(puzzle_csv_path):
        print(f"Bỏ qua Puzzle Benchmark: không tìm thấy file '{puzzle_csv_path}'.")
        return None

    bands = [
        ("1000-1400", 1000, 1400),
        ("1400-1800", 1400, 1800),
        ("1800-2200", 1800, 2200),
    ]
    buckets = {name: [] for name, _, _ in bands}

    with open(puzzle_csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rating = int(row["Rating"])
                fen = row["FEN"]
                moves = row["Moves"].strip().split()
                if len(moves) < 2:
                    continue
            except Exception:
                continue

            for name, lo, hi in bands:
                if lo <= rating < hi and len(buckets[name]) < max_per_band:
                    buckets[name].append((fen, moves, rating))
                    break

            if all(len(v) >= max_per_band for v in buckets.values()):
                break

    band_reports = {}
    total_solved, total_checked = 0, 0

    for name, _, _ in bands:
        items = buckets[name]
        solved = 0
        for fen, moves, _ in tqdm(items, desc=f"Puzzles {name}", leave=False):
            board = chess.Board(fen)
            try:
                board.push_uci(moves[0])
                expected_uci = moves[1]
                pred_move = select_tactical_move(
                    board,
                    engine,
                    difficulty=difficulty,
                    policy_weight_cp=policy_weight_cp,
                )
                if pred_move is not None:
                    if pred_move.uci() == expected_uci:
                        solved += 1
                    else:
                        board.push(pred_move)
                        if board.is_checkmate():
                            solved += 1
                        board.pop()
            except Exception:
                continue

        n = len(items)
        acc = round((solved / max(n, 1)) * 100.0, 2)
        band_reports[name] = {"tested": n, "solved": solved, "accuracy": acc}
        total_solved += solved
        total_checked += n
        print(f"[Puzzles {name}] Đúng {solved}/{n} ({acc:.2f}%)")

    return {
        "total_tested": total_checked,
        "total_solved": total_solved,
        "overall_accuracy": round((total_solved / max(total_checked, 1)) * 100.0, 2),
        "by_band": band_reports,
    }

def main():
    parser = argparse.ArgumentParser(
        description="Đo Elo chuẩn hóa qua Calibration Ladder, Ablation Study và Lichess Puzzles"
    )
    parser.add_argument("--backend", choices=["torch", "onnx"], default="onnx")
    parser.add_argument("--checkpoint", type=str, default=Config.BEST_MODEL_PATH)
    parser.add_argument("--onnx-path", type=str, default=Config.ONNX_INT8_MODEL_PATH)
    parser.add_argument("--vocab", type=str, default=Config.VOCAB_PATH)
    parser.add_argument(
        "--difficulty",
        choices=["beginner", "casual", "amateur", "club", "advanced", "master", "gm", "max", "pure_llm", "llm_guarded", "pure_search"],
        default="max",
    )
    parser.add_argument("--games", type=int, default=20, help="Số ván mỗi mốc Stockfish (nên dùng 20-40)")
    parser.add_argument(
        "--elos",
        type=int,
        nargs="+",
        default=[1320, 1500, 1700, 1900, 2100],
    )
    parser.add_argument(
        "--policy-weight",
        type=int,
        default=None,
        help="Ghi đè policy_weight_cp (vd: 0, 15, 25, 40) để tinh chỉnh hệ lai",
    )
    parser.add_argument("--puzzle-csv", type=str, default="")
    parser.add_argument("--out", type=str, default=os.path.join(Config.CHECKPOINT_DIR, "elo_benchmark.json"))
    args = parser.parse_args()

    cpp_status = "ACTIVE (C++ Search Core)" if is_cpp_search_available() else "FALLBACK (Python v2)"
    print(f"[Engine] Backend: {args.backend} | Difficulty: {args.difficulty} | Search: {cpp_status}")

    if args.difficulty == "pure_search":
        engine = None
    elif args.backend == "onnx":
        from ai.onnx_engine import ChessONNXEngine

        engine = ChessONNXEngine(onnx_path=args.onnx_path, vocab_path=args.vocab)
    else:
        engine = ChessLLMEngine(checkpoint_path=args.checkpoint, vocab_path=args.vocab)

    ladder_rows, elo_summary = run_elo_ladder(
        engine=engine,
        elo_levels=tuple(args.elos),
        games_per_level=args.games,
        difficulty=args.difficulty,
        policy_weight_cp=args.policy_weight,
    )

    puzzle_report = (
        run_puzzle_benchmark(
            engine=engine,
            puzzle_csv_path=args.puzzle_csv,
            difficulty=args.difficulty,
            policy_weight_cp=args.policy_weight,
        )
        if args.puzzle_csv
        else None
    )

    report = {
        "backend": args.backend,
        "difficulty": args.difficulty,
        "cpp_search_active": is_cpp_search_available(),
        "policy_weight_cp": args.policy_weight,
        "elo_summary": elo_summary,
        "ladder_results": ladder_rows,
        "puzzle_benchmark": puzzle_report,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Đã lưu báo cáo Elo tại: {args.out}")

if __name__ == "__main__":
    main()
