import argparse
import csv
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import numpy as np
from tqdm import tqdm

from config import Config
from ai.engine import OpponentBot
from game.tactical_ai import is_cpp_search_available, select_tactical_move

_WORKER_ENGINE = None


# Ước lượng Elo tương đối bằng hồi quy logistic cực đại hóa hàm hợp lý (MLE)
def estimate_elo_logistic(ladder_results: list) -> dict:
    if not ladder_results:
        return {"estimated_elo": 0, "best_log_likelihood": 0.0}

    def log_likelihood(r: float) -> float:
        ll = 0.0
        for row in ladder_results:
            opp = float(row["stockfish_elo"])
            n = max(int(row["games"]), 1)
            s = float(row["wins"]) + 0.5 * float(row["draws"])
            p = 1.0 / (1.0 + 10.0 ** ((opp - r) / 400.0))
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            ll += s * math.log(p) + (n - s) * math.log(1.0 - p)
        return ll

    best_r = 1400.0
    best_ll = -1e18
    for r in range(800, 3201, 5):
        ll = log_likelihood(float(r))
        if ll > best_ll:
            best_ll = ll
            best_r = float(r)

    return {
        "estimated_elo": int(round(best_r)),
        "best_log_likelihood": round(best_ll, 4),
    }


# Tính khoảng tin cậy 95% (Bootstrap CI) trực tiếp trên danh sách kết quả từng ván đấu
def compute_elo_bootstrap_ci(
    ladder_results: list, n_bootstrap: int = 2000, seed: int = 42
) -> dict:
    if not ladder_results:
        return {"ci_95_low": 0, "ci_95_high": 0, "ci_95_half_width": 0}

    rng = np.random.default_rng(seed)
    opp_elos = np.asarray([float(r["stockfish_elo"]) for r in ladder_results], dtype=np.float64)
    r_grid = np.arange(800.0, 3201.0, 5.0, dtype=np.float64)
    p_mat = 1.0 / (1.0 + 10.0 ** ((opp_elos[None, :] - r_grid[:, None]) / 400.0))
    p_mat = np.clip(p_mat, 1e-6, 1.0 - 1e-6)
    log_p = np.log(p_mat)
    log_1mp = np.log(1.0 - p_mat)

    per_rung_outcomes = []
    per_rung_n = []
    for row in ladder_results:
        outcomes = row.get("game_outcomes")
        if outcomes:
            arr = np.asarray(outcomes, dtype=np.float64)
        else:
            arr = np.asarray(
                [1.0] * int(row["wins"])
                + [0.5] * int(row["draws"])
                + [0.0] * int(row["losses"]),
                dtype=np.float64,
            )
        per_rung_outcomes.append(arr)
        per_rung_n.append(len(arr))

    n_vec = np.asarray(per_rung_n, dtype=np.float64)
    boot_elos = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        s_vec = np.empty(len(ladder_results), dtype=np.float64)
        for idx, arr in enumerate(per_rung_outcomes):
            if len(arr) > 0:
                sample = rng.choice(arr, size=len(arr), replace=True)
                s_vec[idx] = float(np.sum(sample))
            else:
                s_vec[idx] = 0.0
        ll_vec = log_p @ s_vec + log_1mp @ (n_vec - s_vec)
        boot_elos[b] = r_grid[int(np.argmax(ll_vec))]

    low = int(round(float(np.percentile(boot_elos, 2.5))))
    high = int(round(float(np.percentile(boot_elos, 97.5))))
    half_width = int(round((high - low) / 2.0))
    return {
        "ci_95_low": low,
        "ci_95_high": high,
        "ci_95_half_width": half_width,
    }


# Sinh danh sách khai cuộc ngẫu nhiên 4-6 ply cân bằng vật chất để ghép cặp đổi màu
def generate_balanced_openings(
    num_pairs: int, min_plies: int = 4, max_plies: int = 6, seed: int = 42
) -> list:
    if min_plies <= 0 or max_plies <= 0:
        return [[] for _ in range(num_pairs)]

    rng = random.Random(seed)
    openings = []
    seen = set()
    attempts = 0
    max_attempts = max(num_pairs * 40, 500)

    while len(openings) < num_pairs and attempts < max_attempts:
        attempts += 1
        board = chess.Board()
        target_plies = rng.randint(min_plies, max_plies)
        moves_uci = []
        ok = True
        for _ in range(target_plies):
            legal = list(board.legal_moves)
            if not legal:
                ok = False
                break
            mv = rng.choice(legal)
            board.push(mv)
            moves_uci.append(mv.uci())
            if board.is_game_over(claim_draw=True):
                ok = False
                break

        if not ok:
            continue

        w_mat = sum(
            len(board.pieces(pt, chess.WHITE)) * v
            for pt, v in Config.PIECE_VALUES.items()
        )
        b_mat = sum(
            len(board.pieces(pt, chess.BLACK)) * v
            for pt, v in Config.PIECE_VALUES.items()
        )
        if abs(w_mat - b_mat) > 1.5:
            continue

        key = tuple(moves_uci)
        if key not in seen or attempts > max_attempts // 2:
            seen.add(key)
            openings.append(moves_uci)

    while len(openings) < num_pairs:
        openings.append([])
    return openings


# Khởi tạo engine ONNX/PyTorch 1 lần cho mỗi worker tiến trình song song
def _worker_init(backend: str, onnx_threads: int):
    global _WORKER_ENGINE
    if backend == "onnx":
        from ai.onnx_engine import ChessONNXEngine

        _WORKER_ENGINE = ChessONNXEngine(num_threads=onnx_threads)
    else:
        from ai.engine import ChessLLMEngine

        _WORKER_ENGINE = ChessLLMEngine()


# Đấu 1 ván cờ đơn lẻ từ khai cuộc chỉ định và trả về kết quả + thống kê độ trễ
def _play_single_game(
    engine,
    bot: OpponentBot,
    opening_uci: list,
    llm_is_white: bool,
    difficulty: str,
    ai_time_budget,
    max_plies: int,
    policy_weight_cp,
) -> dict:
    board = chess.Board()
    for uci in opening_uci:
        board.push_uci(uci)

    llm_color = chess.WHITE if llm_is_white else chess.BLACK
    total_move_ms = 0.0
    llm_moves = 0

    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
        if board.turn == llm_color:
            t0 = time.perf_counter()
            move = select_tactical_move(
                board,
                engine,
                difficulty=difficulty,
                time_budget=ai_time_budget,
                policy_weight_cp=policy_weight_cp,
            )
            total_move_ms += (time.perf_counter() - t0) * 1000.0
            llm_moves += 1
        else:
            move = bot.select_move(board)

        if move is None or move not in board.legal_moves:
            break
        board.push(move)

    res = board.result(claim_draw=True)
    if res == "1-0":
        outcome = 1.0 if llm_color == chess.WHITE else 0.0
    elif res == "0-1":
        outcome = 1.0 if llm_color == chess.BLACK else 0.0
    else:
        if len(board.move_stack) >= max_plies and not board.is_game_over(claim_draw=True):
            w_mat = sum(
                len(board.pieces(pt, chess.WHITE)) * v
                for pt, v in Config.PIECE_VALUES.items()
            )
            b_mat = sum(
                len(board.pieces(pt, chess.BLACK)) * v
                for pt, v in Config.PIECE_VALUES.items()
            )
            diff = (w_mat - b_mat) if llm_color == chess.WHITE else (b_mat - w_mat)
            if diff >= 4.0:
                outcome = 1.0
            elif diff <= -4.0:
                outcome = 0.0
            else:
                outcome = 0.5
        else:
            outcome = 0.5

    return {
        "outcome": outcome,
        "plies": len(board.move_stack),
        "total_move_ms": total_move_ms,
        "llm_moves": llm_moves,
    }


# Đấu trọn một lô ván cờ với 1 Stockfish duy nhất rồi đóng sạch ngay trong finally (tránh treo Windows atexit)
def _worker_play_chunk(chunk_task: tuple) -> list:
    sf_elo, sf_time, game_specs, difficulty, ai_time_budget, max_plies, policy_weight_cp = chunk_task
    bot = OpponentBot(mode="stockfish", stockfish_elo=sf_elo, time_limit=sf_time)
    if bot.sf_engine is None:
        raise FileNotFoundError(
            f"Không tìm thấy Stockfish tại '{Config.STOCKFISH_PATH}'."
        )
    chunk_results = []
    try:
        for opening_uci, llm_is_white in game_specs:
            chunk_results.append(
                _play_single_game(
                    engine=_WORKER_ENGINE,
                    bot=bot,
                    opening_uci=opening_uci,
                    llm_is_white=llm_is_white,
                    difficulty=difficulty,
                    ai_time_budget=ai_time_budget,
                    max_plies=max_plies,
                    policy_weight_cp=policy_weight_cp,
                )
            )
    finally:
        bot.close()
    return chunk_results


# Chạy thang đo Calibration Ladder với khai cuộc ngẫu nhiên ghép cặp, đa tiến trình và 95% CI
def run_elo_ladder(
    backend: str,
    elo_levels=(1320, 1600, 1900, 2200, 2500),
    games_per_level: int = 100,
    difficulty: str = "gm",
    sf_time_limit: float = 0.05,
    ai_time_budget: float = 0.05,
    opening_min_plies: int = 4,
    opening_max_plies: int = 6,
    max_plies: int = 160,
    policy_weight_cp=None,
    workers: int = 1,
    seed: int = 42,
    in_proc_engine=None,
) -> dict:
    num_pairs = (games_per_level + 1) // 2
    openings = generate_balanced_openings(
        num_pairs=num_pairs,
        min_plies=opening_min_plies,
        max_plies=opening_max_plies,
        seed=seed,
    )

    results = []
    use_pool = workers > 1
    executor = (
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(backend, 1),
        )
        if use_pool
        else None
    )

    try:
        for sf_elo in elo_levels:
            game_specs = [
                (openings[g_idx // 2], (g_idx % 2) == 0)
                for g_idx in range(games_per_level)
            ]

            wins, draws, losses, total_plies = 0, 0, 0, 0
            total_move_ms = 0.0
            llm_moves_count = 0
            outcomes = []

            if use_pool:
                # Chia nhỏ thành các lô 4 ván để thanh tiến độ mượt và đóng Stockfish sạch sau mỗi lô
                chunk_size = 4
                chunks = [
                    game_specs[i : i + chunk_size]
                    for i in range(0, len(game_specs), chunk_size)
                ]
                futures = [
                    executor.submit(
                        _worker_play_chunk,
                        (
                            int(sf_elo),
                            float(sf_time_limit),
                            ch,
                            difficulty,
                            ai_time_budget,
                            int(max_plies),
                            policy_weight_cp,
                        ),
                    )
                    for ch in chunks
                ]
                with tqdm(
                    total=games_per_level,
                    desc=f"Vs SF {sf_elo} ({difficulty}, {workers}w)",
                    leave=False,
                ) as pbar:
                    for fut in as_completed(futures):
                        for r in fut.result():
                            outcomes.append(r["outcome"])
                            if r["outcome"] == 1.0:
                                wins += 1
                            elif r["outcome"] == 0.0:
                                losses += 1
                            else:
                                draws += 1
                            total_plies += r["plies"]
                            total_move_ms += r["total_move_ms"]
                            llm_moves_count += r["llm_moves"]
                            pbar.update(1)
            else:
                bot = OpponentBot(
                    mode="stockfish", stockfish_elo=int(sf_elo), time_limit=sf_time_limit
                )
                if bot.sf_engine is None:
                    raise FileNotFoundError(
                        f"Không tìm thấy Stockfish tại '{Config.STOCKFISH_PATH}'."
                    )
                try:
                    for opening_uci, llm_is_white in tqdm(
                        game_specs, desc=f"Vs SF {sf_elo} ({difficulty})", leave=False
                    ):
                        r = _play_single_game(
                            engine=in_proc_engine,
                            bot=bot,
                            opening_uci=opening_uci,
                            llm_is_white=llm_is_white,
                            difficulty=difficulty,
                            ai_time_budget=ai_time_budget,
                            max_plies=max_plies,
                            policy_weight_cp=policy_weight_cp,
                        )
                        outcomes.append(r["outcome"])
                        if r["outcome"] == 1.0:
                            wins += 1
                        elif r["outcome"] == 0.0:
                            losses += 1
                        else:
                            draws += 1
                        total_plies += r["plies"]
                        total_move_ms += r["total_move_ms"]
                        llm_moves_count += r["llm_moves"]
                finally:
                    bot.close()

            score_rate = round(
                ((wins + 0.5 * draws) / max(games_per_level, 1)) * 100.0, 1
            )
            avg_move_ms = round(total_move_ms / max(llm_moves_count, 1), 1)
            row = {
                "stockfish_elo": int(sf_elo),
                "games": games_per_level,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "score_rate": score_rate,
                "avg_plies": round(total_plies / max(games_per_level, 1), 1),
                "avg_move_ms": avg_move_ms,
                "game_outcomes": outcomes,
            }
            results.append(row)
            print(
                f"[Ladder] Stockfish {sf_elo}: W {wins} / D {draws} / L {losses} "
                f"(Score: {score_rate}% | Avg plies: {row['avg_plies']} | Avg time: {avg_move_ms} ms)"
            )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    elo_summary = estimate_elo_logistic(results)
    ci_summary = compute_elo_bootstrap_ci(results, n_bootstrap=2000, seed=seed)
    elo_summary.update(ci_summary)

    for row in results:
        row.pop("game_outcomes", None)

    sf_ms = int(round(sf_time_limit * 1000))
    ai_ms_label = (
        f"{int(round(ai_time_budget * 1000))}ms"
        if ai_time_budget is not None
        else "profile_default"
    )
    return {
        "metric_name": f"Elo tương đối so với Stockfish {sf_ms} ms/nước",
        "protocol": {
            "sf_time_limit_ms": sf_ms,
            "ai_time_budget_ms": ai_ms_label,
            "games_per_level": games_per_level,
            "opening_plies": f"{opening_min_plies}-{opening_max_plies} (paired color)",
            "seed": seed,
        },
        "ladder": results,
        "summary": elo_summary,
    }


# Đánh giá khả năng giải thế cờ chiến thuật trên tập Lichess Puzzles (CSV)
def run_puzzle_benchmark(
    engine,
    puzzle_csv_path: str,
    difficulty: str = "gm",
    ai_time_budget=None,
    total_puzzles: int = 1000,
    rating_bands=((1000, 1400), (1400, 1800), (1800, 2200)),
) -> dict:
    if not os.path.exists(puzzle_csv_path):
        print(f"Bỏ qua Puzzle Benchmark: không tìm thấy file '{puzzle_csv_path}'.")
        return {}

    per_band = max(1, total_puzzles // len(rating_bands))
    buckets = {f"{lo}-{hi}": [] for lo, hi in rating_bands}

    with open(puzzle_csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rating = int(row.get("Rating", 0))
                fen = row["FEN"]
                moves = row["Moves"].split()
                if len(moves) < 2:
                    continue
            except Exception:
                continue

            for lo, hi in rating_bands:
                key = f"{lo}-{hi}"
                if lo <= rating < hi and len(buckets[key]) < per_band:
                    buckets[key].append((fen, moves, rating))
                    break

            if all(len(v) >= per_band for v in buckets.values()):
                break

    summary = {}
    for band_key, items in buckets.items():
        solved = 0
        for fen, moves, _ in tqdm(items, desc=f"Puzzles {band_key} ({difficulty})", leave=False):
            board = chess.Board(fen)
            try:
                board.push_uci(moves[0])
            except Exception:
                continue

            ok = True
            for idx in range(1, len(moves), 2):
                expected_uci = moves[idx]
                pred_move = select_tactical_move(
                    board, engine, difficulty=difficulty, time_budget=ai_time_budget
                )
                if pred_move is None:
                    ok = False
                    break

                if pred_move.uci() != expected_uci:
                    board.push(pred_move)
                    is_alt_mate = board.is_checkmate()
                    board.pop()
                    if not is_alt_mate:
                        ok = False
                        break

                board.push(pred_move)
                if idx + 1 < len(moves):
                    try:
                        board.push_uci(moves[idx + 1])
                    except Exception:
                        break

            if ok:
                solved += 1

        acc = round((solved / max(len(items), 1)) * 100.0, 2)
        summary[band_key] = {"solved": solved, "total": len(items), "accuracy": acc}
        print(f"[Puzzles {band_key}] Đúng {solved}/{len(items)} ({acc:.2f}%)")

    return summary


# Điểm vào CLI đo Elo chuẩn hóa (đa luồng, công bằng thời gian, 95% CI) và Lichess Puzzles
def main():
    default_workers = max(1, min((os.cpu_count() or 2) - 2, 6))
    parser = argparse.ArgumentParser(
        description="Đo Elo tương đối chuẩn hóa so với Stockfish và giải thế cờ Lichess Puzzles."
    )
    parser.add_argument("--backend", choices=["onnx", "pytorch"], default="onnx")
    parser.add_argument("--difficulty", type=str, default="gm")
    parser.add_argument(
        "--elos", type=int, nargs="+", default=[1320, 1600, 1900, 2200, 2500]
    )
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--sf-time", type=float, default=0.05)
    parser.add_argument(
        "--ai-time",
        type=float,
        default=0.05,
        help="Ngân sách thời gian AI (giây); truyền -1 để dùng mặc định của profile",
    )
    parser.add_argument("--opening-min", type=int, default=4)
    parser.add_argument("--opening-max", type=int, default=6)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument("--policy-weight", type=int, default=None)
    parser.add_argument("--skip-ladder", action="store_true")
    parser.add_argument("--puzzle-csv", type=str, default="")
    parser.add_argument("--puzzle-count", type=int, default=1000)
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(Config.BENCHMARKS_DIR, "elo_benchmark_report.json"),
    )
    args = parser.parse_args()

    Config.ensure_dirs()
    ai_budget = None if args.ai_time < 0 else args.ai_time

    in_proc_engine = None
    if args.workers <= 1 or args.puzzle_csv:
        if args.backend == "onnx":
            from ai.onnx_engine import ChessONNXEngine

            in_proc_engine = ChessONNXEngine()
        else:
            from ai.engine import ChessLLMEngine

            in_proc_engine = ChessLLMEngine()

    search_backend = "ACTIVE (C++ Search Core)" if is_cpp_search_available() else "FALLBACK (Python)"
    print(
        f"[Engine] Backend: {args.backend} | Difficulty: {args.difficulty} | "
        f"Search: {search_backend} | Workers: {args.workers} | "
        f"SF: {int(args.sf_time*1000)}ms | AI: {'profile' if ai_budget is None else f'{int(ai_budget*1000)}ms'}"
    )

    ladder_report = {}
    if not args.skip_ladder:
        ladder_report = run_elo_ladder(
            backend=args.backend,
            elo_levels=args.elos,
            games_per_level=args.games,
            difficulty=args.difficulty,
            sf_time_limit=args.sf_time,
            ai_time_budget=ai_budget,
            opening_min_plies=args.opening_min,
            opening_max_plies=args.opening_max,
            policy_weight_cp=args.policy_weight,
            workers=args.workers,
            seed=args.seed,
            in_proc_engine=in_proc_engine,
        )
        s = ladder_report["summary"]
        print(
            f"--> {ladder_report['metric_name']} ({args.difficulty}): "
            f"~{s['estimated_elo']} ± {s['ci_95_half_width']} "
            f"(95% CI: [{s['ci_95_low']}, {s['ci_95_high']}])"
        )

    puzzle_report = (
        run_puzzle_benchmark(
            in_proc_engine,
            puzzle_csv_path=args.puzzle_csv,
            difficulty=args.difficulty,
            ai_time_budget=ai_budget,
            total_puzzles=args.puzzle_count,
        )
        if args.puzzle_csv
        else {}
    )

    full_report = {
        "backend": args.backend,
        "difficulty": args.difficulty,
        "cpp_search_active": is_cpp_search_available(),
        "policy_weight_cp": args.policy_weight,
        "elo_ladder": ladder_report,
        "puzzle_benchmark": puzzle_report,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=4, ensure_ascii=False)
    print(f"Đã lưu báo cáo tại: {args.out}")


if __name__ == "__main__":
    main()
