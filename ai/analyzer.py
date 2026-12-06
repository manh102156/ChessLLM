import os
import io
import math
import json
import shutil
import argparse
import chess
import chess.pgn
import chess.engine

from config import Config


# Quy đổi điểm Centipawn (góc nhìn Trắng) sang xác suất thắng [0..100] theo đường cong Lichess
def _cp_to_win_pct(cp: float) -> float:
    clamped = max(-1000.0, min(1000.0, float(cp)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * clamped)) - 1.0)


# Tính độ chính xác nước đi [0..100%] từ mức sụt giảm xác suất thắng
def _move_accuracy(win_before: float, win_after: float) -> float:
    drop = max(0.0, win_before - win_after)
    acc = 103.1668 * math.exp(-0.04354 * drop) - 3.1669
    return max(0.0, min(100.0, acc))


# Phân loại chất lượng nước đi dựa trên Centipawn Loss (CPL)
def _classify_move(cpl: float, is_engine_best: bool) -> str:
    if is_engine_best or cpl <= 15.0:
        return "Best"
    if cpl <= 50.0:
        return "Good"
    if cpl <= 100.0:
        return "Inaccuracy"
    if cpl <= 250.0:
        return "Mistake"
    return "Blunder"


# Bộ phân tích ván đấu cuối trận dùng Stockfish chạy nền kết hợp gợi ý của ChessLLM tại các bước sai lầm
class PostGameAnalyzer:
    def __init__(
        self,
        stockfish_path: str = Config.STOCKFISH_PATH,
        llm_engine=None,
        depth: int = 12,
        time_per_move: float = 0.05,
    ):
        sf_path = stockfish_path
        if not sf_path or not os.path.exists(sf_path):
            sf_path = shutil.which("stockfish")
        if not sf_path:
            raise FileNotFoundError(
                f"Không tìm thấy Stockfish tại '{stockfish_path}'. "
                "Vui lòng đặt stockfish.exe ở thư mục gốc hoặc cấu hình CHESSLLM_STOCKFISH_PATH."
            )
        self.sf_path = sf_path
        self.llm_engine = llm_engine
        self.depth = depth
        self.time_per_move = time_per_move

    @staticmethod
    def _score_to_white_cp(score_obj: chess.engine.PovScore) -> tuple:
        white_score = score_obj.white()
        if white_score.is_mate():
            mate_in = white_score.mate()
            cp = 1000.0 if (mate_in is not None and mate_in > 0) else -1000.0
            return cp, mate_in
        cp_raw = white_score.score(mate_score=1000)
        cp = float(max(-1000, min(1000, cp_raw if cp_raw is not None else 0)))
        return cp, None

    # Phân tích danh sách nước đi UCI và trả về JSON đầy đủ cho giao diện Web Review
    def analyze_uci_moves(self, uci_moves: list) -> dict:
        board = chess.Board()
        limit = chess.engine.Limit(depth=self.depth, time=self.time_per_move)

        sf = chess.engine.SimpleEngine.popen_uci(self.sf_path)
        plies_report = []
        counts = {
            "white": {"Best": 0, "Good": 0, "Inaccuracy": 0, "Mistake": 0, "Blunder": 0},
            "black": {"Best": 0, "Good": 0, "Inaccuracy": 0, "Mistake": 0, "Blunder": 0},
        }
        acc_lists = {"white": [], "black": []}
        cpl_lists = {"white": [], "black": []}

        try:
            # Đánh giá trạng thái xuất phát trước nước 1
            info_before = sf.analyse(board, limit)
            eval_before_cp, mate_before = self._score_to_white_cp(info_before["score"])
            pv_before = info_before.get("pv", [])
            best_move_before = pv_before[0] if pv_before else None

            for idx, uci_str in enumerate(uci_moves, start=1):
                move = chess.Move.from_uci(uci_str)
                if move not in board.legal_moves:
                    break

                mover_side = "white" if board.turn == chess.WHITE else "black"
                san_str = board.san(move)
                best_uci = best_move_before.uci() if best_move_before else None
                best_san = (
                    board.san(best_move_before)
                    if (best_move_before and best_move_before in board.legal_moves)
                    else None
                )
                is_best = best_uci == uci_str

                # Tùy chọn lấy Top-3 gợi ý của ChessLLM tại thế cờ trước nước đi
                llm_hints_before = None
                board_snapshot = board.copy(stack=True)

                board.push(move)

                if board.is_checkmate():
                    eval_after_cp = 1000.0 if mover_side == "white" else -1000.0
                    mate_after = 0
                    best_move_next = None
                elif board.is_game_over(claim_draw=True):
                    eval_after_cp, mate_after = 0.0, None
                    best_move_next = None
                else:
                    info_after = sf.analyse(board, limit)
                    eval_after_cp, mate_after = self._score_to_white_cp(info_after["score"])
                    pv_after = info_after.get("pv", [])
                    best_move_next = pv_after[0] if pv_after else None

                # Tính CPL và độ chính xác theo góc nhìn bên vừa đi quân
                if mover_side == "white":
                    cpl = max(0.0, eval_before_cp - eval_after_cp)
                    win_b = _cp_to_win_pct(eval_before_cp)
                    win_a = _cp_to_win_pct(eval_after_cp)
                else:
                    cpl = max(0.0, eval_after_cp - eval_before_cp)
                    win_b = 100.0 - _cp_to_win_pct(eval_before_cp)
                    win_a = 100.0 - _cp_to_win_pct(eval_after_cp)

                label = _classify_move(cpl, is_best)
                acc = _move_accuracy(win_b, win_a)

                counts[mover_side][label] += 1
                acc_lists[mover_side].append(acc)
                cpl_lists[mover_side].append(cpl)

                # Chỉ gọi ChessLLM tại các nước Mistake/Blunder để tiết kiệm thời gian nhưng vẫn giàu thông tin
                if self.llm_engine is not None and label in ("Mistake", "Blunder"):
                    try:
                        raw_h = self.llm_engine.get_top_legal_moves(
                            board_snapshot, top_k=3, temperature=0.3
                        )
                        llm_hints_before = [
                            {"uci": u, "san": s, "prob": round(p * 100.0, 1)}
                            for u, s, p in raw_h
                        ]
                    except Exception:
                        llm_hints_before = None

                plies_report.append(
                    {
                        "ply": idx,
                        "move_number": (idx + 1) // 2,
                        "side": mover_side,
                        "uci": uci_str,
                        "san": san_str,
                        "eval_cp": round(eval_after_cp, 1),
                        "mate_in": mate_after,
                        "cpl": round(cpl, 1),
                        "accuracy": round(acc, 1),
                        "classification": label,
                        "best_uci": best_uci,
                        "best_san": best_san,
                        "fen_after": board.fen(),
                        "llm_top3": llm_hints_before,
                    }
                )

                eval_before_cp = eval_after_cp
                mate_before = mate_after
                best_move_before = best_move_next
        finally:
            sf.quit()

        def avg(vals):
            return round(sum(vals) / max(len(vals), 1), 1)

        return {
            "total_plies": len(plies_report),
            "summary": {
                "white": {
                    "accuracy": avg(acc_lists["white"]),
                    "acpl": avg(cpl_lists["white"]),
                    "counts": counts["white"],
                },
                "black": {
                    "accuracy": avg(acc_lists["black"]),
                    "acpl": avg(cpl_lists["black"]),
                    "counts": counts["black"],
                },
            },
            "eval_series": [p["eval_cp"] for p in plies_report],
            "plies": plies_report,
        }

    # Đọc trực tiếp chuỗi PGN và phân tích ván đấu chính
    def analyze_pgn_text(self, pgn_text: str) -> dict:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            raise ValueError("Không thể phân tích chuỗi PGN đầu vào.")
        uci_moves = [m.uci() for m in game.mainline_moves()]
        result = self.analyze_uci_moves(uci_moves)
        result["headers"] = dict(game.headers)
        return result


def main():
    parser = argparse.ArgumentParser(description="Phân tích ván cờ cuối trận bằng Stockfish + ChessLLM")
    parser.add_argument("--pgn", type=str, required=True, help="Đường dẫn tới file .pgn cần phân tích")
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--time", type=float, default=0.05)
    parser.add_argument("--with-onnx", action="store_true", help="Gắn thêm Top-3 gợi ý ChessLLM tại các nước sai lầm")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    llm_engine = None
    if args.with_onnx:
        from ai.onnx_engine import ChessONNXEngine

        llm_engine = ChessONNXEngine()

    analyzer = PostGameAnalyzer(
        stockfish_path=Config.STOCKFISH_PATH,
        llm_engine=llm_engine,
        depth=args.depth,
        time_per_move=args.time,
    )
    with open(args.pgn, "r", encoding="utf-8") as f:
        pgn_text = f.read()

    report = analyzer.analyze_pgn_text(pgn_text)
    ws = report["summary"]["white"]
    bs = report["summary"]["black"]
    print(f"Đã phân tích {report['total_plies']} nước đi:")
    print(f" - Trắng | Accuracy: {ws['accuracy']}% | ACPL: {ws['acpl']} | {ws['counts']}")
    print(f" - Đen   | Accuracy: {bs['accuracy']}% | ACPL: {bs['acpl']} | {bs['counts']}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Đã lưu báo cáo phân tích tại: {args.out}")


if __name__ == "__main__":
    main()
