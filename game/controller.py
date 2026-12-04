import os
import time
from datetime import datetime
import chess
import chess.pgn

from config import Config, UIText
from ai.engine import ChessLLMEngine, OpponentBot
from game.tactical_ai import select_tactical_move


# Lớp điều khiển trung tâm quản lý trạng thái ván cờ, tương tác người dùng, bộ đếm giờ và lượt đi của AI
class ChessGameController:
    # Khởi tạo bộ suy luận ChessLLM, các cấp độ Bot đối thủ, trạng thái bàn cờ và bộ đếm thời gian
    def __init__(self, engine: ChessLLMEngine):
        self.engine = engine
        self.bots = {
            1: OpponentBot(mode="random"),
            2: OpponentBot(mode="greedy"),
            3: OpponentBot(mode="stockfish"),
        }

        self.board = chess.Board()
        self.mode_idx = 0
        self.challenger_color = chess.WHITE
        self.hint_enabled = False

        self.state = "SETUP"
        self.last_started_mode_idx = 0
        self.scores = {0: [0.0, 0.0], 1: [0.0, 0.0], 2: [0.0, 0.0], 3: [0.0, 0.0]}
        self.score_recorded_for_current_game = False

        self.selected_square = None
        self.pending_promotion = None
        self.legal_targets = []
        self.san_history = []
        self.current_hints = []

        self.hint_timeout_sec = Config.HINT_TIMEOUT_SEC
        self.turn_start_time = time.time()
        self.paused_elapsed = 0.0
        self.last_auto_move_time = time.time()

    # Các thuộc tính kiểm tra trạng thái ván đấu, quyền kích hoạt nút bấm và chuỗi văn bản hiển thị động
    @property
    def llm_color(self):
        return not self.challenger_color

    @property
    def is_in_setup(self):
        return self.state == "SETUP"

    @property
    def can_toggle_hint(self):
        return self.mode_idx == 0 and self.state in ("SETUP", "PLAYING", "PAUSED")

    @property
    def can_undo(self):
        return (
            self.mode_idx == 0
            and self.state in ("PLAYING", "PAUSED")
            and len(self.board.move_stack) > 0
        )

    @property
    def can_surrender(self):
        return (
            self.mode_idx == 0
            and self.state in ("PLAYING", "PAUSED")
            and not self.board.is_game_over()
        )

    @property
    def can_reset(self):
        return self.mode_idx == 0

    @property
    def start_button_text(self):
        if self.state == "SETUP":
            return UIText.BTN_START
        elif self.state == "PLAYING":
            return UIText.BTN_PAUSE
        elif self.state == "PAUSED":
            return UIText.BTN_RESUME
        return UIText.BTN_PLAY_AGAIN

    @property
    def side_button_text(self):
        return (
            UIText.BTN_SIDE_WHITE
            if self.challenger_color == chess.WHITE
            else UIText.BTN_SIDE_BLACK
        )

    @property
    def hint_button_text(self):
        return UIText.BTN_HINT_ON if self.hint_enabled else UIText.BTN_HINT_OFF

    # Tính thời gian người chơi đã suy nghĩ trong lượt hiện tại
    def get_thinking_elapsed(self):
        if self.state != "PLAYING" or self.board.turn != self.challenger_color:
            return self.paused_elapsed
        elapsed = time.time() - self.turn_start_time
        # Nếu đã lấy được gợi ý, khóa cứng đồng hồ hiển thị dừng đúng bằng mốc timeout
        if self.current_hints:
            return min(elapsed, self.hint_timeout_sec)
        return elapsed

    # Kiểm tra điều kiện hiển thị gợi ý khi đã bật Hint và suy nghĩ đủ X giây
    def is_hint_ready_to_display(self):
        if not self.hint_enabled or self.mode_idx != 0:
            return False
        return (
            self.get_thinking_elapsed() >= self.hint_timeout_sec
            and len(self.current_hints) > 0
        )

    # Nhóm lịch sử nước đi theo từng cặp lượt Trắng và Đen
    def get_history_rows(self):
        rows = []
        for i in range(0, len(self.san_history), 2):
            stt = (i // 2) + 1
            w_move = self.san_history[i]
            b_move = self.san_history[i + 1] if (i + 1) < len(self.san_history) else ""
            rows.append((stt, w_move, b_move))
        return rows

    # Xuất biên bản ván cờ đã kết thúc ra file .pgn theo thư mục của từng chế độ chơi
    def _save_game_to_pgn(self, result_str: str, termination_note: str = ""):
        if len(self.board.move_stack) == 0:
            return
        folder_name = UIText.PGN_FOLDERS[self.mode_idx]
        save_dir = os.path.join(Config.SAVED_GAMES_DIR, folder_name)
        os.makedirs(save_dir, exist_ok=True)

        game = chess.pgn.Game.from_board(self.board)
        opp_name = UIText.OPPONENT_NAMES[self.mode_idx]
        game.headers["Event"] = f"ChessLLM Match ({opp_name} vs LLM)"
        game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
        game.headers["White"] = (
            opp_name if self.challenger_color == chess.WHITE else "ChessLLM"
        )
        game.headers["Black"] = (
            "ChessLLM" if self.challenger_color == chess.WHITE else opp_name
        )
        game.headers["Result"] = result_str
        if termination_note:
            game.headers["Termination"] = termination_note

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_res = result_str.replace("/", "-")
        file_name = f"game_{timestamp}_{safe_res}.pgn"
        file_path = os.path.join(save_dir, file_name)
        with open(file_path, "w", encoding="utf-8") as f:
            print(game, file=f, end="\n\n")

        print(f"Đã lưu thông tin ván đấu tại {folder_name}: {file_name}")

    # Đưa bàn cờ về trạng thái chuẩn bị trước ván đấu
    def return_to_setup(self):
        self.board.reset()
        self.state = "SETUP"
        self.score_recorded_for_current_game = False
        self.selected_square = None
        self.pending_promotion = None
        self.legal_targets = []
        self.san_history = []
        self.current_hints = []
        self.paused_elapsed = 0.0
        self.turn_start_time = time.time()
        self.last_auto_move_time = time.time()

    # Chuyển đổi trạng thái ván cờ theo chu trình: SETUP -> PLAYING <-> PAUSED -> GAME_OVER -> SETUP
    def handle_start_button(self):
        if self.state == "SETUP":
            if self.mode_idx != self.last_started_mode_idx:
                self.scores[self.mode_idx] = [0.0, 0.0]
                self.last_started_mode_idx = self.mode_idx
            self.state = "PLAYING"
            self.paused_elapsed = 0.0
            self.turn_start_time = time.time()
            self.last_auto_move_time = time.time()
        elif self.state == "PLAYING":
            self.paused_elapsed = time.time() - self.turn_start_time
            self.state = "PAUSED"
        elif self.state == "PAUSED":
            self.state = "PLAYING"
            self.turn_start_time = time.time() - self.paused_elapsed
            self.last_auto_move_time = time.time()
        elif self.state == "GAME_OVER":
            self.return_to_setup()

    # Chuyển đổi chế độ chơi theo chỉ số (0: Người, 1: Random, 2: Greedy, 3: Stockfish) khi ở SETUP
    def set_mode(self, target_idx: int):
        if self.is_in_setup and 0 <= target_idx < len(UIText.OPPONENT_NAMES):
            self.mode_idx = target_idx
            if self.mode_idx != 0:
                self.hint_enabled = False
                self.current_hints = []

    # Đổi màu quân cờ của bên đối thủ với LLM khi ở trạng thái SETUP
    def toggle_side(self):
        if self.is_in_setup:
            self.challenger_color = (
                chess.BLACK if self.challenger_color == chess.WHITE else chess.WHITE
            )

    # Bật hoặc tắt chế độ gợi ý nước đi và khởi tạo lại bộ đếm thời gian suy nghĩ
    def toggle_hint(self):
        if not self.can_toggle_hint:
            return
        self.hint_enabled = not self.hint_enabled
        self.current_hints = []
        if (
            self.hint_enabled
            and self.state == "PLAYING"
            and self.board.turn == self.challenger_color
        ):
            self.paused_elapsed = 0.0
            self.turn_start_time = time.time()

    # Hoàn tác 1 cặp lượt đi (Người và Máy) trong chế độ Người vs LLM
    def undo_move(self):
        if not self.can_undo:
            return
        if len(self.board.move_stack) >= 2:
            self.board.pop()
            self.board.pop()
            self.san_history = self.san_history[:-2]
        else:
            self.board.pop()
            self.san_history = self.san_history[:-1]

        self.selected_square = None
        self.pending_promotion = None
        self.legal_targets = []
        self.current_hints = []
        self.paused_elapsed = 0.0
        self.turn_start_time = time.time()

    # Xử lý khi người chơi đầu hàng: kết thúc ván đấu, cộng điểm cho LLM và lưu file PGN
    def surrender_game(self):
        if not self.can_surrender:
            return
        self.state = "GAME_OVER"
        res_str = "0-1" if self.challenger_color == chess.WHITE else "1-0"
        if not self.score_recorded_for_current_game:
            self.score_recorded_for_current_game = True
            self.scores[self.mode_idx][1] += 1.0
            self._save_game_to_pgn(res_str, termination_note="Player Resigned")

    # Đặt lại toàn bộ điểm số và đưa bàn cờ về trạng thái SETUP ở chế độ Người vs LLM
    def reset_all(self):
        if self.can_reset:
            self.scores[self.mode_idx] = [0.0, 0.0]
            self.return_to_setup()

    # Cập nhật bảng tỉ số và xuất biên bản PGN khi ván cờ kết thúc tự nhiên trên bàn cờ
    def _record_game_result(self):
        if self.score_recorded_for_current_game:
            return
        self.score_recorded_for_current_game = True

        res = self.board.result(claim_draw=True)
        winner = (
            chess.WHITE if res == "1-0" else (chess.BLACK if res == "0-1" else None)
        )

        if winner is None:
            self.scores[self.mode_idx][0] += 0.5
            self.scores[self.mode_idx][1] += 0.5
        elif winner == self.challenger_color:
            self.scores[self.mode_idx][0] += 1.0
        else:
            self.scores[self.mode_idx][1] += 1.0

        outcome = self.board.outcome(claim_draw=True)
        term_name = outcome.termination.name if outcome else "Normal"
        self._save_game_to_pgn(res, termination_note=term_name)

    # Thực thi nước đi hợp lệ lên bàn cờ và cập nhật danh sách biên bản SAN
    def make_move(self, move: chess.Move):
        if move is not None and move in self.board.legal_moves:
            san_str = self.board.san(move)
            self.board.push(move)
            self.san_history.append(san_str)
            self.selected_square = None
            self.pending_promotion = None
            self.legal_targets = []
            self.current_hints = []
            self.paused_elapsed = 0.0
            self.turn_start_time = time.time()
            self.last_auto_move_time = time.time()

            if self.board.is_game_over(claim_draw=True):
                self.state = "GAME_OVER"
                self._record_game_result()

    # Xử lý tương tác chuột chọn quân cờ hoặc di chuyển quân tới ô đích trên bàn cờ
    def handle_board_click(self, clicked_sq: int):
        if (
            self.state != "PLAYING"
            or self.mode_idx != 0
            or self.board.turn != self.challenger_color
        ):
            return

        # Mở hộp thoại chọn quân nếu nước đi tới ô đích là nước phong cấp Tốt
        promo_moves = [
            m
            for m in self.legal_targets
            if m.to_square == clicked_sq and m.promotion is not None
        ]
        if promo_moves:
            self.pending_promotion = (promo_moves[0].from_square, clicked_sq)
            return

        for candidate_move in self.legal_targets:
            if (
                candidate_move.to_square == clicked_sq
                and candidate_move.promotion is None
            ):
                self.make_move(candidate_move)
                return

        piece = self.board.piece_at(clicked_sq)
        if piece and piece.color == self.challenger_color:
            self.selected_square = clicked_sq
            self.legal_targets = [
                m for m in self.board.legal_moves if m.from_square == clicked_sq
            ]
        else:
            self.selected_square = None
            self.legal_targets = []

    # Kiểm tra thời gian chờ gợi ý ở lượt người chơi hoặc báo hiệu đến lượt máy đi quân
    def step_update(self):
        if (
            self.state != "PLAYING"
            or self.board.is_game_over()
            or self.pending_promotion
        ):
            return False

        if self.mode_idx == 0:
            if self.board.turn == self.challenger_color:
                if self.hint_enabled and not self.current_hints:
                    if self.get_thinking_elapsed() >= self.hint_timeout_sec:
                        # Kết hợp nước đi tốt nhất từ select_tactical_move với Top-K nước gợi ý từ ChessGPT (temperature=0.5)
                        best_move = select_tactical_move(self.board, self.engine)
                        raw_hints = self.engine.get_top_legal_moves(
                            self.board, top_k=4, temperature=0.5
                        )
                        if best_move and (
                            not raw_hints or raw_hints[0][0] != best_move.uci()
                        ):
                            best_uci = best_move.uci()
                            others = [
                                (u, s, p) for u, s, p in raw_hints if u != best_uci
                            ][:2]
                            p1 = min(
                                0.92, (raw_hints[0][2] if raw_hints else 0.5) + 0.18
                            )
                            scale = (1.0 - p1) / (sum(p for _, _, p in others) or 1.0)
                            self.current_hints = [
                                (best_uci, self.board.san(best_move), p1)
                            ] + [(u, s, p * scale) for u, s, p in others]
                        else:
                            self.current_hints = raw_hints[:3]
                return False
            return (time.time() - self.last_auto_move_time) * 1000.0 >= (
                Config.BOT_DELAY_MS * 0.5
            )

        return (time.time() - self.last_auto_move_time) * 1000.0 >= Config.BOT_DELAY_MS

    # Thực thi nước đi của LLM hoặc Bot đối thủ tùy theo chế độ chơi hiện tại
    def execute_ai_or_bot_turn(self):
        if self.state != "PLAYING" or self.board.is_game_over():
            return

        if self.mode_idx == 0:
            if self.board.turn == self.llm_color:
                self.make_move(select_tactical_move(self.board, self.engine))
        elif self.mode_idx in self.bots:
            bot = self.bots[self.mode_idx]
            move = (
                bot.select_move(self.board)
                if self.board.turn == self.challenger_color
                else select_tactical_move(self.board, self.engine)
            )
            self.make_move(move)

    # Giải phóng các tiến trình Bot đối thủ (Stockfish) khi đóng ứng dụng
    def close(self):
        for bot in self.bots.values():
            bot.close()
