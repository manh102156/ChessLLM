import os
import shutil
import random
import torch
import torch.nn.functional as F
import chess
import chess.engine

from config import Config
from ai.tokenizer import ChessTokenizer
from ai.network import ChessGPT


# Bộ máy suy luận (Inference Engine) kết nối mạng Transformer ChessGPT với trạng thái bàn cờ
class ChessLLMEngine:
    # Khởi tạo mô hình ở chế độ đánh giá (eval), tự đọc model_config từ checkpoint và làm nóng nhân CUDA
    def __init__(
        self,
        checkpoint_path=Config.BEST_MODEL_PATH,
        vocab_path=Config.VOCAB_PATH,
        device=Config.DEVICE,
    ):
        self.device = device
        if not os.path.exists(vocab_path):
            fallback_vocab = os.path.join(Config.CHECKPOINT_DIR, "vocab.json")
            if os.path.exists(fallback_vocab):
                vocab_path = fallback_vocab

        self.tokenizer = ChessTokenizer.load(vocab_path)

        ckpt = None
        model_cfg = {
            "vocab_size": self.tokenizer.vocab_size,
            "context_length": Config.CONTEXT_LENGTH,
            "embed_dim": Config.EMBED_DIM,
            "num_heads": Config.NUM_HEADS,
            "num_layers": Config.NUM_LAYERS,
            "dropout": 0.0,
            "pad_id": self.tokenizer.pad_id,
        }

        if os.path.exists(checkpoint_path):
            ckpt = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            if isinstance(ckpt, dict) and "model_config" in ckpt:
                model_cfg.update(ckpt["model_config"])
                model_cfg["dropout"] = 0.0

        self.context_length = int(model_cfg["context_length"])
        self.model = ChessGPT(**model_cfg).to(self.device)

        if ckpt is not None:
            raw_state = (
                ckpt["model_state_dict"]
                if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                else ckpt
            )
            self.model.load_state_dict(raw_state, strict=True)

        self.model.eval()

        # Warm-up 1 bước suy luận ngay khi khởi tạo để nạp sẵn toàn bộ DLL của CUDA/cuDNN
        if "cuda" in str(self.device):
            torch.backends.cuda.enable_cudnn_sdp(False)
            with torch.no_grad():
                dummy_input = torch.tensor(
                    [[self.tokenizer.bos_id]], dtype=torch.long, device=self.device
                )
                self.model(dummy_input)

    # Chuyển chuỗi lịch sử nước đi UCI trên bàn cờ thành Tensor chỉ số Token kích thước (1, T)
    def _get_context_tensor(self, board: chess.Board):
        uci_history = [move.uci() for move in board.move_stack]
        token_ids = [self.tokenizer.bos_id] + [
            self.tokenizer.token_to_id[m]
            for m in uci_history
            if m in self.tokenizer.token_to_id
        ]
        if len(token_ids) > self.context_length:
            token_ids = token_ids[-self.context_length :]
        return torch.tensor([token_ids], dtype=torch.long, device=self.device)

    # Suy luận phân phối xác suất có điều chỉnh nhiệt độ (Temperature) và lọc Top-K nước đi hợp lệ
    @torch.no_grad()
    def get_top_legal_moves(self, board: chess.Board, top_k=3, temperature=1.0):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return []

        try:
            x = self._get_context_tensor(board)
            logits, _ = self.model(x)
            next_token_logits = logits[0, -1, :] / max(temperature, 1e-5)

            # Kỹ thuật Masked Softmax: gán -inf cho các nước đi trái luật trước khi chuẩn hóa xác suất Softmax
            legal_uci_map = {m.uci(): m for m in legal_moves}
            legal_mask = torch.full_like(next_token_logits, float("-inf"))
            valid_indices = []
            for uci_str, move_obj in legal_uci_map.items():
                if uci_str in self.tokenizer.token_to_id:
                    tid = self.tokenizer.token_to_id[uci_str]
                    logit_val = next_token_logits[tid]
                    if move_obj.promotion is not None:
                        board.push(move_obj)
                        is_mate = board.is_checkmate()
                        board.pop()
                        if is_mate:
                            logit_val = logit_val + 15.0
                        elif move_obj.promotion == chess.QUEEN:
                            logit_val = logit_val + 4.0
                        else:
                            logit_val = logit_val - 4.0
                    legal_mask[tid] = logit_val
                    valid_indices.append(tid)

            if valid_indices:
                probs = F.softmax(legal_mask, dim=-1)
                k = min(top_k, len(valid_indices))
                top_probs, top_ids = torch.topk(probs, k=k)

                results = []
                for prob, tid in zip(top_probs.tolist(), top_ids.tolist()):
                    uci_str = self.tokenizer.id_to_token[tid]
                    san_str = board.san(legal_uci_map[uci_str])
                    results.append((uci_str, san_str, float(prob)))
                return results
        except Exception:
            pass

        fallback_move = self._heuristic_fallback_move(board, legal_moves)
        return [(fallback_move.uci(), board.san(fallback_move), 1.0)]

    # Hàm lượng giá Heuristic cơ sở (ưu tiên chiếu hết, phong cấp Hậu, ăn quân MVV-LVA và kiểm soát trung tâm)
    @staticmethod
    def _heuristic_fallback_move(board: chess.Board, legal_moves: list):
        center_squares = {chess.E4, chess.D4, chess.E5, chess.D5}
        best_score = -999999.0
        best_candidates = []

        for move in legal_moves:
            score = 0.0
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)
                if victim is not None:
                    score += Config.PIECE_VALUES.get(victim.piece_type, 1.0) * 1000.0
                elif board.is_en_passant(move):
                    score += Config.PIECE_VALUES[chess.PAWN] * 1000.0
                if attacker:
                    score -= Config.PIECE_VALUES.get(attacker.piece_type, 1.0) * 100.0

            if move.promotion == chess.QUEEN:
                score += 8000.0
            if move.to_square in center_squares:
                score += 30.0

            board.push(move)
            if board.is_checkmate():
                board.pop()
                return move
            if board.is_check():
                score += 50.0
            board.pop()

            if score > best_score:
                best_score = score
                best_candidates = [move]
            elif score == best_score:
                best_candidates.append(move)

        return random.choice(best_candidates)


# Lớp điều khiển các Bot đối thủ tự động theo 3 cấp độ: RandomBot, GreedyBot và Stockfish (tùy chỉnh Elo)
class OpponentBot:
    def __init__(self, mode="greedy", stockfish_elo=1320, time_limit=0.05):
        self.mode = mode
        self.stockfish_elo = stockfish_elo
        self.time_limit = time_limit
        self.sf_engine = None
        if self.mode == "stockfish":
            sf_path = getattr(Config, "STOCKFISH_PATH", "")
            if not os.path.exists(sf_path):
                sf_path = shutil.which("stockfish")
            if sf_path:
                self.sf_engine = chess.engine.SimpleEngine.popen_uci(sf_path)
                self.sf_engine.configure(
                    {"UCI_LimitStrength": True, "UCI_Elo": int(stockfish_elo)}
                )

    def select_move(self, board: chess.Board):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None
        if self.mode == "random":
            return random.choice(legal_moves)
        if self.mode == "stockfish" and self.sf_engine is not None:
            try:
                return self.sf_engine.play(
                    board, chess.engine.Limit(time=self.time_limit)
                ).move
            except Exception:
                pass
        return ChessLLMEngine._heuristic_fallback_move(board, legal_moves)

    def close(self):
        if self.sf_engine is not None:
            try:
                self.sf_engine.quit()
            except Exception:
                pass
            self.sf_engine = None
