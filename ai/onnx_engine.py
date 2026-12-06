import os
import numpy as np
import chess
import onnxruntime as ort

from config import Config
from ai.tokenizer import ChessTokenizer


# Bộ máy suy luận nhẹ chạy bằng ONNX Runtime trên CPU (tốn < 250 MB RAM, dùng chung giao diện với ChessLLMEngine)
class ChessONNXEngine:
    def __init__(
        self,
        onnx_path: str = Config.ONNX_INT8_MODEL_PATH,
        vocab_path: str = Config.VOCAB_PATH,
        context_length: int = Config.CONTEXT_LENGTH,
        num_threads: int = 2,
    ):
        if not os.path.exists(onnx_path):
            if os.path.exists(Config.ONNX_MODEL_PATH):
                onnx_path = Config.ONNX_MODEL_PATH
            else:
                raise FileNotFoundError(f"Không tìm thấy file ONNX: {onnx_path}")

        if not os.path.exists(vocab_path):
            fallback_vocab = os.path.join(Config.CHECKPOINT_DIR, "vocab.json")
            if os.path.exists(fallback_vocab):
                vocab_path = fallback_vocab

        self.tokenizer = ChessTokenizer.load(vocab_path)
        self.context_length = context_length

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def _get_context_array(self, board: chess.Board) -> np.ndarray:
        uci_history = [move.uci() for move in board.move_stack]
        token_ids = [self.tokenizer.bos_id] + [
            self.tokenizer.token_to_id[m]
            for m in uci_history
            if m in self.tokenizer.token_to_id
        ]
        if len(token_ids) > self.context_length:
            token_ids = token_ids[-self.context_length :]
        return np.asarray([token_ids], dtype=np.int64)

    # Suy luận phân phối xác suất Masked Softmax cho Top-K nước đi hợp lệ
    def get_top_legal_moves(
        self, board: chess.Board, top_k: int = 3, temperature: float = 1.0
    ):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return []

        input_ids = self._get_context_array(board)
        logits = self.session.run(["logits"], {"input_ids": input_ids})[0]
        next_logits = logits[0, -1, :].astype(np.float64) / max(temperature, 1e-5)

        legal_uci_map = {m.uci(): m for m in legal_moves}
        valid_ids = []
        valid_scores = []

        for uci_str, move_obj in legal_uci_map.items():
            tid = self.tokenizer.token_to_id.get(uci_str)
            if tid is None:
                continue
            val = float(next_logits[tid])
            if move_obj.promotion is not None:
                board.push(move_obj)
                is_mate = board.is_checkmate()
                board.pop()
                if is_mate:
                    val += 15.0
                elif move_obj.promotion == chess.QUEEN:
                    val += 4.0
                else:
                    val -= 4.0
            valid_ids.append(tid)
            valid_scores.append(val)

        if not valid_ids:
            m = legal_moves[0]
            return [(m.uci(), board.san(m), 1.0)]

        scores_arr = np.asarray(valid_scores, dtype=np.float64)
        scores_arr -= np.max(scores_arr)
        exp_scores = np.exp(scores_arr)
        probs = exp_scores / np.sum(exp_scores)

        k = min(top_k, len(valid_ids))
        top_local_idxs = np.argsort(probs)[::-1][:k]

        results = []
        for l_idx in top_local_idxs:
            tid = valid_ids[int(l_idx)]
            uci_str = self.tokenizer.id_to_token[tid]
            san_str = board.san(legal_uci_map[uci_str])
            results.append((uci_str, san_str, float(probs[int(l_idx)])))
        return results
