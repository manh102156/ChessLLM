import argparse
import json
import math
import os
import time
import numpy as np
from tqdm import tqdm

from config import Config
from ai.tokenizer import ChessTokenizer


# Tạo danh sách chỉ số ván cờ cố định theo seed từ tập Test memmap
def sample_test_game_indices(num_total_games: int, max_games: int, seed: int) -> np.ndarray:
    if max_games <= 0 or max_games >= num_total_games:
        return np.arange(num_total_games, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(num_total_games, size=max_games, replace=False))


# Tính log-softmax ổn định số học và tích lũy Loss/Top-k theo toàn bộ và theo 3 giai đoạn (ply)
def accumulate_sequence_metrics(logits_seq: np.ndarray, targets: np.ndarray, stats: dict):
    logits_f64 = logits_seq.astype(np.float64, copy=False)
    max_l = np.max(logits_f64, axis=-1, keepdims=True)
    shifted = logits_f64 - max_l
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1)) + max_l.squeeze(-1)

    seq_len = len(targets)
    row_idx = np.arange(seq_len)
    target_logits = logits_f64[row_idx, targets]
    nll = log_sum_exp - target_logits

    top5_idx = np.argpartition(logits_f64, -5, axis=-1)[:, -5:]
    top5_vals = logits_f64[row_idx[:, None], top5_idx]
    order = np.argsort(top5_vals, axis=-1)[:, ::-1]
    top5_sorted = top5_idx[row_idx[:, None], order]

    hit1 = top5_sorted[:, 0] == targets
    hit3 = np.any(top5_sorted[:, :3] == targets[:, None], axis=-1)
    hit5 = np.any(top5_sorted == targets[:, None], axis=-1)

    stats["overall"]["nll_sum"] += float(np.sum(nll))
    stats["overall"]["top1"] += int(np.sum(hit1))
    stats["overall"]["top3"] += int(np.sum(hit3))
    stats["overall"]["top5"] += int(np.sum(hit5))
    stats["overall"]["tokens"] += int(seq_len)

    # Phân tách theo ply thực tế của nước đi (target tại vị trí 0 là ply 1)
    plies = np.arange(1, seq_len + 1)
    phase_masks = {
        "opening_1_20": plies <= 20,
        "middlegame_21_60": (plies >= 21) & (plies <= 60),
        "endgame_61_plus": plies >= 61,
    }
    for phase_name, mask in phase_masks.items():
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        bucket = stats["by_phase"][phase_name]
        bucket["nll_sum"] += float(np.sum(nll[mask]))
        bucket["top1"] += int(np.sum(hit1[mask]))
        bucket["top3"] += int(np.sum(hit3[mask]))
        bucket["top5"] += int(np.sum(hit5[mask]))
        bucket["tokens"] += cnt


# Khởi tạo bộ đếm thống kê tổng và theo 3 giai đoạn ván cờ
def init_stats_bucket() -> dict:
    def _empty():
        return {"nll_sum": 0.0, "top1": 0, "top3": 0, "top5": 0, "tokens": 0}

    return {
        "overall": _empty(),
        "by_phase": {
            "opening_1_20": _empty(),
            "middlegame_21_60": _empty(),
            "endgame_61_plus": _empty(),
        },
    }


# Chuyển bộ đếm thô sang chỉ số Loss, Perplexity và Top-k (%)
def finalize_stats(stats: dict, elapsed_sec: float, num_games: int) -> dict:
    def _summarize(b: dict) -> dict:
        n = max(b["tokens"], 1)
        loss = b["nll_sum"] / n
        return {
            "tokens": b["tokens"],
            "loss": round(loss, 4),
            "perplexity": round(math.exp(min(loss, 20.0)), 3),
            "top1_acc": round((b["top1"] / n) * 100.0, 2),
            "top3_acc": round((b["top3"] / n) * 100.0, 2),
            "top5_acc": round((b["top5"] / n) * 100.0, 2),
        }

    return {
        "games_evaluated": num_games,
        "elapsed_sec": round(elapsed_sec, 2),
        "avg_ms_per_game": round((elapsed_sec * 1000.0) / max(num_games, 1), 2),
        "overall": _summarize(stats["overall"]),
        "by_phase": {k: _summarize(v) for k, v in stats["by_phase"].items()},
    }


# Đánh giá mô hình ONNX INT8 trên tập Test memmap (suy luận 1 lượt nguyên ván)
def evaluate_onnx_int8(
    memmap_tokens: np.memmap,
    offsets: np.ndarray,
    game_indices: np.ndarray,
    onnx_path: str,
    context_length: int,
    eos_id: int,
    pad_id: int,
    num_threads: int = 4,
) -> dict:
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    stats = init_stats_bucket()
    t0 = time.perf_counter()
    for g_idx in tqdm(game_indices, desc="Eval ONNX INT8 (Test)"):
        start = int(offsets[g_idx])
        end = int(offsets[g_idx + 1])
        seq = memmap_tokens[start:end].astype(np.int64)
        if len(seq) < 2:
            continue
        seq = seq[: context_length + 1]
        x = seq[:-1][None, :]
        y = seq[1:]
        valid_mask = (y != pad_id) & (y != eos_id)
        if not np.any(valid_mask):
            continue

        logits = session.run(["logits"], {"input_ids": x})[0][0]
        accumulate_sequence_metrics(logits[valid_mask], y[valid_mask], stats)

    return finalize_stats(stats, time.perf_counter() - t0, len(game_indices))


# Đánh giá mô hình PyTorch FP32 trên cùng tập mẫu Test để đối chiếu suy giảm lượng tử hóa
def evaluate_pytorch_fp32(
    memmap_tokens: np.memmap,
    offsets: np.ndarray,
    game_indices: np.ndarray,
    checkpoint_path: str,
    vocab_path: str,
    context_length: int,
    eos_id: int,
    pad_id: int,
    device: str,
) -> dict:
    import torch
    from ai.engine import ChessLLMEngine

    engine = ChessLLMEngine(
        checkpoint_path=checkpoint_path, vocab_path=vocab_path, device=device
    )
    stats = init_stats_bucket()
    t0 = time.perf_counter()

    with torch.no_grad():
        for g_idx in tqdm(game_indices, desc=f"Eval PyTorch FP32 ({device})"):
            start = int(offsets[g_idx])
            end = int(offsets[g_idx + 1])
            seq = memmap_tokens[start:end].astype(np.int64)
            if len(seq) < 2:
                continue
            seq = seq[: context_length + 1]
            x = torch.from_numpy(seq[:-1].copy()).unsqueeze(0).to(device)
            y = seq[1:]
            valid_mask = (y != pad_id) & (y != eos_id)
            if not np.any(valid_mask):
                continue

            logits, _ = engine.model(x)
            logits_np = logits[0].detach().cpu().numpy()
            accumulate_sequence_metrics(logits_np[valid_mask], y[valid_mask], stats)

    return finalize_stats(stats, time.perf_counter() - t0, len(game_indices))


# Điểm vào CLI đo đối chiếu FP32 vs ONNX INT8 và phân rã Top-k theo giai đoạn ván cờ
def main():
    parser = argparse.ArgumentParser(
        description="Đo suy giảm lượng tử hóa INT8 vs FP32 và tách Top-1 theo giai đoạn (ply) trên tập Test."
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=2000,
        help="Số ván Test lấy mẫu (0 = chạy toàn bộ 45,000 ván)",
    )
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--skip-fp32",
        action="store_true",
        help="Chỉ đo ONNX INT8 (bỏ qua PyTorch FP32)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(Config.BENCHMARKS_DIR, "quant_and_phase_eval.json"),
    )
    args = parser.parse_args()

    Config.ensure_dirs()
    tokens_path = os.path.join(Config.PROCESSED_DIR, "test_tokens.bin")
    offsets_path = os.path.join(Config.PROCESSED_DIR, "test_offsets.npy")
    if not (os.path.exists(tokens_path) and os.path.exists(offsets_path)):
        raise FileNotFoundError(
            f"Không tìm thấy test_tokens.bin / test_offsets.npy trong '{Config.PROCESSED_DIR}'."
        )

    vocab_path = Config.VOCAB_PATH
    if not os.path.exists(vocab_path):
        vocab_path = os.path.join(Config.CHECKPOINT_DIR, "vocab.json")
    tokenizer = ChessTokenizer.load(vocab_path)

    offsets = np.load(offsets_path)
    total_games = len(offsets) - 1
    memmap_tokens = np.memmap(
        tokens_path, dtype=np.uint16, mode="r", shape=(int(offsets[-1]),)
    )
    game_indices = sample_test_game_indices(total_games, args.max_games, args.seed)
    print(
        f"[Test Sample] Chọn {len(game_indices):,} / {total_games:,} ván Test (seed={args.seed}, exclude <EOS>/<PAD>)."
    )

    int8_res = evaluate_onnx_int8(
        memmap_tokens=memmap_tokens,
        offsets=offsets,
        game_indices=game_indices,
        onnx_path=Config.ONNX_INT8_MODEL_PATH,
        context_length=Config.CONTEXT_LENGTH,
        eos_id=tokenizer.eos_id,
        pad_id=tokenizer.pad_id,
        num_threads=args.threads,
    )

    fp32_res = None
    quant_delta = None
    if not args.skip_fp32 and os.path.exists(Config.BEST_MODEL_PATH):
        fp32_res = evaluate_pytorch_fp32(
            memmap_tokens=memmap_tokens,
            offsets=offsets,
            game_indices=game_indices,
            checkpoint_path=Config.BEST_MODEL_PATH,
            vocab_path=vocab_path,
            context_length=Config.CONTEXT_LENGTH,
            eos_id=tokenizer.eos_id,
            pad_id=tokenizer.pad_id,
            device=Config.DEVICE,
        )
        quant_delta = {
            "loss_diff": round(int8_res["overall"]["loss"] - fp32_res["overall"]["loss"], 4),
            "ppl_diff": round(
                int8_res["overall"]["perplexity"] - fp32_res["overall"]["perplexity"], 3
            ),
            "top1_diff_pct": round(
                int8_res["overall"]["top1_acc"] - fp32_res["overall"]["top1_acc"], 2
            ),
            "top3_diff_pct": round(
                int8_res["overall"]["top3_acc"] - fp32_res["overall"]["top3_acc"], 2
            ),
            "top5_diff_pct": round(
                int8_res["overall"]["top5_acc"] - fp32_res["overall"]["top5_acc"], 2
            ),
        }

    report = {
        "seed": args.seed,
        "total_test_games": total_games,
        "games_evaluated": len(game_indices),
        "onnx_int8": int8_res,
        "pytorch_fp32": fp32_res,
        "quantization_delta_int8_minus_fp32": quant_delta,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("\n=== KẾT QUẢ TỔNG HỢP (OVERALL) ===")
    if fp32_res:
        o = fp32_res["overall"]
        print(
            f"PyTorch FP32 : Loss={o['loss']:.4f} | PPL={o['perplexity']:.3f} | "
            f"Top1={o['top1_acc']:.2f}% | Top3={o['top3_acc']:.2f}% | Top5={o['top5_acc']:.2f}%"
        )
    o8 = int8_res["overall"]
    print(
        f"ONNX INT8    : Loss={o8['loss']:.4f} | PPL={o8['perplexity']:.3f} | "
        f"Top1={o8['top1_acc']:.2f}% | Top3={o8['top3_acc']:.2f}% | Top5={o8['top5_acc']:.2f}%"
    )
    if quant_delta:
        print(
            f"Delta (INT8-FP32): Loss={quant_delta['loss_diff']:+.4f} | "
            f"PPL={quant_delta['ppl_diff']:+.3f} | Top1={quant_delta['top1_diff_pct']:+.2f}%"
        )

    print("\n=== TÁCH ĐỘ CHÍNH XÁC THEO GIAI ĐOẠN (ONNX INT8) ===")
    for phase_key, label in (
        ("opening_1_20", "Khai cuộc (ply 1-20)   "),
        ("middlegame_21_60", "Trung cuộc (ply 21-60) "),
        ("endgame_61_plus", "Tàn cuộc (ply 61+)     "),
    ):
        p = int8_res["by_phase"][phase_key]
        print(
            f"{label}: Tokens={p['tokens']:,} | Loss={p['loss']:.4f} | "
            f"Top1={p['top1_acc']:.2f}% | Top3={p['top3_acc']:.2f}% | Top5={p['top5_acc']:.2f}%"
        )
    print(f"\nĐã lưu báo cáo tại: {args.out}")


if __name__ == "__main__":
    main()
