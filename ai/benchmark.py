import os
import re
import math
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import chess
from tqdm import tqdm

from config import Config
from ai.engine import ChessLLMEngine, OpponentBot
from game.tactical_ai import select_tactical_move


# Đánh giá hàm mất mát Cross-Entropy, độ bối rối (Perplexity) và độ chính xác Top-K trên tập dữ liệu
def evaluate_on_loader(model, dataloader, tokenizer, device, desc="Eval"):
    model.eval()
    total_loss, total_tokens, total_move_tokens = 0.0, 0, 0
    correct_top1, correct_top3, correct_top5 = 0, 0, 0

    eos_id, pad_id = tokenizer.eos_id, tokenizer.pad_id
    use_cuda = "cuda" in str(device)

    with torch.no_grad():
        for x, y in tqdm(dataloader, desc=desc, leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type="cuda" if use_cuda else "cpu", enabled=use_cuda
            ):
                logits, _ = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, model.vocab_size),
                    y.view(-1),
                    ignore_index=pad_id,
                    reduction="sum",
                )

            # Tạo mặt nạ loại bỏ các token đệm (<PAD>) và kết thúc (<EOS>) khi thống kê tỷ lệ đoán đúng nước đi
            valid_mask = (y != pad_id) & (y != eos_id)
            num_valid = valid_mask.sum().item()
            if num_valid == 0:
                continue

            total_loss += loss.item()
            total_tokens += (y != pad_id).sum().item()
            total_move_tokens += num_valid

            # So khớp nhãn nước đi thực tế của Đại kiện tướng với Top-1, Top-3 và Top-5 dự đoán từ mô hình
            _, top5_indices = torch.topk(logits, k=5, dim=-1)
            matches = (top5_indices == y.unsqueeze(-1)) & valid_mask.unsqueeze(-1)
            correct_top1 += matches[:, :, :1].any(dim=-1).sum().item()
            correct_top3 += matches[:, :, :3].any(dim=-1).sum().item()
            correct_top5 += matches[:, :, :5].any(dim=-1).sum().item()

    avg_loss = total_loss / max(total_tokens, 1)
    return {
        "loss": round(avg_loss, 4),
        "perplexity": round(math.exp(min(avg_loss, 20.0)), 2),
        "top1_acc": round((correct_top1 / max(total_move_tokens, 1)) * 100.0, 2),
        "top3_acc": round((correct_top3 / max(total_move_tokens, 1)) * 100.0, 2),
        "top5_acc": round((correct_top5 / max(total_move_tokens, 1)) * 100.0, 2),
    }


# Đo tỷ lệ tự sinh nước đi hợp lệ tự nhiên (Unmasked) và độ chính xác sau khi lọc (Masked) theo lô (Batched)
@torch.no_grad()
def evaluate_legal_move_rate(
    model,
    test_games,
    tokenizer,
    device,
    max_positions=2500,
    batch_size=Config.BATCH_SIZE,
):
    model.eval()
    checked_positions, raw_legal_count = 0, 0
    masked_top1_correct, masked_top3_correct, masked_top5_correct = 0, 0, 0
    use_cuda = "cuda" in str(device)
    pad_id = tokenizer.pad_id

    batch_inputs, batch_meta = [], []
    pbar = tqdm(total=max_positions, desc="Legal Move Rate", leave=False)

    # Suy luận theo lô (Batched Inference) kiểm tra tỷ lệ hợp lệ tự nhiên (Unmasked) và độ chính xác có lọc (Masked)
    def flush_batch():
        nonlocal raw_legal_count, masked_top1_correct, masked_top3_correct, masked_top5_correct
        if not batch_inputs:
            return
        max_len = max(len(seq) for seq in batch_inputs)
        padded = [seq + [pad_id] * (max_len - len(seq)) for seq in batch_inputs]
        x = torch.tensor(padded, dtype=torch.long, device=device)

        with torch.amp.autocast(
            device_type="cuda" if use_cuda else "cpu", enabled=use_cuda
        ):
            logits, _ = model(x)

        for i, (last_idx, target_uci, legal_uci_set) in enumerate(batch_meta):
            next_logits = logits[i, last_idx, :]
            raw_pred_uci = tokenizer.id_to_token.get(
                int(torch.argmax(next_logits).item()), ""
            )
            if raw_pred_uci in legal_uci_set:
                raw_legal_count += 1

            legal_mask = torch.full_like(next_logits, float("-inf"))
            for uci_m in legal_uci_set:
                tid = tokenizer.token_to_id.get(uci_m)
                if tid is not None:
                    legal_mask[tid] = next_logits[tid]

            k = min(5, len(legal_uci_set))
            if k > 0:
                _, topk_ids = torch.topk(legal_mask, k=k)
                topk_ucis = [tokenizer.id_to_token[idx.item()] for idx in topk_ids]
                if topk_ucis[0] == target_uci:
                    masked_top1_correct += 1
                if target_uci in topk_ucis[:3]:
                    masked_top3_correct += 1
                if target_uci in topk_ucis[:5]:
                    masked_top5_correct += 1

        batch_inputs.clear()
        batch_meta.clear()

    # Lấy mẫu ngắt quãng các thế cờ từ tập Test và tái tạo trạng thái bàn cờ để thu thập tập nước đi hợp lệ
    for game_ids in test_games:
        if checked_positions >= max_positions:
            break

        move_token_ids = [
            tid
            for tid in game_ids[1:]
            if tid not in (tokenizer.pad_id, tokenizer.eos_id)
        ]
        if len(move_token_ids) < 6:
            continue

        step_stride = max(1, len(move_token_ids) // 5)
        board = chess.Board()
        sample_steps = set(range(0, len(move_token_ids) - 1, step_stride))

        for t, tid in enumerate(move_token_ids[:-1]):
            if t in sample_steps and not board.is_game_over():
                target_uci = tokenizer.id_to_token.get(tid, "")
                input_ids = ([tokenizer.bos_id] + move_token_ids[:t])[
                    -Config.CONTEXT_LENGTH :
                ]
                legal_uci_set = {m.uci() for m in board.legal_moves}

                batch_inputs.append(input_ids)
                batch_meta.append((len(input_ids) - 1, target_uci, legal_uci_set))
                checked_positions += 1
                pbar.update(1)

                if len(batch_inputs) >= batch_size:
                    flush_batch()
                if checked_positions >= max_positions:
                    break

            try:
                board.push_uci(tokenizer.id_to_token.get(tid, ""))
            except Exception:
                break

    flush_batch()
    pbar.close()

    return {
        "evaluated_positions": checked_positions,
        "raw_legal_move_rate": round(
            (raw_legal_count / max(checked_positions, 1)) * 100.0, 2
        ),
        "masked_top1_acc": round(
            (masked_top1_correct / max(checked_positions, 1)) * 100.0, 2
        ),
        "masked_top3_acc": round(
            (masked_top3_correct / max(checked_positions, 1)) * 100.0, 2
        ),
        "masked_top5_acc": round(
            (masked_top5_correct / max(checked_positions, 1)) * 100.0, 2
        ),
    }


# Đánh giá tỷ lệ hoàn thành ván cờ và kết quả Thắng/Hòa/Thua trước Bot đối thủ (Random / Greedy / Stockfish)
def run_match_benchmark(
    engine: ChessLLMEngine, bot_mode="random", num_games=20, max_plies=160
):
    bot = OpponentBot(mode=bot_mode)
    if bot_mode == "stockfish" and bot.sf_engine is None:
        return None

    wins, draws, losses, completed_games, total_plies = 0, 0, 0, 0, 0
    try:
        for g_idx in tqdm(
            range(num_games), desc=f"Vs {bot_mode.capitalize()}", leave=False
        ):
            board = chess.Board()
            llm_color = chess.WHITE if (g_idx % 2 == 0) else chess.BLACK

            while not board.is_game_over() and len(board.move_stack) < max_plies:
                move = (
                    select_tactical_move(board, engine)
                    if board.turn == llm_color
                    else bot.select_move(board)
                )
                if move is None or move not in board.legal_moves:
                    break
                board.push(move)

            completed_games += 1
            total_plies += len(board.move_stack)

            # Phân định Thắng/Hòa/Thua theo kết cục bàn cờ hoặc theo chênh lệch điểm quân cờ nếu chạm giới hạn lượt
            result = board.result()
            if result == "1-0":
                wins += 1 if llm_color == chess.WHITE else 0
                losses += 1 if llm_color == chess.BLACK else 0
            elif result == "0-1":
                wins += 1 if llm_color == chess.BLACK else 0
                losses += 1 if llm_color == chess.WHITE else 0
            else:
                w_mat = sum(
                    len(board.pieces(pt, chess.WHITE)) * val
                    for pt, val in Config.PIECE_VALUES.items()
                )
                b_mat = sum(
                    len(board.pieces(pt, chess.BLACK)) * val
                    for pt, val in Config.PIECE_VALUES.items()
                )
                diff = (w_mat - b_mat) if llm_color == chess.WHITE else (b_mat - w_mat)
                if diff >= 3.0:
                    wins += 1
                elif diff <= -3.0:
                    losses += 1
                else:
                    draws += 1
    finally:
        bot.close()

    return {
        "opponent": (
            "Stockfish (1320)"
            if bot_mode == "stockfish"
            else f"{bot_mode.capitalize()} Bot"
        ),
        "games": num_games,
        "completion_rate": round((completed_games / max(num_games, 1)) * 100.0, 1),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_rate": round(((wins + 0.5 * draws) / max(num_games, 1)) * 100.0, 1),
        "avg_plies": round(total_plies / max(num_games, 1), 1),
    }


# Kết xuất biểu đồ hội tụ Cross-Entropy Loss và bảng chỉ số đánh giá Benchmark ra file ảnh bằng OpenCV
def draw_benchmark_chart_opencv(
    history,
    test_metrics,
    legal_metrics,
    match_random,
    match_greedy,
    match_stockfish=None,
):
    W, H = 1100, 565
    canvas = np.full((H, W, 3), (30, 34, 42), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c_cyan, c_green, c_blue, c_text = (
        (90, 220, 255),
        (100, 240, 130),
        (80, 170, 255),
        (235, 235, 235),
    )

    def put_text(text, pos, scale, color, thick=1):
        cv2.putText(canvas, text, pos, font, scale, color, thick, cv2.LINE_AA)

    put_text("Chess-LLM - Training & Benchmark Report", (30, 42), 0.88, c_cyan, 2)
    cv2.line(canvas, (30, 56), (W - 30, 56), (80, 90, 110), 1)

    # Khung Biểu đồ bên trái
    px1, py1, px2, py2 = 65, 98, 735, 518
    cv2.rectangle(canvas, (px1, py1), (px2, py2), (42, 48, 60), -1)
    cv2.rectangle(canvas, (px1, py1), (px2, py2), (110, 120, 140), 1)

    left_title = "Cross-Entropy Loss per Epoch"
    (lt_w, _), _ = cv2.getTextSize(left_title, font, 0.6, 1)
    put_text(
        left_title, (px1 + (px2 - px1 - lt_w) // 2, py1 - 10), 0.6, (230, 230, 230)
    )

    train_losses, val_losses = history["train_loss"], history["val_loss"]
    epochs = len(train_losses)

    if epochs > 0:
        all_vals = train_losses + val_losses
        y_step = 0.50
        min_v = max(0.0, math.floor((min(all_vals) - 0.15) / y_step) * y_step)
        max_v = max(min_v + 1.0, math.ceil((max(all_vals) + 0.15) / y_step) * y_step)
        num_y_ticks = int(round((max_v - min_v) / y_step))

        plot_top, plot_bottom = py1 + 40, py2 - 20
        plot_left, plot_right = px1 + 26, px2 - 46
        plot_w, plot_h = plot_right - plot_left, plot_bottom - plot_top

        def to_pt(ep_idx, loss_val):
            x = int(round(plot_left + plot_w * (ep_idx / max(1, epochs - 1))))
            y = int(
                round(
                    plot_bottom
                    - plot_h * ((loss_val - min_v) / max(1e-5, max_v - min_v))
                )
            )
            return (x, y)

        # Vẽ lưới ngang và nhãn trục Y
        for i in range(num_y_ticks + 1):
            val = min_v + i * y_step
            y_pos = to_pt(0, val)[1]
            is_major = abs(val - round(val)) < 1e-3
            grid_col = (72, 82, 98) if is_major else (52, 58, 72)
            txt_col = (220, 225, 235) if is_major else (165, 172, 185)
            cv2.line(canvas, (px1 + 1, y_pos), (px2 - 1, y_pos), grid_col, 1)
            put_text(f"{val:.2f}", (px1 - 46, y_pos + 5), 0.44, txt_col)

        x_step = (
            1
            if epochs <= 10
            else (2 if epochs <= 16 else max(2, round((epochs - 1) / 6)))
        )
        tick_indices = list(range(0, epochs, x_step))
        if (epochs - 1) not in tick_indices:
            if len(tick_indices) > 1 and (epochs - 1) - tick_indices[-1] < x_step * 0.5:
                tick_indices[-1] = epochs - 1
            else:
                tick_indices.append(epochs - 1)
        tick_set = set(tick_indices)

        # Vẽ lưới dọc tại các mốc Epoch
        for idx in tick_indices:
            tx, _ = to_pt(idx, min_v)
            cv2.line(canvas, (tx, plot_top), (tx, py2 - 1), (55, 62, 76), 1)

        # Vẽ đường gấp khúc và các nút tròn Train / Val Loss
        for i in range(1, epochs):
            cv2.line(
                canvas,
                to_pt(i - 1, train_losses[i - 1]),
                to_pt(i, train_losses[i]),
                c_green,
                2,
                cv2.LINE_AA,
            )
            cv2.line(
                canvas,
                to_pt(i - 1, val_losses[i - 1]),
                to_pt(i, val_losses[i]),
                c_blue,
                2,
                cv2.LINE_AA,
            )

        for i in range(epochs):
            pt_tr, pt_va = to_pt(i, train_losses[i]), to_pt(i, val_losses[i])
            cv2.circle(canvas, pt_tr, 4, c_green, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt_va, 4, c_blue, -1, cv2.LINE_AA)
            if i in tick_set:
                lbl = f"E{i+1}"
                (tw, _), _ = cv2.getTextSize(lbl, font, 0.44, 1)
                put_text(lbl, (pt_tr[0] - tw // 2, py2 + 20), 0.44, (195, 200, 210))

        # Hiển thị trực tiếp giá trị số tại Epoch cuối
        end_tr_pt, end_va_pt = to_pt(epochs - 1, train_losses[-1]), to_pt(
            epochs - 1, val_losses[-1]
        )
        tr_y, va_y = end_tr_pt[1], end_va_pt[1]
        if abs(tr_y - va_y) < 14:
            tr_y, va_y = tr_y - 6, va_y + 6
        put_text(f"{train_losses[-1]:.2f}", (end_tr_pt[0] + 7, tr_y + 4), 0.42, c_green)
        put_text(f"{val_losses[-1]:.2f}", (end_va_pt[0] + 7, va_y + 4), 0.42, c_blue)

        # Chú giải (Legend)
        for lx, label, col in [
            (px1 + 24, "Train Loss", c_green),
            (px1 + 150, "Val Loss", c_blue),
        ]:
            cv2.circle(canvas, (lx, py1 + 20), 5, col, -1, cv2.LINE_AA)
            put_text(label, (lx + 14, py1 + 25), 0.48, col)

    # Khung Số liệu bên phải
    rx1, ry1, rx2, ry2 = 755, 98, W - 30, 518
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (42, 48, 60), -1)
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (110, 120, 140), 1)

    right_title = "Test Accuracy & Benchmark"
    (rt_w, _), _ = cv2.getTextSize(right_title, font, 0.58, 1)
    put_text(
        right_title, (rx1 + (rx2 - rx1 - rt_w) // 2, ry1 - 10), 0.58, (230, 230, 230)
    )

    c_hi = (120, 250, 150)
    lines = [
        ("1. Deep Learning Test Set Metrics:", c_cyan),
        (f" - Test Cross-Entropy Loss: {test_metrics['loss']:.4f}", c_text),
        (f" - Perplexity: {test_metrics['perplexity']:.2f}", c_text),
        (
            f" - Natural Legal Move Rate: {legal_metrics['raw_legal_move_rate']:.2f}%",
            c_hi,
        ),
        (f" - Top-1 Move Accuracy (GM): {legal_metrics['masked_top1_acc']:.2f}%", c_hi),
        (
            f" - Top-3 Hint Accuracy (GM): {legal_metrics['masked_top3_acc']:.2f}%",
            c_text,
        ),
        (
            f" - Top-5 Move Accuracy (GM): {legal_metrics['masked_top5_acc']:.2f}%",
            c_text,
        ),
        ("", (200, 200, 200)),
        ("2. Full-Game Match Benchmark:", c_cyan),
    ]

    match_entries = [
        (f"Random Bot ({match_random['games']} games)", match_random),
        (f"Greedy Bot ({match_greedy['games']} games)", match_greedy),
    ]
    if match_stockfish is not None:
        match_entries.append(
            (f"Stockfish 1320 ({match_stockfish['games']}g)", match_stockfish)
        )

    for label, m in match_entries:
        lines.extend(
            [
                (f" - Vs {label}: {m['completion_rate']:.0f}% done", c_text),
                (
                    f"   W: {m['wins']} / D: {m['draws']} / L: {m['losses']} (Score: {m['score_rate']}%)",
                    c_hi,
                ),
            ]
        )

    line_step = 27 if match_stockfish is not None else 30
    y_cursor = ry1 + 32
    for text, color in lines:
        if text:
            put_text(text, (rx1 + 12, y_cursor), 0.45, color)
        y_cursor += line_step

    os.makedirs(Config.BENCHMARK_PLOTS_DIR, exist_ok=True)
    existing_nums = [
        int(m.group(1))
        for f in os.listdir(Config.BENCHMARK_PLOTS_DIR)
        if (m := re.match(r"^training_benchmark_plot_(\d+)\.png$", f))
    ]
    next_idx = max(existing_nums, default=0) + 1
    save_path = os.path.join(
        Config.BENCHMARK_PLOTS_DIR, f"training_benchmark_plot_{next_idx}.png"
    )
    cv2.imwrite(save_path, canvas)
