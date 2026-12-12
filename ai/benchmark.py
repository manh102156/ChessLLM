import os
import re
import math
import json
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

from config import Config

# Đánh giá hàm mất mát Cross-Entropy, Perplexity và độ chính xác Top-K trên tập dữ liệu
def evaluate_on_loader(model, dataloader, tokenizer, device, desc="Eval"):
    from tqdm import tqdm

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

            valid_mask = (y != pad_id) & (y != eos_id)
            num_valid = valid_mask.sum().item()
            if num_valid == 0:
                continue

            total_loss += loss.item()
            total_tokens += (y != pad_id).sum().item()
            total_move_tokens += num_valid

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

# Đo tỷ lệ sinh nước đi hợp lệ tự nhiên (Unmasked) và độ chính xác có mặt nạ (Masked Softmax)
def evaluate_legal_move_rate(
    model,
    test_games,
    tokenizer,
    device,
    max_positions=2500,
    batch_size=Config.BATCH_SIZE,
):
    import chess
    from tqdm import tqdm

    model.eval()
    checked_positions, raw_legal_count = 0, 0
    masked_top1_correct, masked_top3_correct, masked_top5_correct = 0, 0, 0
    use_cuda = "cuda" in str(device)
    pad_id = tokenizer.pad_id

    batch_inputs, batch_meta = [], []
    pbar = tqdm(total=max_positions, desc="Legal Move Rate", leave=False)

    # Suy luận theo lô để tính xác suất hợp lệ tự nhiên và Top-K sau Masked Softmax
    def flush_batch():
        nonlocal raw_legal_count, masked_top1_correct, masked_top3_correct, masked_top5_correct
        if not batch_inputs:
            return
        max_len = max(len(seq) for seq in batch_inputs)
        padded = [seq + [pad_id] * (max_len - len(seq)) for seq in batch_inputs]
        x = torch.tensor(padded, dtype=torch.long, device=device)

        with torch.no_grad(), torch.amp.autocast(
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

# Đánh giá kết quả thi đấu thực tế trước các đối thủ Bot cơ sở
def run_match_benchmark(
    engine, bot_mode="random", num_games=20, max_plies=160
):
    import chess
    from tqdm import tqdm
    from ai.engine import OpponentBot
    from game.tactical_ai import select_tactical_move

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

# Vẽ đoạn thẳng nét đứt rõ ràng trên nền sáng để dễ phân biệt khi in đen trắng
def _draw_dashed_line(canvas, p1, p2, color, thickness=2, dash_len=8, gap_len=5):
    import cv2

    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1e-3:
        return
    dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
    cur = 0.0
    while cur < dist:
        nxt = min(dist, cur + dash_len)
        sp = (int(round(x1 + dx * cur)), int(round(y1 + dy * cur)))
        ep = (int(round(x1 + dx * nxt)), int(round(y1 + dy * nxt)))
        cv2.line(canvas, sp, ep, color, thickness, cv2.LINE_AA)
        cur += dash_len + gap_len

# Chuẩn hóa tên hiển thị của các tệp benchmark JSON cho biểu đồ báo cáo
def _format_benchmark_label(stem: str) -> str:
    known = {
        "02_phase2_v1_python_3ply": "Phase 2 v1 (Python 3-ply)",
        "03_phase2_v2_python_pesto": "Phase 2 v2 (Python PeSTO)",
        "04_phase2_v3_cpp_hybrid": "Phase 2 v3 (C++ Hybrid)",
        "05_ablation_pure_llm": "Ablation: Pure ChessGPT",
        "06_ablation_pure_search": "Ablation: Pure C++ Search",
        "08_ablation_llm_guarded": "Ablation: ChessGPT + Guardrail",
    }
    if stem in known:
        return known[stem]
    cleaned = re.sub(r"^\d+_", "", stem).replace("_", " ").strip()
    return cleaned.title()

# Kết xuất biểu đồ hội tụ Loss và bảng chỉ số đánh giá nền sáng chuẩn in báo cáo
def draw_benchmark_chart_opencv(
    history,
    test_metrics,
    legal_metrics,
    match_random=None,
    match_greedy=None,
    match_stockfish=None,
    model_meta=None,
    out_dir=None,
    filename=None,
):
    import cv2

    W, H = 1140, 560
    canvas = np.full((H, W, 3), (255, 255, 255), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    c_title = (35, 40, 50)
    c_border = (175, 182, 194)
    c_panel = (248, 249, 251)
    c_grid_major = (205, 212, 222)
    c_grid_minor = (228, 232, 238)
    c_text = (30, 35, 42)
    c_muted = (95, 102, 114)
    c_train = (121, 78, 31)
    c_val = (43, 57, 192)
    c_accent = (45, 115, 58)

    def put_text(text, pos, scale, color, thick=1):
        cv2.putText(canvas, text, pos, font, scale, color, thick, cv2.LINE_AA)

    put_text("ChessLLM - Training Convergence & Test Evaluation", (32, 42), 0.84, c_title, 2)
    cv2.line(canvas, (32, 58), (W - 32, 58), c_border, 1)

    px1, py1, px2, py2 = 72, 100, 745, 512
    cv2.rectangle(canvas, (px1, py1), (px2, py2), c_panel, -1)
    cv2.rectangle(canvas, (px1, py1), (px2, py2), c_border, 1)

    left_title = "Cross-Entropy Loss per Epoch"
    (lt_w, _), _ = cv2.getTextSize(left_title, font, 0.58, 1)
    put_text(left_title, (px1 + (px2 - px1 - lt_w) // 2, py1 - 12), 0.58, c_title, 1)

    train_losses = history.get("train_loss", [])
    val_losses = history.get("val_loss", [])
    epochs = min(len(train_losses), len(val_losses))

    if epochs > 0:
        all_vals = train_losses[:epochs] + val_losses[:epochs]
        y_step = 0.50
        min_v = max(0.0, math.floor((min(all_vals) - 0.15) / y_step) * y_step)
        max_v = max(min_v + 1.0, math.ceil((max(all_vals) + 0.15) / y_step) * y_step)
        num_y_ticks = int(round((max_v - min_v) / y_step))

        plot_top, plot_bottom = py1 + 42, py2 - 22
        plot_left, plot_right = px1 + 26, px2 - 54
        plot_w, plot_h = plot_right - plot_left, plot_bottom - plot_top

        def to_pt(ep_idx, loss_val):
            x = int(round(plot_left + plot_w * (ep_idx / max(1, epochs - 1))))
            y = int(round(plot_bottom - plot_h * ((loss_val - min_v) / max(1e-5, max_v - min_v))))
            return (x, y)

        for i in range(num_y_ticks + 1):
            val = min_v + i * y_step
            y_pos = to_pt(0, val)[1]
            is_major = abs(val - round(val)) < 1e-3
            cv2.line(canvas, (px1 + 1, y_pos), (px2 - 1, y_pos), c_grid_major if is_major else c_grid_minor, 1)
            put_text(f"{val:.2f}", (px1 - 48, y_pos + 5), 0.44, c_text if is_major else c_muted)

        x_step = 1 if epochs <= 10 else (2 if epochs <= 16 else max(2, round((epochs - 1) / 6)))
        tick_indices = list(range(0, epochs, x_step))
        if (epochs - 1) not in tick_indices:
            if len(tick_indices) > 1 and (epochs - 1) - tick_indices[-1] < x_step * 0.5:
                tick_indices[-1] = epochs - 1
            else:
                tick_indices.append(epochs - 1)
        tick_set = set(tick_indices)

        for idx in tick_indices:
            tx, _ = to_pt(idx, min_v)
            cv2.line(canvas, (tx, plot_top), (tx, py2 - 1), c_grid_minor, 1)

        for i in range(1, epochs):
            cv2.line(canvas, to_pt(i - 1, train_losses[i - 1]), to_pt(i, train_losses[i]), c_train, 2, cv2.LINE_AA)
            _draw_dashed_line(canvas, to_pt(i - 1, val_losses[i - 1]), to_pt(i, val_losses[i]), c_val, 2)

        for i in range(epochs):
            pt_tr = to_pt(i, train_losses[i])
            pt_va = to_pt(i, val_losses[i])
            cv2.circle(canvas, pt_tr, 4, c_train, -1, cv2.LINE_AA)
            cv2.rectangle(canvas, (pt_va[0] - 4, pt_va[1] - 4), (pt_va[0] + 4, pt_va[1] + 4), (255, 255, 255), -1)
            cv2.rectangle(canvas, (pt_va[0] - 4, pt_va[1] - 4), (pt_va[0] + 4, pt_va[1] + 4), c_val, 2)
            if i in tick_set:
                lbl = f"E{i + 1}"
                (tw, _), _ = cv2.getTextSize(lbl, font, 0.44, 1)
                put_text(lbl, (pt_tr[0] - tw // 2, py2 + 22), 0.44, c_text)

        end_tr_pt = to_pt(epochs - 1, train_losses[epochs - 1])
        end_va_pt = to_pt(epochs - 1, val_losses[epochs - 1])
        tr_y, va_y = end_tr_pt[1], end_va_pt[1]
        if abs(tr_y - va_y) < 16:
            tr_y, va_y = tr_y - 7, va_y + 7
        put_text(f"{train_losses[epochs - 1]:.2f}", (end_tr_pt[0] + 8, tr_y + 4), 0.44, c_train, 1)
        put_text(f"{val_losses[epochs - 1]:.2f}", (end_va_pt[0] + 8, va_y + 4), 0.44, c_val, 1)

        cv2.line(canvas, (px1 + 20, py1 + 20), (px1 + 44, py1 + 20), c_train, 2, cv2.LINE_AA)
        cv2.circle(canvas, (px1 + 32, py1 + 20), 4, c_train, -1, cv2.LINE_AA)
        put_text("Train Loss (Solid)", (px1 + 52, py1 + 25), 0.46, c_text)

        _draw_dashed_line(canvas, (px1 + 215, py1 + 20), (px1 + 239, py1 + 20), c_val, 2)
        cv2.rectangle(canvas, (px1 + 223, py1 + 16), (px1 + 231, py1 + 24), (255, 255, 255), -1)
        cv2.rectangle(canvas, (px1 + 223, py1 + 16), (px1 + 231, py1 + 24), c_val, 2)
        put_text("Val Loss (Dashed)", (px1 + 248, py1 + 25), 0.46, c_text)

    rx1, ry1, rx2, ry2 = 768, 100, W - 32, 512
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), c_panel, -1)
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), c_border, 1)

    right_title = "Evaluation Summary"
    (rt_w, _), _ = cv2.getTextSize(right_title, font, 0.58, 1)
    put_text(right_title, (rx1 + (rx2 - rx1 - rt_w) // 2, ry1 - 12), 0.58, c_title, 1)

    lines = [
        ("1. Test Set Metrics", c_train, 1),
        (f" - Cross-Entropy Loss: {test_metrics['loss']:.4f}", c_text, 1),
        (f" - Perplexity: {test_metrics['perplexity']:.2f}", c_text, 1),
        (f" - Natural Legal Rate: {legal_metrics['raw_legal_move_rate']:.2f}%", c_accent, 1),
        (f" - Masked Top-1 (GM): {legal_metrics['masked_top1_acc']:.2f}%", c_accent, 1),
        (f" - Masked Top-3 (GM): {legal_metrics['masked_top3_acc']:.2f}%", c_text, 1),
        (f" - Masked Top-5 (GM): {legal_metrics['masked_top5_acc']:.2f}%", c_text, 1),
    ]

    match_entries = []
    if match_random is not None:
        match_entries.append((f"Random Bot ({match_random['games']}g)", match_random))
    if match_greedy is not None:
        match_entries.append((f"Greedy Bot ({match_greedy['games']}g)", match_greedy))
    if match_stockfish is not None:
        match_entries.append((f"Stockfish 1320 ({match_stockfish['games']}g)", match_stockfish))

    if match_entries:
        lines.append(("", c_text, 1))
        lines.append(("2. Match Benchmark", c_train, 1))
        for label, m in match_entries:
            lines.append((f" - {label}: {m['score_rate']}%", c_text, 1))
            lines.append((f"   W:{m['wins']} / D:{m['draws']} / L:{m['losses']}", c_muted, 1))
    else:
        lines.append(("", c_text, 1))
        lines.append(("2. Training Configuration", c_train, 1))
        if model_meta:
            num_params = model_meta.get("num_parameters")
            if num_params:
                lines.append((f" - Parameters: {num_params / 1e6:.2f}M", c_text, 1))
            total_games = model_meta.get("total_games_used")
            if total_games:
                lines.append((f" - Dataset: {int(total_games):,} games", c_text, 1))
        lines.append((f" - Epochs Trained: {epochs}", c_text, 1))
        if val_losses:
            best_idx = int(np.argmin(val_losses))
            lines.append((f" - Best Val Loss: {val_losses[best_idx]:.4f} (E{best_idx + 1})", c_text, 1))
        val_top1 = history.get("val_top1", [])
        if val_top1:
            lines.append((f" - Best Val Top-1: {max(val_top1):.2f}%", c_text, 1))

    y_cursor = ry1 + 34
    for text, color, thick in lines:
        if text:
            put_text(text, (rx1 + 14, y_cursor), 0.46, color, thick)
        y_cursor += 28

    target_dir = out_dir or Config.BENCHMARK_PLOTS_DIR
    os.makedirs(target_dir, exist_ok=True)
    if filename:
        save_path = os.path.join(target_dir, filename)
    else:
        existing_nums = [
            int(m.group(1))
            for f in os.listdir(target_dir)
            if (m := re.match(r"^training_benchmark_plot_(\d+)\.png$", f))
        ]
        next_idx = max(existing_nums, default=0) + 1
        save_path = os.path.join(target_dir, f"training_benchmark_plot_{next_idx}.png")
    cv2.imwrite(save_path, canvas)
    return save_path

# Vẽ biểu đồ so sánh Elo ước lượng nền sáng chuẩn in báo cáo từ các tệp JSON benchmark
def _draw_elo_comparison_chart(elo_items: list, out_path: str):
    import cv2

    W = 1080
    row_h = 56
    H = max(340, 128 + len(elo_items) * row_h)
    canvas = np.full((H, W, 3), (255, 255, 255), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    c_title = (35, 40, 50)
    c_border = (175, 182, 194)
    c_grid = (220, 225, 232)
    c_track = (242, 244, 248)
    c_text = (30, 35, 42)
    c_muted = (95, 102, 114)
    c_bar_main = (55, 130, 72)
    c_bar_std = (145, 96, 48)

    cv2.putText(canvas, "ChessLLM - Estimated Elo & Ablation Study", (32, 42), font, 0.82, c_title, 2, cv2.LINE_AA)
    cv2.line(canvas, (32, 58), (W - 32, 58), c_border, 1)

    max_elo = max(3500, int(math.ceil((max(item["elo"] for item in elo_items) + 500) / 500.0) * 500))
    bar_x0, bar_x1 = 315, W - 125
    bar_w = bar_x1 - bar_x0

    for tick in range(0, max_elo + 1, 500):
        tx = bar_x0 + int(bar_w * (tick / max_elo))
        cv2.line(canvas, (tx, 80), (tx, H - 40), c_grid, 1)
        cv2.putText(canvas, str(tick), (tx - 16, H - 16), font, 0.44, c_muted, 1, cv2.LINE_AA)

    for idx, item in enumerate(elo_items):
        y_mid = 108 + idx * row_h
        label = item["label"]
        elo = int(item["elo"])
        fill_w = int(bar_w * (elo / max_elo))
        is_hybrid = "hybrid" in label.lower()
        bar_col = c_bar_main if is_hybrid else c_bar_std

        cv2.putText(canvas, label, (32, y_mid + 5), font, 0.48, c_bar_main if is_hybrid else c_text, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (bar_x0, y_mid - 15), (bar_x1, y_mid + 15), c_track, -1)
        cv2.rectangle(canvas, (bar_x0, y_mid - 15), (bar_x1, y_mid + 15), c_grid, 1)
        cv2.rectangle(canvas, (bar_x0, y_mid - 15), (bar_x0 + fill_w, y_mid + 15), bar_col, -1)
        cv2.rectangle(canvas, (bar_x0, y_mid - 15), (bar_x0 + fill_w, y_mid + 15), c_title, 1)
        cv2.putText(canvas, f"{elo} Elo", (bar_x0 + fill_w + 10, y_mid + 5), font, 0.48, c_bar_main if is_hybrid else c_text, 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    return out_path

# Vẽ biểu đồ độ chính xác giải thế cờ chiến thuật nền sáng chuẩn in báo cáo
def _draw_puzzle_chart(puzzle_data: dict, out_path: str):
    import cv2

    by_band = puzzle_data.get("by_band", {})
    if not by_band:
        return None
    W, H = 880, 440
    canvas = np.full((H, W, 3), (255, 255, 255), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    c_title = (35, 40, 50)
    c_border = (175, 182, 194)
    c_grid = (220, 225, 232)
    c_text = (30, 35, 42)
    c_muted = (95, 102, 114)
    c_bar = (55, 130, 72)

    overall = float(puzzle_data.get("overall_accuracy", 0.0))
    cv2.putText(canvas, f"Lichess Tactical Puzzles Accuracy (Overall: {overall:.1f}%)", (32, 42), font, 0.74, c_title, 2, cv2.LINE_AA)
    cv2.line(canvas, (32, 58), (W - 32, 58), c_border, 1)

    bands = list(by_band.items())
    plot_top, plot_bot = 100, 355
    plot_h = plot_bot - plot_top
    for pct in (0, 25, 50, 75, 100):
        yp = int(plot_bot - plot_h * (pct / 100.0))
        cv2.line(canvas, (84, yp), (W - 44, yp), c_grid, 1)
        cv2.putText(canvas, f"{pct}%", (32, yp + 5), font, 0.44, c_muted, 1, cv2.LINE_AA)

    step = (W - 180) // max(len(bands), 1)
    for idx, (band_name, stats) in enumerate(bands):
        acc = float(stats.get("accuracy", 0.0))
        bx = 128 + idx * step
        bw = min(116, step - 44)
        bh = int(plot_h * (acc / 100.0))
        cv2.rectangle(canvas, (bx, plot_bot - bh), (bx + bw, plot_bot), c_bar, -1)
        cv2.rectangle(canvas, (bx, plot_bot - bh), (bx + bw, plot_bot), c_title, 1)

        acc_txt = f"{acc:.1f}%"
        (aw, _), _ = cv2.getTextSize(acc_txt, font, 0.52, 1)
        cv2.putText(canvas, acc_txt, (bx + (bw - aw) // 2, plot_bot - bh - 10), font, 0.52, c_text, 1, cv2.LINE_AA)

        (bw_txt, _), _ = cv2.getTextSize(band_name, font, 0.48, 1)
        cv2.putText(canvas, band_name, (bx + (bw - bw_txt) // 2, plot_bot + 26), font, 0.48, c_text, 1, cv2.LINE_AA)

        sub_txt = f"({stats.get('solved', 0)}/{stats.get('tested', 0)})"
        (sw, _), _ = cv2.getTextSize(sub_txt, font, 0.42, 1)
        cv2.putText(canvas, sub_txt, (bx + (bw - sw) // 2, plot_bot + 48), font, 0.42, c_muted, 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    return out_path

# Đọc các tệp JSON kết quả huấn luyện và benchmark để tái tạo toàn bộ biểu đồ báo cáo
def generate_plots_from_json(
    metrics_path: str = Config.METRICS_PATH,
    benchmarks_dir: str = Config.BENCHMARKS_DIR,
    out_dir: str = Config.BENCHMARK_PLOTS_DIR,
) -> list:
    os.makedirs(out_dir, exist_ok=True)
    generated = []

    candidates = []
    if metrics_path and os.path.exists(metrics_path):
        candidates.append(metrics_path)
    if benchmarks_dir and os.path.isdir(benchmarks_dir):
        for fname in sorted(os.listdir(benchmarks_dir)):
            if fname.endswith(".json"):
                fpath = os.path.join(benchmarks_dir, fname)
                if fpath not in candidates:
                    candidates.append(fpath)

    elo_items = []
    puzzle_written = False

    for fpath in candidates:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        stem = os.path.splitext(os.path.basename(fpath))[0]

        if (
            isinstance(data.get("history"), dict)
            and data.get("test_set_metrics")
            and data.get("legal_and_masked_metrics")
        ):
            mb = data.get("match_benchmarks") or {}
            saved = draw_benchmark_chart_opencv(
                history=data["history"],
                test_metrics=data["test_set_metrics"],
                legal_metrics=data["legal_and_masked_metrics"],
                match_random=mb.get("vs_random_bot"),
                match_greedy=mb.get("vs_greedy_bot"),
                match_stockfish=mb.get("vs_stockfish_1320"),
                model_meta=data,
                out_dir=out_dir,
                filename=f"{stem}_plot.png",
            )
            generated.append(saved)

        elo_sum = data.get("elo_summary")
        ladder = data.get("ladder_results") or []
        if isinstance(elo_sum, dict) and elo_sum.get("estimated_elo") and len(ladder) > 0 and "puzzle" not in stem.lower():
            elo_items.append({"label": _format_benchmark_label(stem), "elo": int(elo_sum["estimated_elo"])})

        if not puzzle_written and isinstance(data.get("puzzle_benchmark"), dict) and data["puzzle_benchmark"].get("by_band"):
            p_out = _draw_puzzle_chart(data["puzzle_benchmark"], os.path.join(out_dir, "puzzle_benchmark_plot.png"))
            if p_out:
                generated.append(p_out)
                puzzle_written = True

    if elo_items:
        e_out = _draw_elo_comparison_chart(elo_items, os.path.join(out_dir, "elo_comparison_plot.png"))
        generated.append(e_out)

    return generated

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tái tạo biểu đồ báo cáo nền sáng từ tệp JSON")
    parser.add_argument("--metrics", type=str, default=Config.METRICS_PATH)
    parser.add_argument("--benchmarks-dir", type=str, default=Config.BENCHMARKS_DIR)
    parser.add_argument("--out-dir", type=str, default=Config.BENCHMARK_PLOTS_DIR)
    args = parser.parse_args()

    paths = generate_plots_from_json(
        metrics_path=args.metrics,
        benchmarks_dir=args.benchmarks_dir,
        out_dir=args.out_dir,
    )
    if paths:
        print("Đã tạo các biểu đồ báo cáo:")
        for p in paths:
            print(" -", p)
    else:
        print("Không tìm thấy tệp JSON hợp lệ để vẽ biểu đồ.")
