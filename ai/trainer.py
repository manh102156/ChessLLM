import os
import time
import json
import random
import argparse
import torch
import numpy as np
from tqdm import tqdm

from config import Config
from ai.dataset import get_dataloaders
from ai.network import ChessGPT
from ai.benchmark import evaluate_on_loader, evaluate_legal_move_rate


def _resolve_resume_path(resume_path: str = "") -> str:
    candidates = [
        resume_path,
        Config.RESUME_CHECKPOINT_PATH,
        Config.LAST_CHECKPOINT_PATH,
        Config.BEST_MODEL_PATH,
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return ""


# Huấn luyện (từ đầu hoặc nối tiếp trọn vẹn qua nhiều phiên Kaggle) và đánh giá trên tập Test
def train_and_benchmark(
    epochs: int = Config.EPOCHS,
    max_games: int = Config.MAX_GAMES,
    resume: bool = True,
    rebuild_data: bool = False,
    resume_path: str = "",
    grad_accum_steps: int = Config.GRAD_ACCUM_STEPS,
    skip_match_benchmark: bool = Config.IS_KAGGLE,
):
    Config.ensure_dirs()
    random.seed(Config.SEED)
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)

    device = Config.DEVICE
    use_cuda = "cuda" in str(device)
    if use_cuda:
        torch.backends.cuda.enable_cudnn_sdp(False)

    tokenizer, train_loader, val_loader, test_loader, test_games, data_meta = (
        get_dataloaders(
            batch_size=Config.BATCH_SIZE,
            force_rebuild=rebuild_data,
            max_games=max_games,
        )
    )

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "context_length": Config.CONTEXT_LENGTH,
        "embed_dim": Config.EMBED_DIM,
        "num_heads": Config.NUM_HEADS,
        "num_layers": Config.NUM_LAYERS,
        "dropout": Config.DROPOUT,
        "pad_id": tokenizer.pad_id,
    }
    model = ChessGPT(**model_config).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"Khởi tạo ChessGPT ({num_params / 1e6:.2f}M tham số) trên {device} | "
        f"Effective Batch: {Config.BATCH_SIZE * grad_accum_steps}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
    )
    warmup_epochs = max(1, min(2, epochs // 10))
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.2, total_iters=warmup_epochs
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-5
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
    )
    scaler = torch.amp.GradScaler("cuda" if use_cuda else "cpu", enabled=use_cuda)

    start_epoch = 1
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "val_top1": [], "val_top5": []}

    ckpt_to_load = _resolve_resume_path(resume_path) if resume else ""
    if ckpt_to_load:
        ckpt = torch.load(ckpt_to_load, map_location=device, weights_only=False)
        raw_state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(raw_state, strict=True)

        if "optimizer_state_dict" in ckpt and "scheduler_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt and use_cuda:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            history = ckpt.get("history", history)
            print(
                f"FULL RESUME từ '{ckpt_to_load}': tiếp tục từ Epoch {start_epoch}/{epochs} "
                f"| Best Val Loss: {best_val_loss:.4f}"
            )
        else:
            init_val = evaluate_on_loader(
                model, val_loader, tokenizer, device, desc="Init Val"
            )
            best_val_loss = init_val["loss"]
            print(
                f"WEIGHTS RESUME từ '{ckpt_to_load}' | "
                f"Val Loss hiện tại: {best_val_loss:.4f} (Top-1: {init_val['top1_acc']:.2f}%)"
            )
    else:
        print("FROM-SCRATCH: Khởi tạo trọng số mới hoàn toàn và huấn luyện từ đầu.")

    start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss, total_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False)
        num_batches = len(train_loader)

        for step, (x, y) in enumerate(pbar, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type="cuda" if use_cuda else "cpu", enabled=use_cuda
            ):
                _, raw_loss = model(x, y)
                loss = raw_loss / grad_accum_steps

            scaler.scale(loss).backward()

            if step % grad_accum_steps == 0 or step == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += raw_loss.item()
            total_batches += 1
            pbar.set_postfix({"loss": f"{raw_loss.item():.4f}"})

        scheduler.step()
        train_loss = running_loss / max(total_batches, 1)
        val_metrics = evaluate_on_loader(
            model, val_loader, tokenizer, device, desc="Val"
        )
        val_loss = val_metrics["loss"]

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(val_loss)
        history["val_top1"].append(val_metrics["top1_acc"])
        history["val_top5"].append(val_metrics["top5_acc"])

        saved_mark = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_config": model_config,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_top1": val_metrics["top1_acc"],
                    "val_top5": val_metrics["top5_acc"],
                },
                Config.BEST_MODEL_PATH,
            )
            saved_mark = " [*]"

        # Luôn lưu last_checkpoint.pt sau mỗi epoch để không mất tiến độ nếu phiên Kaggle hết 12 giờ
        torch.save(
            {
                "epoch": epoch,
                "model_config": model_config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val_loss,
                "history": history,
            },
            Config.LAST_CHECKPOINT_PATH,
        )

        cur_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | LR: {cur_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Top-1: {val_metrics['top1_acc']:.2f}% | Top-5: {val_metrics['top5_acc']:.2f}%{saved_mark}"
        )

    elapsed = time.time() - start_time

    # Nạp lại trọng số tốt nhất để đo các chỉ số Test và Legal Move Rate
    if os.path.exists(Config.BEST_MODEL_PATH):
        best_ckpt = torch.load(
            Config.BEST_MODEL_PATH, map_location=device, weights_only=False
        )
        model.load_state_dict(best_ckpt["model_state_dict"], strict=True)

    test_metrics = evaluate_on_loader(model, test_loader, tokenizer, device, desc="Test")
    legal_metrics = evaluate_legal_move_rate(
        model, test_games, tokenizer, device, max_positions=2500
    )

    match_benchmarks = {}
    if not skip_match_benchmark:
        from ai.engine import ChessLLMEngine
        from ai.benchmark import run_match_benchmark, draw_benchmark_chart_opencv

        engine = ChessLLMEngine(
            checkpoint_path=Config.BEST_MODEL_PATH, vocab_path=Config.VOCAB_PATH
        )
        match_random = run_match_benchmark(engine, bot_mode="random", num_games=20)
        match_greedy = run_match_benchmark(engine, bot_mode="greedy", num_games=20)
        match_stockfish = run_match_benchmark(
            engine, bot_mode="stockfish", num_games=20
        )
        draw_benchmark_chart_opencv(
            history,
            test_metrics,
            legal_metrics,
            match_random,
            match_greedy,
            match_stockfish=match_stockfish,
        )
        match_benchmarks = {
            "vs_random_bot": match_random,
            "vs_greedy_bot": match_greedy,
        }
        if match_stockfish is not None:
            match_benchmarks["vs_stockfish_1320"] = match_stockfish

    full_report = {
        "training_time_sec": round(elapsed, 1),
        "total_games_used": data_meta["total_games"],
        "model_config": model_config,
        "num_parameters": num_params,
        "history": history,
        "test_set_metrics": test_metrics,
        "legal_and_masked_metrics": legal_metrics,
        "match_benchmarks": match_benchmarks,
    }
    with open(Config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print(
        f"\n[KẾT QUẢ TEST] Loss: {test_metrics['loss']:.4f} | "
        f"PPL: {test_metrics['perplexity']:.2f} | "
        f"Legal Rate: {legal_metrics['raw_legal_move_rate']:.2f}% | "
        f"Masked Top-1: {legal_metrics['masked_top1_acc']:.2f}% | "
        f"Masked Top-3: {legal_metrics['masked_top3_acc']:.2f}% | "
        f"Masked Top-5: {legal_metrics['masked_top5_acc']:.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện ChessGPT với Full Resume")
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--max-games", type=int, default=Config.MAX_GAMES)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--resume-path", type=str, default="")
    parser.add_argument(
        "--grad-accum-steps", type=int, default=Config.GRAD_ACCUM_STEPS
    )
    parser.add_argument("--run-match-benchmark", action="store_true")
    args = parser.parse_args()

    train_and_benchmark(
        epochs=args.epochs,
        max_games=args.max_games,
        resume=not args.from_scratch,
        rebuild_data=args.rebuild_data,
        resume_path=args.resume_path,
        grad_accum_steps=args.grad_accum_steps,
        skip_match_benchmark=not args.run_match_benchmark,
    )
