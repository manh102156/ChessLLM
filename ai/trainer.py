import os
import math
import time
import json
import random
import argparse
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from tqdm import tqdm

from config import Config
from ai.dataset import get_dataloaders
from ai.network import ChessGPT
from ai.benchmark import evaluate_on_loader, evaluate_legal_move_rate

# Tìm checkpoint khả dụng ưu tiên theo tham số truyền vào, biến môi trường và tệp gần nhất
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

# Khởi tạo ngữ cảnh huấn luyện phân tán DDP khi chạy qua torchrun (tự động lùi về 1 GPU/CPU nếu chạy thường)
def _init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and torch.cuda.is_available():
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return True, rank, local_rank, world_size, f"cuda:{local_rank}"
    return False, 0, 0, 1, Config.DEVICE

# Lịch tốc độ học Warmup tuyến tính kết hợp giảm dần Cosine theo từng bước tối ưu (Step-level)
def _build_step_scheduler(optimizer, total_steps: int, warmup_steps: int):
    min_lr_ratio = 1e-5 / max(Config.LEARNING_RATE, 1e-8)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.1, float(step + 1) / float(max(1, warmup_steps)))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

# Kiểm tra tương thích kiến trúc mô hình trước khi nạp checkpoint nối tiếp
def _is_compatible_config(saved_cfg: dict, target_cfg: dict) -> bool:
    if not isinstance(saved_cfg, dict):
        return False
    for key in ("vocab_size", "context_length", "embed_dim", "num_heads", "num_layers"):
        if int(saved_cfg.get(key, -1)) != int(target_cfg[key]):
            return False
    return True

# Huấn luyện ChessGPT v2 với DDP 2xT4, Dynamic Padding, Step-level Scheduler và cơ chế bảo vệ phiên 12 giờ
def train_and_benchmark(
    epochs: int = Config.EPOCHS,
    max_games: int = Config.MAX_GAMES,
    resume: bool = True,
    rebuild_data: bool = False,
    resume_path: str = "",
    grad_accum_steps: int = None,
    max_hours: float = Config.MAX_TRAIN_HOURS,
    skip_match_benchmark: bool = Config.IS_KAGGLE,
):
    is_ddp, rank, local_rank, world_size, device = _init_distributed()
    is_main = rank == 0
    use_cuda = "cuda" in str(device)

    try:
        if is_main:
            Config.ensure_dirs()
        if is_ddp:
            dist.barrier()

        seed = Config.SEED + rank
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        if use_cuda:
            torch.backends.cuda.enable_cudnn_sdp(False)

        eff_grad_accum = (
            grad_accum_steps
            if grad_accum_steps is not None
            else (Config.GRAD_ACCUM_STEPS if world_size > 1 else Config.GRAD_ACCUM_STEPS * 2)
        )

        # Rank 0 đảm bảo dữ liệu memmap đã sẵn sàng trước khi các rank khác mở cùng tệp
        if is_main:
            get_dataloaders(
                batch_size=Config.BATCH_SIZE,
                force_rebuild=rebuild_data,
                max_games=max_games,
                rank=0,
                world_size=world_size,
            )
        if is_ddp:
            dist.barrier()

        tokenizer, train_loader, val_loader, test_loader, test_games, data_meta = (
            get_dataloaders(
                batch_size=Config.BATCH_SIZE,
                force_rebuild=False,
                max_games=max_games,
                rank=rank,
                world_size=world_size,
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
        raw_model = ChessGPT(**model_config).to(device)
        num_params = sum(p.numel() for p in raw_model.parameters())

        model = DDP(raw_model, device_ids=[local_rank]) if is_ddp else raw_model
        if is_main:
            print(
                f"Khởi tạo ChessGPT ({num_params / 1e6:.2f}M tham số) | "
                f"GPUs: {world_size} | Batch/GPU: {Config.BATCH_SIZE} | "
                f"Accum: {eff_grad_accum} | Effective Batch: {Config.BATCH_SIZE * eff_grad_accum * world_size}"
            )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY,
        )
        steps_per_epoch = max(1, math.ceil(len(train_loader) / eff_grad_accum))
        total_opt_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = min(Config.WARMUP_STEPS, max(1, total_opt_steps // 10))
        scheduler = _build_step_scheduler(optimizer, total_opt_steps, warmup_steps)
        scaler = torch.amp.GradScaler("cuda" if use_cuda else "cpu", enabled=use_cuda)

        start_epoch = 1
        best_val_loss = float("inf")
        history = {"train_loss": [], "val_loss": [], "val_top1": [], "val_top5": []}

        ckpt_to_load = _resolve_resume_path(resume_path) if resume else ""
        if ckpt_to_load:
            ckpt = torch.load(ckpt_to_load, map_location=device, weights_only=False)
            saved_cfg = ckpt.get("model_config") if isinstance(ckpt, dict) else None
            if saved_cfg is not None and not _is_compatible_config(saved_cfg, model_config):
                if is_main:
                    print(
                        f"Bỏ qua checkpoint '{ckpt_to_load}' do khác kiến trúc "
                        f"({saved_cfg.get('embed_dim')}d vs {model_config['embed_dim']}d). Huấn luyện từ đầu."
                    )
            else:
                raw_state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
                raw_model.load_state_dict(raw_state, strict=True)
                if "optimizer_state_dict" in ckpt and "scheduler_state_dict" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                    if "scaler_state_dict" in ckpt and use_cuda:
                        scaler.load_state_dict(ckpt["scaler_state_dict"])
                    start_epoch = int(ckpt.get("epoch", 0)) + 1
                    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
                    history = ckpt.get("history", history)
                    if is_main:
                        print(
                            f"FULL RESUME từ '{ckpt_to_load}': tiếp tục Epoch {start_epoch}/{epochs} "
                            f"| Best Val Loss: {best_val_loss:.4f}"
                        )
                elif is_main:
                    init_val = evaluate_on_loader(raw_model, val_loader, tokenizer, device, desc="Init Val")
                    best_val_loss = init_val["loss"]
                    print(
                        f"WEIGHTS RESUME từ '{ckpt_to_load}' | Val Loss: {best_val_loss:.4f} "
                        f"(Top-1: {init_val['top1_acc']:.2f}%)"
                    )
        elif is_main:
            print("FROM-SCRATCH: Khởi tạo trọng số mới hoàn toàn và huấn luyện từ đầu.")

        start_time = time.time()
        stopped_early_by_time = False

        for epoch in range(start_epoch, epochs + 1):
            epoch_t0 = time.time()
            if hasattr(train_loader.batch_sampler, "set_epoch"):
                train_loader.batch_sampler.set_epoch(epoch)

            model.train()
            running_loss, total_batches = 0.0, 0
            optimizer.zero_grad(set_to_none=True)

            num_batches = len(train_loader)
            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch:02d}/{epochs:02d}",
                leave=False,
                disable=not is_main,
            )

            for step, (x, y) in enumerate(pbar, start=1):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                is_sync_step = (step % eff_grad_accum == 0) or (step == num_batches)
                sync_ctx = model.no_sync() if (is_ddp and not is_sync_step) else nullcontext()

                with sync_ctx:
                    with torch.amp.autocast(
                        device_type="cuda" if use_cuda else "cpu", enabled=use_cuda
                    ):
                        _, raw_loss = model(x, y)
                        loss = raw_loss / eff_grad_accum
                    scaler.scale(loss).backward()

                if is_sync_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                running_loss += raw_loss.item()
                total_batches += 1
                if is_main:
                    pbar.set_postfix({"loss": f"{raw_loss.item():.4f}"})

            if is_ddp:
                loss_tensor = torch.tensor([running_loss, float(total_batches)], device=device)
                dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
                train_loss = float(loss_tensor[0].item() / max(loss_tensor[1].item(), 1.0))
            else:
                train_loss = running_loss / max(total_batches, 1)

            stop_flag = torch.tensor([0], dtype=torch.int32, device=device)
            if is_main:
                val_metrics = evaluate_on_loader(raw_model, val_loader, tokenizer, device, desc="Val")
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
                            "model_state_dict": raw_model.state_dict(),
                            "val_loss": val_loss,
                            "val_top1": val_metrics["top1_acc"],
                            "val_top5": val_metrics["top5_acc"],
                        },
                        Config.BEST_MODEL_PATH,
                    )
                    saved_mark = " [*]"

                torch.save(
                    {
                        "epoch": epoch,
                        "model_config": model_config,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "best_val_loss": best_val_loss,
                        "history": history,
                    },
                    Config.LAST_CHECKPOINT_PATH,
                )

                epoch_sec = time.time() - epoch_t0
                elapsed_hours = (time.time() - start_time) / 3600.0
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} ({epoch_sec / 60:.1f}p) | LR: {cur_lr:.2e} | "
                    f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                    f"Top-1: {val_metrics['top1_acc']:.2f}% | Top-5: {val_metrics['top5_acc']:.2f}%{saved_mark}"
                )

                # Tự động dừng sạch trước giới hạn phiên Kaggle nếu không đủ thời gian chạy thêm 1 epoch
                if max_hours > 0 and epoch < epochs:
                    projected_hours = elapsed_hours + (epoch_sec * 1.15) / 3600.0
                    if projected_hours >= max_hours:
                        print(
                            f"Dừng an toàn sau Epoch {epoch} (đã chạy {elapsed_hours:.2f}h, "
                            f"dự kiến vượt ngưỡng {max_hours:.1f}h). Chạy lại phiên sau để nối tiếp."
                        )
                        stop_flag[0] = 1

            if is_ddp:
                dist.broadcast(stop_flag, src=0)
                dist.barrier()

            if stop_flag.item() == 1:
                stopped_early_by_time = True
                break

        elapsed = time.time() - start_time

        if is_main and not stopped_early_by_time:
            if os.path.exists(Config.BEST_MODEL_PATH):
                best_ckpt = torch.load(Config.BEST_MODEL_PATH, map_location=device, weights_only=False)
                raw_model.load_state_dict(best_ckpt["model_state_dict"], strict=True)

            test_metrics = evaluate_on_loader(raw_model, test_loader, tokenizer, device, desc="Test")
            legal_metrics = evaluate_legal_move_rate(
                raw_model, test_games, tokenizer, device, max_positions=2500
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
                match_stockfish = run_match_benchmark(engine, bot_mode="stockfish", num_games=20)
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
    finally:
        if is_ddp:
            dist.destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện ChessGPT v2 với 2xT4 DDP và Full Resume")
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--max-games", type=int, default=Config.MAX_GAMES)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--resume-path", type=str, default="")
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=Config.MAX_TRAIN_HOURS)
    parser.add_argument("--run-match-benchmark", action="store_true")
    args = parser.parse_args()

    train_and_benchmark(
        epochs=args.epochs,
        max_games=args.max_games,
        resume=not args.from_scratch,
        rebuild_data=args.rebuild_data,
        resume_path=args.resume_path,
        grad_accum_steps=args.grad_accum_steps,
        max_hours=args.max_hours,
        skip_match_benchmark=not args.run_match_benchmark,
    )
