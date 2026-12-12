import os
import glob
import json
import math
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import chess.pgn
from tqdm import tqdm

from config import Config
from ai.tokenizer import ChessTokenizer

# Tìm toàn bộ file .pgn (hỗ trợ cả thư mục con khi Kaggle tự giải nén)
def find_pgn_files(data_dir: str) -> list:
    pgn_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.pgn"), recursive=True))
    if not pgn_files:
        raise FileNotFoundError(
            f"Không tìm thấy file .pgn nào trong thư mục: {data_dir}"
        )
    return pgn_files

# Kiểm tra ván cờ có đạt tiêu chuẩn chất lượng huấn luyện hay không
def _is_valid_game(game) -> bool:
    res = game.headers.get("Result", "*")
    if res not in ("1-0", "0-1", "1/2-1/2"):
        return False
    termination = game.headers.get("Termination", "").lower()
    if "time forfeit" in termination or "abandoned" in termination:
        return False
    return True

# Tiền xử lý song song 1 file PGN sang tệp nhị phân tạm uint16
def _process_single_pgn(args):
    pgn_path, vocab_path, out_bin_path, min_moves, min_draw_moves, limit = args
    tokenizer = ChessTokenizer.load(vocab_path)
    offsets = [0]
    total_tokens = 0
    count = 0
    with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f, open(out_bin_path, "wb") as bf:
        while count < limit:
            try:
                game = chess.pgn.read_game(f)
            except Exception:
                continue
            if game is None:
                break
            if not _is_valid_game(game):
                continue
            res = game.headers.get("Result", "*")
            uci_moves = [move.uci() for move in game.mainline_moves()]
            if res in ("1-0", "0-1") and len(uci_moves) < min_moves:
                continue
            if res == "1/2-1/2" and len(uci_moves) < min_draw_moves:
                continue
            arr = np.asarray(tokenizer.encode_game(uci_moves), dtype=np.uint16)
            bf.write(arr.tobytes())
            total_tokens += len(arr)
            offsets.append(total_tokens)
            count += 1
    return os.path.basename(pgn_path), out_bin_path, offsets, count, total_tokens

# Đọc song song hoặc tuần tự các file .pgn và mã hóa sang mảng nhị phân uint16 tiết kiệm RAM
def build_memmap_dataset(
    data_dir: str = Config.DATA_DIR,
    output_dir: str = Config.PROCESSED_DIR,
    max_games: int = Config.MAX_GAMES,
    min_moves: int = Config.MIN_MOVES_PER_GAME,
    min_draw_moves: int = Config.MIN_DRAW_MOVES,
    force_rebuild: bool = False,
    num_proc: int = 0,
):
    Config.ensure_dirs()
    meta_path = os.path.join(output_dir, "meta.json")
    vocab_path = os.path.join(output_dir, "vocab.json")

    if os.path.exists(meta_path) and os.path.exists(vocab_path) and not force_rebuild:
        tokenizer = ChessTokenizer.load(vocab_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(
            f"Đã nạp sẵn bộ dữ liệu memmap tại '{output_dir}' "
            f"(Tổng: {meta['total_games']:,} ván | Train: {meta['splits']['train']:,} | "
            f"Val: {meta['splits']['val']:,} | Test: {meta['splits']['test']:,})."
        )
        return tokenizer, meta

    if output_dir.startswith("/kaggle/input"):
        raise PermissionError(
            f"Không thể ghi dữ liệu mới vào thư mục chỉ đọc '{output_dir}'. "
            "Hãy đặt CHESSLLM_PROCESSED_DIR sang /kaggle/working/processed."
        )

    os.makedirs(output_dir, exist_ok=True)
    tokenizer = ChessTokenizer()
    tokenizer.save(vocab_path)

    pgn_files = find_pgn_files(data_dir)
    staging_bin_path = os.path.join(output_dir, "_staging_all_tokens.bin")

    offsets = [0]
    total_games = 0
    total_tokens = 0
    file_stats = []

    workers = num_proc if num_proc > 0 else min(len(pgn_files), max(1, (os.cpu_count() or 2)))
    if len(pgn_files) > 1 and workers > 1:
        tasks = [
            (
                p,
                vocab_path,
                os.path.join(output_dir, f"_part_{idx}.bin"),
                min_moves,
                min_draw_moves,
                max_games,
            )
            for idx, p in enumerate(pgn_files)
        ]
        with open(staging_bin_path, "wb") as bin_f, ProcessPoolExecutor(max_workers=workers) as ex:
            for fname, part_path, part_offsets, part_count, _ in ex.map(_process_single_pgn, tasks):
                if total_games >= max_games:
                    if os.path.exists(part_path):
                        os.remove(part_path)
                    continue
                take = min(part_count, max_games - total_games)
                take_tokens = int(part_offsets[take])
                with open(part_path, "rb") as pf:
                    remaining = take_tokens * 2
                    while remaining > 0:
                        chunk = pf.read(min(8 * 1024 * 1024, remaining))
                        if not chunk:
                            break
                        bin_f.write(chunk)
                        remaining -= len(chunk)
                for i in range(1, take + 1):
                    offsets.append(total_tokens + int(part_offsets[i]))
                total_tokens += take_tokens
                total_games += take
                file_stats.append({"file": fname, "games": take})
                print(
                    f"Đã đọc: {fname} | Hợp lệ: {take:,} ván "
                    f"(Tích lũy: {total_games:,}/{max_games:,})"
                )
                if os.path.exists(part_path):
                    os.remove(part_path)
    else:
        with open(staging_bin_path, "wb") as bin_f:
            for pgn_path in pgn_files:
                fname = os.path.basename(pgn_path)
                file_count = 0
                with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
                    pbar = tqdm(desc=f"Đang đọc {fname}", unit=" ván", leave=False)
                    while total_games < max_games:
                        try:
                            game = chess.pgn.read_game(f)
                        except Exception:
                            continue
                        if game is None:
                            break
                        if not _is_valid_game(game):
                            continue
                        res = game.headers.get("Result", "*")
                        uci_moves = [move.uci() for move in game.mainline_moves()]
                        if res in ("1-0", "0-1") and len(uci_moves) < min_moves:
                            continue
                        if res == "1/2-1/2" and len(uci_moves) < min_draw_moves:
                            continue
                        arr = np.asarray(tokenizer.encode_game(uci_moves), dtype=np.uint16)
                        bin_f.write(arr.tobytes())
                        total_tokens += len(arr)
                        offsets.append(total_tokens)
                        total_games += 1
                        file_count += 1
                        pbar.update(1)
                    pbar.close()
                file_stats.append({"file": fname, "games": file_count})
                print(
                    f"Đã đọc: {fname} | Hợp lệ: {file_count:,} ván "
                    f"(Tích lũy: {total_games:,}/{max_games:,})"
                )
                if total_games >= max_games:
                    break

    if total_games == 0:
        raise ValueError("Không trích xuất được ván cờ hợp lệ nào từ các file .pgn.")

    offsets_arr = np.asarray(offsets, dtype=np.int64)
    rng = np.random.default_rng(Config.SEED)
    perm = rng.permutation(total_games)

    n_train = int(total_games * Config.TRAIN_RATIO)
    n_val = int(total_games * Config.VAL_RATIO)
    split_indices = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }

    split_counts = {}
    with open(staging_bin_path, "rb") as src_f:
        for split_name, idxs in split_indices.items():
            tok_path = os.path.join(output_dir, f"{split_name}_tokens.bin")
            off_path = os.path.join(output_dir, f"{split_name}_offsets.npy")
            s_offsets = [0]
            s_total = 0
            with open(tok_path, "wb") as out_f:
                for g_idx in tqdm(idxs, desc=f"Ghi tập {split_name}", leave=False):
                    start = int(offsets_arr[g_idx])
                    end = int(offsets_arr[g_idx + 1])
                    src_f.seek(start * 2)
                    out_f.write(src_f.read((end - start) * 2))
                    s_total += end - start
                    s_offsets.append(s_total)
            np.save(off_path, np.asarray(s_offsets, dtype=np.int64))
            split_counts[split_name] = int(len(idxs))

    if os.path.exists(staging_bin_path):
        os.remove(staging_bin_path)

    meta = {
        "total_games": total_games,
        "total_tokens": total_tokens,
        "avg_tokens_per_game": round(total_tokens / max(total_games, 1), 1),
        "vocab_size": tokenizer.vocab_size,
        "context_length": Config.CONTEXT_LENGTH,
        "seed": Config.SEED,
        "splits": split_counts,
        "files": file_stats,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"Hoàn tất tiền xử lý memmap: {total_games:,} ván ({total_tokens:,} token, "
        f"TB {meta['avg_tokens_per_game']} token/ván) | "
        f"Train: {split_counts['train']:,} | Val: {split_counts['val']:,} | Test: {split_counts['test']:,}"
    )
    return tokenizer, meta

# Lớp Dataset PyTorch đọc chuỗi độ dài thật từ numpy.memmap để tránh lãng phí FLOPs do padding tĩnh
class ChessMemmapDataset(Dataset):
    def __init__(
        self,
        tokens_path: str,
        offsets_path: str,
        context_length: int = Config.CONTEXT_LENGTH,
        pad_id: int = 0,
    ):
        self.tokens_path = tokens_path
        self.offsets = np.load(offsets_path)
        self.context_length = context_length
        self.pad_id = pad_id
        self._memmap = None

        # Tính trước mảng vị trí đọc và độ dài từng mẫu phục vụ gom cụm động theo độ dài (Length Bucketing)
        max_len = context_length + 1
        starts = []
        lengths = []
        num_games = len(self.offsets) - 1
        for g_idx in range(num_games):
            g_start = int(self.offsets[g_idx])
            g_len = int(self.offsets[g_idx + 1] - g_start)
            starts.append(g_start)
            lengths.append(min(g_len, max_len))
            if g_len > context_length + 32:
                starts.append(g_start + g_len - max_len)
                lengths.append(max_len)

        self.starts = np.asarray(starts, dtype=np.int64)
        self.lengths = np.asarray(lengths, dtype=np.int32)

    def _get_memmap(self):
        if self._memmap is None:
            total_tokens = int(self.offsets[-1])
            self._memmap = np.memmap(
                self.tokens_path, dtype=np.uint16, mode="r", shape=(total_tokens,)
            )
        return self._memmap

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = int(self.starts[idx])
        length = int(self.lengths[idx])
        raw = self._get_memmap()[start : start + length].astype(np.int64)
        return torch.from_numpy(raw.copy())

    # Trích xuất tối đa max_games ván cờ dưới dạng danh sách token ID phục vụ evaluate_legal_move_rate
    def sample_games_as_lists(self, max_games: int = 1000) -> list:
        mm = self._get_memmap()
        num_games = min(max_games, len(self.offsets) - 1)
        return [
            mm[int(self.offsets[i]) : int(self.offsets[i + 1])]
            .astype(np.int64)
            .tolist()
            for i in range(num_games)
        ]

# Bộ lấy mẫu gom batch theo độ dài tương đương (Length Bucketing) hỗ trợ huấn luyện phân tán DDP
class LengthBucketBatchSampler(Sampler):
    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        rank: int = 0,
        world_size: int = 1,
        seed: int = Config.SEED,
        pool_mult: int = 32,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rank = rank
        self.world_size = max(1, world_size)
        self.seed = seed
        self.pool_mult = pool_mult
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _build_batches(self) -> list:
        n = len(self.lengths)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch)
            indices = rng.permutation(n)
            pool_size = self.batch_size * self.pool_mult
            batches = []
            for start in range(0, n, pool_size):
                pool = indices[start : start + pool_size]
                order = np.argsort(self.lengths[pool], kind="mergesort")
                sorted_pool = pool[order]
                for b_start in range(0, len(sorted_pool), self.batch_size):
                    batch = sorted_pool[b_start : b_start + self.batch_size]
                    if len(batch) == self.batch_size or not self.drop_last:
                        batches.append(batch.tolist())
            rng.shuffle(batches)
        else:
            order = np.argsort(self.lengths, kind="mergesort")
            batches = []
            for b_start in range(0, n, self.batch_size):
                batch = order[b_start : b_start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch.tolist())

        if self.world_size > 1:
            usable = (len(batches) // self.world_size) * self.world_size
            batches = batches[self.rank : usable : self.world_size]
        return batches

    def __iter__(self):
        return iter(self._build_batches())

    def __len__(self):
        total_batches = (
            len(self.lengths) // self.batch_size
            if self.drop_last
            else math.ceil(len(self.lengths) / self.batch_size)
        )
        return total_batches // self.world_size if self.world_size > 1 else total_batches

# Hàm gom batch đệm động (Dynamic Padding) làm tròn bội số 8 tối ưu nhân Tensor Core FP16
class DynamicPadCollate:
    def __init__(self, pad_id: int = 0, max_seq_len: int = Config.CONTEXT_LENGTH + 1):
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len

    def __call__(self, batch: list):
        max_len = max(seq.size(0) for seq in batch)
        target_t = min(self.max_seq_len - 1, max(1, ((max_len - 1 + 7) // 8) * 8))
        buf_len = target_t + 1
        padded = torch.full((len(batch), buf_len), self.pad_id, dtype=torch.long)
        for i, seq in enumerate(batch):
            use_len = min(seq.size(0), buf_len)
            padded[i, :use_len] = seq[:use_len]
        return padded[:, :-1], padded[:, 1:]

# Đóng gói DataLoader đệm động cho Train/Val/Test từ bộ dữ liệu memmap (hỗ trợ cả 1 GPU và DDP)
def get_dataloaders(
    batch_size: int = Config.BATCH_SIZE,
    force_rebuild: bool = False,
    max_games: int = Config.MAX_GAMES,
    processed_dir: str = Config.PROCESSED_DIR,
    rank: int = 0,
    world_size: int = 1,
):
    tokenizer, meta = build_memmap_dataset(
        data_dir=Config.DATA_DIR,
        output_dir=processed_dir,
        max_games=max_games,
        force_rebuild=force_rebuild,
    )

    def make_ds(split_name: str):
        return ChessMemmapDataset(
            tokens_path=os.path.join(processed_dir, f"{split_name}_tokens.bin"),
            offsets_path=os.path.join(processed_dir, f"{split_name}_offsets.npy"),
            context_length=Config.CONTEXT_LENGTH,
            pad_id=tokenizer.pad_id,
        )

    train_ds = make_ds("train")
    val_ds = make_ds("val")
    test_ds = make_ds("test")

    collate_fn = DynamicPadCollate(
        pad_id=tokenizer.pad_id, max_seq_len=Config.CONTEXT_LENGTH + 1
    )
    train_sampler = LengthBucketBatchSampler(
        lengths=train_ds.lengths,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        rank=rank,
        world_size=world_size,
        seed=Config.SEED,
    )
    val_sampler = LengthBucketBatchSampler(
        lengths=val_ds.lengths,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    test_sampler = LengthBucketBatchSampler(
        lengths=test_ds.lengths,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    loader_kwargs = {
        "num_workers": Config.NUM_WORKERS,
        "pin_memory": Config.PIN_MEMORY,
        "collate_fn": collate_fn,
    }
    if Config.NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_sampler=test_sampler, **loader_kwargs)

    test_games_sample = test_ds.sample_games_as_lists(max_games=1000)
    return tokenizer, train_loader, val_loader, test_loader, test_games_sample, meta

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tiền xử lý PGN sang định dạng nhị phân numpy.memmap đa luồng"
    )
    parser.add_argument("--data-dir", type=str, default=Config.DATA_DIR)
    parser.add_argument("--output-dir", type=str, default=Config.PROCESSED_DIR)
    parser.add_argument("--max-games", type=int, default=Config.MAX_GAMES)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    build_memmap_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_games=args.max_games,
        force_rebuild=args.force_rebuild,
        num_proc=args.workers,
    )
