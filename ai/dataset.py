import os
import glob
import json
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import chess.pgn
from tqdm import tqdm

from config import Config
from ai.tokenizer import ChessTokenizer


# Tìm toàn bộ file .pgn (hỗ trợ cả thư mục con khi Kaggle tự giải nén file .zip)
def find_pgn_files(data_dir: str) -> list:
    pgn_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.pgn"), recursive=True))
    if not pgn_files:
        raise FileNotFoundError(
            f"Không tìm thấy file .pgn nào trong thư mục: {data_dir}"
        )
    return pgn_files


# Kiểm tra ván cờ có đạt tiêu chuẩn chất lượng huấn luyện hay không
def _is_valid_game(game, min_moves: int, min_draw_moves: int) -> bool:
    res = game.headers.get("Result", "*")
    if res not in ("1-0", "0-1", "1/2-1/2"):
        return False

    termination = game.headers.get("Termination", "").lower()
    if "time forfeit" in termination or "abandoned" in termination:
        return False

    return True


# Đọc tuần tự các file .pgn, mã hóa ngay sang mảng nhị phân uint16 để tiết kiệm RAM
def build_memmap_dataset(
    data_dir: str = Config.DATA_DIR,
    output_dir: str = Config.PROCESSED_DIR,
    max_games: int = Config.MAX_GAMES,
    min_moves: int = Config.MIN_MOVES_PER_GAME,
    min_draw_moves: int = Config.MIN_DRAW_MOVES,
    force_rebuild: bool = False,
):
    Config.ensure_dirs()
    meta_path = os.path.join(output_dir, "meta.json")
    vocab_path = os.path.join(output_dir, "vocab.json")

    # Nếu đã có sẵn bộ dữ liệu memmap (ví dụ gắn từ Output của Notebook 1 trên Kaggle) thì dùng thẳng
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
                    if not _is_valid_game(game, min_moves, min_draw_moves):
                        continue

                    res = game.headers.get("Result", "*")
                    uci_moves = [move.uci() for move in game.mainline_moves()]
                    if res in ("1-0", "0-1") and len(uci_moves) < min_moves:
                        continue
                    if res == "1/2-1/2" and len(uci_moves) < min_draw_moves:
                        continue

                    token_ids = tokenizer.encode_game(uci_moves)
                    arr = np.asarray(token_ids, dtype=np.uint16)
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

    # Xáo trộn chỉ mục ván cờ cố định theo SEED và tách thành 3 tập Train / Val / Test trên ổ cứng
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

    # Đọc tuần tự bằng file handle thường (uint16 = 2 byte/token) để tự đóng sạch handle trên Windows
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
        "vocab_size": tokenizer.vocab_size,
        "context_length": Config.CONTEXT_LENGTH,
        "seed": Config.SEED,
        "splits": split_counts,
        "files": file_stats,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"Hoàn tất tiền xử lý memmap: {total_games:,} ván ({total_tokens:,} token) | "
        f"Train: {split_counts['train']:,} | Val: {split_counts['val']:,} | Test: {split_counts['test']:,}"
    )
    return tokenizer, meta


# Lớp Dataset PyTorch đọc trực tiếp từ numpy.memmap theo chỉ mục (tốn rất ít RAM, an toàn với multi-worker)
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

        # Mỗi ván luôn lấy cửa sổ đầu (<BOS>...), lấy thêm cửa sổ cuối nếu ván dài hơn context_length + 32
        self.indices = []
        num_games = len(self.offsets) - 1
        for g_idx in range(num_games):
            g_len = int(self.offsets[g_idx + 1] - self.offsets[g_idx])
            self.indices.append((g_idx, 0))
            if g_len > context_length + 32:
                self.indices.append((g_idx, g_len - context_length - 1))

    def _get_memmap(self):
        if self._memmap is None:
            total_tokens = int(self.offsets[-1])
            self._memmap = np.memmap(
                self.tokens_path, dtype=np.uint16, mode="r", shape=(total_tokens,)
            )
        return self._memmap

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        g_idx, local_start = self.indices[idx]
        g_start = int(self.offsets[g_idx])
        g_end = int(self.offsets[g_idx + 1])

        max_len = self.context_length + 1
        read_start = g_start + local_start
        read_end = min(g_end, read_start + max_len)

        mm = self._get_memmap()
        raw = mm[read_start:read_end].astype(np.int64)

        if len(raw) < max_len:
            seq = np.full(max_len, self.pad_id, dtype=np.int64)
            seq[: len(raw)] = raw
        else:
            seq = raw

        x = torch.from_numpy(seq[:-1].copy())
        y = torch.from_numpy(seq[1:].copy())
        return x, y

    # Trích xuất tối đa max_games ván cờ dưới dạng danh sách token ID phục vụ hàm evaluate_legal_move_rate
    def sample_games_as_lists(self, max_games: int = 1000) -> list:
        mm = self._get_memmap()
        num_games = min(max_games, len(self.offsets) - 1)
        return [
            mm[int(self.offsets[i]) : int(self.offsets[i + 1])]
            .astype(np.int64)
            .tolist()
            for i in range(num_games)
        ]


# Đóng gói DataLoader cho Train/Val/Test từ bộ dữ liệu memmap
def get_dataloaders(
    batch_size: int = Config.BATCH_SIZE,
    force_rebuild: bool = False,
    max_games: int = Config.MAX_GAMES,
    processed_dir: str = Config.PROCESSED_DIR,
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

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": Config.NUM_WORKERS,
        "pin_memory": Config.PIN_MEMORY,
    }
    if Config.NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    # Lấy mẫu 1.000 ván Test cho bài đo Legal Move Rate (nhẹ RAM, đủ 2.500 thế cờ)
    test_games_sample = test_ds.sample_games_as_lists(max_games=1000)
    return tokenizer, train_loader, val_loader, test_loader, test_games_sample, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tiền xử lý PGN sang định dạng nhị phân numpy.memmap (chạy bằng CPU trên Kaggle)"
    )
    parser.add_argument("--data-dir", type=str, default=Config.DATA_DIR)
    parser.add_argument("--output-dir", type=str, default=Config.PROCESSED_DIR)
    parser.add_argument("--max-games", type=int, default=Config.MAX_GAMES)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    build_memmap_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_games=args.max_games,
        force_rebuild=args.force_rebuild,
    )
