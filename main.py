import os
import argparse
from config import Config


# Khởi chạy chế độ chơi cờ tương tác trên giao diện OpenCV với bộ suy luận ChessLLM
def mode_play():
    print("Khởi động chương trình ChessLLM...")
    Config.ensure_dirs()

    if not os.path.exists(Config.BEST_MODEL_PATH):
        print(f"Cảnh báo: Chưa tìm thấy file trọng số tại '{Config.BEST_MODEL_PATH}'.")
        print(
            "Vui lòng chạy lệnh 'python main.py --mode train' để huấn luyện mô hình trước, hoặc đánh tạm với trọng số khởi tạo."
        )
    else:
        print(f"Đang nạp trọng số mô hình: {os.path.basename(Config.BEST_MODEL_PATH)}")

    # Lazy Import theo thứ tự: PyTorch Engine trước, OpenCV GUI sau để tránh xung đột DLL
    from ai.engine import ChessLLMEngine
    from game.controller import ChessGameController
    from game.gui import ChessOpenCVGUI

    engine = ChessLLMEngine(checkpoint_path=Config.BEST_MODEL_PATH)
    controller = ChessGameController(engine=engine)
    gui = ChessOpenCVGUI(controller=controller)
    gui.run()


# Khởi chạy quy trình huấn luyện Học sâu và đánh giá tự động (Benchmark) cho mạng Transformer ChessGPT
def mode_train(epochs: int, max_games: int, from_scratch: bool, rebuild_data: bool):
    print("Khởi động chế độ huấn luyện và đánh giá Benchmark ChessLLM...")
    from ai.trainer import train_and_benchmark

    train_and_benchmark(
        epochs=epochs,
        max_games=max_games,
        resume=not from_scratch,
        rebuild_data=rebuild_data,
    )


# Hàm chính phân tích tham số dòng lệnh (CLI) và điều hướng chế độ hoạt động của chương trình
def main():
    parser = argparse.ArgumentParser(
        description="Chương trình Đánh Cờ Vua ChessLLM sử dụng mạng Transformer (ChessGPT)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["play", "train"],
        default="play",
        help="Chế độ chạy: play (mặc định) hoặc train",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=Config.EPOCHS,
        help="Số vòng lặp huấn luyện khi ở chế độ train",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=Config.MAX_GAMES,
        help="Số ván cờ tối đa đọc từ thư mục data/",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Huấn luyện lại từ đầu, bỏ qua trọng số cũ",
    )
    parser.add_argument(
        "--rebuild-data",
        action="store_true",
        help="Bắt buộc đọc và mã hóa lại các file .pgn",
    )
    args = parser.parse_args()

    if args.mode == "train":
        mode_train(
            epochs=args.epochs,
            max_games=args.max_games,
            from_scratch=args.from_scratch,
            rebuild_data=args.rebuild_data,
        )
    else:
        mode_play()


if __name__ == "__main__":
    main()
