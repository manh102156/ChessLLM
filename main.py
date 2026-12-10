import argparse
from config import Config

# Khởi chạy máy chủ Web Chess Arena (FastAPI + WebSocket + ONNX INT8)
def mode_web(host: str, port: int, reload: bool):
    import uvicorn

    Config.ensure_dirs()
    uvicorn.run("backend.app:app", host=host, port=port, reload=reload)

# Khởi chạy quy trình huấn luyện Học sâu và đánh giá Benchmark cho mạng ChessGPT
def mode_train(epochs: int, max_games: int, from_scratch: bool, rebuild_data: bool):
    from ai.trainer import train_and_benchmark

    train_and_benchmark(
        epochs=epochs,
        max_games=max_games,
        resume=not from_scratch,
        rebuild_data=rebuild_data,
    )

# Phân tích tham số dòng lệnh và điều hướng chế độ chạy
def main():
    parser = argparse.ArgumentParser(description="ChessLLM Arena — Web Chess & Deep Learning Trainer")
    parser.add_argument("--mode", choices=["web", "train"], default="web", help="Chế độ chạy: web (mặc định) hoặc train")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Địa chỉ bind cho máy chủ Web")
    parser.add_argument("--port", type=int, default=8000, help="Cổng chạy máy chủ Web")
    parser.add_argument("--reload", action="store_true", help="Bật tự động tải lại khi sửa code")
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS, help="Số epoch huấn luyện")
    parser.add_argument("--max-games", type=int, default=Config.MAX_GAMES, help="Số ván PGN tối đa")
    parser.add_argument("--from-scratch", action="store_true", help="Huấn luyện lại từ đầu")
    parser.add_argument("--rebuild-data", action="store_true", help="Mã hóa lại dữ liệu PGN")
    args = parser.parse_args()

    if args.mode == "train":
        mode_train(args.epochs, args.max_games, args.from_scratch, args.rebuild_data)
    else:
        mode_web(args.host, args.port, args.reload)

if __name__ == "__main__":
    main()
