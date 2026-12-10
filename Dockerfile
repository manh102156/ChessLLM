FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    CHESSLLM_STOCKFISH_PATH=/usr/games/stockfish

WORKDIR /app

# Cài g++ để biên dịch lõi tìm kiếm C++17 và cài Stockfish bản Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    stockfish \
    && rm -rf /var/lib/apt/lists/*

# Cài thư viện Web nhẹ (không kéo PyTorch)
COPY requirements_web.txt .
RUN pip install --no-cache-dir -r requirements_web.txt

# Chép mã nguồn Web Arena và trọng số ONNX INT8
COPY config.py main.py ./
COPY ai ./ai
COPY backend ./backend
COPY frontend ./frontend
COPY game ./game
COPY checkpoints/chessgpt_int8.onnx ./checkpoints/chessgpt_int8.onnx
COPY checkpoints/vocab.json ./checkpoints/vocab.json

# Biên dịch lõi tìm kiếm C++ search_core.so trên Linux và cấp quyền ghi cho SQLite
RUN g++ -O3 -std=c++17 -shared -fPIC game/cpp_search/search_core.cpp -o game/cpp_search/search_core.so \
    && mkdir -p /app/data /app/saved_games \
    && chmod -R 777 /app/data /app/saved_games

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
