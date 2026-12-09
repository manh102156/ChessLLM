#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/search_core.cpp"
OUT="$SCRIPT_DIR/search_core.so"

echo "Compiling $SRC -> $OUT ..."
g++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC "$SRC" -o "$OUT"
echo "Build succeeded: $OUT"
