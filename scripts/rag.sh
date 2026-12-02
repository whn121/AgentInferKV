#!/usr/bin/env bash
# 启动 RAG 演示服务（复用同一套模型与调度）
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-$HOME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
PORT="${2:-18082}"
BUILD="${BUILD_DIR:-build_real}"
[ -x "./$BUILD/agentinferkv_rag" ] || {
    cmake -S . -B "$BUILD" -DUSE_LLAMA_CPP=ON > /dev/null
    cmake --build "$BUILD" -j"$(nproc)" --target agentinferkv_rag
}
exec "./$BUILD/agentinferkv_rag" "$MODEL" "$PORT" --docs="$PWD/docs" --k=5 --ctx=4096
