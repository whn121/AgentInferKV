#!/usr/bin/env bash
# 启动最小 Agent（工具循环），复用同一套模型与调度
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-$HOME/models/qwen3-5-4B-Q4_K_M.gguf}"
PORT="${2:-18083}"
BUILD="${BUILD_DIR:-build_real}"
[ -x "./$BUILD/agentinferkv_agent" ] || {
    cmake -S . -B "$BUILD" -DUSE_LLAMA_CPP=ON > /dev/null
    cmake --build "$BUILD" -j"$(nproc)" --target agentinferkv_agent
}
exec "./$BUILD/agentinferkv_agent" "$MODEL" "$PORT" --docs="$PWD/docs" --ctx=4096 --rounds=3
