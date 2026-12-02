#!/usr/bin/env bash
# 一键启动真实推理服务（需要 llama.cpp CUDA 版 + 一个 gguf 模型）
#
#   ./scripts/serve.sh                        # 默认 0.5B 模型、端口 18081
#   ./scripts/serve.sh <model.gguf> 18081     # 自定义
set -euo pipefail

MODEL="${1:-$HOME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
PORT="${2:-18081}"
BUILD="${BUILD_DIR:-build_real}"

if [ ! -f "$MODEL" ]; then
    echo "找不到模型: $MODEL" >&2
    exit 1
fi

if [ ! -x "./$BUILD/agentinferkv_serving" ]; then
    echo "首次构建（链接 llama.cpp CUDA 后端）..." >&2
    cmake -S . -B "$BUILD" -DUSE_LLAMA_CPP=ON > /dev/null
    cmake --build "$BUILD" -j"$(nproc)" --target agentinferkv_serving
fi

exec "./$BUILD/agentinferkv_serving" "$MODEL" "$PORT" \
    --blocks="${BLOCKS:-64}" --ctx="${CTX:-2048}" --queue="${QUEUE:-16}"
