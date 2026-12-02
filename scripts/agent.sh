#!/usr/bin/env bash
# 启动 Agent（独立进程，通过 HTTP 调推理服务）
# 先起服务：./scripts/serve.sh
set -euo pipefail
cd "$(dirname "$0")/.."
UPSTREAM="${1:-127.0.0.1:18081}"
PORT="${2:-18083}"
BUILD="${BUILD_DIR:-build}"

[ -x "./$BUILD/agentinferkv_agent" ] || {
    cmake -S . -B "$BUILD" > /dev/null
    cmake --build "$BUILD" -j"$(nproc)" --target agentinferkv_agent
}
exec "./$BUILD/agentinferkv_agent" --upstream="$UPSTREAM" --docs="$PWD/docs" --rounds=3 --port="$PORT"
