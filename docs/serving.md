# 真实推理服务（P0）

> 目标：让别人不用看 C++ 源码，也能用一条 curl 打到真实模型上。

## 1. 怎么跑

```bash
# 前提：llama.cpp 已按 CUDA 编译（-DGGML_CUDA=ON），且有一个 gguf 模型
./scripts/serve.sh                       # 默认 0.5B、端口 18081
# 或
./scripts/serve.sh ~/models/xxx.gguf 18081
```

三个接口：

```bash
# 推理
curl -s -X POST http://127.0.0.1:18081/v1/completions \
  -d '{"prompt":"什么是 PagedAttention：","max_tokens":16}'

# 指标（Prometheus 文本格式，可直接被 scrape）
curl -s http://127.0.0.1:18081/metrics

# 健康检查
curl -s http://127.0.0.1:18081/healthz
```

## 2. 实测数据（RTX 4060 Laptop 8GB + WSL2，qwen2.5-0.5B Q4_K_M）

| 场景 | 结果 |
|---|---|
| 冷启动首次请求 | ttft **67ms**（含 CUDA graph 捕获 / 首次 decode 固定开销） |
| 预热后（同 prompt 第 3、4 次） | ttft **3.2–3.3ms** |
| 换一个完全不同的 prompt（预热后） | ttft **5.5ms** |
| 4 并发（各 16 token） | 全部完成，总耗时 334ms；首个 64ms、其余 3.5–4ms |

> **口径说明（重要）**：预热后的下降来自**模型/图预热**，不是前缀复用。
> 执行面 `seq_cp` 复用默认关闭（长前缀下与完整 prefill 输出不一致），
> 因此本表不能解读为"前缀复用带来的加速"。
| 指标 | `serving_requests_total=4`、`serving_ttft_ms_max=64`、`queue_depth=0` |

## 3. 设计取舍：并发接入 + 串行执行

```
主线程 accept ──> 有界队列(16) ──> worker 线程 ──> SimulationLoop ──> llama.cpp
                     │
                     └─ 队列满 → 直接 503（背压，而不是无限堆积）
```

**为什么不做多线程并行推理**：
- `PagedBlockManager` / `PrefixCache` 不是线程安全的；
- llama.cpp 的 seq 在多线程同时 decode 需要额外同步；
- 现阶段的目标是"能被动、真实地被调用"，不是榨吞吐。

**代价**：多客户端是排队而不是并行算。但这恰好是后面做调度策略（公平性/优先级/优先级抢占）的入口。

## 4. 指标

| 指标 | 含义 |
|---|---|
| `serving_requests_total` | 已完成请求数 |
| `serving_requests_failed_total` | 未正常完成的请求 |
| `serving_tokens_total` | 生成 token 总数 |
| `serving_queue_depth` | 当前排队深度 |
| `serving_queue_rejected_total` | 因队列满被拒的请求（背压） |
| `serving_ttft_ms_sum/count/max` | TTFT 累计与最大值 |
| `serving_wall_ms_sum` | 端到端耗时累计 |
| `serving_prefix_reused_tokens` | 执行层 seq_cp 复用的 token 数（需 `--kv-reuse`，默认关） |
| `serving_kv_bytes_per_token` | 模型真实 KV 占用 |

## 5. 已知边界（面试主动说）

1. **单 worker**：并发是排队，不是并行；
2. **无流式**：一次性返回整段文本，SSE 是下一阶段；
3. **前缀复用默认关**：`seq_cp` 在长前缀下与完整 prefill 输出不一致（见 README 实验四），正确性优先；
4. **只用 0.5B 测过**：4B 模型在 8GB 卡上要重新调 `--blocks/--ctx`；
5. **本机回环**：没有跨机、没有 TLS、没有鉴权。
