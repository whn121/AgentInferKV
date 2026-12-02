# 连续批处理（Continuous Batching）· 设计 + 你要写的部分

## 1. 现在的问题

`SimulationLoop` 是"事件驱动 + 一次只推进一个请求的一个阶段"：
一个请求的 prefill 跑完，才轮到别人；prefill 期间，其他请求的 decode 被推迟。

后果：**一个长 prompt 会拖慢所有正在 decode 的请求的 TPOT**。
`ablation_matrix` 里 `sync` 一列就是把这个缺陷放大后的对照。

## 2. 目标（vLLM 的 iteration-level scheduling）

每个 iteration 做三件事：

```
1) 收集本轮到期的 decode 请求 → 批量执行
2) 若有空闲块，从 waiting 里取 1 个请求，做一段 chunk prefill（最多 chunk_size 个 token）
3) 推进时间
```

关键：**prefill 被切成分片**，一个 iteration 只吃固定预算，不会独占整个调度周期。

## 3. 需要改的地方

### 3.1 请求要记"prefill 进度"

`include/Interfaces.h` 的 `Request` 增加：

```cpp
int prefilled_tokens = 0;   // 已经 prefill 到第几个 token
```

### 3.2 执行器要支持"只 prefill 一段"

`IInferenceExecutor` 已有 `PrefillTokens(req, tokens)`，语义是"算这些 token 的 KV"。
你要做的是：**每次只传 `[prefilled_tokens, prefilled_tokens + chunk)` 这一段**，
算完把 `prefilled_tokens` 推到新位置。

### 3.3 主循环改造（**这一块你来写**）

位置：`src/SimulationLoop.cpp` 第四步（处理完成事件）附近。

伪代码：

```cpp
// 每个 iteration：
// ① decode 批量
std::vector<std::size_t> decode_ready;
for (i : running)
    if (running[i].req.state == kDecode && 到期)
        decode_ready.push_back(i);
if (!decode_ready.empty()) executor_.DecodeBatch(...);

// ② 取一个 waiting 做 chunk prefill
if (!waiting.empty()) {
    Request& w = waiting.front();
    const int remain = w.PromptLen() - w.prefilled_tokens;
    const int chunk = std::min(remain, config_.chunk_tokens);   // 比如 128
    // 分配块（按 prefilled_tokens + chunk 计算净需求）
    // 调 executor_.PrefillTokens(w, tokens[prefilled..prefilled+chunk])
    // w.prefilled_tokens += chunk;
    // 若 prefilled_tokens == PromptLen()，转入 decode 状态
}
```

## 4. 你要交的东西

1. `SimulationLoop::Run` 里的 iteration 改造（上面的 ②）；
2. `Request` 增加 `prefilled_tokens` 并保证它参与 `CanAllocate` 的净需求计算；
3. 一个开关 `SetChunkPrefill(int chunk_tokens)`，`0` 表示关闭（保持旧行为）。

## 5. 验收标准（我会按这个检查）

| 指标 | 期望 |
|---|---|
| 开关关闭时 | 现有 13 个测试全过，行为不变 |
| 开启后 | `ablation` 里 `cont + chunk` 的 `ttft_p99` 明显低于 `sync` |
| 正确性 | 每个请求的 `prefilled_tokens` 最终等于 `PromptLen()`，且 prefill 总 token 数不变 |
| 边界 | chunk 小于剩余长度、chunk 大于剩余长度、剩余为 0，三种情况都要有用例 |

## 6. 常见坑（提前告诉你）

- **块要按"prefilled + chunk"算净需求**，只算 chunk 会少分块；
- chunk 边界要和 `block_size` 对齐，否则最后一个分片跨块，`AppendToken` 会失败；
- 别忘了把 `cached_prefix_len` 从 prefill 量里扣掉（命中前缀不用再算）；
- 抢占时 `prefilled_tokens` 要重置为 0（recompute 从头算）。


---

## 8. 实测结论（2026-12-01）：分片实现了，但**还测不出收益**

### 做了什么

- `Request` 增加 `prefilled_tokens`；
- `IInferenceExecutor::PrefillChunk(req, view, start, count)`（默认退化为整段 Prefill）；
- `SimulationLoop::SetChunkPrefill(n)`：每次事件只 prefill 一段，`0` 关闭；
- 抢占重排时 `prefilled_tokens` 清零；
- `tools/chunk_demo.cpp` 对照不同 chunk 大小。

### 结果

```
requests=60 prompt=1536 max_new=8 pool=512
chunk  done  ttft_p50  ttft_p99  tpot_p99  rps
0      60    10.4      10.4      0.6       508.47
16     60    10.4      10.4      0.6       508.47
64     60    10.4      10.4      0.6       508.47
128    60    10.4      10.4      0.6       508.47
```

**分片路径确实在跑（13/13 测试仍通过），但所有指标完全一致。**

### 为什么

执行器的成本是**按请求**记的：

```
cost = base_prefill + per_token × N
```

切成 k 片后，总成本仍然是 `base + per_token × N`（base 只在第一片收）。
模拟器里没有"共享算力"这个约束——A 在 prefill，不会让 B 的 decode 变慢。
所以分片只是把同一段时间切碎，谁也没被让路。

而 vLLM 的 chunked prefill 之所以有效，是因为它有一个**全局预算**：

```
每 tick 最多处理 max_num_batched_tokens 个 token
  prefill 吃多了 → decode 这一步就排不上 → decode 被拖慢
```

### 所以要真正量化收益，前置条件是

给模拟器加一个**全局 batch 预算模型**：

```cpp
struct BatchCostModel {
    int max_tokens_per_step = 2048;   // 一个 tick 的 token 预算
    // 每 tick：先给所有到期 decode 各 1 token，剩余预算给一个 prefill 分片
};
```

没有这个模型，chunked prefill 只能证明"实现正确"，证明不了"性能更好"。

**面试怎么说（诚实版）**：
> "我实现了分片 prefill 的调度，但在我的模拟器里没测出差异——因为执行器成本是按请求记的，
> 没有共享算力预算。要量化收益，得先引入全局 batch token 预算，这样长 prefill 才会挤占 decode。"

这句话比硬编一个"提升 30%"值钱得多。
