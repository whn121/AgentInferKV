# 多级 KV（GPU → CPU offload）· 设计

## 1. 为什么做

现在块不够只有两条路：取消请求，或 recompute 抢占（丢掉 KV 重算）。
生产系统还有第三条：**把冷块的 KV 换出到主机内存（或 SSD），需要时再换回来**。

对应真实 JD（SenseTime 推理系统实习）：
> 参与 GPU 显存、主机内存及 SSD 上的多级 KV Cache 系统设计，优化缓存复用、淘汰、预取与跨节点传输。

## 2. 三种策略对比（你要能讲清取舍）

| 策略 | 省显存 | 代价 | 适合 |
|---|---|---|---|
| 取消 | 是 | 请求失败 | 过载保护 |
| recompute | 是 | 重算 prefill（算力） | 前缀复用率低、算力富余 |
| offload/swap | 是 | PCIe 拷贝（带宽） | 算力紧张、显存紧张 |

**面试要点**：这不是"哪个更好"，是"算力贵还是带宽贵"。prefill 越长的模型，recompute 越亏。

## 3. 数据结构

```cpp
struct BlockMeta {
    BlockId id;
    enum class Location { Gpu, Host, Free } loc;
    uint64_t last_used_tick;
};

class TieredBlockManager {
    // GPU 侧：现有 PagedBlockManager 的 free_blocks_ + ref_counts_
    // Host 侧：一个 host 池（固定块数），存换出的 KV
    // 淘汰：按 LRU 选"引用计数为 0 的块"换出
    bool Offload(BlockId id);     // GPU -> Host
    bool Prefetch(BlockId id);    // Host -> GPU（需要先有空间）
};
```

## 4. 触发时机

- **块分配失败**（`CanAllocate == false`）：先尝试 `Offload` 若干 LRU 块，成功后再分配；
- **prefill 完成、请求结束**：块引用归零后不立即回池，而是进"可换出"队列；
- **反向**：请求命中某前缀、但该前缀的块在 Host → 先 `Prefetch` 再 `seq_cp`。

## 5. 指标（做完要能报）

| 指标 | 含义 |
|---|---|
| offload 次数 / 字节 | 换出了多少 |
| prefetch 命中率 | 换回来的块有多大比例被真正用到 |
| 完成率 | 同样池子下，三种策略各完成多少请求 |
| p99 TTFT 变化 | 换入换出的延迟代价 |

## 6. 最小可行版本（建议先做这个）

不做真 PCIe：用 `SimulatedCellExecutor` 的 host 缓冲模拟，只统计"换出/换入的块数与字节"。
**能跑出"三种策略的完成率与延迟对比"就够讲了**，真拷贝可以后补。

## 7. 陷阱

- 被缓存的块（PrefixCache 持有引用）**不能**换出，否则下次命中会拿到空块；
- 换出期间该块的 `ref_counts_` 必须保持 > 0，否则会被别处回收；
- 换入要有"预留位"，否则换入时又没空间 → 活锁。


---

## 8. 实测：低水位回收缓存（2026-12-01）

### 实现了什么

- `PrefixCache::EvictOneForPressure()`：块不足时主动回收一个「叶子 + 无活跃引用」的缓存块；
- `SimulationLoop::SetCachePressureEviction(true)`：每轮检查空闲块是否低于 **池子的 1/8**，
  低于就回收最多 4 块；
- `SimulationResult::cache_evictions`：统计回收次数；
- 对照工具：`tools/pressure_demo.cpp`。

### 结果（60 请求，共享 96-token 前缀）

```
pool=24（紧张）
evict=off   done=60  preempt=3  ttft_p50=6.0ms   ttft_p99=13.3ms
evict=on    done=60  preempt=0  ttft_p50=33.2ms  ttft_p99=64.4ms

pool=48（宽松）
evict=off   done=60  preempt=1  ttft_p50=5.7ms   ttft_p99=11.0ms
evict=on    done=60  preempt=0  ttft_p50=5.7ms   ttft_p99=6.0ms
```

### 结论（这是重点）

- **宽松池子**：回收让 p99 从 11.0 → 6.0ms，因为避免了抢占重算；
- **紧张池子**：回收后 p50 从 6.0 → 33.2ms，**反而慢了 5 倍**。
  原因：池子太小，刚回收的块马上又要重建，缓存被反复冲刷（thrashing），
  每次都要重新 prefill。

**所以"缓存回收"不是免费午餐**：
> 池子够大时，回收缓存换完成率是赚的；池子太小，回收会把复用率打穿，得不偿失。

### 面试怎么说

> "我做了低水位回收：空闲块低于 1/8 就回收缓存。实测发现，池子宽松时 p99 从 11ms 降到 6ms；
> 但池子只有 24 块时，p50 从 6ms 涨到 33ms——因为缓存被反复冲刷。
> 结论是回收要有水位策略，不能见底就扔。"

### 边界（必须说）

- 这是**回收（drop）**，不是**下沉（offload）**：块回池后内容就没了；
- 真正的多级 KV 需要 host 池 + 预取 + 缓存节点重绑定（见第 3 节），还没做。
