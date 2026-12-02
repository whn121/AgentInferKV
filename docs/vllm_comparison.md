# vLLM 关键机制 vs 我的实现（对比笔记）

> 用途：面试时能说"我读过生产实现，它这么做，我这么做，因为___"。
> 注意：vLLM 版本迭代快，下面是 V1 架构的主干；细节以你读到的版本为准，不要背具体行号。

## 1. 块管理

| | vLLM | AgentInferKV |
|---|---|---|
| 块的身份 | `block_id` + `ref_cnt` + `block_hash`（前缀哈希） | `BlockId` + `ref_counts_` |
| 逻辑→物理 | 每个 sequence 一张 block table | `tables_[req]` 存 `logical_to_physical` |
| 前缀命中 | 用"块 token 的哈希"查 `block_hash → block_id` | Trie 逐块比较 token 序列 |
| 共享方式 | 两个 sequence 的 block table **指向同一物理块** | `seq_cp` 复制/打标记到目标 seq |

**核心差异**：vLLM 靠"指针共享"，我靠"执行层复制"。前者省显存，后者省计算。

## 2. 调度

| | vLLM | 我的 |
|---|---|---|
| 粒度 | iteration-level（每步决定谁 prefill、谁 decode） | 事件驱动 + 一次一个阶段 |
| prefill | chunked（按 token 预算切片） | 整段 prefill，会阻塞 decode |
| 抢占 | 优先 recompute；V0 支持 swap | recompute（Self / Victim） |
| 准入 | 按"本步 token 预算 + 块预算" | 按"净需求块数" |

**我要补的**：chunked prefill + 每步混合 decode 与 prefill（见 `continuous_batching_design.md`）。

## 3. 前缀缓存

| | vLLM | 我的 |
|---|---|---|
| 键 | 块级哈希链（前缀哈希） | Trie 的 token 序列 |
| 淘汰 | LRU + 引用计数为 0 才可回收 | LRU 叶子 + ref_count == 0 |
| 一致性 | 块内容不可变，命中即安全 | 依赖"缓存持有引用"防止被回收 |

**可以讲的一句话**：
> "vLLM 用哈希链做前缀索引，查找是 O(1) 的哈希表命中；我用 Trie，查找是 O(块数) 的逐块比较，但 Trie 天然支持'最长匹配'，不需要为每个前缀单独存 key。"

## 4. 执行面

| | vLLM | 我的 |
|---|---|---|
| attention | 自研 PagedAttention kernel，按 block table gather | 调 llama.cpp，KV 在它内部管理 |
| KV 布局 | 按块组织，kernel 直接寻址 | 连续 KV + `seq_cp` |
| 批处理 | continuous batching + CUDA graph | 模拟批处理，无 kernel |

**边界话术**：
> "PagedAttention 的核心是 kernel 里按 block table 做 gather。我做了个 CPU 参考实现验证这个寻址过程（`tools/paged_attention_ref.cpp`），但生产级 kernel 我没写过，我的共享是靠 `seq_cp`。"

## 5. 我读完要能回答的四个问题

1. vLLM 为什么用块级哈希做前缀索引，而不是整段字符串哈希？
2. chunked prefill 解决的是什么问题？代价是什么？
3. 抢占时 recompute 和 swap 分别适合什么负载？
4. block table 在 kernel 里怎么参与 attention 的地址计算？
