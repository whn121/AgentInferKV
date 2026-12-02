# 最小 Agent（工具调用循环）

> 在 AgentInferKV 上新增，不新建项目。复用同一套模型、调度与文档检索。

## 跑法

```bash
./scripts/agent.sh                  # 默认 4B 模型、端口 18083
curl -s -X POST localhost:18083/v1/agent \
  -d '{"question":"qwen2.5-0.5b 每 token KV 多少字节"}'
```

## 循环长什么样

```
问题 ──> 模型输出一行：
          TOOL:工具名(参数)      → 执行工具，把"观察"拼回 prompt，再来一轮（最多 3 轮）
          或 ANSWER:最终回答     → 结束
```

两个工具：
- `search_docs(查询词)`：BM25 检索项目文档；
- `calc_kv_bytes(layers, kv_heads, head_dim, bytes)`：算每 token KV 字节数。

返回里带 `trace`，能看到每一轮调了什么工具、成不成功。

## 实测（4B 模型，RTX 4060 8GB）

**问题 1**：`qwen2.5-0.5b 每 token 的 KV 占多少字节`

```json
{"answer":"qwen2.5-0.5b 每 token 的 KV 占用 12288 字节。",
 "trace":[{"round":0,"action":"tool","tool":"calc_kv_bytes","ok":true},
          {"round":1,"action":"answer"}]}
```
✅ 正确选了计算工具，算对 12288（24×2×64×2×2）。

**问题 2**：`抢占的时候保留了什么`

```
trace: search_docs → answer
answer: 检索片段原文（不是正确答案）
```
❌ 检索命中了 `rag_demo.md`，但它只是评测记录，答案不在里面。

## 已知问题（必须说）

| 问题 | 原因 |
|---|---|
| **0.5B 模型完全不按格式输出** | 指令遵循能力不足，循环退化成"直接回答" |
| 4B 能按格式，但**工具选择会错** | 加了 3 个 one-shot 示例后，"算字节"这类才稳定 |
| 答案正确性受限于检索质量 | BM25 命中 3/8 的老问题 |
| 检索会命中"评测记录"类文档 | 文档里出现了问题原文，形成自我污染 |

## 面试怎么说（诚实版）

> "我在推理服务上加了一个最小 Agent 循环：模型输出 TOOL/ANSWER，最多 3 轮，带 trace。
> 4B 模型能跑通，0.5B 完全不行。工具选择在加了示例后基本可用，
> 但答案正确性受限于检索质量——这是下一步要解决的。"

## 下一步

1. 检索换 embedding（解决同义表达）；
2. 检索库排除"评测/笔记"类文档；
3. 给工具选择加约束解码（JSON schema），而不是靠模型自觉；
4. 用更大样本评测工具选择准确率。
