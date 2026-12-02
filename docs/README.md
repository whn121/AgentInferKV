# 文档索引（AgentInferKV）

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| `continuous_batching_design.md` | 分片 prefill 设计 + 实测结论（为什么没收益） | 被问"连续批处理" |
| `multilevel_kv_design.md` | 多级 KV 三种策略 + 低水位回收实测 | 被问"显存不够怎么办" |
| `vllm_comparison.md` | vLLM 与自研实现的差异 | 被问"你读过 vLLM 吗" |
| `cluster_design.md` | 多机化设计（块表分片/跨机 KV/P-D 分离） | 被问"怎么支持多机" |
| `rag_notes.md` | RAG 速览（服务层不考，只求能接话） | 被问 AI 应用 |
| `serving.md` | 真实推理服务：怎么跑、设计取舍、实测数据、已知边界 | 要**运行**它的时候 |
| `change_log.md` | 所有改动：改了什么/为什么/面试怎么说 | **学习入口** |
