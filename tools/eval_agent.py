#!/usr/bin/env python3
"""Agent 评测：20 条用例，统计工具选择准确率与答案命中率。

用法：python3 tools/eval_agent.py [agent_addr]
前提：先起 serving(18081) 和 agent(18083)。
"""
import json
import re
import sys
import urllib.request

AGENT = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18083/v1/agent"

# (问题, 期望工具, 答案关键词)
CASES = [
    ("qwen2.5-0.5b 每 token KV 多少字节", "calc_kv_bytes", "12288"),
    ("7B 模型 32 层 8 头 128 维 fp16 每 token KV 多少字节", "calc_kv_bytes", "131072"),
    ("13B 模型 40 层 40 头 128 维 fp16 每 token 多少字节", "calc_kv_bytes", "819200"),
    ("1.5B 模型 28 层 2 头 128 维 fp16 每 token 多少字节", "calc_kv_bytes", "28672"),
    ("3B 模型 26 层 8 头 128 维 q8 每 token 多少字节", "calc_kv_bytes", "53248"),
    ("0.5B 模型 24 层 2 头 64 维 fp16 每 token 多少字节", "calc_kv_bytes", "12288"),
    ("72B 模型 80 层 8 头 128 维 fp16 每 token 多少字节", "calc_kv_bytes", "327680"),
    ("1B 模型 16 层 8 头 64 维 fp16 每 token 多少字节", "calc_kv_bytes", "32768"),
    ("块表是做什么的", "search_docs", "块"),
    ("抢占保留的是 token 还是 KV 块", "search_docs", "token"),
    ("低水位回收为什么反而变慢", "search_docs", "TTFT"),
    ("前缀复用实测占比是多少", "search_docs", "86.6"),
    ("服务为什么只用一个 worker", "search_docs", "worker"),
    ("分片 prefill 为什么没有收益", "search_docs", "预算"),
    ("一致性哈希移除节点迁移多少", "search_docs", "1/3"),
    ("2.9k QPS 是怎么测的", "search_docs", "QPS"),
    ("块不足时会发生什么", "search_docs", "抢占"),
    ("kv 量化到 q8_0 有什么用", "search_docs", "6144"),
    ("前缀缓存用什么数据结构", "search_docs", "Trie"),
    ("停服为什么分两段", "search_docs", "drain"),
]


def ask(question):
    data = json.dumps({"question": question}).encode()
    req = urllib.request.Request(AGENT, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def first_tool(trace):
    for t in trace:
        if "tool" in t:
            return t["tool"]
    return ""


def main():
    tool_ok = ans_ok = 0
    for q, exp_tool, kw in CASES:
        try:
            out = ask(q)
        except Exception as e:
            print(f"  ERR  | {q[:28]:28s} | {e}")
            continue
        got_tool = first_tool(out.get("trace", []))
        ans = out.get("answer", "")
        t_hit = got_tool == exp_tool
        a_hit = kw.lower() in ans.lower()
        tool_ok += t_hit
        ans_ok += a_hit
        flag = "OK  " if (t_hit and a_hit) else ("半  " if (t_hit or a_hit) else "MISS")
        print(f"  {flag} | {q[:28]:28s} | tool={got_tool or '-':14s} | ans={'✔' if a_hit else '✘'}")

    n = len(CASES)
    print("-" * 70)
    print(f"工具选择准确率: {tool_ok}/{n} = {tool_ok / n * 100:.0f}%")
    print(f"答案命中率:     {ans_ok}/{n} = {ans_ok / n * 100:.0f}%")


if __name__ == "__main__":
    main()
