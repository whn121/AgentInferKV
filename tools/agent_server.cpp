// 最小 Agent：TOOL/ANSWER 两行协议，最多 3 轮，返回 trace。
// 注意：0.5B 模型不按格式输出，要用 4B。

#include "FCFSScheduler.h"
#include "Interfaces.h"
#include "LlamaCppExecutor.h"
#include "ModelConfig.h"
#include "PagedBlockManager.h"
#include "PrefixCache.h"
#include "SimulationLoop.h"
#include "doc_retriever.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

using namespace agentinferkv;

namespace
{
    struct ToolResult { bool ok = false; std::string text; };

    ToolResult CallTool(docsearch::Retriever& store, const std::string& name,
                        const std::vector<std::string>& args)
    {
        if (name == "search_docs")
        {
            const std::string q = args.empty() ? "" : args[0];
            if (q.empty()) return {false, "需要查询词"};
            const auto hits = store.Search(q, 3);
            if (hits.empty()) return {true, "没有检索到相关内容"};
            std::string out;
            for (auto& h : hits) out += store.At(h.first).text.substr(0, 160) + "\n";
            return {true, out};
        }
        if (name == "calc_kv_bytes")
        {
            if (args.size() < 4) return {false, "需要 4 个参数"};
            const long long v = std::atoll(args[0].c_str()) * std::atoll(args[1].c_str()) *
                                std::atoll(args[2].c_str()) * std::atoll(args[3].c_str()) * 2;
            return {true, std::to_string(v) + " B/token"};
        }
        return {false, "未知工具: " + name};
    }

    struct Step { bool is_tool = false; std::string tool; std::vector<std::string> args; std::string answer; };

    Step Parse(const std::string& text)
    {
        Step s;
        const auto t = text.find("TOOL:");
        const auto a = text.find("ANSWER:");
        if (t != std::string::npos && (a == std::string::npos || t < a))
        {
            const auto lp = text.find('(', t);
            const auto rp = text.find(')', lp == std::string::npos ? t : lp);
            if (lp != std::string::npos && rp != std::string::npos)
            {
                s.is_tool = true;
                s.tool = text.substr(t + 5, lp - t - 5);
                s.tool.erase(std::remove_if(s.tool.begin(), s.tool.end(), ::isspace), s.tool.end());
                std::string inner = text.substr(lp + 1, rp - lp - 1), cur;
                for (char c : inner)
                {
                    if (c == ',') { s.args.push_back(cur); cur.clear(); }
                    else cur += c;
                }
                if (!cur.empty()) s.args.push_back(cur);
                for (auto& x : s.args) x.erase(std::remove(x.begin(), x.end(), '"'), x.end());
                return s;
            }
        }
        s.answer = (a != std::string::npos) ? text.substr(a + 7) : text;   // 不按格式就直接当回答
        return s;
    }

    std::string FindString(const std::string& b, const char* k)
    {
        const std::string n = std::string("\"") + k + "\"";
        auto p = b.find(n); if (p == std::string::npos) return "";
        p = b.find(':', p); if (p == std::string::npos) return "";
        p = b.find('"', p); if (p == std::string::npos) return "";
        auto q = b.find('"', p + 1); if (q == std::string::npos) return "";
        return b.substr(p + 1, q - p - 1);
    }

    std::string Esc(const std::string& s)
    {
        std::string o;
        for (char c : s)
        {
            if (c == '"' || c == '\\') { o += '\\'; o += c; }
            else if (c == '\n') o += "\\n";
            else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
            else o += c;
        }
        return o;
    }

    void SendAll(int fd, const std::string& s)
    {
        std::size_t off = 0;
        while (off < s.size())
        {
            const ssize_t n = ::send(fd, s.data() + off, s.size() - off, 0);
            if (n <= 0) return;
            off += static_cast<std::size_t>(n);
        }
    }

    std::string ReadRequest(int fd)
    {
        std::string raw; char buf[4096];
        for (;;)
        {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<std::size_t>(n));
            if (raw.find("\r\n\r\n") != std::string::npos) break;
        }
        const auto p = raw.find("Content-Length:");
        if (p == std::string::npos) return raw;
        const int want = std::atoi(raw.c_str() + p + 15);
        const auto he = raw.find("\r\n\r\n");
        if (he == std::string::npos) return raw;
        while (static_cast<int>(raw.size() - (he + 4)) < want)
        {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<std::size_t>(n));
        }
        return raw;
    }

    const char* kToolDoc =
        "工具：\n"
        "1. search_docs(查询词)：检索项目文档\n"
        "2. calc_kv_bytes(layers, kv_heads, head_dim, bytes_per_elem)：算每 token KV 字节\n"
        "输出一行：TOOL:工具名(参数) 或 ANSWER:回答\n"
        "例：问\"qwen2.5-0.5b 每 token KV 多少字节\"（24 层/2 头/64 维/fp16）→ TOOL:calc_kv_bytes(24,2,64,2)\n";
}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "Usage: %s <model.gguf> [port] [--docs=DIR] [--ctx=N] [--blocks=N] [--rounds=3]\n", argv[0]);
        return 1;
    }

    const std::string model_path = argv[1];
    int port = 18083, n_ctx = 4096, num_blocks = 256, rounds_max = 3;
    std::string docs = "docs";
    for (int i = 2; i < argc; ++i)
    {
        if (argv[i][0] != '-') { port = std::atoi(argv[i]); continue; }
        if (std::strncmp(argv[i], "--docs=", 7) == 0) docs = argv[i] + 7;
        if (std::strncmp(argv[i], "--ctx=", 6) == 0) n_ctx = std::atoi(argv[i] + 6);
        if (std::strncmp(argv[i], "--blocks=", 9) == 0) num_blocks = std::atoi(argv[i] + 9);
        if (std::strncmp(argv[i], "--rounds=", 9) == 0) rounds_max = std::atoi(argv[i] + 9);
    }

    docsearch::Retriever store;
    store.LoadDir(docs);

    LlamaCppExecutor exec(model_path, 99, n_ctx, 2, "f16");
    ModelConfig config;
    config.num_layers = exec.NumLayers();
    config.num_kv_heads = exec.NumKvHeads();
    config.head_dim = exec.HeadDim();
    config.dtype_bytes = 2;
    config.block_size = 16;
    config.num_blocks = num_blocks;

    int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::perror("bind"); return 1; }
    ::listen(sock, 8);
    std::fprintf(stderr, "[agent] http://127.0.0.1:%d/v1/agent\n", port);

    uint64_t next_id = 1;
    for (;;)
    {
        const int c = ::accept(sock, nullptr, nullptr);
        if (c < 0) continue;
        const std::string raw = ReadRequest(c);
        const auto he = raw.find("\r\n\r\n");
        const std::string head = raw.substr(0, he == std::string::npos ? raw.size() : he);
        const std::string body = he == std::string::npos ? "" : raw.substr(he + 4);

        std::string resp;
        const std::string q = (head.rfind("POST /v1/agent", 0) == 0) ? FindString(body, "question") : "";
        if (q.empty())
        {
            resp = "{\"error\":\"missing question\"}\n";
        }
        else
        {
            std::string trace = "[";
            std::string convo = std::string(kToolDoc) + "\n";
            std::string answer;

            for (int round = 0; round < rounds_max; ++round)
            {
                const std::string prompt = convo + "问题：" + q + "\n下一步：";
                Request r;
                r.id = next_id++;
                r.max_new_tokens = 64;
                r.prompt_text = prompt;
                r.prompt_tokens = exec.TokenizeText(prompt);

                FCFSScheduler sched;
                PagedBlockManager mgr(config);
                PrefixCache cache(&mgr, 0);
                std::vector<Request> reqs; reqs.push_back(std::move(r));
                SimulationLoop loop(config, sched, mgr, exec, &cache);
                auto result = loop.Run(std::move(reqs));
                const RequestId fid = result.completed.empty() ? 0 : result.completed.front().id;
                const Step st = Parse(exec.DetokenizeTokens(exec.GeneratedTokens(fid)));

                if (trace.size() > 1) trace += ",";
                if (!st.is_tool)
                {
                    answer = st.answer;
                    trace += "{\"round\":" + std::to_string(round) + ",\"action\":\"answer\"}";
                    break;
                }

                const auto tr = CallTool(store, st.tool, st.args);
                trace += "{\"round\":" + std::to_string(round) + ",\"tool\":\"" + Esc(st.tool) +
                         "\",\"ok\":" + (tr.ok ? "true" : "false") + "}";
                convo += "问题：" + q + "\n已调用 " + st.tool + "，观察：\n" + tr.text + "\n";
                answer = tr.text;   // 兜底：到轮次上限就用最后一次观察
            }
            trace += "]";
            resp = "{\"answer\":\"" + Esc(answer) + "\",\"trace\":" + trace + "}\n";
        }

        char header[192];
        std::snprintf(header, sizeof(header),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
            "Connection: close\r\n\r\n", resp.size());
        SendAll(c, header);
        SendAll(c, resp);
        ::close(c);
    }
}
