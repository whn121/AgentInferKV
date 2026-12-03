// 检索增强接口：文档切块 -> BM25 检索 -> 拼 prompt -> 调本地模型。
// 只做链路验证，检索质量见 docs/rag_demo.md。

#include "FCFSScheduler.h"
#include "Interfaces.h"
#include "LlamaCppExecutor.h"
#include "ModelConfig.h"
#include "PagedBlockManager.h"
#include "PrefixCache.h"
#include "SimulationLoop.h"
#include "doc_retriever.h"

#include <arpa/inet.h>
#include <csignal>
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
}  // namespace

int main(int argc, char** argv)
{
    // 客户端探测性连接（连上就关）会让 send 触发 SIGPIPE，默认会杀进程
    std::signal(SIGPIPE, SIG_IGN);

    if (argc < 2)
    {
        std::fprintf(stderr, "Usage: %s <model.gguf> [port] [--docs=DIR] [--k=5] [--ctx=N] [--blocks=N]\n", argv[0]);
        return 1;
    }

    const std::string model_path = argv[1];
    int port = 18082, top_k = 5, n_ctx = 4096, num_blocks = 128;
    std::string docs = "docs";
    for (int i = 2; i < argc; ++i)
    {
        if (argv[i][0] != '-') { port = std::atoi(argv[i]); continue; }
        if (std::strncmp(argv[i], "--docs=", 7) == 0) docs = argv[i] + 7;
        if (std::strncmp(argv[i], "--k=", 4) == 0) top_k = std::atoi(argv[i] + 4);
        if (std::strncmp(argv[i], "--ctx=", 6) == 0) n_ctx = std::atoi(argv[i] + 6);
        if (std::strncmp(argv[i], "--blocks=", 9) == 0) num_blocks = std::atoi(argv[i] + 9);
    }

    docsearch::Retriever store;
    store.LoadDir(docs);
    if (store.Search("x", 1).empty() && docs.empty()) { std::fprintf(stderr, "no docs\n"); return 1; }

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
    std::fprintf(stderr, "[rag] http://127.0.0.1:%d/v1/rag\n", port);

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
        if (head.rfind("POST /v1/rag", 0) == 0)
        {
            const std::string q = FindString(body, "question");
            if (q.empty())
            {
                resp = "{\"error\":\"missing question\"}\n";
            }
            else
            {
                const auto hits = store.Search(q, top_k);
                std::string ctx, src;
                for (auto& h : hits)
                {
                    const auto& ch = store.At(h.first);
                    ctx += "【" + ch.source + "】\n" + ch.text + "\n\n";
                    std::string snip = ch.text.substr(0, 300);
                    std::replace(snip.begin(), snip.end(), '\n', ' ');
                    char buf[768];
                    std::snprintf(buf, sizeof(buf), "%s{\"source\":\"%s\",\"score\":%.3f,\"snippet\":\"%s\"}",
                                  src.empty() ? "" : ",", Esc(ch.source).c_str(), h.second, Esc(snip).c_str());
                    src += buf;
                }

                const std::string prompt =
                    "根据资料回答问题，资料里没有就说不知道。\n\n" + ctx + "问题：" + q + "\n回答：";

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
                const std::string answer = exec.DetokenizeTokens(exec.GeneratedTokens(fid));

                resp = "{\"answer\":\"" + Esc(answer) + "\",\"sources\":[" + src + "]}\n";
            }
        }
        else if (head.rfind("GET /healthz", 0) == 0)
        {
            resp = "{\"status\":\"ok\"}\n";
        }
        else
        {
            resp = "{\"error\":\"not found\"}\n";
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
