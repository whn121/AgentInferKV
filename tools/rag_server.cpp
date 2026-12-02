// 在已有推理服务上加一个最小 RAG 接口（不新建项目）。
//
// 做法：
//   1. 把 docs/*.md 按段落切块，建一个倒排索引（BM25-lite 打分）；
//   2. POST /v1/rag {question, k} → 检索 top-k 块 → 拼进 prompt → 调本地模型；
//   3. 返回 answer + sources（块 id 和文件名），方便核对是不是真检索到了。
//
// 为什么用 BM25 而不是向量检索：
//   向量检索要 embedding 模型和向量库，成本高；BM25 对中文用"字符二元组"就能跑，
//   而且可解释（能说出是哪些词命中）。这是刻意的取舍，不是偷懒。
//
// 复用：LlamaCppExecutor + 阻塞队列 + 单 worker，和 serving_real.cpp 同一套。

#include "FCFSScheduler.h"
#include "Interfaces.h"
#include "LlamaCppExecutor.h"
#include "ModelConfig.h"
#include "PagedBlockManager.h"
#include "PrefixCache.h"
#include "SimulationLoop.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <vector>

using namespace agentinferkv;
namespace fs = std::filesystem;

namespace
{
    // ───────── 1. 切块与索引 ─────────

    struct Chunk
    {
        std::string source;   // 文件名
        std::string text;     // 原文
        std::unordered_map<std::string, int> tf;   // 词 → 出现次数
        int len = 0;                                // 词数
    };

    // 中文按"字符二元组"切，英文按单词切。
    // 这样不依赖分词库，中文也能召回。
    void Tokenize(const std::string& s, std::vector<std::string>& out)
    {
        std::string ascii;
        std::string cjk_prev;
        auto flush_ascii = [&] {
            if (!ascii.empty())
            {
                std::transform(ascii.begin(), ascii.end(), ascii.begin(), ::tolower);
                out.push_back(ascii);
                ascii.clear();
            }
        };

        for (std::size_t i = 0; i < s.size();)
        {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80)
            {
                if (std::isalnum(c)) ascii += static_cast<char>(c);
                else flush_ascii();
                cjk_prev.clear();
                ++i;
                continue;
            }
            flush_ascii();
            // UTF-8 中文字符 3 字节（这里只处理常见区间）
            const std::size_t len = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : 2;
            if (i + len > s.size()) break;
            const std::string ch = s.substr(i, len);
            if (!cjk_prev.empty()) out.push_back(cjk_prev + ch);   // 二元组
            cjk_prev = ch;
            i += len;
        }
        flush_ascii();
    }

    class Retriever
    {
    public:
        void LoadDirectory(const std::string& dir)
        {
            for (auto& e : fs::directory_iterator(dir))
            {
                if (!e.is_regular_file()) continue;
                if (e.path().extension() != ".md") continue;
                // 个人笔记（面试/学习）不参与索引：它们是对全部主题的概述，
                // 会把具体文档挤出 top-k，让检索结果失去区分度。
                const std::string name = e.path().filename().string();
                if (name.find("面试") != std::string::npos ||
                    name.find("学习计划") != std::string::npos ||
                    name.find("代码走读") != std::string::npos ||
                    name.find("从零理解") != std::string::npos)
                {
                    continue;
                }
                LoadFile(e.path().string());
            }
            BuildIdf();
            std::fprintf(stderr, "[rag] loaded %zu chunks from %s\n", chunks_.size(), dir.c_str());
        }

        void LoadFile(const std::string& path)
        {
            std::ifstream in(path);
            if (!in) return;
            std::stringstream ss; ss << in.rdbuf();
            const std::string text = ss.str();
            const std::string name = fs::path(path).filename().string();

            // 按空行切段，过短的丢弃
            std::string para;
            std::stringstream ls(text);
            std::string line;
            // 段落太长时再切：块太大，BM25 会被"长文档"主导，短问题反而排不上。
            auto push_one = [&](const std::string& body) {
                if (body.size() < 40) return;
                Chunk c;
                c.source = name;
                // 带上文档名做上下文：只匹配正文，短查询很难命中
                c.text = "[" + name + "] " + body;
                std::vector<std::string> toks;
                Tokenize(c.text, toks);
                c.len = static_cast<int>(toks.size());
                for (auto& t : toks) c.tf[t]++;
                if (c.len > 0) chunks_.push_back(std::move(c));
            };
            auto push = [&] {
                if (para.empty()) return;
                // 按 250 字符切，尽量在换行处断开
                std::size_t start = 0;
                while (start < para.size())
                {
                    std::size_t take = std::min<std::size_t>(250, para.size() - start);
                    if (start + take < para.size())
                    {
                        const auto nl = para.rfind('\n', start + take);
                        if (nl != std::string::npos && nl > start + 80) take = nl - start;
                    }
                    push_one(para.substr(start, take));
                    start += take;
                }
                para.clear();
            };
            while (std::getline(ls, line))
            {
                if (line.empty()) { push(); continue; }
                para += line;
                para += '\n';
            }
            push();
        }

        // 返回 top-k 块的下标与分数
        std::vector<std::pair<int, double>> Search(const std::string& query, int k) const
        {
            std::vector<std::string> toks;
            Tokenize(query, toks);

            // 中文二元组会把"的是""什么""多少"这类虚词带进来，
            // 它们在几乎所有块里都出现，反而稀释了真正的关键词。
            static const char* kStop[] = {"的是","是什","什么","多少","为什","怎么","如何",
                                          "吗","呢","了","的","是","在","有","和","与","就"};
            auto is_stop = [](const std::string& t) {
                for (const char* w : kStop)
                {
                    const std::string ws(w);
                    if (t == ws) return true;
                    if (ws.size() == 3 && t.size() == 6 && t.find(ws) != std::string::npos) return true;
                }
                return false;
            };
            toks.erase(std::remove_if(toks.begin(), toks.end(), is_stop), toks.end());

            std::vector<std::pair<int, double>> scored;
            for (std::size_t i = 0; i < chunks_.size(); ++i)
            {
                double score = 0.0;
                const auto& c = chunks_[i];
                for (auto& t : toks)
                {
                    auto it = c.tf.find(t);
                    if (it == c.tf.end()) continue;
                    const double idf = Idf(t);
                    const double tf = it->second;
                    score += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * c.len / avg_len_));
                }
                if (score > 0) scored.emplace_back(static_cast<int>(i), score);
            }
            std::sort(scored.begin(), scored.end(),
                      [](auto& a, auto& b) { return a.second > b.second; });
            if (static_cast<int>(scored.size()) > k) scored.resize(static_cast<std::size_t>(k));
            return scored;
        }

        const Chunk& At(int i) const { return chunks_[static_cast<std::size_t>(i)]; }
        std::size_t Size() const { return chunks_.size(); }

    private:
        void BuildIdf()
        {
            df_.clear();
            double total = 0;
            for (auto& c : chunks_)
            {
                total += c.len;
                for (auto& kv : c.tf) df_[kv.first]++;
            }
            avg_len_ = chunks_.empty() ? 1.0 : total / static_cast<double>(chunks_.size());
            n_ = static_cast<double>(chunks_.size());
        }

        double Idf(const std::string& t) const
        {
            auto it = df_.find(t);
            const double df = (it == df_.end()) ? 0.0 : static_cast<double>(it->second);
            return std::log(1.0 + (n_ - df + 0.5) / (df + 0.5));
        }

        std::vector<Chunk> chunks_;
        std::unordered_map<std::string, int> df_;
        double avg_len_ = 1.0;
        double n_ = 0.0;
    };

    // ───────── 2. HTTP 小工具 ─────────

    std::string FindString(const std::string& body, const char* key)
    {
        const std::string needle = std::string("\"") + key + "\"";
        auto p = body.find(needle);
        if (p == std::string::npos) return "";
        p = body.find(':', p); if (p == std::string::npos) return "";
        p = body.find('"', p); if (p == std::string::npos) return "";
        auto q = body.find('"', p + 1); if (q == std::string::npos) return "";
        return body.substr(p + 1, q - p - 1);
    }

    std::string Escape(const std::string& s)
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
    if (argc < 2)
    {
        std::fprintf(stderr,
            "Usage: %s <model.gguf> [port] [--docs=DIR] [--k=3] [--ctx=N] [--blocks=N]\n"
            "  例: %s ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf 18082 --docs=$HOME/AgentInferKV2/docs\n",
            argv[0], argv[0]);
        return 1;
    }

    const std::string model_path = argv[1];
    int port = 18082;
    int top_k = 3;
    int n_ctx = 4096;
    int num_blocks = 128;
    std::string docs_dir = "docs";

    for (int i = 2; i < argc; ++i)
    {
        if (argv[i][0] != '-') { port = std::atoi(argv[i]); continue; }
        if (std::strncmp(argv[i], "--docs=", 7) == 0) docs_dir = argv[i] + 7;
        if (std::strncmp(argv[i], "--k=", 4) == 0) top_k = std::atoi(argv[i] + 4);
        if (std::strncmp(argv[i], "--ctx=", 6) == 0) n_ctx = std::atoi(argv[i] + 6);
        if (std::strncmp(argv[i], "--blocks=", 9) == 0) num_blocks = std::atoi(argv[i] + 9);
    }

    Retriever retriever;
    retriever.LoadDirectory(docs_dir);
    if (retriever.Size() == 0) { std::fprintf(stderr, "no docs loaded\n"); return 1; }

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
    std::fprintf(stderr, "[rag] listening on http://127.0.0.1:%d/v1/rag\n", port);

    uint64_t next_id = 1;
    for (;;)
    {
        const int client = ::accept(sock, nullptr, nullptr);
        if (client < 0) continue;

        const std::string raw = ReadRequest(client);
        const auto he = raw.find("\r\n\r\n");
        const std::string head = raw.substr(0, he == std::string::npos ? raw.size() : he);
        const std::string body = he == std::string::npos ? "" : raw.substr(he + 4);

        std::string response;
        if (head.rfind("POST /v1/rag", 0) == 0)
        {
            const std::string q = FindString(body, "question");
            const int k = top_k;
            if (q.empty())
            {
                response = "{\"error\":\"missing question\"}\n";
            }
            else
            {
                const auto hits = retriever.Search(q, k);
                std::string context, sources;
                for (auto& h : hits)
                {
                    const auto& c = retriever.At(h.first);
                    context += "【资料 " + c.source + "】\n" + c.text + "\n\n";
                    if (!sources.empty()) sources += ",";
                    // 截一段片段一起返回：调用方（和人）能直接看出检索得对不对
                    std::string snip = c.text.substr(0, 300);
                    std::replace(snip.begin(), snip.end(), '\n', ' ');
                    char buf[768];
                    std::snprintf(buf, sizeof(buf),
                                  "{\"source\":\"%s\",\"score\":%.3f,\"snippet\":\"%s\"}",
                                  Escape(c.source).c_str(), h.second, Escape(snip).c_str());
                    sources += buf;
                }

                const std::string prompt =
                    "根据下面的资料回答问题，资料里没有就说不知道。\n\n" + context +
                    "问题：" + q + "\n回答：";

                Request r;
                r.id = next_id++;
                r.arrival_time = 0.0;
                r.max_new_tokens = 64;
                r.prompt_text = prompt;
                r.prompt_tokens = exec.TokenizeText(prompt);

                FCFSScheduler sched;
                PagedBlockManager mgr(config);
                PrefixCache cache(&mgr, 0);
                std::vector<Request> reqs; reqs.push_back(std::move(r));
                SimulationLoop loop(config, sched, mgr, exec, &cache);
                auto result = loop.Run(std::move(reqs));

                RequestId fid = result.completed.empty() ? 0 : result.completed.front().id;
                const std::string answer = exec.DetokenizeTokens(exec.GeneratedTokens(fid));

                response = "{\"answer\":\"" + Escape(answer) + "\",\"sources\":[" + sources + "]}\n";
            }
        }
        else if (head.rfind("GET /healthz", 0) == 0)
        {
            response = "{\"status\":\"ok\",\"chunks\":" + std::to_string(retriever.Size()) + "}\n";
        }
        else
        {
            response = "{\"error\":\"not found\"}\n";
        }

        char header[192];
        std::snprintf(header, sizeof(header),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
            "Connection: close\r\n\r\n", response.size());
        SendAll(client, header);
        SendAll(client, response);
        ::close(client);
    }
}
