// 在 AgentInferKV 上搭一个最小 Agent（不新建项目）：
//   工具注册表 + 多轮循环（选工具 → 执行 → 观察 → 再决定）+ 终止条件。
//
// 为什么这么设计：
//   1. 0.5B 模型输出 JSON 不可靠，所以用"一行文本协议"（TOOL:xxx(...) / ANSWER:xxx），
//      解析失败就退化成直接回答，不会卡死；
//   2. 工具都建立在项目已有能力上：文档检索复用 BM25，KV 字节数复用模型形状；
//   3. 每轮把"观察"拼回 prompt，最多 3 轮——这就是 ReAct 的最小形态。
//
// 接口：POST /v1/agent {"question": "..."} → {answer, trace:[...]}

#include "FCFSScheduler.h"
#include "Interfaces.h"
#include "LlamaCppExecutor.h"
#include "ModelConfig.h"
#include "PagedBlockManager.h"
#include "PrefixCache.h"
#include "SimulationLoop.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace agentinferkv;
namespace fs = std::filesystem;

namespace
{
    // ───────── 检索（与 rag_server 同一套）─────────
    struct Chunk
    {
        std::string source;
        std::string text;
        std::unordered_map<std::string, int> tf;
        int len = 0;
    };

    void Tokenize(const std::string& s, std::vector<std::string>& out)
    {
        std::string ascii, prev;
        auto flush = [&] {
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
                else flush();
                prev.clear(); ++i; continue;
            }
            flush();
            const std::size_t len = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : 2;
            if (i + len > s.size()) break;
            const std::string ch = s.substr(i, len);
            if (!prev.empty()) out.push_back(prev + ch);
            prev = ch;
            i += len;
        }
        flush();
    }

    class Retriever
    {
    public:
        void LoadDir(const std::string& dir)
        {
            for (auto& e : fs::directory_iterator(dir))
            {
                if (!e.is_regular_file() || e.path().extension() != ".md") continue;
                const std::string n = e.path().filename().string();
                if (n.find("面试") != std::string::npos || n.find("学习计划") != std::string::npos ||
                    n.find("代码走读") != std::string::npos || n.find("从零理解") != std::string::npos ||
                    n.find("岗位知识地图") != std::string::npos || n.find("可投岗位") != std::string::npos ||
                    n.find("面试准备总纲") != std::string::npos) continue;
                LoadFile(e.path().string());
            }
            Build();
            std::fprintf(stderr, "[agent] indexed %zu chunks\n", chunks_.size());
        }

        std::vector<std::pair<int, double>> Search(const std::string& q, int k) const
        {
            std::vector<std::string> toks;
            Tokenize(q, toks);
            static const std::vector<std::string> stop = {"的是","是什","什么","多少","为什","怎么","如何"};
            toks.erase(std::remove_if(toks.begin(), toks.end(),
                       [&](const std::string& t) {
                           return std::find(stop.begin(), stop.end(), t) != stop.end();
                       }), toks.end());

            std::vector<std::pair<int, double>> scored;
            for (std::size_t i = 0; i < chunks_.size(); ++i)
            {
                double sc = 0;
                const auto& c = chunks_[i];
                for (auto& t : toks)
                {
                    auto it = c.tf.find(t);
                    if (it == c.tf.end()) continue;
                    const double idf = std::log(1.0 + (N_ - DF(t) + 0.5) / (DF(t) + 0.5));
                    const double tf = it->second;
                    sc += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * c.len / avg_));
                }
                if (sc > 0) scored.emplace_back(static_cast<int>(i), sc);
            }
            std::sort(scored.begin(), scored.end(), [](auto& a, auto& b) { return a.second > b.second; });
            if (static_cast<int>(scored.size()) > k) scored.resize(static_cast<std::size_t>(k));
            return scored;
        }

        const Chunk& At(int i) const { return chunks_[static_cast<std::size_t>(i)]; }

    private:
        void LoadFile(const std::string& path)
        {
            std::ifstream in(path);
            if (!in) return;
            std::stringstream ss; ss << in.rdbuf();
            const std::string text = ss.str();
            const std::string name = fs::path(path).filename().string();

            std::string para, line;
            std::stringstream ls(text);
            auto push = [&] {
                std::size_t start = 0;
                while (start < para.size())
                {
                    std::size_t take = std::min<std::size_t>(250, para.size() - start);
                    const std::string body = para.substr(start, take);
                    if (body.size() >= 40)
                    {
                        Chunk c;
                        c.source = name;
                        c.text = "[" + name + "] " + body;
                        std::vector<std::string> toks;
                        Tokenize(c.text, toks);
                        c.len = static_cast<int>(toks.size());
                        for (auto& t : toks) c.tf[t]++;
                        if (c.len) chunks_.push_back(std::move(c));
                    }
                    start += take;
                }
                para.clear();
            };
            while (std::getline(ls, line))
            {
                if (line.empty()) { push(); continue; }
                para += line; para += '\n';
            }
            push();
        }

        void Build()
        {
            double total = 0;
            for (auto& c : chunks_)
            {
                total += c.len;
                for (auto& kv : c.tf) df_[kv.first]++;
            }
            avg_ = chunks_.empty() ? 1.0 : total / static_cast<double>(chunks_.size());
            N_ = static_cast<double>(chunks_.size());
        }

        double DF(const std::string& t) const
        {
            auto it = df_.find(t);
            return it == df_.end() ? 0.0 : static_cast<double>(it->second);
        }

        std::vector<Chunk> chunks_;
        std::unordered_map<std::string, int> df_;
        double avg_ = 1.0, N_ = 0.0;
    };

    // ───────── 工具注册表 ─────────
    struct ToolResult
    {
        bool ok = false;
        std::string text;
    };

    class Tools
    {
    public:
        explicit Tools(Retriever* r) : r_(r) {}

        ToolResult Call(const std::string& name, const std::vector<std::string>& args)
        {
            if (name == "search_docs")
            {
                const std::string q = args.empty() ? "" : args[0];
                if (q.empty()) return {false, "search_docs 需要一个查询词"};
                const auto hits = r_->Search(q, 3);
                if (hits.empty()) return {true, "没有检索到相关内容"};
                std::string out;
                for (auto& h : hits) out += r_->At(h.first).text.substr(0, 160) + "\n";
                return {true, out};
            }
            if (name == "calc_kv_bytes")
            {
                // calc_kv_bytes(layers, kv_heads, head_dim, bytes_per_elem)
                if (args.size() < 4) return {false, "需要 4 个参数"};
                const long long v = std::atoll(args[0].c_str()) * std::atoll(args[1].c_str()) *
                                    std::atoll(args[2].c_str()) * std::atoll(args[3].c_str()) * 2;
                return {true, std::to_string(v) + " B/token"};
            }
            return {false, "未知工具: " + name};
        }

        static std::string Describe()
        {
            return "1. search_docs(查询词) —— 检索项目文档\n"
                   "2. calc_kv_bytes(layers, kv_heads, head_dim, bytes_per_elem) —— 算每 token KV 字节数\n";
        }

    private:
        Retriever* r_;
    };

    // ───────── 一行协议解析 ─────────
    struct Step
    {
        bool is_tool = false;
        std::string tool;
        std::vector<std::string> args;
        std::string answer;
    };

    Step Parse(const std::string& text)
    {
        Step s;
        auto t = text.find("TOOL:");
        auto a = text.find("ANSWER:");
        if (t != std::string::npos && (a == std::string::npos || t < a))
        {
            const std::size_t lp = text.find('(', t);
            const std::size_t rp = text.find(')', lp == std::string::npos ? t : lp);
            if (lp != std::string::npos && rp != std::string::npos)
            {
                s.is_tool = true;
                s.tool = text.substr(t + 5, lp - t - 5);
                // 去掉空白
                s.tool.erase(std::remove_if(s.tool.begin(), s.tool.end(), ::isspace), s.tool.end());
                std::string inner = text.substr(lp + 1, rp - lp - 1);
                std::string cur;
                for (char c : inner)
                {
                    if (c == ',') { s.args.push_back(cur); cur.clear(); }
                    else cur += c;
                }
                if (!cur.empty()) s.args.push_back(cur);
                for (auto& x : s.args)
                {
                    x.erase(std::remove(x.begin(), x.end(), '"'), x.end());
                    while (!x.empty() && (x.front() == ' ' || x.back() == ' ')) x.erase(x.begin());
                }
                return s;
            }
        }
        if (a != std::string::npos)
        {
            s.answer = text.substr(a + 7);
        }
        else
        {
            s.answer = text;   // 模型没按格式，就当直接回答
        }
        return s;
    }

    // ───────── HTTP 小工具 ─────────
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
    if (argc < 2)
    {
        std::fprintf(stderr,
            "Usage: %s <model.gguf> [port] [--docs=DIR] [--ctx=N] [--blocks=N] [--rounds=3]\n", argv[0]);
        return 1;
    }

    const std::string model_path = argv[1];
    int port = 18083, n_ctx = 4096, num_blocks = 128, max_rounds = 3;
    std::string docs = "docs";
    for (int i = 2; i < argc; ++i)
    {
        if (argv[i][0] != '-') { port = std::atoi(argv[i]); continue; }
        if (std::strncmp(argv[i], "--docs=", 7) == 0) docs = argv[i] + 7;
        if (std::strncmp(argv[i], "--ctx=", 6) == 0) n_ctx = std::atoi(argv[i] + 6);
        if (std::strncmp(argv[i], "--blocks=", 9) == 0) num_blocks = std::atoi(argv[i] + 9);
        if (std::strncmp(argv[i], "--rounds=", 9) == 0) max_rounds = std::atoi(argv[i] + 9);
    }

    Retriever retriever;
    retriever.LoadDir(docs);
    Tools tools(&retriever);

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
    std::fprintf(stderr, "[agent] listening on http://127.0.0.1:%d/v1/agent\n", port);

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
        if (head.rfind("POST /v1/agent", 0) != 0)
        {
            resp = "{\"error\":\"not found\"}\n";
        }
        else
        {
            const std::string q = FindString(body, "question");
            if (q.empty()) { resp = "{\"error\":\"missing question\"}\n"; }
            else
            {
                std::string trace = "[";
                std::string convo =
                    "你可以使用以下工具：\n" + Tools::Describe() +
                    "\n输出格式（只输出一行）：\n"
                    "TOOL:工具名(参数1,参数2)\n"
                    "或\nANSWER:你的回答\n\n"
                    "示例1：问\"qwen2.5-0.5b 每 token KV 多少字节\"（该模型 24 层、2 个 KV 头、head_dim 64、fp16）\n"
                    "输出：TOOL:calc_kv_bytes(24,2,64,2)\n"
                    "示例2：问\"块表是做什么的\"\n"
                    "输出：TOOL:search_docs(块表)\n"
                    "示例3：已知观察结果后\n"
                    "输出：ANSWER:根据资料……\n\n";
                std::string answer;

                for (int round = 0; round < max_rounds; ++round)
                {
                    const std::string prompt = convo + "问题：" + q + "\n下一步：";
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
                    const RequestId fid = result.completed.empty() ? 0 : result.completed.front().id;
                    const std::string out = exec.DetokenizeTokens(exec.GeneratedTokens(fid));

                    const Step st = Parse(out);
                    if (!trace.empty() && trace != "[") trace += ",";

                    if (!st.is_tool)
                    {
                        answer = st.answer;
                        trace += "{\"round\":" + std::to_string(round) + ",\"action\":\"answer\"}";
                        break;
                    }

                    const ToolResult tr = tools.Call(st.tool, st.args);
                    trace += "{\"round\":" + std::to_string(round) + ",\"action\":\"tool\",\"tool\":\"" +
                             Esc(st.tool) + "\",\"ok\":" + (tr.ok ? "true" : "false") + "}";
                    convo += "问题：" + q + "\n";
                    convo += "已调用 " + st.tool + "，观察结果：\n" + tr.text + "\n";
                    answer = tr.text;   // 兜底：工具结果就是答案
                }
                trace += "]";
                resp = "{\"answer\":\"" + Esc(answer) + "\",\"trace\":" + trace + "}\n";
            }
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
