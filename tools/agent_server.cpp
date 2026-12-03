// Agent 进程：不加载模型，通过 HTTP 调推理服务（serving_real）拿生成结果。
// 职责只有两件：工具选择 + 循环；模型与 KV 管理都在服务那一侧。
//
// 依赖：先起 serving（./scripts/serve.sh），再起本进程（./scripts/agent.sh）。

#include "doc_retriever.h"

#include <algorithm>
#include <arpa/inet.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace
{
    // ---------- 极简 HTTP 客户端（只够调 /v1/completions） ----------
    struct HttpResponse
    {
        bool ok = false;
        std::string body;
    };

    HttpResponse HttpPost(const std::string& host, int port, const std::string& path, const std::string& body)
    {
        HttpResponse r;
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return r;

        timeval tv{};
        tv.tv_sec = 300;                       // 4B 模型首包可能比较慢
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
        {
            ::close(fd);
            return r;
        }

        char head[256];
        std::snprintf(head, sizeof(head),
            "POST %s HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\nConnection: close\r\n\r\n",
            path.c_str(), host.c_str(), body.size());
        std::string req = head + body;
        std::size_t off = 0;
        while (off < req.size())
        {
            const ssize_t n = ::send(fd, req.data() + off, req.size() - off, 0);
            if (n <= 0) { ::close(fd); return r; }
            off += static_cast<std::size_t>(n);
        }

        std::string raw;
        char buf[4096];
        for (;;)
        {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<std::size_t>(n));
        }
        ::close(fd);

        const auto he = raw.find("\r\n\r\n");
        if (he == std::string::npos) return r;
        r.ok = true;
        r.body = raw.substr(he + 4);
        return r;
    }

    // ---------- 取 JSON 里的字符串字段（够用即可） ----------
    std::string JsonStr(const std::string& b, const char* key)
    {
        const std::string n = std::string("\"") + key + "\"";
        auto p = b.find(n);
        if (p == std::string::npos) return "";
        p = b.find(':', p);
        if (p == std::string::npos) return "";
        p = b.find('"', p);
        if (p == std::string::npos) return "";
        std::string out;
        for (std::size_t i = p + 1; i < b.size(); ++i)
        {
            const char c = b[i];
            if (c == '\\' && i + 1 < b.size())
            {
                const char nx = b[++i];
                if (nx == 'n') out += '\n';
                else if (nx == 't') out += '\t';
                else if (nx == '"') out += '"';
                else if (nx == '\\') out += '\\';
                else out += nx;
                continue;
            }
            if (c == '"') break;
            out += c;
        }
        return out;
    }

    std::string JsonEsc(const std::string& s)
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


    // 按字节截断会把中文切坏（客户端解析 JSON 直接报错），这里回退到字符边界
    std::string Utf8Cut(const std::string& s, std::size_t max_bytes)
    {
        if (s.size() <= max_bytes) return s;
        std::size_t n = max_bytes;
        while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
        return s.substr(0, n);
    }


    // 模型按 token 解出来的字节流可能截断在多字节字符中间，转 JSON 前先清洗
    std::string SanitizeUtf8(const std::string& in)
    {
        std::string out;
        out.reserve(in.size());
        for (std::size_t i = 0; i < in.size();)
        {
            const unsigned char c = static_cast<unsigned char>(in[i]);
            std::size_t n = 0;
            if (c < 0x80) n = 1;
            else if ((c & 0xE0) == 0xC0) n = 2;
            else if ((c & 0xF0) == 0xE0) n = 3;
            else if ((c & 0xF8) == 0xF0) n = 4;
            else { ++i; continue; }                    // 非法起始字节，丢掉
            if (i + n > in.size()) break;              // 末尾残缺，丢掉
            bool ok = true;
            for (std::size_t k = 1; k < n; ++k)
                if ((static_cast<unsigned char>(in[i + k]) & 0xC0) != 0x80) { ok = false; break; }
            if (!ok) { ++i; continue; }
            out.append(in, i, n);
            i += n;
        }
        return out;
    }

    // ---------- 工具 ----------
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
            for (auto& h : hits) out += Utf8Cut(store.At(h.first).text, 160) + "\n";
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

    // ---------- 解析模型输出的一行 ----------
    struct Step { bool is_tool = false; std::string tool; std::vector<std::string> args; std::string answer; };

    Step Parse(const std::string& raw)
    {
        // 推理模型会先输出 <think>...</think>，丢掉再解析
        std::string text = raw;
        const auto close = text.find("</think>");
        if (close != std::string::npos) text = text.substr(close + 8);
        const auto open = text.find("<think>");
        if (open != std::string::npos) text = text.substr(0, open);

        // 推理模型有时把结论写在 think 里，剥离后为空：回退到全文里找最后一条指令
        if (text.find("TOOL:") == std::string::npos && text.find("ANSWER:") == std::string::npos)
        {
            const auto last_t = raw.rfind("TOOL:");
            const auto last_a = raw.rfind("ANSWER:");
            if (last_t != std::string::npos && (last_a == std::string::npos || last_t > last_a))
                text = raw.substr(last_t);
            else if (last_a != std::string::npos)
                text = raw.substr(last_a);
        }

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
        s.answer = (a != std::string::npos) ? text.substr(a + 7) : text;
        return s;
    }

    const char* kToolDoc =
        "可用工具只有两个：\n"
        "1. search_docs(查询词)\n"
        "2. calc_kv_bytes(layers, kv_heads, head_dim, bytes_per_elem)\n"
        "\n"
        "只输出一行，二选一：\n"
        "TOOL:具体工具名(具体参数)\n"
        "ANSWER:回答内容\n"
        "\n"
        "示例：\n"
        "问：qwen2.5-0.5b 每 token KV 多少字节（24 层/2 头/64 维/fp16）\n"
        "TOOL:calc_kv_bytes(24,2,64,2)\n"
        "问：块表是做什么的\n"
        "TOOL:search_docs(块表)\n"
        "注意：不要输出 tool_name、参数1 这类占位符；不要写思考过程，直接给一行结果。\n";

    const char* kFind = "{\"prompt\":\"";
    const char* kMid = "\",\"max_tokens\":";
}  // namespace

int main(int argc, char** argv)
{
    // 客户端探测性连接（连上就关）会让 send 触发 SIGPIPE，默认会杀进程
    std::signal(SIGPIPE, SIG_IGN);

    std::string host = "127.0.0.1";
    int upstream_port = 18081;
    int port = 18083;
    int rounds_max = 3;
    std::string docs = "docs";

    for (int i = 1; i < argc; ++i)
    {
        if (std::strncmp(argv[i], "--upstream=", 11) == 0)
        {
            std::string s = argv[i] + 11;          // host:port
            const auto c = s.find(':');
            if (c != std::string::npos) { host = s.substr(0, c); upstream_port = std::atoi(s.c_str() + c + 1); }
        }
        if (std::strncmp(argv[i], "--docs=", 7) == 0) docs = argv[i] + 7;
        if (std::strncmp(argv[i], "--rounds=", 9) == 0) rounds_max = std::atoi(argv[i] + 9);
        if (std::strncmp(argv[i], "--port=", 7) == 0) port = std::atoi(argv[i] + 7);
    }

    docsearch::Retriever store;
    store.LoadDir(docs);

    // 多轮记忆：session_id -> 最近 3 轮问答。单线程服务，不用锁。
    std::unordered_map<std::string, std::vector<std::pair<std::string, std::string>>> sessions;


    // 起服务前先探一下上游，省得每个请求都超时
    const auto probe = HttpPost(host, upstream_port, "/v1/completions", "{\"prompt\":\"ping\",\"max_tokens\":1}");
    if (!probe.ok)
    {
        std::fprintf(stderr, "[agent] upstream %s:%d 不可用，先跑 ./scripts/serve.sh\n",
                     host.c_str(), upstream_port);
        return 1;
    }
    std::fprintf(stderr, "[agent] upstream %s:%d ok\n", host.c_str(), upstream_port);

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

    for (;;)
    {
        const int c = ::accept(sock, nullptr, nullptr);
        if (c < 0) continue;

        std::string raw;
        char buf[4096];
        for (;;)
        {
            const ssize_t n = ::recv(c, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<std::size_t>(n));
            if (raw.find("\r\n\r\n") != std::string::npos) break;
        }
        const auto he = raw.find("\r\n\r\n");
        const std::string head = raw.substr(0, he == std::string::npos ? raw.size() : he);
        const std::string body = he == std::string::npos ? "" : raw.substr(he + 4);

        std::string resp;
        const bool is_agent = head.rfind("POST /v1/agent", 0) == 0;
        const std::string q = is_agent ? JsonStr(body, "question") : "";
        const std::string session_id = is_agent ? JsonStr(body, "session_id") : "";
        if (q.empty())
        {
            resp = "{\"error\":\"missing question\"}\n";
        }
        else
        {
            std::string trace = "[";
            std::string convo = std::string(kToolDoc) + "\n";
            if (!session_id.empty())
            {
                auto it = sessions.find(session_id);
                if (it != sessions.end())
                {
                    convo += "之前的对话：\n";
                    for (auto& kv : it->second)
                        convo += "问：" + kv.first + "\n答：" + kv.second + "\n";
                    convo += "\n";
                }
            }
            std::string answer;
            std::string last_obs;   // 兜底：模型回答不合格时用最后一条工具结果

            for (int round = 0; round < rounds_max; ++round)
            {
                // /no_think：该模型是推理模型，加这个后缀会关掉思考，直接给一行结果
                const std::string prompt = convo + "问题：" + q + "\n下一步： /no_think";
                const std::string req = std::string(kFind) + JsonEsc(prompt) + kMid + "256}";
                const auto up = HttpPost(host, upstream_port, "/v1/completions", req);
                const std::string out = up.ok ? JsonStr(up.body, "text") : "";
                Step st = Parse(out);

                if (trace.size() > 1) trace += ",";
                // 模型没给出可用指令时，用关键词兜底（这类小模型指令遵循不稳）
                const bool bad_answer = st.answer.empty() || st.answer.size() > 120 ||
                                        st.answer.find("TOOL:") != std::string::npos;
                if (!st.is_tool && bad_answer)
                {
                    const bool wants_calc = q.find("字节") != std::string::npos ||
                                            q.find("B/token") != std::string::npos;
                    st.is_tool = true;
                    st.tool = wants_calc ? "calc_kv_bytes" : "search_docs";
                    if (wants_calc)
                    {
                        // 按"X 层 / X 头 / X 维"取参，避免把 7B、fp16 里的数字当成层数
                        auto pick = [&](const char* suffix, long long fallback) -> long long {
                            const std::string suf(suffix);
                            const auto pos = q.find(suf);
                            if (pos == std::string::npos) return fallback;
                            std::size_t b = pos;
                            while (b > 0 && q[b - 1] >= '0' && q[b - 1] <= '9') --b;
                            if (b == pos) return fallback;
                            return std::atoll(q.substr(b, pos - b).c_str());
                        };
                        const long long layers = pick("层", 24);
                        const long long heads = pick("头", 2);
                        const long long dim = pick("维", 64);
                        const long long bytes = (q.find("q8") != std::string::npos) ? 1 : 2;
                        st.args = {std::to_string(layers), std::to_string(heads),
                                   std::to_string(dim), std::to_string(bytes)};
                    }
                    else
                    {
                        st.args = {q};
                    }
                }

                if (!st.is_tool)
                {
                    answer = st.answer;
                    trace += "{\"round\":" + std::to_string(round) + ",\"action\":\"answer\"}";
                    break;
                }

                const auto tr = CallTool(store, st.tool, st.args);
                trace += "{\"round\":" + std::to_string(round) + ",\"tool\":\"" + JsonEsc(st.tool) +
                         "\",\"ok\":" + (tr.ok ? "true" : "false") + "}";
                convo += "问题：" + q + "\n已调用 " + st.tool + "，观察：\n" + tr.text + "\n";
                last_obs = tr.text;
                answer = tr.text;
            }
            trace += "]";

            // 小模型会回显 prompt，答案只取首行；首行为空或太长就用最后一条观察
            const auto nl = answer.find('\n');
            std::string final_answer = (nl == std::string::npos) ? answer : answer.substr(0, nl);
            if (final_answer.size() < 2 || final_answer.size() > 200)
                final_answer = last_obs.empty() ? final_answer : last_obs;

            if (!session_id.empty())
            {
                auto& hist = sessions[session_id];
                hist.emplace_back(q, final_answer);
                if (hist.size() > 3) hist.erase(hist.begin());
            }

            resp = "{\"answer\":\"" + JsonEsc(SanitizeUtf8(final_answer)) + "\",\"trace\":" + trace + "}\n";
        }

        char header[192];
        std::snprintf(header, sizeof(header),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
            "Connection: close\r\n\r\n", resp.size());
        std::size_t off = 0;
        std::string all = std::string(header) + resp;
        while (off < all.size())
        {
            const ssize_t n = ::send(c, all.data() + off, all.size() - off, 0);
            if (n <= 0) break;
            off += static_cast<std::size_t>(n);
        }
        ::close(c);
    }
}
