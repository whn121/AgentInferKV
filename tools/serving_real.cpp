// 推理服务：模型加载一次，HTTP 接收请求，有界队列 + 单 worker 串行执行。
// 并发是排队不是并行：控制面不是线程安全的，别开多 worker。
// 接口：POST /v1/completions、GET /metrics、GET /healthz。

#include "FCFSScheduler.h"
#include "Interfaces.h"
#include "LlamaCppExecutor.h"
#include "ModelConfig.h"
#include "PagedBlockManager.h"
#include "PrefixCache.h"
#include "SimulationLoop.h"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace agentinferkv;

namespace
{
    // ── 指标：只增不减的计数器，/metrics 直接读 ──
    struct Metrics
    {
        std::atomic<uint64_t> requests_total{0};
        std::atomic<uint64_t> requests_failed{0};
        std::atomic<uint64_t> tokens_total{0};
        std::atomic<uint64_t> ttft_ms_sum{0};
        std::atomic<uint64_t> ttft_ms_max{0};
        std::atomic<uint64_t> wall_ms_sum{0};
        std::atomic<int> queue_depth{0};
        std::atomic<int> queue_rejected{0};
    std::atomic<int> queue_cap{32};   // 可被管理接口动态调整
        double started_at = 0.0;
    };
    Metrics g_metrics;

    double NowSeconds()
    {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // 够用即可的 JSON 取值（不引 JSON 库，和 http_server 保持一致的风格）
    std::string FindString(const std::string& body, const char* key)
    {
        const std::string needle = std::string("\"") + key + "\"";
        auto p = body.find(needle);
        if (p == std::string::npos) return "";
        p = body.find(':', p);
        if (p == std::string::npos) return "";
        p = body.find('"', p);
        if (p == std::string::npos) return "";
        auto q = body.find('"', p + 1);
        if (q == std::string::npos) return "";
        return body.substr(p + 1, q - p - 1);
    }

    int FindInt(const std::string& body, const char* key, int fallback)
    {
        const std::string needle = std::string("\"") + key + "\"";
        auto p = body.find(needle);
        if (p == std::string::npos) return fallback;
        p = body.find(':', p);
        if (p == std::string::npos) return fallback;
        return std::atoi(body.c_str() + p + 1);
    }

    std::string Escape(const std::string& s)
    {
        std::string out;
        out.reserve(s.size() + 8);
        for (char c : s)
        {
            switch (c)
            {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) out += ' ';
                else out += c;
            }
        }
        return out;
    }

    void SendResponse(int fd, const std::string& body, const char* status = "200 OK",
                      const char* content_type = "application/json")
    {
        char header[192];
        std::snprintf(header, sizeof(header),
            "HTTP/1.1 %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            status, content_type, body.size());
        (void)::send(fd, header, std::strlen(header), 0);
        (void)::send(fd, body.data(), body.size(), 0);
    }

    // 读一个完整的 HTTP 请求（只处理小请求体，够用）
    std::string ReadRequest(int fd)
    {
        std::string raw;
        char buf[4096];
        for (;;)
        {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<std::size_t>(n));
            if (raw.find("\r\n\r\n") != std::string::npos) break;
        }

        const std::string key = "Content-Length:";
        const auto p = raw.find(key);
        if (p == std::string::npos) return raw;

        const int want = std::atoi(raw.c_str() + p + key.size());
        const auto head_end = raw.find("\r\n\r\n");
        if (head_end == std::string::npos) return raw;
        const std::size_t body_start = head_end + 4;
        while (static_cast<int>(raw.size() - body_start) < want)
        {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<std::size_t>(n));
        }
        return raw;
    }

    // ── 全局服务状态（只有 worker 线程会碰控制面）──
    struct ServerState
    {
        LlamaCppExecutor* exec = nullptr;
        ModelConfig config;
        FCFSScheduler* sched = nullptr;
        PagedBlockManager* mgr = nullptr;
        PrefixCache* cache = nullptr;
        int max_new_limit = 64;
        double clock = 0.0;
        uint64_t next_id = 1;
    };

    std::string HandleMetrics(const ServerState& st)
    {
        char out[1024];
        const double up = NowSeconds() - g_metrics.started_at;
        const uint64_t n = g_metrics.requests_total.load();
        const uint64_t ttft_sum = g_metrics.ttft_ms_sum.load();
        char line[1200];
        std::snprintf(line, sizeof(line),
            "# TYPE serving_requests_total counter\n"
            "serving_requests_total %llu\n"
            "# TYPE serving_requests_failed_total counter\n"
            "serving_requests_failed_total %llu\n"
            "# TYPE serving_tokens_total counter\n"
            "serving_tokens_total %llu\n"
            "# TYPE serving_queue_depth gauge\n"
            "serving_queue_depth %d\n"
            "# TYPE serving_queue_rejected_total counter\n"
            "serving_queue_rejected_total %d\n"
            "serving_ttft_ms_sum %llu\n"
            "serving_ttft_ms_count %llu\n"
            "serving_ttft_ms_max %llu\n"
            "serving_wall_ms_sum %llu\n"
            "serving_uptime_seconds %.1f\n"
            "serving_prefix_reused_tokens %d\n"
            "serving_prefix_reuse_hits %d\n"
            "serving_kv_bytes_per_token %d\n",
            static_cast<unsigned long long>(n),
            static_cast<unsigned long long>(g_metrics.requests_failed.load()),
            static_cast<unsigned long long>(g_metrics.tokens_total.load()),
            g_metrics.queue_depth.load(),
            g_metrics.queue_rejected.load(),
            static_cast<unsigned long long>(ttft_sum),
            static_cast<unsigned long long>(n),
            static_cast<unsigned long long>(g_metrics.ttft_ms_max.load()),
            static_cast<unsigned long long>(g_metrics.wall_ms_sum.load()),
            up,
            st.exec ? st.exec->ReusedPrefixTokens() : 0,
            st.exec ? st.exec->ReuseHits() : 0,
            st.config.KvBytesPerToken());
        (void)out;
        return std::string(line);
    }


    // 从 OpenAI messages 数组里取最后一条 content（够用即可，不引 JSON 库）
    std::string LastMessageContent(const std::string& body)
    {
        const std::string key = "\"content\"";
        std::string last;
        std::size_t pos = 0;
        while ((pos = body.find(key, pos)) != std::string::npos)
        {
            auto p = body.find(':', pos);
            if (p == std::string::npos) break;
            p = body.find('"', p);
            if (p == std::string::npos) break;
            std::string v;
            for (std::size_t i = p + 1; i < body.size(); ++i)
            {
                const char c = body[i];
                if (c == '\\' && i + 1 < body.size())
                {
                    const char nx = body[++i];
                    if (nx == 'n') v += '\n';
                    else if (nx == 't') v += '\t';
                    else if (nx == '"') v += '"';
                    else v += nx;
                    continue;
                }
                if (c == '"') break;
                v += c;
            }
            last = v;
            pos = p + 1;
        }
        return last;
    }


    std::string ExtractJsonString(const std::string& b, const char* key)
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
                else out += nx;
                continue;
            }
            if (c == '"') break;
            out += c;
        }
        return out;
    }

    std::string HandleCompletion(ServerState& st, const std::string& body)
    {
        const std::string prompt = FindString(body, "prompt");
        if (prompt.empty()) return "{\"error\":\"missing prompt\"}\n";

        int max_new = FindInt(body, "max_tokens", 16);
        if (max_new > st.max_new_limit) max_new = st.max_new_limit;
        if (max_new <= 0) max_new = 1;

        const auto t0 = std::chrono::steady_clock::now();

        Request r;
        r.id = st.next_id++;
        r.arrival_time = st.clock;
        st.clock += 0.001;                 // 保证到达顺序严格递增
        r.max_new_tokens = max_new;
        r.prompt_text = prompt;
        // 关键：用模型真实 tokenizer，控制面估块和真实 prefill 才是同一套 token
        r.prompt_tokens = st.exec->TokenizeText(prompt);

        std::vector<Request> reqs;
        reqs.push_back(std::move(r));

        SimulationLoop loop(st.config, *st.sched, *st.mgr, *st.exec, st.cache);
        auto result = loop.Run(std::move(reqs));

        bool done = false;
        double ttft = 0.0;
        int generated = 0;
        RequestId finished_id = 0;
        for (const auto& c : result.completed)
        {
            finished_id = c.id;
            if (c.state == RequestState::kDone)
            {
                done = true;
                ttft = c.Ttft();
                generated = c.generated_tokens;
            }
        }

        const auto ids = st.exec->GeneratedTokens(finished_id);
        const std::string text = st.exec->DetokenizeTokens(ids);

        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        g_metrics.requests_total.fetch_add(1);
        if (!done) g_metrics.requests_failed.fetch_add(1);
        g_metrics.tokens_total.fetch_add(static_cast<uint64_t>(generated));
        const uint64_t ttft_ms = static_cast<uint64_t>(ttft * 1000.0);
        g_metrics.ttft_ms_sum.fetch_add(ttft_ms);
        g_metrics.wall_ms_sum.fetch_add(static_cast<uint64_t>(wall_ms));
        uint64_t prev = g_metrics.ttft_ms_max.load();
        while (ttft_ms > prev && !g_metrics.ttft_ms_max.compare_exchange_weak(prev, ttft_ms)) {}

        char out[512];
        std::snprintf(out, sizeof(out),
            "\"completed\":%d,\"tokens\":%d,\"prompt_tokens\":%zu,"
            "\"ttft_ms\":%.2f,\"wall_ms\":%.2f,",
            done ? 1 : 0, generated, st.exec->TokenizeText(prompt).size(), ttft * 1000.0, wall_ms);
        return std::string("{") + out + "\"text\":\"" + Escape(text) + "\"}\n";
    }

    void HandleConnection(int fd, ServerState& st)
    {
        const std::string raw = ReadRequest(fd);
        const auto head_end = raw.find("\r\n\r\n");
        const std::string head = raw.substr(0, head_end == std::string::npos ? raw.size() : head_end);
        const std::string body = head_end == std::string::npos ? std::string() : raw.substr(head_end + 4);

        if (head.rfind("GET /metrics", 0) == 0)
        {
            SendResponse(fd, HandleMetrics(st), "200 OK", "text/plain; version=0.0.4");
        }
        else if (head.rfind("GET /admin/config", 0) == 0)
        {
            const std::string body_out = "{\"queue_cap\":" +
                std::to_string(g_metrics.queue_cap.load()) + "}\n";
            SendResponse(fd, body_out);
        }
        else if (head.rfind("POST /admin/config", 0) == 0)
        {
            // 只支持改 queue_cap；范围限制在 [1, 1024]，避免被设成 0 卡死
            const auto p = body.find("\"queue_cap\"");
            int v = -1;
            if (p != std::string::npos)
            {
                const auto colon = body.find(':', p);
                if (colon != std::string::npos) v = std::atoi(body.c_str() + colon + 1);
            }
            if (v < 1 || v > 1024)
            {
                SendResponse(fd, "{\"error\":\"queue_cap out of range\"}\n", "400 Bad Request");
            }
            else
            {
                g_metrics.queue_cap.store(v);
                SendResponse(fd, "{\"queue_cap\":" + std::to_string(v) + "}\n");
            }
        }
        else if (head.rfind("GET /healthz", 0) == 0)
        {
            SendResponse(fd, "{\"status\":\"ok\"}\n");
        }
        else if (head.rfind("POST /v1/completions", 0) == 0)
        {
            SendResponse(fd, HandleCompletion(st, body));
        }
        else if (head.rfind("POST /v1/chat/completions", 0) == 0)
        {
            // OpenAI 兼容：把 messages 的最后一条当 prompt，返回 choices[0].message.content
            const std::string prompt = LastMessageContent(body);
            if (prompt.empty())
            {
                SendResponse(fd, "{\"error\":\"missing messages\"}\n", "400 Bad Request");
            }
            else
            {
                const std::string inner = HandleCompletion(st, "{\"prompt\":\"" + Escape(prompt) + "\"}");
                // inner 形如 {"completed":1,...,"text":"..."}，取出 text 塞进 OpenAI 结构
                const std::string text = ExtractJsonString(inner, "text");
                const std::string resp =
                    "{\"object\":\"chat.completion\",\"choices\":[{\"index\":0,"
                    "\"message\":{\"role\":\"assistant\",\"content\":\"" + Escape(text) + "\"},"
                    "\"finish_reason\":\"stop\"}]}\n";
                SendResponse(fd, resp);
            }
        }
        else
        {
            SendResponse(fd, "{\"error\":\"not found\"}\n", "404 Not Found");
        }
        ::close(fd);
    }
}  // namespace

int main(int argc, char** argv)
{
    // 客户端探测性连接（连上就关）会让 send 触发 SIGPIPE，默认会杀进程
    std::signal(SIGPIPE, SIG_IGN);

    if (argc < 2)
    {
        std::fprintf(stderr,
            "Usage: %s <model.gguf> [port] [--blocks=N] [--ctx=N] [--max-new=N] [--queue=N]\n"
            "  例: %s ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf 18081 --blocks=64 --ctx=2048\n",
            argv[0], argv[0]);
        return 1;
    }

    const std::string model_path = argv[1];
    int port = 18081;
    int num_blocks = 64;
    int n_ctx = 2048;
    int max_new_limit = 64;
    int queue_cap_arg = 32;

    for (int i = 2; i < argc; ++i)
    {
        if (argv[i][0] != '-') { port = std::atoi(argv[i]); continue; }
        if (std::strncmp(argv[i], "--blocks=", 9) == 0) num_blocks = std::atoi(argv[i] + 9);
        if (std::strncmp(argv[i], "--ctx=", 6) == 0) n_ctx = std::atoi(argv[i] + 6);
        if (std::strncmp(argv[i], "--max-new=", 10) == 0) max_new_limit = std::atoi(argv[i] + 10);
        if (std::strncmp(argv[i], "--queue=", 8) == 0) queue_cap_arg = std::atoi(argv[i] + 8);
    }

    // ── 模型只加载一次 ──
    LlamaCppExecutor exec(model_path, 99, n_ctx, 4, "f16");

    ModelConfig config;
    config.num_layers = exec.NumLayers();
    config.num_kv_heads = exec.NumKvHeads();
    config.head_dim = exec.HeadDim();
    config.dtype_bytes = 2;
    config.block_size = 16;
    config.num_blocks = num_blocks;

    std::fprintf(stderr, "[serving] model=%s layers=%d kv_heads=%d head_dim=%d kv/token=%d B\n",
                 model_path.c_str(), config.num_layers, config.num_kv_heads, config.head_dim,
                 config.KvBytesPerToken());
    g_metrics.queue_cap.store(queue_cap_arg);
    std::fprintf(stderr, "[serving] pool=%d blocks x %d tokens = %d tokens, queue=%d\n",
                 config.num_blocks, config.block_size, config.TotalTokenCapacity(), queue_cap_arg);

    FCFSScheduler sched;
    PagedBlockManager mgr(config);
    PrefixCache cache(&mgr, 0);

    ServerState st;
    st.exec = &exec;
    st.config = config;
    st.sched = &sched;
    st.mgr = &mgr;
    st.cache = &cache;
    st.max_new_limit = max_new_limit;
    g_metrics.started_at = NowSeconds();

    // ── 有界队列 + 单 worker：并发接入、串行执行 ──
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int> jobs;
    bool stopping = false;

    std::thread worker([&] {
        for (;;)
        {
            int fd = -1;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [&] { return stopping || !jobs.empty(); });
                if (stopping && jobs.empty()) return;
                fd = jobs.front();
                jobs.pop_front();
                g_metrics.queue_depth.store(static_cast<int>(jobs.size()));
            }
            HandleConnection(fd, st);
        }
    });

    int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
    {
        std::perror("bind");
        return 1;
    }
    ::listen(sock, 16);
    std::fprintf(stderr, "[serving] listening on http://127.0.0.1:%d  (POST /v1/completions, POST /v1/chat/completions, GET /metrics, GET /healthz)\n", port);

    for (;;)
    {
        const int client = ::accept(sock, nullptr, nullptr);
        if (client < 0) continue;

        std::lock_guard<std::mutex> lock(mu);
        if (static_cast<int>(jobs.size()) >= g_metrics.queue_cap.load())
        {
            // 队列满：直接拒绝（背压），让客户端能立刻看到，而不是无限堆积
            g_metrics.queue_rejected.fetch_add(1);
            const std::string body = "{\"error\":\"queue full\"}\n";
            char header[160];
            std::snprintf(header, sizeof(header),
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                "Content-Length: %zu\r\nConnection: close\r\n\r\n", body.size());
            (void)::send(client, header, std::strlen(header), 0);
            (void)::send(client, body.data(), body.size(), 0);
            ::close(client);
            continue;
        }
        jobs.push_back(client);
        g_metrics.queue_depth.store(static_cast<int>(jobs.size()));
        cv.notify_one();
    }
}
