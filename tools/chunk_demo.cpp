// 分片 prefill（chunked prefill）对照：同样的 trace，只改 chunk 大小，
// 看 TTFT / TPOT 怎么变。用来回答"连续批处理到底改善了什么"。
//
// 用法：./agentinferkv_chunk_demo [requests] [prompt] [max_new]

#include "FCFSScheduler.h"
#include "PagedBlockManager.h"
#include "PrefixCache.h"
#include "SimulatedExecutor.h"
#include "SimulationLoop.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace agentinferkv;

namespace
{
    std::vector<Request> MakeTrace(int n, int prompt_len, int max_new)
    {
        std::vector<Request> reqs;
        reqs.reserve(static_cast<std::size_t>(n));
        for (int i = 1; i <= n; ++i)
        {
            Request r;
            r.id = static_cast<RequestId>(i);
            r.arrival_time = 0.002 * (i - 1);       // 密集到达，制造并发
            r.max_new_tokens = max_new;
            r.prompt_tokens.resize(static_cast<std::size_t>(prompt_len));
            for (int k = 0; k < prompt_len; ++k)
                r.prompt_tokens[static_cast<std::size_t>(k)] = 100 + i * 1000 + k;   // 无共享前缀
            reqs.push_back(std::move(r));
        }
        return reqs;
    }

    struct Row
    {
        int chunk = 0;
        int done = 0;
        int preempted = 0;
        double ttft_p50 = 0, ttft_p99 = 0;
        double tpot_p99 = 0;
        double rps = 0;
    };

    Row RunOnce(int chunk, int blocks, int n, int prompt_len, int max_new)
    {
        ModelConfig config;
        config.block_size = 16;
        config.num_blocks = blocks;

        FCFSScheduler sched;
        PagedBlockManager mgr(config);
        PrefixCache cache(&mgr, 0);
        SimulatedExecutor exec;

        SimulationLoop loop(config, sched, mgr, exec, &cache);
        loop.SetChunkPrefill(chunk);

        const SimulationResult r = loop.Run(MakeTrace(n, prompt_len, max_new));
        Row row;
        row.chunk = chunk;
        row.done = static_cast<int>(r.completed.size());
        row.preempted = r.preempted;
        row.ttft_p50 = r.ttft_p50 * 1000.0;
        row.ttft_p99 = r.ttft_p99 * 1000.0;
        row.tpot_p99 = r.tpot_p99 * 1000.0;
        row.rps = r.throughput;
        return row;
    }
}  // namespace

int main(int argc, char** argv)
{
    const int n = (argc > 1) ? std::atoi(argv[1]) : 120;
    const int prompt_len = (argc > 2) ? std::atoi(argv[2]) : 384;
    const int max_new = (argc > 3) ? std::atoi(argv[3]) : 24;
    const int blocks = 512;

    std::printf("requests=%d prompt=%d max_new=%d pool=%d\n", n, prompt_len, max_new, blocks);
    std::printf("%-8s %-6s %-9s %-11s %-11s %-11s %-8s\n",
                "chunk", "done", "preempt", "ttft_p50", "ttft_p99", "tpot_p99", "rps");

    for (int chunk : {0, 16, 32, 64, 128})
    {
        Row r = RunOnce(chunk, blocks, n, prompt_len, max_new);
        std::printf("%-8d %-6d %-9d %-11.1f %-11.1f %-11.1f %-8.2f\n",
                    r.chunk, r.done, r.preempted, r.ttft_p50, r.ttft_p99, r.tpot_p99, r.rps);
    }
    return 0;
}
