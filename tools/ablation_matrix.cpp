// 对照实验矩阵：把"缓存 / 批模式 / 抢占策略 / 池大小"四个变量逐一切换，
// 输出一张可复现的对照表。回答"你这个数是在什么条件下测的"。
//
// 用法：./agentinferkv_ablation [requests] [prompt_len] [max_new]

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
    constexpr int kBlockSize = 16;

    ModelConfig MakeConfig(int blocks)
    {
        ModelConfig c;
        c.block_size = kBlockSize;
        c.num_blocks = blocks;
        return c;
    }

    // 60% 的请求共享同一段 96-token 前缀，其余各自不同
    std::vector<Request> MakeTrace(int n, int prompt_len, int max_new)
    {
        std::vector<Request> reqs;
        reqs.reserve(static_cast<std::size_t>(n));
        const int shared = 96;
        for (int i = 1; i <= n; ++i)
        {
            Request r;
            r.id = static_cast<RequestId>(i);
            r.arrival_time = 0.002 * (i - 1);
            r.max_new_tokens = max_new;
            r.prompt_tokens.resize(static_cast<std::size_t>(prompt_len));
            const bool use_shared = (i % 10) < 6;
            for (int k = 0; k < prompt_len; ++k)
            {
                if (use_shared && k < shared)
                    r.prompt_tokens[static_cast<std::size_t>(k)] = 7 + k;
                else
                    r.prompt_tokens[static_cast<std::size_t>(k)] = 10000 + i * 1000 + k;
            }
            reqs.push_back(std::move(r));
        }
        return reqs;
    }

    struct Row
    {
        std::string label;
        int completed = 0;
        int preempted = 0;
        double ttft_p50 = 0, ttft_p99 = 0;
        double tpot_p50 = 0;
        double throughput = 0;
    };

    Row Run(const char* label, int blocks, bool use_cache, bool sync_batch,
            SimulationLoop::PreemptPolicy policy, int n, int prompt_len, int max_new)
    {
        Row row;
        row.label = label;

        const ModelConfig config = MakeConfig(blocks);
        FCFSScheduler sched;
        PagedBlockManager mgr(config);
        PrefixCache cache(&mgr, 0);
        SimulatedExecutor exec;

        SimulationLoop loop(config, sched, mgr, exec, use_cache ? &cache : nullptr);
        loop.SetDecodeSyncBatch(sync_batch);
        loop.SetPreemptPolicy(policy);

        const SimulationResult r = loop.Run(MakeTrace(n, prompt_len, max_new));
        row.completed = static_cast<int>(r.completed.size());
        row.preempted = r.preempted;
        row.ttft_p50 = r.ttft_p50 * 1000.0;
        row.ttft_p99 = r.ttft_p99 * 1000.0;
        row.tpot_p50 = r.tpot_p50 * 1000.0;
        row.throughput = r.throughput;
        return row;
    }
}  // namespace

int main(int argc, char** argv)
{
    const int n = (argc > 1) ? std::atoi(argv[1]) : 120;
    const int prompt_len = (argc > 2) ? std::atoi(argv[2]) : 192;
    const int max_new = (argc > 3) ? std::atoi(argv[3]) : 24;

    std::printf("requests=%d prompt=%d max_new=%d block=%d\n", n, prompt_len, max_new, kBlockSize);
    std::printf("%-34s %-9s %-9s %-10s %-10s %-10s %-8s\n",
                "config", "done", "preempt", "ttft_p50", "ttft_p99", "tpot_p50", "rps");

    std::vector<Row> rows;
    for (int blocks : {32, 64, 128})
    {
        for (bool cache : {false, true})
        {
            for (bool sync : {false, true})
            {
                for (auto policy : {SimulationLoop::PreemptPolicy::Self,
                                    SimulationLoop::PreemptPolicy::Victim})
                {
                    const std::string label = "pool=" + std::to_string(blocks) +
                                              (cache ? " cache" : " nocache") +
                                              (sync ? " sync" : " cont") +
                                              (policy == SimulationLoop::PreemptPolicy::Self ? " self" : " victim");
                    Row r = Run(label.c_str(), blocks, cache, sync, policy, n, prompt_len, max_new);
                    rows.push_back(r);
                    std::printf("%-34s %-9d %-9d %-10.1f %-10.1f %-10.1f %-8.2f\n",
                                r.label.c_str(), r.completed, r.preempted,
                                r.ttft_p50, r.ttft_p99, r.tpot_p50, r.throughput);
                }
            }
        }
    }
    return 0;
}
