// 对照：块不足时"直接抢占" vs "先回收缓存腾块"
// 目的：给 docs/multilevel_kv_design.md 里的取舍提供实测数据。

#include "FCFSScheduler.h"
#include "PagedBlockManager.h"
#include "PrefixCache.h"
#include "SimulatedExecutor.h"
#include "SimulationLoop.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace agentinferkv;

namespace
{
    std::vector<Request> MakeTrace(int n, int prompt_len, int shared, int max_new)
    {
        std::vector<Request> reqs;
        for (int i = 1; i <= n; ++i)
        {
            Request r;
            r.id = static_cast<RequestId>(i);
            r.arrival_time = 0.002 * (i - 1);
            r.max_new_tokens = max_new;
            r.prompt_tokens.resize(static_cast<std::size_t>(prompt_len));
            for (int k = 0; k < prompt_len; ++k)
                r.prompt_tokens[static_cast<std::size_t>(k)] =
                    (k < shared) ? (7 + k) : (10000 + i * 1000 + k);
            reqs.push_back(std::move(r));
        }
        return reqs;
    }

    void Run(const char* label, int pool, bool pressure_evict)
    {
        ModelConfig config;
        config.block_size = 16;
        config.num_blocks = pool;

        FCFSScheduler sched;
        PagedBlockManager mgr(config);
        PrefixCache cache(&mgr, 0);
        SimulatedExecutor exec;

        SimulationLoop loop(config, sched, mgr, exec, &cache);
        loop.SetCachePressureEviction(pressure_evict);

        const SimulationResult r = loop.Run(MakeTrace(60, 128, 96, 16));
        std::printf("%-22s done=%-4zu preempt=%-4d evict=%-4d ttft_p50=%.1fms ttft_p99=%.1fms\n",
                    label, r.completed.size(), r.preempted, r.cache_evictions,
                    r.ttft_p50 * 1000.0, r.ttft_p99 * 1000.0);
    }
}  // namespace

int main()
{
    std::printf("pool=24 block=16 (紧张)\n");
    Run("evict=off", 24, false);
    Run("evict=on", 24, true);
    std::printf("pool=48 (宽松)\n");
    Run("evict=off", 48, false);
    Run("evict=on", 48, true);
    return 0;
}
