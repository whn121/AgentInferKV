#include "SimulationLoop.h"

#include <algorithm>
#include <limits>


namespace agentinferkv
{
    namespace
    {
        // running 里每个请求的运行时状态。
        // next_event_time 是“下一个事件时刻”： 
        // PREFILL 中：Prefill 完成时刻
        // DECODE 中：下一步 Decode 完成时刻
        struct RunningRequest
        {
            Request req;
            BlockTableView view;
            double next_event_time;
            bool preempted = false;   // 被本轮抢占，循环结束后统一移除
        };

        constexpr double kEps = 1e-9; // 1的-9次方
    // 单个请求最多被抢占几次：防活锁（块永远不够时不能无限重排队）
    // 抢占上限：按 prompt 长度自适应（短请求 2 次，长请求最多 8 次）。
    // 长请求重算成本高、更容易因块不足被反复抢占，给更多机会；
    // 上限防止"抢占-重排-再抢占"的活锁。
    constexpr int kMinPreemptPerRequest = 2;
    constexpr int kMaxPreemptPerRequest = 8;

    static int MaxPreemptsFor(const Request& r)
    {
        const int tokens = r.PromptLen() + r.resume_tokens;
        const int by_size = (tokens + 127) / 128;   // 每 128 token 加 1 次
        const int limit = kMinPreemptPerRequest + by_size;
        return limit < kMaxPreemptPerRequest ? limit : kMaxPreemptPerRequest;
    }
    }

    SimulationLoop::SimulationLoop(ModelConfig config, IScheduler& scheduler, IBlockSpaceManager& block_mgr
                                    , IInferenceExecutor& executor, PrefixCache* prefix_cache)
         : config_ (config), scheduler_ (scheduler), block_mgr_ (block_mgr), executor_ (executor)
            ,  prefix_cache_(prefix_cache) {}

    static double PercentileOf(std::vector<double> v, double q)
    {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        std::size_t idx = static_cast<std::size_t>(q * (v.size() - 1));
        return v[idx];
    }

    SimulationResult SimulationLoop::Run (std::vector<Request> requests)
    {
        // 按照到达时间排序, 同一时刻按id
        std::sort(requests.begin(), requests.end(), [](const Request& a, const Request& b) 
            {
                if (a.arrival_time != b.arrival_time) 
                {
                    return a.arrival_time < b.arrival_time;
                }
                return a.id < b.id;
            });

        std::size_t next_arrival_idx = 0;
        std::vector<Request> waiting;
        std::vector<RunningRequest> running;
        std::vector<Request> completed;
        std::vector<Request> requeue;                 // 被抢占后重新排队的请求
        std::unordered_map<RequestId, int> preempt_count;
        int preempted_total = 0;
        int cache_evictions = 0;
        double sim_time = 0;
        int max_concurrent = 0;
        int peak_blocks = 0;

        while (next_arrival_idx < requests.size() || !waiting.empty() || !running.empty())
        {
            // 第一步, 找下一个事件时间
            double next_time = std::numeric_limits<double>::infinity(); // 麦克斯奥特曼
            if (next_arrival_idx < requests.size())
            {
                next_time = std::min(next_time, requests[next_arrival_idx].arrival_time);
            }
            for (const auto& r : running)
            {
                next_time = std::min(next_time, r.next_event_time);
            }

            // 没有事件但有 waiting 中的请求：说明它们永远上不了（块不足）
            // 标记为取消，避免死循环
            if (next_time == std::numeric_limits<double>::infinity())
            {
                for (auto& r : waiting) 
                {
                    r.Cancel(sim_time);
                    completed.push_back(std::move(r));
                }
                waiting.clear();
                break;
            }

            // 第二步, 推进时间
            if (next_time > sim_time)
            {
                sim_time = next_time;
            }

            // 低水位回收缓存：块快用完时，先把缓存里"没人用"的块还回池子。
            // 不这样做的话，缓存会把池子吃满 → 新请求准入失败 → 只能抢占或取消。
            if (cache_pressure_evict_ && prefix_cache_ != nullptr)
            {
                const int watermark = config_.num_blocks / 8;
                int guard = 0;
                while (block_mgr_.NumFreeBlocks() < watermark && guard < 8 &&
                       prefix_cache_->EvictOneForPressure())
                {
                    ++guard;
                    ++cache_evictions;
                }
            }

            // 第三步, 处理到达事件 (可能同一时刻多个)
            while (next_arrival_idx < requests.size() && requests[next_arrival_idx].arrival_time <= sim_time + kEps)
            {
                waiting.push_back(requests[next_arrival_idx]);
                next_arrival_idx++;
            }

            // 第四步, 处理完成事件 (可能同一时刻多个)
            // 4a 先处理 PREFILL 完成
            {
                std::vector<std::size_t> to_remove;
                for (std::size_t i = 0; i < running.size(); ++i) 
                {
                    auto& r = running[i];
                    if (r.next_event_time > sim_time + kEps) continue;
                    if (r.req.state != RequestState::kPrefill) continue;

                    // 还没喂完：只推进一段，不进 FinishPrefill（不产出第一个 token）
                    if (chunk_tokens_ > 0 && r.req.prefilled_tokens < r.req.PromptLen())
                    {
                        const int remain = r.req.PromptLen() - r.req.prefilled_tokens;
                        const int chunk = std::min(chunk_tokens_, remain);
                        const double chunk_cost = executor_.PrefillChunk(r.req, r.view, r.req.prefilled_tokens, chunk);
                        r.req.prefilled_tokens += chunk;
                        r.next_event_time = sim_time + (chunk_cost > 0.0 ? chunk_cost : 0.0);
                        continue;
                    }
                    r.req.FinishPrefill(sim_time);
                    if (prefix_cache_ != nullptr) 
                    {
                        auto new_blocks = prefix_cache_->Insert(r.req.prompt_tokens, r.view.logical_to_physical,
                            config_.block_size);
                        for (BlockId bid : new_blocks) 
                        {
                            block_mgr_.RetainSharedBlock(bid);
                        }
                    }
                    if (r.req.state == RequestState::kDone) 
                    {
                        executor_.Release(r.req.id);
                        if (prefix_cache_ != nullptr) 
                        {
                            prefix_cache_->Release(r.req.prompt_tokens, config_.block_size);
                        }
                        completed.push_back(r.req);
                        block_mgr_.Free(r.req.id);
                        to_remove.push_back(i);
                    } 
                    else 
                    {
                        r.next_event_time = sim_time + executor_.Decode(r.req, r.view);
                    }
                }
                for (auto it = to_remove.rbegin(); it != to_remove.rend(); ++it) 
                {
                    running.erase(running.begin() + *it);
                }
            }

            // 4b 收集所有该 DECODE 的请求，批量执行
            {
                std::vector<std::size_t> to_remove;
                std::vector<std::size_t> decode_ready;

                for (std::size_t i = 0; i < running.size(); ++i) 
                {
                    auto& r = running[i];
                    if (r.next_event_time > sim_time + kEps) continue;
                    if (r.req.state != RequestState::kDecode) continue;

                    r.req.DecodeOneToken(sim_time);
                    if (r.req.state == RequestState::kDone) 
                    {
                        executor_.Release(r.req.id);
                        if (prefix_cache_ != nullptr) 
                        {
                            prefix_cache_->Release(r.req.prompt_tokens, config_.block_size);
                        }
                        completed.push_back(r.req);
                        block_mgr_.Free(r.req.id);
                        to_remove.push_back(i);
                        continue;
                    }

                    int new_total = r.req.PromptLen() + r.req.generated_tokens;
                    BlockTableView new_view;
                    if (r.preempted) continue;

                    // Victim 策略：优先抢"后到的、还没处理的"请求（LIFO），
                    // 只选下标 > i 的，保证它不会已经进了本轮 decode_ready。
                    bool resolved = false;
                    if (preempt_policy_ == PreemptPolicy::Victim)
                    {
                        std::size_t victim = running.size();
                        for (std::size_t k = i + 1; k < running.size(); ++k)
                        {
                            // 只能抢已经进入 decode 的请求：
                            // prefill 阶段的请求还没做过 PrefixCache::Insert，
                            // 对它调 Release 会错误地减掉别人的引用计数。
                            if (running[k].preempted) continue;
                            if (running[k].req.state != RequestState::kDecode) continue;
                            if (victim == running.size() || running[k].req.id > running[victim].req.id)
                            {
                                victim = k;
                            }
                        }

                        if (victim != running.size())
                        {
                            auto& v = running[victim];
                            block_mgr_.Free(v.req.id);
                            if (prefix_cache_ != nullptr)
                            {
                                prefix_cache_->Release(v.req.prompt_tokens, config_.block_size);
                            }
                            executor_.Release(v.req.id);
                            v.preempted = true;

                            Request again = v.req;
                            again.state = RequestState::kWaiting;
                            // 保留进度：记下已生成的 token，重新排队后用 prompt+generated 重算
                            again.resume_ids = executor_.GeneratedTokens(again.id);
                            again.resume_tokens = again.resume_ids.empty()
                                ? again.generated_tokens
                                : static_cast<int>(again.resume_ids.size());
                            again.generated_tokens = again.resume_tokens;
                            again.first_token_time = -1.0;
                            again.finish_time = -1.0;
                            again.arrival_time = sim_time + kEps;
                            if (++preempt_count[again.id] <= MaxPreemptsFor(again))
                            {
                                requeue.push_back(again);
                                ++preempted_total;
                            }
                            else
                            {
                                again.state = RequestState::kCancelled;
                                completed.push_back(again);
                            }

                            resolved = block_mgr_.AppendToken(r.req.id, new_total, new_view);
                            if (resolved)
                            {
                                r.view = new_view;
                                decode_ready.push_back(i);
                                continue;
                            }
                        }
                    }

                    if (!resolved && !block_mgr_.AppendToken(r.req.id, new_total, new_view)) 
                    {
                        // ── Recompute 抢占（简化版：抢占"自己"）──
                        // 块不够时不再直接取消，而是释放自己的块、丢掉已生成 token、
                        // 重新排队，等有空间时从 prompt 重新 prefill。
                        // 为什么不踢别人：FCFS 下"自己让路 + 推迟到达时间"就足以让
                        // 其他请求推进，且不会把别人的进度也毁掉（见 README 抢占小节）。
                        executor_.Release(r.req.id);
                        if (prefix_cache_ != nullptr) 
                        {
                            prefix_cache_->Release(r.req.prompt_tokens, config_.block_size);
                        }
                        block_mgr_.Free(r.req.id);

                        Request again = r.req;
                        again.prefilled_tokens = 0;   // recompute：从头再算
                        again.state = RequestState::kWaiting;
                        // 保留进度：已生成的 token 不丢，重排后一起 prefill
                        again.resume_ids = executor_.GeneratedTokens(again.id);
                        again.resume_tokens = again.resume_ids.empty()
                            ? again.generated_tokens
                            : static_cast<int>(again.resume_ids.size());
                        again.generated_tokens = again.resume_tokens;
                        again.first_token_time = -1.0;
                        again.finish_time = -1.0;
                        // 推迟到达时间 → 排到队尾，避免"立刻又被选中、反复抢占自己"
                        again.arrival_time = sim_time + kEps;

                        if (++preempt_count[again.id] <= MaxPreemptsFor(again))
                        {
                            requeue.push_back(again);
                            ++preempted_total;
                        }
                        else
                        {
                            // 抢占次数用尽仍然不够 → 判定为该请求无法完成
                            again.state = RequestState::kCancelled;
                            completed.push_back(again);
                        }
                        to_remove.push_back(i);
                        continue;
                    }
                    r.view = new_view;
                    decode_ready.push_back(i);
                }

                // 一次性批量执行
                if (!decode_ready.empty()) 
                {
                    std::vector<const Request*> batch_reqs;
                    std::vector<BlockTableView> batch_views;
                    batch_reqs.reserve(decode_ready.size());
                    batch_views.reserve(decode_ready.size());
                    for (std::size_t i : decode_ready) 
                    {
                        batch_reqs.push_back(&running[i].req);
                        batch_views.push_back(running[i].view);
                    }
                    std::vector<double> costs = executor_.DecodeBatch(batch_reqs, batch_views);

                    // 同步 batch 对照：整批等最慢的那个。
                    // 连续批处理下每个请求只等自己的耗时（costs[j] 原样使用）。
                    if (decode_sync_batch_ && !costs.empty())
                    {
                        double worst = 0.0;
                        for (double c : costs) worst = std::max(worst, c);
                        for (double& c : costs) c = worst;
                    }
                    for (std::size_t j = 0; j < decode_ready.size(); ++j) 
                    {
                        std::size_t idx = decode_ready[j];
                        if (costs[j] < 0.0) 
                        {
                            // 执行失败: 取消
                            running[idx].req.Cancel(sim_time);
                            executor_.Release(running[idx].req.id);
                            if (prefix_cache_ != nullptr) 
                            {
                                prefix_cache_->Release(running[idx].req.prompt_tokens, config_.block_size);
                            }
                            completed.push_back(running[idx].req);
                            block_mgr_.Free(running[idx].req.id);
                            to_remove.push_back(idx);
                        } 
                        else
                        {
                            if (executor_.IsEos(running[idx].req.id))
                            {
                                running[idx].req.FinishByEos(sim_time);
                            }
                            if (running[idx].req.state == RequestState::kDone)
                            {
                                executor_.Release(running[idx].req.id);
                                if (prefix_cache_ != nullptr)
                                {
                                    prefix_cache_->Release(
                                        running[idx].req.prompt_tokens,
                                        config_.block_size);
                                }
                                completed.push_back(running[idx].req);
                                block_mgr_.Free(running[idx].req.id);
                                to_remove.push_back(idx);
                            }
                            else
                            {
                                running[idx].next_event_time = sim_time + costs[j];
                            }
                        }
                    }
                }

                // 把被 Victim 抢占的项加进待移除（它们已经被 Free/Release 过）
                for (std::size_t k = 0; k < running.size(); ++k)
                {
                    if (running[k].preempted) to_remove.push_back(k);
                }

                for (auto it = to_remove.rbegin(); it != to_remove.rend(); ++it) 
                {
                    running.erase(running.begin() + *it);
                }

                // 被抢占的请求回到等待队列（下一轮调度）
                for (auto& q : requeue) waiting.push_back(std::move(q));
                requeue.clear();
            }

            // 第五步, 调用 (用 BlockBudget 模拟扣减)
            // 预算副本由 Loop 从当前空闲块数和 block_size 拼出来
            // 不依赖 IBlockSpaceManager 提供 MakeBudget，避免每个实现重复拼装
            // 调度前先做一次前缀匹配，把"能命中多少"算出来，
            // 这样预算扣的才是【净需求】而不是整个 prompt。
            if (prefix_cache_ != nullptr)
            {
                for (auto& w : waiting)
                {
                    auto m = prefix_cache_->Match(w.prompt_tokens, config_.block_size);
                    w.cached_prefix_len = m.matched_tokens;
                }
            }

            BlockBudget budget;
            // running 预留：正在 decode 的请求下一步若跨块，先给它留 1 块，
            // 避免新请求抢走最后几块导致 AppendToken 失败、触发抢占抖动。
            int reserve_for_running = 0;
            for (const auto& rr : running)
            {
                if (block_mgr_.NeedsBlockForNextToken(rr.req.id)) ++reserve_for_running;
            }
            budget.reserved_for_running = reserve_for_running;
            budget.free_blocks = std::max(0, block_mgr_.NumFreeBlocks() - reserve_for_running);
            budget.blocks_needed = [this](const Request& r) 
            {
                return block_mgr_.EstimateBlocks(r);
            };
            std::vector<Request> running_snapshot;
            running_snapshot.reserve(running.size());
            for (const auto& r : running)
            {
                running_snapshot.push_back(r.req);
            }
            SchedulerOutput out = scheduler_.Schedule(waiting, running_snapshot, budget);

            // 第六步, 对每个准入的请求分块, 启动prefill
            for (RequestId id : out.scheduled_ids)
            {
                auto it = std::find_if (waiting.begin(), waiting.end(), [id](const Request& r){ return r.id == id; });
                if (it == waiting.end()) continue;

                // 查前缀
                std::vector<BlockId> prefix_blocks;
                if (prefix_cache_ != nullptr) 
                {
                    // 匹配 + 加引用一步完成：不会出现"查到块、还没加引用就被回收"的窗口
                    auto raw = prefix_cache_->MatchAndRetain(it->prompt_tokens, config_.block_size);
                    prefix_blocks = raw.matched_blocks;
                    it->cached_prefix_len = static_cast<int>(prefix_blocks.size()) * config_.block_size;
                }

                BlockTableView view = block_mgr_.Allocate(*it, prefix_blocks);
                // Scheduler 说能分，实际分不到
                if (view.NumBlocks() == 0)
                {
                    for (BlockId bid : prefix_blocks)
                    {
                        block_mgr_.ReleaseSharedBlock(bid);
                    }

                    // 块不足时先回收缓存里"没人用"的块，再重试一次分配。
                    // 这等价于把缓存占的 GPU 空间先让出来；真正的多级 KV（下沉到 host）
                    // 还要有 host 池和预取，见 docs/multilevel_kv_design.md。
                    if (cache_pressure_evict_ && prefix_cache_ != nullptr)
                    {
                        int freed = 0;
                        while (freed < 8 && prefix_cache_->EvictOneForPressure()) ++freed;
                        cache_evictions += freed;
                        if (freed > 0)
                        {
                            // 重新走一遍匹配（缓存变了，命中的块可能变少）
                            std::vector<BlockId> retry_prefix;
                            if (prefix_cache_ != nullptr)
                            {
                                auto again = prefix_cache_->MatchAndRetain(it->prompt_tokens, config_.block_size);
                                retry_prefix = again.matched_blocks;
                                it->cached_prefix_len = static_cast<int>(retry_prefix.size()) * config_.block_size;
                            }
                            view = block_mgr_.Allocate(*it, retry_prefix);
                            if (view.NumBlocks() == 0)
                            {
                                for (BlockId bid : retry_prefix) block_mgr_.ReleaseSharedBlock(bid);
                                continue;
                            }
                            prefix_blocks = retry_prefix;
                        }
                        else
                        {
                            continue;
                        }
                    }
                    else
                    {
                        continue;
                    }
                }

                it->StartPrefill(sim_time);

                // 保留进度的重算：把 prompt 和已生成的 token 拼起来一次 prefill。
                // 计算量和"丢掉进度重算"相当，但 prefill 是批量的、decode 是逐 token 的，
                // 所以批量重算更快，而且客户端看到的输出不会重来。
                double prefill_cost = 0.0;
                if (it->resume_tokens > 0)
                {
                    std::vector<int32_t> tokens = it->prompt_tokens;
                    if (!it->resume_ids.empty())
                    {
                        tokens.insert(tokens.end(), it->resume_ids.begin(), it->resume_ids.end());
                    }
                    else
                    {
                        tokens.resize(tokens.size() + static_cast<std::size_t>(it->resume_tokens), 0);
                    }
                    it->generated_tokens = it->resume_tokens;
                    prefill_cost = executor_.PrefillTokens(*it, tokens);
                }
                else if (chunk_tokens_ > 0 && it->PromptLen() > it->cached_prefix_len)
                {
                    // 分片 prefill：只算第一片，剩下的在后续事件里继续
                    it->prefilled_tokens = it->cached_prefix_len;
                    const int remain = it->PromptLen() - it->prefilled_tokens;
                    const int chunk = std::min(chunk_tokens_, remain);
                    prefill_cost = executor_.PrefillChunk(*it, view, it->prefilled_tokens, chunk);
                    it->prefilled_tokens += chunk;
                }
                else
                {
                    prefill_cost = executor_.Prefill(*it, view);
                    it->prefilled_tokens = it->PromptLen();
                }

                RunningRequest rr;
                rr.req = *it;
                rr.view = view;
                if (prefill_cost < 0.0) 
                {
                    // 执行失败 取消请求，释放资源
                    // 这条路径上 Insert 还没执行过 所以不能调 PrefixCache::Release
                    // 否则会把别的请求的节点引用计数减掉
                    it->Cancel(sim_time);
                    executor_.Release(it->id);
                    completed.push_back(*it);
                    block_mgr_.Free(it->id);
                    waiting.erase(it);
                    continue;
                }
                rr.next_event_time = sim_time + prefill_cost;
                running.push_back(std::move(rr));
                waiting.erase(it);
            }

            // 更新峰值并发
            int cur = static_cast<int>(running.size());
            if (cur > max_concurrent)
            {
                max_concurrent = cur;
            }

            // 峰值块占用 Paged 与 Naive 的碎片差异直接体现在这里
            const int used_blocks = config_.num_blocks - block_mgr_.NumFreeBlocks();
            if (used_blocks > peak_blocks)
            {
                peak_blocks = used_blocks;
            }
        }

        SimulationResult result;
        result.completed = std::move(completed);
        result.total_sim_time = sim_time;
        result.preempted = preempted_total;
        result.cache_evictions = cache_evictions;
        result.max_concurrent = max_concurrent;
        result.peak_blocks_in_use = peak_blocks;

        std::vector<double> ttfts, tpots;
        for (const auto& r : result.completed)
        {
            if (r.state != RequestState::kDone) continue;
            const double ttft = r.Ttft();
            if (ttft > 0) ttfts.push_back(ttft);
            if (r.generated_tokens > 1 && r.finish_time > r.first_token_time)
            {
                tpots.push_back((r.finish_time - r.first_token_time) / (r.generated_tokens - 1));
            }
        }
        result.ttft_p50 = PercentileOf(ttfts, 0.50);
        result.ttft_p95 = PercentileOf(ttfts, 0.95);
        result.ttft_p99 = PercentileOf(ttfts, 0.99);
        result.tpot_p50 = PercentileOf(tpots, 0.50);
        result.tpot_p95 = PercentileOf(tpots, 0.95);
        result.tpot_p99 = PercentileOf(tpots, 0.99);
        result.throughput = result.total_sim_time > 0
            ? static_cast<double>(result.completed.size()) / result.total_sim_time : 0.0;
        return result;
    }
}