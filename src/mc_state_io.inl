// moe-cache plugin part: state_t (continued, included inside the class body by mc_state.inl): background expert reads, the stats snapshot, the reader pool.
    // ---- executor: background expert reads ----
    void reader_main() {
        char * bounce = nullptr;
        size_t bounce_size = 0;
        auto bounce_free = mcguard::make_undo([&] {
            plat::aligned_free_page(bounce);
            bounce = nullptr;
            bounce_size = 0;
        });
        for (;;) {
            io_job_t j;
            {
                std::unique_lock<std::mutex> lk(rq_mu);
                if (defer_evict) {
                    // DECODE-123: also wake for queued releases; expert reads go first (the next layer may be waiting for them)
                    rq_cv.wait(lk, [this] { return rq_stop || !rq.empty() || relq_n.load() > 0; });
                } else {
                    rq_cv.wait(lk, [this] { return rq_stop || !rq.empty(); });
                }
                if (rq_stop && rq.empty()) {
                    return;
                }
                if (rq.empty()) {
                    lk.unlock();
                    drain_one_release();      // one release, then back to the read queue
                    continue;
                }
                j = rq.front();
                rq.pop_front();
            }
            if (test_read_delay_us > 0) {
                // test switch: the expert stays "loading" with its bytes not yet there for a while, so any path that does not wait for the
                // loading flag reads stale data every time instead of only when the timing is unlucky (CI regression test for T39/T45)
                std::this_thread::sleep_for(std::chrono::microseconds(test_read_delay_us));
            }
            const auto r0 = std::chrono::steady_clock::now();
            if (j.pk) {
                std::unique_ptr<pack_job_t> pj(j.pk);
                read_pack_job(*pj);
                ns_read += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - r0).count();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    for (int i = 0; i < pj->n; i++) {
                        pending_bytes = pending_bytes > pj->j[i].nb2 ? pending_bytes - pj->j[i].nb2 : 0;
                        __atomic_store_n(&nodes[(size_t) pj->j[i].node].loading, false, __ATOMIC_RELEASE);
                    }
                }
                load_cv.notify_all();
                expert_completion.publish();
                continue;
            }
            std::unique_ptr<std::vector<int>> more_guard(j.more);
            read_job(j, bounce, bounce_size);
            ns_read += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - r0).count();
            {
                std::lock_guard<std::mutex> lk(mu);
                pending_bytes = pending_bytes > j.nb2 ? pending_bytes - j.nb2 : 0;
                __atomic_store_n(&nodes[(size_t) j.node].loading, false, __ATOMIC_RELEASE);
                if (more_guard) {
                    for (int nd : *more_guard) {
                        __atomic_store_n(&nodes[(size_t) nd].loading, false, __ATOMIC_RELEASE);
                    }
                }
            }
            more_guard.reset();
            load_cv.notify_all();
            expert_completion.publish();
        }
    }

    plat::file_t buffered_file(int shard) {
        std::lock_guard<std::mutex> lk(fds_buf_mu);
        return buffered_file_locked(shard);
    }

    // the buffered handle of a shard, opened by path the first time (fds_buf_mu held). critic-2 c8e904b2 N1: with a pack in use it must be the file the
    // pack was checked against; another file is not used (its reads fail, as for a file changed after loading) and the pack stops (pack_reopen_ok).
    // critic-2 9c737474 N1: the refusal is remembered per shard (not opened and compared again for every read) and said once, in its own line.
    plat::file_t buffered_file_locked(int shard) {
        if (!fds_buf[shard].ok()) {
            if (pack_guard.refused((size_t) shard)) {
                return plat::file_t();
            }
            plat::file_t f = plat::file_open(shard_paths[shard].c_str(), false);
            std::string why;
            if (f.ok() && !pack_reopen_ok(f, (size_t) shard, &why)) {
                if (pack_guard.refuse((size_t) shard)) {
                    fprintf(stderr, "njae: %s is no longer the file that was loaded (%s): experts that are not in memory cannot be read from it, so a request "
                                    "that needs one fails; the server keeps running (restart it to load the file as it is now)\n", shard_paths[shard].c_str(), why.c_str());
                }
#ifdef _WIN32
                CloseHandle(f.h);
#else
                close(f.fd);
#endif
                return plat::file_t();
            }
            fds_buf[shard] = f;
        }
        return fds_buf[shard];
    }

    // MOE_CACHE_EXEC_TIMES summary; called before the pool is destroyed
    void print_exec_times() {
    if (exec_on && pool && pool->times && pool->n_runs) {
        const double wall = ex_run_ns / 1e9, nt = (double) pool->th.size() + 1;
        if (pool->ccd.n_groups()) {
            fprintf(stderr, "njae: exec-times: CCD split: %llu chunks taken from another group\n", (unsigned long long) pool->ccd_stolen.load());
        }
        fprintf(stderr, "njae: exec-times: %llu pool runs, %.2fs inside the pool (%.1f ms each); quantise %.2fs, task setup %.2fs; "
                        "caller: publish+wake %.2fs, own chunks %.2fs, barrier wait %.2fs\n", (unsigned long long) pool->n_runs.load(), wall,
                1e3 * wall / (double) pool->n_runs.load(), ex_quant_ns / 1e9, ex_build_ns / 1e9, pool->t_disp_ns / 1e9, pool->t_main_ns / 1e9, pool->t_tail_ns / 1e9);
        fprintf(stderr, "njae: exec-times: threads %.0f: busy in dot products %.2fs = %.0f %% of thread time inside the pool, spinning for experts still read %.2fs, "
                        "worker wake-up %.2fs over %llu starts (%.1f us each), chunks %llu, parks %llu\n", nt, pool->busy_ns / 1e9,
                wall > 0 ? 100.0 * (pool->busy_ns / 1e9) / (wall * nt) : 0.0, pool->flagwait_ns / 1e9, pool->wake_ns / 1e9, (unsigned long long) pool->n_wake.load(),
                pool->n_wake ? pool->wake_ns / 1e3 / (double) pool->n_wake.load() : 0.0, (unsigned long long) pool->chunks.load(), (unsigned long long) pool->parks.load());
        static const char * pn[3] = { "gate", "up", "down" };
        // TOOLS-1583: a fused gate+up pair books its whole time on the gate op (mc_exec.inl) and 0 s on up, so
        // per-op lines read gate bytes / pair time (half the real rate) and "up 0.0 GB/s"; print the pair as one line
        const bool fused = ex_part_n[1] && ex_part_ns[1] == 0 && ex_part_ns[0] > 0;
        if (fused) {
            const uint64_t b = ex_part_bytes[0] + ex_part_bytes[1];
            fprintf(stderr, "njae: exec-times: gate+up (fused) ops=%llu+%llu %.2fs, expert data %.1f GB = %.1f GB/s\n", (unsigned long long) ex_part_n[0].load(),
                    (unsigned long long) ex_part_n[1].load(), ex_part_ns[0] / 1e9, b / 1e9, (double) b / (double) ex_part_ns[0]);
        }
        for (int k = fused ? 2 : 0; k < 3; k++) {
            if (ex_part_n[k]) {
                fprintf(stderr, "njae: exec-times: %-4s ops=%llu %.2fs, expert data %.1f GB = %.1f GB/s\n", pn[k], (unsigned long long) ex_part_n[k].load(),
                        ex_part_ns[k] / 1e9, ex_part_bytes[k] / 1e9, ex_part_ns[k] ? (double) ex_part_bytes[k] / (double) ex_part_ns[k] : 0.0);
            }
        }
    }
    }

    // page faults of this process so far (Windows: all faults of GetProcessMemoryInfo; Linux: minor + major): with MOE_CACHE_SEG_TIMES the stats
    // lines carry it, so the faults of a prompt (lazy mmap reads of tables such as Flash-Next's per-layer embedding, SM1) can be counted
    static uint64_t process_faults(uint64_t * major = nullptr) {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pmc = {};
        pmc.cb = sizeof(pmc);
        GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
        if (major) *major = 0;
        return (uint64_t) pmc.PageFaultCount;
#else
        struct rusage ru = {};
        getrusage(RUSAGE_SELF, &ru);
        if (major) *major = (uint64_t) ru.ru_majflt;
        return (uint64_t) ru.ru_minflt + (uint64_t) ru.ru_majflt;
#endif
    }

    // CPU time of the process (all threads) or of the calling thread, in ns (MOE_CACHE_E1_TIMES)
    static uint64_t cpu_ns(bool thread) {
#ifdef _WIN32
        FILETIME c, e, k, u;
        if (thread ? !GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u) : !GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return 0;
        return ((((uint64_t) k.dwHighDateTime << 32) | k.dwLowDateTime) + (((uint64_t) u.dwHighDateTime << 32) | u.dwLowDateTime)) * 100;
#else
        struct timespec ts;
        clock_gettime(thread ? CLOCK_THREAD_CPUTIME_ID : CLOCK_PROCESS_CPUTIME_ID, &ts);
        return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
#endif
    }

    // one line of cumulative counters on stderr (see MOE_CACHE_STATS_SIGNAL)
    // R17 (DECODE-1402 follow-up): a counter that was not counted in this run prints null ("not recorded"), not 0: ext_sync_drains needs MOE_CACHE_STATS or MOE_CACHE_SEG_TIMES,
    // flush_attempts needs MOE_CACHE_STATS, the ns_* ones need MOE_CACHE_SEG_TIMES (sync_counters_timed says which)
    void print_snapshot() {
        std::string j;
        {
            std::lock_guard<std::mutex> lk(mu);
            char b[2400];
            snprintf(b, sizeof(b), "{\"hits\":%llu,\"misses\":%llu,\"hits_dec\":%llu,\"misses_dec\":%llu,\"read_bytes\":%llu,\"evictions\":%llu,\"evict_age_sum\":%llu,\"ns_evict\":%llu,\"ns_evict_dec\":%llu,\"evict_calls_dec\":%llu,"
                     "\"resident_bytes\":%llu,\"budget\":%llu,\"ns_prep\":%llu,\"ns_read\":%llu,\"ns_cpu\":%llu,\"ns_total\":%llu,\"graphs\":%llu,"
                     "\"direct\":%llu,\"bounce\":%llu,\"repack\":%llu,\"gpu_segments\":%llu,\"gpu_split\":%llu,\"gpu_up_bytes\":%llu,\"fallbacks\":%llu,\"shrinks\":%llu,\"grows\":%llu,\"sibling_loads\":%llu,\"small_mapped\":%llu,\"small_over\":%llu,\"policy\":\"%s\",\"cls_promotions\":%llu,\"cls_demotions\":%llu,\"rb_rounds\":%llu,\"rb_reads\":%llu,\"rb_bytes\":%llu,\"rb_swaps\":%llu,\"rb_cancelled\":%llu,\"rb_dec_hits\":%llu,\"rb_dec_miss\":%llu,\"rb_pre_hits\":%llu,\"rb_pre_miss\":%llu",
                     (unsigned long long) hits, (unsigned long long) misses, (unsigned long long) hits_dec, (unsigned long long) misses_dec, (unsigned long long) bytes,
                     (unsigned long long) evictions, (unsigned long long) evict_age_sum, (unsigned long long) evict_t.ns.load(), (unsigned long long) evict_t.ns_dec.load(), (unsigned long long) evict_t.calls_dec.load(),
                     (unsigned long long) resident_bytes, (unsigned long long) budget,
                     (unsigned long long) ns_prep, (unsigned long long) ns_read, (unsigned long long) ns_cpu, (unsigned long long) ns_total, (unsigned long long) graphs,
                     (unsigned long long) direct_jobs, (unsigned long long) bounce_jobs, (unsigned long long) repack_jobs, (unsigned long long) gpu_segments,
                     (unsigned long long) gpu_split_blocks, (unsigned long long) gpu_up_bytes, (unsigned long long) read_fallbacks, (unsigned long long) tune_shrinks, (unsigned long long) tune_grows,
                     (unsigned long long) sibling_loads,
                     (unsigned long long) small_mapped, (unsigned long long) small_over, classlru ? "classlru" : "lru", (unsigned long long) cls_promotions, (unsigned long long) cls_demotions,
                     (unsigned long long) rb_rounds, (unsigned long long) rb_reads, (unsigned long long) rb_bytes_read, (unsigned long long) rb_swaps, (unsigned long long) rb_cancelled,
                     (unsigned long long) rb_dec_hits, (unsigned long long) rb_dec_miss, (unsigned long long) rb_pre_hits, (unsigned long long) rb_pre_miss);
            j = b;
            j += ",\"pack\":[" + std::to_string(pack_reads.load()) + "," + std::to_string(pack_bytes.load()) + "," + std::to_string(pack_slices.load()) + "," + std::to_string(pack_fallbacks.load()) + "]" + ",\"exec_fused\":" + std::to_string(exec_fused.load()) + ",\"exec_ops\":" + std::to_string(exec_ops.load()) + ",\"exec_checked\":" + std::to_string(exec_checked.load()) +
                 ",\"exec_mismatch\":" + std::to_string(exec_mismatch.load()) + ",\"idle_releases\":" + std::to_string(idle_releases) +
                 ",\"pool_parks\":" + std::to_string(pool ? pool->parks.load() : 0) + ",\"async_in\":" + std::to_string(async_in.load()) +
                 ",\"gpu_up_saved\":" + std::to_string(gpu_up_saved.load()) + ",\"ns_ssd_wait\":" + std::to_string(ns_ssd_wait.load()) + ",\"n_ssd_wait\":" + std::to_string(n_ssd_wait.load()) +
                 ",\"ns_gap\":" + std::to_string(ns_gap.load()) + ",\"ns_sync\":" + std::to_string(ns_sync.load()) + ",\"ext_sync_drains\":" + (stats || g_cnt_seg_times ? std::to_string(ext_sync_drains.load()) : std::string("null")) + ",\"ns_ext_sync_drains\":" + (g_cnt_seg_times ? std::to_string(ns_ext_sync_drains.load()) : std::string("null")) + ",\"flush_attempts\":" + (stats ? std::to_string(flush_attempts.load()) : std::string("null")) + ",\"ns_flush_attempts_whole\":" + (g_cnt_seg_times ? std::to_string(ns_flush_attempts.load()) : std::string("null")) + ",\"split_inputs_read\":" + std::to_string(split_inputs_read.load()) + ",\"sync_counters_timed\":" + std::to_string(g_cnt_seg_times ? 1 : 0) + ",\"ns_gpu_seg\":" + std::to_string(ns_gpu_seg.load()) +
                 ",\"defer_evict\":" + std::to_string(defer_evict ? 1 : 0) + ",\"rel_deferred\":" + std::to_string(defer_st.deferred.load()) +
                 ",\"rel_inline_full\":" + std::to_string(defer_st.inline_full.load()) + ",\"rel_cancelled\":" + std::to_string(defer_st.cancelled.load()) +
                 ",\"rel_done\":" + std::to_string(defer_st.done.load()) + ",\"ns_release\":" + std::to_string(defer_st.ns_release.load()) +
                 ",\"ns_release_dec\":" + std::to_string(defer_st.ns_release_dec.load()) + ",\"rel_waits\":" + std::to_string(defer_st.waits.load()) +
                 ",\"ns_rel_wait\":" + std::to_string(defer_st.ns_wait.load()) + ",\"ns_rel_wait_dec\":" + std::to_string(defer_st.ns_wait_dec.load()) +
                 ",\"rel_queued_bytes\":" + std::to_string(relq_bytes) +
                 ",\"n_gap\":" + std::to_string(n_gap.load()) + ",\"gap_b_ns\":[" + std::to_string(gap_b_ns[0].load()) + "," + std::to_string(gap_b_ns[1].load()) + "," +
                 std::to_string(gap_b_ns[2].load()) + "," + std::to_string(gap_b_ns[3].load()) + "]" +
                 // DECODE-1741: gaps between two short graphs (decode steps, draft checks), always on: [count >= 100 ms, ns, count >= 1 s, ns, longest ns]
                 ",\"dgap\":[" + std::to_string(gapw.n_100ms.load()) + "," + std::to_string(gapw.ns_100ms.load()) + "," + std::to_string(gapw.n_1s.load()) + "," +
                 std::to_string(gapw.ns_1s.load()) + "," + std::to_string(gapw.max_ns.load()) + "]";
            if (pool && (pool->l3hot_on || pool->cat.on || exec_bytes_resident.load() + exec_bytes_mapped.load())) {
                // ENGINE-1873 P9b: the L3 engine paths. bytes_* are counted only with MOE_CACHE_STATS (P6a); hot_* after each change of the hot set
                j += ",\"l3\":{\"hot\":" + std::to_string(pool->l3hot_on ? 1 : 0) + ",\"nosteal\":" + std::to_string(pool->l3hot_on && pool->l3_nosteal ? 1 : 0) +
                     ",\"nta\":" + std::to_string(pool->l3_pf == 2 ? 1 : 0) + ",\"pf\":" + std::to_string(pool->l3_pf) + ",\"cat\":" + std::to_string(pool->cat.on ? 1 : 0) +
                     ",\"budget\":" + std::to_string(pool->l3budget.total()) + ",\"hot_experts\":" + std::to_string(pool->l3_hot_n.load()) +
                     ",\"hot_bytes\":" + std::to_string(pool->l3_hot_b.load()) + ",\"refreshes\":" + std::to_string(pool->l3_refreshes.load()) +
                     ",\"changes\":" + std::to_string(pool->l3_changes.load()) + ",\"bytes_resident\":" + std::to_string(exec_bytes_resident.load()) +
                     ",\"bytes_mapped\":" + std::to_string(exec_bytes_mapped.load()) + ",\"bytes_hot\":" + std::to_string(exec_bytes_hot.load()) + "}";
            }
            if (gpu_low_reuse_skips) {      // PREFILL-1640 L3: short prompt batches kept on the CPU on purpose (MOE_CACHE_GPU_MIN_EXPERT_REUSE)
                j += ",\"gpu_low_reuse_skips\":" + std::to_string(gpu_low_reuse_skips.load());
            }
            if (hyb_groups) {       // hybrid bank: layer steps, picks served by the bank, swaps, time per phase (ns, summed), bank freed / reloaded for prompts
                j += ",\"hyb\":{\"groups\":" + std::to_string(hyb_groups.load()) + ",\"picks\":" + std::to_string(hyb_picks.load()) + ",\"hits\":" + std::to_string(hyb_hits.load()) +
                     ",\"swaps\":" + std::to_string(hyb_swaps.load()) + ",\"swap_ns\":" + std::to_string(hyb_swap_ns.load()) + ",\"ensure_ns\":" + std::to_string(hyb_ens_ns.load()) +
                     ",\"set_ns\":" + std::to_string(hyb_set_ns.load()) + ",\"drops\":" + std::to_string(hyb_drops.load()) + ",\"reloads\":" + std::to_string(hyb_reloads.load()) +
                     ",\"reload_ns\":" + std::to_string(hyb_reload_ns.load()) + ",\"phase_ns\":[";
                for (int k = 0; k < 7; k++) {
                    j += std::string(k ? "," : "") + std::to_string(hyb_ph_ns[k].load());
                }
                j += "]}";
            }
            if (mcenv::env_on("MOE_CACHE_SEG_TIMES")) {
                uint64_t mj = 0;
                const uint64_t f = process_faults(&mj);
                j += ",\"faults\":" + std::to_string(f) + ",\"major_faults\":" + std::to_string(mj);
                if (mcenv::env_on("MOE_CACHE_E1_TIMES")) {
                    j += e1s::json();
                    j += ",\"e1\":{\"gap_cpu_ns\":" + std::to_string(e1_gap_cpu_ns.load()) + ",\"in_cpu_ns\":" + std::to_string(e1_in_cpu_ns.load()) +
                         ",\"gap_tcpu_ns\":" + std::to_string(e1_gap_tcpu_ns.load()) + ",\"in_tcpu_ns\":" + std::to_string(e1_in_tcpu_ns.load()) + ",\"blk\":[";
                    for (int k = 0; k < 2; k++) {
                        j += std::string(k ? "," : "") + "{\"n\":" + std::to_string(e1_blk_n[k].load()) + ",\"parts\":" + std::to_string(e1_parts[k].load()) +
                             ",\"prep_ns\":" + std::to_string(e1_prep_ns[k].load()) + ",\"up_ns\":" + std::to_string(e1_up_ns[k].load()) + ",\"wait_ns\":" + std::to_string(e1_wait_ns[k].load()) +
                             ",\"up_faults\":" + std::to_string(e1_up_faults[k].load()) + ",\"comp_ns\":" + std::to_string(e1_comp_ns[k].load()) + ",\"get_ns\":" + std::to_string(e1_get_ns[k].load()) +
                             ",\"rows_comp\":" + std::to_string(e1_rows_comp[k].load()) + ",\"rows_use\":" + std::to_string(e1_rows_use[k].load()) + "}";
                    }
                    j += "]}";
                }
                j += ",\"gap_faults\":" + std::to_string(gap_faults.load()) + ",\"in_faults\":" + std::to_string(in_faults.load()) + ",\"top_gaps\":[";
                for (int k = 0; k < 4; k++) {
                    j += std::string(k ? "," : "") + "[" + std::to_string(top_gap_ns[k].load()) + "," + std::to_string(top_gap_graph[k].load()) + "," + std::to_string(top_gap_faults[k].load()) + "]";
                }
                j += "]";
            }
            if (pool && pool->times) {      // MOE_CACHE_EXEC_TIMES
                j += ",\"ex\":{\"runs\":" + std::to_string(pool->n_runs.load()) + ",\"run_ns\":" + std::to_string(ex_run_ns.load()) + ",\"quant_ns\":" + std::to_string(ex_quant_ns.load()) +
                     ",\"build_ns\":" + std::to_string(ex_build_ns.load()) + ",\"disp_ns\":" + std::to_string(pool->t_disp_ns.load()) + ",\"main_ns\":" + std::to_string(pool->t_main_ns.load()) +
                     ",\"tail_ns\":" + std::to_string(pool->t_tail_ns.load()) + ",\"busy_ns\":" + std::to_string(pool->busy_ns.load()) + ",\"flagwait_ns\":" + std::to_string(pool->flagwait_ns.load()) +
                     ",\"wake_ns\":" + std::to_string(pool->wake_ns.load()) + ",\"n_wake\":" + std::to_string(pool->n_wake.load()) + ",\"chunks\":" + std::to_string(pool->chunks.load()) +
                     ",\"threads\":" + std::to_string(pool->th.size() + 1);
                for (int k = 0; k < 3; k++) {
                    j += ",\"p" + std::to_string(k) + "\":[" + std::to_string(ex_part_n[k].load()) + "," + std::to_string(ex_part_ns[k].load()) + "," + std::to_string(ex_part_bytes[k].load()) + "]";
                }
                j += "}";
            }
            if (route_mode || fewer > 0) {      // GUI-042: the approximate modes' counters, live (cumulative; the stop-time lines below report the same numbers)
                j += ",\"approx\":{\"route\":" + std::to_string(route_mode) + ",\"considered\":" + std::to_string(route_considered) + ",\"skipped\":" + std::to_string(route_skipped) +
                     ",\"fewer\":" + std::to_string(fewer) + ",\"fewer_considered\":" + std::to_string(fewer_considered) +
                     ",\"fewer_dropped\":" + std::to_string(fewer_dropped) + "}";
                // GUI-043: the newest decode steps, [ms, picks changed, tokens in the graph] each, newest last; "total" counts all steps so far, "now_ms" is this clock's time now
                step_close_if_idle(100);                // the answer's last token: nothing follows it to end it
                std::lock_guard<std::mutex> sl(step_mu);
                const uint64_t n = std::min<uint64_t>(steps_total, STEP_RING);
                j += ",\"steps\":{\"total\":" + std::to_string(steps_total) + ",\"now_ms\":" + std::to_string(step_now_ms()) + ",\"tail\":[";
                for (uint64_t i = steps_total - n; i < steps_total; i++) {
                    const step_rec_t & r = step_ring[i % STEP_RING];
                    j += std::string(i == steps_total - n ? "" : ",") + "[" + std::to_string(r.ms) + "," + std::to_string(r.changed) + "," + std::to_string(r.n_tok) + "]";
                }
                j += "]}";
            }
            j += ",\"layer_hits\":[";
            for (size_t i = 0; i < layer_hits.size(); i++) { j += (i ? "," : "") + std::to_string(layer_hits[i]); }
            j += "],\"layer_misses\":[";
            for (size_t i = 0; i < layer_misses.size(); i++) { j += (i ? "," : "") + std::to_string(layer_misses[i]); }
            j += "]}";
        }
        j.insert(j.size() - 1, mcds::json_member());     // DECODE-830: "" unless MOE_CACHE_DECODE_STATS=1
        j = "moe-cache-stats " + j + "\n";
#ifdef _WIN32
        // one write, so llama-server's own log lines (another C runtime, same file) cannot land inside the JSON (seen in the Windows CI)
        DWORD wr = 0;
        fflush(stderr);
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), j.data(), (DWORD) j.size(), &wr, nullptr);
#else
        fputs(j.c_str(), stderr);
        fflush(stderr);
#endif
    }

    // normal teardown (the threads are alive: Linux exit, a Windows FreeLibrary without exit): stop and join them, then save and report
    ~state_t() {
#ifdef _WIN32
        remove_crash_report();
#endif
        stop_threads();
        finish();
    }

    void stop_threads() {
        // LAUNCHER-1396: the read-ahead thread checks pf_stop between 256 MiB batches; joined here, before anything it reads goes away.
        // ENGINE-1620/1660: the flag is set and the thread joined under the lock a (re)start takes too
        mcthr::stop_join(pf_th_mu, pf_th, pf_stop);
        {
            std::lock_guard<std::mutex> lk(mu);
            rb_stop = true;
        }
        rb_cv.notify_all();
        mcthr::join_safe(rb_th);
        peers_stop();
        {
            std::lock_guard<std::mutex> lk(mu);
            defer_live = false;          // DECODE-123: no more releases are queued; evict() gives pages back inline from here on
        }
        {
            std::lock_guard<std::mutex> lk(rq_mu);
            rq_stop = true;
        }
        rq_cv.notify_all();
        for (auto & t : readers) {
            mcthr::join_safe(t);
        }
        for (auto & j : rq) {
            delete j.pk;
            delete j.more;
        }
        rq.clear();
        discard_releases();              // what the readers left: no system calls at teardown
        if (stats) { print_exec_times(); }
#ifdef __linux__
        g_stats_stop = true;
        // the signals are ignored before their pipes close: the control page sends SIGUSR1 every 2 s until the process is gone, and a handler
        // writing into a closed (and reused) descriptor put a stray byte into the profile file finish() opens next (audit 2026-10-29 N7)
        struct sigaction ign;
        memset(&ign, 0, sizeof(ign));
        ign.sa_handler = SIG_IGN;
        if (g_stats_pipe[1] >= 0) {
            sigaction(SIGUSR1, &ign, nullptr);
            const int fd = g_stats_pipe[1];
            g_stats_pipe[1] = -1;
            plat::wake_pipe_finish(fd);      // wakes the snapshot thread, which then exits (joined below: it uses this state)
        }
        if (g_idle_pipe[1] >= 0) {
            sigaction(SIGUSR2, &ign, nullptr);
            const int fd = g_idle_pipe[1];
            g_idle_pipe[1] = -1;
            plat::wake_pipe_finish(fd);      // wakes the idle thread, which then exits (joined below: it uses this state)
        }
        mcthr::join_safe(stats_th);
#elif defined(_WIN32)
        g_stats_stop = true;
        if (g_stats_event) {
            SetEvent(g_stats_event);         // wakes the snapshot thread, which then exits
        }
        if (g_save_event) {
            SetEvent(g_save_event);          // wakes the save thread, which then exits
        }
        if (g_idle_event) {
            SetEvent(g_idle_event);          // wakes the idle thread, which then exits
        }
        // joined, not detached: neither may run on after this state (and its mutex) is gone; then the events can be closed
        mcthr::join_safe(stats_th);
        mcthr::join_safe(save_th);
        if (g_stats_event) {
            CloseHandle(g_stats_event);
            g_stats_event = nullptr;
        }
        if (g_save_event) {
            CloseHandle(g_save_event);
            g_save_event = nullptr;
        }
#endif
        pool.reset();                        // after the snapshot thread is joined: its stats JSON reads the pool
        mcthr::join_safe(idle_th);
#ifdef _WIN32
        if (g_idle_event) {
            CloseHandle(g_idle_event);
            g_idle_event = nullptr;
        }
#endif
        {
            std::lock_guard<std::mutex> lk(wmu);
            stop = true;
        }
        wcv.notify_all();
        for (auto & t : workers) {
            mcthr::join_safe(t);
        }
    }

    // the profile save and the summary lines (no thread is needed for either)
    void finish() {
        mcds::print_summary();      // DECODE-830: nothing unless MOE_CACHE_DECODE_STATS=1
        if (trace_f) {
            fclose(trace_f);
        }
        if (cache_on) {
            save_profile();
        }
        if (!cache_on && stats) {
            fprintf(stderr, "njae: pass-through graphs=%llu MUL_MAT_ID ops=%llu\n", (unsigned long long) graphs, (unsigned long long) ops);
        }
        if (cache_on && stats && hyb_groups) {
            fprintf(stderr, "njae: hybrid: %llu layer steps, %llu of %llu picks computed on the GPU from its bank (%.1f%%), the rest on the CPU\n",
                    (unsigned long long) hyb_groups, (unsigned long long) hyb_hits, (unsigned long long) hyb_picks, hyb_picks ? 100.0 * hyb_hits / hyb_picks : 0.0);
            if (hyb_groups) {
                const double g = (double) hyb_groups;
                fprintf(stderr, "njae: hybrid: per layer step (us): scan %.0f, build graph %.0f, input copies %.0f, launch %.0f, CPU misses %.0f, GPU wait %.0f, read-back %.0f\n",
                        hyb_ph_ns[0] / g / 1e3, hyb_ph_ns[1] / g / 1e3, hyb_ph_ns[2] / g / 1e3, hyb_ph_ns[3] / g / 1e3, hyb_ph_ns[4] / g / 1e3, hyb_ph_ns[5] / g / 1e3, hyb_ph_ns[6] / g / 1e3);
            }
            if (hyb_cpu_failed || hyb_pg_rebuilds || hyb_pg_replaced) {      // ENGINE-1971 / ENGINE-1973 / ENGINE-1974
                fprintf(stderr, "njae: hybrid: %llu groups whose CPU part failed (their graphs failed), %llu kept GPU graphs rebuilt because the block's inputs changed, "
                                "%llu kept GPU graphs replaced for a new shape (the old one freed)\n",
                        (unsigned long long) hyb_cpu_failed, (unsigned long long) hyb_pg_rebuilds, (unsigned long long) hyb_pg_replaced);
            }
            if (hyb_swaps) {
                fprintf(stderr, "njae: hybrid: %llu experts swapped into the bank while running (%llu of them profile experts brought back; %.2f s uploading)\n",
                        (unsigned long long) hyb_swaps, (unsigned long long) hyb_reverts, hyb_swap_ns / 1e9);
            }
            if (hyb_drops) {
                fprintf(stderr, "njae: hybrid: bank freed %llu times for long prompts, loaded again %llu times (%.2f s in total)\n",
                        (unsigned long long) hyb_drops, (unsigned long long) hyb_reloads, hyb_reload_ns / 1e9);
            }
        }
        if (cache_on && stats && gpu_dev) {
            if (coalesced) {
                fprintf(stderr, "njae: %llu expert reads merged into their neighbours (NJAE_COALESCE_MIB; %llu of them background reads, NJAE_COALESCE_ASYNC_MIB); %llu direct reads in one call each\n",
                        (unsigned long long) coalesced.load(), (unsigned long long) coalesced_async.load(), (unsigned long long) one_call_reads.load());
            }
            fprintf(stderr, "njae: long-prompt blocks computed on the GPU %llu (in parts %llu, uploaded %.1f GB, %.1f GB saved by held GPU copies), fell back to the CPU %llu (of which too little free GPU memory: %llu)\n", (unsigned long long) gpu_segments, (unsigned long long) gpu_split_blocks, gpu_up_bytes / 1e9, gpu_up_saved.load() / 1e9, (unsigned long long) gpu_fallbacks, (unsigned long long) gpu_nomem);
            if (gpu_tok_slice_blocks) {      // PREFILL-1786 (mc_tok_slice.h)
                fprintf(stderr, "njae: long-prompt blocks run in token slices %llu (%llu slices, each whole or split into expert parts; NJAE_TOKEN_SLICE=0 turns this off)\n",
                        (unsigned long long) gpu_tok_slice_blocks.load(), (unsigned long long) gpu_tok_slices.load());
            }
            if (gpu_alloc_rules) {
                fprintf(stderr, "njae: GPU blocks: %llu allocation rule(s) of the GPU backend applied (inputs of fused kernels kept until the kernel is done)\n",
                        (unsigned long long) gpu_alloc_rules.load());
            }
            if (gpu_bad_blocks || gpu_same_experts) {
                // ENGINE-2019 (critic-2 c2d0b978): gpu_bad_blocks counts every bad GPU result, a split block's sum too (gpu_result_bad), and for a sum only the sum is
                // redone: so the line names the two kinds apart instead of saying every bad result was a block computed again on the CPU
                const uint64_t n_bad = gpu_bad_blocks.load(), n_sums = std::min<uint64_t>(gpu_bad_sums.load(), n_bad);
                fprintf(stderr, "njae: GPU block check: %llu of %llu checked GPU results returned NaN or inf: %llu block(s) computed again on the CPU, %llu split-block sum(s) "
                                "computed again on the CPU (the block's expert results were checked and kept)%s; %llu block(s) had all tokens on the same experts\n",
                        (unsigned long long) n_bad, (unsigned long long) gpu_checked.load(), (unsigned long long) (n_bad - n_sums), (unsigned long long) n_sums,
                        gpu_blocks_off ? " (GPU blocks turned off)" : "", (unsigned long long) gpu_same_experts.load());
            }
            if (gpu_dev2) {
                fprintf(stderr, "njae: of those, %llu ran on the second card %s (NJAE_GPU_DEV2)\n", (unsigned long long) gpu_alt_blocks.load(), ggml_backend_dev_name(gpu_dev2));
            }
        }
        if (cache_on && !stats && gpu_dev && gpu_fallbacks.load() > 0) {      // TRAPS-A: the CPU fallbacks are said without MOE_CACHE_STATS too
            fprintf(stderr, "%s\n", mcfb::exit_line(gpu_fallbacks.load(), gpu_nomem.load(), gpu_segments.load()).c_str());
        }
        if (test_skip_pct >= 0) {       // TEST-1170: always printed (not only with MOE_CACHE_STATS): a timing run must say what it skipped
            const uint64_t sk = test_skipped, co = test_computed;
            fprintf(stderr, "njae: TEST_SKIP_PCT=%d (timing test, output not valid): executor expert picks skipped %llu, computed %llu (%.1f%% skipped); "
                    "executor ran %llu ops; CPU path %.2fs of %.2fs backend time (%.1f%%; backend only, not the whole token: the CPU expert share f is 1 - decode time at 100 %% / decode time at 0 %% across the arms)%s\n", test_skip_pct, (unsigned long long) sk,
                    (unsigned long long) co, sk + co ? 100.0 * sk / (double) (sk + co) : 0.0, (unsigned long long) exec_ops.load(), ns_cpu / 1e9, ns_total / 1e9,
                    ns_total ? 100.0 * ns_cpu / (double) ns_total : 0.0, sk + co ? "" : " -- NOTHING reached the executor, nothing was skipped");
        }
        if (cache_on && plat::view_drop_stats().calls.load() > 0) {      // CACHE-972: the file-view drop (Linux: MOE_CACHE_LINUX_VIEW_DROP=pageout or the default cold hint)
            const char * m = njae_getenv("MOE_CACHE_LINUX_VIEW_DROP");
            fprintf(stderr, "njae: file-view drops: %llu calls, %.2f GiB of views asked to drop (mode %s, %llu madvise calls refused by the kernel)\n", (unsigned long long) plat::view_drop_stats().calls.load(),
                    plat::view_drop_stats().bytes.load() / 1073741824.0, m && strcmp(m, "pageout") == 0 ? "pageout" : "cold", (unsigned long long) plat::view_drop_stats().failed.load());
        }
        if (cache_on && !stats && auto_mode) {      // LAUNCHER-1281: always printed (not only with MOE_CACHE_STATS), so a growth run on the file-view path (LAUNCHER-1279) can be read from the plain log
            fprintf(stderr, "njae: auto cache at exit: final budget %.2f GiB, shrinks %llu, grows %llu%s\n", budget / 1073741824.0, (unsigned long long) tune_shrinks, (unsigned long long) tune_grows,
                    live_keep ? (", live-follow shrinks " + std::to_string(live_shrinks) + ", grows " + std::to_string(live_grows)).c_str() : "");
        }
        if (!ho_mismatch.empty()) {          // ENGINE-2051: the start line again beside llama.cpp's "engaged on 0.0 %" summary (always, not only with stats)
            fprintf(stderr, "%s\n", ho_mismatch.c_str());
        }
        if (cache_on && stats) {
            const uint64_t h = hits, m = misses;
            if (read_fallbacks) {
                fprintf(stderr, "njae: reads that needed the buffered fallback: %llu\n", (unsigned long long) read_fallbacks);
            }
            if (exec_on) {
                // ", checked N, mismatches M" stays right after "itself": CI greps that exact sequence (identity.yml, executor byte-check)
                fprintf(stderr, "njae: executor ran %llu expert ops itself%s%s\n", (unsigned long long) exec_ops,
                        exec_check ? (std::string(", checked ") + std::to_string(exec_checked.load()) + ", mismatches " + std::to_string(exec_mismatch.load()) +
                                      (exec_check_failed.load() ? ", the reference failed " + std::to_string(exec_check_failed.load()) : std::string())).c_str() : "",
                        exec_fuse ? (std::string("; ") + std::to_string(exec_fused.load()) + " gate+up pairs as one pool job").c_str() : "");
                fprintf(stderr, "njae: weight-scaled expert ops run by the executor: %llu\n", (unsigned long long) exec_scaled_ops.load());     // ENGINE-1652: tests/exec_scaled_floor.sh reads it
                fprintf(stderr, "njae: executor stepped aside (all resident) in %llu graphs; %llu of them waited for experts still loading\n",
                        (unsigned long long) stepaside_graphs, (unsigned long long) stepaside_waits);
            }
            if (exec_on && exec_bytes_resident.load() + exec_bytes_mapped.load()) {      // ENGINE-1873 P6a
                const double all = (double) (exec_bytes_resident.load() + exec_bytes_mapped.load());
                char hot[96] = "";      // critic 011df4a1 F3: the hot-set part only when the hot set is on
                if (pool && pool->l3hot_on) {
                    snprintf(hot, sizeof hot, "; L3 hot set %.1f GB (%.1f %%, NJAE_L3_HOT)", exec_bytes_hot.load() / 1e9, 100.0 * (double) exec_bytes_hot.load() / all);
                }
                fprintf(stderr, "njae: executor expert data: %.1f GB from the plugin's own cache, %.1f GB from the model file mapping (%.1f %%)%s\n",
                        exec_bytes_resident.load() / 1e9, exec_bytes_mapped.load() / 1e9, 100.0 * (double) exec_bytes_mapped.load() / all, hot);
            }
            if (exec_on) {
                for (int ty = 0; ty < 64; ty++) {
                    if (exec_type_ops[ty]) {
                        if (exec_type_ns[ty]) {      // time is recorded only with MOE_CACHE_EXEC_TIMES (idea D13)
                            fprintf(stderr, "njae: executor by type %-8s ops=%llu time=%.2fs expert data=%.1f GB (%.2f GB/s incl. waits)\n", ggml_type_name((ggml_type) ty),
                                    (unsigned long long) exec_type_ops[ty], exec_type_ns[ty] / 1e9, exec_type_bytes[ty] / 1e9, (double) exec_type_bytes[ty] / exec_type_ns[ty]);
                        } else {
                            fprintf(stderr, "njae: executor by type %-8s ops=%llu expert data=%.1f GB\n", ggml_type_name((ggml_type) ty),
                                    (unsigned long long) exec_type_ops[ty], exec_type_bytes[ty] / 1e9);
                        }
                    }
                }
            }
            if (route_mode) {
                fprintf(stderr, "njae: approximate routing (skip): %llu low-ranked picks looked at, %llu given up\n",
                        (unsigned long long) route_considered, (unsigned long long) route_skipped);
            }
            if (fewer > 0) {
                fprintf(stderr, "njae: approximate: fewer experts (NJAE_FEWER=%d): %llu of the lowest-ranked picks on executor layers dropped\n", fewer, (unsigned long long) fewer_dropped);
            }
            if ((route_mode || fewer > 0) && route_kept_tiled > 0) {      // ENGINE-1969
                fprintf(stderr, "njae: approximate: %llu expert groups kept every pick: llama.cpp computes them itself (one expert with 8+ rows, or forced tiling) and reads every pick\n",
                        (unsigned long long) route_kept_tiled);
            }
            if (exec_check && exec_check_routed > 0) {
                fprintf(stderr, "njae: executor check: %llu ops with picks changed by approximate routing were not compared (the reference reads every pick)\n",
                        (unsigned long long) exec_check_routed);
            }
            if (small_mapped || small_over) {
                fprintf(stderr, "njae: cache smaller than one op: %llu experts mapped from the model file, %llu loaded over the cache size\n",
                        (unsigned long long) small_mapped, (unsigned long long) small_over);
            }
            if (commit_evictions) {
                fprintf(stderr, "njae: Windows commit was short (refused, or below the headroom kept for others): %llu experts given back early, cache ended at %.2f GiB\n",
                        (unsigned long long) commit_evictions, budget / 1073741824.0);
            }
            if (cpu_check_reloads) {
                fprintf(stderr, "njae: internal: %llu experts were loaded again right before llama.cpp's kernels (please report)\n", (unsigned long long) cpu_check_reloads);
            }
            if (reads_refused) {
                fprintf(stderr, "njae: %llu expert reads failed because their model file is no longer the file that was loaded\n", (unsigned long long) reads_refused.load());
            }
            if (pack_on) {
                fprintf(stderr, "njae: pack: %llu reads of %.1f GB carried %llu expert slices (%llu fallbacks to the model file)\n", (unsigned long long) pack_reads.load(),
                        pack_bytes.load() / 1e9, (unsigned long long) pack_slices.load(), (unsigned long long) pack_fallbacks.load());
            }
            fprintf(stderr, "njae: reads straight into place %llu, via bounce buffer %llu, repacked %llu\n", (unsigned long long) direct_jobs, (unsigned long long) bounce_jobs, (unsigned long long) repack_jobs);
            if (async_in) {
                fprintf(stderr, "njae: inputs read from the GPU asynchronously: %llu\n", (unsigned long long) async_in);
            }
            // DECODE-1402 / audit row 8 counters. Process-wide totals (prompt and decode together). For a per-token figure take the difference between two live JSON
            // snapshots at idle boundaries around an isolated decode window and divide by the server's generated tokens of that window.
            // split_inputs_read and async_in are different populations (see mc_state_times.h): they give no share of blocking copies.
            if (stats && (async_in || ext_sync_drains || flush_attempts || split_inputs_read)) {        // N2: the line is for MOE_CACHE_STATS=1 runs; without it nothing new is printed
                fprintf(stderr, "njae: sync counters: drains of queued GPU reads by synchronize calls from outside our compute (scheduler per input, backend-wide and direct syncs) %llu; "
                        "small-node flush attempts %llu; our compute calls %llu\n",
                        (unsigned long long) ext_sync_drains.load(), (unsigned long long) flush_attempts.load(), (unsigned long long) graphs.load());
                if (g_cnt_seg_times) {
                    fprintf(stderr, "njae: sync counters, timed: those drains %.3fs (whole drain loop); flush attempts %.3fs (whole attempt: setup, CPU compute, cleanup); "
                            "input copies named in our compute graphs (any source, distinct per call) %llu; reads queued by our hook (a separate count) %llu\n",
                            ns_ext_sync_drains / 1e9, ns_flush_attempts / 1e9, (unsigned long long) split_inputs_read.load(), (unsigned long long) async_in.load());
                } else {
                    fprintf(stderr, "njae: sync counters: times and split inputs are not counted (set NJAE_SEG_TIMES=1)\n");
                }
            }
            fprintf(stderr, "njae: time evict=%.3fs (decode %.3fs, %llu decode calls) of prep %.2fs\n",
                    evict_t.ns.load() / 1e9, evict_t.ns_dec.load() / 1e9, (unsigned long long) evict_t.calls_dec.load(), ns_prep / 1e9);
            if (defer_evict) {
                fprintf(stderr, "njae: deferred evict: %llu releases handed to readers (%.3fs there, %.3fs of them from decode), %llu run inline (queue full), "
                                "%llu cancelled by a reload, %llu reloads waited %.3fs (decode %.3fs), %llu dropped unrun at exit\n",
                        (unsigned long long) defer_st.deferred.load(), defer_st.ns_release.load() / 1e9, defer_st.ns_release_dec.load() / 1e9,
                        (unsigned long long) defer_st.inline_full.load(), (unsigned long long) defer_st.cancelled.load(), (unsigned long long) defer_st.waits.load(),
                        defer_st.ns_wait.load() / 1e9, defer_st.ns_wait_dec.load() / 1e9, (unsigned long long) defer_st.discarded_at_stop.load());
            }
            fprintf(stderr, "njae: time prep=%.2fs (of which reads %.2fs) cpu_compute=%.2fs total_in_backend=%.2fs\n", ns_prep / 1e9, ns_read / 1e9, ns_cpu / 1e9, ns_total / 1e9);
            if (n_gap) {
                static const char * bn[4] = { "<0.2 ms", "<1 ms", "<5 ms", ">=5 ms" };
                fprintf(stderr, "njae: seg-times: between our graph splits %.2fs over %llu gaps; waiting for async GPU inputs %.2fs; long-prompt GPU blocks %.2fs\n",
                        ns_gap / 1e9, (unsigned long long) n_gap.load(), ns_sync / 1e9, ns_gpu_seg / 1e9);
                int top = 0;
                for (int k = 1; k < 4; k++) { if (top_gap_ns[k] > top_gap_ns[top]) top = k; }
                fprintf(stderr, "njae: seg-times: page faults of the process: %llu inside the gaps, %llu inside our backend; longest gap %.0f ms (graph %llu, %llu faults)\n",
                        (unsigned long long) gap_faults.load(), (unsigned long long) in_faults.load(), top_gap_ns[top] / 1e6,
                        (unsigned long long) top_gap_graph[top].load(), (unsigned long long) top_gap_faults[top].load());
                if (mcenv::env_on("MOE_CACHE_E1_TIMES")) {
                    fprintf(stderr, "njae: e1: CPU time inside the gaps: process %.2fs, graph thread %.2fs (of %.2fs wall); inside our backend: process %.2fs, graph thread %.2fs (of %.2fs wall)\n",
                            e1_gap_cpu_ns / 1e9, e1_gap_tcpu_ns / 1e9, ns_gap / 1e9, e1_in_cpu_ns / 1e9, e1_in_tcpu_ns / 1e9, ns_total / 1e9);
                    for (int k = 0; k < 2; k++) {
                        const double n = (double) e1_blk_n[k].load();
                        fprintf(stderr, "njae: e1: GPU blocks %s: %llu blocks, %llu parts; prep %.2fs, upload %.2fs (waiting for experts %.2fs, %llu faults), compute %.2fs, read back %.2fs; rows computed %llu, kept %llu (%.0f %%)\n",
                                k ? "split" : "whole", (unsigned long long) e1_blk_n[k].load(), (unsigned long long) e1_parts[k].load(), e1_prep_ns[k] / 1e9, e1_up_ns[k] / 1e9,
                                e1_wait_ns[k] / 1e9, (unsigned long long) e1_up_faults[k].load(), e1_comp_ns[k] / 1e9, e1_get_ns[k] / 1e9,
                                (unsigned long long) e1_rows_comp[k].load(), (unsigned long long) e1_rows_use[k].load(), e1_rows_comp[k] ? 100.0 * e1_rows_use[k] / e1_rows_comp[k] : 0.0);
                        (void) n;
                    }
                }
                for (int b = 0; b < 4; b++) {
                    fprintf(stderr, "njae: seg-times: gaps %s: %llu, %.2fs\n", bn[b], (unsigned long long) gap_b_n[b].load(), gap_b_ns[b] / 1e9);
                }
            }
            if (gapw.n_100ms) {         // DECODE-1741: time spent outside our graphs between two decode steps or draft checks (always counted)
                fprintf(stderr, "njae: pauses while decoding: %llu gaps of 100 ms or more between two graphs of at most %lld new token(s) (decode steps, draft checks), "
                                "%.2f s; %llu of 1 s or more, %.2f s; longest %.0f ms (time outside the plugin's graphs: llama-server's own work, the GPU's part or the OS; "
                                "a follow-up request after a wait counts too when it brings at most %lld new token(s))\n",
                        (unsigned long long) gapw.n_100ms.load(), (long long) gapw.limit, gapw.ns_100ms / 1e9, (unsigned long long) gapw.n_1s.load(), gapw.ns_1s / 1e9, gapw.max_ns / 1e6, (long long) gapw.limit);
            }
            fprintf(stderr, "njae: graphs=%llu groups=%llu ops=%llu hits=%llu misses=%llu (hit %.1f%%) read=%.1f MB evictions=%llu resident=%.2f GiB%s%s%s\n",
                    (unsigned long long) graphs, (unsigned long long) groups, (unsigned long long) ops, (unsigned long long) h, (unsigned long long) m,
                    h + m ? 100.0 * h / (h + m) : 0.0, bytes / 1e6, (unsigned long long) evictions, resident_bytes / (double) (1u << 30),
                    classlru ? (" | policy classlru (" + std::to_string(nclass) + " classes, half-life " + std::to_string((int) classlru_hl) + " tokens): promotions " +
                                std::to_string(cls_promotions) + ", demotions " + std::to_string(cls_demotions)).c_str() : "",
                    rb_on ? rb_summary().c_str() : "",
                    auto_mode ? (std::string(" | auto: final budget ") + std::to_string(budget / 1073741824.0).substr(0, 5) + " GiB, shrinks " + std::to_string(tune_shrinks) + ", grows " + std::to_string(tune_grows) + (live_keep ? ", live-follow shrinks " + std::to_string(live_shrinks) + ", grows " + std::to_string(live_grows) : std::string())).c_str() : "");
        }
    }

    // process exit on Windows: ExitProcess has already ended every other thread before the DLL detach runs this, so a lock may be held by a dead
    // thread and a condition variable may wait for dead waiters (llama-perplexity hung at exit forever, PC 2026-10-28, code-audit row 32). No
    // lock, notify or join: save the profile when nothing holds `mu`, report, and leave the state allocated (its threads and mutexes cannot be
    // destroyed safely). Linux never takes this path: its exit runs the destructor while the threads are alive
    void exit_without_threads() {
        std::mutex & pio = prof_io_mutex();
        bool free_now = false;
        if (mu.try_lock()) {
            if (pio.try_lock()) {
                pio.unlock();
                free_now = true;
            }
            mu.unlock();
        }
        if (free_now) {
            finish();
        } else if (trace_f) {
            fclose(trace_f);
        }
    }

    // run fn(0..n_io) on up to max_workers helpers and the caller, wait until all participants are done (Codex #27)
    void run_parallel(const std::function<void(int)> & fn, int max_workers = -1) {
        const int n_all = (int) workers.size();
        const int n_use = (max_workers < 0 || max_workers > n_all) ? n_all : max_workers;
        if (n_use <= 0) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(wmu);
            task = fn;
            busy = n_use;
            to_claim = n_use;
            gen++;
        }
        wcv.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lk(wmu);
        dcv.wait(lk, [this] { return busy == 0; });
    }

    void worker_main(int id) {
        int seen = 0;
        for (;;) {
            std::function<void(int)> fn;
            {
                std::unique_lock<std::mutex> lk(wmu);
                wcv.wait(lk, [&] { return stop || (gen != seen && to_claim > 0); });
                if (stop) {
                    return;
                }
                seen = gen;
                to_claim--;
                fn = task;
            }
            fn(id);
            bool last = false;
            {
                std::lock_guard<std::mutex> lk(wmu);
                last = (--busy == 0);
            }
            if (last) {
                dcv.notify_one();
            }
        }
    }

    // CACHE-271: a read that failed for good (after the retries and the buffered fallback): note the destination range (a merged read, a rebalance read
    // and a single expert alike); be_compute fails the graph and evict_failed_reads() throws the experts out of the cache
    void note_read_failed(const io_job_t & j) {
        read_fails.note((uintptr_t) j.dst, j.nb2);
    }

    // CACHE-693: one line per process the first time a read buffer cannot be allocated; every later one only counts (read_buf_fails)
    void read_buf_failed(const char * what) {
        if (read_buf_fails.fetch_add(1) == 0) {
            fprintf(stderr, "njae: out of memory for %s: the expert reads that needed it are failed. The request that needs those experts gets an error, the server keeps "
                            "running and reads them again on the next request. Free memory, or lower --ram or the context\n", what);
        }
    }
    // a pack job that could not read: every slice it carries is noted (the carrier itself has no destination)
    void note_pack_failed(const pack_job_t & p) {
        for (int i = 0; i < p.n; i++) {
            note_read_failed(p.j[i]);
        }
    }

    // Called by be_compute (compute thread, no graph running) with the ranges take() returned. Every expert whose bytes overlap a failed range leaves the
    // cache (it must never be served as resident); one whose reader has not yet cleared `loading` is waited for first (the reader always clears it).
    void evict_failed_reads(const std::vector<mcreadfail::registry_t::range_t> & bad, bool everything = false) {
        std::unique_lock<std::mutex> lk(mu);
        for (size_t n = 0; n < node_owner.size(); n++) {
            const tinfo_t & ti = *tensors[node_owner[n]];
            const uintptr_t start = (uintptr_t) ti.data + (size_t) ((int) n - ti.node0) * ti.nb2;
            bool hit = everything;       // a range that could not be recorded: every expert counts as failed
            for (const auto & r : bad) {
                hit = hit || mcreadfail::registry_t::overlaps(r, start, ti.nb2);
            }
            if (!hit) {
                continue;
            }
            while (nodes[n].loading) {
                load_cv.wait(lk);
            }
            if (nodes[n].resident) {
                evict((int) n, false);
            }
        }
    }

    bool is_view_job(const io_job_t & j) const {
        const auto i = (size_t) j.fdi;
        if (i >= views.size() || !views[i]) { return false; }
        const uintptr_t offset = (uintptr_t) j.dst - (uintptr_t) views[i];
        return offset < view_sizes[i] && j.nb2 <= view_sizes[i] - offset;
    }

    void read_job(const io_job_t & j, char *& bounce, size_t & capacity) {
        // idea I08: a job's expert lives in the view of its own file (ti->data = views[ti->fdi] + offset), so test that one view instead of searching all
        if (is_view_job(j)) {
            if (!plat::file_view_load(j.dst, j.nb2)) {      // Windows file-view cache: bring the expert's file pages into the working set
                // CACHE-685: the model file is cut short or unreadable here. The expert's bytes must come from the view (compute reads them there), so
                // there is no buffered fallback; stop with the reason like a failed buffered read does, instead of a SIGBUS in the next touch.
                fprintf(stderr, "njae: read failed at offset %llu of %s: the model file is cut short or cannot be read (disk error, or the file changed after loading)\n",
                        (unsigned long long) j.off, shard_paths[(size_t) j.fdi].c_str());
                note_read_failed(j);            // CACHE-271: this request fails, the server keeps running
                return;
            }
            direct_jobs++;
            bytes += j.nb2;
            return;
        }
        const size_t aoff = j.off / PAGE * PAGE;
        const size_t shift = j.off - aoff;
        const size_t len = round_up(shift + j.nb2);
        // Straight into place (direct) only the whole pages inside the expert are read. Its first and last partial pages are shared with the
        // neighbouring experts, which may be in use right now: they go through the bounce buffer and only this expert's bytes are copied.
        // (Before, the aligned read covered the shared pages too. The bytes it wrote there were the same, but on Windows a page under an
        // unbuffered read briefly holds other data: the executor read garbage in the last rows of a neighbouring expert, NaN router scores,
        // repeated expert ids, then the crash at request 2. PC 2026-10-27, Qwen3.5-122B from a fast NVMe drive; MOE_CACHE_DIRECT=0 fixed it.)
        char * const lo = j.dst, * const hi = j.dst + j.nb2;
        char * const in0 = (char *) round_up((uintptr_t) lo), * const in1 = (char *) ((uintptr_t) hi / PAGE * PAGE);
#ifndef MOE_CACHE_TEST_MUTANT_DIRECT_SHARED   // CI only: the old aligned read over the shared pages must fail the poisoned-reads step
        const bool direct = j.direct && !j.rtensor && in1 > in0;
#else
        const bool direct = false;
        if (j.direct && !j.rtensor) {
            if (test_poison) {
                memset(lo - shift, 0xff, len);
                std::this_thread::sleep_for(std::chrono::microseconds(test_read_delay_us));
            }
            plat::mem_commit(lo - shift, len + PAGE);
            const plat::file_t & f0 = fds[j.fdi];
            for (size_t done = 0; done < shift + j.nb2;) {
                const ptrdiff_t got = plat::file_pread(f0, lo - shift + done, len - done, (uint64_t) (aoff + done));
                if (got <= 0) { abort(); }
                done += (size_t) got;
            }
            direct_jobs++;
            bytes += len;
            return;
        }
#endif
        // the pages must exist before they are written (Windows); one extra page covers kernels that read a little past the end
        if (!plat::mem_commit(j.dst, j.nb2 + PAGE)) {
            commit_fatal("an expert read (its pages were committed when it was queued, then given back)", j.nb2);
        }
        if (test_poison) {      // test switch: what this read writes holds garbage for a while (only this expert's bytes, which nobody reads yet)
            memset(lo, 0xff, j.nb2);
            std::this_thread::sleep_for(std::chrono::microseconds(test_read_delay_us));
        }
        // each piece: a read with retries; if it keeps failing, one more try through a normal buffered read; then stop (never serve wrong data)
        const bool inject_job = fault_every > 0 && (++fault_ctr % (uint64_t) fault_every) == 0;   // test switch: this read fails every direct attempt
        auto read_all = [&](const plat::file_t & rfd, bool inject, char * buf, size_t want, size_t need, uint64_t foff, bool * unsupported) {
            return mcretry::read_fully([&](size_t done) -> ptrdiff_t {
                if (inject && inject_job) {
                    errno = EIO;
                    return -1;
                }
                return plat::file_pread(rfd, buf + done, want - done, foff + done);
            }, plat::sleep_ms, need, mcretry::kRetries, mcretry::kDelayMs, inject, unsupported);
        };
        // want: aligned length asked for; need: bytes that must arrive (the end of the file can cut the last aligned page short)
        auto read_piece = [&](char * buf, size_t want, size_t need, uint64_t foff) -> bool {
            if (!direct_broken[(size_t) j.fdi].load(std::memory_order_relaxed)) {
                bool unsupported = false;
                if (read_all(fds[j.fdi], true, buf, want, need, foff, &unsupported)) {
                    return true;
                }
                if (unsupported) {      // the file system accepted open(O_DIRECT) but refuses the read: do not pay the failed read for every piece
                    direct_broken[(size_t) j.fdi].store(true, std::memory_order_relaxed);
                }
            }
            plat::file_t bfd;
            bool refused = false;
            {
                std::lock_guard<std::mutex> lk(fds_buf_mu);
                bfd = buffered_file_locked(j.fdi);
                refused = !bfd.ok() && pack_guard.refused((size_t) j.fdi);
            }
            if (refused) {      // critic-2 9c737474 N1: said once when it was refused (buffered_file_locked); no read happened, so no read error to print
                reads_refused++;
                return false;
            }
            bool unsupported_unused = false;
            // CACHE-271 option c: the graph that needs this expert fails (be_compute returns GGML_STATUS_FAILED, llama.cpp fails the request); never wrong data
            if (!bfd.ok() || !read_all(bfd, false, buf, need, need, foff, &unsupported_unused)) {
                fprintf(stderr, "njae: read failed at offset %llu of %s: %s (disk error, or the model file changed after loading): this request fails, the server keeps running\n",
                        (unsigned long long) foff, shard_paths[j.fdi].c_str(), plat::last_error().c_str());
                return false;
            }
            if (read_fallbacks++ == 0) {
                fprintf(stderr, "njae: direct read failed, used a buffered read instead (output stays correct; this may be slower)\n");
            }
            return true;
        };
        {
            // Only partial edge pages use scratch on a direct read (2 pages for Linux preadv head+tail, 1 page otherwise).
            const size_t need = direct ? (in0 > lo || in1 < hi ? 2 * PAGE : 0) : len;
            if (need && !mcreadbuf::ensure(bounce, capacity, need, [](size_t n) { return plat::aligned_alloc_page(n); }, [](char * q) { plat::aligned_free_page(q); })) {
                read_buf_failed("a read buffer");
                note_read_failed(j);
                return;
            }
        }
#if defined(__linux__)
        // LINUX-002: the three pieces below as ONE call (the file range is contiguous; only the destinations differ): the two partial pages were each a
        // synchronous device round trip of their own. Any error or short read falls through to the piece by piece path (retries, buffered fallback)
        if (direct && !inject_job && !direct_broken[(size_t) j.fdi].load(std::memory_order_relaxed)) {
            const mcdio::plan_t pl = mcdio::plan(lo, j.nb2, (uint64_t) j.off, bounce, PAGE);
            if (pl.ok) {
                struct iovec iov[3];
                for (int i = 0; i < pl.n; i++) { iov[i].iov_base = pl.p[i].buf; iov[i].iov_len = pl.p[i].len; }
                ssize_t got;
                do { got = preadv(fds[j.fdi].fd, iov, pl.n, (off_t) pl.foff); } while (got < 0 && errno == EINTR);
                if (got >= 0 && (size_t) got >= pl.need) {
                    if (pl.head_len) { memcpy(lo, pl.head_src, pl.head_len); }
                    if (pl.tail_len) { memcpy(hi - pl.tail_len, pl.tail_src, pl.tail_len); }
                    direct_jobs++;
                    one_call_reads++;
                    bytes += j.nb2;
                    return;
                }
            }
        }
#endif
        if (direct) {
            if (in0 > lo) {                 // first partial page: aligned read into the bounce buffer, copy this expert's part
                if (!read_piece(bounce, PAGE, PAGE, aoff)) { note_read_failed(j); return; }
                memcpy(lo, bounce + shift, (size_t) (in0 - lo));
            }
            if (!read_piece(in0, (size_t) (in1 - in0), (size_t) (in1 - in0), (uint64_t) (j.off + (size_t) (in0 - lo)))) { note_read_failed(j); return; }
            if (hi > in1) {                 // last partial page
                if (!read_piece(bounce, PAGE, (size_t) (hi - in1), (uint64_t) (j.off + (size_t) (in1 - lo)))) { note_read_failed(j); return; }
                memcpy(in1, bounce, (size_t) (hi - in1));
            }
            direct_jobs++;
        } else {
            if (!read_piece(bounce, len, shift + j.nb2, aoff)) { note_read_failed(j); return; }
            if (j.rtensor) {
                // repack this one expert into its place: use a copy of the tensor that describes a single expert
                ggml_tensor v = *j.rtensor;
                v.ne[2] = 1;
                v.ne[3] = 1;
                v.nb[2] = v.nb[1] * v.ne[1];
                v.nb[3] = v.nb[2];
                v.data = j.dst;
                v.view_src = nullptr;
                v.buffer = repack_buf;          // ggml_backend_tensor_set writes through the tensor's own buffer
                ggml_backend_tensor_set(&v, bounce + shift, 0, j.nb2);
                repack_jobs++;
            } else {
                memcpy(j.dst, bounce + shift, j.nb2);
                bounce_jobs++;
            }
        }
        bytes += len;
    }

    // read the jobs (and the pack jobs, which this function deletes) on the reader threads and the caller; returns when all are done
    void do_reads(const std::vector<io_job_t> & jobs, std::vector<pack_job_t *> * pjs = nullptr) {
        const size_t n_pack = pjs ? pjs->size() : 0;
        std::vector<uint8_t> done_mask;
        size_t uring_done = 0;
#if defined(__linux__)
        // v0.4.3 (NJAE_IO_URING=1, opt-in default off): submit eligible multi-job Linux reads in one
        // io_uring_enter batch per shard (buffered fd via buffered_file_locked, non-repack, non-view).
        // Any incomplete/errored job falls through seamlessly to the standard read_job() path below.
        static const bool uring_on = mcenv::env_on("MOE_CACHE_IO_URING");
        if (uring_on && win_view) {              // ENGINE-2062 B5: say once why io_uring does nothing in the view mode, instead of a silent ignore
            static std::once_flag uring_view_note;
            std::call_once(uring_view_note, [] {
                fprintf(stderr, "njae: NJAE_IO_URING=1 is not used: the expert reads go through the mapped model file (NJAE_LINUX_VIEW=0 turns that off)\n");
            });
        }
        if (uring_on && !win_view && jobs.size() >= 2 && fault_every == 0 && !test_poison) {
            static thread_local mcuring::ring_t tls_ring;
            static thread_local bool tls_ring_tried = false;
            static std::atomic<bool> uring_logged{false};
            if (!tls_ring_tried) {
                tls_ring_tried = true;
                const bool ok_init = tls_ring.init(64);
                if (!uring_logged.exchange(true, std::memory_order_relaxed)) {
                    fprintf(stderr, "njae: NJAE_IO_URING=1: %s\n",
                            ok_init ? "active (64-entry Linux io_uring)" : "io_uring_setup unavailable, using standard reader fallback");
                }
            }
            if (tls_ring.ready()) {
                done_mask.assign(jobs.size(), 0);
                size_t start = 0;
                while (start < jobs.size()) {
                    const auto & j0 = jobs[start];
                    if (j0.rtensor || !j0.dst || j0.nb2 == 0 || j0.fdi < 0 || (size_t) j0.fdi >= shard_paths.size()) {
                        start++;
                        continue;
                    }
                    const int fdi = j0.fdi;
                    std::vector<size_t> idxs;
                    std::vector<mcuring::req_t> reqs;
                    for (size_t k = start; k < jobs.size(); ++k) {
                        const auto & jk = jobs[k];
                        if (!done_mask[k] && jk.fdi == fdi && !jk.rtensor && jk.dst && jk.nb2 > 0) {
                            idxs.push_back(k);
                            reqs.push_back({ jk.dst, jk.nb2, (uint64_t) jk.off, -1 });
                        }
                    }
                    if (idxs.size() >= 2) {
                        plat::file_t bfd;
                        {
                            std::lock_guard<std::mutex> lk(fds_buf_mu);
                            bfd = buffered_file_locked(fdi);
                        }
                        if (bfd.ok()) {
                            tls_ring.read_batch(bfd.fd, reqs.data(), (int) reqs.size());
                            for (size_t r = 0; r < idxs.size(); ++r) {
                                if (reqs[r].res == (int64_t) jobs[idxs[r]].nb2) {
                                    done_mask[idxs[r]] = 1;
                                    uring_done++;
                                    direct_jobs++;          // ENGINE-2062 B6: a ring read lands straight in place; count it like the other reads
                                    bytes += jobs[idxs[r]].nb2;
                                }
                            }
                            if (!tls_ring.ready() && !mcuring::uring_off().load()) {        // (an abandoned ring says so itself) ENGINE-2062 B6: a ring error closed this thread's ring; say so once (its jobs are read again below)
                                static std::once_flag uring_off_note;
                                std::call_once(uring_off_note, [] {
                                    fprintf(stderr, "njae: NJAE_IO_URING=1: an io_uring error turned it off on a reader thread; those reads use the standard reader\n");
                                });
                            }
                        }
                    }
                    while (start < jobs.size() && (done_mask[start] || jobs[start].fdi == fdi)) {
                        start++;
                    }
                }
            }
        }
#endif
        const size_t n_rem = n_pack + (jobs.size() - uring_done);
        if (n_rem > 0) {
            std::atomic<size_t> next{0};
            auto fn = [&](int) {
                struct tls_bounce_t {
                    char * ptr = nullptr;
                    size_t sz = 0;
                    ~tls_bounce_t() { plat::aligned_free_page(ptr); }
                };
                static thread_local tls_bounce_t tb;
                for (;;) {
                    const size_t i = next.fetch_add(1);
                    if (i >= n_pack + jobs.size()) {
                        break;
                    }
                    if (i < n_pack) {
                        read_pack_job(*(*pjs)[i]);          // brings its own buffers; notes its slices itself when it has none
                    } else {
                        const size_t ji = i - n_pack;
                        if (!done_mask.empty() && done_mask[ji]) {
                            continue;
                        }
                        read_job(jobs[ji], tb.ptr, tb.sz);
                    }
                }
            };
            if (n_rem <= 1) {
                fn(0);
            } else {
                run_parallel(fn, (int) (n_rem - 1));
            }
        }
        for (size_t i = 0; i < n_pack; i++) {
            delete (*pjs)[i];
        }
        if (pjs) {
            pjs->clear();
        }
    }
