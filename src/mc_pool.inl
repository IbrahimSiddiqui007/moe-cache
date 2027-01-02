// moe-cache plugin part: compute pool of the executor.
// Included by moe_cache_plugin.cpp (one translation unit); not compiled on its own.

namespace {

// ---- compute pool for decode-time expert matrix products (MOE_CACHE_EXEC=1) ----
// llama.cpp splits the rows of an expert statically over its threads and waits for all SSD reads before it starts. This pool takes row chunks
// from a shared counter, starts on the experts that are already in RAM and waits only for the others, so it can also use slower cores.
// It calls the same dot-product functions with the same arguments, so every output value is bit-identical to llama.cpp's.
static inline void cpu_relax() {
#if defined(__x86_64__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// CLEANUP-1736 critic F3 (main 12-25, rule 6: own off flag): after 4095 spins an executor thread that waits for an expert read parks on a
// condition variable (1 ms at most) and the readers wake it. MOE_CACHE_POOL_PARK=0 keeps the old wait: spin only, the stop check every 4096
// spins, and the readers skip the fence and the wake. Built, not measured (a PC A/B is its own gate row).
inline bool pool_park_enabled() {
    static const bool on = mcenv::env_flag("MOE_CACHE_POOL_PARK", true);
    return on;
}
// Readers publish flags with release stores. Keep the hot path lock-free.
struct expert_completion_t {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<unsigned> waiting{0};

    void publish() {
        if (!pool_park_enabled()) {
            return;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (waiting.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lock(mu);
            cv.notify_all();
        }
    }

    void park(const uint8_t * flag) {
        std::unique_lock<std::mutex> lock(mu);
        waiting.fetch_add(1, std::memory_order_seq_cst);
        // A timeout also handles cancellation and independent flag producers.
        cv.wait_for(lock, std::chrono::milliseconds(1), [flag] {
            return !__atomic_load_n(flag, __ATOMIC_ACQUIRE);
        });
        waiting.fetch_sub(1, std::memory_order_relaxed);
    }
};
static expert_completion_t expert_completion;

constexpr int EXEC_MAXCOL = 8;
// DECODE-818: one weight row against up to EXEC_MAXCOL activation columns (the row is unpacked once); s[k] = dot(row, vy[k]), each bit-identical
// to the task's one-column kernel. Only the plugin's own kernels have one (fast_iq3.h); null: the columns go one by one through dot.
using exec_multi_t = void (*)(int n, int ncol, float * const * s, const void * vx, const void * const * vy);   // tokens per step the executor takes (single-token decode and small batches such as speculative verification)

struct exec_task_t {
    const char * w;        // first row of this expert's matrix
    int          ncol = 0; // activation columns that use this expert (one per token that picked it)
    const char * cols[EXEC_MAXCOL];   // quantised activation columns
    float *      dsts[EXEC_MAXCOL];   // outputs (rows floats each)
    const uint8_t * flag;  // non-null: the expert is still being read while *flag is non-zero
    int64_t      rows;
    ggml_vec_dot_t dot = nullptr;   // idea D04: this task's own kernel and row stride (the job's when null / 0), so ops of different weight types can share one job
    size_t       nb01 = 0;
    exec_multi_t mdot = nullptr;    // DECODE-818: multi-column kernel matching dot (used when ncol > 1)
    int          home = -1;         // ENGINE-1873 P3b (MOE_CACHE_L3_HOT): the L3 group of a hot expert, set when the task is built; -1 = by address
};

#ifdef _WIN32
// what this thread's executor work is computing right now: the Windows crash report prints it (a fault inside a pool worker otherwise says only
// "not inside a graph"). Plain stores, one thread-local lookup per job; Windows-only so Linux skips ~10M TLS stores/token.
struct exec_where_t {
    const char *        op = nullptr;     // name of the op's output tensor; nullptr: not inside executor work
    const exec_task_t * task = nullptr;
    int64_t             r = -1;
    int                 k = -1;
    const float *       dst = nullptr;
};
thread_local exec_where_t g_exec_where;
#endif
// ENGINE-1773: the core type of a pinned compute thread (fastk3::core_kind_t: 0 = not pinned, not a hybrid CPU or not x86, 1 = performance core,
// 2 = efficiency core), and on a hybrid CPU the plugin's IQ3_XXS kernel picked for performance cores together with the function that gives an
// efficiency-core thread its own pick (timed on that core at first use; mc_exec.inl). Both kernels give the same bits, so only speed changes.
thread_local int t_core_kind = 0;
struct iq3_eff_swap_t {
    ggml_vec_dot_t from = nullptr;                                 // the performance-core kernel the tasks carry
    void (*get)(ggml_vec_dot_t & dot, exec_multi_t & mdot) = nullptr;   // replaces both with the efficiency-core pick
};
iq3_eff_swap_t g_iq3_eff;     // written once, before the first task with that kernel is published (run() publishes with seq_cst)

struct exec_job_t {
    const char * name = nullptr;          // the op (for the crash report)
    const exec_task_t * tasks = nullptr;
    int      total = 0;        // chunks
    int      nch = 1;          // chunks per task
    int      chunk = 32;       // rows per chunk
    int64_t  ne00 = 0;
    size_t   nb01 = 0;
    ggml_vec_dot_t dot = nullptr;
    // DECODE-148: the two counters every worker writes sit on their own cache lines, away from the read-only fields above and from each other,
    // so a claim (next) does not make the others' reads of chunk/nch/tasks miss (false sharing). Same results; speed to be confirmed by a paired run.
    alignas(64) std::atomic<int> next{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) uint64_t t_pub_ns = 0;     // MOE_CACHE_EXEC_TIMES: when run() published the job
    // DECODE-923 (MOE_CACHE_CCD_SPLIT): ngroups > 0 gives every L3 group its own tasks and chunk counter (next is then unused)
    int      ngroups = 0;
    const int * gtask[mcccd::MAXG] = {};   // per group: indices into tasks
    int      gtotal[mcccd::MAXG] = {};     // per group: chunks
    struct alignas(64) counter_t { std::atomic<int> v{0}; } gnext[mcccd::MAXG];
    // ENGINE-1873 P4: lists 0..ng-1 = each group's hot tasks (own threads only), ng..2ng-1 = its shared ones; steal_hot = the guard opened (once per op)
    bool     nosteal = false;
    bool     skip_ecore = false;   // MOE_CACHE_HYBRID_PHASE=auto|p_only: keep single-token decode off E-cores
    int      l3pf = 0;             // ENGINE-1873 P5b: 0 = today (T0 2 rows ahead, every row); 1 = cold rows (home < 0) T0 4 rows ahead, hot rows none; 2 = the same with NTA
    int      gthreads[mcccd::MAXG] = {};
    alignas(64) std::atomic<bool> steal_hot{false};
};

inline uint64_t exec_now_ns() { return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct exec_pool_t {
    std::vector<std::thread> th;
    // Cache-line isolation: caller-published fields (gen, cur, stop) stay read-only to workers during a job,
    // separated from worker-contended `inside` and sleep/wake `parked` so workers never bounce gen/cur across cores.
    alignas(64) std::atomic<uint32_t> gen{0};
    std::atomic<exec_job_t *> cur{nullptr};
    std::atomic<bool> stop{false};
    alignas(64) std::atomic<int> inside{0};
    // Sub-operator fast barrier (MOE_CACHE_POOL_FAST_BARRIER=1, opt-in default off): track active workers per double-buffered job slot
    // so run() returns as soon as j->done == j->total (every output float written & release-fenced) without waiting for straggler workers
    // on other CCDs to decrement `inside`. Only the recycled slot's counter is waited on before refilling jobs[which].
    struct alignas(64) slot_ref_t { std::atomic<int> v{0}; } slot_inside[2];
    const bool fast_barrier = mcenv::env_on("MOE_CACHE_POOL_FAST_BARRIER");
    bool hybrid_bad = false;           // MOE_CACHE_HYBRID_PHASE holds a word it does not know: off, and said at the first job
    const std::string hybrid_word = [] { const char * v = njae_getenv("MOE_CACHE_HYBRID_PHASE"); return std::string(v ? v : ""); }();   // read once: the note quotes it
    const int hybrid_mode = mcccd::hybrid_phase_mode(hybrid_word.c_str(), mcccd::HYBRID_OFF, &hybrid_bad);
    std::atomic<int> n_ecore{0};       // workers pinned to an efficiency core (t_core_kind 2): the ones MOE_CACHE_HYBRID_PHASE can keep out
    std::atomic<int> n_typed{0};       // workers past their pin and core-type read (critic-2 F2: the start line waits for them, so its count is whole)
    std::atomic<int> n_ready{0};       // ENGINE-1978: workers that have read the job generation: every later job reaches them
    std::atomic<uint64_t> n_unready_jobs{0};      // critic-2 a691a7ac N2: jobs that wanted hot lists but ran shared because a worker had not started
    bool opt_said = false;             // the fast-barrier line and the bad-word note, once, at the first pool job
    bool hybrid_said = false;          // the E-core line, once, at the first pool job after every worker read its core type
    alignas(64) std::atomic<int> parked{0};
    std::atomic<uint64_t> parks{0};    // times a worker fell asleep (stats "pool_parks"; idea N30: each one costs an OS wake-up at the next layer)
    // MOE_CACHE_EXEC_TIMES=1 (idea N25): where the executor's wall time goes. busy = threads inside the dot products, flagwait = spinning for an expert
    // still being read, wake = from publish to the moment a worker starts on the job (sum over workers), n_wake = workers that did.
    const bool times = mcenv::env_on("MOE_CACHE_EXEC_TIMES");
    std::atomic<uint64_t> busy_ns{0}, flagwait_ns{0}, wake_ns{0}, n_wake{0}, chunks{0}, t_disp_ns{0}, t_main_ns{0}, t_tail_ns{0}, n_runs{0};
    std::mutex m;
    std::condition_variable cv;
    exec_job_t jobs[2];
    int which = 0;
    mcccd::plan_t ccd;                              // DECODE-923: empty unless the CCD split is on (then thread 0 = the caller, thread i = worker i - 1)
    // ENGINE-1873 P3b (MOE_CACHE_L3_HOT, default off): this pool's hot set. Only the caller thread touches it (task build and after each op), never a worker
    bool l3hot_on = false;
    int  l3_pf = 0;                                 // ENGINE-1873 P5b: MOE_CACHE_L3_PF=1 (1, x86) / MOE_CACHE_L3_NTA=1 (2, AMD only); opt-in. 0b microbench n1228l3mem (7950X, a
                                                    // forecast, two runs on two builds): T0 form 1.02-1.08 x today, NTA form 1.04-1.06 x (ahead on the patched kit)
    bool l3_nosteal = true;                         // ENGINE-1873 P4: MOE_CACHE_L3_NOSTEAL=0 lets every group take hot chunks again (review F26: on under L3_HOT)
    mcl3hot::hot_t l3hot;
    mcresctrl::cat_t cat;
    std::atomic<uint64_t> l3_hot_n{0}, l3_hot_b{0}, l3_refreshes{0}, l3_changes{0};   // ENGINE-1873 P9b: for the stats JSON (written by the caller thread after a refresh)                           // ENGINE-1873 P8: MOE_CACHE_L3_CAT=1 (opt-in, Linux resctrl): set before start(), each worker joins its group
    mcccd::budget_t l3budget;
    int l3hot_first = -1;                           // the expert tensor whose op advances the token clock (the first one seen: once per forward pass)
    std::vector<int> gtasks[2][mcccd::MAXG];        // per job slot, per group: the group's task indices (reused, rewritten only when no worker is inside)
    std::vector<exec_task_t> slot_tasks[2];         // fast barrier: per job slot copies of the task array, so a late worker never reads the caller's array after run()
                                                    // returns (the weights, columns, outputs and flags it points to stay the caller's; a late worker finds no chunk to compute)
    std::vector<int> gweight;
    std::atomic<uint64_t> ccd_stolen{0};            // chunks a thread took from another group after its own ran out

    static void work(exec_job_t * j, exec_pool_t * pool = nullptr, bool worker = false, int home = 0) {
        if (worker && j->skip_ecore && !j->nosteal && t_core_kind == 2) {     // ENGINE-1965: with hot lists (nosteal) only a group's own threads may take
            return;                                                         // them, so an all-E-core group must still run its own work (else a hang)
        }
#ifdef _WIN32
        exec_where_t & wh = g_exec_where;
        wh.op = j->name;
#endif
        const bool tm = pool && pool->times;
        uint64_t busy = 0, fw = 0, nch_done = 0, stolen_local = 0;
        static const int claim_n = njae_getenv("MOE_CACHE_POOL_CLAIM") ? std::max(1, std::min(64, atoi(njae_getenv("MOE_CACHE_POOL_CLAIM")))) : 1;
        int fin = 0;       // idea D10: finished chunks are counted once per worker when it runs out of chunks, not one atomic add per chunk
        if (tm && worker) {
            pool->wake_ns += exec_now_ns() - j->t_pub_ns;
            pool->n_wake++;
        }
        const int ng = j->ngroups;
        const int hg = ng ? home % ng : 0;
        int g = ng ? mcccd::list_at(j->nosteal, ng, hg, 0) : 0, g_empty = 0;   // DECODE-923: own group first, then help the others (a late expert must not leave a CCD idle)
        for (;;) {
            if (ng && j->nosteal && g < ng && g != hg && !j->steal_hot.load(std::memory_order_relaxed)) {
                // ENGINE-1873 P4: another group's hot list: only when that group is far behind (the guard), then open for the rest of this op
                if (mcccd::steal_hot_ok(j->gtotal[g] - j->gnext[g].v.load(std::memory_order_relaxed), j->gthreads[g])) {
                    j->steal_hot.store(true, std::memory_order_relaxed);
                } else {
                    const int nx = mcccd::list_at(true, ng, hg, ++g_empty);
                    if (nx >= 0) { g = nx; continue; }
                    g = -1;     // nothing left this thread may take
                }
            }
            std::atomic<int> & counter = ng ? j->gnext[g < 0 ? 0 : g].v : j->next;
            const int limit = ng ? (g < 0 ? 0 : j->gtotal[g]) : j->total;
            const int c0 = g < 0 ? limit : counter.fetch_add(claim_n, std::memory_order_relaxed);      // idea D09 (MOE_CACHE_POOL_CLAIM=N, default 1): N chunks per claim
            if (c0 >= limit) {
                if (ng && g >= 0) {
                    const int nx = mcccd::list_at(j->nosteal, ng, hg, ++g_empty);
                    if (nx >= 0) { g = nx; continue; }
                }
                if (fin) {
                    j->done.fetch_add(fin, std::memory_order_release);
                }
                if (stolen_local && pool) {
                    pool->ccd_stolen.fetch_add(stolen_local, std::memory_order_relaxed);
                }
#ifdef _WIN32
                wh.op = nullptr;
#endif
                if (tm) {
                    pool->busy_ns += busy; pool->flagwait_ns += fw; pool->chunks += nch_done;
                }
                return;
            }
            const int c1 = std::min(c0 + claim_n, limit);
            if (ng && g_empty >= (j->nosteal ? 2 : 1)) {
                stolen_local += (uint64_t) (c1 - c0);
            }
            int ti_idx = c0 / j->nch;
            int ch_idx = c0 % j->nch;
            for (int c = c0; c < c1; c++) {
                const exec_task_t & t = j->tasks[ng ? j->gtask[g][ti_idx] : ti_idx];
                const int64_t r0 = (int64_t) ch_idx * j->chunk;
                if (++ch_idx == j->nch) { ch_idx = 0; ti_idx++; }
                const int64_t r1 = std::min<int64_t>(r0 + j->chunk, t.rows);
                if (mcabort::stop_requested(mcabort::global())) {   // SERVER-012: cancelled request: skip the chunk (counted as done so the barrier ends); the graph returns ABORTED
                    fin++;
                    continue;
                }
    #ifndef MOE_CACHE_TEST_MUTANT_NO_EXEC_WAIT     // CI only: a build without this wait must fail the delayed-read Q2_0 gpt-oss step
                if (t.flag) {
                    const uint64_t f0 = tm && __atomic_load_n(t.flag, __ATOMIC_ACQUIRE) ? exec_now_ns() : 0;
                    // PLUGIN-1430 (audit 13): a cancelled request must not wait for a slow read of an expert it will not use: check the cancel flag now and then while spinning
                    bool cancelled = false;
                    for (unsigned spin = 0; __atomic_load_n(t.flag, __ATOMIC_ACQUIRE); spin++) {
                        cpu_relax();
                        if (!pool_park_enabled()) {          // MOE_CACHE_POOL_PARK=0: the wait before CLEANUP-1736
                            if ((spin & 0xFFFu) == 0xFFFu && mcabort::stop_requested(mcabort::global())) {
                                cancelled = true;
                                break;
                            }
                            continue;
                        }
                        if (spin < 4095) { continue; }
                        if (mcabort::stop_requested(mcabort::global())) {
                            cancelled = true;
                            break;
                        }
                        expert_completion.park(t.flag);
                    }
                    if (f0) {
                        fw += exec_now_ns() - f0;
                    }
                    if (cancelled) {            // counted as done so the barrier ends; the graph returns ABORTED, nothing computed from this chunk is used
                        fin++;
                        continue;
                    }
                }
    #endif
                const uint64_t b0 = tm ? exec_now_ns() : 0;
                const size_t nb01 = t.nb01 ? t.nb01 : j->nb01;
                ggml_vec_dot_t dotf = t.dot ? t.dot : j->dot;
                exec_multi_t mdotf = t.mdot;
                if (t_core_kind == 2 && dotf && dotf == g_iq3_eff.from) {     // ENGINE-1773: an efficiency core (fastk3::kCoreEff) uses its own IQ3_XXS pick
                    g_iq3_eff.get(dotf, mdotf);
                }
                const int ne00 = (int) j->ne00;
                const char * wr = t.w + (size_t) r0 * nb01;
                // ENGINE-1873 P5b: the prefetch of this task's rows (prefetch only: same bytes computed). Hot rows sit in this group's L3 already
                const int64_t pfd = j->l3pf == 0 ? 2 : t.home >= 0 ? 0 : 4;
                const bool pfn = j->l3pf == 2;
                (void) pfd; (void) pfn;
#ifdef _WIN32
                wh.task = &t;          // idea D16: the task is the same for every row of the chunk, so it is stored once, the row once per row
#endif
                if (t.ncol == 1) {
                    const char * col0 = t.cols[0];
                    float * dst0 = t.dsts[0];
#ifdef _WIN32
                    wh.k = 0;
#endif
                    for (int64_t r = r0; r < r1; r++, wr += nb01) {
#if defined(__x86_64__)
                        if (pfd && r + pfd < r1) { if (pfn) { _mm_prefetch(wr + pfd * nb01, _MM_HINT_NTA); } else { _mm_prefetch(wr + pfd * nb01, _MM_HINT_T0); } }
#endif
#ifdef _WIN32
                        wh.r = r;
                        wh.dst = &dst0[r];
#endif
                        dotf(ne00, &dst0[r], 0, wr, 0, col0, 0, 1);
                    }
                } else if (mdotf) {       // DECODE-818: each weight row unpacked once for all its columns (IQ3_XXS, Q2_0, Q4_K: the same bits per column as the one-column
                                          // kernel; the opt-in Q5_K / Q6_K kernels add in another order: within 1e-4 relative, not bit-identical)
                    const void * cv[EXEC_MAXCOL];
                    for (int k = 0; k < t.ncol; k++) cv[k] = t.cols[k];
#ifdef _WIN32
                    wh.k = -1;
#endif
                    for (int64_t r = r0; r < r1; r++, wr += nb01) {
#if defined(__x86_64__)
                        if (pfd && r + pfd < r1) { if (pfn) { _mm_prefetch(wr + pfd * nb01, _MM_HINT_NTA); } else { _mm_prefetch(wr + pfd * nb01, _MM_HINT_T0); } }
#endif
                        float * outs[EXEC_MAXCOL];
                        for (int k = 0; k < t.ncol; k++) outs[k] = &t.dsts[k][r];
#ifdef _WIN32
                        wh.r = r;
                        wh.dst = outs[0];
#endif
                        mdotf(ne00, t.ncol, outs, wr, cv);
                    }
                } else {
                    for (int64_t r = r0; r < r1; r++, wr += nb01) {
#if defined(__x86_64__)
                        if (pfd && r + pfd < r1) { if (pfn) { _mm_prefetch(wr + pfd * nb01, _MM_HINT_NTA); } else { _mm_prefetch(wr + pfd * nb01, _MM_HINT_T0); } }
#endif
#ifdef _WIN32
                        wh.r = r;
#endif
                        for (int k = 0; k < t.ncol; k++) {
#ifdef _WIN32
                            wh.k = k;
                            wh.dst = &t.dsts[k][r];
#endif
                            dotf(ne00, &t.dsts[k][r], 0, wr, 0, t.cols[k], 0, 1);
                        }
                    }
                }
                if (tm) {
                    busy += exec_now_ns() - b0;
                    nch_done++;
                }

                fin++;
            }
        }
    }

    void start(const std::vector<int> & cpus, int n_workers) {
        for (int i = 0; i < n_workers; i++) {
            const int cpu = i < (int) cpus.size() ? cpus[(size_t) i] : -1;
            const int home = i + 1 < (int) ccd.group.size() ? ccd.group[(size_t) i + 1] : 0;
            th.emplace_back([this, cpu, home, i] {
                mcthr::mark_own();
                // ENGINE-1773 critic F2: the core type is read only on a thread that really is on one core. ENGINE-1873: Windows CPUs past 64 are pinned
                // too (processor group = cpu / 64, SetThreadGroupAffinity in mcccd::pin_this_thread)
                const bool pinned = mcccd::pin_this_thread(cpu);
                if (cat.on && !cat.join_exec()) {      // ENGINE-1873 P8: the thread into the executor's L3 way group
                    static std::atomic<int> cat_said{0};
                    if (cat_said++ == 0) {
                        fprintf(stderr, "njae: note: an executor thread could not join its L3 way group (%s); such threads keep the rest share\n", strerror(errno));
                    }
                }
                if (cpu >= 0 && !pinned) {      // critic 4f4648fb F1: a plan whose pin the OS refused (a CPU outside this process's limit) is said, not silent
                    static std::atomic<int> said{0};
                    if (said++ == 0) {
                        fprintf(stderr, "njae: note: an executor thread could not be pinned to CPU %d (the system refused it); such threads run unpinned, "
                                        "the CCD plan in the line above is not fully applied (NJAE_CCD_SPLIT=0 turns the split off)\n", cpu);
                    }
                }
#if defined(_WIN32)
                if (pinned) {
                    SwitchToThread();     // so the thread is surely on that CPU before its type is read
                }
#endif
#if defined(MC_X86_KERNELS)
                if (pinned) {
                    t_core_kind = (int) fastk3::core_kind_now();     // ENGINE-1773: the type of this one core
                    if (t_core_kind == 2) {
                        n_ecore.fetch_add(1, std::memory_order_relaxed);
                    }
                }
#endif
                (void) pinned;
                (void) i;
#ifdef MC_POOL_FAKE_CORE_KIND     // tests only (ccd_pool_test): give worker i a core type, so the E-core skip runs on a machine without E-cores
                t_core_kind = MC_POOL_FAKE_CORE_KIND(i);
                if (t_core_kind == 2) {
                    n_ecore.fetch_add(1, std::memory_order_relaxed);
                }
#endif
                n_typed.fetch_add(1, std::memory_order_release);
                static const int spin_limit = [] {
                    const char * e = njae_getenv("MOE_CACHE_POOL_SPIN");
                    int v = e && *e ? atoi(e) : 40000;
                    return v < 1000 ? 1000 : (v > 2000000 ? 2000000 : v);
                }();
                uint32_t seen = gen.load(std::memory_order_acquire);
                n_ready.fetch_add(1, std::memory_order_release);     // after `seen`: a job published from now on is one this worker sees change
                for (;;) {
                    int spins = 0;
                    while (gen.load(std::memory_order_acquire) == seen) {
                        if (stop.load(std::memory_order_relaxed)) {
                            return;
                        }
                        ++spins;
                        if (spins < spin_limit) {
                            cpu_relax();
                        } else {
                            // idle: sleep until run() publishes the next job. This used to wake every 200 us and spin again, so an idle server kept
                            // every worker at ~85 % of a core (I30, Flash-Next: ~700 % CPU for 30+ min with no request). No wake-up is lost:
                            // `parked` is raised under the mutex before `gen` is checked again, run() raises `gen` before it reads `parked` (all
                            // sequentially consistent), and run() notifies under the mutex, so the worker sees the new job or is woken
                            std::unique_lock<std::mutex> lk(m);
                            parked.fetch_add(1);
                            parks.fetch_add(1, std::memory_order_relaxed);
                            cv.wait(lk, [&] { return stop.load() || gen.load() != seen; });
                            parked.fetch_sub(1);
                            spins = 0;
                        }
                    }
                    seen = gen.load(std::memory_order_acquire);
                    if (fast_barrier) {
                        const int s = (int) ((seen - 1u) & 1u);
                        slot_inside[s].v.fetch_add(1, std::memory_order_seq_cst);
                        if (gen.load(std::memory_order_seq_cst) == seen) {
                            work(&jobs[s], this, true, home);
                        }
                        slot_inside[s].v.fetch_sub(1, std::memory_order_release);
                    } else {
                        inside.fetch_add(1, std::memory_order_acq_rel);
                        exec_job_t * j = cur.load(std::memory_order_acquire);
                        if (j) {
                            work(j, this, true, home);
                        }
                        inside.fetch_sub(1, std::memory_order_release);
                    }
                }
            });
        }
    }

    // runs the job on the pool and the calling thread; returns when every chunk is done and no worker is inside the job any more.
    // One caller only (the backend's compute thread).
    void run(const exec_task_t * tasks, int n_tasks, int64_t rows, int64_t ne00, size_t nb01, ggml_vec_dot_t dot, int chunk, const char * name, int n_tok = 0) {
        if (n_tasks <= 0 || rows <= 0) {     // idea D17: no chunks, so no publish, no wake-up, no barrier
            return;
        }
        // idea D07 (MOE_CACHE_POOL_TINY=0 turns it off): a job of one chunk is run by the calling thread alone on a local job: no publish, no wake-up, no barrier
        static const bool tiny_inline = mcenv::env_flag("MOE_CACHE_POOL_TINY", true);
        if (tiny_inline && n_tasks == 1 && rows <= chunk) {
            exec_job_t lj;
            lj.name = name;
            lj.tasks = tasks;
            lj.nch = 1;
            lj.total = 1;
            lj.chunk = chunk;
            lj.ne00 = ne00;
            lj.nb01 = nb01;
            lj.dot = dot;
            work(&lj, nullptr, false);
            return;
        }
        if (!opt_said && (fast_barrier || hybrid_bad)) {
            opt_said = true;
            if (fast_barrier) {
                fprintf(stderr, "njae: NJAE_POOL_FAST_BARRIER=1: an executor op returns once its last chunk is written, without waiting for idle "
                                "worker threads to leave it (unset or 0 turns it off)\n");
            }
            if (hybrid_bad) {
                fprintf(stderr, "njae: NJAE_HYBRID_PHASE=%s is not a value it knows (auto, p-only or off): it stays off\n", hybrid_word.c_str());
            }
        }
        // critic-2 F2: the E-core line is printed only once every worker has read its core type (checked at each job until then), so its count is whole
        if (!hybrid_said && hybrid_mode != mcccd::HYBRID_OFF && n_typed.load(std::memory_order_acquire) >= (int) th.size()) {
            hybrid_said = true;
            const int ne = n_ecore.load(std::memory_order_relaxed);
            const bool hot_lists = l3hot_on && l3_nosteal && ccd.pin_experts && ccd.n_groups() > 0;
            fprintf(stderr, "njae: NJAE_HYBRID_PHASE=%s: %s (%d of %d executor threads are on efficiency cores%s; unset or 0 turns it off)\n",
                    hybrid_mode == mcccd::HYBRID_P_ONLY ? "p-only" : "auto",
                    hot_lists ? "skip not applied: the L3 hot set is on, and its hot lists must be run by their own group's threads"
                    : hybrid_mode == mcccd::HYBRID_P_ONLY ? "no executor op runs on efficiency-core threads"
                                                        : "single-token executor ops do not run on efficiency-core threads",
                    ne, (int) th.size(), ne == 0 && !hot_lists ? ": nothing changes here (no hybrid CPU, or the threads are not pinned)" : "");
        }
        // a worker that saw the previous generation late may only now be entering (it counts itself in `inside` before it reads `cur`):
        // wait for it to leave before this job slot is rewritten, so no worker ever reads a job while it is being filled
        if (fast_barrier) {
            while (slot_inside[which].v.load(std::memory_order_seq_cst) > 0) {
                cpu_relax();
            }
        } else {
            while (inside.load(std::memory_order_acquire) > 0) {
                cpu_relax();
            }
        }
        const int slot = which;
        exec_job_t * j = &jobs[slot];
        which ^= 1;
        j->name = name;
        if (fast_barrier) {
            slot_tasks[slot].assign(tasks, tasks + n_tasks);
            j->tasks = slot_tasks[slot].data();
        } else {
            j->tasks = tasks;
        }
        j->nch = (int) ((rows + chunk - 1) / chunk);
        j->total = n_tasks * j->nch;
        j->chunk = chunk;
        j->ne00 = ne00;
        j->nb01 = nb01;
        j->dot = dot;
        j->next.store(0, std::memory_order_relaxed);
        j->done.store(0, std::memory_order_relaxed);
        j->ngroups = ccd.n_groups();
        j->skip_ecore = false;
        if (hybrid_mode != mcccd::HYBRID_OFF) {
            int eff_tok = n_tok;
            if (eff_tok <= 0) {
                eff_tok = 1;
                for (int ti = 0; ti < n_tasks; ti++) {
                    if (tasks[ti].ncol > eff_tok) { eff_tok = tasks[ti].ncol; }
                }
            }
            j->skip_ecore = (hybrid_mode == mcccd::HYBRID_P_ONLY) || (hybrid_mode == mcccd::HYBRID_AUTO && eff_tok <= 1);
        }
        if (j->ngroups) {
            // ENGINE-1978 (Codex ded466e7 #31, disputed): a hot list is taken only by its own group's threads until that group is far behind; a worker that
            // started after a job was published waits for the NEXT job, so if every worker of a group did, its short hot list was never taken and run()
            // spun on done < total. Hot lists are used only once every worker has read the generation (n_ready); before that a job uses the shared lists.
            const bool want_hot = l3hot_on && l3_nosteal && ccd.pin_experts && 2 * j->ngroups <= mcccd::MAXG;
            const int ready = n_ready.load(std::memory_order_acquire);
            j->nosteal = want_hot && ready >= (int) th.size();
            // critic-2 a691a7ac N2: a worker that never starts would keep hot lists off for the whole run with no word; the first jobs of a run may
            // legitimately go before every worker is up, so this speaks once, after 256 such jobs
            if (want_hot && !j->nosteal && n_unready_jobs.fetch_add(1, std::memory_order_relaxed) + 1 == 256) {
                fprintf(stderr, "njae: note: hot expert lists stay off: %d of %zu executor threads have not started after 256 jobs, so jobs use the shared "
                                "lists (slower, the answer is the same). Please report this line (shown once)\n", (int) th.size() - ready, th.size());
            }
            j->l3pf = l3hot_on ? l3_pf : 0;
            j->steal_hot.store(false, std::memory_order_relaxed);
            if (j->nosteal) {      // ENGINE-1873 P4: hot lists (own threads) and shared lists per group
                mcccd::pin_tasks_hotcold(n_tasks, j->ngroups, [tasks](int i) { return (const void *) tasks[i].w; }, [tasks](int i) { return tasks[i].home; }, gtasks[slot]);
                for (int g = 0; g < j->ngroups; g++) { j->gthreads[g] = ccd.threads[(size_t) g]; }
            } else if (ccd.pin_experts) {
                if (l3hot_on) {      // ENGINE-1873 P3b: hot experts on the group the hot set gave them (off: the same call as before)
                    mcccd::pin_tasks_home(n_tasks, j->ngroups, [tasks](int i) { return (const void *) tasks[i].w; }, [tasks](int i) { return tasks[i].home; }, gtasks[slot]);
                } else {
                    mcccd::pin_tasks(n_tasks, j->ngroups, [tasks](int i) { return (const void *) tasks[i].w; }, gtasks[slot]);
                }
            } else {
                gweight.resize((size_t) n_tasks);
                for (int i = 0; i < n_tasks; i++) {
                    gweight[(size_t) i] = tasks[i].ncol;
                }
                mcccd::split_tasks(gweight.data(), n_tasks, ccd.threads, gtasks[slot]);
            }
            for (int g = 0; g < (j->nosteal ? 2 : 1) * j->ngroups; g++) {
                j->gtask[g] = gtasks[slot][g].data();
                j->gtotal[g] = (int) gtasks[slot][g].size() * j->nch;
                j->gnext[g].v.store(0, std::memory_order_relaxed);
            }
        }
        j->t_pub_ns = times ? exec_now_ns() : 0;
        cur.store(j, std::memory_order_release);
        gen.fetch_add(1);              // sequentially consistent, as the parked count: see the worker's idle wait
        if (parked.load() > 0) {
            std::lock_guard<std::mutex> lk(m);
            cv.notify_all();
        }
        const uint64_t w0 = times ? exec_now_ns() : 0;
        if (times) {
            n_runs.fetch_add(1, std::memory_order_relaxed);     // idea D14: no atomic read-modify-write when timing is off
        }
        work(j, this, false, ccd.n_groups() ? ccd.group[0] : 0);
        const uint64_t w1 = times ? exec_now_ns() : 0;
        if (fast_barrier) {
            while (j->done.load(std::memory_order_acquire) < j->total) {
                cpu_relax();
            }
        } else {
            while (j->done.load(std::memory_order_acquire) < j->total || inside.load(std::memory_order_acquire) > 0) {
                cpu_relax();
            }
        }
        if (times) {
            t_disp_ns += w0 - j->t_pub_ns;     // publish + wake-up call
            t_main_ns += w1 - w0;              // the calling thread's share of the chunks
            t_tail_ns += exec_now_ns() - w1;   // the calling thread waiting for the others to finish (barrier)
        }
    }

    ~exec_pool_t() {
        {
            std::lock_guard<std::mutex> lk(m);   // a worker between its check and its wait cannot miss this
            stop = true;
        }
        cv.notify_all();
        for (auto & t : th) {
            mcthr::join_safe(t);
        }
    }
};

// true when the server was started with --no-repack / -nr (or LLAMA_ARG_REPACK=0): stock then runs the plain CPU kernels, so the plugin must not repack either
// (repacked kernels add up in another order and the tokens would no longer match stock)

}  // namespace
