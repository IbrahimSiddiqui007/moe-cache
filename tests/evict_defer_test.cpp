// DECODE-123: deferred release in evict() (MOE_CACHE_DEFER_EVICT=1). No model, no GPU: the plugin is included whole and a state_t is driven with
// hand-made tensors over a small temp file, through the REAL load sites (prepare_group sync and async with its sibling batch, preload, the idle
// rebalance round), the real lock (mu), real reader threads and real reads from the file.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/evict_defer_test.cpp -o /tmp/evict_defer_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/evict_defer_test
// Private memory (MOE_CACHE_WIN_VIEW=0 style): a drop that runs after a reload reads back as zeros, so the byte checks catch a missing cancel.
// File-view memory (the default on the PC): a late drop only costs a refault, so there the checks are the accounting (view_bytes) invariants.
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>
#include <random>
#include <sys/mman.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }
// TRAPS-C: the plugin now runs its ggml ABI check in pass-through mode too; this stub makes the check stop at its first op name (the state
// then says "plugin disabled", which only dev_supports_op reads) instead of calling the unlinked ggml_op_name
extern "C" const char * ggml_op_name(enum ggml_op) { return "test"; }

static const size_t PG = 4096;
static const size_t NB2 = 4 * PG;                    // bytes per expert: page aligned, so the whole expert is its own release range
static const int NEXP = 16;
static const int NT = 4;                             // tensors: blk.0 up/gate, blk.1 up/gate
static std::vector<char> g_file;

static ggml_tensor make_tensor(const char * name, char * data) {
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    snprintf(t.name, sizeof(t.name), "%s", name);
    t.ne[0] = 64; t.ne[1] = 64; t.ne[2] = NEXP; t.ne[3] = 1;
    t.nb[0] = 1; t.nb[1] = 128; t.nb[2] = NB2; t.nb[3] = NB2 * (size_t) NEXP;
    t.data = data;
    return t;
}

// under mu: every resident expert that is not still loading holds its file bytes (private memory only); the byte counters match the nodes
static int audit(state_t & s, bool bytes) {
    int bad = 0;
    size_t res = 0, view = 0, queued_view = 0;
    for (const auto & tp : s.tensors) {
        const tinfo_t & ti = *tp;
        for (int64_t e = 0; e < ti.n_expert; e++) {
            const node_t & n = s.nodes[(size_t) (ti.node0 + e)];
            const uint8_t rel = __atomic_load_n(&n.rel, __ATOMIC_ACQUIRE);
            if (n.resident) {
                res += ti.nb2;
                if (ti.view) { view += ti.nb2; }
                if (rel != mcdefer::REL_NONE) { bad++; }          // a resident expert never has a release pending or running
                if (bytes && !__atomic_load_n(&n.loading, __ATOMIC_ACQUIRE) &&
                    memcmp(ti.data + (size_t) e * ti.nb2, g_file.data() + ti.file_off + (size_t) e * ti.nb2, ti.nb2) != 0) {
                    bad++;
                }
            } else if (rel == mcdefer::REL_QUEUED && ti.view) {
                queued_view += ti.nb2;
            }
        }
    }
    if (res != s.resident_bytes) { bad++; }
    if (view + queued_view != s.view_bytes) { bad++; }            // a queued view expert stays counted until a reader drops it
    return bad;
}

static void wait_loaded(state_t & s) {
    for (;;) {
        bool any = false;
        { std::lock_guard<std::mutex> lk(s.mu); for (size_t i = 0; i < s.nodes.size(); i++) { any = any || __atomic_load_n(&s.nodes[i].loading, __ATOMIC_ACQUIRE); } }
        if (!any) return;
        std::this_thread::yield();
    }
}
static void drain_all(state_t & s) { while (s.drain_one_release()) {} }
static std::vector<int> picks(std::mt19937 & g, int k) { std::vector<int> c(NEXP, 0); for (int i = 0; i < k; i++) c[(size_t) (g() % NEXP)] = 1; return c; }
static uint8_t rel_of(state_t & s, int nd) { return __atomic_load_n(&s.nodes[(size_t) nd].rel, __ATOMIC_ACQUIRE); }

static void run(bool view) {
    const std::string path = std::string("/tmp/evict_defer_model.") + std::to_string((long) getpid()) + (view ? ".v" : ".p") + ".bin";
    { FILE * f = fopen(path.c_str(), "wb"); if (!f) { fails++; return; } fwrite(g_file.data(), 1, g_file.size(), f); fclose(f); }
    // private: anonymous memory (a dropped page reads back as zeros); view: a private mapping of the model file (a dropped page refaults from it)
    char * buf = view ? (char *) mmap(nullptr, g_file.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE, open(path.c_str(), O_RDONLY), 0)
                      : (char *) mmap(nullptr, g_file.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { fails++; return; }
    if (!view) { memcpy(buf, g_file.data(), g_file.size()); }     // registration checks the bytes against the file

    auto * sp = new state_t();
    state_t & s = *sp;
    s.win_view = false;
    s.shard_paths = { path };
    s.fds_buf.resize(1);
    s.fds.push_back(plat::file_open(path.c_str(), false));     // buffered reads (tmpfs refuses O_DIRECT)
    s.direct_broken = std::vector<std::atomic<bool>>(1);
    s.direct_broken[0] = true;
    s.limit_bytes = (size_t) 64 << 30;
    s.cache_on = true;
    static const char * names[NT] = { "blk.0.ffn_up_exps.weight", "blk.0.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_gate_exps.weight" };
    std::vector<ggml_tensor> ts;
    for (int t = 0; t < NT; t++) {
        s.file_tensors[names[t]] = { NB2 * NEXP * (size_t) t, NB2 * NEXP };
        s.file_shard[names[t]] = 0;
        ts.push_back(make_tensor(names[t], buf + NB2 * NEXP * (size_t) t));
    }
    const int f0 = fails;
    for (int t = 0; t < NT; t++) { CHECK(s.register_tensor(&ts[(size_t) t], ts[(size_t) t].data) == t); }
    if (fails != f0) { return; }
    for (int t = 0; t < NT; t++) { s.tensors[(size_t) t]->view = view; }
    s.auto_mode = false;
    s.defer_evict = true;
    s.defer_live = true;
    s.budget = NB2 * 12;                                 // 12 of 64 experts: nearly every pick evicts
    const int up0 = 0, up1 = 2;
    auto node = [&](int t, int e) { return s.tensors[(size_t) t]->node0 + e; };
    auto ebytes = [&](int t, int e) { return buf + NB2 * NEXP * (size_t) t + (size_t) e * NB2; };

    // 1. the real miss path (sync), with its sibling batch: an expert evicted (release queued, not yet dropped) and picked again is reloaded with
    // the drop cancelled; after the drain its bytes are intact
    {
        std::vector<int> c(NEXP, 0); c[1] = 1;
        s.prepare_group({ up0 }, c);                     // loads up0[1] and, as sibling, gate0[1]
        std::vector<int> d(NEXP, 0); for (int e = 4; e < 10; e++) d[(size_t) e] = 1;
        s.prepare_group({ up1 }, d);                     // 12 experts: evicts the two from the first call -> queued
        CHECK(rel_of(s, node(up0, 1)) == mcdefer::REL_QUEUED);
        CHECK(rel_of(s, node(1, 1)) == mcdefer::REL_QUEUED);
        const uint64_t c0 = s.defer_st.cancelled;
        s.prepare_group({ up0 }, c);                     // counted miss (up0[1]) + sibling load (gate0[1]): both cancel
        CHECK(s.defer_st.cancelled == c0 + 2);
        drain_all(s);
        std::lock_guard<std::mutex> lk(s.mu);
        CHECK(audit(s, !view) == 0);
        if (!view) { CHECK(memcmp(ebytes(up0, 1), g_file.data() + NB2 * 1, NB2) == 0); }
    }

    // 2. preload (the warm start) reloading experts whose release is queued
    {
        std::vector<int> d(NEXP, 0); for (int e = 10; e < 16; e++) d[(size_t) e] = 1;
        s.prepare_group({ up1 }, d);                     // evicts more -> queued releases
        size_t queued = 0;
        { std::lock_guard<std::mutex> lk(s.mu); for (size_t i = 0; i < s.nodes.size(); i++) queued += rel_of(s, (int) i) == mcdefer::REL_QUEUED; }
        CHECK(queued > 0);
        const uint64_t c0 = s.defer_st.cancelled;
        s.budget = NB2 * NEXP * NT * 2;                  // everything fits: preload loads every expert
        s.preload_done = false;
        s.preload_on = false;
        s.preload();
        CHECK(s.defer_st.cancelled >= c0 + queued);
        drain_all(s);
        std::lock_guard<std::mutex> lk(s.mu);
        CHECK(audit(s, !view) == 0);
        CHECK(s.resident_bytes == NB2 * NEXP * NT);
        s.budget = NB2 * 12;
    }

    // 3. the idle rebalance round reloading an expert whose release is queued
    {
        std::unique_lock<std::mutex> lk(s.mu);
        while (s.resident_bytes > s.budget) { const int v = s.pick_victim(); if (v < 0) break; s.evict(v); }
        s.rb_on = true;
        s.set_policy(false, 4, 128.0);
        int x = -1;
        for (int e = 0; e < NEXP && x < 0; e++) { if (rel_of(s, node(up0, e)) == mcdefer::REL_QUEUED && rel_of(s, node(1, e)) == mcdefer::REL_QUEUED) x = e; }
        CHECK(x >= 0);
        if (x >= 0) {
            for (int t : { 0, 1 }) { node_t & n = s.nodes[(size_t) node(t, x)]; n.crf = 100.0f; n.crf_tok = s.tok; }
            s.budget = s.resident_bytes + 2 * NB2;       // room for exactly this unit (up + gate)
            const uint64_t c0 = s.defer_st.cancelled;
            s.rb_min_score = 0.0;
            s.rb_round(lk);
            CHECK(s.nodes[(size_t) node(up0, x)].resident && s.defer_st.cancelled >= c0 + 2);
            lk.unlock();
            wait_loaded(s);
            drain_all(s);
            lk.lock();
            CHECK(audit(s, !view) == 0);
            if (!view) { CHECK(memcmp(ebytes(up0, x), g_file.data() + (size_t) x * NB2, NB2) == 0); }
            for (int t : { 0, 1 }) { s.nodes[(size_t) node(t, x)].crf = 0.0f; }
        }
        s.rb_on = false;
        s.budget = NB2 * 12;
        while (s.resident_bytes > s.budget) { const int v = s.pick_victim(); if (v < 0) break; s.evict(v); }
    }

    // 4. a reload of an expert whose release a reader is running waits (spinning, mu held, so its checks stay valid) and never double-loads
    {
        int x = -1;
        { std::vector<int> c(NEXP, 0); c[5] = 1; s.prepare_group({ up1 }, c); }      // make sure up1[5] is resident
        { std::lock_guard<std::mutex> lk(s.mu);
          s.evict(node(up1, 5));                       // its release is queued
          for (int e = 0; e < NEXP && x < 0; e++) { if (rel_of(s, node(up1, e)) == mcdefer::REL_QUEUED) x = e; }
          if (x >= 0) {     // what drain_one_release's claim does for this one entry
              for (auto it = s.relq.begin(); it != s.relq.end(); ++it) { if (it->node == node(up1, x)) { s.relq_bytes -= it->len; s.relq.erase(it); s.relq_n--; break; } }
              __atomic_store_n(&s.nodes[(size_t) node(up1, x)].rel, mcdefer::REL_DROPPING, __ATOMIC_RELAXED);
              if (view) { s.view_bytes -= NB2; }
          } }
        CHECK(x >= 0);
        if (x >= 0) {
            const uint64_t w0 = s.defer_st.waits;
            const size_t res0 = s.resident_bytes;
            std::atomic<bool> done{false};
            std::thread th([&] { std::vector<int> c(NEXP, 0); c[(size_t) x] = 1; s.prepare_group({ up1 }, c); done = true; });
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            CHECK(!done);
            madvise(ebytes(up1, x), NB2, MADV_DONTNEED);     // the reader's system call
            __atomic_store_n(&s.nodes[(size_t) node(up1, x)].rel, mcdefer::REL_NONE, __ATOMIC_RELEASE);
            th.join();
            CHECK(done && s.defer_st.waits == w0 + 1);
            drain_all(s);
            std::lock_guard<std::mutex> lk(s.mu);
            CHECK(audit(s, !view) == 0);
            CHECK(s.resident_bytes <= std::max(res0 + 2 * NB2, s.budget));
        }
    }

    // 5. race: two mutating threads (layer 0 through the async executor path, layer 1 through the sync path; both evict each other's experts),
    // two real reader threads that read and drain, and an auditor under mu throughout; audited again at the end
    {
        std::lock_guard<std::mutex> lk(s.rq_mu);
        s.rq_stop = false;
    }
    for (int i = 0; i < 2; i++) { s.readers.emplace_back([&s] { s.reader_main(); }); }
    if (view) {
        // Adjacent mapped misses in one scan share a read, but every slice must wake up.
        s.views = {buf};
        s.view_sizes = {g_file.size()};
        s.cur_scan = true;
        s.begin_graph();
        auto merged = s.coalesced.load();
        std::vector<int> scan(NEXP, 1);
        s.budget = g_file.size();
        s.prepare_group({ up0 }, scan, true);
        wait_loaded(s);
        CHECK(s.coalesced.load() > merged);
        CHECK(s.pending_bytes == 0);
        for (int e = 0; e < NEXP; ++e) {
            CHECK(s.nodes[node(up0, e)].resident);
            CHECK(memcmp(ebytes(up0, e), g_file.data() + (size_t) e * NB2, NB2) == 0);
        }
        s.cur_scan = false;
        s.budget = NB2 * 12;
        s.begin_graph();
    }
    // 7. ENGINE-2062 critic F1: prepare_group with the decode path's touched list (the agy merge: only the listed experts are visited) loads exactly the
    // picked experts, and a list entry that is out of range or not picked is skipped, never read
    {
        std::vector<int> c(NEXP, 0);
        const int32_t tl[3] = { 2, 9, 14 };
        for (int32_t e : tl) { c[(size_t) e] = 1; }
        s.prepare_group({ up1 }, c, false, tl, 3);
        for (int32_t e : tl) { CHECK(s.nodes[node(up1, e)].resident); }
        { std::lock_guard<std::mutex> lk(s.mu); CHECK(audit(s, !view) == 0); }
        std::vector<int> c2(NEXP, 0); c2[5] = 1;
        const int32_t junk[4] = { -1, 5, 6, NEXP + 3 };       // 6 is listed but not picked
        const bool was6 = s.nodes[node(up1, 6)].resident;
        s.prepare_group({ up1 }, c2, false, junk, 4);
        CHECK(s.nodes[node(up1, 5)].resident);
        CHECK(s.nodes[node(up1, 6)].resident == was6);
        { std::lock_guard<std::mutex> lk(s.mu); CHECK(audit(s, !view) == 0); }
        std::vector<int32_t> many(70); std::vector<int> c3(NEXP, 0); c3[11] = 1;      // over 64 listed: the full scan of cnt, the same result
        for (size_t i = 0; i < many.size(); i++) { many[i] = (int32_t) (i % NEXP); }
        s.prepare_group({ up1 }, c3, false, many.data(), (int) many.size());
        CHECK(s.nodes[node(up1, 11)].resident);
        { std::lock_guard<std::mutex> lk(s.mu); CHECK(audit(s, !view) == 0); }
    }
    // 8. ENGINE-2062 critic F1: run_parallel(fn, cap) runs fn on exactly min(cap, helpers) helpers plus the caller, every time (to_claim), and a
    // helper never runs a round twice or carries over a claim into the next round
    {
        for (int i = 0; i < 3; i++) { s.workers.emplace_back([&s, i] { s.worker_main(i + 1); }); }
        for (int round = 0; round < 200; round++) {
            const int cap = round % 6 - 1;                    // -1 (all), 0 .. 4
            const int want = 1 + (cap < 0 || cap > 3 ? 3 : cap);
            std::atomic<int> calls{0};
            std::mutex m;
            std::vector<int> ids;
            s.run_parallel([&](int id) { calls++; std::lock_guard<std::mutex> lk(m); ids.push_back(id); }, cap);
            std::sort(ids.begin(), ids.end());
            CHECK(calls.load() == want);
            CHECK(std::adjacent_find(ids.begin(), ids.end()) == ids.end());
        }
        { std::lock_guard<std::mutex> lk(s.wmu); s.stop = true; }
        s.wcv.notify_all();
        for (auto & t : s.workers) { t.join(); }
        s.workers.clear();
        { std::lock_guard<std::mutex> lk(s.wmu); s.stop = false; }
    }
    std::atomic<int> bad{0};
    std::atomic<bool> stop{false};
    std::thread ta([&] { std::mt19937 ga(view ? 11 : 1); for (int it = 0; it < 3000; it++) { s.prepare_group({ up0 }, picks(ga, 3), true); wait_loaded(s); } });
    std::thread tb([&] { std::mt19937 gb(view ? 12 : 2); for (int it = 0; it < 3000; it++) { s.prepare_group({ up1 }, picks(gb, 3), false); } });
    std::thread tc([&] { while (!stop) { { std::lock_guard<std::mutex> lk(s.mu); bad += audit(s, !view); } std::this_thread::sleep_for(std::chrono::microseconds(200)); } });
    ta.join(); tb.join();
    stop = true; tc.join();
    wait_loaded(s);
    for (int i = 0; i < 2000 && s.relq_n.load() > 0; i++) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    { std::lock_guard<std::mutex> lk(s.mu); bad += audit(s, !view); }
    CHECK(bad == 0);
    CHECK(s.relq_n.load() == 0);
    // teardown in stop_threads' order: no more queueing, join the readers, discard what is left without system calls
    { std::lock_guard<std::mutex> lk(s.mu); s.defer_live = false; }
    { std::lock_guard<std::mutex> lk(s.rq_mu); s.rq_stop = true; }
    s.rq_cv.notify_all();
    for (auto & t : s.readers) { t.join(); }
    s.readers.clear();
    s.discard_releases();
    { std::lock_guard<std::mutex> lk(s.mu); CHECK(audit(s, !view) == 0); CHECK(s.relq.empty() && s.relq_bytes == 0); }
    // 6. model unload (forget_range) with a release still queued: the release is cancelled, so no reader can drop pages of a freed buffer later
    {
        { std::lock_guard<std::mutex> lk(s.mu); s.defer_live = true; }
        { std::vector<int> c(NEXP, 0); c[7] = 1; s.prepare_group({ up1 }, c); }
        { std::lock_guard<std::mutex> lk(s.mu); s.evict(node(up1, 7)); }
        CHECK(rel_of(s, node(up1, 7)) == mcdefer::REL_QUEUED);
        for (int t = 0; t < NT; t++) { s.tensors[(size_t) t]->buf_addr = s.tensors[(size_t) t]->data; }
        s.forget_range(buf + NB2 * NEXP * (size_t) up1, NB2 * NEXP);
        CHECK(rel_of(s, node(up1, 7)) == mcdefer::REL_NONE);
        drain_all(s);
        CHECK(rel_of(s, node(up1, 7)) == mcdefer::REL_NONE);
    }
    printf("%s: %llu deferred, %llu cancelled by a reload, %llu run by readers, %llu waits (%.3f ms), %llu inline (queue full), audit errors %d\n",
           view ? "view" : "private", (unsigned long long) s.defer_st.deferred.load(), (unsigned long long) s.defer_st.cancelled.load(),
           (unsigned long long) s.defer_st.done.load(), (unsigned long long) s.defer_st.waits.load(), s.defer_st.ns_wait.load() / 1e6,
           (unsigned long long) s.defer_st.inline_full.load(), bad.load());
    CHECK(s.defer_st.done > 0 && s.defer_st.cancelled > 0);
    remove(path.c_str());
}

int main() {
    g_file.resize(NB2 * NEXP * NT);
    for (size_t i = 0; i < g_file.size(); i++) { g_file[i] = (char) (1 + (i / 64 * 7 + i / NB2 * 13) % 250); }     // never 0: a dropped private page shows

    // the decision rule
    CHECK(mcdefer::may_defer(true, true, false, false, true, 0, PG, PG));
    CHECK(!mcdefer::may_defer(false, true, false, false, true, 0, PG, PG));      // off (our default)
    CHECK(!mcdefer::may_defer(true, false, false, false, true, 0, PG, PG));      // no readers
    CHECK(!mcdefer::may_defer(true, true, true, false, true, 0, PG, PG));        // guard mode
    CHECK(!mcdefer::may_defer(true, true, false, true, true, 0, PG, PG));        // Windows private memory
    CHECK(!mcdefer::may_defer(true, true, false, false, false, 0, PG, PG));      // caller needs it now (commit_for)
    CHECK(!mcdefer::may_defer(true, true, false, false, true, 1, PG, PG));       // over the byte cap
    CHECK(!mcdefer::may_defer(true, true, false, false, true, 0, 0, PG));        // nothing to give back

    run(false);
    run(true);

    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    printf("evict-defer checks passed\n");
    fflush(stdout);
    _exit(0);                                       // skip the states' destructors (threads, files): the checks are done
}
