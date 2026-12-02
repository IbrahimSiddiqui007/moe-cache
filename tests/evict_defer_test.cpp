// DECODE-123: deferred release in evict() (MOE_CACHE_DEFER_EVICT=1). No model, no GPU: the plugin is included whole and a state_t is driven with
// hand-made tensors over page-aligned anonymous memory, through the real lock (mu), the real condition variables and real reader threads.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/evict_defer_test.cpp -o /tmp/evict_defer_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/evict_defer_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>
#include <random>
#include <sys/mman.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }

static const size_t PG = 4096;
static const size_t NB2 = 4 * PG;                    // bytes per expert: page aligned, so the whole expert is its own release range
static const int NEXP = 32;

static ggml_tensor make_tensor(const char * name, int n_exp, char * data) {
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    snprintf(t.name, sizeof(t.name), "%s", name);
    t.ne[0] = 64; t.ne[1] = 64; t.ne[2] = n_exp; t.ne[3] = 1;
    t.nb[0] = 1; t.nb[1] = 128; t.nb[2] = NB2; t.nb[3] = NB2 * (size_t) n_exp;
    t.data = data;
    return t;
}

// the expert's bytes carry a tag; a dropped private page reads back as zeros
static void fill(char * p, unsigned char tag) { memset(p, tag, NB2); }
static bool holds(const char * p, unsigned char tag) {
    for (size_t i = 0; i < NB2; i += 512) { if ((unsigned char) p[i] != tag) return false; }
    return (unsigned char) p[NB2 - 1] == tag;
}

// what prepare_group does for a miss, minus the read: cancel or wait for a pending release, then count the expert resident again
static void load(state_t & s, int node, char * p, unsigned char tag) {
    std::unique_lock<std::mutex> lk(s.mu);
    s.reclaim_release(node, lk);
    fill(p, tag);                                    // the "read" (under mu here; the real read runs on a reader, after this point)
    s.nodes[(size_t) node].resident = true;
    s.resident_bytes += NB2;
    if (s.tensors[0]->view) { s.view_bytes += NB2; }
    s.push_mru(node);
}
static void evict(state_t & s, int node) {
    std::lock_guard<std::mutex> lk(s.mu);
    s.evict(node);
}

int main() {
    const std::string path = std::string("/tmp/evict_defer_model.") + std::to_string((long) getpid()) + ".bin";
    { std::vector<char> file(NB2 * NEXP, 1); FILE * f = fopen(path.c_str(), "wb"); if (!f) return 2; fwrite(file.data(), 1, file.size(), f); fclose(f); }
    char * buf = (char *) mmap(nullptr, NB2 * NEXP, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) return 2;
    memset(buf, 1, NB2 * NEXP);                      // registration checks the bytes against the file

    auto * sp = new state_t();
    state_t & s = *sp;
    s.win_view = false;
    s.shard_paths = { path };
    s.fds_buf.resize(1);
    s.limit_bytes = (size_t) 64 << 30;
    ggml_tensor t0 = make_tensor("blk.0.ffn_up_exps.weight", NEXP, buf);
    s.file_tensors["blk.0.ffn_up_exps.weight"] = { 0, NB2 * NEXP };
    s.file_shard["blk.0.ffn_up_exps.weight"] = 0;
    CHECK(s.register_tensor(&t0, t0.data) == 0);
    const int n0 = s.tensors[0]->node0;
    char * e0 = buf, * e1 = buf + NB2;

    // 0. off (our default): evict gives the pages back at once, nothing is queued
    load(s, n0, e0, 0x11);
    evict(s, n0);
    CHECK(s.relq.empty() && s.nodes[(size_t) n0].rel == mcdefer::REL_NONE && holds(e0, 0));
    CHECK(s.defer_st.deferred == 0);

    s.defer_evict = true;
    s.defer_live = true;                             // the test drains by hand (no reader threads yet)

    // 1. on: evict queues the release; the pages still hold the bytes until a reader drops them; the budget sees the eviction at once
    load(s, n0, e0, 0x22);
    const size_t res = s.resident_bytes;
    evict(s, n0);
    CHECK(s.nodes[(size_t) n0].rel == mcdefer::REL_QUEUED && s.relq.size() == 1 && s.relq_n == 1 && s.relq_bytes == NB2);
    CHECK(s.resident_bytes == res - NB2 && !s.nodes[(size_t) n0].resident);
    CHECK(holds(e0, 0x22));
    CHECK(s.drain_releases() == 1);
    CHECK(holds(e0, 0) && s.nodes[(size_t) n0].rel == mcdefer::REL_NONE && s.relq_bytes == 0 && s.relq_n == 0 && s.defer_st.done == 1);

    // 2. review fix 9: evict, defer, reload before the drain: the release is cancelled and the drop skipped (the reloaded bytes survive)
    load(s, n0, e0, 0x33);
    evict(s, n0);
    load(s, n0, e0, 0x44);
    CHECK(s.defer_st.cancelled == 1 && s.nodes[(size_t) n0].rel == mcdefer::REL_NONE && s.relq_bytes == 0);
    CHECK(s.drain_releases() == 0);
    CHECK(holds(e0, 0x44));
    // ... and evicted again before the drain: two entries for one node, one drop
    evict(s, n0);
    load(s, n0, e0, 0x45);
    evict(s, n0);
    CHECK(s.relq.size() == 2 && s.relq_bytes == NB2);
    CHECK(s.drain_releases() == 1 && holds(e0, 0) && s.relq_bytes == 0);

    // 3. a reload while a reader runs the drop waits for it (real mu + load_cv): never writes under a running madvise
    load(s, n0, e0, 0x55);
    evict(s, n0);
    {
        std::lock_guard<std::mutex> lk(s.mu);        // what drain_releases' claim does
        s.relq.clear(); s.relq_n = 0; s.relq_bytes = 0;
        s.nodes[(size_t) n0].rel = mcdefer::REL_DROPPING;
    }
    std::atomic<bool> loaded{false};
    std::thread th([&] { load(s, n0, e0, 0x66); loaded = true; });
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    CHECK(!loaded);
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.nodes[(size_t) n0].rel = mcdefer::REL_NONE;
    }
    s.load_cv.notify_all();
    th.join();
    CHECK(loaded && holds(e0, 0x66) && s.defer_st.waits == 1);

    // 4. byte cap: the queue holds at most defer_cap bytes; past it the release runs inline
    s.defer_cap = NB2;
    load(s, n0 + 1, e1, 0x77);
    evict(s, n0);                                    // queued (fills the cap)
    evict(s, n0 + 1);                                // inline
    CHECK(s.defer_st.inline_full == 1 && holds(e1, 0) && holds(e0, 0x66));
    CHECK(s.drain_releases() == 1 && holds(e0, 0));
    s.defer_cap = (size_t) 256 << 20;

    // 5. not deferred where the caller needs the memory now (commit_for), nor with the readers gone
    load(s, n0, e0, 0x78);
    { std::lock_guard<std::mutex> lk(s.mu); s.evict(n0, false); }
    CHECK(holds(e0, 0) && s.relq.empty());
    s.defer_live = false;
    load(s, n0, e0, 0x79);
    evict(s, n0);
    CHECK(holds(e0, 0) && s.relq.empty());
    s.defer_live = true;

    // 6. file-view experts: view_bytes keeps counting the pages until the reader drops them (or a reload cancels the drop)
    s.tensors[0]->view = true;
    load(s, n0, e0, 0x7a);
    const size_t vb = s.view_bytes;
    evict(s, n0);
    CHECK(s.view_bytes == vb);
    CHECK(s.drain_releases() == 1 && s.view_bytes == vb - NB2);
    load(s, n0, e0, 0x7b);
    evict(s, n0);
    load(s, n0, e0, 0x7c);                           // cancel: -NB2, reload: +NB2
    CHECK(s.view_bytes == vb && holds(e0, 0x7c));
    evict(s, n0);
    CHECK(s.drain_releases() == 1 && s.view_bytes == vb - NB2);
    s.tensors[0]->view = false;

    // 7. race test with real reader threads: one thread loads and evicts experts at random while two readers drain; a loaded expert must
    // always still hold its bytes (a late drop of a reloaded expert reads back as zeros), and nothing is left queued at the end
    {
        std::lock_guard<std::mutex> lk(s.rq_mu);
        s.rq_stop = false;
    }
    for (int i = 0; i < 2; i++) { s.readers.emplace_back([&s] { s.reader_main(); }); }
    std::mt19937 g(123);
    std::vector<int> tag(NEXP, -1);
    int bad = 0;
    for (int it = 0; it < 20000; it++) {
        const int e = (int) (g() % NEXP);
        char * p = buf + (size_t) e * NB2;
        if (tag[(size_t) e] < 0) {
            const unsigned char t = (unsigned char) (1 + it % 250);
            load(s, n0 + e, p, t);
            tag[(size_t) e] = t;
        } else {
            if (!holds(p, (unsigned char) tag[(size_t) e])) { bad++; }
            evict(s, n0 + e);
            tag[(size_t) e] = -1;
        }
        if ((it & 255) == 0) { std::this_thread::yield(); }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    for (int e = 0; e < NEXP; e++) {
        if (tag[(size_t) e] >= 0 && !holds(buf + (size_t) e * NB2, (unsigned char) tag[(size_t) e])) { bad++; }
    }
    CHECK(bad == 0);
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.defer_live = false;
    }
    {
        std::lock_guard<std::mutex> lk(s.rq_mu);
        s.rq_stop = true;
    }
    s.rq_cv.notify_all();
    for (auto & t : s.readers) { t.join(); }
    s.readers.clear();
    s.drain_releases(true);
    CHECK(s.relq.empty() && s.relq_bytes == 0);
    for (int e = 0; e < NEXP; e++) {
        CHECK(s.nodes[(size_t) (n0 + e)].rel == mcdefer::REL_NONE);
        if (tag[(size_t) e] < 0) { CHECK(holds(buf + (size_t) e * NB2, 0)); }      // every evicted expert's pages were given back
    }
    printf("race: %llu deferred, %llu cancelled by a reload, %llu run by readers, %llu waits\n", (unsigned long long) s.defer_st.deferred.load(),
           (unsigned long long) s.defer_st.cancelled.load(), (unsigned long long) s.defer_st.done.load(), (unsigned long long) s.defer_st.waits.load());

    // 8. the decision rule
    CHECK(mcdefer::may_defer(true, true, false, false, true, 0, PG, PG));
    CHECK(!mcdefer::may_defer(false, true, false, false, true, 0, PG, PG));      // off
    CHECK(!mcdefer::may_defer(true, false, false, false, true, 0, PG, PG));      // no readers
    CHECK(!mcdefer::may_defer(true, true, true, false, true, 0, PG, PG));        // guard mode
    CHECK(!mcdefer::may_defer(true, true, false, true, true, 0, PG, PG));        // Windows private memory
    CHECK(!mcdefer::may_defer(true, true, false, false, false, 0, PG, PG));      // caller needs it now
    CHECK(!mcdefer::may_defer(true, true, false, false, true, 1, PG, PG));       // over the cap
    CHECK(!mcdefer::may_defer(true, true, false, false, true, 0, 0, PG));        // nothing to give back

    if (fails) { fprintf(stderr, "%d checks failed\n", fails); remove(path.c_str()); return 1; }
    printf("evict-defer checks passed\n");
    fflush(stdout);
    remove(path.c_str());
    _exit(0);                                       // skip the state's destructor (threads, files): the checks are done
}
