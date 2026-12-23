// PACKAGING-011: on a real state_t (no model, no GPU, no ggml calls): tune() and the pre-lock refresh read /proc at most once per 250 ms however often
// they run, and between two samples the cache's own loads and drops move the figure at once.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/tune_probe_state_test.cpp -o /tmp/tune_probe_state_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/tune_probe_state_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }
extern "C" const char * ggml_op_name(enum ggml_op) { return "test"; }

int main() {
    auto * sp = new state_t();
    state_t & s = *sp;
    s.auto_mode = true;
    s.limit_bytes = (size_t) 64 << 30;
    s.budget = (size_t) 1 << 30;
    // 1. 20 000 tune() calls and pre-lock refreshes in a tight loop (a few ms): one or two samples, not 20 000 file reads
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20000; i++) {
        s.probe_refresh();
        std::lock_guard<std::mutex> lk(s.mu);
        s.tune();
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t reads = s.mem_probe.reads.load();
    CHECK(reads >= 1 && reads <= 1 + (uint64_t) (ms / 250.0) + 1);
    CHECK(s.mem_probe.rss.load() > 0);
    // 2. between samples: 1 GiB loaded by the cache counts at once, a drop too
    {
        std::lock_guard<std::mutex> lk(s.mu);
        const size_t r0 = s.probe_rss();
        s.resident_bytes += (size_t) 1 << 30;
        CHECK(s.probe_rss() == r0 + ((size_t) 1 << 30));
        s.pending_bytes = (size_t) 1 << 29;              // marked, not read yet: not counted
        CHECK(s.probe_rss() == r0 + ((size_t) 1 << 29));
        s.pending_bytes = 0;
        s.resident_bytes -= (size_t) 1 << 30;
        CHECK(s.probe_rss() == r0);
    }
    // 3. a new sample replaces the estimate (and the base it is counted from): the real RssAnon again
    {
        s.mem_probe.thr.last = 0;                         // the next slot is due
        s.resident_bytes += (size_t) 1 << 30;             // the cache grew since...
        s.probe_refresh();                                // ...and a fresh sample is taken (it does not see a fake 1 GiB)
        std::lock_guard<std::mutex> lk(s.mu);
        const size_t r1 = s.probe_rss();
        CHECK(r1 == s.mem_probe.rss.load());
        CHECK(r1 < ((size_t) 1 << 30));                   // this test process holds far less than 1 GiB
    }
    // 4. the live RAM line takes the sampled MemAvailable (no read under the lock when a sample is there)
    {   // PACKAGING-1658: a sample taken at the top of a group is tied to the cache before that group's reads, so the reads count as growth
        s.mem_probe.thr.last = 0;
        const bool sampled = s.probe_refresh();
        CHECK(sampled);
        std::lock_guard<std::mutex> lk(s.mu);
        if (sampled) { s.probe_take_base(); }             // what prepare_group does right after the lock
        const size_t sample = s.mem_probe.rss.load();
        s.resident_bytes += (size_t) 256 << 20;           // the group's reads (one flush), before tune() looks
        CHECK(s.probe_rss() == sample + ((size_t) 256 << 20));
        s.resident_bytes -= (size_t) 256 << 20;
        CHECK(s.probe_rss() == sample);
        s.mem_probe.thr.last = 0;
    }
    {
        s.live_keep = 1;                                  // on, far below what is free
        s.mem_probe.thr.last = 0;
        s.probe_refresh();
        CHECK(s.mem_probe.avail.load() > 0);
    }
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); _exit(1); }
    printf("tune-probe state checks passed (%llu samples in %.0f ms)\n", (unsigned long long) reads, ms);
    fflush(stdout);
    _exit(0);
}
