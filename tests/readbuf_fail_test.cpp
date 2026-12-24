// CACHE-693 part 1: a read buffer that cannot be allocated, and a bad expert id, are failed requests, not a dead server. Header-only: src/mc_readbuf.h, src/mc_readfail.h.
#include "mc_readbuf.h"
#include "mc_readfail.h"
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int g_frees = 0;
static void * al(size_t n) { return malloc(n); }
static void fr(char * p) { if (p) { g_frees++; free(p); } }

// CACHE-693 F5: a registry that cannot record a range (bad_alloc) reports every byte as failed instead of terminating
static void registry_all_failed_check() {
    mcreadfail::registry_t r;
    r.note(0x1000, 64);
    std::vector<mcreadfail::registry_t::range_t> out;
    CHECK(r.take(out) && out.size() == 1 && out[0].a == 0x1000);
    r.all_failed.store(true);          // what note() sets when push_back throws
    r.pending.store(1);
    out.clear();
    CHECK(r.take(out) && out.size() == 1 && out[0].a == 0 && mcreadfail::registry_t::overlaps(out[0], 0xdeadbeef000ull, 4096));
    CHECK(!r.all_failed.load());
}

int main() {
    registry_all_failed_check();
    // plain path: allocates, then reuses while big enough, regrows when not
    char * buf = nullptr; size_t sz = 0;
    CHECK(mcreadbuf::ensure(buf, sz, 100, al, fr) && buf && sz == 100);
    char * first = buf;
    CHECK(mcreadbuf::ensure(buf, sz, 50, al, fr) && buf == first && sz == 100 && g_frees == 0);       // big enough: untouched
    CHECK(mcreadbuf::ensure(buf, sz, 300, al, fr) && buf && sz == 300 && g_frees == 1);              // regrown, old one freed
    fr(buf); buf = nullptr; sz = 0;

    // an allocation that fails: nothing held, size 0 (a stale size would let the next smaller job read through null)
    auto bad_al = [](size_t) -> void * { return nullptr; };
    buf = (char *) malloc(100); sz = 100;
    CHECK(!mcreadbuf::ensure(buf, sz, 500, bad_al, fr));
    CHECK(buf == nullptr && sz == 0);
    CHECK(!mcreadbuf::ensure(buf, sz, 50, bad_al, fr) && buf == nullptr);                            // the smaller job does not pass on a stale size
    CHECK(mcreadbuf::ensure(buf, sz, 50, al, fr) && buf && sz == 50);                                // memory back: it recovers
    fr(buf); buf = nullptr; sz = 0;

    // the injection switch: the Nth allocation fails once, then it is off; "all" fails every one
    mcreadbuf::inject().set(3, false);
    int ok = 0, no = 0, which = 0;
    for (int i = 1; i <= 5; i++) {
        char * b = nullptr; size_t s = 0;
        if (mcreadbuf::ensure(b, s, 10, al, fr)) { ok++; fr(b); } else { no++; which = i; }
    }
    CHECK(ok == 4 && no == 1 && which == 3);
    CHECK(!mcreadbuf::inject().on.load());                                                           // spent: the buffers are kept again
    {   // armed: a cached big-enough buffer is dropped and re-allocated, so the Nth CALL can fail even with nothing to grow
        char * kb = nullptr; size_t ks = 0;
        CHECK(mcreadbuf::ensure(kb, ks, 64, al, fr));
        mcreadbuf::inject().set(2, false);
        CHECK(mcreadbuf::ensure(kb, ks, 32, al, fr));           // call 1: re-allocated, fine
        CHECK(!mcreadbuf::ensure(kb, ks, 32, al, fr) && kb == nullptr && ks == 0);   // call 2 fails
        CHECK(mcreadbuf::ensure(kb, ks, 32, al, fr)); fr(kb);   // spent
    }
    mcreadbuf::inject().set(0, true);
    char * b = nullptr; size_t s = 0;
    CHECK(!mcreadbuf::ensure(b, s, 10, al, fr) && !mcreadbuf::ensure(b, s, 10, al, fr));
    mcreadbuf::inject().set(0, false);
    CHECK(mcreadbuf::ensure(b, s, 10, al, fr)); fr(b);

    // threads that all fail still note every job they claim (the do_reads shape): nothing is dropped
    mcreadfail::registry_t reg;
    std::atomic<size_t> next{0};
    const size_t njobs = 1000;
    std::vector<std::thread> th;
    for (int t = 0; t < 4; t++) th.emplace_back([&] {
        for (;;) { const size_t i = next.fetch_add(1); if (i >= njobs) break; reg.note((uintptr_t) (i + 1) * 64, 64); }
    });
    for (auto & x : th) x.join();
    std::vector<mcreadfail::registry_t::range_t> out;
    CHECK(reg.take(out) && out.size() == njobs);

    // bad expert ids: counted per thread, taken once, another thread's graph does not see it
    CHECK(mcreadfail::take_bad_ids() == 0);
    mcreadfail::bad_id_count()++; mcreadfail::bad_id_count()++;
    int other = -1;
    std::thread([&] { other = mcreadfail::take_bad_ids(); }).join();
    CHECK(other == 0);                                   // a second context's be_compute does not take this graph's count
    CHECK(mcreadfail::take_bad_ids() == 2 && mcreadfail::take_bad_ids() == 0);

    if (fails) { printf("%d checks failed\n", fails); return 1; }
    printf("readbuf-fail checks passed\n");
    return 0;
}
