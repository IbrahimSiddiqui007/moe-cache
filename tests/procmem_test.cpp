// PACKAGING-011: the memory probe (src/mc_procmem.h): parse, kept-open descriptors read again with pread, the 250 ms throttle under many threads,
// and the estimate between two samples.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/procmem_test.cpp -o /tmp/procmem_test -lpthread && /tmp/procmem_test
#include "mc_procmem.h"

#include <string>
#include <thread>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static size_t fopen_kb(const char * path, const char * key) {
    FILE * f = fopen(path, "r");
    if (!f) { return 0; }
    char line[256];
    size_t r = 0;
    const std::string k = std::string(key) + ": %llu kB";
    while (fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (sscanf(line, k.c_str(), &kb) == 1) { r = (size_t) kb * 1024; }
    }
    fclose(f);
    return r;
}

int main() {
    // parse
    size_t v = 0;
    CHECK(mcproc::parse_kb("Name:\tx\nRssAnon:\t   1234 kB\nRssFile: 9 kB\n", "RssAnon", v) && v == 1234 * 1024);
    CHECK(mcproc::parse_kb("RssFile: 9 kB\n", "RssFile", v) && v == 9 * 1024);
    CHECK(!mcproc::parse_kb("RssAnonX: 5 kB\n", "RssAnon", v));         // a longer key is not this key
    CHECK(!mcproc::parse_kb("Other: 5 kB\n", "RssAnon", v));
    CHECK(!mcproc::parse_kb("RssAnon: kB\n", "RssAnon", v));
    CHECK(!mcproc::parse_kb("", "RssAnon", v));

    // estimate: growth and drops of the cache since the sample was taken up
    CHECK(mcproc::estimate(1000, 100, 100) == 1000);
    CHECK(mcproc::estimate(1000, 100, 600) == 1500);
    CHECK(mcproc::estimate(1000, 600, 100) == 500);
    CHECK(mcproc::estimate(100, 600, 0) == 0);

    // throttle: the first call samples, then once per period; under 8 threads asking at once, exactly one wins each slot
    {
        mcproc::throttle_t t(250);
        CHECK(t.due(1000));
        CHECK(!t.due(1000));
        CHECK(!t.due(1249));
        CHECK(t.due(1250));
        CHECK(!t.due(1300));
        mcproc::throttle_t z(250);
        CHECK(z.due(0));             // a clock at 0 still counts as sampled
        CHECK(!z.due(10));
    }
    {
        mcproc::throttle_t t(250);
        std::atomic<int> wins{0};
        std::vector<std::thread> th;
        for (int i = 0; i < 8; i++) {
            th.emplace_back([&] { for (uint64_t ms = 1; ms <= 10000; ms++) { if (t.due(ms)) { wins++; } } });
        }
        for (auto & x : th) { x.join(); }
        // 10 s of clock in 250 ms slots: 40 samples (+1 for the first); never one per caller
        CHECK(wins.load() >= 38 && wins.load() <= 41);
    }

#if !defined(_WIN32)
    // kept file: the same descriptor gives the new content after the file changes (pread at 0)
    {
        const std::string path = std::string("/tmp/procmem_test.") + std::to_string((long) getpid());
        FILE * f = fopen(path.c_str(), "w"); fputs("RssAnon: 10 kB\n", f); fclose(f);
        mcproc::kept_file_t k(path.c_str());
        CHECK(k.read_kb("RssAnon", v) && v == 10 * 1024);
        f = fopen(path.c_str(), "r+"); fputs("RssAnon: 77 kB\n", f); fclose(f);
        CHECK(k.read_kb("RssAnon", v) && v == 77 * 1024);
        remove(path.c_str());
        mcproc::kept_file_t none("/nonexistent/procmem");
        CHECK(!none.read_kb("RssAnon", v));
    }
    // the real /proc files: the kept descriptor agrees with a fresh fopen, and sees this process grow (the kernel renders it again on each read)
    {
        mcproc::kept_file_t st("/proc/self/status");
        size_t a = 0;
        CHECK(st.read_kb("RssAnon", a) && a > 0);
        const size_t b = fopen_kb("/proc/self/status", "RssAnon");
        CHECK(b > 0 && (a > b ? a - b : b - a) < ((size_t) 8 << 20));
        const size_t n = (size_t) 256 << 20;
        char * big = (char *) malloc(n);
        for (size_t i = 0; i < n; i += 4096) { big[i] = (char) i; }
        size_t c = 0;
        CHECK(st.read_kb("RssAnon", c) && c >= a + ((size_t) 200 << 20));
        free(big);
        mcproc::kept_file_t mi("/proc/meminfo");
        size_t av = 0;
        CHECK(mi.read_kb("MemAvailable", av) && av > 0);
    }
#endif

    // probe: one sample per slot, gen counts them, avail only when asked
    {
        mcproc::probe_t p(250);
        int rr = 0, ar = 0;
        auto rf = [&] { rr++; return (size_t) 5000; };
        auto af = [&] { ar++; return (size_t) 7000; };
        CHECK(p.refresh(100, false, rf, af));
        CHECK(!p.refresh(200, true, rf, af));
        CHECK(p.refresh(400, true, rf, af));
        CHECK(rr == 2 && ar == 1 && p.gen.load() == 2 && p.rss.load() == 5000 && p.avail.load() == 7000);
    }
    if (fails) { printf("procmem_test: %d FAILED\n", fails); return 1; }
    printf("procmem_test: ok\n");
    return 0;
}
