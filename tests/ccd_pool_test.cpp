// DECODE-923 / ENGINE-1767 (the same-meaning gate of the default-on pinned split, by construction: same bytes): the real executor pool with the CCD split (by load and pinned): every output value is written exactly once per column and equals the unsplit pool's,
// with late experts (flag still set), many jobs back to back and more groups than a job has tasks. The plugin is included whole; no model.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/ccd_pool_test.cpp -o /tmp/ccd_pool_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/ccd_pool_test
#define MC_POOL_FAKE_CORE_KIND(i) ((i) % 2 ? 2 : 1)     // ENGINE-1965: odd workers count as efficiency cores (the E-core skip runs here)
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>
#include <random>
#include <string>
#ifndef _WIN32
#include <unistd.h>
#endif

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }

static std::atomic<int> ecore_dots{0};     // rows computed on a thread that counts as an efficiency core
static void fake_dot(int n, float * s, size_t, const void * x, size_t, const void * y, size_t, int) {
    if (t_core_kind == 2) { ecore_dots.fetch_add(1, std::memory_order_relaxed); }
    float v = 0;
    for (int i = 0; i < n; i++) { v += (float) ((const uint8_t *) x)[i] * (float) ((const uint8_t *) y)[i]; }
    *s += v;      // adds: a row computed twice would show
}

static int multi_calls = 0;
// DECODE-818: the multi-column path must give each column exactly what fake_dot gives it (one call per row, every column written once)
static void fake_multi(int n, int ncol, float * const * s, const void * x, const void * const * y) {
    __atomic_add_fetch(&multi_calls, 1, __ATOMIC_RELAXED);
    for (int k = 0; k < ncol; k++) { fake_dot(n, s[k], 0, x, 0, y[k], 0, 1); }
}

static mcccd::topo_t topo(int groups, int cores) {
    mcccd::topo_t t;
    for (int g = 0; g < groups; g++) {
        mcccd::group_t gr;
        for (int c = 0; c < cores; c++) { gr.cores.push_back({ g * cores + c }); }
        t.push_back(gr);
    }
    return t;
}

int main() {
    const int NE = 16, ROWS = 300, N00 = 64;
    std::mt19937 rng(5);
    std::vector<uint8_t> weights((size_t) NE * ROWS * N00), cols((size_t) EXEC_MAXCOL * N00);
    for (auto & b : weights) { b = (uint8_t) (rng() % 7); }
    for (auto & b : cols) { b = (uint8_t) (rng() % 7); }
    for (int groups : { 2, 3 }) {
        exec_pool_t plain, split, pinned, hot, ns;
        // ENGINE-1963 (critic-2 F5): the fast barrier (run() returns at done == total, per-slot counters guard the slot reuse), on a split pool and on a
        // no-steal pool, with MOE_CACHE_HYBRID_PHASE=auto too (no worker here is on an efficiency core, so it must change nothing): the same values
        setenv("MOE_CACHE_POOL_FAST_BARRIER", "1", 1);
        setenv("MOE_CACHE_HYBRID_PHASE", "auto", 1);
        exec_pool_t fb, fbns;
        unsetenv("MOE_CACHE_POOL_FAST_BARRIER");
        setenv("MOE_CACHE_HYBRID_PHASE", "p_only", 1);      // critic-2 F1: the underscore spelling is P-only
        exec_pool_t po;
        setenv("MOE_CACHE_HYBRID_PHASE", "auot", 1);        // critic-2 N5: a word it does not know: off, and the note is printed at the first job
        exec_pool_t bw;
        unsetenv("MOE_CACHE_HYBRID_PHASE");
        CHECK(bw.hybrid_bad && bw.hybrid_mode == mcccd::HYBRID_OFF && !bw.opt_said && bw.hybrid_word == "auot");
        CHECK(po.hybrid_mode == mcccd::HYBRID_P_ONLY && !po.fast_barrier);
        CHECK(fb.fast_barrier && fbns.fast_barrier && !plain.fast_barrier && fb.hybrid_mode == mcccd::HYBRID_AUTO && plain.hybrid_mode == mcccd::HYBRID_OFF);
        split.ccd = mcccd::make_plan(topo(groups, 4), 6);
        pinned.ccd = split.ccd;
        pinned.ccd.pin_experts = true;      // ENGINE-1767
        hot.ccd = pinned.ccd;               // ENGINE-1873 P3b: hot experts on a chosen group (MOE_CACHE_L3_HOT)
        hot.l3hot_on = true;
        hot.l3_nosteal = false;
        ns.ccd = pinned.ccd;                // ENGINE-1873 P4: hot lists for their own group only (the guard opens them)
        ns.l3hot_on = true;
        ns.l3_pf = groups == 3 ? 2 : 1;     // ENGINE-1873 P5b: cold rows 4 ahead, NTA (3-group pass) or T0, hot rows none: same values
        fb.ccd = split.ccd;
        fbns.ccd = pinned.ccd;
        fbns.l3hot_on = true;
        CHECK(split.ccd.n_groups() == groups);
        std::vector<int> cpus(split.ccd.cpu.begin() + 1, split.ccd.cpu.end());
        plain.start(std::vector<int>(5, -1), 5);
        split.start(cpus, 5);      // CPUs this machine lacks stay unpinned
        pinned.start(cpus, 5);
        hot.start(cpus, 5);
        ns.start(cpus, 5);
        fb.start(cpus, 5);
        po.ccd = split.ccd;
        po.start(cpus, 5);
        fbns.start(cpus, 5);
        bw.start(std::vector<int>(5, -1), 5);
        long plain_ecore = 0;               // critic-2 N4: the positive control, rows the plain pool (no skip) computes on faked E-core workers
        long tok4_ecore = 0;                // rows on faked E-core workers with n_tok 4 passed (auto must not skip a multi-token op, even one-column tasks)
        for (int it = 0; it < 600; it++) {
            const int ntask = 1 + (int) (rng() % NE), ncol = 1 + (int) (rng() % EXEC_MAXCOL), chunk = it % 2 ? 32 : 128;
            std::vector<float> a((size_t) ntask * ncol * ROWS, 0.f), b = a, c = a, d = a, h = a, q = a, f = a, g = a, f2 = a, pv = a, t1 = a, t4 = a;
            std::vector<uint8_t> flag((size_t) ntask, 0);
            auto build = [&](std::vector<float> & out, bool late, bool multi = false) {
                std::vector<exec_task_t> v((size_t) ntask);
                for (int i = 0; i < ntask; i++) {
                    exec_task_t & t = v[(size_t) i];
                    t.w = (const char *) weights.data() + (size_t) i * ROWS * N00;
                    t.ncol = ncol;
                    t.rows = ROWS;
                    t.mdot = multi ? fake_multi : nullptr;
                    for (int k = 0; k < ncol; k++) {
                        t.cols[k] = (const char *) cols.data() + k * N00;
                        t.dsts[k] = out.data() + ((size_t) i * ncol + k) * ROWS;
                    }
                    t.flag = late && i == ntask - 1 ? &flag[(size_t) i] : nullptr;
                }
                return v;
            };
            const auto ta = build(a, false), tb = build(b, it % 50 == 0), tc = build(c, false, true), td = build(d, it % 50 == 25);
            auto th = build(h, false);
            auto tq = build(q, it % 50 == 10);      // P4: a late hot expert (its home threads wait on the read)
            auto tf = build(f, false, it % 3 == 0), tf2 = build(f2, false), tg = build(g, false), tp = build(pv, it % 50 == 0);
            for (int i = 0; i < ntask; i++) { th[(size_t) i].home = i % 3 == 0 ? -1 : (i * 7 + it) % (groups + 1) - (i % 5 == 0 ? 2 : 0); }   // some -1, some out of range
            for (int i = 0; i < ntask; i++) { tq[(size_t) i].home = it % 7 == 0 ? 0 : th[(size_t) i].home; }      // P4: sometimes every task hot on group 0 (lopsided)
            for (int i = 0; i < ntask; i++) { tg[(size_t) i].home = tq[(size_t) i].home; }
            std::thread loader;
            if (it % 50 == 10) {
                __atomic_store_n(&flag[(size_t) ntask - 1], 1, __ATOMIC_RELEASE);
                loader = std::thread([&] { std::this_thread::sleep_for(std::chrono::milliseconds(2)); __atomic_store_n(&flag[(size_t) ntask - 1], 0, __ATOMIC_RELEASE); });
            }
            if (it % 50 == 0 || it % 50 == 25) {
                __atomic_store_n(&flag[(size_t) ntask - 1], 1, __ATOMIC_RELEASE);
                loader = std::thread([&] { std::this_thread::sleep_for(std::chrono::milliseconds(2)); __atomic_store_n(&flag[(size_t) ntask - 1], 0, __ATOMIC_RELEASE); });
            }
            ecore_dots = 0;
            plain.run(ta.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "plain");
            plain_ecore += ecore_dots.load();
            if (it == 0) {
                std::vector<float> bv(a.size(), 0.f);
                auto tbw = build(bv, false);
#ifndef _WIN32
                // critic-2 616507fc #3: the note's own text, read back from stderr
                const char * tdir = getenv("TMPDIR");
                std::string path = std::string(tdir && *tdir ? tdir : "/tmp") + "/ccd_pool_note_XXXXXX";
                const int fd = mkstemp(&path[0]);
                CHECK(fd >= 0);      // Haiku 6468b2b0 N2: no temp file = the note cannot be read back, a failure (not a pass)
                if (fd < 0) {
                    bw.run(tbw.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "badword");
                } else {
                    fflush(stderr);
                    const int saved = dup(2);
                    dup2(fd, 2);
                    bw.run(tbw.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "badword");
                    fflush(stderr);
                    dup2(saved, 2);
                    close(saved);
                    std::string note(4096, '\0');
                    note.resize((size_t) std::max<ssize_t>(0, pread(fd, &note[0], note.size(), 0)));
                    close(fd);
                    unlink(path.c_str());
                    CHECK(note.find("NJAE_HYBRID_PHASE=auot is not a value it knows (auto, p-only or off): it stays off") != std::string::npos);
                }
#else
                bw.run(tbw.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "badword");
#endif
                CHECK(bw.opt_said && bv == a);
            }
            split.run(tb.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "split");
            pinned.run(td.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "pinned");   // ENGINE-1767: late expert at it % 50 == 25
            if (loader.joinable()) { loader.join(); }
            hot.run(th.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "hot");
            if (it % 50 == 10 && loader.joinable()) { ns.run(tq.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "nosteal"); loader.join(); }
            else { ns.run(tq.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "nosteal"); }
            ecore_dots = 0;
            po.run(tp.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "p_only");    // ENGINE-1965 p-only: no row on an E-core worker, every row still done
            CHECK(ecore_dots.load() == 0);
            CHECK(a == pv);
            ecore_dots = 0;
            fb.run(tf.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "fast");      // back to back on one pool: the second refills the other slot,
            fb.run(tf2.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "fast2");    // the next iteration's first refills this one while stragglers may be inside
            if (ncol == 1 && !(it % 3 == 0)) { CHECK(ecore_dots.load() == 0); }     // auto: single-token ops skip E-core workers (fb runs: no multi here)
            fbns.run(tg.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "fastns");
            // critic-2 616507fc #2: the real token count (n_tok) decides, not the tasks' columns: n_tok 1 skips E-core workers even for multi-column tasks,
            // n_tok 4 keeps them even when every task has one column (disjoint experts of a 4-token batch)
            auto tt1 = build(t1, false), tt4 = build(t4, false);
            ecore_dots = 0;
            fb.run(tt1.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "tok1", 1);
            CHECK(ecore_dots.load() == 0);
            ecore_dots = 0;
            fb.run(tt4.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "tok4", 4);
            tok4_ecore += ecore_dots.load();
            CHECK(a == t1);
            CHECK(a == t4);
            CHECK(a == f);
            CHECK(a == f2);
            CHECK(a == g);
            const int mc0 = multi_calls;
            split.run(tc.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "multi");
            CHECK(a == b);
            CHECK(a == d);                                                      // ENGINE-1767: the pinned map gives the same values
            CHECK(a == h);                                                      // ENGINE-1873 P3b: homes from the hot set give the same values
            CHECK(a == q);                                                      // ENGINE-1873 P4: no-steal lists (lopsided, late expert) give the same values
            CHECK(a == c);                                                      // DECODE-818: same values through the multi-column path
            CHECK((multi_calls - mc0 == 0) == (ncol == 1));                     // one-column tasks never take it, 2+ columns always do
            if (fails) { break; }
        }
        // ENGINE-1978: hot lists wait for every worker to have read the job generation; the count must reach the workers, or no-steal would be off for good
        CHECK(ns.n_ready.load() == 5 && fbns.n_ready.load() == 5);
        CHECK(plain_ecore > 0);
        CHECK(tok4_ecore > 0);              // n_tok 4: E-core workers took rows             // so the == 0 checks of p_only and auto are not empty: E-core workers do take rows without the skip
        printf("%d groups: %llu chunks taken from another group (split), %llu (pinned)\n", groups, (unsigned long long) split.ccd_stolen.load(),
               (unsigned long long) pinned.ccd_stolen.load());
    }
    if (!fails) { printf("ccd_pool_test OK\n"); }
    return fails ? 1 : 0;
}
