// DECODE-923: the real executor pool with the CCD split: every output value is written exactly once per column and equals the unsplit pool's,
// with late experts (flag still set), many jobs back to back and more groups than a job has tasks. The plugin is included whole; no model.
//   g++ -std=c++17 -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Ithird_party/ggml-v3/include -Ithird_party/ggml-v3/src -Isrc tests/ccd_pool_test.cpp -o /tmp/ccd_pool_test -lpthread -ldl -no-pie -Wl,--unresolved-symbols=ignore-all && /tmp/ccd_pool_test
#include "../src/moe_cache_plugin.cpp"
#include <cstdio>
#include <random>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

extern "C" const char * ggml_version(void) { return "test"; }
extern "C" const char * ggml_commit(void) { return "test"; }

static void fake_dot(int n, float * s, size_t, const void * x, size_t, const void * y, size_t, int) {
    float v = 0;
    for (int i = 0; i < n; i++) { v += (float) ((const uint8_t *) x)[i] * (float) ((const uint8_t *) y)[i]; }
    *s += v;      // adds: a row computed twice would show
}

static uint8_t g_flag = 0;
static std::thread g_loader;
static void flag_dot(int n, float * s, size_t a, const void * x, size_t b, const void * y, size_t c, int d) {
    if (!g_loader.joinable()) {      // during the first row of the first chunk: the expert becomes "loading" for the chunks after it
        __atomic_store_n(&g_flag, 1, __ATOMIC_RELEASE);
        g_loader = std::thread([] { std::this_thread::sleep_for(std::chrono::milliseconds(10)); __atomic_store_n(&g_flag, 0, __ATOMIC_RELEASE); });
    }
    fake_dot(n, s, a, x, b, y, c, d);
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
        exec_pool_t plain, split;
        split.ccd = mcccd::make_plan(topo(groups, 4), 6);
        CHECK(split.ccd.n_groups() == groups);
        std::vector<int> cpus(split.ccd.cpu.begin() + 1, split.ccd.cpu.end());
        plain.start(std::vector<int>(5, -1), 5);
        split.start(cpus, 5);      // CPUs this machine lacks stay unpinned
        for (int it = 0; it < 600; it++) {
            const int ntask = 1 + (int) (rng() % NE), ncol = 1 + (int) (rng() % EXEC_MAXCOL), chunk = it % 2 ? 32 : 128;
            std::vector<float> a((size_t) ntask * ncol * ROWS, 0.f), b = a;
            std::vector<uint8_t> flag((size_t) ntask, 0);
            auto build = [&](std::vector<float> & out, bool late) {
                std::vector<exec_task_t> v((size_t) ntask);
                for (int i = 0; i < ntask; i++) {
                    exec_task_t & t = v[(size_t) i];
                    t.w = (const char *) weights.data() + (size_t) i * ROWS * N00;
                    t.ncol = ncol;
                    t.rows = ROWS;
                    for (int k = 0; k < ncol; k++) {
                        t.cols[k] = (const char *) cols.data() + k * N00;
                        t.dsts[k] = out.data() + ((size_t) i * ncol + k) * ROWS;
                    }
                    t.flag = late && i == ntask - 1 ? &flag[(size_t) i] : nullptr;
                }
                return v;
            };
            const auto ta = build(a, false), tb = build(b, it % 50 == 0);
            std::thread loader;
            if (it % 50 == 0) {
                __atomic_store_n(&flag[(size_t) ntask - 1], 1, __ATOMIC_RELEASE);
                loader = std::thread([&] { std::this_thread::sleep_for(std::chrono::milliseconds(2)); __atomic_store_n(&flag[(size_t) ntask - 1], 0, __ATOMIC_RELEASE); });
            }
            plain.run(ta.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "plain");
            split.run(tb.data(), ntask, ROWS, N00, N00, fake_dot, chunk, "split");
            if (loader.joinable()) { loader.join(); }
            CHECK(a == b);
            if (fails) { break; }
        }
        printf("%d groups: %llu chunks taken from another group\n", groups, (unsigned long long) split.ccd_stolen.load());
    }
    {   // DECODE-1436: a job with one late expert books one read and the time it was waited for; without the pointer nothing is booked
        exec_pool_t p;
        p.start(std::vector<int>(5, -1), 5);
        std::vector<float> out(2 * ROWS, 0.f);
        std::vector<uint8_t> flag(1, 0);
        std::vector<exec_task_t> v(2);
        for (int i = 0; i < 2; i++) {
            v[(size_t) i].w = (const char *) weights.data() + (size_t) i * ROWS * N00;
            v[(size_t) i].ncol = 1;
            v[(size_t) i].rows = ROWS;
            v[(size_t) i].cols[0] = (const char *) cols.data();
            v[(size_t) i].dsts[0] = out.data() + (size_t) i * ROWS;
            v[(size_t) i].flag = i == 1 ? flag.data() : nullptr;
        }
        mcrdw::stat_t rw;
        for (mcrdw::stat_t * use : { &rw, (mcrdw::stat_t *) nullptr }) {
            __atomic_store_n(flag.data(), 1, __ATOMIC_RELEASE);
            const uint64_t t0 = mcrdw::now_ns();
            std::thread loader([&] { std::this_thread::sleep_for(std::chrono::milliseconds(30)); __atomic_store_n(flag.data(), 0, __ATOMIC_RELEASE); });
            p.run(v.data(), 2, ROWS, N00, N00, fake_dot, 32, "late", use);
            const uint64_t wall = mcrdw::now_ns() - t0;
            loader.join();
            if (use) {
                printf("late expert: %.1f ms waited of %.1f ms wall, %llu read(s)\n", rw.ns / 1e6, wall / 1e6, (unsigned long long) rw.n.load());
                CHECK(rw.n == 1);
                CHECK(rw.ns > 5000000 && rw.ns <= wall);
            }
        }
        CHECK(rw.n == 1);
    }
    {   // DECODE-1436: the count does not depend on which chunk waits: here the first chunk finds the expert ready and a later one has to wait
        exec_pool_t p;                                // no workers: the chunks run in order on this thread
        std::vector<float> out(ROWS, 0.f);
        std::vector<exec_task_t> v(1);
        v[0].w = (const char *) weights.data();
        v[0].ncol = 1;
        v[0].rows = ROWS;
        v[0].cols[0] = (const char *) cols.data();
        v[0].dsts[0] = out.data();
        v[0].flag = &g_flag;
        mcrdw::stat_t rw;
        p.run(v.data(), 1, ROWS, N00, N00, flag_dot, 32, "late chunk", &rw);
        if (g_loader.joinable()) { g_loader.join(); }
        CHECK(rw.n == 1 && rw.ns > 0);
    }
    if (!fails) { printf("ccd_pool_test OK\n"); }
    return fails ? 1 : 0;
}
