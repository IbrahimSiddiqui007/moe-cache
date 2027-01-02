// DECODE-923: L3 group parsing (Linux sysfs and Windows buffer fixtures for 1 and 2 groups), thread plan and task split. No ggml, no model.
//   g++ -std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc tests/ccd_test.cpp -o /tmp/ccd_test && /tmp/ccd_test
#include "mc_ccd.h"
#include "platform.h"
#include "mc_coact.h"
#include "mc_gpu_cache.h"
#include "mc_route_prune.h"
#include "mc_lookahead_pred.h"
#include "mc_glu_fuse.h"
#if defined(__linux__)
#include "mc_uring.h"
#include <fcntl.h>
#endif
#include "mc_args.h"
#include <numeric>
#if defined(__linux__)
#include <thread>
#include <chrono>
#endif
#include <random>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

using namespace mcccd;

// sysfs as a Ryzen 7950X prints it: CCD0 = CPUs 0-7 + 16-23, CCD1 = 8-15 + 24-31
static std::vector<linux_cpu_t> linux_7950x() {
    std::vector<linux_cpu_t> v;
    for (int c = 0; c < 32; c++) {
        const int core = c % 16;
        v.push_back({ c, core < 8 ? "0-7,16-23\n" : "8-15,24-31\n", std::to_string(core) + "," + std::to_string(core + 16) + "\n", "3\n", "32768K\n" });
    }
    return v;
}

// ENGINE-1873: the same 16-core layout with other L3 sizes (9950X3D: CCD0 96 MiB V-Cache + CCD1 32 MiB; 9950X3D2: both 96 MiB)
static std::vector<linux_cpu_t> linux_16c(const char * s0, const char * s1) {
    std::vector<linux_cpu_t> v = linux_7950x();
    for (auto & c : v) { c.size = c.cpu % 16 < 8 ? s0 : s1; }
    return v;
}

// Ryzen 9 7900X3D (owner E-501, a real tester): 12 cores / 24 CPUs (CPU c and c + 12 are one core), CCD0 = cores 0-5 with V-Cache (96 MiB L3),
// CCD1 = cores 6-11 (32 MiB)
static std::vector<linux_cpu_t> linux_7900x3d() {
    std::vector<linux_cpu_t> v;
    for (int c = 0; c < 24; c++) {
        const int core = c % 12, k = core / 6;
        const std::string l3 = std::to_string(6 * k) + "-" + std::to_string(6 * k + 5) + "," + std::to_string(12 + 6 * k) + "-" + std::to_string(12 + 6 * k + 5);
        v.push_back({ c, l3, std::to_string(core) + "," + std::to_string(core + 12), "3", k == 0 ? "98304K" : "32768K" });
    }
    return v;
}

// EPYC 9684X: 96 cores / 192 CPUs (CPU c and c + 96 are one core), 12 CCDs of 8 cores, 96 MiB L3 each
static std::vector<linux_cpu_t> linux_9684x() {
    std::vector<linux_cpu_t> v;
    for (int c = 0; c < 192; c++) {
        const int core = c % 96, k = core / 8;
        const std::string l3 = std::to_string(8 * k) + "-" + std::to_string(8 * k + 7) + "," + std::to_string(96 + 8 * k) + "-" + std::to_string(96 + 8 * k + 7);
        v.push_back({ c, l3, std::to_string(core) + "," + std::to_string(core + 96), "3", "98304K" });
    }
    return v;
}

// a hybrid Intel laptop: one L3 for 6 P cores (two threads each) and 8 E cores
static std::vector<linux_cpu_t> linux_one_l3() {
    std::vector<linux_cpu_t> v;
    for (int c = 0; c < 20; c++) {
        v.push_back({ c, "0-19\n", c < 12 ? std::to_string(c / 2 * 2) + "-" + std::to_string(c / 2 * 2 + 1) : std::to_string(c) });
    }
    return v;
}

static void put(std::vector<uint8_t> & b, size_t at, uint64_t v, int n) {
    for (int i = 0; i < n; i++) { b[at + (size_t) i] = (uint8_t) (v >> (8 * i)); }
}

static void win_core(std::vector<uint8_t> & b, uint64_t mask, int group = 0) {
    const size_t o = b.size();
    b.resize(o + 48);
    put(b, o, 0, 4); put(b, o + 4, 48, 4); put(b, o + 30, 1, 2); put(b, o + 32, mask, 8); put(b, o + 40, (uint64_t) group, 2);
}

static void win_cache(std::vector<uint8_t> & b, int level, uint64_t mask, int group = 0, int count = 1, uint32_t bytes = 32u << 20) {
    const size_t o = b.size();
    b.resize(o + 56);
    put(b, o, 2, 4); put(b, o + 4, 56, 4); put(b, o + 8, (uint64_t) level, 1); put(b, o + 12, bytes, 4); put(b, o + 38, (uint64_t) count, 2); put(b, o + 40, mask, 8); put(b, o + 48, (uint64_t) group, 2);
}

// ENGINE-1873: an L3 record over several processor groups (GroupCount > 1): one GROUP_AFFINITY of 16 bytes per group
static void win_cache_multi(std::vector<uint8_t> & b, const std::vector<std::pair<uint64_t, int>> & masks, uint32_t bytes) {
    const size_t o = b.size(), sz = 40 + 16 * masks.size();
    b.resize(o + sz);
    put(b, o, 2, 4); put(b, o + 4, sz, 4); put(b, o + 8, 3, 1); put(b, o + 12, bytes, 4); put(b, o + 38, masks.size(), 2);
    for (size_t k = 0; k < masks.size(); k++) { put(b, o + 40 + 16 * k, masks[k].first, 8); put(b, o + 48 + 16 * k, (uint64_t) masks[k].second, 2); }
}

// EPYC 9684X as Windows reports it: 192 CPUs in 3 processor groups of 64; per group 32 cores (CPUs 2j, 2j+1) and 4 CCDs of 16 CPUs, 96 MiB each
static std::vector<uint8_t> win_9684x() {
    std::vector<uint8_t> b;
    for (int g = 0; g < 3; g++) {
        for (int j = 0; j < 32; j++) { win_core(b, 3ull << (2 * j), g); }
        for (int k = 0; k < 4; k++) { win_cache(b, 3, 0xffffull << (16 * k), g, 1, 96u << 20); }
    }
    return b;
}

// 7950X as Windows reports it: logical CPUs 2c and 2c+1 are one core; L3 masks 0x0000ffff and 0xffff0000
static std::vector<uint8_t> win_7950x(bool two_l3) {
    std::vector<uint8_t> b;
    for (int c = 0; c < 16; c++) {
        win_core(b, 3ull << (2 * c));
        win_cache(b, 1, 3ull << (2 * c));
        win_cache(b, 2, 3ull << (2 * c));
    }
    if (two_l3) {
        win_cache(b, 3, 0xffff0000ull);       // out of order on purpose
        win_cache(b, 3, 0x0000ffffull, 0, 0); // GroupCount 0: older Windows, one mask
    } else {
        win_cache(b, 3, 0xffffffffull);
    }
    return b;
}

int main() {
    CHECK((parse_list("0-2,5,8-9\n") == std::vector<int>{ 0, 1, 2, 5, 8, 9 }));
    CHECK(parse_list("").empty());
    CHECK(parse_list("\n").empty());

    // Linux, two L3 groups
    const topo_t l2 = from_linux(linux_7950x());
    CHECK(l2.size() == 2);
    CHECK(l2[0].cores.size() == 8 && l2[1].cores.size() == 8);
    CHECK((l2[0].cores[1] == core_t{ 1, 17 }));
    CHECK((l2[1].cores[0] == core_t{ 8, 24 }));
    // Linux, one L3 group: no plan, today's behaviour
    const topo_t l1 = from_linux(linux_one_l3());
    CHECK(l1.size() == 1);
    CHECK(l1[0].cores.size() == 14);
    CHECK(make_plan(l1, 14).n_groups() == 0);
    // Linux, taskset to one CCD
    std::vector<linux_cpu_t> half;
    for (const auto & c : linux_7950x()) { if (c.cpu % 16 < 8) { half.push_back(c); } }
    CHECK(from_linux(half).size() == 1);
    // a CPU without L3 information: no topology
    std::vector<linux_cpu_t> bad = linux_7950x();
    bad[3].l3 = "";
    CHECK(from_linux(bad).empty());
    CHECK(from_linux({}).empty());
    bad = linux_7950x();
    bad[5].level = "2\n";                                 // index3 is not the L3 here
    CHECK(from_linux(bad).empty());

    // Windows
    const std::vector<uint8_t> w2 = win_7950x(true), w1 = win_7950x(false);
    const topo_t t2 = from_windows(w2.data(), w2.size(), 0xffffffffull);
    CHECK(t2.size() == 2);
    CHECK(t2[0].cores.size() == 8 && t2[1].cores.size() == 8);
    CHECK((t2[0].cores[1] == core_t{ 2, 3 }));
    CHECK((t2[1].cores[0] == core_t{ 16, 17 }));
    const topo_t t1 = from_windows(w1.data(), w1.size(), 0xffffffffull);
    CHECK(t1.size() == 1 && t1[0].cores.size() == 16);
    CHECK(make_plan(t1, 16).n_groups() == 0);
    CHECK(from_windows(w2.data(), w2.size(), 0x0000ffffull).size() == 1);    // process affinity: one CCD only
    CHECK(from_windows(w2.data(), w2.size() - 3, 0xffffffffull).empty());    // cut buffer
    CHECK(from_windows(w2.data(), 0, 0xffffffffull).empty());
    {
        std::vector<uint8_t> g = w2;
        win_cache(g, 3, 0xffull, 1);                    // ENGINE-1873: an L3 in a second processor group this process may not use: left out
        CHECK(from_windows(g.data(), g.size(), 0xffffffffull).size() == 2);
        std::vector<uint8_t> n;
        win_core(n, 1); win_core(n, 2); win_cache(n, 3, 1);   // CPU 1 behind no L3
        CHECK(from_windows(n.data(), n.size(), 3).empty());
    }

    // plan: 16 threads on the 7950X = one per physical core, 8 per CCD
    const plan_t p = make_plan(t2, 16);
    CHECK(p.n_groups() == 2);
    CHECK((p.threads == std::vector<int>{ 8, 8 }));
    CHECK(p.group[0] == 0 && (p.caller_cpus == core_t{ 0, 1 }));
    for (size_t i = 0; i < p.cpu.size(); i++) {
        CHECK(p.cpu[i] % 2 == 0);                       // first hardware thread of each core
        CHECK(p.group[i] == (p.cpu[i] < 16 ? 0 : 1));
    }
    std::vector<int> u = p.cpu;
    std::sort(u.begin(), u.end());
    CHECK(std::unique(u.begin(), u.end()) == u.end());
    CHECK((make_plan(t2, 14).threads == std::vector<int>{ 7, 7 }));
    CHECK((make_plan(l2, 32).threads == std::vector<int>{ 16, 16 }));   // second hardware threads after all cores
    CHECK(make_plan(l2, 33).n_groups() == 0);
    CHECK(make_plan(l2, 1).n_groups() == 0);
    CHECK((make_plan(l2, 2).threads == std::vector<int>{ 1, 1 }));
    CHECK(describe(make_plan(l2, 4)) == "group 0 CPUs 0 1 | group 1 CPUs 8 9");

    // setup: when the split is used and when today's placement stays
    {
        plan_t q;
        const std::vector<int> before = { -1, -1, -1 };
        std::vector<int> cpus = before;
        CHECK(setup(t2, true, 0, nullptr, 16, q, cpus) != nullptr && cpus == before && !q.n_groups());
        CHECK(setup(t2, false, 4, nullptr, 16, q, cpus) != nullptr && cpus == before && !q.n_groups());
        CHECK(setup(t2, false, 0, "off", 16, q, cpus) != nullptr && cpus == before);
        CHECK(std::string(setup(t1, false, 0, nullptr, 16, q, cpus)) == "this process sees one L3 cache group" && cpus == before);
        CHECK(std::string(setup(topo_t(), false, 0, nullptr, 16, q, cpus)) == "the L3 cache groups could not be read");
        CHECK(std::string(setup(t2, false, 0, nullptr, 40, q, cpus)) == "the thread count does not fit the L3 groups");
        CHECK(setup(t2, false, 0, "on", 16, q, cpus) == nullptr && q.n_groups() == 2);
        CHECK((cpus == std::vector<int>(q.cpu.begin() + 1, q.cpu.end())) && cpus.size() == 15);
    }

    // split: every task exactly once, balanced by weight per thread, deterministic
    std::vector<int> out[MAXG];
    const std::vector<int> w = { 1, 1, 1, 1, 1, 1, 1, 1, 8, 1, 1 };
    split_tasks(w.data(), (int) w.size(), { 8, 8 }, out);
    std::vector<int> all = out[0];
    all.insert(all.end(), out[1].begin(), out[1].end());
    std::sort(all.begin(), all.end());
    std::vector<int> want(w.size());
    std::iota(want.begin(), want.end(), 0);
    CHECK(all == want);
    int l[2] = { 0, 0 };
    for (int g = 0; g < 2; g++) { for (int i : out[g]) { l[g] += w[(size_t) i]; } }
    CHECK(std::abs(l[0] - l[1]) <= 8);
    split_tasks(w.data(), 8, { 8, 8 }, out);
    CHECK(out[0].size() == 4 && out[1].size() == 4);
    split_tasks(w.data(), 8, { 12, 4 }, out);
    CHECK(out[0].size() == 6 && out[1].size() == 2);
    split_tasks(w.data(), 1, { 8, 8 }, out);
    CHECK(out[0].size() == 1 && out[1].empty());

    // ENGINE-1767 pin: every task exactly once, ascending; the same matrix always on the same group whatever else is in the op; roughly even over many matrices
    {
        std::vector<char> mem((size_t) 256 << 20);         // 1024 matrices 256 KiB apart (an expert slab)
        auto mat = [&](int e) { return (const void *) (mem.data() + (size_t) e * (256 << 10)); };
        for (int ng : { 2, 3, 4 }) {
            std::vector<int> home(1024, -1), cnt((size_t) ng, 0);
            std::mt19937 r(ng);
            for (int op = 0; op < 400; op++) {
                std::vector<int> ex;
                while (ex.size() < 8) { const int e = (int) (r() % 1024); if (std::find(ex.begin(), ex.end(), e) == ex.end()) { ex.push_back(e); } }
                pin_tasks((int) ex.size(), ng, [&](int i) { return mat(ex[(size_t) i]); }, out);
                std::vector<int> got;
                for (int g = 0; g < ng; g++) {
                    CHECK(std::is_sorted(out[g].begin(), out[g].end()));
                    for (int i : out[g]) {
                        got.push_back(i);
                        int & h = home[(size_t) ex[(size_t) i]];
                        CHECK(h < 0 || h == g);
                        h = g;
                    }
                }
                std::sort(got.begin(), got.end());
                std::vector<int> w8(8);
                std::iota(w8.begin(), w8.end(), 0);
                CHECK(got == w8);
            }
            for (int e = 0; e < 1024; e++) { cnt[(size_t) home_group(mat(e), ng)]++; }
            for (int g = 0; g < ng; g++) { CHECK(cnt[(size_t) g] > 1024 / ng * 3 / 4 && cnt[(size_t) g] < 1024 / ng * 5 / 4); }
            printf("pin over %d groups: %d", ng, cnt[0]);
            for (int g = 1; g < ng; g++) { printf(" / %d", cnt[(size_t) g]); }
            printf(" of 1024 matrices\n");
        }
        CHECK(home_group(mat(5), 2) == home_group(mat(5), 2));
        pin_tasks(0, 2, [&](int i) { return mat(i); }, out);
        CHECK(out[0].empty() && out[1].empty());
    }
    // ---- ENGINE-1873 ----
    // L3 sizes (Linux index3/size, Windows CacheSize) and the start log
    CHECK(parse_size("32768K\n") == (32ull << 20) && parse_size("96M") == (96ull << 20) && parse_size("1G") == (1ull << 30) && parse_size("512") == 512);
    CHECK(parse_size("") == 0 && parse_size("K") == 0 && parse_size(" 98304K") == (96ull << 20));
    CHECK(l2[0].l3_bytes == (32ull << 20) && l2[1].l3_bytes == (32ull << 20));
    CHECK(describe_topo(l2) == "2 L3 groups: 8 cores / 16 CPUs / 32 MiB | 8 cores / 16 CPUs / 32 MiB");
    CHECK(t2[0].l3_bytes == (32ull << 20));
    {
        const topo_t x3d = from_linux(linux_16c("98304K", "32768K"));              // 9950X3D
        CHECK(x3d.size() == 2 && x3d[0].l3_bytes == (96ull << 20) && x3d[1].l3_bytes == (32ull << 20));
        CHECK(describe_topo(x3d) == "2 L3 groups: 8 cores / 16 CPUs / 96 MiB | 8 cores / 16 CPUs / 32 MiB");
        CHECK((make_plan(x3d, 16).threads == std::vector<int>{ 8, 8 }));
        const topo_t x3d2 = from_linux(linux_16c("98304K", "98304K"));             // 9950X3D2
        CHECK(x3d2.size() == 2 && x3d2[0].l3_bytes == (96ull << 20) && x3d2[1].l3_bytes == (96ull << 20));
        std::vector<linux_cpu_t> nosz = linux_7950x();
        for (auto & c : nosz) { c.size = ""; }
        const topo_t ns = from_linux(nosz);
        CHECK(ns.size() == 2 && ns[0].l3_bytes == 0 && describe_topo(ns) == "2 L3 groups: 8 cores / 16 CPUs / size not reported | 8 cores / 16 CPUs / size not reported");
        CHECK(describe_topo(topo_t()) == "0 L3 groups");
        // Windows 9950X3D: CacheSize per L3 record
        std::vector<uint8_t> b;
        for (int c = 0; c < 16; c++) { win_core(b, 3ull << (2 * c)); }
        win_cache(b, 3, 0x0000ffffull, 0, 1, 96u << 20);
        win_cache(b, 3, 0xffff0000ull, 0, 1, 32u << 20);
        const topo_t w3d = from_windows(b.data(), b.size(), 0xffffffffull);
        CHECK(w3d.size() == 2 && w3d[0].l3_bytes == (96ull << 20) && w3d[1].l3_bytes == (32ull << 20));
    }
    // EPYC 9684X (12 L3 groups), Linux and Windows (3 processor groups); MAXG is 64 now
    {
        const topo_t e = from_linux(linux_9684x());
        CHECK(e.size() == 12);
        for (const auto & g : e) { CHECK(g.cores.size() == 8 && g.l3_bytes == (96ull << 20) && g.cores[0].size() == 2); }
        CHECK((e[1].cores[0] == core_t{ 8, 104 }));
        const plan_t pe = make_plan(e, 96);
        CHECK(pe.n_groups() == 12 && (pe.threads == std::vector<int>(12, 8)));
        CHECK(make_plan(e, 192).n_groups() == 12 && make_plan(e, 193).n_groups() == 0 && make_plan(e, 11).n_groups() == 0);
        const std::vector<uint8_t> w = win_9684x();
        const topo_t we = from_windows(w.data(), w.size(), std::vector<uint64_t>{ ~0ull, ~0ull, ~0ull });
        CHECK(we.size() == 12);
        for (const auto & g : we) { CHECK(g.cores.size() == 8 && g.l3_bytes == (96ull << 20)); }
        CHECK((we[4].cores[0] == core_t{ 64, 65 }) && (we[11].cores[7] == core_t{ 190, 191 }));   // group 1 starts at CPU 64; the last CPU is 191
        const plan_t pw = make_plan(we, 96);
        CHECK(pw.n_groups() == 12 && *std::max_element(pw.cpu.begin(), pw.cpu.end()) == 190);
        // only processor group 0 allowed (Windows 10: a process starts in one group): its 4 CCDs
        const topo_t w0 = from_windows(w.data(), w.size(), 0xffffffffffffffffull);
        CHECK(w0.size() == 4 && w0[3].cores.back() == (core_t{ 62, 63 }));
        // groups 0 and 2 allowed: 8 CCDs, none from group 1
        const topo_t w02 = from_windows(w.data(), w.size(), std::vector<uint64_t>{ ~0ull, 0, ~0ull });
        CHECK(w02.size() == 8 && w02[4].cores[0] == (core_t{ 128, 129 }));
        // one L3 over two processor groups (GroupCount 2): one group of 4 + 4 cores
        std::vector<uint8_t> m;
        for (int j = 0; j < 4; j++) { win_core(m, 3ull << (2 * j), 0); win_core(m, 3ull << (2 * j), 1); }
        win_cache_multi(m, { { 0xffull, 0 }, { 0xffull, 1 } }, 64u << 20);
        const topo_t mt = from_windows(m.data(), m.size(), std::vector<uint64_t>{ ~0ull, ~0ull });
        CHECK(mt.size() == 1 && mt[0].cores.size() == 8 && mt[0].l3_bytes == (64ull << 20) && (mt[0].cores[4] == core_t{ 64, 65 }));
        std::vector<uint8_t> cut = m;
        put(cut, 8 * 48 + 38, 3, 2);                    // GroupCount 3 in a record with room for 2: refused
        CHECK(from_windows(cut.data(), cut.size(), std::vector<uint64_t>{ ~0ull, ~0ull }).empty());
        // a core in group 1 behind no L3 while group 1 is allowed: do not guess
        std::vector<uint8_t> nl = m;
        win_core(nl, 0x300ull, 1);
        CHECK(from_windows(nl.data(), nl.size(), std::vector<uint64_t>{ ~0ull, ~0ull }).empty());
        // 65 L3 groups (more than MAXG): parsed, but no plan
        topo_t big;
        for (int g = 0; g < 65; g++) { group_t gr; gr.cores.push_back({ g }); big.push_back(gr); }
        CHECK(make_plan(big, 65).n_groups() == 0);
        big.pop_back();
        CHECK(make_plan(big, 64).n_groups() == 64);
    }
    // Codex #15: a worker on the second hardware thread of the caller's core is not in the caller's mask
    {
        topo_t s2;
        for (int g = 0; g < 2; g++) {
            group_t gr;
            for (int c = 0; c < 4; c++) { gr.cores.push_back({ g * 4 + c, 8 + g * 4 + c }); }
            s2.push_back(gr);
        }
        for (int nt = 2; nt <= 16; nt++) {
            const plan_t q = make_plan(s2, nt);
            CHECK(q.n_groups() == 2 && !q.caller_cpus.empty() && q.caller_cpus[0] == q.cpu[0]);
            for (int x : q.caller_cpus) { CHECK(std::find(q.cpu.begin() + 1, q.cpu.end(), x) == q.cpu.end()); }
        }
        CHECK((make_plan(s2, 8).caller_cpus == core_t{ 0, 8 }) && (make_plan(s2, 9).caller_cpus == core_t{ 0 }));
        CHECK(make_plan(s2, 9).cpu[8] == 8);           // the ninth thread took CPU 0's sibling
    }
    // Codex #8: llama.cpp's -C / -Cr mask: the plan stays inside it; one CCD in the mask = no split, reason said; workers spread over it
    {
        plan_t q;
        std::vector<int> cpus(15, -1);
        std::vector<int> mask;
        for (int c = 0; c < 32; c++) { if (c % 16 < 12) { mask.push_back(c); } }        // CCD0 whole + 4 cores of CCD1 (Linux numbering)
        CHECK(setup(l2, false, 0, nullptr, 12, q, cpus, mask) == nullptr && q.n_groups() == 2);
        for (int x : q.cpu) { CHECK(std::find(mask.begin(), mask.end(), x) != mask.end()); }
        for (int x : q.caller_cpus) { CHECK(std::find(mask.begin(), mask.end(), x) != mask.end()); }
        CHECK((q.threads == std::vector<int>{ 8, 4 }));
        const std::vector<int> ccd0 = { 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 };
        std::vector<int> c2(7, -1);
        CHECK(std::string(setup(l2, false, 0, nullptr, 8, q, c2, ccd0)) == "llama.cpp's -C / -Cr mask covers one L3 cache group" && !q.n_groups());
        CHECK((c2 == std::vector<int>(7, -1)));
        spread_over(ccd0, c2);
        CHECK((c2 == std::vector<int>{ 1, 2, 3, 4, 5, 6, 7 }));
        std::vector<int> c3 = { 9, -1 };
        spread_over({ 4, 5 }, c3);
        CHECK((c3 == std::vector<int>{ 9, 4 }));         // a pinned worker keeps its CPU; worker 1 -> mask[2 % 2]
        spread_over({}, c3);
        CHECK((c3 == std::vector<int>{ 9, 4 }));
        CHECK((restrict(l2, {}).size() == 2) && restrict(l2, { 40 }).empty());
        CHECK(restrict(l2, { 0, 16, 8 }).size() == 2 && (restrict(l2, { 0, 16, 8 })[0].cores[0] == core_t{ 0, 16 }) && restrict(l2, { 8 })[0].l3_bytes == (32ull << 20));
        // reason order: pin off first, then the plugin's own mask, then efficiency cores (#9: mc_compute.inl reads no topology in these cases)
        CHECK(std::string(setup(t2, true, 4, "off", 16, q, cpus)) == "MOE_CACHE_CPU_PIN=off");
        CHECK(std::string(setup(t2, true, 4, nullptr, 16, q, cpus)).find("already have a CPU mask") != std::string::npos);
        CHECK(std::string(setup(topo_t(), false, 0, nullptr, 16, q, cpus, ccd0)) == "the L3 cache groups could not be read");
    }
    // Codex #8: decode and batch masks are told apart by the pool's thread count (mcargs::role_cpus, as mc_compute.inl calls it)
    {
        using V = std::vector<std::string>;
        const mcargs::server_args a = mcargs::parse_server_args(V{ "s", "-t", "8", "-tb", "16", "-C", "ff", "-Cb", "ff00" }, nullptr, nullptr, nullptr);
        CHECK((mcargs::role_cpus(a, 8, MAXCPU) == std::vector<int>{ 0, 1, 2, 3, 4, 5, 6, 7 }));
        CHECK((mcargs::role_cpus(a, 16, MAXCPU) == std::vector<int>{ 8, 9, 10, 11, 12, 13, 14, 15 }));
        const mcargs::server_args r = mcargs::parse_server_args(V{ "s", "-t", "8", "-Cr", "16-23" }, nullptr, nullptr, nullptr);
        CHECK((mcargs::role_cpus(r, 8, MAXCPU) == std::vector<int>{ 16, 17, 18, 19, 20, 21, 22, 23 }));
        CHECK(mcargs::role_cpus(mcargs::parse_server_args(V{ "s" }, nullptr, nullptr, nullptr), 8, MAXCPU).empty());
        plan_t q;
        std::vector<int> cpus(7, -1);
        CHECK(setup(l2, false, 0, nullptr, 8, q, cpus, mcargs::role_cpus(a, 8, MAXCPU)) != nullptr);    // -C ff = CPUs 0-7 = one CCD
        std::vector<int> c16(15, -1);
        const mcargs::server_args b2 = mcargs::parse_server_args(V{ "s", "-t", "8", "-tb", "16", "-Cb", "ffff" }, nullptr, nullptr, nullptr);
        CHECK(setup(l2, false, 0, nullptr, 16, q, c16, mcargs::role_cpus(b2, 16, MAXCPU)) == nullptr && q.n_groups() == 2);   // batch: CPUs 0-15 = both CCDs
        for (int x : q.cpu) { CHECK(x < 16); }
    }

    // ENGINE-1873 P2: L3 budget and hot-set fill
    {
        bool bad = true;
        CHECK(budget_frac(nullptr, &bad) == 0.80 && !bad && budget_frac("  ") == 0.80);
        CHECK(budget_frac("0.5", &bad) == 0.5 && !bad && budget_frac("0") == 0.0 && budget_frac("2") == 0.95);
        CHECK(budget_frac("-1", &bad) == 0.80 && bad && budget_frac("inf", &bad) == 0.80 && bad && budget_frac("0x0.8p0", &bad) == 0.80 && bad);
        CHECK(budget_frac("8e-1", &bad) == 0.80 && !bad);
        CHECK(budget_frac("x", &bad) == 0.80 && bad && budget_frac("0.6x", &bad) == 0.80 && bad && budget_frac("nan", &bad) == 0.80 && bad);
        const uint64_t MiB = 1ull << 20;
        // 7950X: 2 x 32 MiB, 8 threads each: equal
        const budget_t b7 = make_budget(l2, { 8, 8 }, 0.80);
        CHECK(b7.bytes.size() == 2 && b7.bytes[0] == (uint64_t) (32 * MiB * 0.80) && b7.bytes[0] == b7.bytes[1] && !b7.assumed);
        CHECK(std::abs(b7.share[0] - 0.5) < 1e-9 && b7.total() == 2 * b7.bytes[0]);
        CHECK(describe_budget(b7, 0.80) == "hot-set budget 0.80 x L3: 25.6 + 25.6 MiB (shares 50 / 50 %)");
        // 9950X3D: 96 + 32 MiB, equal threads: 3:1
        const topo_t x3d = from_linux(linux_16c("98304K", "32768K"));
        const budget_t b3 = make_budget(x3d, { 8, 8 }, 0.80);
        CHECK(std::abs(b3.share[0] - 0.75) < 1e-6 && std::abs(b3.share[1] - 0.25) < 1e-6);
        // 9950X3D with 4 threads on the V-Cache CCD and 12 on the other: budget x threads = 1:1
        const budget_t b3t = make_budget(x3d, { 4, 12 }, 0.80);
        CHECK(std::abs(b3t.share[0] - 0.5) < 1e-6);
        // 7900X3D (owner E-501): 6 + 6 cores, 96 + 32 MiB: plan 6 / 6, budget 76.8 + 25.6 MiB, shares 3:1; asymmetric fill puts 3 of 4 equal experts on the V-Cache CCD
        {
            const topo_t t79 = from_linux(linux_7900x3d());
            CHECK(t79.size() == 2 && t79[0].l3_bytes == (96ull << 20) && t79[1].l3_bytes == (32ull << 20));
            CHECK(describe_topo(t79) == "2 L3 groups: 6 cores / 12 CPUs / 96 MiB | 6 cores / 12 CPUs / 32 MiB");
            CHECK((make_plan(t79, 12).threads == std::vector<int>{ 6, 6 }));
            const budget_t b79 = make_budget(t79, { 6, 6 }, 0.80);
            CHECK(std::abs(b79.share[0] - 0.75) < 1e-6 && std::abs(b79.share[1] - 0.25) < 1e-6 && !b79.assumed);
            CHECK(describe_budget(b79, 0.80) == "hot-set budget 0.80 x L3: 76.8 + 25.6 MiB (shares 75 / 25 %)");
            const std::vector<int> a79 = assign_hot({ 10 * MiB, 10 * MiB, 10 * MiB, 10 * MiB }, b79);
            int on0 = 0;
            for (int g : a79) { on0 += g == 0; }
            CHECK(on0 == 3 && std::count(a79.begin(), a79.end(), 1) == 1);
        }
        // unknown size: 32 MiB assumed, said
        std::vector<linux_cpu_t> nosz = linux_7950x();
        for (auto & c : nosz) { c.size = ""; }
        const budget_t bu = make_budget(from_linux(nosz), { 8, 8 }, 0.80);
        CHECK(bu.assumed && bu.bytes[0] == (uint64_t) (32 * MiB * 0.80) && describe_budget(bu, 0.80).find("assumed") != std::string::npos);
        // frac 0: nothing pinned
        const budget_t b0 = make_budget(l2, { 8, 8 }, 0.0);
        CHECK(b0.total() == 0 && b0.share[0] == 0.0);
        std::vector<int> a0 = assign_hot({ MiB, MiB }, b0);
        CHECK((a0 == std::vector<int>{ -1, -1 }));
        // fill: 1 MiB experts on the 7950X: 25 per group (25.6 MiB each), alternating, the rest not hot
        std::vector<uint64_t> sz(60, MiB);
        std::vector<int> a = assign_hot(sz, b7);
        int c0 = 0, c1 = 0, none = 0;
        for (int h : a) { c0 += h == 0; c1 += h == 1; none += h < 0; }
        CHECK(c0 == 25 && c1 == 25 && none == 10 && a[0] == 0 && a[1] == 1 && a[50] == -1);
        // 9950X3D: 3:1 placed, the big group fills to its 76.8 MiB, the small one to 25.6
        std::vector<int> a3 = assign_hot(std::vector<uint64_t>(120, MiB), b3);
        c0 = c1 = 0;
        for (size_t i = 0; i < a3.size(); i++) { c0 += a3[i] == 0; c1 += a3[i] == 1; if (i == 39) { CHECK(c0 == 30 && c1 == 10); } }
        CHECK(c0 == 76 && c1 == 25);
        // one expert bigger than any group: skipped, smaller ones after it still placed; deterministic
        std::vector<int> ab = assign_hot({ 30 * MiB, MiB }, b7);
        CHECK((ab == std::vector<int>{ -1, 0 }) && (assign_hot({ 30 * MiB, MiB }, b7) == ab));
        // EPYC 9684X: 12 x 96 MiB, 8 threads each: equal twelfths
        const budget_t be = make_budget(from_linux(linux_9684x()), std::vector<int>(12, 8), 0.80);
        CHECK(be.bytes.size() == 12 && std::abs(be.share[11] - 1.0 / 12) < 1e-9 && be.total() == 12 * (uint64_t) (96 * MiB * 0.80));
    }

    // ENGINE-1873 P3b: a home in range wins, -1 or out of range = by address; every task once, ascending
    {
        std::vector<char> mem((size_t) 64 << 20);
        auto mat = [&](int e) { return (const void *) (mem.data() + (size_t) e * (256 << 10)); };
        const std::vector<int> hm = { -1, 1, 0, 5, -3, 1, -1, 0 };
        pin_tasks_home(8, 2, [&](int i) { return mat(i); }, [&](int i) { return hm[(size_t) i]; }, out);
        std::vector<int> got;
        for (int g = 0; g < 2; g++) { CHECK(std::is_sorted(out[g].begin(), out[g].end())); got.insert(got.end(), out[g].begin(), out[g].end()); }
        std::sort(got.begin(), got.end());
        CHECK((got == std::vector<int>{ 0, 1, 2, 3, 4, 5, 6, 7 }));
        auto in = [&](int g, int i) { return std::find(out[g].begin(), out[g].end(), i) != out[g].end(); };
        CHECK(in(1, 1) && in(0, 2) && in(1, 5) && in(0, 7));
        for (int i : { 0, 3, 4, 6 }) { CHECK(in(home_group(mat(i), 2), i)); }
        std::vector<int> ref[MAXG];
        pin_tasks(8, 2, [&](int i) { return mat(i); }, ref);
        pin_tasks_home(8, 2, [&](int i) { return mat(i); }, [](int) { return -1; }, out);
        CHECK(out[0] == ref[0] && out[1] == ref[1]);              // no homes = exactly pin_tasks
    }

    // ENGINE-1873 P4: hot / shared lists, visit order, guard
    {
        std::vector<char> mem((size_t) 64 << 20);
        auto mat = [&](int e) { return (const void *) (mem.data() + (size_t) e * (256 << 10)); };
        const std::vector<int> hm = { -1, 1, 0, 5, -1, 1 };
        pin_tasks_hotcold(6, 2, [&](int i) { return mat(i); }, [&](int i) { return hm[(size_t) i]; }, out);
        CHECK((out[0] == std::vector<int>{ 2 }) && (out[1] == std::vector<int>{ 1, 5 }));
        std::vector<int> got = out[2];
        got.insert(got.end(), out[3].begin(), out[3].end());
        std::sort(got.begin(), got.end());
        CHECK((got == std::vector<int>{ 0, 3, 4 }));
        for (int i : { 0, 3, 4 }) { CHECK(std::find(out[2 + home_group(mat(i), 2)].begin(), out[2 + home_group(mat(i), 2)].end(), i) != out[2 + home_group(mat(i), 2)].end()); }
        // order: off = groups h, h+1, ...; on = own hot, own shared, others' shared, others' hot
        CHECK(list_at(false, 3, 1, 0) == 1 && list_at(false, 3, 1, 1) == 2 && list_at(false, 3, 1, 2) == 0 && list_at(false, 3, 1, 3) == -1);
        std::vector<int> ord;
        for (int k = 0; list_at(true, 3, 1, k) >= 0; k++) { ord.push_back(list_at(true, 3, 1, k)); }
        CHECK((ord == std::vector<int>{ 1, 4, 5, 3, 2, 0 }));
        CHECK(!steal_hot_ok(16, 8) && steal_hot_ok(17, 8) && !steal_hot_ok(2, 0) && steal_hot_ok(3, 0));
    }

    // ENGINE-1873 P7: the groups outside llama.cpp's mask (EPYC 9684X, 12 groups)
    {
        const topo_t e = from_linux(linux_9684x());
        std::vector<int> m0;
        for (int c = 0; c < 8; c++) { m0.push_back(c); m0.push_back(96 + c); }   // group 0 (cores 0-7 with their siblings)
        const topo_t r = outside(e, m0);
        CHECK(r.size() == 11 && r[0].cores[0][0] == 8);
        CHECK(outside(e, { 3 }).size() == 11 && outside(e, { 3, 200 }).size() == 11);   // one CPU touches its group; a CPU past the end touches none
        CHECK(outside(e, {}).size() == 12);
        std::vector<int> allc;
        for (int c = 0; c < 192; c++) { allc.push_back(c); }
        CHECK(outside(e, allc).empty());                       // every group touched (review F27e: a -C mask over all groups = no split)
        std::vector<int> wa;
        for (const auto & g : r) { for (const auto & c : g.cores) { wa.insert(wa.end(), c.begin(), c.end()); } }
        plan_t q;
        std::vector<int> cpus(87, -1);
        CHECK(setup(e, false, 0, nullptr, 88, q, cpus, wa) == nullptr && q.n_groups() == 11);
        for (int x : q.cpu) { CHECK(std::find(m0.begin(), m0.end(), x) == m0.end()); }
        CHECK(outside(l2, { 0 }).size() == 1 && outside(l2, { 0 })[0].cores[0][0] == 8);   // 7950X: one group left (no split possible inside it)
    }

    // MOE_CACHE_CCD_SPLIT words
    CHECK(split_mode(nullptr, SPLIT_PINNED) == SPLIT_PINNED && split_mode("", SPLIT_PINNED) == SPLIT_PINNED && split_mode("  ", SPLIT_LOAD) == SPLIT_LOAD);
    CHECK(split_mode("0", SPLIT_PINNED) == SPLIT_OFF && split_mode("off", SPLIT_PINNED) == SPLIT_OFF && split_mode(" No ", SPLIT_PINNED) == SPLIT_OFF);
    CHECK(split_mode("1", SPLIT_OFF) == SPLIT_PINNED && split_mode("on", SPLIT_OFF) == SPLIT_PINNED);
    CHECK(split_mode("split", SPLIT_PINNED) == SPLIT_LOAD && split_mode("LOAD", SPLIT_PINNED) == SPLIT_LOAD);
    CHECK(split_mode("Pinned", SPLIT_OFF) == SPLIT_PINNED && split_mode("pin", SPLIT_OFF) == SPLIT_PINNED);

    // MOE_CACHE_HYBRID_PHASE words (ENGINE-1965; critic-2 F1: p_only is P-only, unknown text is off and flagged, never a silent auto)
    {
        bool bad = true;
        CHECK(hybrid_phase_mode(nullptr, HYBRID_OFF, &bad) == HYBRID_OFF && !bad && hybrid_phase_mode("") == HYBRID_OFF && hybrid_phase_mode("off") == HYBRID_OFF);
        CHECK(hybrid_phase_mode("0") == HYBRID_OFF && hybrid_phase_mode(" No ") == HYBRID_OFF && hybrid_phase_mode("false") == HYBRID_OFF);
        CHECK(hybrid_phase_mode("auto") == HYBRID_AUTO && hybrid_phase_mode("PHASE") == HYBRID_AUTO && hybrid_phase_mode("on") == HYBRID_AUTO && hybrid_phase_mode("1") == HYBRID_AUTO);
        CHECK(hybrid_phase_mode("p-only") == HYBRID_P_ONLY && hybrid_phase_mode("p_only") == HYBRID_P_ONLY && hybrid_phase_mode("P_ONLY") == HYBRID_P_ONLY && hybrid_phase_mode("P") == HYBRID_P_ONLY);
        CHECK(hybrid_phase_mode("auot", HYBRID_OFF, &bad) == HYBRID_OFF && bad);
        CHECK(hybrid_phase_mode("p-only", HYBRID_OFF, &bad) == HYBRID_P_ONLY && !bad);
    }
    // v0.4.3 foundations: cross-layer co-activation prefetcher + fused SwiGLU
    {
        mccoact::coact_t ca;
        ca.init(4, 64);
        CHECK(ca.ready());
        for (int i = 0; i < 10; i++) { ca.observe(0, 5, 17); ca.observe(0, 5, 42); ca.observe(0, 9, 17); }
        ca.observe(0, 5, 3);
        int32_t src[2] = { 5, 9 }, pred[4] = {};
        const int np = ca.predict(0, src, 2, pred, 2);
        CHECK(np == 2 && pred[0] == 17 && pred[1] == 42);
        CHECK(ca.predict(99, src, 2, pred, 2) == 0);   // out-of-range layer safe

        float g[4] = { 0.0f, 1.0f, -1.0f, 2.5f }, u[4] = { 2.0f, 3.0f, -4.0f, 0.5f }, out[4] = {};
        mcglufuse::swiglu_f32_scalar(4, out, g, u);
        mcglufuse::swiglu_f32_inplace(4, g, u);
        for (int i = 0; i < 4; i++) { CHECK(out[i] == g[i]); }
        CHECK(out[0] == 0.0f);
        // Verify AVX2/AVX-512 fast SwiGLU accuracy vs exact scalar across 131 elements (tail + full vectors)
        {
            std::vector<float> vg(131), vu(131), vref(131), vfast(131);
            for (size_t i = 0; i < 131; i++) {
                vg[i] = -10.0f + 20.0f * (float) i / 130.0f;
                vu[i] = std::sin((float) i * 0.3f) * 2.0f;
            }
            mcglufuse::swiglu_f32_scalar(131, vref.data(), vg.data(), vu.data());
            mcglufuse::swiglu_f32_fast(131, vfast.data(), vg.data(), vu.data());
            float max_err = 0.0f;
            for (size_t i = 0; i < 131; i++) {
                const float e = std::fabs(vref[i] - vfast[i]);
                if (e > max_err) { max_err = e; }
            }
            CHECK(max_err < 1e-4f);
            // Regression test (adverse review): extreme positive/negative gates must never produce -inf or -0.0f
            const float eg[4] = { 89.0f, 120.0f, -89.0f, -120.0f };
            const float eu[4] = { 1.0f, 2.0f, 1.0f, 2.0f };
            float eref[4] = {}, efast[4] = {};
            mcglufuse::swiglu_f32_scalar(4, eref, eg, eu);
            mcglufuse::swiglu_f32_fast(4, efast, eg, eu);
            for (int i = 0; i < 4; i++) {
                CHECK(std::isfinite(efast[i]) && std::fabs(eref[i] - efast[i]) < 1e-3f);
            }
        }

        // v0.4.3 GPU L2 / Infinity Cache detection (AMD RDNA 3/4 + NVIDIA Ada/Blackwell vs legacy)
        const auto g_xtx = mcgpucache::detect_gpu_l2("AMD Radeon RX 7900 XTX");
        CHECK(g_xtx.l2_mib == 96 && g_xtx.hot_slab_mib == 72);
        const auto g_9070 = mcgpucache::detect_gpu_l2("AMD Radeon RX 9070 XT");
        CHECK(g_9070.l2_mib == 64 && g_9070.hot_slab_mib == 48);
        const auto g_4090 = mcgpucache::detect_gpu_l2("NVIDIA GeForce RTX 4090");
        CHECK(g_4090.l2_mib == 72 && g_4090.hot_slab_mib == 54);
        const auto g_v100 = mcgpucache::detect_gpu_l2("Tesla V100-SXM2-16GB");
        CHECK(g_v100.l2_mib == 6 && g_v100.hot_slab_mib == 0);
        const auto g_ov = mcgpucache::detect_gpu_l2("Unknown GPU", 128);
        CHECK(g_ov.l2_mib == 128 && g_ov.hot_slab_mib == 96);

        // v0.4.3 confidence-gated top-K pruning + self-speculative draft_k hook
        {
            const int32_t ids[6] = { 10, 20, 30, 40, 50, 60 };
            const float   wts[6] = { 0.45f, 0.30f, 0.12f, 0.08f, 0.03f, 0.02f };
            const uint8_t res[6] = { 1, 1, 1, 0, 1, 0 }; // expert 40 (0.08) is cold, 50 (0.03) is resident, 60 (0.02) is cold
            uint8_t keep[6] = {};
            mcprune::cfg_t pc;
            pc.min_w = 0.04f; pc.cold_w = 0.09f; pc.min_k = 2;
            const int d1 = mcprune::decide_token(ids, wts, res, 6, 1, pc, keep);
            CHECK(d1 == 3 && keep[0] && keep[1] && keep[2] && !keep[3] && !keep[4] && !keep[5]);
            // Self-speculative draft_k=2 caps n_tok==1 to top 2, leaves n_tok==4 verify full!
            mcprune::cfg_t dc; dc.draft_k = 2; dc.min_k = 2;
            CHECK(mcprune::decide_token(ids, nullptr, nullptr, 6, 1, dc, keep) == 4 && keep[0] && keep[1] && !keep[2]);
            CHECK(mcprune::decide_token(ids, nullptr, nullptr, 6, 4, dc, keep) == 0 && keep[5]);
        }
        // v0.4.3 clean-room SSD expert predictors: token-ID lexical map + lookahead router (L -> L+1/L+2)
        {
            mclookahead::token_expert_map_t tm;
            tm.init(256, 12);
            const int32_t e_a[2] = { 7, 19 };
            for (int i = 0; i < 5; i++) { tm.observe(1024, 2, e_a, 2); }
            const int32_t e_b[1] = { 19 };
            tm.observe(1024, 2, e_b, 1);
            int32_t pout[4] = {};
            std::vector<uint8_t> res(32, 0);
            res[19] = 1; // 19 is already resident; predictor should return cold expert 7
            CHECK(tm.predict(1024, 2, pout, 2) == 2 && pout[0] == 19 && pout[1] == 7);
            CHECK(tm.predict(1024, 2, pout, 2, res.data(), 32) == 1 && pout[0] == 7);
            CHECK(tm.predict(1024, 15, pout, 2) == 0); // past max_lexical_layer

            // Lookahead router dot-product top-K with resident filtering
            const int d = 16, ne = 6;
            std::vector<float> h(d, 1.0f), rw(d * ne, 0.0f);
            for (int e = 0; e < ne; e++) {
                for (int j = 0; j < d; j++) { rw[(size_t) e * d + j] = (float) (e + 1); }
            }
            uint8_t rmask[6] = { 0, 0, 0, 0, 0, 1 }; // expert 5 (highest score) is already resident
            int32_t lout[2] = {};
            CHECK(mclookahead::predict_from_router_f32(h.data(), rw.data(), d, ne, lout, 2, rmask) == 2);
            CHECK(lout[0] == 4 && lout[1] == 3);
        }
    }
#if defined(__linux__)
    // v0.4.3 foundation: zero-dep Linux io_uring batched reader (bit-identical to pread, graceful fallback)
    {
        char tmpl[] = "/tmp/njae_uring_test_XXXXXX";
        int tfd = mkstemp(tmpl);
        CHECK(tfd >= 0);
        if (tfd >= 0) {
            // Codex #13: encode both page index and within-page offset so every page is globally unique
            const int n_pages = 24; // >16 to exercise ring wrap across a 16-entry SQ
            std::vector<uint8_t> ref((size_t) n_pages * 4096);
            for (int pg = 0; pg < n_pages; pg++) {
                for (int off = 0; off < 4096; off++) {
                    ref[(size_t) pg * 4096 + (size_t) off] = (uint8_t) (((pg * 73) ^ (off * 37 + (off >> 8) * 19 + 11)) & 0xFF);
                }
            }
            CHECK(write(tfd, ref.data(), ref.size()) == (ssize_t) ref.size());
            mcuring::ring_t ring;
            const bool uring_ok = ring.init(16);
            std::vector<std::vector<uint8_t>> bufs((size_t) n_pages, std::vector<uint8_t>(4096, 0));
            std::vector<mcuring::req_t> reqs((size_t) n_pages);
            for (int i = 0; i < n_pages; i++) {
                const int pg = (i * 7 + 3) % n_pages; // permuted non-sequential offsets
                reqs[(size_t) i] = { bufs[(size_t) i].data(), 4096, (uint64_t) pg * 4096u, -1 };
            }
            CHECK(ring.read_batch(tfd, reqs.data(), n_pages) == n_pages);
            for (int i = 0; i < n_pages; i++) {
                const int pg = (i * 7 + 3) % n_pages;
                CHECK(reqs[(size_t) i].res == 4096);
                CHECK(memcmp(bufs[(size_t) i].data(), ref.data() + (size_t) pg * 4096, 4096) == 0);
            }
            // Explicit pread fallback verification on distinct pages
            std::vector<uint8_t> fb0(4096, 0), fb1(4096, 0);
            mcuring::req_t fbreqs[2] = { { fb0.data(), 4096, 4096u * 5u, -1 }, { fb1.data(), 4096, 4096u * 19u, -1 } };
            CHECK(mcuring::ring_t::read_batch_pread(tfd, fbreqs, 2) == 2);
            CHECK(memcmp(fb0.data(), ref.data() + 4096u * 5u, 4096) == 0);
            CHECK(memcmp(fb1.data(), ref.data() + 4096u * 19u, 4096) == 0);
#if MCURING_LINUX
            // ENGINE-2062 critic-3 finding 1: an io_uring_enter error while reaping must not return with an accepted read still in flight (the caller
            // reads a failed job again into the same buffer). A pipe read stays in flight until a writer thread feeds it 80 ms later; the reap enter
            // fails (injected): read_batch must still wait for that completion, hand back its result, and only then close the ring.
            if (uring_ok) {
                int pfd[2];
                CHECK(pipe(pfd) == 0);
                static int submits, reap_fails, nowait_enters;
                submits = 0; reap_fails = 0; nowait_enters = 0;
                mcuring::ring_t r2;
                CHECK(r2.init(8));
                r2.enter_hook = [](int fd_, unsigned to_submit, unsigned min_complete, unsigned flags) -> int {
                    if (to_submit > 0) {            // submit without waiting, so the reap loop is reached with the read still in flight
                        submits++;
                        return (int) syscall(__NR_io_uring_enter, fd_, to_submit, 0u, flags, nullptr, 0);
                    }
                    if (min_complete == 0) {        // the poll's no-wait enter: run it for real (it returns at once)
                        nowait_enters++;
                        return (int) syscall(__NR_io_uring_enter, fd_, 0u, 0u, flags, nullptr, 0);
                    }
                    reap_fails++;
                    errno = EIO;
                    return -1;
                };
                std::vector<uint8_t> pb(4096, 0);
                mcuring::req_t preq = { pb.data(), 64, 0, -1 };
                std::atomic<bool> written{false};
                std::thread wr([&] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    uint8_t msg[64];
                    for (int i = 0; i < 64; i++) { msg[i] = (uint8_t) (i * 5 + 1); }
                    written = true;
                    CHECK(write(pfd[1], msg, sizeof(msg)) == (ssize_t) sizeof(msg));
                });
                const int okn = r2.read_batch(pfd[0], &preq, 1);
                const bool after_write = written.load();
                wr.join();
                CHECK(submits == 1 && reap_fails == 1);          // the reap enter failed once (injected), then the CQ ring was polled with enter(0, 0) calls
                CHECK(nowait_enters >= 1);                       // critic-3 re-check: the poll enters the kernel (task_work completions), not only sched_yield
                CHECK(after_write);                              // read_batch did not return before the read could complete
                CHECK(okn == 1 && preq.res == 64 && pb[0] == 1 && pb[63] == (uint8_t) (63 * 5 + 1));
                CHECK(!r2.ready() && !r2.abandoned);             // the ring is closed after the error, once nothing is in flight (not abandoned)
                close(pfd[0]); close(pfd[1]);
                printf("mc_uring reap error: PASS (in-flight read waited for, then the ring closed)\n");
            }
            // ENGINE-2062 (main, after critic-commit-1 on ba3205f2): a read that NEVER completes after an io_uring error must not stop the process and must
            // not leave the caller's memory to the kernel: read_batch gives up after stall_s, the ring is abandoned (never torn down), io_uring turns off,
            // the request keeps res -1, and a late completion lands in the ring's own buffer, not in the caller's.
            if (uring_ok) {
                int pfd[2];
                CHECK(pipe(pfd) == 0);
                auto * r3 = new mcuring::ring_t();      // leaked on purpose, as an abandoned ring is in a real run
                CHECK(r3->init(8));
                r3->stall_s = 0.2;
                r3->enter_hook = [](int fd_, unsigned to_submit, unsigned min_complete, unsigned flags) -> int {
                    if (to_submit > 0) { return (int) syscall(__NR_io_uring_enter, fd_, to_submit, 0u, flags, nullptr, 0); }
                    if (min_complete == 0) { return (int) syscall(__NR_io_uring_enter, fd_, 0u, 0u, flags, nullptr, 0); }
                    errno = EIO;
                    return -1;
                };
                std::vector<uint8_t> mine(64, 0);
                mcuring::req_t q = { mine.data(), 64, 0, -1 };
                const auto t0 = std::chrono::steady_clock::now();
                const int okn = r3->read_batch(pfd[0], &q, 1);
                const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                CHECK(okn == 0 && q.res == -1);                              // the caller reads it itself
                CHECK(took >= 0.2 && took < 5.0);                             // it gave up after stall_s, it did not hang or stop the process
                CHECK(r3->abandoned && !r3->ready() && mcuring::uring_off().load());
                CHECK(r3->fd >= 0 && r3->bounce != nullptr);                  // nothing torn down or freed
                mcuring::ring_t r4;                                           // every other ring is off too
                CHECK(r4.init(8) && !r4.ready());
                uint8_t msg[64];
                for (int i = 0; i < 64; i++) { msg[i] = (uint8_t) (i + 7); }
                CHECK(write(pfd[1], msg, sizeof(msg)) == (ssize_t) sizeof(msg));
                for (int i = 0; i < 20; i++) {                                // let the late completion run
                    (void) syscall(__NR_io_uring_enter, r3->fd, 0u, 0u, IORING_ENTER_GETEVENTS, nullptr, 0);
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                bool untouched = true;
                for (uint8_t b : mine) { untouched = untouched && b == 0; }
                CHECK(untouched);                                             // the late read did not write the caller's memory
                CHECK(std::memcmp(r3->bounce, msg, 64) == 0);                 // it landed in the abandoned ring's own buffer
                mcuring::uring_off().store(false);                            // the later checks in this file use io_uring again
                {   // the bounce buffers of all rings together stay under kBounceTotal: a ring that would go over reads with pread (same bytes)
                    const size_t before = mcuring::bounce_total().load();
                    mcuring::bounce_total().fetch_add(mcuring::kBounceTotal);     // as if other threads held the whole cap
                    mcuring::ring_t r5;
                    CHECK(r5.init(8) && r5.ready());
                    std::vector<uint8_t> src(4096), got(4096, 0);
                    for (size_t i = 0; i < src.size(); i++) { src[i] = (uint8_t) (i * 3 + 1); }
                    char ft[] = "/tmp/mc_uring_capXXXXXX";
                    const int cfd = mkstemp(ft);
                    CHECK(cfd >= 0 && write(cfd, src.data(), src.size()) == (ssize_t) src.size());
                    mcuring::req_t cq = { got.data(), 4096, 0, -1 };
                    CHECK(r5.read_batch(cfd, &cq, 1) == 1 && cq.res == 4096 && got == src);
                    CHECK(r5.bounce == nullptr && r5.bounce_cap == 0);            // it read with pread, no buffer was taken
                    mcuring::bounce_total().fetch_sub(mcuring::kBounceTotal);
                    CHECK(mcuring::bounce_total().load() == before);
                    close(cfd); unlink(ft);
                }
                close(pfd[1]);
                printf("mc_uring stall after an error: PASS (ring abandoned in %.2f s, no stop, caller memory untouched)\n", took);
            }
#endif
            printf("mc_uring read_batch: PASS (backend=%s, pages=%d, wrap+fallback verified)\n",
                   uring_ok ? "io_uring" : "pread-fallback", n_pages);
            close(tfd);
            unlink(tmpl);
        }
    }
#endif

#if defined(__linux__)
    // the running machine: whatever it is, the groups partition the CPUs this process may use; the caller's mask comes back
    const topo_t here = read_topology();
    cpu_set_t before, after;
    CHECK(sched_getaffinity(0, sizeof(before), &before) == 0);
    size_t cpus = 0;
    for (const auto & g : here) { for (const auto & c : g.cores) { cpus += c.size(); } }
    CHECK(here.empty() || cpus == (size_t) CPU_COUNT(&before));
    printf("this machine: %zu L3 group(s), %zu CPUs\n", here.size(), cpus);
    {
        thread_mask_t m;
        for (int c = 0; c < CPU_SETSIZE; c++) { if (CPU_ISSET(c, &before)) { m.bind({ c }); break; } }
        CHECK(sched_getaffinity(0, sizeof(after), &after) == 0 && CPU_COUNT(&after) == 1);
    }
    CHECK(sched_getaffinity(0, sizeof(after), &after) == 0 && CPU_EQUAL(&before, &after));
#endif
#if defined(_WIN32)
    const topo_t here = read_topology();
    const plan_t hp = make_plan(here, 16);
    printf("this machine: %zu L3 group(s); %s\n", here.size(), describe(hp).c_str());
    CHECK(!here.empty());
#endif
    // v0.4.3: hugepage mode parsing and allocation, datacenter GPU L2 detection and XCD tile swizzle
    {
        // 1. Hugepage mode parsing
        CHECK(plat::parse_hugepage_mode("off", true) == plat::hugepage_mode_t::OFF);
        CHECK(plat::parse_hugepage_mode("thp", false) == plat::hugepage_mode_t::THP);
        CHECK(plat::parse_hugepage_mode("2m", false) == plat::hugepage_mode_t::HUGETLB_2M);
        CHECK(plat::parse_hugepage_mode("1g", false) == plat::hugepage_mode_t::HUGETLB_1G);
        CHECK(plat::parse_hugepage_mode("auto", false) == plat::hugepage_mode_t::AUTO);
        CHECK(plat::parse_hugepage_mode(nullptr, true) == plat::hugepage_mode_t::THP);
        CHECK(plat::parse_hugepage_mode(nullptr, false) == plat::hugepage_mode_t::OFF);

        // 4. Datacenter GPU L2/MALL detection & AMD CDNA 3/4 XCD swizzle bijectivity
        const auto mi300 = mcgpucache::detect_gpu_l2("AMD Instinct MI300X (gfx942)");
        CHECK(mi300.l2_mib == 256 && mi300.xcd_count == 8 && mi300.nontemporal_cold);
        const auto b200 = mcgpucache::detect_gpu_l2("NVIDIA B200");
        CHECK(b200.l2_mib == 126 && b200.xcd_count == 1 && b200.nontemporal_cold);
        const auto rx9070 = mcgpucache::detect_gpu_l2("AMD Radeon RX 9070 XT");
        CHECK(rx9070.l2_mib == 64 && rx9070.nontemporal_cold);

        const int tm = 17, tn = 13, tot = tm * tn;
        std::vector<int> seen(tot, 0);
        for (int pid = 0; pid < tot; ++pid) {
            const auto t = mcgpucache::swizzle_xcd_pid(pid, tm, tn, 8, 4);
            CHECK(t.tile_m >= 0 && t.tile_m < tm && t.tile_n >= 0 && t.tile_n < tn);
            seen[(size_t) (t.tile_m * tn + t.tile_n)]++;
        }
        for (int v : seen) { CHECK(v == 1); } // exact bijection

    }

    if (!fails) { printf("ccd_test OK\n"); }
    return fails ? 1 : 0;
}
