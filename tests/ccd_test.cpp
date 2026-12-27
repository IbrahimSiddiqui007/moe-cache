// DECODE-923: L3 group parsing (Linux sysfs and Windows buffer fixtures for 1 and 2 groups), thread plan and task split. No ggml, no model.
//   g++ -std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc tests/ccd_test.cpp -o /tmp/ccd_test && /tmp/ccd_test
#include "mc_ccd.h"
#include <numeric>
#include <random>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

using namespace mcccd;

// sysfs as a Ryzen 7950X prints it: CCD0 = CPUs 0-7 + 16-23, CCD1 = 8-15 + 24-31
static std::vector<linux_cpu_t> linux_7950x() {
    std::vector<linux_cpu_t> v;
    for (int c = 0; c < 32; c++) {
        const int core = c % 16;
        v.push_back({ c, core < 8 ? "0-7,16-23\n" : "8-15,24-31\n", std::to_string(core) + "," + std::to_string(core + 16) + "\n" });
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

static void win_cache(std::vector<uint8_t> & b, int level, uint64_t mask, int group = 0, int count = 1) {
    const size_t o = b.size();
    b.resize(o + 56);
    put(b, o, 2, 4); put(b, o + 4, 56, 4); put(b, o + 8, (uint64_t) level, 1); put(b, o + 38, (uint64_t) count, 2); put(b, o + 40, mask, 8); put(b, o + 48, (uint64_t) group, 2);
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
        win_cache(g, 3, 0xffull, 1);                    // a second processor group
        CHECK(from_windows(g.data(), g.size(), 0xffffffffull).empty());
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
    // MOE_CACHE_CCD_SPLIT words
    CHECK(split_mode(nullptr, SPLIT_PINNED) == SPLIT_PINNED && split_mode("", SPLIT_PINNED) == SPLIT_PINNED && split_mode("  ", SPLIT_LOAD) == SPLIT_LOAD);
    CHECK(split_mode("0", SPLIT_PINNED) == SPLIT_OFF && split_mode("off", SPLIT_PINNED) == SPLIT_OFF && split_mode(" No ", SPLIT_PINNED) == SPLIT_OFF);
    CHECK(split_mode("1", SPLIT_OFF) == SPLIT_PINNED && split_mode("on", SPLIT_OFF) == SPLIT_PINNED);
    CHECK(split_mode("split", SPLIT_PINNED) == SPLIT_LOAD && split_mode("LOAD", SPLIT_PINNED) == SPLIT_LOAD);
    CHECK(split_mode("Pinned", SPLIT_OFF) == SPLIT_PINNED && split_mode("pin", SPLIT_OFF) == SPLIT_PINNED);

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
    if (!fails) { printf("ccd_test OK\n"); }
    return fails ? 1 : 0;
}
