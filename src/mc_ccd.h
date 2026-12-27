// DECODE-923 / ENGINE-1767 (MOE_CACHE_CCD_SPLIT, default pinned; split_mode below): CPU core groups by L3 cache (the two CCDs of a Ryzen 7950X) for the expert executor.
// Parsing and planning are pure functions (tests/ccd_test.cpp, fixtures for both systems); only read_topology() and thread_mask_t touch the OS.
// A machine with one L3 group, or one this cannot read, gets no plan: the executor then runs exactly as without the setting.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "mc_env.h"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace mcccd {

constexpr int MAXG = 16;          // more L3 groups than this: no split
constexpr int MAXCPU = 1024;

typedef std::vector<int> core_t;                       // logical CPUs of one physical core, lowest first
struct group_t { std::vector<core_t> cores; };         // physical cores behind one L3, ordered by first CPU
typedef std::vector<group_t> topo_t;                   // ordered by first CPU

// "0-7,16-23" (the sysfs cpu list format)
inline std::vector<int> parse_list(const std::string & s) {
    std::vector<int> out;
    size_t i = 0;
    auto digit = [&](size_t k) { return k < s.size() && s[k] >= '0' && s[k] <= '9'; };
    auto num = [&] { int v = 0; while (digit(i)) { v = std::min(v * 10 + (s[i] - '0'), 1 << 20); i++; } return v; };
    while (i < s.size()) {
        if (!digit(i)) { i++; continue; }
        const int a = num();
        int b = a;
        if (i < s.size() && s[i] == '-') { i++; if (digit(i)) { b = num(); } }
        for (int c = a; c <= b && c < MAXCPU; c++) { out.push_back(c); }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// one entry per usable logical CPU: the L3 and sibling lists as sysfs prints them
struct linux_cpu_t { int cpu; std::string l3; std::string siblings; std::string level = "3"; };   // level: cache/index3/level

inline topo_t from_linux(const std::vector<linux_cpu_t> & cpus) {
    std::map<std::string, std::map<int, core_t>> g;      // L3 list -> first sibling -> usable CPUs of that core
    for (const auto & c : cpus) {
        const std::vector<int> l3 = parse_list(c.l3);
        if (l3.empty() || atoi(c.level.c_str()) != 3) {
            return topo_t();                             // a CPU with no L3 information: do not guess
        }
        std::string key;
        for (int x : l3) { key += std::to_string(x) + ","; }
        const std::vector<int> sib = parse_list(c.siblings);
        g[key][sib.empty() ? c.cpu : sib[0]].push_back(c.cpu);
    }
    topo_t out;
    for (auto & kv : g) {
        group_t gr;
        for (auto & core : kv.second) {
            std::sort(core.second.begin(), core.second.end());
            gr.cores.push_back(core.second);
        }
        std::sort(gr.cores.begin(), gr.cores.end());
        out.push_back(gr);
    }
    std::sort(out.begin(), out.end(), [](const group_t & a, const group_t & b) { return a.cores[0][0] < b.cores[0][0]; });
    return out;
}

// the buffer of GetLogicalProcessorInformationEx(RelationAll, ...), read by byte offsets (the same on every x64 / arm64 Windows; checked against
// <windows.h> below), so the parser runs in the Linux tests too. `allowed` = CPU mask of processor group 0 the caller may use.
// Anything in another processor group (more than 64 CPUs) gives no topology.
inline topo_t from_windows(const uint8_t * buf, size_t len, uint64_t allowed) {
    auto u16 = [](const uint8_t * p) { uint16_t v; memcpy(&v, p, 2); return v; };
    auto u32 = [](const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; };
    auto u64 = [](const uint8_t * p) { uint64_t v; memcpy(&v, p, 8); return v; };
    std::vector<uint64_t> l3, cores;
    for (size_t off = 0; off + 8 <= len;) {
        const uint8_t * r = buf + off;
        const uint32_t rel = u32(r), size = u32(r + 4);
        if (size < 8 || size > len - off) {
            return topo_t();
        }
        if (rel == 0 && size >= 48) {                    // RelationProcessorCore: GroupCount at 30, GROUP_AFFINITY at 32
            if (u16(r + 40) != 0) { return topo_t(); }
            cores.push_back(u64(r + 32));
        } else if (rel == 2 && size >= 56 && r[8] == 3) {   // RelationCache, level 3: GroupCount at 38, GROUP_AFFINITY at 40
            if (u16(r + 38) > 1 || u16(r + 48) != 0) { return topo_t(); }
            l3.push_back(u64(r + 40));
        }
        off += size;
    }
    std::sort(l3.begin(), l3.end(), [](uint64_t a, uint64_t b) { return (a & (~a + 1)) < (b & (~b + 1)); });
    l3.erase(std::unique(l3.begin(), l3.end()), l3.end());
    uint64_t covered = 0, seen = 0;
    topo_t out;
    for (uint64_t m : l3) {
        if (m & seen) { return topo_t(); }               // overlapping L3 masks: not a layout this understands
        seen |= m;
        group_t g;
        for (uint64_t c : cores) {
            if ((c & m) == 0) { continue; }
            core_t core;
            for (int b = 0; b < 64; b++) {
                if ((c & m & allowed) >> b & 1) { core.push_back(b); }
            }
            covered |= c & m;
            if (!core.empty()) { g.cores.push_back(core); }
        }
        if (!g.cores.empty()) {
            std::sort(g.cores.begin(), g.cores.end());
            out.push_back(g);
        }
    }
    if ((allowed & ~covered) != 0 && !out.empty()) { return topo_t(); }   // a usable CPU behind no L3: do not guess
    std::sort(out.begin(), out.end(), [](const group_t & a, const group_t & b) { return a.cores[0][0] < b.cores[0][0]; });
    return out;
}

// n compute threads over the groups: one per physical core, taking the groups in turn, then the second hardware threads. Thread 0 is the caller.
struct plan_t {
    std::vector<int> cpu;          // per thread: the logical CPU it is pinned to
    std::vector<int> group;        // per thread: its L3 group
    std::vector<int> threads;      // per group: how many threads
    std::vector<int> caller_cpus;  // the hardware threads of the caller's own core (the first core of its group; no worker is put there before the second pass)
    bool pin_experts = false;      // ENGINE-1767: tasks go to the group that owns their matrix (pin_tasks), not by load (split_tasks)
    int n_groups() const { return (int) threads.size(); }
};

// empty plan (n_groups() == 0): fewer than two groups, too many, fewer threads than groups, or more threads than CPUs
inline plan_t make_plan(const topo_t & t, int n) {
    plan_t p;
    const int ng = (int) t.size();
    if (ng < 2 || ng > MAXG || n < ng) {
        return p;
    }
    std::vector<int> cpu, group;
    for (size_t sib = 0; (int) cpu.size() < n; sib++) {
        bool any = false;
        size_t most = 0;
        for (const auto & g : t) { most = std::max(most, g.cores.size()); }
        for (size_t c = 0; c < most && (int) cpu.size() < n; c++) {
            for (int g = 0; g < ng && (int) cpu.size() < n; g++) {
                if (c < t[(size_t) g].cores.size() && sib < t[(size_t) g].cores[c].size()) {
                    cpu.push_back(t[(size_t) g].cores[c][sib]);
                    group.push_back(g);
                    any = true;
                }
            }
        }
        if (!any) {
            return p;
        }
    }
    p.cpu = cpu;
    p.group = group;
    p.threads.assign((size_t) ng, 0);
    for (int g : group) { p.threads[(size_t) g]++; }
    for (int x : p.threads) {
        if (x == 0) { return plan_t(); }
    }
    p.caller_cpus = t[(size_t) group[0]].cores[0];
    return p;
}

// the decision at pool creation. nullptr: split on (plan filled, `cpus` replaced by the workers' CPUs); otherwise why today's placement stays (`cpus` untouched)
inline const char * setup(const topo_t & topo, bool have_cpu_mask, int ecore_workers, const char * cpu_pin_env, int n, plan_t & plan, std::vector<int> & cpus) {
    plan = plan_t();
    if (have_cpu_mask) { return "the threads already have a CPU mask"; }
    if (ecore_workers > 0) { return "efficiency cores are in use"; }
    if (mcenv::is_off(cpu_pin_env)) { return "MOE_CACHE_CPU_PIN=off"; }
    plan = make_plan(topo, n);
    if (!plan.n_groups()) {
        return topo.empty() ? "the L3 cache groups could not be read" : topo.size() < 2 ? "this process sees one L3 cache group" : "the thread count does not fit the L3 groups";
    }
    cpus.assign(plan.cpu.begin() + 1, plan.cpu.end());
    return nullptr;
}

// which group computes each task: in task order (ready experts come first), the group that would finish it first by weight per thread.
// Deterministic, so the same op splits the same way. out[g] = task indices of group g, ascending.
inline void split_tasks(const int * weight, int n_tasks, const std::vector<int> & threads, std::vector<int> * out) {
    const int ng = (int) threads.size();
    int64_t load[MAXG] = {};
    for (int g = 0; g < ng; g++) { out[g].clear(); }
    for (int i = 0; i < n_tasks; i++) {
        int best = 0;
        for (int g = 1; g < ng; g++) {
            // (load[g] + w) / threads[g] < (load[best] + w) / threads[best]
            if ((load[g] + weight[i]) * threads[(size_t) best] < (load[best] + weight[i]) * threads[(size_t) g]) { best = g; }
        }
        load[best] += weight[i];
        out[best].push_back(i);
    }
}

// ENGINE-1767 (MOE_CACHE_CCD_SPLIT=pinned): the L3 group that owns a weight matrix, from the address of its first row (page number, mixed).
// The same expert lands on the same group token after token, so its rows stay in that group's L3 between tokens; the old split (split_tasks)
// re-balances every op and sends a hot expert to whichever group is lighter, so its rows are read into both L3s over time.
inline int home_group(const void * w, int ng) {
    uint64_t x = (uint64_t) (uintptr_t) w >> 12;
    x *= 0x9E3779B97F4A7C15ull;
    return (int) ((x >> 32) % (uint64_t) ng);
}

// out[g] = task indices whose matrix group g owns, ascending. addr(i) = the first row of task i's matrix. A group with less (or nothing) still
// helps the others after its own chunks run out (mc_pool.inl work()), so an uneven map costs locality, not idle cores.
template <class F>
inline void pin_tasks(int n_tasks, int ng, F addr, std::vector<int> * out) {
    for (int g = 0; g < ng; g++) { out[g].clear(); }
    for (int i = 0; i < n_tasks; i++) { out[home_group(addr(i), ng)].push_back(i); }
}

// MOE_CACHE_CCD_SPLIT: 0 = off (one shared counter, today's placement), 1 = split by load (DECODE-923), 2 = pinned (ENGINE-1767).
// "pinned" / "pin" = 2, "split" / "load" = 1, otherwise the usual switch words (mc_env.h): on = 2 (the faster one), off = 0; unset or blank = def.
enum { SPLIT_OFF = 0, SPLIT_LOAD = 1, SPLIT_PINNED = 2 };
inline int split_mode(const char * v, int def) {
    std::string s = mcenv::trimmed(v);
    for (char & ch : s) ch = (char) tolower((unsigned char) ch);
    if (s.empty()) { return def; }
    if (s == "pinned" || s == "pin") { return SPLIT_PINNED; }
    if (s == "split" || s == "load") { return SPLIT_LOAD; }
    return mcenv::flag_value(s.c_str(), def != SPLIT_OFF) ? SPLIT_PINNED : SPLIT_OFF;
}

inline std::string describe(const plan_t & p) {
    std::string s;
    for (int g = 0; g < p.n_groups(); g++) {
        s += (g ? " | group " : "group ") + std::to_string(g) + " CPUs";
        for (size_t i = 0; i < p.cpu.size(); i++) {
            if (p.group[i] == g) { s += " " + std::to_string(p.cpu[i]); }
        }
    }
    return s;
}

// ---- the running machine ----

#if defined(_WIN32)
static_assert(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache.Level) == 8, "cache record layout");
static_assert(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache.GroupMask) == 40, "cache record layout");
static_assert(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor.GroupMask) == 32, "core record layout");

// the calling thread's affinity: bind() narrows it, the destructor puts the old one back
struct thread_mask_t {
    DWORD_PTR old = 0;
    static uint64_t current() {
        DWORD_PTR proc = 0, sys = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys) || !proc) { return 0; }
        const DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), proc);   // Windows has no getter: set, read the old one, put it back
        if (!prev) { return 0; }
        SetThreadAffinityMask(GetCurrentThread(), prev);
        return (uint64_t) prev;
    }
    void bind(const std::vector<int> & cpus) {
        DWORD_PTR m = 0;
        for (int c : cpus) {
            if (c >= 0 && c < 64) { m |= (DWORD_PTR) 1 << c; }
        }
        if (m) { old = SetThreadAffinityMask(GetCurrentThread(), m); }
    }
    ~thread_mask_t() {
        if (old) { SetThreadAffinityMask(GetCurrentThread(), old); }
    }
};

inline topo_t read_topology() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    if (!len) { return topo_t(); }
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) { return topo_t(); }
    return from_windows(buf.data(), len, thread_mask_t::current());
}
#elif defined(__linux__)
struct thread_mask_t {
    cpu_set_t old;
    bool bound = false;
    void bind(const std::vector<int> & cpus) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpus) {
            if (c >= 0 && c < CPU_SETSIZE) { CPU_SET(c, &set); }
        }
        if (sched_getaffinity(0, sizeof(old), &old) == 0 && sched_setaffinity(0, sizeof(set), &set) == 0) { bound = true; }
    }
    ~thread_mask_t() {
        if (bound) { sched_setaffinity(0, sizeof(old), &old); }
    }
};

inline std::string slurp(const std::string & path) {
    std::string t;
    if (FILE * f = fopen(path.c_str(), "r")) {
        char b[512];
        while (fgets(b, sizeof(b), f)) { t += b; }
        fclose(f);
    }
    return t;
}

// the CPUs the calling thread may use (taskset, cpuset), with their L3 and sibling lists
inline topo_t read_topology() {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) { return topo_t(); }
    std::vector<linux_cpu_t> cpus;
    for (int c = 0; c < CPU_SETSIZE && c < MAXCPU; c++) {
        if (!CPU_ISSET(c, &set)) { continue; }
        const std::string d = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/";
        cpus.push_back({ c, slurp(d + "cache/index3/shared_cpu_list"), slurp(d + "topology/thread_siblings_list"), slurp(d + "cache/index3/level") });
    }
    return from_linux(cpus);
}
#else
struct thread_mask_t {
    void bind(const std::vector<int> &) {}
};
inline topo_t read_topology() { return topo_t(); }
#endif

}  // namespace mcccd
