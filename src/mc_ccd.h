// DECODE-923 / ENGINE-1767 (MOE_CACHE_CCD_SPLIT, default pinned; split_mode below): CPU core groups by L3 cache (the two CCDs of a Ryzen 7950X) for the expert executor.
// Parsing and planning are pure functions (tests/ccd_test.cpp, fixtures: 7950X, 9950X3D, 9950X3D2, EPYC 9684X, Windows multi-group); only read_topology()
// and thread_mask_t touch the OS. ENGINE-1873: up to 64 L3 groups, Windows processor groups (more than 64 CPUs: CPU id = group * 64 + bit), the L3 size of
// each group (start log), llama.cpp's -C / -Cr mask honoured (restrict), the Windows probe reads affinity without changing it.
// A machine with one L3 group, or one this cannot read, gets no plan: the executor then runs exactly as without the setting.
#pragma once

#include <algorithm>
#include <cmath>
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

constexpr int MAXG = 64;          // more L3 groups than this: no split (ENGINE-1873: was 16; a 2-socket EPYC 9684X has 24)
constexpr int MAXCPU = 2048;      // Windows: 32 processor groups of 64; Linux: CPU_SETSIZE (1024) bounds read_topology

typedef std::vector<int> core_t;                       // logical CPUs of one physical core, lowest first
struct group_t {
    std::vector<core_t> cores;                         // physical cores behind one L3, ordered by first CPU
    uint64_t l3_bytes = 0;                             // ENGINE-1873: the L3 size of this group (0 = not reported)
};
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
struct linux_cpu_t { int cpu; std::string l3; std::string siblings; std::string level = "3"; std::string size = ""; };   // level, size: cache/index3/level, /size

// ENGINE-1873: sysfs cache size "32768K" (also "96M", "1G" or plain bytes); 0 when unreadable
inline uint64_t parse_size(const std::string & s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) { i++; }
    uint64_t v = 0;
    bool any = false;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') { v = std::min<uint64_t>(v * 10 + (uint64_t) (s[i] - '0'), 1ull << 40); i++; any = true; }
    if (!any) { return 0; }
    const char u = i < s.size() ? (char) toupper((unsigned char) s[i]) : 0;
    return u == 'K' ? v << 10 : u == 'M' ? v << 20 : u == 'G' ? v << 30 : v;
}

inline topo_t from_linux(const std::vector<linux_cpu_t> & cpus) {
    std::map<std::string, std::map<int, core_t>> g;      // L3 list -> first sibling -> usable CPUs of that core
    std::map<std::string, uint64_t> sz;                  // L3 list -> its size
    for (const auto & c : cpus) {
        const std::vector<int> l3 = parse_list(c.l3);
        if (l3.empty() || atoi(c.level.c_str()) != 3) {
            return topo_t();                             // a CPU with no L3 information: do not guess
        }
        std::string key;
        for (int x : l3) { key += std::to_string(x) + ","; }
        const std::vector<int> sib = parse_list(c.siblings);
        g[key][sib.empty() ? c.cpu : sib[0]].push_back(c.cpu);
        if (!sz[key]) { sz[key] = parse_size(c.size); }
    }
    topo_t out;
    for (auto & kv : g) {
        group_t gr;
        gr.l3_bytes = sz[kv.first];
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
// <windows.h> below), so the parser runs in the Linux tests too. allowed[g] = CPU mask of processor group g the caller may use (a group past the
// end: none). ENGINE-1873: several processor groups (more than 64 CPUs) are read; a CPU's id is group * 64 + bit, as thread_mask_t and the pool use it.
inline topo_t from_windows(const uint8_t * buf, size_t len, const std::vector<uint64_t> & allowed) {
    auto u16 = [](const uint8_t * p) { uint16_t v; memcpy(&v, p, 2); return v; };
    auto u32 = [](const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; };
    auto u64 = [](const uint8_t * p) { uint64_t v; memcpy(&v, p, 8); return v; };
    auto ids = [](uint64_t mask, int group, std::vector<int> & out) {
        for (int b = 0; b < 64; b++) {
            if (mask >> b & 1) { out.push_back(group * 64 + b); }
        }
    };
    auto ok = [&](int cpu) { const size_t g = (size_t) (cpu / 64); return g < allowed.size() && (allowed[g] >> (cpu % 64) & 1); };
    struct l3_t { std::vector<int> cpus; uint64_t bytes; };
    std::vector<l3_t> l3;
    std::vector<std::vector<int>> cores;
    for (size_t off = 0; off + 8 <= len;) {
        const uint8_t * r = buf + off;
        const uint32_t rel = u32(r), size = u32(r + 4);
        if (size < 8 || size > len - off) {
            return topo_t();
        }
        if (rel == 0 && size >= 48) {                    // RelationProcessorCore: GroupCount at 30 (always 1: a core is in one group), GROUP_AFFINITY at 32
            const int grp = u16(r + 40);
            if (u16(r + 30) > 1 || grp * 64 >= MAXCPU) { return topo_t(); }
            std::vector<int> c;
            ids(u64(r + 32), grp, c);
            cores.push_back(c);
        } else if (rel == 2 && size >= 56 && r[8] == 3) {   // RelationCache, level 3: CacheSize at 12, GroupCount at 38, GROUP_AFFINITY[GroupCount] at 40 (16 bytes each)
            const int cnt = std::max<int>(1, u16(r + 38));   // GroupCount 0: older Windows, one mask
            if ((size_t) 40 + 16 * (size_t) cnt > size) { return topo_t(); }
            l3_t c;
            c.bytes = u32(r + 12);
            for (int k = 0; k < cnt; k++) {
                const int grp = u16(r + 48 + 16 * k);
                if (grp * 64 >= MAXCPU) { return topo_t(); }
                ids(u64(r + 40 + 16 * k), grp, c.cpus);
            }
            std::sort(c.cpus.begin(), c.cpus.end());
            if (!c.cpus.empty()) { l3.push_back(c); }
        }
        off += size;
    }
    std::sort(l3.begin(), l3.end(), [](const l3_t & a, const l3_t & b) { return a.cpus[0] < b.cpus[0]; });
    l3.erase(std::unique(l3.begin(), l3.end(), [](const l3_t & a, const l3_t & b) { return a.cpus == b.cpus; }), l3.end());
    std::vector<char> seen(MAXCPU, 0), covered(MAXCPU, 0), known(MAXCPU, 0);
    for (const auto & c : cores) { for (int x : c) { known[(size_t) x] = 1; } }
    topo_t out;
    for (const l3_t & m : l3) {
        for (int x : m.cpus) {
            if (seen[(size_t) x]) { return topo_t(); }   // overlapping L3 masks: not a layout this understands
            seen[(size_t) x] = 1;
        }
        group_t g;
        g.l3_bytes = m.bytes;
        for (const auto & c : cores) {
            core_t core;
            bool in = false;
            for (int x : c) {
                if (!std::binary_search(m.cpus.begin(), m.cpus.end(), x)) { continue; }
                in = true;
                covered[(size_t) x] = 1;
                if (ok(x)) { core.push_back(x); }
            }
            if (in && !core.empty()) { g.cores.push_back(core); }
        }
        if (!g.cores.empty()) {
            std::sort(g.cores.begin(), g.cores.end());
            out.push_back(g);
        }
    }
    if (!out.empty()) {
        for (size_t grp = 0; grp < allowed.size() && grp * 64 < (size_t) MAXCPU; grp++) {
            for (int b = 0; b < 64; b++) {
                const int x = (int) grp * 64 + b;
                if ((allowed[grp] >> b & 1) && known[(size_t) x] && !covered[(size_t) x]) { return topo_t(); }   // a usable CPU behind no L3: do not guess
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const group_t & a, const group_t & b) { return a.cores[0][0] < b.cores[0][0]; });
    return out;
}
// one processor group (the old signature; tests and single-group callers)
inline topo_t from_windows(const uint8_t * buf, size_t len, uint64_t allowed) { return from_windows(buf, len, std::vector<uint64_t>{ allowed }); }

// ENGINE-1873 (Codex review cfc5c2fa #8): the groups cut down to the CPUs of an explicit mask (llama.cpp's -C / -Cr for the executor's role); a core
// keeps only its CPUs in the mask, a group with none left goes. An empty mask leaves the groups as they are.
inline topo_t restrict(const topo_t & t, const std::vector<int> & mask) {
    if (mask.empty()) { return t; }
    topo_t out;
    for (const auto & g : t) {
        group_t ng;
        ng.l3_bytes = g.l3_bytes;
        for (const auto & c : g.cores) {
            core_t nc;
            for (int x : c) {
                if (std::find(mask.begin(), mask.end(), x) != mask.end()) { nc.push_back(x); }
            }
            if (!nc.empty()) { ng.cores.push_back(nc); }
        }
        if (!ng.cores.empty()) { out.push_back(ng); }
    }
    return out;
}

// ENGINE-1873 P7 (MOE_CACHE_CCD_WA=1, opt-in): weight / attention split. llama.cpp's own threads (attention and the rest of a CPU-only graph)
// run on the CPUs of its -C / -Cr mask; the expert executor takes the L3 groups that mask does not touch at all, so the two streams use
// different L3s. Empty result = no such group (the caller says so and keeps the ordinary placement).
inline topo_t outside(const topo_t & t, const std::vector<int> & mask) {
    topo_t out;
    for (const auto & g : t) {
        bool touched = false;
        for (const auto & c : g.cores) {
            for (int x : c) { touched = touched || std::find(mask.begin(), mask.end(), x) != mask.end(); }
        }
        if (!touched) { out.push_back(g); }
    }
    return out;
}

// ENGINE-1873 start log: "2 L3 groups: 8 cores / 16 CPUs / 32 MiB | 8 cores / 16 CPUs / 32 MiB"
inline std::string describe_topo(const topo_t & t) {
    std::string s = std::to_string(t.size()) + (t.size() == 1 ? " L3 group" : " L3 groups");
    for (size_t g = 0; g < t.size(); g++) {
        size_t n = 0;
        for (const auto & c : t[g].cores) { n += c.size(); }
        s += (g ? " | " : ": ") + std::to_string(t[g].cores.size()) + " cores / " + std::to_string(n) + " CPUs / " +
             (t[g].l3_bytes ? std::to_string(t[g].l3_bytes >> 20) + " MiB" : std::string("size not reported"));
    }
    return s;
}

// n compute threads over the groups: one per physical core, taking the groups in turn, then the second hardware threads. Thread 0 is the caller.
struct plan_t {
    std::vector<int> cpu;          // per thread: the logical CPU it is pinned to
    std::vector<int> group;        // per thread: its L3 group
    std::vector<int> threads;      // per group: how many threads
    std::vector<int> caller_cpus;  // the hardware threads of the caller's own core (the first core of its group) that no worker holds (ENGINE-1873, Codex #15:
                                   // with more threads than cores a worker takes the second hardware thread of that core; the caller keeps only its own)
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
    for (int x : t[(size_t) group[0]].cores[0]) {
        if (std::find(cpu.begin() + 1, cpu.end(), x) == cpu.end()) { p.caller_cpus.push_back(x); }
    }
    return p;
}

// the decision at pool creation. nullptr: split on (plan filled, `cpus` replaced by the workers' CPUs); otherwise why today's placement stays (`cpus` untouched).
// ENGINE-1873 (Codex review cfc5c2fa #8): server_cpus = llama.cpp's -C / -Cr CPUs for the executor's role (decode or batch, mcargs::role_params), already
// empty under MOE_CACHE_CPU_PIN=off or MOE_CACHE_CPU_MASK. The plan is made inside them (restrict), so no executor thread leaves the mask; when no plan
// fits inside it, the caller (mc_compute.inl) spreads the workers over the mask instead.
inline const char * setup(const topo_t & topo, bool have_cpu_mask, int ecore_workers, const char * cpu_pin_env, int n, plan_t & plan, std::vector<int> & cpus,
                          const std::vector<int> & server_cpus = {}) {
    plan = plan_t();
    if (mcenv::is_off(cpu_pin_env)) { return "MOE_CACHE_CPU_PIN=off"; }
    if (have_cpu_mask) { return "the threads already have a CPU mask (NJAE_CPU_MASK or the performance-core pin)"; }
    if (ecore_workers > 0) { return "efficiency cores are in use"; }
    const topo_t t = restrict(topo, server_cpus);
    plan = make_plan(t, n);
    if (!plan.n_groups()) {
        if (topo.empty()) { return "the L3 cache groups could not be read"; }
        if (!server_cpus.empty() && t.size() < 2) { return "llama.cpp's -C / -Cr mask covers one L3 cache group"; }
        return t.size() < 2 ? "this process sees one L3 cache group" : "the thread count does not fit the L3 groups";
    }
    cpus.assign(plan.cpu.begin() + 1, plan.cpu.end());
    return nullptr;
}

// ENGINE-1873 (#8): workers spread over an explicit mask when no CCD plan is used: worker i gets mask[(i + 1) % size] (thread 0, the caller, would be mask[0]);
// a worker already pinned (cpus[i] >= 0) keeps its CPU. Empty mask: nothing changes.
inline void spread_over(const std::vector<int> & mask, std::vector<int> & cpus) {
    if (mask.empty()) { return; }
    for (size_t i = 0; i < cpus.size(); i++) {
        if (cpus[i] < 0) { cpus[i] = mask[(i + 1) % mask.size()]; }
    }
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

// ENGINE-1873 P3b: as pin_tasks, but a task with home(i) in 0..ng-1 (a hot expert of MOE_CACHE_L3_HOT) goes to that group; others by address
template <class F, class H>
inline void pin_tasks_home(int n_tasks, int ng, F addr, H home, std::vector<int> * out) {
    for (int g = 0; g < ng; g++) { out[g].clear(); }
    for (int i = 0; i < n_tasks; i++) {
        const int h = home(i);
        out[h >= 0 && h < ng ? h : home_group(addr(i), ng)].push_back(i);
    }
}

// ENGINE-1873 P4 (MOE_CACHE_L3_NOSTEAL, on under MOE_CACHE_L3_HOT): out[g] = the hot tasks of group g (only its own threads take them),
// out[ng + g] = its other tasks (by address, shared). ng <= MAXG / 2.
template <class F, class H>
inline void pin_tasks_hotcold(int n_tasks, int ng, F addr, H home, std::vector<int> * out) {
    for (int g = 0; g < 2 * ng; g++) { out[g].clear(); }
    for (int i = 0; i < n_tasks; i++) {
        const int h = home(i);
        if (h >= 0 && h < ng) { out[h].push_back(i); } else { out[ng + home_group(addr(i), ng)].push_back(i); }
    }
}

// P4 guard (review F7): a thread with nothing else left may take another group's hot chunks only when that group is far behind: more than two
// chunks per home thread still unclaimed (relative progress, so a big-budget group with more hot work is not "behind" by count alone)
inline bool steal_hot_ok(int remaining_chunks, int home_threads) { return remaining_chunks > 2 * std::max(1, home_threads); }

// the order a thread of group h (of ng) visits the lists. Off (nosteal false): groups h, h+1, ... (as DECODE-923). On: own hot, own cold,
// the others' cold, then the others' hot (guarded). -1 past the end.
inline int list_at(bool nosteal, int ng, int h, int k) {
    if (!nosteal) { return k < ng ? (h + k) % ng : -1; }
    if (k == 0) { return h; }
    if (k <= ng) { return ng + (h + k - 1) % ng; }
    if (k < 2 * ng) { return (h + (k - ng)) % ng; }
    return -1;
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

// MOE_CACHE_HYBRID_PHASE (opt-in, default off; ENGINE-1965): on a CPU with efficiency cores, keep executor work off the worker threads pinned to
// one (core_kind_now() == kCoreEff). "auto" / "phase" (or on, 1, true, yes): single-token ops only; "p-only" / "p_only" / "ponly" / "p": every op;
// off, 0, false, no, unset or blank: off. Any other text is off too, and *bad is set so the caller can say so (critic-2 F1: never a silent guess).
// Not measured: whether it helps is for a run on a hybrid CPU.
enum { HYBRID_OFF = 0, HYBRID_AUTO = 1, HYBRID_P_ONLY = 2 };

inline int hybrid_phase_mode(const char * v, int def = HYBRID_OFF, bool * bad = nullptr) {
    if (bad) { *bad = false; }
    std::string s = mcenv::trimmed(v);
    for (char & ch : s) ch = (char) tolower((unsigned char) ch);
    if (s.empty()) { return def; }
    if (s == "auto" || s == "phase" || s == "on" || s == "1" || s == "true" || s == "yes") { return HYBRID_AUTO; }
    if (s == "p-only" || s == "p_only" || s == "ponly" || s == "p") { return HYBRID_P_ONLY; }
    if (s == "off" || s == "0" || s == "false" || s == "no") { return HYBRID_OFF; }
    if (bad) { *bad = true; }
    return HYBRID_OFF;
}

// hybrid_plan_t / make_hybrid_plan / hybrid_phase_split: a P:E chunk split model, not called by the engine (only by tests/ccd_test.cpp); kept until
// the owner decides (ENGINE-1961). Its per-CPU weights are unmeasured.
struct hybrid_plan_t {
    std::vector<int> p_cpus;
    std::vector<int> e_cpus;
    int p_weight_pct = 200;     // relative throughput of one P-core thread vs one E-core thread (100 = equal, 200 = 2:1)
    bool valid() const { return !p_cpus.empty() && !e_cpus.empty(); }
};

inline hybrid_plan_t make_hybrid_plan(const std::vector<int> & p_cpus, const std::vector<int> & e_cpus, int p_weight_pct = 200) {
    hybrid_plan_t hp;
    if (p_cpus.empty() || e_cpus.empty()) { return hp; }
    hp.p_cpus = p_cpus;
    hp.e_cpus = e_cpus;
    hp.p_weight_pct = std::max(100, std::min(400, p_weight_pct));
    return hp;
}

struct hybrid_split_t {
    int active_p = 0;
    int active_e = 0;
    int p_chunks = 0;
    int e_chunks = 0;
};

// The split model (not used by the engine): single-token ops (ncol <= 1) or HYBRID_P_ONLY give every chunk to P-cores; multi-token ops under
// HYBRID_AUTO would split chunks by (n_p * p_weight_pct) : (n_e * 100). The engine only skips E-core workers (mc_pool.inl work()); it never weights chunks.
inline hybrid_split_t hybrid_phase_split(const hybrid_plan_t & hp, int mode, int ncol, int total_chunks) {
    hybrid_split_t out;
    if (!hp.valid() || mode == HYBRID_OFF || total_chunks <= 0) { return out; }
    out.active_p = (int) hp.p_cpus.size();
    if (mode == HYBRID_P_ONLY || ncol <= 1 || total_chunks <= out.active_p) {
        out.active_e = 0;
        out.p_chunks = total_chunks;
        out.e_chunks = 0;
        return out;
    }
    out.active_e = (int) hp.e_cpus.size();
    const int64_t pw = (int64_t) out.active_p * (int64_t) hp.p_weight_pct;
    const int64_t ew = (int64_t) out.active_e * 100ll;
    int pc = (int) (((int64_t) total_chunks * pw + (pw + ew) / 2) / (pw + ew));
    if (pc < 1) { pc = 1; }
    if (pc > total_chunks) { pc = total_chunks; }
    out.p_chunks = pc;
    out.e_chunks = total_chunks - pc;
    return out;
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

// ---- ENGINE-1873 P2: the L3 budget of the hot set (used by MOE_CACHE_L3_HOT, P3; nothing here runs unless that is on) ----
constexpr double L3_FRAC_DEFAULT = 0.80, L3_FRAC_MAX = 0.95;
constexpr uint64_t L3_ASSUMED = 32ull << 20;          // a group whose L3 size is not reported (said in the start line)

// MOE_CACHE_L3_BUDGET_FRAC: share of each group's L3 the pinned hot set may fill; unset/blank = 0.80; a number is clamped to 0-0.95;
// anything else = 0.80 and *bad = true (the caller says so)
inline double budget_frac(const char * v, bool * bad = nullptr) {
    if (bad) { *bad = false; }
    const std::string t = mcenv::trimmed(v);
    if (t.empty()) { return L3_FRAC_DEFAULT; }
    char * end = nullptr;
    const double f = strtod(t.c_str(), &end);
    // critic e41808b0 F1: inf, a negative value and hex forms are flagged (they used to clamp silently; a negative one turned the hot set off)
    if (end == t.c_str() || *end != 0 || !std::isfinite(f) || f < 0 || t.find_first_of("xX") != std::string::npos) {
        if (bad) { *bad = true; }
        return L3_FRAC_DEFAULT;
    }
    return std::max(0.0, std::min(L3_FRAC_MAX, f));
}

struct budget_t {
    std::vector<uint64_t> bytes;   // per group: frac x its L3
    std::vector<double>   share;   // per group: its part of the hot bytes, proportional to budget x threads (review F34: a big-L3 group with
                                   // few threads would otherwise get hot experts it cannot compute in time); sums to 1 when any budget
    bool assumed = false;          // some group's L3 size was not reported: L3_ASSUMED used
    uint64_t total() const { uint64_t t = 0; for (uint64_t b : bytes) { t += b; } return t; }
};

// threads[g] = the plan's threads per group (plan_t::threads); an empty or shorter vector counts 1 thread for a missing group
inline budget_t make_budget(const topo_t & t, const std::vector<int> & threads, double frac) {
    budget_t b;
    double wsum = 0;
    std::vector<double> w;
    for (size_t g = 0; g < t.size(); g++) {
        const uint64_t l3 = t[g].l3_bytes ? t[g].l3_bytes : L3_ASSUMED;
        b.assumed = b.assumed || !t[g].l3_bytes;
        b.bytes.push_back((uint64_t) ((double) l3 * frac));
        const int th = g < threads.size() ? std::max(0, threads[g]) : 1;
        w.push_back((double) b.bytes.back() * th);
        wsum += w.back();
    }
    for (double x : w) { b.share.push_back(wsum > 0 ? x / wsum : 0.0); }
    return b;
}

// the home group of each hot expert, in the order given (most expected traffic first: EMA x bytes, P3). Each expert goes to the group whose
// filled bytes are furthest under its share of what is placed so far, among the groups it still fits in; -1 = fits nowhere (not hot).
// Deterministic: ties go to the lower group.
inline std::vector<int> assign_hot(const std::vector<uint64_t> & sizes, const budget_t & b) {
    const size_t ng = b.bytes.size();
    std::vector<uint64_t> used(ng, 0);
    std::vector<int> out(sizes.size(), -1);
    uint64_t placed = 0;
    for (size_t i = 0; i < sizes.size(); i++) {
        int best = -1;
        double best_gap = 0;
        for (size_t g = 0; g < ng; g++) {
            if (b.share[g] <= 0 || used[g] + sizes[i] > b.bytes[g]) { continue; }
            const double gap = b.share[g] * (double) (placed + sizes[i]) - (double) used[g];     // how far under its share this group would be
            if (best < 0 || gap > best_gap) { best = (int) g; best_gap = gap; }
        }
        if (best >= 0) {
            out[i] = best;
            used[(size_t) best] += sizes[i];
            placed += sizes[i];
        }
    }
    return out;
}

// start line words: "hot-set budget 0.80 x L3: 25.6 + 25.6 MiB (shares 50 / 50 %)"
inline std::string describe_budget(const budget_t & b, double frac) {
    char h[64];
    snprintf(h, sizeof h, "hot-set budget %.2f x L3:", frac);
    std::string s = h, sh;
    for (size_t g = 0; g < b.bytes.size(); g++) {
        char x[48];
        snprintf(x, sizeof x, "%s %.1f", g ? " +" : "", (double) b.bytes[g] / 1048576.0);
        s += x;
        snprintf(x, sizeof x, "%s%.0f", g ? " / " : "", b.share[g] * 100.0);
        sh += x;
    }
    return s + " MiB (shares " + sh + " %)" + (b.assumed ? " (32 MiB L3 assumed where the size is not reported)" : "");
}

// ---- the running machine ----

#if defined(_WIN32)
static_assert(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache.Level) == 8, "cache record layout");
static_assert(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache.GroupMask) == 40, "cache record layout");
static_assert(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor.GroupMask) == 32, "core record layout");
static_assert(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor.GroupCount) == 30, "core record layout");
static_assert(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache.CacheSize) == 12, "cache record layout");
static_assert(sizeof(GROUP_AFFINITY) == 16 && offsetof(GROUP_AFFINITY, Group) == 8, "group affinity layout");

// ENGINE-1873 (Codex review cfc5c2fa #9): the processor groups this process may run on; one group: the thread's own mask, read with GetThreadGroupAffinity
// (no SetThreadAffinityMask round trip any more, so the probe never changes a thread's CPUs); several groups (Windows 11 spreads a process over all of
// them): every active CPU of each. allowed[g] = mask of group g.
inline std::vector<uint64_t> allowed_masks(int * n_groups = nullptr) {
    std::vector<uint64_t> out;
    USHORT cnt = 0;
    GetProcessGroupAffinity(GetCurrentProcess(), &cnt, nullptr);       // fails with the size it needs
    std::vector<USHORT> groups(cnt ? cnt : 1);
    if (!cnt || !GetProcessGroupAffinity(GetCurrentProcess(), &cnt, groups.data())) { cnt = 1; }   // not answered (old Windows, Wine): the thread's own group
    if (n_groups) { *n_groups = cnt; }
    if (cnt == 1) {
        GROUP_AFFINITY ga;
        memset(&ga, 0, sizeof ga);
        if (!GetThreadGroupAffinity(GetCurrentThread(), &ga) || !ga.Mask) { return out; }
        DWORD_PTR proc = 0, sys = 0;
        uint64_t m = (uint64_t) ga.Mask;
        if (GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys) && proc) { m &= (uint64_t) proc; }
        out.assign((size_t) ga.Group + 1, 0);
        out[ga.Group] = m;
        return out;
    }
    for (USHORT g : groups) {
        const DWORD n = GetActiveProcessorCount(g);
        if ((size_t) g >= out.size()) { out.resize((size_t) g + 1, 0); }
        out[g] = n >= 64 ? ~0ull : ((1ull << n) - 1);
    }
    return out;
}

// the calling thread's affinity: bind() narrows it to CPUs of one processor group (the group of the first CPU), the destructor puts the old one back.
// A process on several processor groups is left alone (a thread there may run on every group, which one GROUP_AFFINITY cannot put back: Codex #9).
struct thread_mask_t {
    GROUP_AFFINITY old;
    bool bound = false;
    static bool one_group() {
        int n = 0;
        allowed_masks(&n);
        return n == 1;
    }
    void bind(const std::vector<int> & cpus) {
        if (cpus.empty() || cpus[0] < 0 || !one_group()) { return; }
        GROUP_AFFINITY ga;
        memset(&ga, 0, sizeof ga);
        ga.Group = (WORD) (cpus[0] / 64);
        for (int c : cpus) {
            if (c >= 0 && c / 64 == ga.Group) { ga.Mask |= (KAFFINITY) 1 << (c % 64); }
        }
        memset(&old, 0, sizeof old);
        if (ga.Mask && SetThreadGroupAffinity(GetCurrentThread(), &ga, &old)) { bound = true; }
    }
    ~thread_mask_t() {
        if (bound) { SetThreadGroupAffinity(GetCurrentThread(), &old, nullptr); }
    }
};

// a new thread of our own onto one CPU (id = group * 64 + bit); false when Windows refuses
inline bool pin_this_thread(int cpu) {
    if (cpu < 0 || cpu >= MAXCPU) { return false; }
    GROUP_AFFINITY ga;
    memset(&ga, 0, sizeof ga);
    ga.Group = (WORD) (cpu / 64);
    ga.Mask = (KAFFINITY) 1 << (cpu % 64);
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
}

inline topo_t read_topology() {
    const std::vector<uint64_t> allowed = allowed_masks();
    if (allowed.empty()) { return topo_t(); }
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    if (!len) { return topo_t(); }
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) { return topo_t(); }
    return from_windows(buf.data(), len, allowed);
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

inline bool pin_this_thread(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) { return false; }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;     // the thread is moved before the call returns
}

// the CPUs the calling thread may use (taskset, cpuset), with their L3 and sibling lists
inline topo_t read_topology() {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) { return topo_t(); }
    std::vector<linux_cpu_t> cpus;
    for (int c = 0; c < CPU_SETSIZE && c < MAXCPU; c++) {
        if (!CPU_ISSET(c, &set)) { continue; }
        const std::string d = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/";
        cpus.push_back({ c, slurp(d + "cache/index3/shared_cpu_list"), slurp(d + "topology/thread_siblings_list"), slurp(d + "cache/index3/level"),
                         slurp(d + "cache/index3/size") });
    }
    return from_linux(cpus);
}
#else
struct thread_mask_t {
    void bind(const std::vector<int> &) {}
};
inline bool pin_this_thread(int) { return false; }
inline topo_t read_topology() { return topo_t(); }
#endif

}  // namespace mcccd
