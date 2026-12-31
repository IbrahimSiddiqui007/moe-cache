// moe-cache plugin: the choice made by the idle rebalance, kept free of ggml so tests/rebalance_test.cpp can check it without a model.
// A unit is one (layer, expert): all of its tensors (gate, up, down). score = decayed use count. The rebalance reads the best-scoring missing units
// into free room first, then into the room of the worst-scoring resident units, but only while a missing unit scores `gain` times more than
// the unit it replaces (that margin is the guard against swapping back and forth), and never more than cap_bytes in one idle period.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

struct rb_unit {
    int    layer = 0, e = 0;
    double score = 0.0;
    size_t miss_bytes = 0;    // bytes still to read (0: fully resident)
    size_t res_bytes = 0;     // bytes resident now (0: nothing resident)
    bool   locked = false;    // some tensor of the unit is in use (loading, or needed by the graph last run): never a victim
};

struct rb_pick {
    int              cand = -1;      // index into the units
    std::vector<int> victims;        // indices of units to evict completely before the read
};

inline std::vector<rb_pick> rb_choose(const std::vector<rb_unit> & u, size_t free_bytes, size_t cap_bytes, double gain, double min_score) {
    std::vector<int> cand, vict;
    for (size_t i = 0; i < u.size(); i++) {
        if (u[i].miss_bytes > 0 && u[i].score >= min_score) { cand.push_back((int) i); }
        if (u[i].res_bytes > 0 && !u[i].locked) { vict.push_back((int) i); }
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return u[a].score > u[b].score; });
    std::stable_sort(vict.begin(), vict.end(), [&](int a, int b) { return u[a].score < u[b].score; });
    std::vector<rb_pick> out;
    size_t used = 0, next_v = 0;
    for (int c : cand) {
        const size_t need = u[c].miss_bytes;
        if (used + need > cap_bytes) { break; }
        rb_pick p;
        p.cand = c;
        size_t freed = 0, f = free_bytes;
        size_t nv = next_v;
        while (f + freed < need) {
            if (nv >= vict.size()) { return out; }                     // nothing left to give up
            const rb_unit & v = u[vict[nv]];
            if (v.score * gain + 0.25 > u[c].score) { return out; }    // every further candidate scores less, every further victim more
            p.victims.push_back(vict[nv]);
            freed += v.res_bytes;
            nv++;
        }
        free_bytes = f + freed - need;
        next_v = nv;
        used += need;
        out.push_back(std::move(p));
    }
    return out;
}

// DECODE-1741 (12-31): long gaps between two short graphs, always on. The PC runs n1228spec1741 and n1231back 080 had slow n-gram turns where the plugin's own
// time and graph count matched the fast runs: the extra seconds were between our graphs (the idle rebalance only woke inside them). A gap between two graphs
// of at most `limit` tokens is time the request spent outside the plugin while it decoded: llama-server's own work (sampling, draft lookup), the GPU's part
// of the graph, or the OS. limit is 1 (a decode step) without drafting, and 1 + the most draft tokens with it (a draft check): critic-2 7dc570c7 F1, so a
// follow-up request whose uncached part is a few tokens is not taken for a decode step. Not seen from here: a request boundary, so a fully cached follow-up
// of `limit` tokens or fewer after a wait still counts (the exit line says so). Counted from 100 ms and from 1 s (the idle rebalance wakes after 1.5 s).
// Two clock reads per graph (one at each end). One writer: the thread that runs the graphs (llama.cpp decodes one ubatch at a time); the counters are atomics
// so the stats line can read them at any time. tests/rebalance_test.cpp checks it with a fake clock.
struct gapwatch_t {
    int64_t limit = 1;                                          // tokens of a decode step or a draft check (set at start from the server's drafting)
    static constexpr uint64_t T_100MS = 100000000ull, T_1S = 1000000000ull;
    uint64_t last_end_ns = 0, enter_ns = 0;
    int64_t  last_ntok = -1;
    std::atomic<uint64_t> n_100ms{0}, ns_100ms{0}, n_1s{0}, ns_1s{0}, max_ns{0};
    void enter(uint64_t now) { enter_ns = now; }
    // ntok: the token count of the graph that just ended (-1: not known, it had no expert group)
    void leave(uint64_t now, int64_t ntok) {
        if (last_end_ns && enter_ns > last_end_ns && ntok >= 1 && ntok <= limit && last_ntok >= 1 && last_ntok <= limit) {
            const uint64_t d = enter_ns - last_end_ns;
            if (d >= T_100MS) {
                n_100ms++; ns_100ms += d;
                if (d >= T_1S) { n_1s++; ns_1s += d; }
                if (d > max_ns.load()) { max_ns = d; }
            }
        }
        last_end_ns = now;
        if (ntok >= 1) { last_ntok = ntok; }        // a graph with no expert group says nothing about the request: the last known size stays
    }
};
