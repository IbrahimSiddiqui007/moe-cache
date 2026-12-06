// LAUNCHER-1396: the warm start's plan (which experts, in which order) and the background read-ahead that follows it. Header-only, no ggml, no files:
// tests/warm_plan_test.cpp includes it. state_t::preload() takes its picks from plan(); the read-ahead thread reads the same picks' file ranges.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <vector>
#include "mc_env.h"

namespace mcwarm {

struct tens_t {            // one expert tensor of the cache (a stacked 3-D tensor: n_expert slices of nb2 bytes)
    int     layer = -1;
    size_t  nb2 = 0;
    int64_t n_expert = 0;
    int     fdi = 0;       // which model file
    size_t  file_off = 0;  // byte offset of the tensor in that file
};
struct pick_t { int layer; int expert; };
struct plan_t {
    std::vector<pick_t> take;   // the experts to load, most used first (preload() reads them from the last to the first, so the most used is the most recently used)
    size_t acc = 0;             // their bytes
    size_t total = 0;           // every expert byte of the tensors given
};

// The old preload() planning half, unchanged: tensors with layer < 0 are left out; with no profile the plan is every expert in layer order, only when all of them fit
// (and MOE_CACHE_PRELOAD_ALL is not 0); with a profile (or MOE_CACHE_WARM) it is the most used experts up to frac x budget x 0.97.
// count(layer, expert): the profile's use count (0 for all when there is no profile). frac < 0: everything if it fits, else 0.7.
inline plan_t plan(const std::vector<tens_t> & ts, const std::function<double(int, int)> & count, bool have_profile, bool preload_all_off, double preload_frac, size_t budget) {
    plan_t p;
    std::map<int, std::vector<int>> by_layer;
    for (size_t i = 0; i < ts.size(); i++) {
        if (ts[i].layer >= 0) {
            by_layer[ts[i].layer].push_back((int) i);
            p.total += ts[i].nb2 * (size_t) ts[i].n_expert;
        }
    }
    if (by_layer.empty()) {
        return p;
    }
    if (!have_profile) {
        if (preload_all_off || p.total > budget * 0.97) {
            return p;
        }
    }
    double frac = preload_frac;
    if (frac < 0) {
        frac = p.total <= budget * 0.97 ? 1.0 : 0.7;
    }
    const double limit = frac * (double) budget * 0.97;
    struct cand_t { int l, e; double c; };
    std::vector<cand_t> cand;
    for (auto & kv : by_layer) {
        const int ne = (int) ts[(size_t) kv.second[0]].n_expert;
        for (int e = 0; e < ne; e++) {
            cand.push_back({ kv.first, e, count(kv.first, e) });
        }
    }
    std::stable_sort(cand.begin(), cand.end(), [](const cand_t & a, const cand_t & b) { return a.c > b.c; });
    for (const auto & c : cand) {
        size_t bytes = 0;
        for (int ti : by_layer[c.l]) {
            bytes += ts[(size_t) ti].nb2;
        }
        if ((double) (p.acc + bytes) > limit) {
            break;
        }
        p.acc += bytes;
        p.take.push_back({ c.l, c.e });
    }
    return p;
}

struct range_t { int fdi; size_t off; size_t len; };

// the file ranges of a plan (one per expert slice), then sorted by file and offset with touching ranges merged (fewer, longer reads for the disk), and
// the merged ranges cut into pieces of at most max_len bytes, so that run()'s stop check (between batches) is never more than one batch away even when
// the whole expert area is one touching run of many GiB. An expert slice past the tensor's own end cannot be asked for: the caller checks the file size.
constexpr size_t BATCH_BYTES = (size_t) 256 << 20;
inline std::vector<range_t> ranges(const std::vector<tens_t> & ts, const plan_t & p, size_t max_len = BATCH_BYTES) {
    std::map<int, std::vector<int>> by_layer;
    for (size_t i = 0; i < ts.size(); i++) {
        if (ts[i].layer >= 0) {
            by_layer[ts[i].layer].push_back((int) i);
        }
    }
    std::vector<range_t> r;
    for (const pick_t & k : p.take) {
        const auto it = by_layer.find(k.layer);
        if (it == by_layer.end()) {
            continue;
        }
        for (int ti : it->second) {
            const tens_t & t = ts[(size_t) ti];
            if (k.expert < 0 || k.expert >= t.n_expert) {
                continue;
            }
            r.push_back({ t.fdi, t.file_off + (size_t) k.expert * t.nb2, t.nb2 });
        }
    }
    std::sort(r.begin(), r.end(), [](const range_t & a, const range_t & b) { return a.fdi != b.fdi ? a.fdi < b.fdi : a.off < b.off; });
    std::vector<range_t> m;
    for (const range_t & x : r) {
        if (!m.empty() && m.back().fdi == x.fdi && x.off <= m.back().off + m.back().len) {
            m.back().len = std::max(m.back().len, x.off + x.len - m.back().off);
        } else {
            m.push_back(x);
        }
    }
    std::vector<range_t> out;
    for (const range_t & x : m) {
        for (size_t o = 0; o < x.len; o += std::max<size_t>(max_len, 1)) {
            out.push_back({ x.fdi, x.off + o, std::min(std::max<size_t>(max_len, 1), x.len - o) });
        }
    }
    return out;
}

// The read-ahead loop. issue(range) asks the system to read one range (a hint: PrefetchVirtualMemory / MADV_WILLNEED); it is called for every range of a batch
// of about batch_bytes, then stop() is asked before the next batch (the stop flag, and the live RAM line). Returns the bytes asked for.
// A batch never splits a range; ranges() has cut every range to at most the batch size, so one issue call (and one batch) is at most about batch_bytes.
inline size_t run(const std::vector<range_t> & rs, size_t batch_bytes, const std::function<bool()> & stop, const std::function<void(const range_t &)> & issue, size_t * batches = nullptr) {
    size_t done = 0, in_batch = 0, nb = 0;
    for (const range_t & r : rs) {
        if (in_batch > 0 && in_batch + r.len > batch_bytes) {      // this range would push the batch over its size: close it, so at most one batch lies between two stop checks
            in_batch = 0;
            nb++;
        }
        if (in_batch == 0 && stop()) {
            break;
        }
        issue(r);
        done += r.len;
        in_batch += r.len;
    }
    if (in_batch) {
        nb++;
    }
    if (batches) {
        *batches = nb;
    }
    return done;
}

// Owner 2026-12-06 ("only when the file fits RAM"): the read-ahead runs only when the whole model file (every shard) fits in the RAM the server may use. A file larger than
// that (Flash-Next IQ3_XXS, about 47 GB on a 32 GB PC: turn 1 7 % slower with it, one run) cannot stay in the file cache.
// The limit is the smallest of: the plugin's cap (MOE_CACHE_MAX_RAM_GB / the launcher's limit; unset or 0 = none), physical RAM minus the plugin's own margin
// (max(4 GiB, 12.5 %), the rule ram_cap() uses by default; an explicit cap above physical RAM cannot admit a larger file), and the limit the cache is sized under
// (limit_bytes: --ram, cgroup or job limit, available RAM at the start; 0 = fixed-size mode, none), and the process limit read afresh (read_mem_limit(): job / cgroup limit,
// capped by the cap and the RAM available now), which MOE_CACHE_RAM_GIB cannot raise and fixed-size mode does not drop. 0 returned = no figure known: no objection.
inline size_t eligible_limit(size_t cap, size_t phys, size_t sized_under, size_t process_limit = 0) {
    size_t lim = 0;
    auto take = [&](size_t v) { if (v && v != (size_t) -1) { lim = lim ? std::min(lim, v) : v; } };
    take(cap);
    if (phys) {
        const size_t keep = std::max<size_t>((size_t) 4 << 30, phys / 8);
        take(phys > keep ? phys - keep : phys / 2);
    }
    take(sized_under);
    take(process_limit);      // read_mem_limit(): the job / cgroup limit and the RAM available now, whatever MOE_CACHE_RAM_GIB (which replaces sized_under) or fixed-size mode (sized_under 0) says
    return lim;
}
inline bool file_fits(size_t file_bytes, size_t limit) {
    return limit == 0 || limit == (size_t) -1 || file_bytes <= limit;
}

// the switch: MOE_CACHE_PREFETCH_EXPERTS (unset: on where the kit's llama.cpp skips its own whole-file prefetch, i.e. Windows; off elsewhere). The same words as the
// launcher reads and every other MOE_CACHE_ switch: trimmed, any case; 0 / off / no / false = off, 1 / on / yes / true = on (src/mc_env.h)
inline bool switch_value(const char * v, bool def) {
    return mcenv::flag_value(v, def);
}

}   // namespace mcwarm
