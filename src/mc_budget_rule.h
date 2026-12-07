// moe-cache: the arithmetic of the automatic cache size, as pure functions (tests/budget_rule_test.cpp). state_t's constructor sets the start budget with them
// and release_model_pages() sizes it again; the memory tuner that follows has its own rules. All figures are bytes unless the name says otherwise.
#pragma once
#include <algorithm>
#include <cstddef>

namespace mcbudget {

// llama-server's prompt cache (--cache-ram, MiB) is added to the margin, at most a third of the memory limit; 0 or less = nothing
inline size_t prompt_reserve(long cache_ram_mib, size_t limit) {
    return cache_ram_mib > 0 ? std::min<size_t>((size_t) cache_ram_mib << 20, limit / 3) : 0;
}

// the first budget, before anything is measured: the limit minus the margin minus 3.5 GiB for everything that is not expert cache, at least 1 GiB
inline size_t start(size_t limit, size_t margin) {
    const size_t guess = (size_t) 7 << 29;
    return limit > margin + guess + ((size_t) 1 << 30) ? limit - margin - guess : (size_t) 1 << 30;
}

// what the rest of the process uses: its memory minus the experts already counted as resident
inline size_t other_bytes(size_t rss, size_t resident) {
    return rss > resident ? rss - resident : 0;
}

// the start budget again once llama.cpp has allocated everything (Windows): limit minus margin minus the rest of the process, never more than the free commit
// beyond what is kept (file-view experts use no commit), never more than max_budget (0 = no ceiling yet), at least 512 MiB unless the ceiling is lower
inline size_t refit(size_t limit, size_t margin, size_t other, size_t commit_avail, size_t commit_keep, size_t resident, bool file_view, size_t max_budget) {
    const size_t floor_b = (size_t) 512 << 20;
    size_t nb = limit > margin + other + floor_b ? limit - margin - other : floor_b;
    const size_t by_commit = (commit_avail > commit_keep ? commit_avail - commit_keep : 0) + resident;
    nb = std::max(floor_b, file_view ? nb : std::min(nb, by_commit));
    if (max_budget) {
        nb = std::min(nb, max_budget);
    }
    return nb;
}

}
