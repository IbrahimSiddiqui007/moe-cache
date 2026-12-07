// moe-cache plugin part: the rule behind ram_cap() (mc_common.inl). Header-only, no ggml: tests/rules_parity.cpp checks it against the launcher's
// mem_cap() (bin/moe_cache.py) with the shared table tests/rules_fixtures.tsv (TOOLS-1419).
#pragma once
#include <algorithm>
#include <cstddef>
#include "mc_args.h"

namespace mcram {

// env: MOE_CACHE_MAX_RAM_GB (or nullptr); total: physical RAM in bytes, 0 = unknown. Returns the cap in bytes, (size_t) -1 = no cap (off or unknown).
// *typo (when given) says the variable was set to something that is not a number of GB, so the default cap was used.
inline size_t cap_of(const char * env, size_t total, bool * typo = nullptr) {
    if (typo) {
        *typo = false;
    }
    if (env) {
        double gb = 0.0;
        if (mcargs::parse_number(env, 0.0, 1e9, gb)) {        // finite, whole text; a typo keeps the default cap below, as the launcher does
            return gb > 0 ? (size_t) (gb * 1e9) : (size_t) -1;
        }
        if (typo) {
            *typo = true;
        }
    }
    if (!total) {
        return (size_t) -1;
    }
    const size_t keep = std::max<size_t>((size_t) 4 << 30, total / 8);
    return total > keep ? total - keep : total / 2;
}

}  // namespace mcram
