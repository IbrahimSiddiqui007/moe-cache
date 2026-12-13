// PLUGIN-1430 (audit 15): the limit the cache is sized under = the smaller of the hard limit and (what the system says is available + what this process holds).
// Header-only, no ggml: tests/memlimit_test.cpp includes it.
// Linux: MemAvailable already counts every clean file page, mapped or not (measured 12-13: mapping and touching 4 GiB of a model file left MemAvailable
// unchanged, and so did dropping the mapping again, tools: handover/sessions/fixes-0310-2-1/files/pagecache/), so the file-view cache's own bytes (view_bytes)
// must NOT be added again: that counted them twice and let the budget grow past the RAM there was. Windows: the available figure excludes mapped
// working-set pages (count_file_cache false), so the view bytes are added back.
#pragma once
#include <algorithm>
#include <cstddef>

namespace mcmem {

#ifdef _WIN32
constexpr bool avail_includes_views = false;
#else
constexpr bool avail_includes_views = true;
#endif

inline size_t limit_from(size_t hard, size_t avail, size_t rss_private, size_t view_bytes, bool includes_views = avail_includes_views) {
    return avail ? std::min(hard, avail + rss_private + (includes_views ? 0 : view_bytes)) : hard;
}

}  // namespace mcmem
