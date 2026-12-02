// DECODE-123 step 2: deferred memory release in evict(). With MOE_CACHE_DEFER_EVICT=1, evict() does the bookkeeping at once (the expert leaves the
// LRU and the budget) but hands the system call that gives its pages back (file_view_drop / mem_decommit) to an idle reader thread, so the
// decode thread no longer pays it under the cache lock. Header-only, no ggml: tests/evict_defer_test.cpp includes it.
//
// Per-node state (node_t::rel, read and written only under the cache lock mu):
//   REL_NONE    nothing pending
//   REL_QUEUED  a release is queued; a reload cancels it (the pages still hold the old bytes, the read overwrites them)
//   REL_DROPPING a reader took it and runs the system call without the lock; a reload must wait until it is back to REL_NONE
// The queue itself is also guarded by mu (every push and every claim already holds it); readers wake on rq_cv only when the queue goes from
// empty to non-empty, and serve expert reads before releases.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mcdefer {

enum : uint8_t { REL_NONE = 0, REL_QUEUED = 1, REL_DROPPING = 2 };

struct job_t {
    int       node = -1;
    uintptr_t a = 0;       // page-aligned range [a, a + len) the eviction gives back (the expert's own pages, never a neighbour's)
    size_t    len = 0;
    size_t    nb2 = 0;     // the expert's bytes (view_bytes accounting)
    bool      view = false;
    bool      dec = false; // queued by a decode step
};

// Whether one eviction may hand its release to a reader. enabled: MOE_CACHE_DEFER_EVICT; live: reader threads are running and will drain the
// queue (false with MOE_CACHE_EXEC=0, before the readers start and after they stop); guard: the test page guard (a non-resident expert must turn
// inaccessible at once); win_private: a Windows private-memory expert (its decommit returns commit charge that commit_for() counts on at once);
// caller_ok: false where the caller needs the memory back now (commit_for); queued + len vs cap: the queue holds at most cap bytes.
inline bool may_defer(bool enabled, bool live, bool guard, bool win_private, bool caller_ok, size_t queued, size_t len, size_t cap) {
    return enabled && live && !guard && !win_private && caller_ok && len > 0 && queued + len <= cap;
}

// Counters (stats line "moe-cache-stats", exit line "time evict"). Updated under mu or by the reader that ran the drop.
struct stats_t {
    std::atomic<uint64_t> deferred{0};      // releases handed to a reader
    std::atomic<uint64_t> inline_full{0};   // releases run inline because the queue was at its byte cap
    std::atomic<uint64_t> cancelled{0};     // queued releases cancelled by a reload before a reader got to them (the drop was skipped)
    std::atomic<uint64_t> done{0};          // releases a reader ran
    std::atomic<uint64_t> ns_release{0};    // reader time inside those system calls
    std::atomic<uint64_t> ns_release_dec{0};// of which for releases queued by decode steps
    std::atomic<uint64_t> waits{0};         // a reload had to wait for a release already running
    std::atomic<uint64_t> ns_wait{0};       // time the reloading thread waited for it
    std::atomic<uint64_t> ns_wait_dec{0};   // of which during decode steps (the part still on the decode critical path)
    std::atomic<uint64_t> drained_at_stop{0};// releases run by stop_threads() after the readers ended
};

}  // namespace mcdefer

// A data-only base of state_t (src/mc_state.inl), like the other state_*_t members.
struct state_defer_t {
    bool   defer_evict = false;                 // MOE_CACHE_DEFER_EVICT=1 (default off: our default stays unchanged until a PC A/B shows a gain)
    bool   defer_live = false;                  // readers are running and drain the queue (set under mu after they start, cleared in stop_threads)
    size_t defer_cap = (size_t) 256 << 20;      // MOE_CACHE_DEFER_EVICT_MB: bytes the queue may hold (pages still in RAM until a reader drops them)
    std::vector<mcdefer::job_t> relq;           // under mu
    size_t relq_bytes = 0;                      // under mu: bytes of the live (REL_QUEUED) entries
    std::atomic<size_t> relq_n{0};              // entries in relq; written under mu, read by the readers' wait predicate under rq_mu
    mcdefer::stats_t defer_st;
};
