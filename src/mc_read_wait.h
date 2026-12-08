// DECODE-1436: how long decode steps wait for expert reads (SSD or the OS file cache), and for how many reads.
// ns is wall time of the compute side: while several pool threads spin for experts at once it is counted once (the executor takes the experts
// already in RAM first, so a thread spins only when the ready work is handed out). n counts expert slices, the unit of hits_dec / misses_dec.
// Off unless the stats line was asked for (MOE_CACHE_STATS_SIGNAL); callers pass only decode (single-token) steps; clocks are read only where
// the compute side already blocks. Not seen here, so the figure is a lower bound: page faults taken inside the arithmetic or in a copy (mapped or
// trimmed pages). A read started by the prompt that the first decode step still has to wait for counts as decode wait.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>

namespace mcrdw {

inline uint64_t now_ns() { return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct stat_t {
    bool on = false;                    // set once at start, before any compute
    std::atomic<uint64_t> ns{0}, n{0};

    // one blocking wait of the compute thread itself, already timed
    void add(uint64_t wait_ns, uint64_t reads) {
        ns += wait_ns;
        n += reads;
    }

    // pool threads, which wait side by side: the time during which at least one of them waits. first: no thread has counted this expert yet
    void enter(bool first, uint64_t (*clock)() = now_ns) {
        if (first) {
            n++;
        }
        std::lock_guard<std::mutex> lk(m);
        if (waiting++ == 0) {
            since = clock();
        }
    }
    void leave(uint64_t (*clock)() = now_ns) {
        std::lock_guard<std::mutex> lk(m);
        if (--waiting == 0) {
            ns += clock() - since;
        }
    }

  private:
    std::mutex m;
    int waiting = 0;
    uint64_t since = 0;
};

}  // namespace mcrdw
