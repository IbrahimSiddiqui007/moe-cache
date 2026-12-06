// CACHE-271 option c / audit row 10: an expert read that still fails after the retries no longer ends the server. The reader notes the nodes it could not
// fill here (instead of abort()), the experts stay "not resident" (be_compute evicts them), and the graph that needed them returns GGML_STATUS_FAILED, so
// llama.cpp fails that one request and the next request reads the expert again. Header-only, no ggml: tests/read_fail_test.cpp.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace mcreadfail {

struct registry_t {
    std::atomic<uint64_t> pending{0};      // nodes noted and not yet taken (cheap check on the hot path)
    std::atomic<uint64_t> total{0};        // failed reads since start (stats)
    std::mutex mu;
    struct range_t { uintptr_t a; size_t len; };
    std::vector<range_t> ranges;        // destination bytes that did not arrive (a merged read, a rebalance read and a single expert all look the same here)

    void note(uintptr_t a, size_t len) {
        std::lock_guard<std::mutex> lk(mu);
        ranges.push_back({ a, len });
        pending.fetch_add(1, std::memory_order_relaxed);
        total.fetch_add(1, std::memory_order_relaxed);
    }
    // true when something failed since the last take; `out` gets the destination ranges
    bool take(std::vector<range_t> & out) {
        if (pending.load(std::memory_order_relaxed) == 0) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        out.swap(ranges);
        ranges.clear();
        pending.store(0, std::memory_order_relaxed);
        return !out.empty();
    }
    static bool overlaps(const range_t & r, uintptr_t a, size_t len) { return r.a < a + len && a < r.a + r.len; }
};

}  // namespace mcreadfail
