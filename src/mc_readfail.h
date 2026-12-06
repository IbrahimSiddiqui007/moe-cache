// CACHE-271 option c / audit row 10: an expert read that still fails after the retries no longer ends the server. The reader notes the nodes it could not
// fill here (instead of abort()), the experts stay "not resident" (be_compute evicts them), and the graph that needed them returns GGML_STATUS_FAILED, so
// llama.cpp fails that one request and the next request reads the expert again. Header-only, no ggml: tests/read_fail_test.cpp.
#pragma once
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace mcreadfail {

struct registry_t {
    std::atomic<uint64_t> pending{0};      // nodes noted and not yet taken (cheap check on the hot path)
    std::atomic<uint64_t> total{0};        // failed reads since start (stats)
    std::mutex mu;
    std::vector<int> nodes;

    void note(int node) {
        std::lock_guard<std::mutex> lk(mu);
        nodes.push_back(node);
        pending.fetch_add(1, std::memory_order_relaxed);
        total.fetch_add(1, std::memory_order_relaxed);
    }
    // true when something failed since the last take; `out` gets the node ids (duplicates removed)
    bool take(std::vector<int> & out) {
        if (pending.load(std::memory_order_relaxed) == 0) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        out.swap(nodes);
        nodes.clear();
        pending.store(0, std::memory_order_relaxed);
        for (size_t i = 0; i < out.size(); i++) {
            for (size_t k = 0; k < i; k++) {
                if (out[k] == out[i]) { out[i] = out.back(); out.pop_back(); i--; break; }
            }
        }
        return !out.empty();
    }
};

}  // namespace mcreadfail
