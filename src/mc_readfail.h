// CACHE-271 option c / audit row 10: an expert read that still fails after the retries no longer ends the server. The reader notes the nodes it could not
// fill here (instead of abort()), the experts stay "not resident" (be_compute evicts them), and the graph that needed them returns GGML_STATUS_FAILED, so
// llama.cpp fails that one request and the next request reads the expert again. Header-only, no ggml: tests/read_fail_test.cpp.
#pragma once
#include "njae_getenv.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace mcreadfail {

struct registry_t {
    std::atomic<uint64_t> pending{0};      // nodes noted and not yet taken (cheap check on the hot path)
    std::atomic<uint64_t> total{0};        // failed reads since start (stats)
    std::mutex mu;
    struct range_t { uintptr_t a; size_t len; };
    std::vector<range_t> ranges;        // destination bytes that did not arrive (a merged read, a rebalance read and a single expert all look the same here)

    std::atomic<bool> all_failed{false};   // set when a range could not even be recorded (memory pressure): take() then reports every byte as failed

    registry_t() { try { ranges.reserve(256); } catch (...) { } }
    void note(uintptr_t a, size_t len) {
        std::lock_guard<std::mutex> lk(mu);
        try {
            ranges.push_back({ a, len });
        } catch (...) {                    // push_back can throw std::bad_alloc under exactly the memory pressure that made the read fail: never std::terminate here
            all_failed.store(true, std::memory_order_relaxed);
        }
        pending.fetch_add(1, std::memory_order_relaxed);
        total.fetch_add(1, std::memory_order_relaxed);
    }
    // true when something failed since the last take; `out` gets the destination ranges. `everything` is set when a range could not even be recorded
    // (memory pressure): the caller must then treat every expert as failed. Nothing here allocates, so a real failed range is never dropped.
    bool take(std::vector<range_t> & out, bool & everything) {
        everything = false;
        if (pending.load(std::memory_order_relaxed) == 0) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        out.swap(ranges);
        ranges.clear();
        try { ranges.reserve(256); } catch (...) { }   // the swap handed the reserved storage away (G2)
        pending.store(0, std::memory_order_relaxed);
        everything = all_failed.exchange(false, std::memory_order_relaxed);
        return everything || !out.empty();
    }
    // old form (tests): the evict-everything case shows as one range that overlaps everything, added only when it can be, never replacing real ranges
    bool take(std::vector<range_t> & out) {
        bool all = false;
        const bool any = take(out, all);
        if (all) {
            try { out.push_back({ 0, SIZE_MAX }); } catch (...) { }
        }
        return any;
    }
    static bool overlaps(const range_t & r, uintptr_t a, size_t len) { return r.a < a + len && a < r.a + r.len; }
};

// CACHE-693: a router id outside the expert tensor (below -1 or past the last expert; -1 itself is a valid "no pick" in ggml-cpu.c). be_compute_run's group scan counts it here
// before any op runs (the executor also zeroes the row and counts it) instead of stopping the process; be_compute (same thread, same graph) takes the count and returns GGML_STATUS_FAILED, so the zeroed row is never served as an answer.
// thread_local on purpose: a second context's be_compute must not take this graph's count.
inline int & bad_id_count() {
    static thread_local int n = 0;
    return n;
}
inline int take_bad_ids() {
    const int n = bad_id_count();
    bad_id_count() = 0;
    return n;
}
// CI test switches (CACHE-693) can be held back until a file exists: MOE_CACHE_TEST_ARM_FILE=path. The test script creates it once the server is listening, so the injected
// failure lands in a real request and not while the model loads. Unset = armed from the start. Only looked at while a switch is set.
inline bool test_armed() {
    static const char * f = njae_getenv("MOE_CACHE_TEST_ARM_FILE");
    if (!f || !*f) {
        return true;
    }
    FILE * h = fopen(f, "rb");
    if (!h) {
        return false;
    }
    fclose(h);
    return true;
}
// test switch MOE_CACHE_TEST_BAD_ID=N (CI only): the Nth expert group of the process counts one pick as past the last expert (the ids are not changed, unless MOE_CACHE_TEST_BAD_ID_REAL=1 writes a real bad id: see mc_compute.inl); checked once per group
inline bool bad_id_inject_now() {
    static std::atomic<long> left = [] { const char * e = njae_getenv("MOE_CACHE_TEST_BAD_ID"); return e ? atol(e) : 0L; }();
    long v = left.load(std::memory_order_relaxed);
    if (v > 0 && !test_armed()) {
        return false;
    }
    while (v > 0) {
        if (left.compare_exchange_weak(v, v - 1, std::memory_order_relaxed)) {
            return v == 1;
        }
    }
    return false;
}
// test switch MOE_CACHE_TEST_HYB_PG_BAD=N (CI only, critic-2 a691a7ac N3): the Nth reuse check of a kept hybrid GPU graph counts as not fitting, so the
// ENGINE-1973 rebuild path runs (its signature already catches every real shape change, so nothing else reaches it)
inline bool hyb_pg_bad_inject_now() {
    static std::atomic<long> left = [] { const char * e = njae_getenv("MOE_CACHE_TEST_HYB_PG_BAD"); return e ? atol(e) : 0L; }();
    long v = left.load(std::memory_order_relaxed);
    if (v > 0 && !test_armed()) {
        return false;
    }
    while (v > 0) {
        if (left.compare_exchange_weak(v, v - 1, std::memory_order_relaxed)) {
            return v == 1;
        }
    }
    return false;
}
// test switch MOE_CACHE_TEST_HYB_CPU_FAIL=N (CI only, ENGINE-1971): the Nth CPU step between the projections of a hybrid group with misses counts as failed
inline bool hyb_cpu_fail_inject_now() {
    static std::atomic<long> left = [] { const char * e = njae_getenv("MOE_CACHE_TEST_HYB_CPU_FAIL"); return e ? atol(e) : 0L; }();
    long v = left.load(std::memory_order_relaxed);
    if (v > 0 && !test_armed()) {
        return false;
    }
    while (v > 0) {
        if (left.compare_exchange_weak(v, v - 1, std::memory_order_relaxed)) {
            return v == 1;
        }
    }
    return false;
}
// test switch MOE_CACHE_TEST_REF_FAIL=N (CI only, ENGINE-1977): with MOE_CACHE_EXEC_CHECK=1, the Nth executor check of the process takes llama.cpp's reference
// compute as failed (the reference still runs; only its status is replaced), so the failed-reference path is exercised
inline bool ref_fail_inject_now() {
    static std::atomic<long> left = [] { const char * e = njae_getenv("MOE_CACHE_TEST_REF_FAIL"); return e ? atol(e) : 0L; }();
    long v = left.load(std::memory_order_relaxed);
    if (v > 0 && !test_armed()) {
        return false;
    }
    while (v > 0) {
        if (left.compare_exchange_weak(v, v - 1, std::memory_order_relaxed)) {
            return v == 1;
        }
    }
    return false;
}

}  // namespace mcreadfail
