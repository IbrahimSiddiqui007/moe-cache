// CACHE-693 part 1: a read buffer that cannot be allocated no longer ends the server. The caller notes the reads it could not do (mc_readfail.h), the graph that
// needed them fails and llama.cpp answers that request with an error; the next request reads again. Header-only, no ggml: tests/readbuf_fail_test.cpp.
// ensure() frees the old buffer first (as the callers did), so a failed allocation leaves buf == nullptr and size == 0: a stale size would let the next
// smaller job pass the size test and read through a null pointer.
// Test switches (CI only; unset = off, a function-local static check plus one relaxed load): MOE_CACHE_TEST_FAIL_ALLOC=N makes the Nth read-buffer request (ensure() call, i.e. read job) of the process fail once; while it is armed each call drops and re-allocates the cached buffer,
// MOE_CACHE_TEST_FAIL_ALLOC_ALL=1 makes every one fail.
#pragma once
#include "njae_getenv.h"
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include "mc_readfail.h"

namespace mcreadbuf {

struct inject_t {
    std::atomic<long> nth{0};              // > 0: this many allocations still to go, the one that brings it to 0 fails
    std::atomic<bool> all{false};
    std::atomic<bool> on{false};           // a switch is set: the only thing the normal path reads
    bool active() { return on.load(std::memory_order_relaxed) && mcreadfail::test_armed(); }
    bool fail_now() {
        if (!active()) {
            return false;
        }
        if (all.load(std::memory_order_relaxed)) {
            return true;
        }
        long v = nth.load(std::memory_order_relaxed);
        while (v > 0) {
            if (nth.compare_exchange_weak(v, v - 1, std::memory_order_relaxed)) {
                if (v == 1) {
                    on.store(false, std::memory_order_relaxed);      // fired once: the switch is spent, buffers are kept again
                }
                return v == 1;
            }
        }
        return false;
    }
    void set(long n, bool every) {
        nth.store(n);
        all.store(every);
        on.store(n > 0 || every);
    }
};

inline inject_t & inject() {
    static inject_t * t = [] {
        auto * p = new inject_t;
        const char * a = njae_getenv("MOE_CACHE_TEST_FAIL_ALLOC");
        const char * b = njae_getenv("MOE_CACHE_TEST_FAIL_ALLOC_ALL");
        p->set(a ? atol(a) : 0, b && b[0] == '1');
        return p;
    }();
    return *t;
}

// buf/size describe a thread's cached buffer. true: it holds at least `need` bytes. false: it holds nothing (buf null, size 0); the caller notes its reads as failed.
template <class Alloc, class Free>
inline bool ensure(char *& buf, size_t & size, size_t need, Alloc alloc_fn, Free free_fn) {
    // with a test switch armed every call drops the cached buffer and allocates again, so the Nth ensure() call (a read job, in the middle of a request) can fail;
    // off (the normal case) this is a function-local static check plus one relaxed load on top of the old size test
    if (size >= need && !inject().active()) {
        return true;
    }
    free_fn(buf);
    buf = nullptr;
    size = 0;
    if (inject().fail_now()) {
        return false;
    }
    buf = (char *) alloc_fn(need);
    if (!buf) {
        return false;
    }
    size = need;
    return true;
}

}  // namespace mcreadbuf
