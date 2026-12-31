// Checks src/mc_guard.h (AUD-002): an exception out of the GPU block is caught by default and becomes "stay on the CPU"; =0 opts out; =2 injects once.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/gpu_guard_test.cpp -o /tmp/gpu_guard_test && /tmp/gpu_guard_test
#include "mc_guard.h"
#include <cstdio>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

// ENGINE-2026: memory pressure on the unwind path. While g_deny is set every operator new throws bad_alloc and counts the attempt.
static bool g_deny = false;
static int g_denied = 0;
void * operator new(size_t n) { if (g_deny) { g_denied++; throw std::bad_alloc(); } void * p = malloc(n ? n : 1); if (!p) { throw std::bad_alloc(); } return p; }
void operator delete(void * p) noexcept { free(p); }
void operator delete(void * p, size_t) noexcept { free(p); }

// the hybrid group's transfer storage (src/mc_hybrid.inl hyb_xfer_t), with the real unwind guard (mcguard::make_wait_guard) and a wait that throws
struct xfer_t { std::vector<int> rid; std::vector<std::vector<unsigned char>> packs; std::vector<float> res; };
struct device_lost_t {};                 // a wait that throws (a real one may also throw bad_alloc building its message: caught the same)

static void xfer_hold_checks() {
    std::vector<std::shared_ptr<void>> keep;
    keep.reserve(8);
    keep.push_back(std::make_shared<int>(7));               // an owner kept from an earlier failed wait: release must not take it out
    {   // confirmed wait: the owner leaves the keep list, the result stays readable until the scope ends
        mcguard::xfer_hold_t<xfer_t> h;
        xfer_t & x = h.arm(keep);
        x.res.assign(4, 1.5f);
        CHECK(keep.size() == 2 && h.armed());
        g_deny = true; g_denied = 0;
        h.release();
        g_deny = false;
        CHECK(g_denied == 0 && keep.size() == 1 && !h.armed() && x.res[3] == 1.5f);
    }
    CHECK(keep.size() == 1 && *(int *) keep[0].get() == 7);
    // failed wait while a throw unwinds, every allocation denied: nothing is allocated, the buffers stay with the keep list (same addresses, same bytes)
    const void * rid_at = nullptr, * pack_at = nullptr, * res_at = nullptr;
    bool quarantined = false;
    try {
        mcguard::xfer_hold_t<xfer_t> h;
        xfer_t & x = h.arm(keep);                           // before any submission: the only allocation of the owner
        x.rid.assign(16, 3);
        x.packs.reserve(2);
        x.packs.emplace_back(64, (unsigned char) 0x5a);
        x.res.assign(32, 0.f);
        rid_at = x.rid.data(); pack_at = x.packs[0].data(); res_at = x.res.data();
        auto g = mcguard::make_wait_guard(h, [] { throw device_lost_t{}; }, [&quarantined]() noexcept { quarantined = true; }, true);
        g_deny = true; g_denied = 0;                        // the CPU part then fails with memory exhausted
        throw std::bad_alloc();
    } catch (const std::bad_alloc &) {
    }
    g_deny = false;
    CHECK(g_denied == 0);                                   // the unwind path tried no allocation (the old guard needed three make_shared and keep-list growth)
    CHECK(quarantined);
    CHECK(keep.size() == 2);
    if (keep.size() == 2) {
        const xfer_t & k = *(const xfer_t *) keep[1].get();
        CHECK(k.rid.data() == rid_at && k.packs.size() == 1 && k.packs[0].data() == pack_at && k.res.data() == res_at);
        CHECK(k.rid[15] == 3 && k.packs[0][63] == 0x5a);
    }
    // a wait that is confirmed during the unwind: released, nothing kept, no quarantine
    bool waited = false;
    quarantined = false;
    try {
        mcguard::xfer_hold_t<xfer_t> h;
        h.arm(keep);
        auto g = mcguard::make_wait_guard(h, [&waited] { waited = true; }, [&quarantined]() noexcept { quarantined = true; }, true);
        throw std::runtime_error("cpu part");
    } catch (const std::runtime_error &) {
    }
    CHECK(waited && !quarantined && keep.size() == 2);
    // disarmed (the code path waited and released itself): the guard neither waits nor touches the keep list
    waited = false;
    {
        mcguard::xfer_hold_t<xfer_t> h;
        h.arm(keep);
        auto g = mcguard::make_wait_guard(h, [&waited] { waited = true; }, [&quarantined]() noexcept { quarantined = true; }, true);
        h.release();
        g.armed = false;
    }
    CHECK(!waited && !quarantined && keep.size() == 2);
    // arm() that cannot allocate throws before anything was submitted, and registers nothing
    bool threw = false;
    {
        mcguard::xfer_hold_t<xfer_t> h;
        g_deny = true;
        try { h.arm(keep); } catch (const std::bad_alloc &) { threw = true; }
        g_deny = false;
        CHECK(threw && !h.armed() && keep.size() == 2);
    }
}

int main() {
    // the default: unset or empty catches; 0/off/false/no opts out; 2 injects; other on-values catch
    CHECK(mcguard::catch_mode(nullptr) == 1 && mcguard::catch_mode("") == 1 && mcguard::catch_mode("1") == 1 && mcguard::catch_mode("on") == 1);
    CHECK(mcguard::catch_mode("0") == 0 && mcguard::catch_mode("off") == 0 && mcguard::catch_mode("false") == 0 && mcguard::catch_mode("no") == 0);
    CHECK(mcguard::catch_mode("2") == 2);

    int calls = 0, failures = 0;
    std::string why;
    bool injected = false;
    auto failed = [&](const char * w) { failures++; why = w; };
    auto ok_block = [&] { calls++; return true; };
    auto throwing_block = [&]() -> bool { calls++; throw std::runtime_error("vk::OutOfDeviceMemoryError"); };

    CHECK(mcguard::guarded(1, injected, ok_block, failed) && calls == 1 && failures == 0);                        // no fault: result passes through
    CHECK(!mcguard::guarded(1, injected, [&] { calls++; return false; }, failed) && failures == 0);              // a plain "no" is not a failure
    CHECK(!mcguard::guarded(1, injected, throwing_block, failed) && failures == 1 && why == "vk::OutOfDeviceMemoryError");   // the throw is caught
    // ggml-vulkan throws vk::SystemError, a std::system_error: also a std::exception
    CHECK(!mcguard::guarded(1, injected, [&]() -> bool { throw std::system_error(std::make_error_code(std::errc::not_enough_memory)); }, failed) && failures == 2);

    bool threw = false;
    try { mcguard::guarded(0, injected, throwing_block, failed); } catch (const std::exception &) { threw = true; }
    CHECK(threw && failures == 2);                                                                                 // =0: unchanged, the throw escapes

    calls = 0; failures = 0; injected = false;
    CHECK(!mcguard::guarded(2, injected, ok_block, failed) && calls == 0 && failures == 1 && why == "injected by NJAE_GPU_CATCH=2");   // first block: injected
    CHECK(mcguard::guarded(2, injected, ok_block, failed) && calls == 1 && failures == 1);                          // only once
    // PLUGIN-1404: bounded back-off after a throw (64, 128, 256, 512 graphs), off for good with the 5th throw
    CHECK(mcguard::throw_backoff_graphs(1) == 64 && mcguard::throw_backoff_graphs(2) == 128 && mcguard::throw_backoff_graphs(4) == 512);
    CHECK(mcguard::throw_backoff_graphs(5) == 0 && mcguard::throw_backoff_graphs(6) == 0 && mcguard::throw_backoff_graphs(100) == 0);
    CHECK(mcguard::throw_backoff_graphs(0) == 64);
    xfer_hold_checks();
    if (fails) {
        fprintf(stderr, "%d checks failed\n", fails);
        return 1;
    }
    printf("gpu-guard checks passed\n");
    return 0;
}
