// UPSTREAM-659 (R22): a graph that runs for ever. Upstream llama.cpp issue 29926: after a GPU fault the Vulkan fence wait has no timeout, so llama_decode
// spins at 100 % CPU and no exception is raised (the plugin's exception guard cannot see it). A fence cannot be cancelled from here, so this watchdog does
// the part that can be done: it NOTICES a graph that has run longer than a limit, says so on stderr once per graph (and again at every doubling of the
// time), and with MOE_CACHE_GRAPH_WATCHDOG_ACTION=exit ends the process with that message so a supervisor restarts the server instead of leaving it spinning.
// Default: limit 900 s (a real 4096-token micro-batch on the CPU needs minutes at 256k), action = log only. MOE_CACHE_GRAPH_WATCHDOG_S=0 turns it off.
// A graph that returns late is NOT failed (it may have been correct, only slow). Header-only, no ggml: tests/watchdog_test.cpp.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <functional>
#include <mutex>
#include <condition_variable>
#include <thread>

namespace mcwatch {

struct watchdog_t {
    static const int SLOTS = 32;
    std::atomic<uint64_t> slot[SLOTS];       // REAL steady-clock ms of the start of each graph running on some thread (never bumped); 0 = free, 1 = being claimed
    std::atomic<uint64_t> slot_id[SLOTS];    // the identity of that graph, from graph_id (critic 2aed5a88 N1: the identity is NOT the start time, so more than one graph per ms cannot push the stamps ahead of the clock)
    std::atomic<uint64_t> graph_id{0};
    std::atomic<uint64_t> reports{0};         // lines printed since start (tests, stats)
    watchdog_t() { for (auto & x : slot) { x.store(0); } for (auto & x : slot_id) { x.store(0); } }
    uint64_t limit_ms = 900000;               // 0 = off
    bool exit_action = false;
    std::function<void(const char *)> say;    // the output line; default stderr
    std::function<void()> do_exit;            // default abort via std::_Exit(3) after the line

    static uint64_t now_ms() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() + 1;
    }
    // called by the compute entry: arm at graph start (returns the slot to pass to disarm; -1 when all slots are busy = this graph is not watched), disarm at its end
    int arm() {
        const uint64_t id = graph_id.fetch_add(1) + 1;
        for (int i = 0; i < SLOTS; i++) {
            uint64_t z = 0;
            if (slot[i].compare_exchange_strong(z, 1, std::memory_order_acq_rel)) {      // claimed: the watcher ignores the value 1
                slot_id[i].store(id, std::memory_order_relaxed);
                slot[i].store(now_ms(), std::memory_order_release);                      // publishes the real start (now_ms() is at least 1 + the epoch, so never 0 or 1)
                return i;
            }
        }
        return -1;
    }
    void disarm(int i) { if (i >= 0 && i < SLOTS) { slot[i].store(0, std::memory_order_release); } }
    // the start of the oldest graph still running (0 = none) and its identity
    uint64_t oldest(uint64_t & id) const {
        uint64_t m = 0; id = 0;
        for (int i = 0; i < SLOTS; i++) { const uint64_t v = slot[i].load(std::memory_order_acquire); if (v > 1 && (!m || v < m)) { m = v; id = slot_id[i].load(std::memory_order_relaxed); } }
        return m;
    }
    uint64_t oldest_ms() const { uint64_t id; return oldest(id); }

    // one poll: true when it printed. `last_report_ms` is the watcher's own memory of the last line for this graph (doubles each time)
    bool poll(uint64_t now, uint64_t & last_gid, uint64_t & next_ms) {
        uint64_t gid = 0;
        const uint64_t st = oldest(gid);          // a graph is told apart by its id, not by its start time
        if (!limit_ms || !st) { return false; }
        if (gid != last_gid) { last_gid = gid; next_ms = limit_ms; }
        const uint64_t ran = now > st ? now - st : 0;
        if (ran < next_ms) { return false; }
        char b[400];
        snprintf(b, sizeof(b), "moe-cache: a graph computed by the plugin's backend has been running for %.0f s (limit %.0f s): the GPU, or a CPU expert read, may be hung (upstream llama.cpp issue 29926: the Vulkan fence wait has no timeout, "
                 "so decode spins with no error). Nothing can cancel it from here; %s", ran / 1000.0, limit_ms / 1000.0,
                 exit_action ? "ending the process now (MOE_CACHE_GRAPH_WATCHDOG_ACTION=exit) so a supervisor can restart it" : "restart the server if it does not return (MOE_CACHE_GRAPH_WATCHDOG_ACTION=exit does that on its own)");
        if (say) { say(b); } else { fprintf(stderr, "%s\n", b); }
        reports.fetch_add(1);
        next_ms = ran * 2;
        if (exit_action) { if (do_exit) { do_exit(); } else { fflush(stderr);
#ifdef _WIN32
            TerminateProcess(GetCurrentProcess(), 3);      // ExitProcess would run DLL detach code that can hang on the very driver that hung (critic 644ebfd7 L2)
#endif
            std::_Exit(3); } }
        return true;
    }
};

// The watcher thread: polls every `period_ms`, stops when `stop` is set (joined by the owner). Not started at all when the limit is 0.
struct runner_t {
    watchdog_t & w;
    std::thread th;
    std::mutex mu; std::condition_variable cv; bool stop = false;
    explicit runner_t(watchdog_t & ww, unsigned period_ms = 1000) : w(ww) {
        if (!w.limit_ms) { return; }
        th = std::thread([this, period_ms] {
            uint64_t gid = 0, next = 0;
            std::unique_lock<std::mutex> lk(mu);
            while (!stop) {
                cv.wait_for(lk, std::chrono::milliseconds(period_ms), [this] { return stop; });
                if (stop) { break; }
                w.poll(watchdog_t::now_ms(), gid, next);
            }
        });
    }
    ~runner_t() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        if (th.joinable()) { th.join(); }
    }
};

// The plugin's own use: a detached watcher on a watchdog that is never destroyed (no join under the Windows loader lock: PLUGIN-1416; the system ends the
// thread with the process). Started once; nothing starts when the limit is 0.
inline void start_detached(watchdog_t * w, unsigned period_ms = 1000) {
    if (!w->limit_ms) { return; }
    std::thread([w, period_ms] {
        uint64_t gid = 0, next = 0;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
            w->poll(watchdog_t::now_ms(), gid, next);
        }
    }).detach();
}

}  // namespace mcwatch
