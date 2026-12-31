// The exception guard around the long-prompt GPU block (audit AUD-002). Header-only, no ggml: tests/gpu_guard_test.cpp includes it with a throwing mock.
// ggml-vulkan reports a failed allocation (staging or pool memory another program took in the meantime) or a lost device by throwing a C++ exception.
// Nothing in the plugin's GPU block caught it, so the exception unwound through llama_decode and ended the server mid-request. The guard turns it into
// "this block stays on the CPU" (same tokens, slower) and remembers it so no further GPU block is tried.
#pragma once
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "mc_env.h"

namespace mcguard {

// MOE_CACHE_GPU_CATCH: unset or empty -> 1 (catch, the default); 0/off/false/no -> 0 (do not catch, as before 0.3.6); 2 -> 2 (catch and inject one
// fault at the first block: for test runs); any other on-value -> 1.
inline int catch_mode(const char * v) {
    if (!v || !*v) {
        return 1;
    }
    if (!mcenv::flag_value(v, true)) {
        return 0;
    }
    char * end = nullptr;
    const long n = strtol(v, &end, 10);
    return (end != v && n >= 2) ? 2 : 1;
}

// PLUGIN-1404: after a GPU block threw, blocks stay on the CPU for a number of graphs that doubles with each throw (64, 128, 256, 512), then the GPU is tried
// again; the fifth throw switches the GPU blocks off for the life of the process (a GPU that keeps failing). Returns the number of graphs to wait,
// or 0 = off for good. `fails` counts this throw too (first throw = 1).
inline unsigned long long throw_backoff_graphs(int fails) {
    const int max_throws = 5;      // the 5th throw: off for good
    if (fails < 1) fails = 1;
    if (fails >= max_throws) return 0;
    return 64ull << (fails - 1);
}

// Runs `run()` (returns bool: block done on the GPU). mode 0: no guard. Otherwise a std::exception out of it (or the injected one, once, in mode 2)
// is caught: `failed(what)` is called and the result is false. `injected` is the caller's once-only flag for mode 2.
template <class Failed>
void report(Failed && failed, const char * what) noexcept;

template <class Run, class Failed>
bool guarded(int mode, bool & injected, Run && run, Failed && failed) {
    if (mode <= 0) {
        return run();
    }
    try {
        if (mode >= 2 && !injected) {
            injected = true;
            throw std::runtime_error("injected by NJAE_GPU_CATCH=2");
        }
        return run();
    } catch (const std::exception & e) {
        report(failed, e.what());
        return false;
    } catch (...) {
        report(failed, "unknown exception");
        return false;
    }
}

// The failure handler must not throw out of the catch (it syncs and talks to the same GPU that just failed): anything it throws is dropped.
template <class Failed>
void report(Failed && failed, const char * what) noexcept {
    try {
        failed(what);
    } catch (...) {
    }
}

// Runs `undo` when the scope ends, also when an exception unwinds it, unless release() ran. Used to put graph nodes back (op switched to NONE for the GPU,
// buffer tagged for the repack kernel) so an exception can never leave a node of llama.cpp's graph changed.
template <class Undo>
struct scope_undo {
    Undo undo;
    bool armed = true;
    explicit scope_undo(Undo u) : undo(std::move(u)) {}
    scope_undo(const scope_undo &) = delete;
    scope_undo & operator=(const scope_undo &) = delete;
    void run() {            // undo now (the normal path); the destructor then does nothing
        if (armed) {
            armed = false;
            undo();
        }
    }
    ~scope_undo() {
        if (armed) {
            try { undo(); } catch (...) {}
        }
    }
};
template <class Undo>
scope_undo<Undo> make_undo(Undo u) { return scope_undo<Undo>(std::move(u)); }

// ENGINE-2026 (Codex b501df42 #3): host buffers an async GPU copy still reads or writes. arm() puts ONE owner of all of them in the backend's keep list
// BEFORE the first submission: that is the only allocation, and if it throws nothing is outstanding yet. release() drops the registration only after a
// confirmed wait (erase moves shared pointers: no allocation). A wait that fails or cannot run leaves the owner registered, so the unwind path allocates
// nothing and no buffer is freed under the GPU; the keep list frees it at teardown. (Before, the failed-wait path moved each buffer into a new shared
// pointer: a bad_alloc there was swallowed and the buffer was destroyed while the GPU might still use it.)
template <class T>
struct xfer_hold_t {
    std::vector<std::shared_ptr<void>> * keep = nullptr;
    std::shared_ptr<T> held;
    xfer_hold_t() = default;
    xfer_hold_t(const xfer_hold_t &) = delete;
    xfer_hold_t & operator=(const xfer_hold_t &) = delete;
    T & arm(std::vector<std::shared_ptr<void>> & k) {
        auto p = std::make_shared<T>();
        k.push_back(p);                 // may throw: nothing was submitted yet
        keep = &k;
        held = std::move(p);
        return *held;
    }
    bool armed() const noexcept { return keep != nullptr; }
    void release() noexcept {           // the GPU is confirmed done with the buffers
        if (!keep) {
            return;
        }
        for (auto it = keep->end(); it != keep->begin();) {
            --it;
            if (it->get() == (void *) held.get()) {
                keep->erase(it);
                break;
            }
        }
        keep = nullptr;                 // `held` stays: the caller still reads the result; the destructor lets go of it
    }
    void abandon() noexcept {           // completion not confirmed: the keep list owns the buffers until teardown
        keep = nullptr;
    }
    ~xfer_hold_t() { held.reset(); }    // never takes the owner out of the keep list on its own: only a confirmed wait (release) does
};

// ENGINE-2026: the unwind guard of the async hybrid copies (src/mc_hybrid.inl), here so tests/gpu_guard_test.cpp runs the real one (critic-2 bf4df568 N5).
// Declared after the hold and destroyed first on every exit. Armed (copies were queued and not yet waited for): waits once; a confirmed wait releases the
// owner, a wait that throws leaves it with the keep list and calls failed() (the quarantine). Nothing in here allocates; failed() must not either.
template <class T, class Wait, class Failed>
struct wait_guard_t {
    xfer_hold_t<T> & hold;
    Wait wait;
    Failed failed;
    bool armed;
    ~wait_guard_t() {
        if (!armed) {
            return;
        }
        bool done = false;
        try { wait(); done = true; } catch (...) {}
        if (done) {
            hold.release();
        } else {
            hold.abandon();
            failed();
        }
    }
};
template <class T, class Wait, class Failed>
wait_guard_t<T, Wait, Failed> make_wait_guard(xfer_hold_t<T> & h, Wait w, Failed f, bool armed) {
    return wait_guard_t<T, Wait, Failed>{ h, std::move(w), std::move(f), armed };
}

}  // namespace mcguard
