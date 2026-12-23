// moe-cache plugin part: the plugin's own threads and process exit (ENGINE-1620). Plain C++, so tests/threads_test.cpp checks it alone.
//
// A std::thread destroyed or assigned while it is still joinable calls std::terminate ("terminate called without an active exception", SIGABRT).
// The 12-21 abort at server stop (swift_v2.log, llama-server b12969) came from llama.cpp itself: b12969's second Ctrl+C calls exit(1) from the
// signal handler while main() is inside clean_up -> stream_session_manager::stop_gc(), which has already cleared `running`; the static
// g_stream_sessions' destructor then skips the join and its gc_thread is destroyed joinable. b13565 (our pin) calls std::_Exit(1) there instead.
// The plugin's audit found two ways the plugin could do the same, closed here:
//   1. exit() called ON one of the plugin's threads: the exit guard's delete would join that thread from itself (std::system_error inside a
//      destructor -> terminate). mark_own() at the top of every plugin thread lets the guard see it and leave the state alone (as on a busy exit).
//   2. a thread member started again while the old one still runs (a model unloaded and loaded again while the read-ahead of the first runs):
//      respawn() joins the old one first, under the owner's mutex, so start and join cannot interleave.
#pragma once

#include <atomic>
#include <mutex>
#include <thread>
#include <utility>

namespace mcthr {

// true on a thread the plugin started (set by mark_own as its first step)
inline bool & own_flag() { static thread_local bool own = false; return own; }
inline void mark_own() { own_flag() = true; }
inline bool on_own_thread() { return own_flag(); }

// join unless it is the calling thread (a join of itself throws, and a destructor that throws ends the process): that one is detached instead
inline void join_safe(std::thread & t) {
    if (!t.joinable()) { return; }
    if (t.get_id() == std::this_thread::get_id()) { t.detach(); return; }
    t.join();
}

// start `fn` on `t`; a thread still in `t` is joined first. `mu` is the lock every join of `t` also takes (join_locked), so the two never race.
template <class F>
void respawn(std::mutex & mu, std::thread & t, F && fn) {
    std::lock_guard<std::mutex> lk(mu);
    join_safe(t);
    t = std::thread([f = std::forward<F>(fn)]() mutable { mark_own(); f(); });
}

inline void join_locked(std::mutex & mu, std::thread & t) {
    std::lock_guard<std::mutex> lk(mu);
    join_safe(t);
}

// ENGINE-1660: ask the thread in `t` to stop and join it, with the stop flag set UNDER `mu`. Setting the flag before taking `mu` lets a restart that
// holds `mu` in between (join the old thread, clear the flag, start a new one) clear it again: the join then waits for the whole new run.
// The flag stays set; the caller clears it when it may run again.
inline void stop_join(std::mutex & mu, std::thread & t, std::atomic<bool> & stop) {
    std::lock_guard<std::mutex> lk(mu);
    stop = true;
    join_safe(t);
}

}   // namespace mcthr
