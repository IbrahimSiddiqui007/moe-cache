// moe-cache plugin part: what the exit guard may do with the plugin state (AUD-013). Plain C++, so tests/exit_test.cpp can check the choice alone.
#pragma once

namespace mcexit {

enum class action { delete_state, leave_state };

// process_exiting: Windows is already tearing the process down. lock_free: the cache lock could be taken. graph_active: graphs in flight.
// The lock is free for most of a graph (it is held only for short steps), so "lock free" alone does not mean "no graph is running": a forced exit
// (llama-server's second Ctrl+C calls exit(1)) mid-prompt would delete the state and the pool under the running compute threads.
// on_own_thread (ENGINE-1620): exit() was called on one of the plugin's own threads; deleting would join that thread from itself.
inline action choose(bool process_exiting, bool lock_free, int graph_active, bool on_own_thread = false) {
    return process_exiting || !lock_free || graph_active > 0 || on_own_thread ? action::leave_state : action::delete_state;
}

// ENGINE-1659: the line the exit guard prints when it leaves the state. A graph in flight (or the lock held) is named first; exit() on one of the
// plugin's own threads with no graph running gets its own line (it used to say "during a computation" though none may run).
inline const char * leave_line(bool lock_free, int graph_active, bool on_own_thread) {
    if (on_own_thread && lock_free && graph_active <= 0) {
        return "moe-cache: exit called on a plugin thread: threads left to the system, usage profile saved without waiting\n";
    }
    return "moe-cache: exit during a computation: threads left to the system, usage profile saved without waiting\n";
}

// ENGINE-1863 (ENGINE-1852: NVIDIA driver 620.85.02's shader-compiler thread reads memory the libc exit path has freed: llama-server aborts at
// exit about 6 runs in 8 on that laptop, stock too): on Linux with the NVIDIA proprietary driver the plugin leaves the process with _exit(status)
// once every exit handler registered after the plugin state (the state's own teardown and summary, patch 0101's hand-over line) has run.
// fast_exit_wanted: the off switch (MOE_CACHE_FAST_EXIT=0, any value starting with 0 / n / N / f / F) and the driver check, given as plain inputs.
inline bool fast_exit_wanted(const char * env_value, bool nvidia_proprietary) {
    if (env_value && (env_value[0] == '0' || env_value[0] == 'n' || env_value[0] == 'N' || env_value[0] == 'f' || env_value[0] == 'F')) { return false; }
    return nvidia_proprietary;
}

}   // namespace mcexit
