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

}   // namespace mcexit
