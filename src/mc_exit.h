// moe-cache plugin part: what the exit guard may do with the plugin state (AUD-013). Plain C++, so tests/exit_test.cpp can check the choice alone.
#pragma once

// before the glibc test at the end of this file: on glibc it is <unistd.h> (through <features.h>) that defines __GLIBC__, and the header must give
// the same answer whatever was included before it
#if defined(__linux__)
#include <cstdio>
#include <unistd.h>
#endif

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
// instead of going through the library destructors. Round 1 registered an on_exit handler, which ran last and was too late (aborted 1 of 2 on
// 12-28: everything registered after the plugin state had already run); round 3 leaves right after main returns when libmoe-cache-exit.so is
// preloaded (src/moe_cache_exit.cpp; round 2 had the wrapper inside the plugin, which only ran when the plugin itself was preloaded), and keeps
// on_exit only as the fallback (see the ENGINE-1863 design notes).
// fast_exit_wanted: the off switch (MOE_CACHE_FAST_EXIT=0, any value starting with 0 / n / N / f / F) and the driver check, given as plain inputs.
inline bool fast_exit_wanted(const char * env_value, bool nvidia_proprietary) {
    if (env_value && (env_value[0] == '0' || env_value[0] == 'n' || env_value[0] == 'N' || env_value[0] == 'f' || env_value[0] == 'F')) { return false; }
    return nvidia_proprietary;
}

// ENGINE-1863 round 3: which way the plugin leaves. wanted: fast_exit_wanted(); main_wrapped: this process's __libc_start_main is the exit library's
// (libmoe-cache-exit.so, which the launcher preloads in both load modes).
enum class fast_path { off, main_wrap, on_exit_fallback };

inline fast_path choose_fast_path(bool wanted, bool main_wrapped) {
    if (!wanted) { return fast_path::off; }
    return main_wrapped ? fast_path::main_wrap : fast_path::on_exit_fallback;
}

// The start line for the path taken (nullptr: off, nothing printed). log_drain: llama.cpp's logger symbols were found (said only on the
// start-main wrap; the on_exit fallback does not drain). String literals only, so nothing is allocated.
inline const char * fast_exit_line(fast_path p, bool log_drain) {
    if (p == fast_path::off) {
        return nullptr;
    }
    if (p == fast_path::on_exit_fallback) {
        return "moe-cache: fast exit on (on_exit fallback: libmoe-cache-exit.so is not preloaded, so it leaves with _exit after the plugin's own teardown only, "
               "which can still be too late; an NVIDIA driver race can abort the process at exit; MOE_CACHE_FAST_EXIT=0 turns it off)\n";
    }
    return log_drain
        ? "moe-cache: fast exit on (start-main wrap (libmoe-cache-exit.so): after main returns, the plugin's teardown, the llama.cpp log drain, then _exit; "
          "an NVIDIA driver race can abort the process at exit; MOE_CACHE_FAST_EXIT=0 turns it off)\n"
        : "moe-cache: fast exit on (start-main wrap (libmoe-cache-exit.so): after main returns, the plugin's teardown, no llama.cpp log drain (symbols not found), then _exit; "
          "an NVIDIA driver race can abort the process at exit; MOE_CACHE_FAST_EXIT=0 turns it off)\n";
}

// The wrapped main leaves with _exit only when this process made the plugin state and the fast exit is wanted: LD_PRELOAD is inherited by child
// processes (shells, router-mode children), which must keep their own exit handlers.
inline bool leave_after_main(bool state_made, bool wanted) { return state_made && wanted; }

}   // namespace mcexit

#if defined(__linux__) && defined(__GLIBC__)
namespace mcexit {

using main_fn = int (*)(int, char **, char **);

// Runs main; when after_main(rc) says so (it has run the plugin's teardown and the log drain), leaves right there with _exit(rc), which skips the
// exit handlers and library destructors (the NVIDIA driver's teardown, where the ENGINE-1852 race is); otherwise returns rc and libc exits as usual.
inline int run_main_then_leave(main_fn m, int argc, char ** argv, char ** envp, bool (*after_main)(int rc)) {
    const int rc = m(argc, argv, envp);
    if (after_main && after_main(rc)) {
        std::fflush(nullptr);
        _exit(rc);
    }
    return rc;
}

}   // namespace mcexit
#endif
