// AUD-013: the exit guard leaves the state alone while a graph is active, even when the cache lock happens to be free.
// ENGINE-1863 round 3: the fast exit path choice, its start line, and the wrapped main (fork test; the wrapper itself lives in libmoe-cache-exit.so,
// src/moe_cache_exit.cpp, and calls the plugin's moe_cache_after_main).
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/exit_test.cpp -o /tmp/exit_test && /tmp/exit_test
#include "mc_exit.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

#if defined(__linux__) && defined(__GLIBC__)
#include <sys/wait.h>
#include <unistd.h>

static char atexit_marker[512];
static char hook_marker[512];

static void write_marker(const char * path) {
    FILE * f = fopen(path, "w");
    if (f) {
        fputs("marker\n", f);
        fclose(f);
    }
}

static bool marker_exists(const char * path) { return access(path, F_OK) == 0; }

static void atexit_marker_fn() { write_marker(atexit_marker); }

// the fake main of the fork test: an atexit handler that leaves a marker, then 5
static int fake_main(int, char **, char **) {
    atexit(atexit_marker_fn);
    return 5;
}

static bool hook_leave(int) { write_marker(hook_marker); return true; }      // stands for the plugin's teardown and log drain, then leave
static bool hook_stay(int) { write_marker(hook_marker); return false; }      // nothing to do here: libc exits as usual

// one child through run_main_then_leave; true when it left with status 5 (false on a fork or wait failure)
static bool run_child(bool leave) {
    fflush(nullptr);                      // no stdio buffer for the child to write a second time
    const pid_t pid = fork();
    if (pid < 0) { return false; }
    if (pid == 0) {
        const int rc = mcexit::run_main_then_leave(fake_main, 0, nullptr, nullptr, leave ? hook_leave : hook_stay);
        if (leave) { _exit(90 + rc); }    // not reached when the hook leaves: 95 shows up as a wrong status
        exit(rc);                         // the hook stayed: libc's exit runs the atexit handler
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) { return false; }
    return WIFEXITED(status) && WEXITSTATUS(status) == 5;
}
#endif

int main() {
    using mcexit::action;
    CHECK(mcexit::choose(false, true, 0) == action::delete_state);          // idle server: threads joined, profile saved, state deleted
    CHECK(mcexit::choose(false, true, 1) == action::leave_state);           // lock free between two steps of a running graph (the old code deleted here)
    CHECK(mcexit::choose(false, true, 3) == action::leave_state);
    CHECK(mcexit::choose(false, false, 0) == action::leave_state);          // lock held
    CHECK(mcexit::choose(true, true, 0) == action::leave_state);            // Windows process teardown
    // ENGINE-1659: the line printed when the state is left names the reason
    CHECK(strstr(mcexit::leave_line(true, 0, true), "exit called on a plugin thread") != nullptr);          // own thread, no graph running
    CHECK(strstr(mcexit::leave_line(true, 2, true), "during a computation") != nullptr);                   // own thread while a graph runs
    CHECK(strstr(mcexit::leave_line(false, 0, true), "during a computation") != nullptr);                  // the lock held
    CHECK(strstr(mcexit::leave_line(true, 1, false), "during a computation") != nullptr);
    CHECK(strstr(mcexit::leave_line(false, 0, false), "during a computation") != nullptr);
    // ENGINE-1863: fast exit only with the NVIDIA proprietary driver, and MOE_CACHE_FAST_EXIT=0 (or no / false) turns it off
    CHECK(mcexit::fast_exit_wanted(nullptr, true));
    CHECK(mcexit::fast_exit_wanted("1", true));
    CHECK(mcexit::fast_exit_wanted("", true));
    CHECK(!mcexit::fast_exit_wanted(nullptr, false));
    CHECK(!mcexit::fast_exit_wanted("1", false));
    CHECK(!mcexit::fast_exit_wanted("0", true));
    CHECK(!mcexit::fast_exit_wanted("no", true));
    CHECK(!mcexit::fast_exit_wanted("false", true));
    CHECK(!mcexit::fast_exit_wanted("N", true));
    // ENGINE-1863 round 3: the way out. Not wanted: off, whatever the start; wanted and the exit library preloaded: leave right after main returns;
    // wanted and the exit library not preloaded: the on_exit fallback
    using mcexit::fast_path;
    CHECK(mcexit::choose_fast_path(false, false) == fast_path::off);
    CHECK(mcexit::choose_fast_path(false, true) == fast_path::off);
    CHECK(mcexit::choose_fast_path(true, true) == fast_path::main_wrap);
    CHECK(mcexit::choose_fast_path(true, false) == fast_path::on_exit_fallback);
    // the start line names the path and says whether the llama.cpp log drain was found; off prints nothing; every line names the off switch
    CHECK(mcexit::fast_exit_line(fast_path::off, true) == nullptr);
    CHECK(mcexit::fast_exit_line(fast_path::off, false) == nullptr);
    const char * wrap = mcexit::fast_exit_line(fast_path::main_wrap, true);
    const char * wrap_nodrain = mcexit::fast_exit_line(fast_path::main_wrap, false);
    const char * fallback = mcexit::fast_exit_line(fast_path::on_exit_fallback, true);
    const char * fallback_nodrain = mcexit::fast_exit_line(fast_path::on_exit_fallback, false);
    CHECK(wrap != nullptr && strstr(wrap, "start-main wrap") != nullptr);
    CHECK(wrap != nullptr && strstr(wrap, "start-main wrap (libmoe-cache-exit.so)") != nullptr);      // round 3: the wrapper is a library of its own
    CHECK(wrap != nullptr && strstr(wrap, "the llama.cpp log drain") != nullptr);
    CHECK(wrap != nullptr && strstr(wrap, "MOE_CACHE_FAST_EXIT=0") != nullptr);
    CHECK(wrap != nullptr && wrap[strlen(wrap) - 1] == '\n');
    CHECK(wrap_nodrain != nullptr && strstr(wrap_nodrain, "start-main wrap") != nullptr);
    CHECK(wrap_nodrain != nullptr && strstr(wrap_nodrain, "start-main wrap (libmoe-cache-exit.so)") != nullptr);
    CHECK(wrap_nodrain != nullptr && strstr(wrap_nodrain, "no llama.cpp log drain (symbols not found)") != nullptr);
    CHECK(wrap_nodrain != nullptr && strstr(wrap_nodrain, "the llama.cpp log drain") == nullptr);          // the drain is not claimed
    CHECK(wrap_nodrain != nullptr && strstr(wrap_nodrain, "MOE_CACHE_FAST_EXIT=0") != nullptr);
    CHECK(wrap_nodrain != nullptr && wrap_nodrain[strlen(wrap_nodrain) - 1] == '\n');
    CHECK(fallback != nullptr && strstr(fallback, "on_exit fallback") != nullptr);
    CHECK(fallback != nullptr && strstr(fallback, "libmoe-cache-exit.so is not preloaded") != nullptr);
    CHECK(fallback != nullptr && strstr(fallback, "which can still be too late") != nullptr);
    CHECK(fallback != nullptr && strstr(fallback, "MOE_CACHE_FAST_EXIT=0") != nullptr);
    CHECK(fallback != nullptr && fallback[strlen(fallback) - 1] == '\n');
    CHECK(fallback_nodrain == fallback);         // the fallback does not drain: the flag changes nothing
    // the wrapped main leaves only when this process made the plugin state (LD_PRELOAD is inherited by child processes) and the fast exit is wanted
    CHECK(mcexit::leave_after_main(true, true));
    CHECK(!mcexit::leave_after_main(true, false));
    CHECK(!mcexit::leave_after_main(false, true));
    CHECK(!mcexit::leave_after_main(false, false));

#if defined(__linux__) && defined(__GLIBC__)
    // ENGINE-1863: a child runs a fake main through run_main_then_leave (what the exit library's wrapper does). The hook says leave: status 5, the hook ran, the atexit handler
    // did not (that is the fix: the library destructors and the exit handlers after the plugin state are skipped)
    char dir[] = "/tmp/moe_cache_exit_test_XXXXXX";
    if (!mkdtemp(dir)) {
        printf("FAIL: mkdtemp\n");
        fails++;
    } else {
        snprintf(atexit_marker, sizeof(atexit_marker), "%s/atexit", dir);
        snprintf(hook_marker, sizeof(hook_marker), "%s/hook", dir);
        CHECK(run_child(true));
        CHECK(marker_exists(hook_marker));
        CHECK(!marker_exists(atexit_marker));
        unlink(hook_marker);
        unlink(atexit_marker);
        // the hook says stay: libc's exit runs the atexit handler, status 5
        CHECK(run_child(false));
        CHECK(marker_exists(atexit_marker));
        CHECK(marker_exists(hook_marker));
        unlink(atexit_marker);
        unlink(hook_marker);
        rmdir(dir);
    }
#endif

    if (fails) return 1;
    printf("exit_test: ok\n");
    return 0;
}
