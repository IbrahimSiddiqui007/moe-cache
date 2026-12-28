// AUD-013: the exit guard leaves the state alone while a graph is active, even when the cache lock happens to be free.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/exit_test.cpp -o /tmp/exit_test && /tmp/exit_test
#include "mc_exit.h"
#include <cstdio>
#include <cstring>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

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
    if (fails) return 1;
    printf("exit_test: ok\n");
    return 0;
}
