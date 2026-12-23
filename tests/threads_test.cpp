// ENGINE-1620: shutdown / reload stress test for the plugin's thread rules (src/mc_threads.h, src/mc_exit.h).
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/threads_test.cpp -o /tmp/threads_test -lpthread && /tmp/threads_test
// Each exit case runs in a forked child, so an abort (SIGABRT from std::terminate) is seen as the child's status instead of ending the test.
// The "old" controls run the code shape the plugin had before the fix and must abort: they show the test catches the bug.
#include "mc_exit.h"
#include "mc_threads.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

// a small stand-in for state_t: worker threads that wait for `stop`, joined by stop_threads(), and a static exit guard like state_exit_t
struct mini_state_t {
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> th;
    std::atomic<int> started{0};
    bool old_join = false;            // the code before the fix: a plain join (of itself too)
    void start(int n, bool mark) {
        for (int i = 0; i < n; i++) {
            th.emplace_back([this, mark] {
                if (mark) { mcthr::mark_own(); }
                started++;
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this] { return stop; });
            });
        }
        while (started.load() < n) { std::this_thread::yield(); }
    }
    ~mini_state_t() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        for (auto & t : th) {
            if (old_join) { if (t.joinable()) { t.join(); } } else { mcthr::join_safe(t); }
        }
    }
};

static mini_state_t * g_s = nullptr;
static bool g_old_guard = false;
struct mini_exit_t {
    ~mini_exit_t() {
        if (!g_s) { return; }
        const bool own = g_old_guard ? false : mcthr::on_own_thread();
        if (mcexit::choose(false, true, 0, own) == mcexit::action::delete_state) { delete g_s; }
        // leave_state: the threads are left to the system, as the plugin does on a busy exit
    }
};
static mini_exit_t g_guard;

// runs fn in a child; returns its wait status
template <class F> static int in_child(F fn) {
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        fn();
        _exit(97);            // fn must end the process itself
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return st;
}
static bool clean(int st, int code) { return WIFEXITED(st) && WEXITSTATUS(st) == code; }
static bool aborted(int st) { return WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT; }

static void silence_stderr() { const int fd = open("/dev/null", O_WRONLY); if (fd >= 0) { dup2(fd, 2); close(fd); } }

int main() {
    using mcexit::action;
    // the choice: exit on one of our threads leaves the state alone
    CHECK(mcexit::choose(false, true, 0, true) == action::leave_state);
    CHECK(mcexit::choose(false, true, 0, false) == action::delete_state);
    CHECK(!mcthr::on_own_thread());

    // 1. exit() on the main thread with the threads alive (Linux exit, b12969's second Ctrl+C from a handler on the main thread): delete, join, exit 0
    for (int rep = 0; rep < 20; rep++) {
        const int st = in_child([] { g_s = new mini_state_t; g_s->start(6, true); exit(0); });
        CHECK(clean(st, 0));
    }

    // 2. exit() from a signal handler that runs while the main thread is busy (the server's second interrupt)
    for (int rep = 0; rep < 20; rep++) {
        const int st = in_child([] {
            g_s = new mini_state_t; g_s->start(4, true);
            signal(SIGINT, [](int) { exit(0); });
            raise(SIGINT);
            for (;;) { pause(); }
        });
        CHECK(clean(st, 0));
    }

    // 3. exit() called ON one of the plugin's threads (an abort path, a watchdog's exit): fixed = clean exit
    for (int rep = 0; rep < 20; rep++) {
        const int st = in_child([] {
            g_s = new mini_state_t; g_s->start(3, true);
            std::thread([] { mcthr::mark_own(); exit(5); }).detach();
            for (;;) { pause(); }
        });
        CHECK(clean(st, 5));
    }
    // 3b. control, the code before the fix: the guard deletes and the state joins its own exiting thread -> terminate (SIGABRT)
    {
        const int st = in_child([] {
            silence_stderr();
            g_old_guard = true;
            g_s = new mini_state_t; g_s->old_join = true;
            g_s->th.emplace_back([] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); exit(5); });
            for (;;) { pause(); }
        });
        CHECK(aborted(st));
    }
    // 3c. join_safe alone (old guard, new join) also keeps the process alive: the exiting thread is detached, the others joined
    {
        const int st = in_child([] {
            g_old_guard = true;
            g_s = new mini_state_t; g_s->start(2, true);
            g_s->th.emplace_back([] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); exit(6); });
            for (;;) { pause(); }
        });
        CHECK(clean(st, 6));
    }

    // 4. reload race: start and join of one thread member from two threads, many times (read-ahead of a model unloaded and loaded again)
    {
        const int st = in_child([] {
            std::mutex mu;
            std::thread t;
            std::atomic<bool> stop{false};
            std::atomic<int> runs{0};
            std::thread joiner([&] {
                for (int i = 0; i < 3000; i++) { mcthr::join_locked(mu, t); if ((i & 15) == 0) { std::this_thread::yield(); } }
            });
            for (int i = 0; i < 3000; i++) {
                mcthr::respawn(mu, t, [&runs, &stop, i] {
                    runs++;
                    if ((i & 7) == 0) { std::this_thread::sleep_for(std::chrono::microseconds(50)); }
                    (void) stop;
                });
            }
            joiner.join();
            mcthr::join_locked(mu, t);
            _exit(runs.load() == 3000 ? 0 : 2);
        });
        CHECK(clean(st, 0));
    }
    // 4b. control: assigning over a running thread (the shape before the fix) aborts
    {
        const int st = in_child([] {
            silence_stderr();
            std::thread t([] { std::this_thread::sleep_for(std::chrono::milliseconds(200)); });
            t = std::thread([] {});
            _exit(0);
        });
        CHECK(aborted(st));
    }
    // 5. respawned threads are marked as ours
    {
        std::mutex mu;
        std::thread t;
        std::atomic<int> own{-1};
        mcthr::respawn(mu, t, [&own] { own = mcthr::on_own_thread() ? 1 : 0; });
        mcthr::join_locked(mu, t);
        CHECK(own.load() == 1);
        CHECK(!mcthr::on_own_thread());
    }
    // 6. ENGINE-1660: an unload's stop-and-join racing a restart. The steps run in the order of the race: (a) the unload sets the flag, (b) the restart
    //    (holding the lock) joins the old run, clears the flag and starts a new run, (c) the unload joins. With the flag set before the lock (the old
    //    shape) the join waits for the whole new run; stop_join sets it under the lock, so the new run stops at its next check.
    {
        using clk = std::chrono::steady_clock;
        auto worker = [](std::atomic<bool> & stop) {
            return std::thread([&stop] {
                const auto t0 = clk::now();
                while (!stop.load() && clk::now() - t0 < std::chrono::milliseconds(1500)) {     // a read-ahead: checks the flag between batches
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            });
        };
        auto restart = [&worker](std::mutex & mu, std::thread & t, std::atomic<bool> & stop) {         // prefetch_start's steps
            std::lock_guard<std::mutex> lk(mu);
            if (t.joinable()) { stop = true; mcthr::join_safe(t); stop = false; }
            t = worker(stop);
        };
        double old_ms = 0, new_ms = 0;
        {   // the old shape: flag, (restart), join_locked
            std::mutex mu; std::thread t; std::atomic<bool> stop{false};
            t = worker(stop);
            stop = true;                        // (a)
            restart(mu, t, stop);               // (b)
            const auto t0 = clk::now();
            mcthr::join_locked(mu, t);          // (c)
            old_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        }
        {   // the fix: (restart), then stop_join (the flag is set under the lock, after any restart that held it)
            std::mutex mu; std::thread t; std::atomic<bool> stop{false};
            t = worker(stop);
            restart(mu, t, stop);
            const auto t0 = clk::now();
            mcthr::stop_join(mu, t, stop);
            new_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            CHECK(stop.load());                 // the flag stays set for the caller to clear
        }
        printf("threads_test: unload join after a racing restart: old shape %.0f ms, stop_join %.0f ms\n", old_ms, new_ms);
        CHECK(old_ms > 1000);                   // control: the old shape waits for the new run
        CHECK(new_ms < 300);
    }
    if (fails) { printf("threads_test: %d FAILED\n", fails); return 1; }
    printf("threads_test: ok\n");
    return 0;
}
