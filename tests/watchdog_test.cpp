// UPSTREAM-659: src/mc_watchdog.h. No ggml, no model.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/watchdog_test.cpp -o /tmp/watchdog_test -lpthread && /tmp/watchdog_test
#include "mc_watchdog.h"
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    // polls by hand (no thread): the limit, the doubling, a new graph resets, idle says nothing
    mcwatch::watchdog_t w; w.limit_ms = 1000;
    std::vector<std::string> lines; w.say = [&](const char * s) { lines.push_back(s); };
    uint64_t gid = 0, next = 0;
    CHECK(!w.poll(mcwatch::watchdog_t::now_ms(), gid, next));                 // nothing running
    w.arm();
    const uint64_t t0 = w.started_ms.load();
    CHECK(!w.poll(t0 + 999, gid, next));                                      // under the limit
    CHECK(w.poll(t0 + 1000, gid, next) && lines.size() == 1);                 // at the limit: one line
    CHECK(lines[0].find("29926") != std::string::npos && lines[0].find("restart") != std::string::npos);
    CHECK(!w.poll(t0 + 1500, gid, next));                                     // not again before the time doubles
    CHECK(w.poll(t0 + 2000, gid, next) && lines.size() == 2);                 // again at twice the time
    w.disarm();
    CHECK(!w.poll(t0 + 5000, gid, next));                                     // finished graphs are quiet
    w.arm(); const uint64_t t1 = w.started_ms.load();
    CHECK(!w.poll(t1 + 500, gid, next) && w.poll(t1 + 1000, gid, next) && lines.size() == 3);   // a new graph starts from the limit again
    w.disarm();
    // the limit 0 = off
    mcwatch::watchdog_t off; off.limit_ms = 0; int n = 0; off.say = [&](const char *) { n++; };
    uint64_t g2 = 0, x2 = 0; off.arm(); CHECK(!off.poll(off.started_ms.load() + 10000000, g2, x2) && n == 0);
    // the exit action: the line first, then the exit hook (not the real exit)
    mcwatch::watchdog_t ex; ex.limit_ms = 100; ex.exit_action = true; std::vector<std::string> el; bool exited = false;
    ex.say = [&](const char * s) { el.push_back(s); }; ex.do_exit = [&] { exited = true; };
    uint64_t g3 = 0, x3 = 0; ex.arm(); CHECK(ex.poll(ex.started_ms.load() + 100, g3, x3) && exited && el.size() == 1 && el[0].find("ending the process") != std::string::npos);
    // the real thread: a graph that stays armed gets reported, and the runner joins cleanly
    mcwatch::watchdog_t rw; rw.limit_ms = 60; int got = 0; rw.say = [&](const char *) { got++; };
    { mcwatch::runner_t r(rw, 10); rw.arm(); std::this_thread::sleep_for(std::chrono::milliseconds(400)); rw.disarm(); }
    CHECK(got >= 1);
    { mcwatch::runner_t r(rw, 10); rw.arm(); std::this_thread::sleep_for(std::chrono::milliseconds(15)); rw.disarm(); }   // a short graph: no new line
    printf(fails ? "watchdog: FAIL\n" : "watchdog: ok\n");
    return fails ? 1 : 0;
}
