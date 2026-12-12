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
    int s0 = w.arm();
    const uint64_t t0 = w.oldest_ms();
    CHECK(!w.poll(t0 + 999, gid, next));                                      // under the limit
    CHECK(w.poll(t0 + 1000, gid, next) && lines.size() == 1);                 // at the limit: one line
    CHECK(lines[0].find("29926") != std::string::npos && lines[0].find("restart") != std::string::npos);
    CHECK(!w.poll(t0 + 1500, gid, next));                                     // not again before the time doubles
    CHECK(w.poll(t0 + 2000, gid, next) && lines.size() == 2);                 // again at twice the time
    w.disarm(s0);
    CHECK(!w.poll(t0 + 5000, gid, next));                                     // finished graphs are quiet
    int s1 = w.arm(); const uint64_t t1 = w.oldest_ms();
    CHECK(!w.poll(t1 + 500, gid, next) && w.poll(t1 + 1000, gid, next) && lines.size() == 3);   // a new graph starts from the limit again
    w.disarm(s1);
    // L3: two graphs at once (two threads): the first one finishing does not hide the second; the second finishing does not hide the first
    { mcwatch::watchdog_t m; m.limit_ms = 1000; std::vector<std::string> ml; m.say = [&](const char * s) { ml.push_back(s); }; uint64_t g = 0, x = 0;
      int a = m.arm(), b = m.arm(); const uint64_t ta = m.oldest_ms(); CHECK(a != b && a >= 0 && b >= 0);
      m.disarm(b); CHECK(m.oldest_ms() == ta && m.poll(ta + 1000, g, x) && ml.size() == 1);   // b ended: a is still watched
      m.disarm(a); CHECK(m.oldest_ms() == 0);
      a = m.arm(); b = m.arm(); m.disarm(a); const uint64_t tb = m.oldest_ms(); uint64_t g2 = 0, x2 = 0; CHECK(tb != 0 && m.poll(tb + 1000, g2, x2));   // a ended: b is still watched
      m.disarm(b);
      int full[mcwatch::watchdog_t::SLOTS + 1]; for (int i = 0; i <= mcwatch::watchdog_t::SLOTS; i++) { full[i] = m.arm(); } CHECK(full[mcwatch::watchdog_t::SLOTS] == -1);   // all slots busy: not watched, no crash
      for (int i = 0; i <= mcwatch::watchdog_t::SLOTS; i++) { m.disarm(full[i]); } CHECK(m.oldest_ms() == 0); }
    // N1 (critic 2aed5a88): many fast arm/disarm pairs must not push the start stamps ahead of the clock: a graph armed afterwards is reported at start + limit
    { mcwatch::watchdog_t f; f.limit_ms = 1000; std::vector<std::string> fl; f.say = [&](const char * s) { fl.push_back(s); }; uint64_t g = 0, x = 0;
      for (int i = 0; i < 200000; i++) { f.disarm(f.arm()); }
      const uint64_t before = mcwatch::watchdog_t::now_ms(); int a = f.arm(); const uint64_t st = f.oldest_ms(); const uint64_t after = mcwatch::watchdog_t::now_ms();
      CHECK(a >= 0 && st >= before && st <= after);                                  // the stamp is the real clock, not ahead of it
      CHECK(!f.poll(st + 999, g, x) && f.poll(st + 1000, g, x) && fl.size() == 1);   // and the alarm comes at the limit
      f.disarm(a); }
    // the limit 0 = off
    mcwatch::watchdog_t off; off.limit_ms = 0; int n = 0; off.say = [&](const char *) { n++; };
    uint64_t g2 = 0, x2 = 0; off.arm(); CHECK(!off.poll(off.oldest_ms() + 10000000, g2, x2) && n == 0);
    // the exit action: the line first, then the exit hook (not the real exit)
    mcwatch::watchdog_t ex; ex.limit_ms = 100; ex.exit_action = true; std::vector<std::string> el; bool exited = false;
    ex.say = [&](const char * s) { el.push_back(s); }; ex.do_exit = [&] { exited = true; };
    uint64_t g3 = 0, x3 = 0; ex.arm(); CHECK(ex.poll(ex.oldest_ms() + 100, g3, x3) && exited && el.size() == 1 && el[0].find("ending the process") != std::string::npos);
    // the real thread: a graph that stays armed gets reported, and the runner joins cleanly
    mcwatch::watchdog_t rw; rw.limit_ms = 60; int got = 0; rw.say = [&](const char *) { got++; };
    { mcwatch::runner_t r(rw, 10); int r1 = rw.arm(); std::this_thread::sleep_for(std::chrono::milliseconds(400)); rw.disarm(r1); }
    CHECK(got >= 1);
    { mcwatch::runner_t r(rw, 10); int r2 = rw.arm(); std::this_thread::sleep_for(std::chrono::milliseconds(15)); rw.disarm(r2); }   // a short graph: no new line
    printf(fails ? "watchdog: FAIL\n" : "watchdog: ok\n");
    return fails ? 1 : 0;
}
