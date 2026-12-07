// DECODE-1436: the decode-only read-wait counter (src/mc_read_wait.h). Waits that overlap are counted once, each expert once, direct waits add up.
#include <cstdio>
#include <thread>
#include <vector>

#include "mc_read_wait.h"

static uint64_t t_fake = 0;
static uint64_t fake() { return t_fake; }

static int fails = 0;
static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    fails += ok ? 0 : 1;
}

int main() {
    {
        mcrdw::stat_t s;
        check(!s.on, "off until asked for");
        t_fake = 100; s.enter(true, fake);       // thread A starts to wait for expert 1
        t_fake = 110; s.enter(false, fake);      // thread B waits for another chunk of the same expert
        t_fake = 150; s.leave(fake);
        check(s.ns == 0, "nothing is booked while one thread still waits");
        t_fake = 170; s.leave(fake);
        check(s.ns == 70 && s.n == 1, "two overlapping waits for one expert: 70 ns of wall time, 1 read");
        t_fake = 500; s.enter(true, fake);
        t_fake = 530; s.leave(fake);
        check(s.ns == 100 && s.n == 2, "a later wait adds its own time; the gap between is not counted");
        s.add(25, 3);
        check(s.ns == 125 && s.n == 5, "a wait of the compute thread itself adds time and slices");
    }
    {   // real threads: never more than the wall time around them
        mcrdw::stat_t s;
        const uint64_t t0 = mcrdw::now_ns();
        std::vector<std::thread> th;
        for (int i = 0; i < 8; i++) {
            th.emplace_back([&s, i] {
                for (int k = 0; k < 200; k++) {
                    s.enter(i == 0);
                    std::this_thread::yield();
                    s.leave();
                }
            });
        }
        for (auto & t : th) {
            t.join();
        }
        const uint64_t wall = mcrdw::now_ns() - t0;
        check(s.ns <= wall && s.n == 200, "8 threads: booked time is at most the wall time, one count per first wait");
    }
    return fails ? 1 : 0;
}
