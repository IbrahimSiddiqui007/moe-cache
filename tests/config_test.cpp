// TOOLS-1419: the switch parsers of src/mc_config.h with a made-up environment: unset keeps the default, clamps, and the values that change two things at once
#include "mc_config.h"
#include <cstdio>
#include <map>
#include <string>

static int fails = 0;
#define CHECK(c, what) do { if (!(c)) { printf("FAIL %s\n", what); fails++; } } while (0)

struct env_t {
    std::map<std::string, std::string> v;
    const char * operator()(const char * n) const { auto it = v.find(n); return it == v.end() ? nullptr : it->second.c_str(); }
};

static mccfg::config_t all(const env_t & e, mccfg::policy_t * p = nullptr) {
    mccfg::config_t c;
    mccfg::read_exec(c, e);
    const mccfg::policy_t got = mccfg::read_policy(c, e);
    if (p) { *p = got; }
    mccfg::read_tuning(c, 8, e);
    return c;
}

int main() {
    mccfg::policy_t p;
    mccfg::config_t d, c = all(env_t{}, &p);
    CHECK(c.exec_on == d.exec_on && c.exec_chunk == d.exec_chunk && c.rb_on == d.rb_on && c.route_keep == d.route_keep && c.defer_cap == d.defer_cap, "unset keeps the defaults");
    CHECK(!p.classlru && p.classes == 4 && p.half_life == 128.0, "unset policy: lru, 4 classes, half life 128");
    int io = 3;
    mccfg::read_io_threads(io, env_t{});                                  CHECK(io == 3, "IO_THREADS unset");
    mccfg::read_io_threads(io, env_t{{{"MOE_CACHE_IO_THREADS", "0"}}});   CHECK(io == 0, "IO_THREADS 0: no extra worker");
    mccfg::read_io_threads(io, env_t{{{"MOE_CACHE_IO_THREADS", "900"}}}); CHECK(io == 63, "IO_THREADS is capped");
    c = all(env_t{{{"MOE_CACHE_EXEC", "2"}}});                            CHECK(c.exec_on && c.exec_force, "EXEC=2: on and forced");
    c = all(env_t{{{"MOE_CACHE_EXEC", "0"}}});                            CHECK(!c.exec_on && !c.exec_force, "EXEC=0: off");
    c = all(env_t{{{"MOE_CACHE_TEST_SKIP_PCT", "30"}}});                  CHECK(c.test_skip_pct == 30 && c.exec_force, "TEST_SKIP_PCT forces the executor");
    c = all(env_t{{{"MOE_CACHE_TEST_SKIP_PCT", "junk"}}});                CHECK(c.test_skip_pct < 0 && !c.exec_force, "a junk skip percentage is off");
    c = all(env_t{{{"MOE_CACHE_IDLE_REBALANCE_MS", "0"}}});               CHECK(!c.rb_on && c.rb_idle_ms == 0, "IDLE_REBALANCE_MS=0 is off");
    c = all(env_t{{{"MOE_CACHE_IDLE_REBALANCE", "0"}, {"MOE_CACHE_IDLE_REBALANCE_MS", "50"}}}); CHECK(!c.rb_on, "off stays off with a delay given");
    c = all(env_t{{{"MOE_CACHE_IDLE_REBALANCE_MB", "-1"}, {"MOE_CACHE_IDLE_REBALANCE_GAIN", "0"}}}); CHECK(c.rb_cap_bytes == (size_t) 1 << 20 && c.rb_gain == 1.0, "rebalance floors");
    c = all(env_t{{{"MOE_CACHE_POLICY", "classlru"}, {"MOE_CACHE_CLASSES", "7"}, {"MOE_CACHE_HALFLIFE", "3"}}}, &p); CHECK(p.classlru && p.classes == 7 && p.half_life == 3.0, "classlru settings");
    c = all(env_t{{{"MOE_CACHE_ROUTE", "skip"}}});                        CHECK(c.route_mode == 1, "ROUTE=skip");
    c = all(env_t{{{"MOE_CACHE_ROUTE", "subst"}}});                       CHECK(c.route_mode == 0, "ROUTE=subst was removed: exact");
    c = all(env_t{{{"MOE_CACHE_EXEC_MAXCOL", "64"}, {"MOE_CACHE_EXEC_READERS", "0"}, {"MOE_CACHE_FEWER", "100"}}}); CHECK(c.exec_maxcol == 8 && c.exec_readers == 1 && c.fewer == 64, "clamps");
    c = all(env_t{{{"MOE_CACHE_DEFER_EVICT", "1"}, {"MOE_CACHE_DEFER_EVICT_MB", "64"}, {"MOE_CACHE_CCD_SPLIT", "on"}}}); CHECK(c.defer_evict && c.defer_cap == (size_t) 64 << 20 && c.exec_ccd, "opt-ins");
    printf("config_test: %s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}
