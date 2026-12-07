// moe-cache: the executor, cache-policy and tuning switches the state_t constructor takes from the environment, as parsers that need no state_t
// (tests/config_test.cpp). A PARTIAL configuration: model files, file views, memory sizing and GPU settings are still read in the constructor, between the
// work they control, and the one-off getenv calls elsewhere in the plugin stay where they are.
// Each parser writes into `c` (the state_t itself, or config_t in a test) and only when the variable is set: the default is whatever `c` already holds.
// `env` looks a variable up (getenv); messages go to stderr from the same places in the start-up as before.
#pragma once
#include "mc_env.h"
#include "mc_test_skip.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mccfg {

// the values and their defaults; state_t declares the same names (src/mc_state_*.h), a test uses this
struct config_t {
    bool   exec_on = true, exec_force = false, exec_fuse = true, exec_check = false, exec_ccd = false, tiled_cache = false;
    bool   rb_on = true, defer_evict = false;
    int    test_skip_pct = -1, exec_chunk = 128, exec_maxcol = 8, exec_threads = 0, exec_ecores = 0, exec_readers = 4;
    int    rb_idle_ms = 1500, route_mode = 0, fewer = 0, route_keep = -1, route_drop = 2, scan_tokens = 32;
    size_t rb_cap_bytes = (size_t) 512 << 20, defer_cap = (size_t) 256 << 20;
    double rb_gain = 2.0;
};

// the worker threads for parallel reads besides the caller
template <class Env> void read_io_threads(int & n_io, Env env) {
    if (const char * v = env("MOE_CACHE_IO_THREADS")) {
        n_io = std::max(0, std::min(63, atoi(v) - 1));
    }
}

template <class C, class Env> void read_exec(C & c, Env env) {
    if (const char * ex = env("MOE_CACHE_EXEC")) {
        c.exec_on = strcmp(ex, "0") != 0;
        c.exec_force = strcmp(ex, "2") == 0;        // tests: never step aside, even when everything is resident and bandwidth-bound
    }
    if (const char * v = env("MOE_CACHE_TEST_SKIP_PCT")) {     // TEST-1170: timing only
        c.test_skip_pct = mctestskip::parse_pct(v);
        if (c.test_skip_pct >= 0) {
            c.exec_force = true;       // the executor must run every step (no step-aside), or nothing would be skipped when the experts are resident
            fprintf(stderr, "moe-cache: WARNING: MOE_CACHE_TEST_SKIP_PCT=%d is ON: %d %% of the CPU expert picks are NOT computed, output is not valid, timing test only "
                    "(executor forced)%s\n", (int) c.test_skip_pct, (int) c.test_skip_pct, c.exec_on ? "" : "; MOE_CACHE_EXEC=0: the executor is off, so NOTHING is skipped");
        } else if (*v) {
            fprintf(stderr, "moe-cache: MOE_CACHE_TEST_SKIP_PCT='%s' is not a number from 0 to 100: ignored, switch is OFF\n", v);
        }
    }
    if (const char * v = env("MOE_CACHE_EXEC_FUSE")) {
        c.exec_fuse = mcenv::flag_value(v, true);
    }
    if (const char * v = env("MOE_CACHE_EXEC_CHUNK")) {
        c.exec_chunk = std::max(1, std::min(4096, atoi(v)));
    }
}

// what set_policy() is given
struct policy_t {
    bool   classlru = false;
    int    classes = 4;
    double half_life = 128.0;
};

// the eviction policy and the idle rebalance
template <class C, class Env> policy_t read_policy(C & c, Env env) {
    policy_t p;
    if (const char * v = env("MOE_CACHE_POLICY")) {
        if (strcmp(v, "classlru") == 0) {
            p.classlru = true;
        } else if (*v && strcmp(v, "lru") != 0) {
            fprintf(stderr, "moe-cache: warning: MOE_CACHE_POLICY=%s is not known (lru, classlru): using lru\n", v);
        }
    }
    if (const char * v = env("MOE_CACHE_IDLE_REBALANCE")) {
        c.rb_on = strcmp(v, "0") != 0;
    }
    if (const char * v = env("MOE_CACHE_IDLE_REBALANCE_MS")) {
        c.rb_idle_ms = std::max(0, atoi(v));
        c.rb_on = c.rb_on && c.rb_idle_ms > 0;      // 0 = off
    }
    if (const char * v = env("MOE_CACHE_IDLE_REBALANCE_MB")) {
        c.rb_cap_bytes = (size_t) std::max(1, atoi(v)) << 20;
    }
    if (const char * v = env("MOE_CACHE_IDLE_REBALANCE_GAIN")) {
        c.rb_gain = std::max(1.0, atof(v));
    }
    if (const char * v = env("MOE_CACHE_CLASSES")) {
        p.classes = atoi(v);
    }
    if (const char * v = env("MOE_CACHE_HALFLIFE")) {
        p.half_life = atof(v);
    }
    return p;
}

// approximate routing and the executor's tuning; max_col = the most tokens per step the executor can take
template <class C, class Env> void read_tuning(C & c, int max_col, Env env) {
    if (const char * v = env("MOE_CACHE_ROUTE")) {
        c.route_mode = strcmp(v, "skip") == 0 ? 1 : 0;
        if (strcmp(v, "subst") == 0) {      // removed (owner 2026-11-20): it put a different expert's weights in place of the picked one, with no quality gate
            fprintf(stderr, "moe-cache: MOE_CACHE_ROUTE=subst was removed (it replaced a picked expert by a different one); routing stays exact. MOE_CACHE_ROUTE=skip is the remaining approximate mode\n");
        }
    }
    if (const char * v = env("MOE_CACHE_FEWER")) {
        c.fewer = std::max(0, std::min(64, atoi(v)));
    }
    if (const char * v = env("MOE_CACHE_ROUTE_KEEP")) {
        c.route_keep = atoi(v);
    }
    if (const char * v = env("MOE_CACHE_ROUTE_DROP")) {
        c.route_drop = std::max(0, atoi(v));
    }
    if (const char * v = env("MOE_CACHE_SCAN_TOKENS")) {
        c.scan_tokens = std::max(0, atoi(v));
    }
    if (const char * v = env("MOE_CACHE_TILED_CACHE")) {
        c.tiled_cache = strcmp(v, "0") != 0;
    }
    if (const char * v = env("MOE_CACHE_EXEC_CHECK")) {
        c.exec_check = strcmp(v, "0") != 0;
    }
    if (const char * v = env("MOE_CACHE_EXEC_MAXCOL")) {
        c.exec_maxcol = std::max(1, std::min(max_col, atoi(v)));
    }
    if (const char * v = env("MOE_CACHE_EXEC_THREADS")) {
        c.exec_threads = std::max(0, std::min(64, atoi(v)));
    }
    if (const char * v = env("MOE_CACHE_EXEC_ECORES")) {
        c.exec_ecores = std::max(0, std::min(32, atoi(v)));
    }
    if (const char * v = env("MOE_CACHE_EXEC_READERS")) {
        c.exec_readers = std::max(1, std::min(16, atoi(v)));
    }
    if (const char * v = env("MOE_CACHE_CCD_SPLIT")) {       // DECODE-923: default off until a PC A/B shows the gain
        c.exec_ccd = mcenv::flag_value(v, false);
    }
    if (const char * v = env("MOE_CACHE_DEFER_EVICT")) {     // DECODE-123: default off until a PC A/B shows the gain
        c.defer_evict = mcenv::flag_value(v, false);
    }
    if (const char * v = env("MOE_CACHE_DEFER_EVICT_MB")) {
        c.defer_cap = (size_t) std::max(1, std::min(65536, atoi(v))) << 20;
    }
}

}
