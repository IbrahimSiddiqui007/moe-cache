// Run by tests/decode_stats_test.py: the accounting of patch 0098 (ggml-dstats.h, taken out of the patch) with a fake clock, and the plugin's side of it.
#include <cassert>
#include <cstring>
#include <string>
#include "ggml-dstats.h"
#include "mc_decode_stats.h"
#undef NDEBUG
using namespace ggml_dstats_ns;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static int fake_pushes = 0, fake_pops = 0;
static int fake_push(int cat, size_t) { fake_pushes += cat == mcds::CPU_PLUGIN; return 1; }
static void fake_pop() { fake_pops++; }
static int fake_read(uint64_t *, int) { return 0; }
static int fake_line(char *, int) { return 0; }

int main() {
    // the plugin's copy of the layout must be the engine's
    static_assert((int) mcds::NCAT == (int) NCAT && (int) mcds::NVAL == (int) NVAL && (int) mcds::WAIT == (int) WAIT && (int) mcds::CPU_PLUGIN == (int) CPU_PLUGIN, "layout");

    totals_t t;
    thread_t th;
    // nothing is recorded outside a decode ubatch
    CHECK(!th.push(COPY, 10, 5));
    th.step(t, false, 100);
    CHECK(!th.push(COPY, 10, 105));
    // token 1: 1000 .. 2000
    th.step(t, true, 1000);
    CHECK(th.push(BUILD, 0, 1000));
    CHECK(th.push(COPY, 64, 1100));                 // a copy inside the build takes its time away from it
    th.pop(1150);
    th.pop(1200);
    CHECK(th.push(SUBMIT, 0, 1200));
    th.pop(1300);
    CHECK(th.push(CPU_PLUGIN, 0, 1300));
    CHECK(th.push(CPU_STOCK, 0, 1400));             // the plugin running on the CPU backend stays the plugin's time and is no second call
    CHECK(th.push(WAIT, 0, 1450));
    th.pop(1550);
    th.pop(1580);
    th.pop(1600);
    CHECK(th.push(COPY, 8, 1700));
    CHECK(th.push(COPY, 8, 1710));                  // nested copy (tensor_copy -> tensor_set): one call, its bytes once
    th.pop(1720);
    th.pop(1730);
    th.gpu(400, 3, 0);
    th.step(t, true, 2000);                         // the next token starts: token 1 is counted
    CHECK(t.steps == 1 && t.period_ns == 1000 && t.dropped == 0);
    CHECK(t.ns[BUILD] == 150 && t.ns[COPY] == 80 && t.ns[SUBMIT] == 100 && t.ns[CPU_PLUGIN] == 200 && t.ns[WAIT] == 100 && t.ns[CPU_STOCK] == 0);
    CHECK(t.calls[COPY] == 2 && t.calls[CPU_PLUGIN] == 1 && t.calls[WAIT] == 1 && t.calls[CPU_STOCK] == 0 && t.copy_bytes == 72);
    CHECK(t.gpu_ns == 400 && t.gpu_bufs == 3);
    uint64_t sum = 0;
    for (int k = 0; k < NCAT; k++) sum += t.ns[k];
    CHECK(sum == t.period_ns);                      // the categories are the whole token
    CHECK(t.long_ubatches == 1);                    // the prompt ubatch before token 1
    // the engine's CPU-backend scope around the plugin's compute: one plugin call, no stock call
    {
        totals_t u;
        thread_t w;
        w.step(u, true, 10);
        CHECK(w.push(CPU_STOCK, 0, 10));
        CHECK(w.push(CPU_PLUGIN, 0, 11));
        CHECK(w.push(CPU_STOCK, 0, 12));            // and the plugin's own use of the CPU backend
        w.pop(15);
        w.pop(18);
        w.pop(19);
        CHECK(w.push(CPU_STOCK, 0, 20));            // a real stock split
        w.pop(25);
        w.step(u, true, 30);
        CHECK(u.calls[CPU_PLUGIN] == 1 && u.calls[CPU_STOCK] == 1 && u.ns[CPU_PLUGIN] == 8 && u.ns[CPU_STOCK] == 6);
        uint64_t q[NVAL];
        read(u, q, NVAL);
        char o[1536];
        CHECK(line(q, o, sizeof(o)) > 0 && strstr(o, "gpu_busy_ms=not timed") && strstr(o, "--no-mtp"));
        CHECK(mcds::json(q, NVAL).find("\"gpu_busy_ns\":null") != std::string::npos);
    }
    // nothing but longer ubatches (a speculative run): the line says why there is nothing
    {
        totals_t u;
        thread_t w;
        w.step(u, false, 10);
        w.step(u, false, 20);
        uint64_t q[NVAL];
        read(u, q, NVAL);
        char o[1536];
        CHECK(line(q, o, sizeof(o)) > 0 && strstr(o, "tokens=0: nothing counted (2 longer ubatches"));
    }
    // the engine and the plugin read the switch the same way
    const char * vals[] = { nullptr, "", " ", "0", "1", "2", "-1", "on", "ON", " Yes ", "true", "TRUE", "off", "Off", "no", "false", "junk", "1x" };
    for (const char * v : vals) CHECK(parse_switch(v) == mcds::parse_switch(v));
    CHECK(parse_switch("ON") == 1 && parse_switch("0") == 0 && parse_switch("junk") == -1);
    // token 2 is followed by a prompt: not a token time, dropped
    th.step(t, false, 2500);
    CHECK(t.steps == 1 && t.dropped == 1 && t.period_ns == 1000);
    // a long pause in the server (the next request) drops the token too
    th.step(t, true, 3000);
    th.step(t, true, 3000 + MAX_OUTSIDE_NS);
    CHECK(t.steps == 1 && t.dropped == 2);
    // a long time INSIDE a category does not drop it
    CHECK(th.push(WAIT, 0, 3000 + MAX_OUTSIDE_NS));
    th.pop(3000 + 3 * MAX_OUTSIDE_NS);
    th.step(t, true, 3001 + 3 * MAX_OUTSIDE_NS);
    CHECK(t.steps == 2 && t.dropped == 2);
    // read() and line()
    uint64_t v[NVAL];
    CHECK(read(t, v, NVAL - 1) == 0);
    CHECK(read(t, v, NVAL) == NVAL && v[0] == 1 && v[1] == 2);
    char out[1536];
    CHECK(line(v, out, sizeof(out)) > 0 && strstr(out, "decode tokens=2 (dropped 2,") && strstr(out, "token_ms=") && strstr(out, "gpu_busy_ms="));
    totals_t none;
    read(none, v, NVAL);
    CHECK(line(v, out, sizeof(out)) == 0);
    // the plugin's JSON member
    CHECK(mcds::json(v, NVAL).empty());             // nothing counted
    read(t, v, NVAL);
    const std::string j = mcds::json(v, NVAL);
    CHECK(j.rfind("\"dstats\":{\"tokens\":2,", 0) == 0 && j.find("\"cpu_plugin\":200,") != std::string::npos && j.back() == '}');
    CHECK(mcds::json(v, NVAL - 1).empty());
    v[0] = 2;
    CHECK(mcds::json(v, NVAL).empty());             // another layout version is not guessed at
    // the plugin's scope: pops exactly what it pushed, does nothing without the timers
    mcds::api_t off, on;
    on.push = fake_push; on.pop = fake_pop; on.read = fake_read; on.line = fake_line;
    { mcds::scope_t a(mcds::CPU_PLUGIN, off); }
    CHECK(fake_pushes == 0 && fake_pops == 0);
    { mcds::scope_t b(mcds::CPU_PLUGIN, on); }
    CHECK(fake_pushes == 1 && fake_pops == 1);
    // unset switch: no timers
    unsetenv("MOE_CACHE_DECODE_STATS");
    CHECK(!mcds::api().ok() && mcds::json_member().empty());
    puts("dstats_check: ok");
    return 0;
}
