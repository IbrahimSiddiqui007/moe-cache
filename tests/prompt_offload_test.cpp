// PROMPT-1362: the hybrid rule (src/mc_prompt_offload.h). Standalone, no ggml, no model:
//   g++ -std=c++17 -Wall -Wextra -Werror -Wno-unused-function -Isrc tests/prompt_offload_test.cpp -o /tmp/prompt_offload_test && /tmp/prompt_offload_test
#include "mc_prompt_offload.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    // threshold: off by default, "1" = above the executor's batch, a number = that many tokens (never below 2)
    CHECK(mcpo::threshold(nullptr, 8) == 0);
    CHECK(mcpo::threshold("", 8) == 0);
    CHECK(mcpo::threshold("0", 8) == 0);
    CHECK(mcpo::threshold("off", 8) == 0);
    CHECK(mcpo::threshold("no", 8) == 0 && mcpo::threshold(" OFF ", 8) == 0 && mcpo::threshold("False", 8) == 0);   // TRAPS-D: the shared off words
    CHECK(mcpo::threshold("yes", 8) == 9 && mcpo::threshold(" 64 ", 8) == 64);
    CHECK(mcpo::threshold("1", 8) == 9);
    CHECK(mcpo::threshold("on", 8) == 9);
    CHECK(mcpo::threshold("1", 4) == 5);
    CHECK(mcpo::threshold("1", 0) == 2);
    CHECK(mcpo::threshold("32", 8) == 32);
    CHECK(mcpo::threshold("2", 8) == 2);
    CHECK(mcpo::threshold("abc", 8) == 9);      // garbage: on with the default, not off (the user asked for it)
    CHECK(mcpo::threshold("-5", 8) == 9);
    CHECK(mcpo::threshold("99999999", 8) == (1 << 20));

    // layout: every tensor in the file view and none repacked
    CHECK(mcpo::layout_ok(10, 10, 0));
    CHECK(!mcpo::layout_ok(0, 0, 0));
    CHECK(!mcpo::layout_ok(10, 9, 0));        // one tensor in private memory: its bytes may not be loaded
    CHECK(!mcpo::layout_ok(10, 10, 1));       // repacked: the GPU cannot read that layout

    // the decision
    CHECK(mcpo::give_back(9, true, true, 9));
    CHECK(mcpo::give_back(9, true, true, 2048));
    CHECK(!mcpo::give_back(9, true, true, 8));      // decode-sized: the executor keeps it
    CHECK(!mcpo::give_back(9, true, true, 1));
    CHECK(!mcpo::give_back(0, true, true, 2048));   // off
    CHECK(!mcpo::give_back(9, false, true, 2048));  // still loading
    CHECK(!mcpo::give_back(9, true, false, 2048));  // layout not readable without the plugin

    // arming flow (the plugin's state_t po_armed / po_ok)
    {
        std::atomic<bool> armed{false};
        std::atomic<int> ok{-1};
        CHECK(!mcpo::arm(armed, ok, 0, true, true));            // mode off: never arms
        CHECK(!armed.load() && ok.load() == -1 && !mcpo::host_buffer(0, armed, ok));
        CHECK(!mcpo::arm(armed, ok, 9, false, true));           // load time: stand-in tensors, not registered
        CHECK(!mcpo::host_buffer(9, armed, ok));                // the loader must not see a host buffer
        CHECK(mcpo::arm(armed, ok, 9, true, true));             // first scheduled graph with a registered weight: arms (caller prints once)
        CHECK(armed.load() && ok.load() == 1 && mcpo::host_buffer(9, armed, ok));
        CHECK(!mcpo::arm(armed, ok, 9, true, true));            // already armed: no second line
        CHECK(mcpo::give_back(9, armed.load(), ok.load() == 1, 2048) && !mcpo::give_back(9, armed.load(), ok.load() == 1, 8));
        mcpo::disarm(armed, ok);                                // weight buffer freed (unload / reload)
        CHECK(!armed.load() && ok.load() == -1 && !mcpo::host_buffer(9, armed, ok));
        CHECK(!mcpo::give_back(9, armed.load(), ok.load() == 1, 2048));   // long batches back to the plugin while reloading
        CHECK(mcpo::arm(armed, ok, 9, true, false));            // re-armed, layout not readable (private memory / repacked): the warning path
        CHECK(armed.load() && ok.load() == 0 && !mcpo::host_buffer(9, armed, ok));
        CHECK(!mcpo::give_back(9, armed.load(), ok.load() == 1, 2048));   // mode stays off: the plugin keeps every batch
    }

    CHECK(strcmp(mcpo::state_word(0, true), "off") == 0);
    CHECK(strcmp(mcpo::state_word(9, true), "on") == 0);
    CHECK(strncmp(mcpo::state_word(9, false), "off(", 4) == 0);

    if (fails) {
        fprintf(stderr, "prompt_offload_test: %d failure(s)\n", fails);
        return 1;
    }
    printf("prompt_offload_test: ok\n");
    return 0;
}
