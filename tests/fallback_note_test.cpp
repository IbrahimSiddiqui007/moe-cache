// TRAPS-A: the lines that say long-prompt blocks ran on the CPU instead of the GPU (src/mc_fallback_note.h). No ggml, no GPU.
//   g++ -std=c++17 -Wall -Wextra -Werror -Isrc tests/fallback_note_test.cpp -o /tmp/fallback_note_test && /tmp/fallback_note_test
#include "mc_fallback_note.h"
#include "mc_block_check.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    using mcfb::should_print;
    CHECK(!should_print(0));
    for (uint64_t n : { 1ull, 2ull, 4ull, 8ull, 16ull, 1024ull, 1ull << 40 }) {
        CHECK(should_print(n));
    }
    for (uint64_t n : { 3ull, 5ull, 6ull, 7ull, 9ull, 15ull, 17ull, 1000ull }) {
        CHECK(!should_print(n));
    }
    int printed = 0;
    for (uint64_t n = 1; n <= 1000000; n++) {
        printed += should_print(n) ? 1 : 0;
    }
    CHECK(printed == 20);                   // a million fallbacks: 20 lines, not a flood
    CHECK(mcfb::running_line(4, "too little free GPU memory") ==
          "moe-cache: long-prompt blocks run on the CPU instead of the GPU: 4 so far (latest reason: too little free GPU memory); prompts are slower, the output is the same");
    CHECK(mcfb::running_line(1, nullptr).find("(latest reason: not recorded)") != std::string::npos);
    CHECK(mcfb::running_line(1, "").find("(latest reason: not recorded)") != std::string::npos);
    // a block whose GPU result had NaN / inf (mc_backend.inl gpu_result_bad sets this reason): the line names it instead of "not recorded"
    CHECK(mcfb::running_line(1, mcblock::BAD_RESULT_WHY) ==
          "moe-cache: long-prompt blocks run on the CPU instead of the GPU: 1 so far (latest reason: the GPU block's result had NaN or inf values (thrown away, "
          "the block computed again on the CPU)); prompts are slower, the output is the same");
    CHECK(mcfb::exit_line(0, 0, 12).empty());          // nothing fell back: no line
    CHECK(mcfb::exit_line(3, 1, 7) ==
          "moe-cache: long-prompt blocks ran on the CPU instead of the GPU: 3 (1 of them for too little free GPU memory; 7 ran on the GPU; MOE_CACHE_STATS=1 gives the details)");
    if (fails) {
        fprintf(stderr, "%d checks failed\n", fails);
        return 1;
    }
    printf("fallback-note checks passed\n");
    return 0;
}
