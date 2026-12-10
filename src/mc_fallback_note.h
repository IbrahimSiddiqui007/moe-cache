// TRAPS-A: long-prompt blocks that run on the CPU instead of the GPU (same tokens, much slower prompts) are no longer silent. Header-only, no ggml:
// tests/fallback_note_test.cpp includes it.
// Before this only the first fallback of each kind said so, and the count was printed only with MOE_CACHE_STATS=1 at exit, which never runs on
// Windows (the server is killed). Now a running line is printed when the count reaches 1, 2, 4, 8, 16 ... (so a log shows it while the server runs,
// at most about 64 lines in a whole run) and the exit line always gives the count when it is above 0.
#pragma once
#include <cstdint>
#include <string>

namespace mcfb {

// print the running line at this count (the new value after counting this block): 1, 2, 4, 8 ...
inline bool should_print(uint64_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

// why: what kept this block on the CPU (nullptr or "" = not known)
inline std::string running_line(uint64_t n, const char * why) {
    return "moe-cache: long-prompt blocks run on the CPU instead of the GPU: " + std::to_string(n) + " so far (latest reason: " +
           (why && *why ? why : "not recorded") + "); prompts are slower, the output is the same";
}

// the line at exit (without MOE_CACHE_STATS, which prints the full GPU block counts instead); "" when nothing fell back
inline std::string exit_line(uint64_t fallbacks, uint64_t nomem, uint64_t on_gpu) {
    if (fallbacks == 0) {
        return "";
    }
    return "moe-cache: long-prompt blocks ran on the CPU instead of the GPU: " + std::to_string(fallbacks) + " (" + std::to_string(nomem) +
           " of them for too little free GPU memory; " + std::to_string(on_gpu) + " ran on the GPU; MOE_CACHE_STATS=1 gives the details)";
}

}  // namespace mcfb
