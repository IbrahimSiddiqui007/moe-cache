// moe-cache plugin part: which backend API a ggml version has. Header-only, no ggml: the plugin includes it and tests/rules_parity.cpp checks it against
// the launcher's rule (bin/moe_cache.py ggml_api_of) with the shared table tests/rules_fixtures.tsv (TOOLS-1419).
#pragma once
#include <cstdio>

// The backend API of the ggml this server runs, by version number (-1: unknown version). A plugin built for another API has a different
// struct layout and would crash, so setup refuses it (the model then loads the normal way).
inline int moe_cache_api_of_ggml(const char * v) {
    int maj = 0, min = 0;
    if (sscanf(v, "%d.%d", &maj, &min) != 2) return -1;
    if (maj == 0 && min <= 25) return 2;
    // 0.26 and newer 0.x: API 3, as the launcher says (bin/moe_cache.py ggml_api_of; ggml 0.28 did not bump it). A future API 4 is not guessed here: ggml's
    // loader compares reg.api_version for GGML_BACKEND_PATH, and ggml_struct_layout_mismatch() (start-up, also LD_PRELOAD) refuses a changed struct layout.
    if (maj == 0 && min >= 26) return 3;
    if (maj == 1 && min <= 1) return 3;     // ggml 1.0 (llama.cpp 46eb1742d, 2026-11-21) and 1.1 (b12931, 2026-12-02): backend API still 3; built with GGML_API=4 headers
                                            // (ops renumbered at 1.0; 1.1 only appends GGML_OP_SIGMOID_BACK before COUNT, same numbers otherwise, PATCH-1336)
    return -1;
}
