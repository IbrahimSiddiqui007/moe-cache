// PROMPT-1362 hybrid rule (MOE_CACHE_PROMPT_OFFLOAD): which expert ops this backend gives back to llama.cpp's scheduler, so that a long batch
// takes llama.cpp's own op offload (the scheduler copies the used experts to the GPU and runs the whole layer there, as stock llama-server does)
// while decode-sized batches stay with the plugin's executor. Header-only, no ggml: tests/prompt_offload_test.cpp includes it.
#pragma once
#include <cstdlib>
#include <cstring>

namespace mcpo {

// MOE_CACHE_PROMPT_OFFLOAD: unset or "0" = off (0); "1" / "on" = on, batches of more than exec_maxcol tokens leave the plugin; a number N >= 2
// = batches of N tokens or more leave it (never below 2: the executor's single-token path stays ours). Returns the threshold in tokens, 0 = off.
inline int threshold(const char * v, int exec_maxcol) {
    if (!v || !*v || strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "false") == 0) {
        return 0;
    }
    const int dflt = (exec_maxcol < 1 ? 1 : exec_maxcol) + 1;
    if (strcmp(v, "1") == 0 || strcmp(v, "on") == 0 || strcmp(v, "true") == 0) {
        return dflt;
    }
    char * end = nullptr;
    const long n = strtol(v, &end, 10);
    if (!end || *end != '\0' || n < 2) {
        return dflt;
    }
    return n > (1 << 20) ? (1 << 20) : (int) n;
}

// Every expert tensor must be readable at its address without the plugin: the file-view cache (data = the model file's read-only mapping; a
// page that is not resident is read from the file by the kernel) and no repacked tensor (llama.cpp's CPU repack layout is not what the GPU reads).
// n_tensors: registered expert tensors; n_view: of those, in the file view; n_repack: of those, repacked.
inline bool layout_ok(size_t n_tensors, size_t n_view, size_t n_repack) {
    return n_tensors > 0 && n_view == n_tensors && n_repack == 0;
}

// The decision for one op. thr: threshold() (0 = off); armed: the model is loaded (a scheduled graph has used one of our registered weights;
// before that llama.cpp is still loading, and a host buffer would make its loader bypass the plugin); ok: layout_ok(); tokens: the op's batch.
inline bool give_back(int thr, bool armed, bool ok, long long tokens) {
    return thr > 0 && armed && ok && tokens >= thr;
}

// What the startup line says (mc_exec.inl print_capabilities).
inline const char * state_word(int thr, bool ok) {
    return thr <= 0 ? "off" : ok ? "on" : "off(experts not all in the file view, or repacked)";
}

}  // namespace mcpo
