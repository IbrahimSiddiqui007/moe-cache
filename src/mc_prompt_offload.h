// PROMPT-1362 hybrid rule (MOE_CACHE_PROMPT_OFFLOAD): which expert ops this backend gives back to llama.cpp's scheduler, so that a long batch
// takes llama.cpp's own op offload (the scheduler copies the used experts to the GPU and runs the whole layer there, as stock llama-server does)
// while decode-sized batches stay with the plugin's executor. Header-only, no ggml: tests/prompt_offload_test.cpp includes it.
#pragma once
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <cctype>
#include <string>

namespace mcpo {

// off: unset, blank, 0 / off / false / no (any case, blanks around it ignored): the words mc_env.h and the launcher (prompt_offload_wanted) read as off
inline bool off_word(const char * v) {
    if (!v) {
        return true;
    }
    std::string s(v);
    const size_t b = s.find_first_not_of(" \t\n\v\f\r");
    if (b == std::string::npos) {
        return true;
    }
    s = s.substr(b, s.find_last_not_of(" \t\n\v\f\r") - b + 1);
    for (char & ch : s) ch = (char) tolower((unsigned char) ch);
    return s == "0" || s == "off" || s == "false" || s == "no";
}

// MOE_CACHE_PROMPT_OFFLOAD: off_word() = off (0); "1" / "on" = on, batches of more than exec_maxcol tokens leave the plugin; a number N >= 2
// = batches of N tokens or more leave it (never below 2: the executor's single-token path stays ours). Returns the threshold in tokens, 0 = off.
inline int threshold(const char * v, int exec_maxcol) {
    if (off_word(v)) {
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

// Arming flow (state kept by the plugin in state_t: po_armed, po_ok). arm(): called from supports_op for every expert op; arms once, when the mode
// is on and the op's weight is one of our registered tensors (a scheduled graph, the model is loaded), and stores the layout check taken then.
// Returns true only on the call that armed (the caller prints the "on" line or the warning). The caller holds the state mutex around
// the layout check it passes in. disarm(): a weight buffer of ours is freed (model unload / reload): back to "loading", check cleared.
inline bool arm(std::atomic<bool> & armed, std::atomic<int> & ok, int thr, bool registered_weight, bool layout_is_ok) {
    if (thr <= 0 || !registered_weight || armed.load(std::memory_order_acquire)) {
        return false;
    }
    ok.store(layout_is_ok ? 1 : 0, std::memory_order_release);
    armed.store(true, std::memory_order_release);
    return true;
}

inline void disarm(std::atomic<bool> & armed, std::atomic<int> & ok) {
    armed.store(false, std::memory_order_release);
    ok.store(-1, std::memory_order_release);
}

// the weight buffer reports "host" (the scheduler may then offload): mode on, armed and the layout check passed
inline bool host_buffer(int thr, const std::atomic<bool> & armed, const std::atomic<int> & ok) {
    return thr > 0 && armed.load(std::memory_order_acquire) && ok.load(std::memory_order_acquire) == 1;
}

// What the startup line says (mc_exec.inl print_capabilities).
inline const char * state_word(int thr, bool ok) {
    return thr <= 0 ? "off" : ok ? "on" : "off(experts not all in the file view, or repacked)";
}

}  // namespace mcpo
