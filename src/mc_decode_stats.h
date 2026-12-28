// MOE_CACHE_DECODE_STATS=1 (DECODE-830): where the wall time of a decode token goes. The accounting lives in llama.cpp (our patch 0098: ggml-base holds the
// timers, so the copies, waits and submits of the whole engine are seen); the plugin only marks its own part (cpu_plugin) and reports the totals in its
// exit summary and its stats JSON. On a llama.cpp without the patch the plugin says so once (without the plugin nothing does). Header-only, no ggml: tests/decode_stats_test.py (tests/dstats_check.cpp).
#pragma once
#include "njae_getenv.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <cctype>
#include <cstdlib>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace mcds {

// the layout of ggml_dstats_read() (patch 0098, ggml/src/ggml-dstats.h); version 1
enum { OUTSIDE = 0, BUILD, SUBMIT, CPU_PLUGIN, CPU_STOCK, COPY, WAIT, OTHER, NCAT };
enum { NVAL = 9 + 2 * NCAT };

struct api_t {
    int  (*push)(int, size_t) = nullptr;
    void (*pop)() = nullptr;
    int  (*read)(uint64_t *, int) = nullptr;
    int  (*line)(char *, int) = nullptr;
    bool ok() const { return push && pop && read && line; }
};

inline void * symbol(const char * name) {
#ifdef _WIN32
    const HMODULE m = GetModuleHandleA("ggml-base.dll");
    return m ? (void *) GetProcAddress(m, name) : nullptr;
#else
    return dlsym(RTLD_DEFAULT, name);
#endif
}

// the switch, read exactly as the engine reads it (parse_switch of patch 0098): 1 on, 0 off, -1 not understood (off)
inline int parse_switch(const char * v) {
    std::string s(v ? v : "");
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char) s[b])) b++;
    while (e > b && std::isspace((unsigned char) s[e - 1])) e--;
    s = s.substr(b, e - b);
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    if (s.empty() || s == "off" || s == "false" || s == "no") return 0;
    if (s == "on" || s == "true" || s == "yes") return 1;
    char * end = nullptr;
    const long long n = std::strtoll(s.c_str(), &end, 10);
    if (*end == '\0') return n > 0 ? 1 : 0;
    return -1;
}

// empty (not ok) when the switch is off or llama.cpp has no patch 0098
inline const api_t & api() {
    static const api_t a = [] {
        api_t r;
        const char * e = njae_getenv("MOE_CACHE_DECODE_STATS");
        const int p = parse_switch(e);
        if (p < 0 && !symbol("ggml_dstats_push")) {      // a patched engine prints the notice itself
            fprintf(stderr, "njae: decode-stats: MOE_CACHE_DECODE_STATS=%s not understood (use 1 or 0): off\n", e);
        }
        if (p <= 0) {
            return r;
        }
        r.push = (int (*)(int, size_t)) symbol("ggml_dstats_push");
        r.pop  = (void (*)()) symbol("ggml_dstats_pop");
        r.read = (int (*)(uint64_t *, int)) symbol("ggml_dstats_read");
        r.line = (int (*)(char *, int)) symbol("ggml_dstats_line");
        if (!r.ok()) {
            fprintf(stderr, "njae: decode-stats: MOE_CACHE_DECODE_STATS is set but this llama.cpp has no decode timers (it needs njae patch 0098, and its ggml must be a separate ggml-base library the plugin can look symbols up in; a llama-server with ggml built in cannot give them): nothing recorded\n");
            r = api_t();
        }
        return r;
    }();
    return a;
}

// the time inside is the plugin's own (copies, waits and GPU submits it makes are taken out again by their own timers)
struct scope_t {
    const api_t & a;
    const bool on;
    explicit scope_t(int category, const api_t & x = api()) : a(x), on(x.ok() && x.push(category, 0) != 0) {}
    ~scope_t() { if (on) { a.pop(); } }
    scope_t(const scope_t &) = delete;
    scope_t & operator=(const scope_t &) = delete;
};

// the "dstats" member of the stats JSON from read()'s values; "" when the values are not usable or nothing was counted
inline std::string json(const uint64_t * v, int n) {
    if (!v || n < NVAL || v[0] != 1 || !v[1]) {
        return "";
    }
    static const char * names[NCAT] = { "outside", "build", "submit", "cpu_plugin", "cpu_stock", "copy", "wait", "other" };
    std::string j = "\"dstats\":{\"tokens\":" + std::to_string(v[1]) + ",\"dropped\":" + std::to_string(v[3]) + ",\"period_ns\":" + std::to_string(v[2]) + ",\"ns\":{";
    for (int k = 0; k < NCAT; k++) {
        j += std::string(k ? "," : "") + "\"" + names[k] + "\":" + std::to_string(v[4 + k]);
    }
    j += "},\"calls\":{";
    for (int k = 0; k < NCAT; k++) {
        j += std::string(k ? "," : "") + "\"" + names[k] + "\":" + std::to_string(v[4 + NCAT + k]);
    }
    const int g = 4 + 2 * NCAT;
    j += "},\"copy_bytes\":" + std::to_string(v[g]) + ",\"gpu_busy_ns\":" + (v[g + 2] ? std::to_string(v[g + 1]) : "null") + ",\"gpu_cmdbufs\":" + std::to_string(v[g + 2]) +
         ",\"gpu_untimed\":" + std::to_string(v[g + 3]) + ",\"long_ubatches\":" + std::to_string(v[g + 4]) + "}";
    return j;
}

inline std::string json_member() {
    if (!api().ok()) {
        return "";
    }
    uint64_t v[NVAL];
    const int n = api().read(v, NVAL);
    const std::string j = json(v, n);
    return j.empty() ? j : "," + j;
}

inline void print_summary() {
    if (!api().ok()) {
        return;
    }
    char line[1536];
    if (api().line(line, (int) sizeof(line)) > 0) {
        fprintf(stderr, "njae: decode-stats: %s\n", line);
    }
}

}  // namespace mcds
