// TEST-1170: MOE_CACHE_TEST_SKIP_PCT=N (0-100), a TIMING-ONLY switch. Header-only, no ggml: tests/test_skip_test.cpp includes it.
//
// What it does: the executor does not compute N % of the expert picks it would run on the CPU. A pick is one (token, slot) of one expert op
// (gate, up or down); the share is chosen by a fixed hash of (layer, expert), so the SAME experts are skipped in every run, in every arm, for gate,
// up and down alike. A skipped pick gets a zeroed output row (the output buffer is cleared, nothing is read) and costs no weight reads and no dot products.
// What stays: routing, the cache bookkeeping, the reads and loads of every expert (skipped or not), the activation quantisation, the picks the
// GPU bank computes (hybrid) and everything outside the executor (attention, router, prefill batches handed to llama.cpp or the GPU).
// The output is NOT valid text. The result gives the decode speed with that share of the CPU expert work removed, i.e. the best any GPU expert bank
// could reach if it took over N % of the CPU picks for free.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace mctestskip {

// -1 = off (unset, empty, or not a number 0-100: a typo must not silently run a skip), 0..100 = percent. "0" is ON with no skipping (same code path, for arm A).
inline int parse_pct(const char * v) {
    if (!v || !*v) {
        return -1;
    }
    char * end = nullptr;
    const long n = strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 0 || n > 100) {
        return -1;
    }
    return (int) n;
}

// layer index from a tensor name "blk.<N>.ffn_..."; -1 when there is none
inline int layer_of(const char * name) {
    const char * p = strstr(name, "blk.");
    return p ? atoi(p + 4) : -1;
}

// splitmix64 over (layer, expert): fixed, platform independent
inline bool skip_pick(int layer, int expert, int pct) {
    uint64_t x = ((uint64_t) (uint32_t) layer << 32) | (uint32_t) expert;
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (int) (x % 100) < pct;
}

}  // namespace mctestskip

// CACHE-1271 (static GPU hot tier ceiling, timing only): MOE_CACHE_TEST_SKIP_SET=<usage profile>:<MiB>. Instead of the hash above, the skipped picks are
// those of the hottest (layer, expert) pairs of a usage profile (the plugin's XUSE file) that fit in MiB of expert bytes, counted only over the layers whose
// experts the plugin runs. That is the set a static GPU tier of that size would hold, so the run gives the best decode a static tier could reach with its
// GPU part for free (and the share of picks it would serve, printed at exit). Same "output not valid" rules as MOE_CACHE_TEST_SKIP_PCT.
#include <algorithm>
#include <string>
#include <vector>
#include <cstdio>

namespace mctestskip {

struct set_spec {
    std::string path;
    double mib = -1.0;
};

// "<path>:<MiB>"; the LAST ':' splits, so "C:\x\prof:3000" works. false (and the switch stays off) for anything else.
inline bool parse_set(const char * v, set_spec & out) {
    if (!v || !*v) {
        return false;
    }
    const std::string s(v);
    const size_t c = s.rfind(':');
    if (c == std::string::npos || c == 0 || c + 1 >= s.size()) {
        return false;
    }
    char * end = nullptr;
    const double m = strtod(s.c_str() + c + 1, &end);
    if (*end != '\0' || !(m > 0.0) || m > 1048576.0) {
        return false;
    }
    out.path = s.substr(0, c);
    out.mib = m;
    return true;
}

// the plugin's usage profile: "XUSE", int32 n_layer, int32 n_expert, float[n_layer * n_expert], u64 fingerprint (src/mc_state_profile.inl save_profile)
inline bool read_xuse(const std::string & path, int & nl, int & ne, std::vector<float> & cnt, std::string & err) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    char magic[4] = {};
    int32_t h[2] = {};
    bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "XUSE", 4) == 0 && fread(h, sizeof(int32_t), 2, f) == 2 && h[0] > 0 && h[1] > 0 && h[0] <= 4096 && h[1] <= 65536;
    if (ok) {
        cnt.assign((size_t) h[0] * (size_t) h[1], 0.0f);
        ok = fread(cnt.data(), sizeof(float), cnt.size(), f) == cnt.size();
    }
    fclose(f);
    if (!ok) {
        err = path + " is not a complete usage profile (XUSE)";
        return false;
    }
    nl = h[0];
    ne = h[1];
    return true;
}

// The static set: (layer, expert) pairs by count, highest first (ties: lower layer, then lower expert), only layers with layer_bytes[l] > 0 (bytes of one
// expert of that layer, all its expert tensors) and count > 0, while the bytes fit in budget (a pair that does not fit is passed over, smaller ones may still fit).
// Returns bits[l * ne + e]; used / n_chosen / covered (share of all profile counts in the allowed layers that the set holds) are filled in.
inline std::vector<uint8_t> choose(int nl, int ne, const std::vector<float> & cnt, const std::vector<size_t> & layer_bytes, double budget,
                                   double & used, size_t & n_chosen, double & covered) {
    std::vector<uint8_t> bits((size_t) nl * (size_t) ne, 0);
    std::vector<std::pair<float, int>> order;
    double total = 0.0;
    for (int l = 0; l < nl && l < (int) layer_bytes.size(); l++) {
        if (layer_bytes[(size_t) l] == 0) {
            continue;
        }
        for (int e = 0; e < ne; e++) {
            const float c = cnt[(size_t) l * ne + e];
            if (c > 0.0f) {
                order.emplace_back(-c, l * ne + e);
                total += c;
            }
        }
    }
    std::sort(order.begin(), order.end());
    used = 0.0;
    n_chosen = 0;
    double got = 0.0;
    for (const auto & o : order) {
        const double b = (double) layer_bytes[(size_t) (o.second / ne)];
        if (used + b > budget) {
            continue;
        }
        used += b;
        bits[(size_t) o.second] = 1;
        n_chosen++;
        got += -o.first;
    }
    covered = total > 0.0 ? got / total : 0.0;
    return bits;
}

}  // namespace mctestskip
