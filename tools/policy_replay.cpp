// CACHE-1874 P2 base check: replay MOE_CACHE_TRACE_IDS decode traces through ONE cache pool of F x layers x experts slots under the plugin's
// own policies and Mode A victim rules the plugin can run:
//   lru     the plugin default (MOE_CACHE_POLICY=lru): evict the least recently used that this step does not need;
//   clN     the plugin's MOE_CACHE_POLICY=classlru with N classes (MOE_CACHE_CLASSES, default 4), CRF half-life 128 tokens: a port of
//           src/mc_state_lru.inl score_use / pick_victim (count decayed per token, class = min(N-1, ilogb(count)), the tail of each class
//           competes by age / 2^class, ties to the lower class; counts are kept per expert across evictions, as the plugin's nodes are);
//   r64     Mode A (src/mc_forecast.h evict_score): the lowest score among 64 resident experts drawn at random;
//   ft      Mode A over the 4-class ClassLRU tails only (one candidate per class);
//   r64t    Mode A over the 64 drawn plus the 4-class tails.
// Record rules as tools/forecast_replay.cpp (consecutive identical records are one step, a lower layer starts a token, loop models count a
// token per loop_count passes; prompt histograms skipped, or with --prompts replayed by the plugin's scan rule, tools/replay_common.h apply_prompt). Each trace runs on a fresh cache; its first 10 % of tokens is warm-up; hit counts
// are summed over the traces. Draws use a fixed seed (argument), so a second seed is a second run.
// build: g++ -std=c++17 -O2 -Isrc -Itools tools/policy_replay.cpp -o policy_replay
// usage: policy_replay FRACTION H SEED [--loop S,E,C] [--prompts] TRACE.bin [TRACE.bin ...]
#include "mc_forecast.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "replay_common.h"

enum arm_t { LRU, CL, R64, FT, R64T };

struct result_t { uint64_t picks = 0, hits = 0, evictions = 0; int tokens = 0; double ev_us = 0, obs_us = 0; };


static void run_trace(const std::vector<rec_t> & recs, int L, int E, double frac, int H, uint64_t seed, arm_t arm, int nclass,
                      int ls, int le, int lc, result_t & R) {
    std::vector<char> has(L, 0);
    for (const auto & r : recs) has[r.layer] = 1;
    int n_layers = 0;
    for (char c : has) n_layers += c;
    const size_t slots = (size_t) (frac * n_layers * E);
    const auto tk = token_index(recs, ls, le, lc);
    int t = -1;
    for (size_t i = 0; i < recs.size(); i++) if (!recs[i].prompt) t = std::max(t, tk[i]);
    int topk = 0;
    for (const auto & r : recs) if (!r.prompt) topk = std::max(topk, (int) r.ids.size());
    const int n_tok = t + 1, warm = (int) (n_tok * 0.1);
    R.tokens += n_tok - warm;
    const bool forecast = arm == R64 || arm == FT || arm == R64T;
    pool_t P(L, E, arm == LRU ? 1 : (forecast ? 4 : nclass), slots);
    mcfc::mode_a fc;
    fc.init(L, E, H);
    uint64_t rs = seed * 0x9e3779b97f4a7c15ull + 1;
    auto rnd = [&]() { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 2685821657736338717ull; };
    std::vector<int32_t> uniq, cand;
    for (size_t i = 0; i < recs.size(); i++) {
        const int il = recs[i].layer;
        P.tok = (uint32_t) tk[i];
        if (recs[i].prompt) { R.evictions += P.apply_prompt(recs[i], topk, [&](auto in_use) { return P.classlru_victim(in_use); }); continue; }     // prompt batches: the class rule's victim in every arm
        uniq.clear();
        for (int e : recs[i].ids) { if (e < 0 || e >= E) continue; bool d = false; for (int u : uniq) d = d || u == e; if (!d) uniq.push_back(e); }
        auto key = [&](int e) { return il * E + e; };
        auto in_use = [&](int k) { if (k / E != il) return false; for (int u : uniq) if (k % E == u) return true; return false; };
        for (int e : uniq) {
            const bool hit = P.res[key(e)] != 0;
            if (tk[i] >= warm) { R.picks++; R.hits += hit; }
        }
        for (int e : uniq) if (P.res[key(e)]) P.use(key(e), true);           // hits are promoted first
        std::vector<int32_t> miss;
        for (int e : uniq) if (!P.res[key(e)]) miss.push_back(e);
        std::sort(miss.begin(), miss.end());                                  // misses fill in expert order
        for (int e : miss) {
            if (P.n_res >= P.slots) {
                int v = -1;
                if (!forecast) {
                    v = P.classlru_victim(in_use);
                } else {
                    const auto t0 = std::chrono::steady_clock::now();
                    cand.clear();
                    if (arm == FT || arm == R64T) {
                        for (int c = 0; c < P.nclass; c++) { int x = P.lruc[c]; while (x >= 0 && in_use(x)) x = P.prev[x]; if (x >= 0) cand.push_back(x); }
                    }
                    if (arm == R64 || arm == R64T) {
                        int scored = 0;
                        for (int d = 0; d < 256 && scored < 64; d++) {
                            const int64_t k = P.rv[(size_t) ((rnd() >> 33) % P.rv.size())];
                            if (in_use((int) k)) continue;
                            cand.push_back((int32_t) k); scored++;
                        }
                    }
                    float bp = 0; int64_t bl = 0;
                    for (int k : cand) {
                        const float p = fc.evict_score(k / E, k % E);
                        const int64_t lu = fc.last_use(k / E, k % E);
                        if (v < 0 || p < bp || (p == bp && lu < bl)) { v = k; bp = p; bl = lu; }
                    }
                    R.ev_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                }
                if (v < 0) break;              // nothing evictable (cannot happen with slots > experts per step)
                P.evict(v);
                R.evictions++;
            }
            P.insert(key(e));
        }
        if (forecast) {
            const auto t0 = std::chrono::steady_clock::now();
            fc.observe(il, recs[i].ids.data(), (int) recs[i].ids.size());
            R.obs_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: policy_replay FRACTION H SEED [--loop S,E,C] [--prompts] TRACE.bin [TRACE.bin ...]\n"); return 2; }
    const double frac = std::atof(argv[1]);
    const int H = std::atoi(argv[2]);
    const uint64_t seed = std::strtoull(argv[3], nullptr, 10);
    int ls = -1, le = -1, lc = 1, a = 4;
    bool prompts = false;
    for (bool more = true; more && a < argc;) {
        more = false;
        if (std::string(argv[a]) == "--loop" && a + 1 < argc) { std::sscanf(argv[a + 1], "%d,%d,%d", &ls, &le, &lc); a += 2; more = true; }
        else if (std::string(argv[a]) == "--prompts") { prompts = true; a++; more = true; }
    }
    std::vector<std::vector<rec_t>> traces;
    int L = 0, E = 0;
    for (; a < argc; a++) {
        traces.push_back(load(argv[a], prompts));
        for (const auto & r : traces.back()) { L = std::max(L, r.layer + 1); for (int e : r.ids) E = std::max(E, e + 1); }
    }
    std::printf("policy_replay: %zu traces, %d layers x %d experts, fraction %.3f, H %d, seed %llu\n", traces.size(), L, E, frac, H, (unsigned long long) seed);
    struct cfg_t { const char * name; arm_t arm; int nclass; };
    const cfg_t cfgs[] = { { "lru ", LRU, 1 }, { "cl2 ", CL, 2 }, { "cl4 ", CL, 4 }, { "cl8 ", CL, 8 }, { "r64 ", R64, 4 }, { "ft  ", FT, 4 }, { "r64t", R64T, 4 } };
    for (const auto & c : cfgs) {
        result_t R;
        std::vector<double> per;
        for (const auto & tr : traces) {
            result_t r1;
            run_trace(tr, L, E, frac, H, seed, c.arm, c.nclass, ls, le, lc, r1);
            per.push_back(100.0 * r1.hits / (r1.picks ? r1.picks : 1));
            R.picks += r1.picks; R.hits += r1.hits; R.evictions += r1.evictions; R.tokens += r1.tokens; R.ev_us += r1.ev_us; R.obs_us += r1.obs_us;
        }
        std::printf("policy_replay: %s hit %.2f %% (%llu picks, %.2f misses per token)", c.name, 100.0 * R.hits / (R.picks ? R.picks : 1),
                    (unsigned long long) R.picks, (double) (R.picks - R.hits) / (R.tokens ? R.tokens : 1));
        if (traces.size() > 1) { std::printf(" per trace"); for (double p : per) std::printf(" %.2f", p); }
        if (c.arm == R64 || c.arm == FT || c.arm == R64T)
            std::printf("; victim pick %.2f us per eviction, observe + pick %.1f us per token (clock reads included)", R.ev_us / (R.evictions ? R.evictions : 1),
                        (R.ev_us + R.obs_us) / (R.tokens ? R.tokens : 1));
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}
