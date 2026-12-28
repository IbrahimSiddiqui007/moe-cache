// CACHE-1874: replay MOE_CACHE_TRACE_IDS traces through ONE cache pool of F x layers x experts slots under the plugin's own RAM cache policies:
//   lru     the plugin default (MOE_CACHE_POLICY=lru): evict the least recently used that this step does not need;
//   clN     the plugin's MOE_CACHE_POLICY=classlru with N classes (MOE_CACHE_CLASSES; the launcher's --cache-policy classlru picks 8), CRF half-life
//           128 tokens: a port of src/mc_state_lru.inl score_use / pick_victim (count decayed per token, class = min(N-1, ilogb(count)), the tail of
//           each class competes by age / 2^class, ties to the lower class; counts are kept per expert across evictions, as the plugin's nodes are).
// Record rules: consecutive identical records are one step, a lower layer starts a token, loop models count a token per loop_count passes;
// prompt histograms skipped, or with --prompts replayed by the plugin's scan rule (tools/replay_common.h apply_prompt). Each trace runs on a fresh
// cache; its first 10 % of tokens is warm-up; hit counts are summed over the traces. A replay is a forecast, not a speed number.
// build: g++ -std=c++17 -O2 -Itools tools/policy_replay.cpp -o policy_replay
// usage: policy_replay FRACTION [--loop S,E,C] [--prompts] TRACE.bin [TRACE.bin ...]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "replay_common.h"

enum arm_t { LRU, CL };

struct result_t { uint64_t picks = 0, hits = 0, evictions = 0; int tokens = 0; };


static void run_trace(const std::vector<rec_t> & recs, int L, int E, double frac, arm_t arm, int nclass,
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
    pool_t P(L, E, arm == LRU ? 1 : nclass, slots);
    std::vector<int32_t> uniq;
    for (size_t i = 0; i < recs.size(); i++) {
        const int il = recs[i].layer;
        P.tok = (uint32_t) tk[i];
        if (recs[i].prompt) { R.evictions += P.apply_prompt(recs[i], topk, [&](auto in_use) { return P.classlru_victim(in_use); }); continue; }     // prompt batches: the arm's own victim rule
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
                const int v = P.classlru_victim(in_use);
                if (v < 0) break;              // nothing evictable (cannot happen with slots > experts per step)
                P.evict(v);
                R.evictions++;
            }
            P.insert(key(e));
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: policy_replay FRACTION [--loop S,E,C] [--prompts] TRACE.bin [TRACE.bin ...]\n"); return 2; }
    const double frac = std::atof(argv[1]);
    int ls = -1, le = -1, lc = 1, a = 2;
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
    std::printf("policy_replay: %zu traces, %d layers x %d experts, fraction %.3f\n", traces.size(), L, E, frac);
    struct cfg_t { const char * name; arm_t arm; int nclass; };
    const cfg_t cfgs[] = { { "lru ", LRU, 1 }, { "cl2 ", CL, 2 }, { "cl4 ", CL, 4 }, { "cl8 ", CL, 8 } };
    for (const auto & c : cfgs) {
        result_t R;
        std::vector<double> per;
        for (const auto & tr : traces) {
            result_t r1;
            run_trace(tr, L, E, frac, c.arm, c.nclass, ls, le, lc, r1);
            per.push_back(100.0 * r1.hits / (r1.picks ? r1.picks : 1));
            R.picks += r1.picks; R.hits += r1.hits; R.evictions += r1.evictions; R.tokens += r1.tokens;
        }
        std::printf("policy_replay: %s hit %.2f %% (%llu picks, %.2f misses per token)", c.name, 100.0 * R.hits / (R.picks ? R.picks : 1),
                    (unsigned long long) R.picks, (double) (R.picks - R.hits) / (R.tokens ? R.tokens : 1));
        if (traces.size() > 1) { std::printf(" per trace"); for (double p : per) std::printf(" %.2f", p); }
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}
