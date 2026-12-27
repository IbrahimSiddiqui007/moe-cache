// CACHE-1874 P1 gate: replay a MOE_CACHE_TRACE_IDS decode trace through ONE cache pool of F x layers x experts slots, plain LRU (the plugin's default)
// vs eviction by src/mc_forecast.h: "all" scans every resident expert (an ideal rule), "K8"/"K32" score only the K least recently used that may go
// (an O(K) rule the plugin can run; its cost per eviction is printed). The lowest P(use within H) goes, ties to the older last use; the experts of the current
// step never go). Same record rules as tools/bench_forecaster_replay.py: consecutive identical records are one step (one record per expert matmul
// call), a lower layer starts a new token (loop models: --loop START,END,COUNT), prompt histograms (negative layer) are skipped, the first 10 % of
// the tokens is warm-up. Prints the hit rate of each arm and the forecaster's cost per token.
// build: g++ -std=c++17 -O2 -Isrc tools/forecast_replay.cpp -o forecast_replay
// usage: forecast_replay TRACE.bin FRACTION [H=24] [train_every=64] [loop_start loop_end loop_count]
#include "mc_forecast.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <unordered_map>
#include <vector>

struct rec_t { int layer; std::vector<int32_t> ids; };

static std::vector<rec_t> load(const char * path) {
    std::vector<rec_t> out;
    FILE * f = std::fopen(path, "rb");
    if (!f) return out;
    int16_t hdr[2];
    while (std::fread(hdr, 2, 2, f) == 2) {
        if (hdr[0] < 0) { std::fseek(f, 4L * hdr[1], SEEK_CUR); continue; }
        std::vector<int16_t> v(hdr[1]);
        if (std::fread(v.data(), 2, v.size(), f) != v.size()) break;
        rec_t r{ hdr[0], std::vector<int32_t>(v.begin(), v.end()) };
        if (!out.empty() && out.back().layer == r.layer && out.back().ids == r.ids) continue;
        out.push_back(std::move(r));
    }
    std::fclose(f);
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: forecast_replay TRACE.bin FRACTION [H] [train_every] [loop_start loop_end loop_count]\n"); return 2; }
    const auto recs = load(argv[1]);
    const double frac = std::atof(argv[2]);
    const int H = argc > 3 ? std::atoi(argv[3]) : 24, every = argc > 4 ? std::atoi(argv[4]) : 64;
    const int ls = argc > 7 ? std::atoi(argv[5]) : -1, le = argc > 7 ? std::atoi(argv[6]) : -1, lc = argc > 7 ? std::atoi(argv[7]) : 1;
    int L = 0, E = 0;
    for (const auto & r : recs) { L = std::max(L, r.layer + 1); for (int e : r.ids) E = std::max(E, e + 1); }
    std::vector<char> has(L, 0);
    for (const auto & r : recs) has[r.layer] = 1;
    int n_layers = 0;
    for (char c : has) n_layers += c;
    const size_t slots = (size_t) (frac * n_layers * E);
    // token index per record (mc_lru_rule.h rule)
    std::vector<int> tok(recs.size());
    int t = -1, last = 1 << 30, lp = 0;
    for (size_t i = 0; i < recs.size(); i++) {
        const int l = recs[i].layer;
        bool nw = false;
        if (l < last || last == (1 << 30)) {
            if (last != (1 << 30) && ls >= 0 && lc > 1 && l >= ls && last < le) { if (++lp >= lc) { nw = true; lp = 0; } }
            else { nw = true; lp = 0; }
        }
        if (nw) t++;
        last = l; tok[i] = t;
    }
    const int n_tok = t + 1, warm = (int) (n_tok * 0.1);
    std::printf("forecast_replay: %zu steps, %d tokens, %d layers x %d experts, %zu slots (%.3f), H %d, a training row every %d steps\n",
                recs.size(), n_tok, n_layers, E, slots, frac, H, every);
    // arm 0 LRU; 1 full scan; 2, 3: the K least recently used that may go; 4, 5: K resident experts drawn at random (both O(K): what the plugin can run)
    const int k_of[6] = { 1, 0, 8, 32, 16, 64 };
    for (int arm = 0; arm < 6; arm++) {
        const bool listed = arm == 0 || arm == 2 || arm == 3;
        std::vector<int64_t> rv; std::vector<int32_t> rpos((size_t) L * E, -1);   // arms 4, 5: the resident keys, dense, for O(1) draws
        uint64_t rs = 0x9e3779b97f4a7c15ull;
        const int K = k_of[arm];
        double ev_us = 0; uint64_t n_ev = 0;
        mcfc::mode_a fc;
        fc.train_every = every;
        fc.init(L, E, H);
        std::list<int64_t> lru;                                         // arm 0: front = least recently used
        std::unordered_map<int64_t, std::list<int64_t>::iterator> where;
        std::vector<char> res((size_t) L * E, 0);                       // arm 1: resident
        size_t n_res = 0;
        uint64_t picks = 0, hits = 0;
        double fc_us = 0;
        for (size_t i = 0; i < recs.size(); i++) {
            const int il = recs[i].layer;
            std::vector<int32_t> uniq;
            for (int e : recs[i].ids) { bool d = false; for (int u : uniq) d = d || u == e; if (!d) uniq.push_back(e); }
            std::vector<int32_t> sorted_u = uniq;
            std::sort(sorted_u.begin(), sorted_u.end());
            auto key = [&](int e) { return (int64_t) il * E + e; };
            for (int e : uniq) {
                const bool hit = listed ? where.count(key(e)) > 0 : res[(size_t) key(e)] != 0;
                if (tok[i] >= warm) { picks++; hits += hit; }
            }
            if (listed) {
                for (int e : uniq) if (where.count(key(e))) lru.splice(lru.end(), lru, where[key(e)]);
                for (int e : uniq) {
                    if (where.count(key(e))) continue;
                    if (lru.size() >= slots) {
                        const auto t0 = std::chrono::steady_clock::now();
                        auto best = lru.end(); float bp = 2.0f; int seen = 0;
                        for (auto it = lru.begin(); it != lru.end() && seen < K; ++it) {
                            const int64_t k = *it;
                            bool sel = k / E == il;
                            if (sel) { sel = false; for (int u : uniq) sel = sel || k % E == u; }
                            if (sel) continue;
                            seen++;
                            const float p = K > 1 ? fc.p_within_h((int) (k / E), (int) (k % E)) : 0.0f;
                            if (p < bp) { bp = p; best = it; }              // strict: ties go to the older (earlier) one
                        }
                        where.erase(*best); lru.erase(best);
                        if (arm >= 2) { ev_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(); n_ev++; }
                    }
                    lru.push_back(key(e)); where[key(e)] = std::prev(lru.end());
                }
            } else {
                for (int e : sorted_u) {
                    if (res[(size_t) key(e)]) continue;
                    if (n_res >= slots && arm >= 4) {
                        const auto t0 = std::chrono::steady_clock::now();
                        int64_t best = -1; float bp = 0.0f; int64_t bl = 0; int scored = 0;
                        for (int d = 0; d < K * 4 && d < (int) rv.size() * 4; d++) {
                            rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
                            const int64_t k = rv[(size_t) ((rs * 2685821657736338717ull) >> 33) % rv.size()];
                            const int kl = (int) (k / E), ke = (int) (k % E);
                            if (kl == il) { bool sel = false; for (int u : uniq) sel = sel || ke == u; if (sel) continue; }
                            const float p = fc.evict_score(kl, ke);       // the logit with a fast log: same order as p_within_h up to the log's error
                            const int64_t lu = fc.last_use(kl, ke);
                            if (best < 0 || p < bp || (p == bp && lu < bl)) { bp = p; bl = lu; best = k; }
                            if (++scored >= K) break;                       // K that may go scored (at most 4K draws)
                        }
                        res[(size_t) best] = 0; n_res--;
                        const int32_t at = rpos[(size_t) best]; rv[(size_t) at] = rv.back(); rpos[(size_t) rv.back()] = at; rv.pop_back(); rpos[(size_t) best] = -1;
                        ev_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(); n_ev++;
                    } else if (n_res >= slots) {
                        int64_t best = -1; float bp = 2.0f; int64_t bl = 0;
                        for (int64_t k = 0; k < (int64_t) res.size(); k++) {
                            if (!res[(size_t) k]) continue;
                            const int kl = (int) (k / E), ke = (int) (k % E);
                            if (kl == il) { bool sel = false; for (int u : uniq) sel = sel || ke == u; if (sel) continue; }
                            const float p = fc.p_within_h(kl, ke);
                            const int64_t lu = fc.last_use(kl, ke);
                            if (p < bp || (p == bp && lu < bl)) { bp = p; bl = lu; best = k; }
                        }
                        res[(size_t) best] = 0; n_res--;
                    }
                    res[(size_t) key(e)] = 1; n_res++;
                    if (arm >= 4) { rpos[(size_t) key(e)] = (int32_t) rv.size(); rv.push_back(key(e)); }
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            fc.observe(il, recs[i].ids.data(), (int) recs[i].ids.size());
            fc_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }
        const char * name[6] = { "lru         ", "forecast all", "forecast K8 ", "forecast K32", "forecast R16", "forecast R64" };
        std::printf("forecast_replay: %s hit %.2f %% (%llu picks scored), forecaster observe %.1f us per token", name[arm],
                    100.0 * hits / (picks ? picks : 1), (unsigned long long) picks, fc_us / n_tok);
        if (arm >= 2) std::printf("; victim pick %.2f us per eviction (clock included), %.2f us per token", n_ev ? ev_us / n_ev : 0.0, ev_us / n_tok);
        std::printf("\n");
    }
    {   // the forecaster alone, timed once over the whole trace (per-call clock reads would add about 40 ns a call)
        mcfc::mode_a fc;
        fc.train_every = every;
        fc.init(L, E, H);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < recs.size(); i++) fc.observe(recs[i].layer, recs[i].ids.data(), (int) recs[i].ids.size());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        std::printf("forecast_replay: forecaster alone %.2f us per token (%.0f ns per layer step)\n", us / n_tok, 1000.0 * us / (double) recs.size());
    }
    return 0;
}
