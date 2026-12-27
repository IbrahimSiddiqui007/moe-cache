// CACHE-1874 Mode B cheap probe (plan_CACHE-1874.md "Mode B bar"): is the signal Mode A lacks, the routing of the step just run at the same token
// (layer l -> the next layer step), strong enough to drive prefetch? A count table P(b used at the next step | a used at this step), per pair of
// (this layer, next layer), is learned from the TRAIN traces. On the TEST trace the plugin's ClassLRU-8 RAM cache runs (no prefetch is inserted:
// this measures, it does not change the cache), and after each step the experts of the next step's layer are scored by noisy-OR over this step's
// experts: noisy-OR score(b) = 1 - prod_a (1 - P(b | a)), or the mean or the max of P(b | a) (--comb). For gates 0.3 / 0.5 / 0.65 / 0.8 it prints: non-resident candidates per token, their precision
// (used at that next step), and the share of that step's misses they cover; and the same precision over all experts (resident or not).
// Record rules as tools/policy_replay.cpp; --prompts also replays the prompt histograms (MOE_CACHE_TRACE_PROMPT) with the plugin's scan rule
// (tools/replay_common.h apply_prompt; --topk K experts per token, default the largest decode record). --split F: train on the first F of the one TEST trace's tokens and test on the rest (no train traces).
// build: g++ -std=c++17 -O2 -Isrc -Itools tools/modeb_probe.cpp -o modeb_probe
// --prior 1 BETA: ClassLRU tails compete by age / 2^class / (1 + BETA x offline uses per token); --prior 2 BETA: the class counts BETA x that rate on top.
// usage: modeb_probe FRACTION [--loop S,E,C] [--split F] [--comb noisyor|mean|max] [--prior MODE BETA] [--prompts [--topk K]] --test TEST.bin [--train A.bin B.bin ...]
#include "replay_common.h"

#include <cstring>
#include <string>
#include <unordered_map>

struct table_t {
    int L, E;
    int comb = 0;                                          // how this step's experts' votes combine: 0 noisy-OR, 1 mean, 2 max (--comb)
    std::unordered_map<int, std::vector<float>> pair;     // key li * L + lj -> E x E counts (a, b)
    std::unordered_map<int, std::vector<float>> seen;     // key -> E counts of a
    void add(int li, const std::vector<int32_t> & a, int lj, const std::vector<int32_t> & b) {
        const int k = li * L + lj;
        auto & P = pair[k]; auto & S = seen[k];
        if (P.empty()) { P.assign((size_t) E * E, 0.0f); S.assign(E, 0.0f); }
        for (int x : a) { if (x < 0 || x >= E) continue; S[x] += 1; for (int y : b) if (y >= 0 && y < E) P[(size_t) x * E + y] += 1; }
    }
    void score(int li, const std::vector<int32_t> & a, int lj, std::vector<float> & out) const {
        out.assign(E, 0.0f);
        auto ip = pair.find(li * L + lj);
        if (ip == pair.end()) return;
        const auto & P = ip->second; const auto & S = seen.at(li * L + lj);
        std::vector<double> acc(E, comb == 0 ? 1.0 : 0.0);
        int n = 0;
        for (int x : a) {
            if (x < 0 || x >= E || S[x] < 1) continue;
            n++;
            for (int y = 0; y < E; y++) {
                const double p = P[(size_t) x * E + y] / (S[x] + 1.0);     // +1: a pair seen once is not certain
                if (comb == 0) acc[y] *= 1.0 - p; else if (comb == 1) acc[y] += p; else acc[y] = std::max(acc[y], p);
            }
        }
        for (int y = 0; y < E; y++) out[y] = (float) (comb == 0 ? 1.0 - acc[y] : comb == 1 ? (n ? acc[y] / n : 0.0) : acc[y]);
    }
};

static std::vector<int32_t> uniq_of(const std::vector<int32_t> & ids, int E) {
    std::vector<int32_t> u;
    for (int e : ids) { if (e < 0 || e >= E) continue; bool d = false; for (int x : u) d = d || x == e; if (!d) u.push_back(e); }
    return u;
}

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: modeb_probe FRACTION [--loop S,E,C] [--split F] --test TEST.bin [--train A.bin ...]\n"); return 2; }
    const double frac = std::atof(argv[1]);
    int ls = -1, le = -1, lc = 1;
    double split = 0;
    bool prompts = false;
    int topk = 0;
    int comb = 0, prior_mode = 0;
    float prior_beta = 0.0f;
    std::string test;
    std::vector<std::string> train;
    for (int a = 2; a < argc; a++) {
        const std::string s = argv[a];
        if (s == "--loop" && a + 1 < argc) std::sscanf(argv[++a], "%d,%d,%d", &ls, &le, &lc);
        else if (s == "--split" && a + 1 < argc) split = std::atof(argv[++a]);
        else if (s == "--test" && a + 1 < argc) test = argv[++a];
        else if (s == "--prompts") prompts = true;
        else if (s == "--topk" && a + 1 < argc) topk = std::atoi(argv[++a]);
        else if (s == "--prior" && a + 2 < argc) { prior_mode = std::atoi(argv[++a]); prior_beta = (float) std::atof(argv[++a]); }
        else if (s == "--comb" && a + 1 < argc) { const std::string c = argv[++a]; comb = c == "mean" ? 1 : c == "max" ? 2 : 0; }
        else if (s == "--train") { while (a + 1 < argc && argv[a + 1][0] != '-') train.push_back(argv[++a]); }
    }
    const auto T = load(test.c_str(), prompts);
    std::vector<std::vector<rec_t>> TR;
    for (const auto & f : train) TR.push_back(load(f.c_str(), prompts));
    int L = 0, E = 0;
    for (const auto * v : { &T }) for (const auto & r : *v) { L = std::max(L, r.layer + 1); for (int e : r.ids) E = std::max(E, e + 1); }
    for (const auto & v : TR) for (const auto & r : v) { L = std::max(L, r.layer + 1); for (int e : r.ids) E = std::max(E, e + 1); }
    const auto tk = token_index(T, ls, le, lc);
    const int n_tok = tk.empty() ? 0 : tk.back() + 1;
    const int t_split = (int) (split * n_tok);
    table_t tab{ L, E, comb, {}, {} };
    for (const auto & v : TR) {
        const auto tv = token_index(v, ls, le, lc);
        for (size_t i = 0; i + 1 < v.size(); i++) if (!v[i].prompt && !v[i + 1].prompt && tv[i] == tv[i + 1]) tab.add(v[i].layer, uniq_of(v[i].ids, E), v[i + 1].layer, uniq_of(v[i + 1].ids, E));
    }
    if (split > 0) for (size_t i = 0; i + 1 < T.size() && tk[i + 1] < t_split; i++) if (!T[i].prompt && !T[i + 1].prompt && tk[i] == tk[i + 1]) tab.add(T[i].layer, uniq_of(T[i].ids, E), T[i + 1].layer, uniq_of(T[i + 1].ids, E));
    // the test: ClassLRU-8 residency over the whole test trace (it warms up on the train part when --split), scored after t_split + 10 % of the rest
    std::vector<char> has(L, 0);
    for (const auto & r : T) has[r.layer] = 1;
    int n_layers = 0;
    for (char c : has) n_layers += c;
    pool_t P(L, E, 8, (size_t) (frac * n_layers * E));
    if (prior_mode > 0) {             // the offline use rate per expert, from the train traces (and the train part of the test trace)
        std::vector<double> cnt((size_t) L * E, 0.0); double toks = 0;
        for (const auto & v : TR) { const auto tv = token_index(v, ls, le, lc); toks += tv.empty() ? 0 : tv.back() + 1; for (const auto & r : v) if (!r.prompt) for (int e : uniq_of(r.ids, E)) cnt[(size_t) r.layer * E + e] += 1; }
        if (split > 0) { toks += t_split; for (size_t i = 0; i < T.size() && tk[i] < t_split; i++) if (!T[i].prompt) for (int e : uniq_of(T[i].ids, E)) cnt[(size_t) T[i].layer * E + e] += 1; }
        P.prior.assign((size_t) L * E, 0.0f);
        for (size_t k = 0; k < cnt.size(); k++) P.prior[k] = (float) (toks > 0 ? cnt[k] / toks : 0.0);
        P.prior_mode = prior_mode; P.prior_beta = prior_beta;
    }
    const int t_score = t_split + (int) ((n_tok - t_split) * 0.1);
    const float gates[4] = { 0.3f, 0.5f, 0.65f, 0.8f };
    uint64_t cand[4] = {}, good[4] = {}, cov[4] = {}, all_c[4] = {}, all_g[4] = {}, misses = 0, picks = 0, hits = 0;
    int scored_tok = 0, last_tok = -1;
    std::vector<float> sc;
    if (topk <= 0) for (const auto & r : T) if (!r.prompt) topk = std::max(topk, (int) r.ids.size());     // experts per token (prompt batch size = sum of counts / topk)
    uint64_t prompt_ev = 0;
    for (size_t i = 0; i < T.size(); i++) {
        const int il = T[i].layer;
        P.tok = (uint32_t) tk[i];
        if (T[i].prompt) { prompt_ev += P.apply_prompt(T[i], topk, [&](auto in_use) { return P.classlru_victim(in_use); }); continue; }
        const auto u = uniq_of(T[i].ids, E);
        const bool scoring = tk[i] >= t_score;
        if (scoring && tk[i] != last_tok) { scored_tok++; last_tok = tk[i]; }
        auto key = [&](int l, int e) { return l * E + e; };
        if (scoring) for (int e : u) { picks++; hits += P.res[key(il, e)] != 0; }
        for (int e : u) if (P.res[key(il, e)]) P.use(key(il, e), true);
        std::vector<int32_t> miss;
        for (int e : u) if (!P.res[key(il, e)]) miss.push_back(e);
        std::sort(miss.begin(), miss.end());
        auto in_use = [&](int k) { if (k / E != il) return false; for (int x : u) if (k % E == x) return true; return false; };
        for (int e : miss) {
            if (P.n_res >= P.slots) { const int v = P.classlru_victim(in_use); if (v < 0) break; P.evict(v); }
            P.insert(key(il, e));
        }
        // the forecast for the next step of the same token, made now (after this step ran), checked against that step and the cache as it is now
        if (scoring && i + 1 < T.size() && !T[i + 1].prompt && tk[i + 1] == tk[i]) {
            const int lj = T[i + 1].layer;
            const auto nx = uniq_of(T[i + 1].ids, E);
            std::vector<char> used(E, 0);
            for (int e : nx) used[e] = 1;
            uint64_t nmiss = 0;
            for (int e : nx) nmiss += !P.res[key(lj, e)];
            misses += nmiss;
            tab.score(il, u, lj, sc);
            for (int g = 0; g < 4; g++) {
                for (int b = 0; b < E; b++) {
                    if (sc[b] < gates[g]) continue;
                    all_c[g]++; all_g[g] += used[b];
                    if (P.res[key(lj, b)]) continue;
                    cand[g]++; good[g] += used[b]; cov[g] += used[b];
                }
            }
        }
    }
    if (prompts) std::printf("modeb_probe: prompt records replayed (scan rule, top-k %d): %llu evictions from prompts\n", topk, (unsigned long long) prompt_ev);
    std::printf("modeb_probe: test %s, %d tokens scored (train: %zu traces%s), %d layers x %d experts, ClassLRU-8 at fraction %.3f: hit %.2f %%, %.2f misses per token\n",
                test.c_str(), scored_tok, train.size(), split > 0 ? " + the first part of the test trace" : "", n_layers, E, frac, 100.0 * hits / (picks ? picks : 1),
                (double) misses / (scored_tok ? scored_tok : 1));
    for (int g = 0; g < 4; g++)
        std::printf("modeb_probe: gate %.2f: non-resident candidates %.2f per token, precision %.3f, covering %.1f %% of misses; all experts at the gate: precision %.3f (%.1f per token)\n",
                    gates[g], (double) cand[g] / (scored_tok ? scored_tok : 1), cand[g] ? (double) good[g] / cand[g] : 0.0, 100.0 * cov[g] / (misses ? misses : 1),
                    all_c[g] ? (double) all_g[g] / all_c[g] : 0.0, (double) all_c[g] / (scored_tok ? scored_tok : 1));
    return 0;
}
