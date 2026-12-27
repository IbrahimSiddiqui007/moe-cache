// CACHE-1874: the trace loader and the plugin RAM cache port (lru / classlru, src/mc_state_lru.inl) shared by tools/policy_replay.cpp and
// tools/modeb_probe.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct rec_t { int layer; std::vector<int32_t> ids; std::vector<int32_t> cnt; bool prompt = false; };     // cnt: prompt histograms only (uses per expert)

// one MOE_CACHE_TRACE_IDS file: decode records (int16 layer, int16 n, n x int16 expert); with prompts = true also the MOE_CACHE_TRACE_PROMPT
// histograms (int16 -1-layer, int16 n, n x (int16 expert, int16 count), src/mc_compute.inl), else they are skipped. Consecutive identical records
// are one step (the plugin writes one record per expert matmul call).
static std::vector<rec_t> load(const char * path, bool prompts = false) {
    std::vector<rec_t> out;
    FILE * f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "replay: cannot open %s\n", path); std::exit(2); }
    int16_t hdr[2];
    while (std::fread(hdr, 2, 2, f) == 2) {
        rec_t r{ hdr[0], {}, {} };
        if (hdr[0] < 0) {
            if (!prompts) { std::fseek(f, 4L * hdr[1], SEEK_CUR); continue; }
            std::vector<int16_t> v((size_t) hdr[1] * 2);
            if (std::fread(v.data(), 2, v.size(), f) != v.size()) break;
            r.layer = -1 - hdr[0]; r.prompt = true;
            for (size_t i = 0; i < v.size(); i += 2) { r.ids.push_back(v[i]); r.cnt.push_back(v[i + 1]); }
        } else {
            std::vector<int16_t> v(hdr[1]);
            if (std::fread(v.data(), 2, v.size(), f) != v.size()) break;
            r.ids.assign(v.begin(), v.end());
        }
        if (!out.empty() && out.back().prompt == r.prompt && out.back().layer == r.layer && out.back().ids == r.ids && out.back().cnt == r.cnt) continue;
        out.push_back(std::move(r));
    }
    std::fclose(f);
    return out;
}

// the decode-token index of every record (src/mc_lru_rule.h rule: a lower layer starts a token; loop models count one per loop_count passes);
// a prompt record keeps the token of the decode step before it and does not move the rule's last layer
static std::vector<int> token_index(const std::vector<rec_t> & recs, int ls, int le, int lc) {
    std::vector<int> tk(recs.size());
    int t = -1, last = 1 << 30, lp = 0;
    for (size_t i = 0; i < recs.size(); i++) {
        if (recs[i].prompt) { tk[i] = t < 0 ? 0 : t; continue; }
        const int l = recs[i].layer;
        bool nw = false;
        if (l < last || last == (1 << 30)) {
            if (last != (1 << 30) && ls >= 0 && lc > 1 && l >= ls && last < le) { if (++lp >= lc) { nw = true; lp = 0; } }
            else { nw = true; lp = 0; }
        }
        if (nw) t++;
        last = l; tk[i] = t;
    }
    return tk;
}

struct pool_t {
    int L, E, nclass;
    size_t slots;
    double hl = 128.0;
    std::vector<char> res;
    std::vector<int32_t> prev, next, rpos;
    std::vector<uint32_t> last_tok, crf_tok;
    std::vector<float> crf, decay_tab;
    std::vector<uint8_t> cls;
    std::vector<int32_t> mruc, lruc;
    std::vector<int64_t> rv;          // resident keys, dense (O(1) random draws)
    size_t n_res = 0;
    std::vector<float> prior;         // Mode B probe: an offline use rate per expert (uses per token, from other traces); empty = off
    float prior_beta = 0.0f;
    int prior_mode = 0;               // 1: the class tails compete by age / 2^class / (1 + beta * prior); 2: the class comes from count + beta * prior
    uint32_t tok = 0;

    pool_t(int L_, int E_, int nclass_, size_t slots_) : L(L_), E(E_), nclass(nclass_), slots(slots_) {
        const size_t K = (size_t) L * E;
        res.assign(K, 0); prev.assign(K, -1); next.assign(K, -1); rpos.assign(K, -1);
        last_tok.assign(K, 0); crf_tok.assign(K, 0); crf.assign(K, 0.0f); cls.assign(K, 0);
        mruc.assign(nclass, -1); lruc.assign(nclass, -1);
        const size_t n = (size_t) std::min(65536.0, hl * 24.0 + 1.0);
        decay_tab.resize(n);
        for (size_t i = 0; i < n; i++) decay_tab[i] = (float) std::exp2(-(double) i / hl);
    }
    void unlink(int s) {
        const int c = cls[s];
        if (prev[s] >= 0) next[prev[s]] = next[s]; else mruc[c] = next[s];
        if (next[s] >= 0) prev[next[s]] = prev[s]; else lruc[c] = prev[s];
        prev[s] = next[s] = -1;
    }
    void push_lru(int s) {           // the cold end of its class list (plugin push_lru: a scan batch's load is the first to go)
        const int c = cls[s];
        next[s] = -1; prev[s] = lruc[c];
        if (lruc[c] >= 0) next[lruc[c]] = s;
        lruc[c] = s;
        if (mruc[c] < 0) mruc[c] = s;
    }
    void push_mru(int s) {
        const int c = cls[s];
        prev[s] = -1; next[s] = mruc[c];
        if (mruc[c] >= 0) prev[mruc[c]] = s;
        mruc[c] = s;
        if (lruc[c] < 0) lruc[c] = s;
    }
    // score_use (classlru) / touch_use (plain: nclass 1 keeps class 0)
    void use(int s, bool in_list) {
        uint8_t c = cls[s];
        if (nclass > 1) {
            const uint32_t dt = tok - crf_tok[s];
            crf[s] = crf[s] * (dt < decay_tab.size() ? decay_tab[dt] : 0.0f) + 1.0f;
            crf_tok[s] = tok;
            c = (uint8_t) std::min(nclass - 1, std::ilogb(crf[s] + (prior_mode == 2 && !prior.empty() ? prior_beta * prior[s] : 0.0f)));
        }
        if (in_list) unlink(s);
        cls[s] = c;
        last_tok[s] = tok;
        push_mru(s);
    }
    // the oldest evictable node of every class list competes by age / 2^class, ties to the lower class (plugin pick_victim)
    template <class F> int classlru_victim(F in_use) const {
        int best = -1; double best_sc = -1.0;
        for (int c = 0; c < nclass; c++) {
            int v = lruc[c];
            while (v >= 0 && in_use(v)) v = prev[v];
            if (v < 0) continue;
            if (nclass == 1) return v;
            double sc = (double) (uint32_t) (tok - last_tok[v]) / (double) (1 << c);
            if (prior_mode == 1 && !prior.empty()) sc /= 1.0 + prior_beta * prior[v];
            if (sc > best_sc) { best_sc = sc; best = v; }
        }
        return best;
    }
    // a prompt batch (prefill) that is not a scan: the age is refreshed, the count is not (plugin score_use with cur_decode false)
    void touch_prefill(int s, bool in_list) {
        if (in_list) unlink(s);
        last_tok[s] = tok;
        push_mru(s);
    }
    // a prompt record (plugin rule, src/mc_state_lru.inl): a scan batch (>= 32 tokens, MOE_CACHE_SCAN_TOKENS) leaves resident experts as they are
    // and loads the missing ones at the cold end; a shorter prefill refreshes ages and loads at the warm end; counts move only in decode.
    // Returns the evictions. victim(in_use) picks what goes.
    template <class V> int apply_prompt(const struct rec_t & r, int topk, V victim) {
        long long ntok = 0;
        for (int c : r.cnt) ntok += c;
        ntok = topk > 0 ? ntok / topk : ntok;
        const bool scan = ntok >= 32;
        int ev = 0;
        auto in_use = [&](int k) { if (k / E != r.layer) return false; for (int x : r.ids) if (k % E == x) return true; return false; };
        for (int e : r.ids) {
            if (e < 0 || e >= E) continue;
            const int k = r.layer * E + e;
            if (res[k]) { if (!scan) touch_prefill(k, true); continue; }
            if (n_res >= slots) { const int v = victim(in_use); if (v < 0) continue; evict(v); ev++; }
            res[k] = 1; n_res++;
            rpos[k] = (int32_t) rv.size(); rv.push_back(k);
            if (scan) push_lru(k); else touch_prefill(k, false);
        }
        return ev;
    }
    void evict(int s) {
        unlink(s); res[s] = 0; n_res--;
        const int32_t at = rpos[s]; rv[at] = rv.back(); rpos[rv.back()] = at; rv.pop_back(); rpos[s] = -1;
    }
    void insert(int s) {
        res[s] = 1; n_res++;
        rpos[s] = (int32_t) rv.size(); rv.push_back(s);
        use(s, false);
    }
};
