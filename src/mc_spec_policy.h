// DECODE-1741: the adaptive draft policy (design: docs/reference/spec_policy_design.md), ported line for line from tools/spec_policy_ref.py.
// Header-only C++17, no ggml and no llama includes, namespace mcspec. The Python is the reference model and tests/data/spec_policy_golden.json
// its vectors: tests/spec_policy_test.cpp replays them and wants the same regime, drafter, n and theta.
// doubles and the same order of operations as the Python on purpose. Every table is a fixed-size array and decide() allocates nothing.
// "Not given" is a negative value everywhere: q1 and g (float) in decide(), x (int) and d_ms (double) in observe().
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>

namespace mcspec {

enum Drafter  { NONE = 0, NGRAM = 1, MTP = 2 };
enum RegimeId { PROSE = 0, THINK = 1, CODE = 2, TOOL = 3 };      // the Python's ("prose", "think", "code", "tool")

constexpr int    N_POS        = 16;
constexpr int    N_DRAFTERS   = 2;                               // the tables are indexed by drafter - 1 (NGRAM, MTP)
constexpr int    N_REGIMES    = 4;
constexpr int    N_BUCKETS    = 3;                               // n-gram match length 1-2, 3-5, 6+
constexpr double EMA_W        = 1.0 / 32.0;
constexpr double RLS_LAMBDA   = 0.98;
constexpr double OUTLIER_X    = 4.0;
constexpr double G_MIN        = 0.3;
constexpr int    SHRINK_STEPS = 4;
constexpr double NGRAM_PRIOR[N_BUCKETS] = { 0.3, 0.6, 0.85 };    // by match-length bucket: a long match is likely a copy, so start optimistic and let it learn

inline int ngram_bucket(int m) {
    return m <= 2 ? 0 : (m <= 5 ? 1 : 2);
}

inline double prior(int drafter, int i, int bucket) {
    if (drafter == MTP) {
        return i == 0 ? 0.7 : 0.5;
    }
    return NGRAM_PRIOR[bucket];
}

// Plain left-to-right sums, as in the Python: bit-identical wherever a*b+c is not contracted into an FMA (the x86-64 baseline, -ffp-contract=off).
inline double sum3(double x0, double x1, double x2) {
    return x0 + x1 + x2;
}

struct CostModel {
    // t = a + b*n + c*x, recursive least squares on [1, n, x] with forgetting.
    bool   has_theta = false;                       // the Python's "theta is not empty"
    double theta[3]  = { 0.0, 0.0, 0.0 };           // a, b, c
    double P[3][3]   = {};

    bool ready() const {
        return has_theta;
    }

    double predict(int n, int x) const {
        const double a = theta[0], b = theta[1], c = theta[2];
        return a + b * (double) n + c * (double) x;
    }

    bool observe(int n, int x, double t) {
        if (!has_theta) {
            if (n != 0) {
                return false;      // start only from a plain step
            }
            theta[0] = t;
            theta[1] = t / 8.0;
            theta[2] = t / 4.0;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    P[i][j] = i == j ? 100.0 : 0.0;
                }
            }
            has_theta = true;
            return true;
        }
        const double pred = predict(n, x);
        if (pred > 0 && t > OUTLIER_X * pred) {
            return false;
        }
        const double f[3] = { 1.0, (double) n, (double) x };
        double Pf[3];
        for (int i = 0; i < 3; ++i) {
            Pf[i] = sum3(P[i][0] * f[0], P[i][1] * f[1], P[i][2] * f[2]);
        }
        const double denom = RLS_LAMBDA + sum3(f[0] * Pf[0], f[1] * Pf[1], f[2] * Pf[2]);
        double k[3];
        for (int i = 0; i < 3; ++i) {
            k[i] = Pf[i] / denom;
        }
        const double err = t - pred;
        for (int i = 0; i < 3; ++i) {
            theta[i] = theta[i] + k[i] * err;
        }
        double fP[3];                                 // from the old P, as in the Python (theta is updated before it, P after it)
        for (int j = 0; j < 3; ++j) {
            fP[j] = sum3(f[0] * P[0][j], f[1] * P[1][j], f[2] * P[2][j]);
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                P[i][j] = (P[i][j] - k[i] * fP[j]) / RLS_LAMBDA;
            }
        }
        // keep the model physical: no negative step or per-token cost
        theta[0] = std::max(theta[0], 1e-3);
        theta[1] = std::max(theta[1], 0.0);
        theta[2] = std::max(theta[2], 0.0);
        return true;
    }
};

struct Accept {
    // p[drafter - 1][regime][bucket][position]; bucket is 0 for MTP. The Python fills a table with the priors on first use; the same values are set here at the start.
    double p[N_DRAFTERS][N_REGIMES][N_BUCKETS][N_POS];

    Accept() {
        for (int d = 0; d < N_DRAFTERS; ++d) {
            for (int r = 0; r < N_REGIMES; ++r) {
                for (int b = 0; b < N_BUCKETS; ++b) {
                    for (int i = 0; i < N_POS; ++i) {
                        p[d][r][b][i] = prior(d + 1, i, b);
                    }
                }
            }
        }
    }

    double * get(int drafter, int regime, int bucket) {
        return p[drafter - 1][regime][bucket];
    }

    const double * get(int drafter, int regime, int bucket) const {
        return p[drafter - 1][regime][bucket];
    }

    void observe(int drafter, int regime, int bucket, int n, int k) {
        double * q = get(drafter, regime, bucket);
        for (int i = 0; i < std::min(n, N_POS); ++i) {
            const double hit = i < k ? 1.0 : 0.0;
            q[i] = q[i] + EMA_W * (hit - q[i]);
            if (i >= k) {
                break;     // positions after the first reject were not tested
            }
        }
    }
};

struct Regime {
    // Tracks the regime from emitted text: the transitions in the design table, nothing else.
    //
    // code via a fence: entered on ``` in prose, left on the next ```; code or tool via a bracket: entered on { or [ at a
    // line start (code) or after <tool_call> (tool), left when the bracket depth is back to 0 or on </tool_call>.
    //
    // The Python keeps the last 16 characters; every tag is ASCII, so the last 16 bytes end in the same tags.
    static constexpr int TAIL = 16;

    int  state      = PROSE;
    int  depth      = 0;
    bool fence      = false;
    bool line_start = true;
    char tail[TAIL] = {};
    int  tail_len   = 0;

    int feed(const std::string & text) {
        return feed(text.data(), text.size());
    }

    int feed(const char * text, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            const char ch = text[i];
            push(ch);
            if (state == THINK) {
                if (ends("</think>")) {
                    state = PROSE;
                }
            } else if (state == CODE && fence) {
                if (ends("```")) {
                    state = PROSE;
                    fence = false;
                    tail_len = 0;
                }
            } else if ((state == CODE || state == TOOL) && depth > 0) {
                if (ch == '{' || ch == '[') {
                    depth += 1;
                } else if (ch == '}' || ch == ']') {
                    depth -= 1;
                    if (depth == 0) {
                        state = PROSE;
                    }
                }
            } else if (state == TOOL) {
                if (ends("</tool_call>")) {
                    state = PROSE;
                } else if (ch == '{' || ch == '[') {
                    depth = 1;
                }
            } else {
                if (ends("<think>")) {
                    state = THINK;
                } else if (ends("<tool_call>")) {
                    state = TOOL;
                    depth = 0;
                } else if (ends("```")) {
                    state = CODE;
                    fence = true;
                    tail_len = 0;
                } else if (line_start && (ch == '{' || ch == '[')) {
                    state = CODE;
                    depth = 1;
                }
            }
            if (ch == '\n') {
                line_start = true;
            } else if (ch != ' ' && ch != '\t') {
                line_start = false;
            }
        }
        return state;
    }

private:
    void push(char ch) {
        if (tail_len < TAIL) {
            tail[tail_len++] = ch;
        } else {
            for (int i = 0; i < TAIL - 1; ++i) {
                tail[i] = tail[i + 1];
            }
            tail[TAIL - 1] = ch;
        }
    }

    template <size_t N>
    bool ends(const char (&tag)[N]) const {
        const int n = (int) (N - 1);
        return tail_len >= n && std::memcmp(tail + tail_len - n, tag, (size_t) n) == 0;
    }
};

struct Best {
    int    n;
    double rate;
};

// argmax over n in 1..n_cap of E(n)/C(n); ties go to the smaller n. x_of_n(n) = n > n_rs_seq.
inline Best best_n(const CostModel & cost, const double * probs, int n_cap, int n_rs_seq, double d) {
    int    best      = 0;
    double best_rate = -1.0;
    double e = 1.0, run = 1.0;
    for (int n = 1; n <= n_cap; ++n) {
        run *= probs[n - 1];
        e += run;
        const double c = cost.predict(n, n > n_rs_seq ? 1 : 0) + d * (double) n;
        const double rate = e / c;
        if (rate > best_rate + 1e-12) {
            best = n;
            best_rate = rate;
        }
    }
    return { best, best_rate };
}

struct Decision {
    int drafter;
    int n;
};

struct Policy {
    int n_max, n_max_mtp, n_rs_seq;
    bool have_mtp;
    CostModel cost;
    Accept    acc;
    Regime    regime;
    double    d[N_DRAFTERS] = { 0.0, 0.0 };                              // drafting time per token, NGRAM then MTP
    int       shrink_cap[N_DRAFTERS][N_REGIMES]  = {};                   // the Python's shrink[(drafter, regime)] = (cap, steps left) ...
    int       shrink_left[N_DRAFTERS][N_REGIMES] = {};                   // ... with 0 steps left meaning "no entry"

    Policy(int n_max = 16, int n_max_mtp = 2, int n_rs_seq = 0, bool have_mtp = true)
        : n_max(n_max), n_max_mtp(n_max_mtp), n_rs_seq(n_rs_seq), have_mtp(have_mtp) {}

    int x_of_n(int n) const {
        return n > n_rs_seq ? 1 : 0;
    }

    int cap(int drafter, int regime, int n) const {
        const int left = shrink_left[drafter - 1][regime];
        return left > 0 ? std::min(n, shrink_cap[drafter - 1][regime]) : n;
    }

    // ngram_len = tokens the n-gram lookup offers (0 = none). q1 and g are negative when unknown.
    Decision decide(int ngram_len, int ngram_match, float q1 = -1.0f, float g = -1.0f) const {
        if (!cost.ready()) {
            return { NONE, 0 };
        }
        if (g >= 0.0f && (double) g < G_MIN) {
            return { NONE, 0 };
        }
        const int r = regime.state;
        int    choice_drafter = NONE;
        int    choice_n       = 0;
        double choice_rate    = 1.0 / cost.predict(0, 0);
        if (ngram_len > 0) {
            const double * probs = acc.get(NGRAM, r, ngram_bucket(ngram_match));
            const Best b = best_n(cost, probs, cap(NGRAM, r, std::min({ ngram_len, n_max, N_POS })), n_rs_seq, d[NGRAM - 1]);
            if (b.n > 0 && b.rate > choice_rate + 1e-12) {
                choice_drafter = NGRAM;
                choice_n       = b.n;
                choice_rate    = b.rate;
            }
        }
        if (have_mtp) {
            double probs[N_POS];
            const double * mtp = acc.get(MTP, r, 0);
            for (int i = 0; i < N_POS; ++i) {
                probs[i] = mtp[i];
            }
            if (q1 >= 0.0f) {
                probs[0] = std::min(probs[0], (double) q1);
            }
            const Best b = best_n(cost, probs, cap(MTP, r, std::min(n_max_mtp, N_POS)), n_rs_seq, d[MTP - 1]);
            if (b.n > 0 && b.rate > choice_rate + 1e-12) {
                choice_drafter = MTP;
                choice_n       = b.n;
                choice_rate    = b.rate;
            }
        }
        return { choice_drafter, choice_n };
    }

    // After a step: drafter used, n drafted, k accepted, step time; x defaults to the planned checkpoint path (negative = not given),
    // d_ms is the drafting time of the step (negative = not given), ngram_match is the match length the n-gram draft came from.
    void observe(int drafter, int n, int k, double t_ms, int ngram_match = 0, int x = -1, double d_ms = -1.0) {
        const int dr = (drafter == NGRAM || drafter == MTP) ? drafter : NONE;     // any other value counts as NONE, the tables are fixed-size
        const int r = regime.state;
        cost.observe(n, x < 0 ? x_of_n(n) : x, t_ms);
        if (dr != NONE && n > 0) {
            acc.observe(dr, r, dr == NGRAM ? ngram_bucket(ngram_match) : 0, n, k);
            if (d_ms >= 0.0) {
                d[dr - 1] += 0.125 * (d_ms / (double) n - d[dr - 1]);
            }
        }
        for (int i = 0; i < N_DRAFTERS; ++i) {
            for (int j = 0; j < N_REGIMES; ++j) {
                if (shrink_left[i][j] > 0) {
                    shrink_left[i][j] -= 1;
                }
            }
        }
        if (dr != NONE && k < n) {
            shrink_cap[dr - 1][r]  = std::max(k, 1);
            shrink_left[dr - 1][r] = SHRINK_STEPS;
        }
    }
};

}  // namespace mcspec
