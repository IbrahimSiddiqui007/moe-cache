#!/usr/bin/env python3
"""Reference model of the adaptive draft policy. Design: docs/reference/spec_policy_design.md.

Pure Python, no engine. The C++ port must give the same decision (drafter and n) for every vector in
tests/data/spec_policy_golden.json; doubles and the same order of operations are used on purpose.
Usage: python3 tools/spec_policy_ref.py --write-golden tests/data/spec_policy_golden.json
"""
import json
import sys

NONE, NGRAM, MTP = 0, 1, 2
DRAFTERS = (NGRAM, MTP)
REGIMES = ("prose", "think", "code", "tool")
N_POS = 16
EMA_W = 1.0 / 32.0
RLS_LAMBDA = 0.98
OUTLIER_X = 4.0
G_MIN = 0.3
SHRINK_STEPS = 4


def ngram_bucket(m):
    return 0 if m <= 2 else (1 if m <= 5 else 2)


class CostModel:
    """t = a + b*n + c*x, recursive least squares on [1, n, x] with forgetting."""

    def __init__(self):
        self.theta: list = []
        self.P: list = []

    def ready(self):
        return bool(self.theta)

    def predict(self, n, x):
        a, b, c = self.theta
        return a + b * n + c * x

    def observe(self, n, x, t):
        if not self.theta:
            if n != 0:
                return False      # start only from a plain step
            self.theta = [t, t / 8.0, t / 4.0]
            self.P = [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]]
            return True
        pred = self.predict(n, x)
        if pred > 0 and t > OUTLIER_X * pred:
            return False
        f = [1.0, float(n), float(x)]
        # plain left-to-right sums (not sum(): CPython 3.12+ compensates it), so a C++ port can match bit for bit
        Pf = [self.P[i][0] * f[0] + self.P[i][1] * f[1] + self.P[i][2] * f[2] for i in range(3)]
        denom = RLS_LAMBDA + (f[0] * Pf[0] + f[1] * Pf[1] + f[2] * Pf[2])
        k = [Pf[i] / denom for i in range(3)]
        err = t - pred
        self.theta = [self.theta[i] + k[i] * err for i in range(3)]
        fP = [f[0] * self.P[0][j] + f[1] * self.P[1][j] + f[2] * self.P[2][j] for j in range(3)]
        self.P = [[(self.P[i][j] - k[i] * fP[j]) / RLS_LAMBDA for j in range(3)] for i in range(3)]
        # keep the model physical: no negative step or per-token cost
        self.theta = [max(self.theta[0], 1e-3), max(self.theta[1], 0.0), max(self.theta[2], 0.0)]
        return True


NGRAM_PRIOR = (0.3, 0.6, 0.85)   # by match-length bucket: a long match is likely a copy, so start optimistic and let it learn


def prior(drafter, i, bucket=0):
    if drafter == MTP:
        return 0.7 if i == 0 else 0.5
    return NGRAM_PRIOR[bucket]


class Accept:
    def __init__(self):
        # key: (drafter, regime, bucket) -> list of N_POS probs; bucket is 0 for MTP
        self.p = {}

    def get(self, drafter, regime, bucket):
        key = (drafter, regime, bucket)
        if key not in self.p:
            self.p[key] = [prior(drafter, i, bucket) for i in range(N_POS)]
        return self.p[key]

    def observe(self, drafter, regime, bucket, n, k):
        p = self.get(drafter, regime, bucket)
        for i in range(min(n, N_POS)):
            hit = 1.0 if i < k else 0.0
            p[i] = p[i] + EMA_W * (hit - p[i])
            if i >= k:
                break     # positions after the first reject were not tested


class Regime:
    """Tracks the regime from emitted text: the transitions in the design table, nothing else.

    code via a fence: entered on ``` in prose, left on the next ```; code or tool via a bracket: entered on { or [ at a
    line start (code) or after <tool_call> (tool), left when the bracket depth is back to 0 or on </tool_call>."""

    def __init__(self):
        self.state = "prose"
        self.depth = 0
        self.fence = False
        self.line_start = True
        self.tail = ""

    def feed(self, text):
        for ch in text:
            self.tail = (self.tail + ch)[-16:]
            if self.state == "think":
                if self.tail.endswith("</think>"):
                    self.state = "prose"
            elif self.state == "code" and self.fence:
                if self.tail.endswith("```"):
                    self.state, self.fence, self.tail = "prose", False, ""
            elif self.state in ("code", "tool") and self.depth > 0:
                if ch in "{[":
                    self.depth += 1
                elif ch in "}]":
                    self.depth -= 1
                    if self.depth == 0:
                        self.state = "prose"
            elif self.state == "tool":
                if self.tail.endswith("</tool_call>"):
                    self.state = "prose"
                elif ch in "{[":
                    self.depth = 1
            else:
                if self.tail.endswith("<think>"):
                    self.state = "think"
                elif self.tail.endswith("<tool_call>"):
                    self.state, self.depth = "tool", 0
                elif self.tail.endswith("```"):
                    self.state, self.fence, self.tail = "code", True, ""
                elif self.line_start and ch in "{[":
                    self.state, self.depth = "code", 1
            if ch == "\n":
                self.line_start = True
            elif ch not in " \t":
                self.line_start = False
        return self.state


def best_n(cost, probs, n_cap, x_of_n, d):
    """argmax over n in 1..n_cap of E(n)/C(n); ties go to the smaller n. Returns (n, rate)."""
    best, best_rate = 0, -1.0
    e, run = 1.0, 1.0
    for n in range(1, n_cap + 1):
        run *= probs[n - 1]
        e += run
        c = cost.predict(n, x_of_n(n)) + d * n
        rate = e / c
        if rate > best_rate + 1e-12:
            best, best_rate = n, rate
    return best, best_rate


class Policy:
    def __init__(self, n_max=16, n_max_mtp=2, n_rs_seq=0, have_mtp=True):
        self.n_max, self.n_max_mtp, self.n_rs_seq, self.have_mtp = n_max, n_max_mtp, n_rs_seq, have_mtp
        self.cost = CostModel()
        self.acc = Accept()
        self.regime = Regime()
        self.d = {NGRAM: 0.0, MTP: 0.0}
        self.shrink = {}      # (drafter, regime) -> (cap, steps left)

    def x_of_n(self, n):
        return 1 if n > self.n_rs_seq else 0

    def cap(self, drafter, regime, n):
        s = self.shrink.get((drafter, regime))
        return min(n, s[0]) if s else n

    def decide(self, ngram_len, ngram_match, q1=None, g=None):
        """Returns (drafter, n). ngram_len = tokens the n-gram lookup offers (0 = none)."""
        if not self.cost.ready():
            return (NONE, 0)
        if g is not None and g < G_MIN:
            return (NONE, 0)
        r = self.regime.state
        rate0 = 1.0 / self.cost.predict(0, 0)
        choice = (NONE, 0, rate0)
        if ngram_len > 0:
            probs = self.acc.get(NGRAM, r, ngram_bucket(ngram_match))
            n, rate = best_n(self.cost, probs, self.cap(NGRAM, r, min(ngram_len, self.n_max, N_POS)), self.x_of_n, self.d[NGRAM])
            if n > 0 and rate > choice[2] + 1e-12:
                choice = (NGRAM, n, rate)
        if self.have_mtp:
            probs = list(self.acc.get(MTP, r, 0))
            if q1 is not None:
                probs[0] = min(probs[0], q1)
            n, rate = best_n(self.cost, probs, self.cap(MTP, r, min(self.n_max_mtp, N_POS)), self.x_of_n, self.d[MTP])
            if n > 0 and rate > choice[2] + 1e-12:
                choice = (MTP, n, rate)
        return (choice[0], choice[1])

    def observe(self, drafter, n, k, t_ms, ngram_match=0, x=None, d_ms=None):
        """After a step: drafter used, n drafted, k accepted, step time; x defaults to the planned checkpoint path."""
        r = self.regime.state
        self.cost.observe(n, self.x_of_n(n) if x is None else x, t_ms)
        if drafter != NONE and n > 0:
            self.acc.observe(drafter, r, ngram_bucket(ngram_match) if drafter == NGRAM else 0, n, k)
            if d_ms is not None:
                self.d[drafter] += 0.125 * (d_ms / n - self.d[drafter])
        for key in list(self.shrink):
            cap, left = self.shrink[key]
            self.shrink[key] = (cap, left - 1)
            if left - 1 <= 0:
                del self.shrink[key]
        if drafter != NONE and k < n:
            self.shrink[(drafter, r)] = (max(k, 1), SHRINK_STEPS)


def golden_vectors():
    """A fixed scripted run; each decision and its inputs are recorded."""
    out = []
    pol = Policy(n_max=16, n_max_mtp=2, n_rs_seq=1, have_mtp=True)
    script = [
        # (text emitted, ngram_len, ngram_match, q1, g, outcome k for the chosen draft, t base ms)
        ("Hello", 0, 0, None, None, 0, 50.0),
        (" world", 0, 0, 0.9, 0.95, 2, 50.0),
        (" the", 8, 6, 0.8, 0.9, 8, 50.0),
        ("<think>", 3, 2, 0.4, 0.5, 0, 50.0),
        (" hmm", 0, 0, 0.2, 0.2, 0, 50.0),
        ("</think>\n", 12, 7, 0.95, 0.99, 12, 50.0),
        ("```\n", 16, 9, 0.9, 0.9, 3, 50.0),
        ("x = 1\n", 16, 9, 0.9, 0.9, 16, 50.0),
        ("```\n", 2, 1, 0.6, 0.7, 1, 50.0),
        ("<tool_call>", 5, 4, 0.9, 0.9, 5, 50.0),
        ('{"name": "x"}', 6, 6, 0.9, 0.9, 6, 50.0),
        ("</tool_call>\n", 0, 0, 0.9, 0.9, 1, 50.0),
    ]
    for step in range(40):
        text, ng_len, ng_m, q1, g, k_out, base = script[step % len(script)]
        regime = pol.regime.feed(text)
        dr, n = pol.decide(ng_len, ng_m, q1, g)
        k = min(k_out, n)
        x = pol.x_of_n(n)
        t = base + 6.0 * n + 20.0 * x + (5.0 if k < n else 0.0)
        out.append({"step": step, "text": text, "regime": regime, "ngram_len": ng_len, "ngram_match": ng_m,
                    "q1": q1, "g": g, "drafter": dr, "n": n, "k": k, "t_ms": t,
                    "theta": [round(v, 9) for v in pol.cost.theta] if pol.cost.ready() else None})
        pol.observe(dr, n, k, t, ngram_match=ng_m, d_ms=0.5 * n if dr == MTP else 0.01 * n)
    return out


def main(argv):
    if len(argv) == 3 and argv[1] == "--write-golden":
        with open(argv[2], "w", encoding="utf-8") as f:
            json.dump({"note": "adaptive draft policy reference vectors; regenerate with tools/spec_policy_ref.py --write-golden",
                       "params": {"n_max": 16, "n_max_mtp": 2, "n_rs_seq": 1, "have_mtp": True},
                       "vectors": golden_vectors()}, f, indent=1)
            f.write("\n")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
