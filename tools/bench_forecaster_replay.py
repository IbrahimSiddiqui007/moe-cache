#!/usr/bin/env python3
"""CACHE-1874 phase 0c: replay a decode routing trace through the GPU expert cache under several eviction rules, and score an online expert forecaster.

usage: bench_forecaster_replay.py TRACE.bin [TRACE2.bin ...] (--gguf MODEL.gguf --cache-mib N | --fraction F) [--loop START,END,COUNT]
       [--warmup 0.1] [--horizon 24] [--gate 0.65] [--upload-gibs 8.0] [--rest-ms 16.25] [--expert-mb X] [--arms a,b,...] [--json OUT]

TRACE: a MOE_CACHE_TRACE_IDS recording (plugin, src/mc_compute.inl): records of int16 layer, int16 n, n x int16 expert id, one per MoE layer per decode
step; with MOE_CACHE_TRACE_PROMPT=1 also prompt histograms (layer stored as -1-layer, n pairs of int16 expert, int16 count), which this tool skips for the
cache (large prompt ubatches bypass the cache: llama-moe-cache.cpp get_slot_map) and uses only to mark the turns. Several traces are replayed one after the
other through ONE cache (a session that moves from one conversation to the next); the per-trace rows show each part.

The cache: groups of layers with the same expert tensor layout share one slot pool (llama-moe-cache.cpp "layers of the same device with the same expert
tensor layout share the banks and the LRU of a group"); the budget is split by group bytes, so each group caches the same fraction of its experts. --gguf
reads the groups and the expert sizes; --fraction F gives every layer one pool of F x (layers x experts) slots (a model whose GGUF is not on this machine).
Slots = floor(budget / expert bytes) per group (upstream pads each bank to the backend alignment: a few slots fewer at most).

Arms (all see the same records; every miss uploads, as with upstream's default --moe-cache-cpu-share 0):
  lru        plain LRU per pool (reference)
  classlru   upstream b13565 moe_cache_lru::plan/victim, ported line by line (CRF half-life 128, 8 classes, victim = max age/2^class among the
             least recently used slot of each class that this plan does not select; hits promoted before misses take slots; misses filled in expert order)
  belady     perfect hindsight (MIN): the resident expert of the pool whose next use is farthest away goes; the current plan's experts never go; no bypass
  forecast   Mode A eviction: the resident expert with the lowest forecast probability of use within the next H uses of its layer goes (ties: older)
  classlru+pf / forecast+pf  the same, plus precision-gated prefetch: after each layer's step, the experts whose forecast probability of being used at
             that layer's next step is >= --gate and that are not resident are uploaded ahead (at most the per-step upload budget), each replacing the
             resident with the lowest forecast within-H probability if that one is lower than the candidate's

Mode A (online, no training data): per layer, features for every expert = recency bins of its age (in that layer's steps), the log of its decayed use
rate (half-life 2048 steps) smoothed by a Zipf prior over its rank, and a decayed co-occurrence score (C[a][b] = how often b followed a within H steps,
decayed; score = sum over the experts of the last H steps, age-weighted, of C[a][b] / row sum). Two online logistic heads (one shared model for all
layers, SGD on labels that arrive H steps later): P(used within the next H steps) for eviction, P(used at the next step) for prefetch. Nothing reads the
future: every label is used only after it happened.

Decode-time ceiling: per token, misses x expert bytes / --upload-gibs (a miss uploads on the critical path) + --rest-ms (the rest of the token). Prefetched
uploads are taken as hidden behind compute when inside the budget (rest-ms x upload rate / expert bytes per token): an upper bound.
"""
import argparse, bisect, collections, heapq, json, math, os, re, struct, sys, time

import numpy as np


# ---------------------------------------------------------------- trace

def load_trace(path):
    """-> list of records: ('d', layer, ids) for a decode step, ('p', layer, None) for a prompt histogram."""
    d = open(path, "rb").read()
    i, out = 0, []
    while i + 4 <= len(d):
        layer, n = struct.unpack_from("<hh", d, i)
        i += 4
        if layer < 0:
            i += 4 * n
            out.append(("p", -1 - layer, None))
        else:
            if i + 2 * n > len(d):
                break
            rec = ("d", layer, struct.unpack_from("<%dh" % n, d, i))
            i += 2 * n
            if out and out[-1] == rec:
                continue        # the plugin writes one record per expert matmul call of a layer (gate_up and down, or gate, up and down): one step
            out.append(rec)
    return out


def token_index(recs, loop=None):
    """token number of each decode record (src/mc_lru_rule.h starts_new_decode_token: layers ascend within a token; a loop model re-enters its loop range
    loop_count - 1 times inside one token). Prompt records start a new token too."""
    ls, le, lc = loop if loop else (-1, -1, 1)
    tok, last, lp, out = -1, 10 ** 9, 0, []
    for kind, layer, _ in recs:
        if kind == "p":
            out.append(-1); last = 10 ** 9; lp = 0
            continue
        new = False
        if layer < last or last == 10 ** 9:
            if last != 10 ** 9 and ls >= 0 and lc > 1 and ls <= layer and last < le:
                lp += 1
                if lp >= lc:
                    new = True; lp = 0
            else:
                new = True; lp = 0
        if new:
            tok += 1
        last = layer
        out.append(tok)
    return out


# ---------------------------------------------------------------- cache layout

def gguf_groups(path):
    """-> {layer: (group key, expert bytes)} from the expert tensors of a GGUF (gguf-py from the llama.cpp tree, or pip gguf)."""
    try:
        import gguf
    except ImportError:
        if not os.environ.get("GGUF_PY"):
            sys.exit("--gguf needs the gguf package: pip install gguf, or GGUF_PY=<llama.cpp tree>/gguf-py")
        sys.path.insert(0, os.environ["GGUF_PY"])
        import gguf
    shards = [path]
    m = re.match(r"(.*-)(\d{5})-of-(\d{5})\.gguf$", path)
    if m:
        shards = [f"{m.group(1)}{k:05d}-of-{m.group(3)}.gguf" for k in range(1, int(m.group(3)) + 1)]
    lay = collections.defaultdict(dict)
    for p in shards:
        for t in gguf.GGUFReader(p).tensors:
            mm = re.match(r"blk\.(\d+)\.(ffn_(?:gate_up|gate|up|down)_exps)\.weight", t.name)
            if mm:
                lay[int(mm.group(1))][mm.group(2)] = (t.tensor_type.name, tuple(int(x) for x in t.shape), int(t.n_bytes), int(t.shape[-1]))
    res = {}
    for l, d in lay.items():
        key = tuple(sorted((k, v[0], v[1]) for k, v in d.items()))
        n_exp = next(iter(d.values()))[3]
        res[l] = (key, sum(v[2] for v in d.values()) / n_exp)
    return res


def pools_from(a, layers, n_expert):
    """-> (layer -> pool id, [slots per pool], [expert bytes per pool])."""
    if a.gguf:
        g = gguf_groups(a.gguf)
        keys = sorted({g[l][0] for l in g}, key=str)
        gid = {k: i for i, k in enumerate(keys)}
        host = [0.0] * len(keys); eb = [0.0] * len(keys); nl = [0] * len(keys)
        for l, (k, b) in g.items():
            host[gid[k]] += b * n_expert; eb[gid[k]] = b; nl[gid[k]] += 1
        total = sum(host); size = a.cache_mib * 2 ** 20
        slots = [min(nl[i] * n_expert, int(size * host[i] / total // eb[i])) for i in range(len(keys))]
        return {l: gid[g[l][0]] for l in g}, slots, eb
    eb = (a.expert_mb or 1.0) * 1e6
    return {l: 0 for l in layers}, [int(a.fraction * len(layers) * n_expert)], [eb]


# ---------------------------------------------------------------- eviction rules

class LRUPool:
    def __init__(s, n):
        s.n, s.d = n, collections.OrderedDict()

    def step(s, il, uniq, ctx):
        hits, fills = 0, []
        for e in uniq:
            k = (il, e)
            if k in s.d:
                s.d.move_to_end(k); hits += 1
        sel = {(il, e) for e in uniq}
        for e in uniq:
            k = (il, e)
            if k in s.d:
                continue
            if len(s.d) >= s.n:
                for v in s.d:
                    if v not in sel:
                        del s.d[v]; break
            s.d[k] = 1; fills.append(k)
        return hits, fills

    def resident(s, k):
        return k in s.d

    def insert(s, k, victim):
        if victim is not None:
            del s.d[victim]
        s.d[k] = 1
        s.d.move_to_end(k, last=False)      # a prefetched expert has not been used: least recently used end


class ClassLRUPool:
    """upstream b13565 moe_cache_lru (src/llama-moe-cache.cpp:54-347), cpu_share 0."""
    n_class, half = 8, 128.0

    def __init__(s, n):
        s.n = n
        s.lists = [collections.OrderedDict() for _ in range(s.n_class)]     # head (first) = least recently used
        for sl in range(n):
            s.lists[0][sl] = None
        s.list_of = [0] * n
        s.key_of = [None] * n
        s.slot = {}                 # key -> slot
        s.crf = collections.defaultdict(float)
        s.last_use = collections.defaultdict(lambda: -1)
        s.clock = collections.defaultdict(int)
        s.mask = None               # numpy residency mask, kept when a forecaster asks for it (prefetch arms)

    def cls(s, k):
        return min(s.n_class - 1, int(math.log2(s.crf[k])))

    def move(s, sl, c):
        f = s.list_of[sl]
        del s.lists[f][sl]
        s.lists[c][sl] = None
        s.list_of[sl] = c

    def use(s, il, k):
        s.crf[k] = s.crf[k] * 2.0 ** (-(s.clock[il] - s.last_use[k]) / s.half) + 1.0
        s.last_use[k] = s.clock[il]

    def victim(s, il, sel):
        best, best_score = None, -1.0
        for c in range(s.n_class):
            cand = None
            for sl in s.lists[c]:
                k = s.key_of[sl]
                if k is None or k not in sel:
                    cand = sl; break
            if cand is None:
                continue
            k = s.key_of[cand]
            if k is None:
                return cand
            score = math.ldexp(float(s.clock[k[0]] - s.last_use[k]), -c)
            if score > best_score:
                best, best_score = cand, score
        assert best is not None, "no MoE cache victim"
        return best

    def step(s, il, uniq, ctx):
        sel = {(il, e) for e in uniq}
        hits, misses, fills = 0, [], []
        for e in uniq:
            k = (il, e)
            s.use(il, k)
            if k in s.slot:
                s.move(s.slot[k], s.cls(k)); hits += 1
            else:
                misses.append(e)
        for e in sorted(misses):
            sl = s.victim(il, sel)
            old = s.key_of[sl]
            if old is not None:
                del s.slot[old]
                if s.mask is not None:
                    s.mask[old] = False
            k = (il, e)
            s.key_of[sl] = k; s.slot[k] = sl
            if s.mask is not None:
                s.mask[k] = True
            s.move(sl, s.cls(k)); fills.append(k)
        s.clock[il] += 1
        return hits, fills

    def resident(s, k):
        return k in s.slot

    def insert(s, k, victim):
        """a prefetch: the victim's slot (or an empty one) takes k at the least recently used end of class 0, CRF untouched (not a use)."""
        if s.mask is not None:
            if victim is not None:
                s.mask[victim] = False
            s.mask[k] = True
        if victim is not None:
            sl = s.slot.pop(victim)
        else:
            sl = next(x for x in s.lists[0] if s.key_of[x] is None)
        s.key_of[sl] = k; s.slot[k] = sl
        f = s.list_of[sl]
        del s.lists[f][sl]
        s.lists[0][sl] = None
        s.lists[0].move_to_end(sl, last=False)
        s.list_of[sl] = 0


class BeladyPool:
    """MIN with forced fills: ctx['next'][(il, e)] = record index of the next use after the current one."""

    def __init__(s, n):
        s.n, s.res, s.nu, s.heap = n, set(), {}, []

    def step(s, il, uniq, ctx):
        hits, fills = 0, []
        sel = {(il, e) for e in uniq}
        for e in uniq:
            k = (il, e)
            if k in s.res:
                hits += 1
            nu = ctx["next"](k)
            s.nu[k] = nu
            if k in s.res:
                heapq.heappush(s.heap, (-nu, k))
        for e in uniq:
            k = (il, e)
            if k in s.res:
                continue
            if len(s.res) >= s.n:
                keep = []
                while True:
                    nu, v = heapq.heappop(s.heap)
                    if v not in s.res or s.nu.get(v) != -nu:
                        continue
                    if v in sel:
                        keep.append((nu, v)); continue
                    s.res.discard(v); break
                for x in keep:
                    heapq.heappush(s.heap, x)
            s.res.add(k); heapq.heappush(s.heap, (-s.nu[k], k)); fills.append(k)
        return hits, fills

    def resident(s, k):
        return k in s.res


class ForecastPool:
    """evict the resident expert with the lowest P(use within H) (Mode A); ties by older last use."""

    def __init__(s, n, fc):
        s.n, s.res, s.fc = n, set(), fc
        s.mask = np.zeros((fc.L, fc.E), dtype=bool)

    def pick(s, sel):
        return lowest_forecast(s.fc, s.mask, sel)

    def _add(s, k):
        s.res.add(k); s.mask[k] = True

    def _drop(s, k):
        s.res.discard(k); s.mask[k] = False

    def step(s, il, uniq, ctx):
        hits, fills = 0, []
        sel = {(il, e) for e in uniq}
        for e in uniq:
            if (il, e) in s.res:
                hits += 1
        for e in sorted(uniq):
            k = (il, e)
            if k in s.res:
                continue
            if len(s.res) >= s.n:
                s._drop(s.pick(sel))
            s._add(k); fills.append(k)
        return hits, fills

    def resident(s, k):
        return k in s.res

    def insert(s, k, victim):
        if victim is not None:
            s._drop(victim)
        s._add(k)


def lowest_forecast(fc, mask, sel):
    """the resident (mask) expert with the lowest P(use within H), ties by the older last use, not in sel."""
    m = mask.copy()
    for k in sel:
        m[k] = False
    score = np.where(m, fc.pH - 1e-12 * (fc.lastu - fc.lastu.min()), np.inf)
    i = int(np.argmin(score))
    if not np.isfinite(score.flat[i]):
        return None
    return (i // fc.E, i % fc.E)


# ---------------------------------------------------------------- Mode A forecaster

class ModeA:
    AGE_EDGES = (1, 2, 3, 5, 9, 17, 33, 65, 129, 513)      # age bins in layer steps (age 1 = used at the last step)

    def __init__(s, n_layer, n_expert, H=24, rate_half=2048.0, lr=0.05, topk=0, sgd_sample=0, prior="zipf"):
        s.L, s.E, s.H, s.topk = n_layer, n_expert, H, topk
        s.sgd_sample, s.prior = sgd_sample, prior            # P1 cost variants: SGD on used + K sampled negatives; "uniform" prior (no rank sort)
        s.rng = np.random.default_rng(1874)
        s.step_no = np.zeros(n_layer, dtype=np.int64)
        s.lastu = np.full((n_layer, n_expert), -10 ** 9, dtype=np.int64)
        s.rate = np.zeros((n_layer, n_expert))
        s.rg = 2.0 ** (-1.0 / rate_half)
        s.C = np.zeros((n_layer, n_expert, n_expert), dtype=np.float32)
        s.cg = 2.0 ** (-1.0 / 512.0)               # co-occurrence half-life of 512 layer steps
        s.hist = [collections.deque(maxlen=H) for _ in range(n_layer)]    # sets of the last H steps
        s.nf = len(s.AGE_EDGES) + 1 + 4
        s.wH = np.zeros(s.nf); s.w1 = np.zeros(s.nf)
        s.lr = lr
        s.pend = [collections.deque() for _ in range(n_layer)]           # (step, X) waiting for labels
        s.pH = np.full((n_layer, n_expert), 0.5)
        s.p1 = np.zeros((n_layer, n_expert))
        s.cal = collections.defaultdict(lambda: [0, 0])                  # prefetch calibration: bucket -> [n, used]
        s.zipf = 1.0 / np.arange(1, n_expert + 1) ** 1.0
        s.zipf *= 1.0 / s.zipf.sum()

    def feats(s, il):
        t = s.step_no[il]
        age = t - s.lastu[il]
        X = np.zeros((s.E, s.nf))
        b = np.searchsorted(np.array(s.AGE_EDGES), age, side="right")    # 0 = age < 1 (cannot), len = older than last edge / never
        X[np.arange(s.E), np.minimum(b, len(s.AGE_EDGES))] = 1.0
        r = s.rate[il]
        tot = r.sum()
        alpha = 32.0
        if s.prior == "uniform":
            lam = (r + alpha / s.E) / (tot + alpha)
        else:
            rank = np.empty(s.E, dtype=np.int64); rank[np.argsort(-r, kind="stable")] = np.arange(s.E)
            lam = (r + alpha * s.zipf[rank]) / (tot + alpha) if tot > 0 else s.zipf[rank]
        o = len(s.AGE_EDGES) + 1
        X[:, o] = np.log(lam + 1e-9) / 10.0
        co = np.zeros(s.E)
        for j, S in enumerate(reversed(s.hist[il]) if s.topk >= 0 else []):
            if not S:
                continue
            rows = s.C[il, list(S)]
            if s.topk > 0 and s.topk < s.E:      # the shippable table: only each expert's top-k successors are kept (F1, review 1)
                cut = np.partition(rows, s.E - s.topk, axis=1)[:, s.E - s.topk][:, None]
                rows = np.where(rows >= cut, rows, 0.0)
            rs = rows.sum(axis=1, keepdims=True) + 1e-6
            co += (rows / rs).sum(axis=0) * (0.9 ** j)
        X[:, o + 1] = co
        X[:, o + 2] = np.log(co + 1e-4) / 10.0
        X[:, o + 3] = 1.0
        return X

    def sample(s, X, y):
        """all rows, or (P1 cost variant) the positive rows + sgd_sample negatives weighted to stand for every negative."""
        if not s.sgd_sample:
            return X, y.astype(float), 1.0
        pos = np.nonzero(y)[0]; neg = np.nonzero(~y)[0]
        k = min(s.sgd_sample, len(neg))
        pick = s.rng.choice(neg, size=k, replace=False) if k else neg[:0]
        idx = np.concatenate([pos, pick])
        w = np.concatenate([np.ones(len(pos)), np.full(k, len(neg) / max(1, k))])
        return X[idx], y[idx].astype(float), w

    @staticmethod
    def sig(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def observe(s, il, uniq):
        """layer il ran one step with experts uniq: update the labels of past steps, the statistics, and the forecasts for the next steps."""
        t = s.step_no[il]
        U = np.zeros(s.E, dtype=bool); U[list(uniq)] = True
        # labels for pending feature rows: within H (steps t-H+1 .. t answered once t - step >= H), next step (step == t - 1)
        pend = s.pend[il]
        for (st, X, used_since) in pend:
            used_since |= U
        while pend and t - pend[0][0] >= s.H - 1:
            st, X, used = pend.popleft()
            Xs, ys, ws = s.sample(X, used)
            gH = Xs.T @ ((s.sig(Xs @ s.wH) - ys) * ws)
            s.wH -= s.lr * gH / s.E
        if pend and pend[-1][0] == t:
            st, X, _ = pend[-1]
            Xs, ys, ws = s.sample(X, U)
            s.w1 -= s.lr * (Xs.T @ ((s.sig(Xs @ s.w1) - ys) * ws)) / s.E
            # calibration of the prefetch head, on the forecast it made for this step
            for p, u in zip(s.p1[il][s.p1[il] >= 0.3], U[s.p1[il] >= 0.3]):
                c = s.cal[int(p * 20)]
                c[0] += 1; c[1] += int(u)
        # statistics
        for S in (s.hist[il] if s.topk >= 0 else []):
            if S:
                s.C[il][np.ix_(list(S), list(uniq))] += 1.0
        if t % 64 == 0:
            s.C[il] *= s.cg ** 64
        s.rate[il] *= s.rg
        s.rate[il][U] += 1.0
        s.lastu[il][U] = t
        s.hist[il].append(set(uniq))
        s.step_no[il] = t + 1
        X = s.feats(il)
        s.pH[il] = s.sig(X @ s.wH)
        s.p1[il] = s.sig(X @ s.w1)
        pend.append((t + 1, X, np.zeros(s.E, dtype=bool)))

    def p_h(s, k):
        return s.pH[k[0], k[1]]

    def last(s, k):
        return s.lastu[k[0], k[1]]


# ---------------------------------------------------------------- replay

def run_arm(arm, recs, toks, part_of, layer_pool, slots, eb, a, n_layer, n_expert, nxt):
    pf = arm.endswith("+pf")
    base = arm[:-3] if pf else arm
    fc = ModeA(n_layer, n_expert, H=a.horizon, topk=a.co_topk, sgd_sample=a.sgd_sample, prior=a.prior) if (base == "forecast" or pf) else None
    pools = []
    for n in slots:
        pools.append({"lru": LRUPool, "classlru": ClassLRUPool, "belady": BeladyPool}[base](n) if base != "forecast" else ForecastPool(n, fc))
    win_n = np.zeros(20); win_u = np.zeros(20)
    step_of, uses, cnt = {}, collections.defaultdict(list), collections.Counter()
    if a.pf_window:
        for j, (kd, l2, ids2) in enumerate(recs):
            if kd == "d":
                step_of[j] = cnt[l2]
                for e in set(ids2):
                    uses[(l2, e)].append(cnt[l2])
                cnt[l2] += 1
    nr_n = np.zeros(20); nr_u = np.zeros(20)      # non-resident experts before each step: forecast bucket -> count, used at this step
    if fc is not None and base == "classlru":
        for q in pools:
            q.mask = np.zeros((n_layer, n_expert), dtype=bool)
    n_tok = max(toks) + 1 if toks else 0
    # warm-up per trace (the bar: "first 10 % of each trace's decode tokens"): token t is scored when it lies past the first --warmup share of its own part
    span = {}
    for t_, pt in zip(toks, part_of):
        if t_ >= 0:
            lo_, hi_ = span.get(pt, (t_, t_))
            span[pt] = (min(lo_, t_), max(hi_, t_))
    scored_tok = set()
    for lo_, hi_ in span.values():
        scored_tok.update(range(lo_ + int((hi_ - lo_ + 1) * a.warmup), hi_ + 1))
    warm = 0
    per_part = collections.defaultdict(lambda: [0, 0, 0])      # part -> [picks, hits, tokens]
    picks = hits = 0
    pf_issued = pf_used_next = pf_used_ever = pf_budget_cut = 0
    prefetched = {}                                            # key -> record index of the layer's next step (strict) , used flag
    budget_tok = a.rest_ms * 1e-3 * a.upload_gibs * 2 ** 30
    cur_tok, budget_left = -1, 0.0
    miss_tok = collections.Counter()
    tok_part = {}
    last_rec_of_layer = {}
    for i, (kind, il, ids) in enumerate(recs):
        if kind != "d" or il not in layer_pool:
            continue
        t = toks[i]
        if t != cur_tok:
            cur_tok, budget_left = t, budget_tok
        uniq = list(dict.fromkeys(ids))
        p = pools[layer_pool[il]]
        if pf:
            for e in uniq:
                k = (il, e)
                if k in prefetched:
                    pf_used_ever += 1
                    if prefetched[k] == "next":
                        pf_used_next += 1
                    del prefetched[k]
            for k in [k for k, v in prefetched.items() if k[0] == il and v == "next"]:
                prefetched[k] = "later"
        if fc is not None and t in scored_tok:
            nr = ~p.mask[il]
            P = fc.p1[il][nr]
            Uu = np.zeros(n_expert, dtype=bool); Uu[uniq] = True
            bk = np.minimum((P * 20).astype(int), 19)
            nr_n += np.bincount(bk, minlength=20)
            nr_u += np.bincount(bk, weights=Uu[nr].astype(float), minlength=20)
            if a.pf_window:
                lo, hi = a.pf_window
                st = step_of[i]
                es = np.nonzero(nr & (fc.pH[il] >= 0.3))[0]
                for e in es:
                    us = uses.get((il, int(e)))
                    j = bisect.bisect_left(us, st + lo) if us else 0
                    ok = bool(us) and j < len(us) and us[j] <= st + hi
                    b2 = min(int(fc.pH[il][e] * 20), 19)
                    win_n[b2] += 1; win_u[b2] += ok
        h, fills = p.step(il, uniq, {"next": lambda k, i=i: nxt[i].get(k[1], 10 ** 12)})
        for k in fills:
            prefetched.pop(k, None)
        if t in scored_tok:
            picks += len(uniq); hits += h
            pp = per_part[part_of[i]]; pp[0] += len(uniq); pp[1] += h
            miss_tok[t] += len(uniq) - h
            tok_part[t] = part_of[i]
        if fc is not None:
            fc.observe(il, uniq)
        if pf:
            cand = np.nonzero(fc.p1[il] >= a.gate)[0]
            cand = sorted((e for e in cand if not p.resident((il, int(e)))), key=lambda e: -fc.p1[il][e])
            for e in cand:
                k = (il, int(e))
                cost = eb[layer_pool[il]]
                if budget_left < cost:
                    pf_budget_cut += 1; continue
                if base == "forecast":
                    v = p.pick(set()) if len(p.res) >= p.n else None
                else:
                    v = None
                    if len(p.slot) >= p.n:
                        v = lowest_forecast(fc, p.mask, set())
                if v is not None and fc.p_h(v) >= fc.p1[il][e]:
                    continue
                p.insert(k, v)
                prefetched.pop(v, None)
                prefetched[k] = "next"
                budget_left -= cost
                if t in scored_tok:
                    pf_issued += 1
    for t in scored_tok:
        if t in tok_part:
            per_part[tok_part[t]][2] += 1
    scored = max(1, len(scored_tok))
    eb_avg = sum(eb[layer_pool[l]] for l in layer_pool) / len(layer_pool)
    miss_per_tok = (picks - hits) / scored
    t_tok = a.rest_ms + miss_per_tok * eb_avg / (a.upload_gibs * 2 ** 30) * 1e3
    res = {"arm": arm, "tokens": scored, "picks": picks, "hits": hits, "hit_pct": 100.0 * hits / max(1, picks),
           "miss_per_token": miss_per_tok, "ms_per_token_model": t_tok,
           "parts": {k: {"hit_pct": 100.0 * v[1] / max(1, v[0]), "tokens": v[2]} for k, v in sorted(per_part.items())}}
    if pf:
        res.update({"pf_issued": pf_issued, "pf_precision_next": pf_used_next / max(1, pf_issued),
                    "pf_precision_before_evict": pf_used_ever / max(1, pf_issued), "pf_budget_cut": pf_budget_cut})
    if fc is not None:
        tot_miss = picks - hits
        curve = {}
        for tau in (0.3, 0.4, 0.5, 0.65, 0.8):
            b0 = int(round(tau * 20))
            n, u = nr_n[b0:].sum(), nr_u[b0:].sum()
            curve[f"{tau:.2f}"] = {"per_token": round(n / scored, 2), "precision": round(u / n, 3) if n else None,
                                   "recall_of_misses": round(u / max(1, nr_u.sum()), 3)}
        res["nonresident_forecast_curve"] = curve
        if a.pf_window:
            res["nonresident_window_curve"] = {f"{tau:.2f}": {"per_token": round(win_n[int(round(tau * 20)):].sum() / scored, 2),
                                                             "precision": round(win_u[int(round(tau * 20)):].sum() / max(1, win_n[int(round(tau * 20)):].sum()), 3)}
                                               for tau in (0.3, 0.5, 0.65, 0.8)}
        cal = {f"{b / 20:.2f}": [n, round(u / n, 3)] for b, (n, u) in sorted(fc.cal.items()) if n}
        res["p_next_calibration"] = cal
    return res


def next_use_table(recs):
    """nxt[i][e] = index of the next decode record of the same layer that picks e (for Belady)."""
    nxt = [None] * len(recs)
    later = collections.defaultdict(dict)      # layer -> {e: next index}
    for i in range(len(recs) - 1, -1, -1):
        kind, il, ids = recs[i]
        if kind != "d":
            nxt[i] = {}
            continue
        d = later[il]
        nxt[i] = {e: d.get(e, 10 ** 12) for e in ids}
        for e in ids:
            d[e] = i
    return nxt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--gguf"); ap.add_argument("--cache-mib", type=float); ap.add_argument("--fraction", type=float)
    ap.add_argument("--expert-mb", type=float, help="expert size in MB with --fraction (for the time model)")
    ap.add_argument("--loop", help="START,END,COUNT of a loop model's repeated layers (Inkling 2: 6,18,3)")
    ap.add_argument("--warmup", type=float, default=0.1); ap.add_argument("--horizon", type=int, default=24); ap.add_argument("--gate", type=float, default=0.65)
    ap.add_argument("--upload-gibs", type=float, default=8.0); ap.add_argument("--rest-ms", type=float, default=16.25)
    ap.add_argument("--arms", default="lru,classlru,belady,forecast,classlru+pf,forecast+pf")
    ap.add_argument("--max-tokens", type=int, default=0, help="replay only the first N tokens of each trace (0 = all)")
    ap.add_argument("--pf-window", type=lambda x: tuple(int(v) for v in x.split(",")), help="LO,HI: precision of P(use within H) over non-resident experts for a use LO..HI layer steps ahead (a read issued that early)")
    ap.add_argument("--co-topk", type=int, default=0, help="keep only each expert's top-K successors in the co-occurrence score (0 = full table, -1 = no co-occurrence term at all)")
    ap.add_argument("--sgd-sample", type=int, default=0, help="SGD on the used experts + K sampled negatives (0 = every expert)")
    ap.add_argument("--prior", choices=("zipf", "uniform"), default="zipf", help="rate prior: Zipf over the rank (sorts every step) or uniform")
    ap.add_argument("--json")
    a = ap.parse_args()
    if not a.gguf and a.fraction is None:
        ap.error("--gguf with --cache-mib, or --fraction")
    loop = tuple(int(x) for x in a.loop.split(",")) if a.loop else None
    recs, part_of = [], []
    for ti, p in enumerate(a.traces):
        r = load_trace(p)
        if a.max_tokens:
            tk = token_index(r, loop)
            r = [x for x, t in zip(r, tk) if t < a.max_tokens]
        recs += r; part_of += [os.path.basename(p)] * len(r)
    toks = token_index(recs, loop)
    layers = sorted({il for k, il, _ in recs if k == "d"})
    n_expert = max(max(ids) for k, _, ids in recs if k == "d") + 1
    n_layer = max(layers) + 1
    layer_pool, slots, eb = pools_from(a, layers, n_expert) if a.gguf else pools_from(a, layers, n_expert)
    if a.gguf:
        n_expert = max(n_expert, 1)
    layer_pool = {l: g for l, g in layer_pool.items() if l in layers}
    nxt = next_use_table(recs)
    head = {"traces": a.traces, "decode_records": sum(1 for k, *_ in recs if k == "d"), "tokens": max(toks) + 1, "layers": len(layers), "n_expert": n_expert,
            "pools_slots": slots, "pool_expert_mb": [round(x / 1e6, 3) for x in eb],
            "cached_fraction": sum(slots) / (len(layers) * n_expert), "gguf": a.gguf, "cache_mib": a.cache_mib, "fraction": a.fraction,
            "loop": loop, "warmup": a.warmup, "horizon": a.horizon, "gate": a.gate, "upload_gibs": a.upload_gibs, "rest_ms": a.rest_ms}
    print(json.dumps(head), flush=True)
    out = {"setup": head, "arms": []}
    for arm in a.arms.split(","):
        t0 = time.time()
        r = run_arm(arm, recs, toks, part_of, layer_pool, slots, eb, a, n_layer, n_expert, nxt)
        r["replay_s"] = round(time.time() - t0, 1)
        out["arms"].append(r)
        print(json.dumps(r), flush=True)
    by = {r["arm"]: r for r in out["arms"]}
    if "classlru" in by and "belady" in by:
        c, b = by["classlru"]["hit_pct"], by["belady"]["hit_pct"]
        s = {"gap_points": b - c}
        for arm in ("forecast", "classlru+pf", "forecast+pf"):
            if arm in by:
                s[arm + "_gap_closed_pct"] = 100.0 * (by[arm]["hit_pct"] - c) / (b - c) if b > c else None
                s[arm + "_decode_ceiling_pct"] = 100.0 * (by["classlru"]["ms_per_token_model"] - by[arm]["ms_per_token_model"]) / by["classlru"]["ms_per_token_model"]
        s["belady_decode_ceiling_pct"] = 100.0 * (by["classlru"]["ms_per_token_model"] - by["belady"]["ms_per_token_model"]) / by["classlru"]["ms_per_token_model"]
        out["summary"] = s
        print(json.dumps(s), flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
