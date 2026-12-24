#!/usr/bin/env python3
"""PREFILL-940 / CACHE-1099 replay: seed the hot bank from the conversation's own prompt routing instead of the global usage profile.
usage: seed_replay.py TRACE.bin [TRACE2.bin ...] [--usage PROFILE.usage] [--fracs 0.073,0.125] [--windows 256,1024,4096] [--halflife 4096] [--json OUT]

TRACE: a MOE_CACHE_TRACE_IDS recording made with MOE_CACHE_TRACE_PROMPT=1. Records (all int16, little endian):
  decode step  layer >= 0, n, then n expert ids              (one record per MoE layer per decoded token, layers ascend within a token)
  prompt batch -1 - layer, m, then m pairs (expert, count)   (one record per MoE layer per prompt batch: the batch's histogram)
A request starts at the first prompt record after a decode record (or at the start of the file). One file = one conversation.

Bank: B (layer, expert) slots, chosen once at the start of each request by global top score, as the plugin chooses its bank from the profile.
Policies:
  profile   the global usage profile restricted to the traced layers (--usage; without it: the decode counts of the OTHER files, leave-one-out; with one file: of the other requests)
  prompt    this conversation's prompt histograms so far (every prompt batch up to this request's decode, earlier turns included)
  prompt1   this request's prompt batches only
  blend     0.3 x profile share + 0.7 x prompt share (the PREFILL-940 kill check's blend)
  session   CACHE-1099: prompt and decode picks of this conversation so far, decayed with --halflife tokens (decode tokens and prompt tokens count alike)
  oracle    this request's own decode picks (upper bound for any bank chosen at request start)
Hit = share of the request's decode picks that the bank holds, over the first W decode tokens of each request (each --windows value) and over all;
requests are pooled by pick count. Placement only (exact): no answer changes, the replay says nothing about speed."""
import argparse, collections, json, math, struct, sys


def load(path):
    """-> list of requests: {"prompt": Counter((layer, e) -> count), "ptok": prompt picks, "dec": [ {layer: ids} per token ]}"""
    b = open(path, "rb").read()
    reqs, cur_req, tok, last = [], None, {}, -1
    i = 0
    def new_req():
        r = {"prompt": collections.Counter(), "ptok": 0, "dec": []}
        reqs.append(r)
        return r
    while i + 4 <= len(b):
        layer, n = struct.unpack_from("<hh", b, i); i += 4
        if layer < 0:
            if n < 0 or i + 4 * n > len(b):
                raise ValueError(f"{path}: broken prompt record at byte {i - 4}")
            pairs = struct.unpack_from("<%dh" % (2 * n), b, i); i += 4 * n
            if cur_req is None or cur_req["dec"] or tok:
                if tok and cur_req is not None:
                    cur_req["dec"].append(tok)
                tok = {}; last = -1
                cur_req = new_req()
            L = -1 - layer
            assert cur_req is not None
            for e, c in zip(pairs[0::2], pairs[1::2]):
                cur_req["prompt"][(L, e)] += c; cur_req["ptok"] += c
        else:
            if n < 0 or i + 2 * n > len(b):
                raise ValueError(f"{path}: broken decode record at byte {i - 4}")
            ids = struct.unpack_from("<%dh" % n, b, i); i += 2 * n
            if cur_req is None:
                cur_req = new_req()
            if layer <= last and tok:
                assert cur_req is not None
                cur_req["dec"].append(tok); tok = {}
            tok[layer] = ids; last = layer
    if tok and cur_req is not None:
        cur_req["dec"].append(tok)
    if i != len(b):
        raise ValueError(f"{path}: {len(b) - i} trailing bytes")
    return reqs


def load_usage(path):
    b = open(path, "rb").read(); nl, ne = struct.unpack_from("<ii", b, 4); c = struct.unpack_from("<%df" % (nl * ne), b, 12)
    return collections.Counter({(l, e): c[l * ne + e] for l in range(nl) for e in range(ne) if c[l * ne + e] > 0})


def dec_counts(reqs):
    c = collections.Counter()
    for r in reqs:
        for t in r["dec"]:
            for l, ids in t.items():
                for e in ids:
                    if e >= 0:
                        c[(l, e)] += 1
    return c


def shares(c):
    s = sum(c.values())
    return {k: v / s for k, v in c.items()} if s else {}


def top(score, B):
    return {k for k, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:B]}


def hits(bank, dec, W):
    h = n = 0
    for t in dec[:W] if W else dec:
        for l, ids in t.items():
            for e in ids:
                if e >= 0:
                    n += 1; h += (l, e) in bank
    return h, n


def replay(convs, profiles, fracs, windows, halflife):
    """convs: list of request lists (one per file); profiles: per conv a function (request index) -> profile Counter.
    -> {frac: {policy: {window: [hits, picks]}}}"""
    n_slots = len({k for reqs in convs for r in reqs for k in r["prompt"]} | set(dec_counts([r for reqs in convs for r in reqs])))
    layers = {l for reqs in convs for r in reqs for t in r["dec"] for l in t} | {l for reqs in convs for r in reqs for (l, _) in r["prompt"]}
    n_exp = 1 + max([e for reqs in convs for r in reqs for t in r["dec"] for ids in t.values() for e in ids] +
                    [e for reqs in convs for r in reqs for (_, e) in r["prompt"]] + [0])
    total = len(layers) * n_exp
    pols = ["profile", "prompt", "prompt1", "blend", "session", "oracle"]
    out = {}
    lam = math.log(2) / halflife if halflife > 0 else 0.0
    for frac in fracs:
        B = int(frac * total)
        res = {p: {w: [0, 0] for w in windows + [0]} for p in pols}
        for ci, reqs in enumerate(convs):
            conv_prompt = collections.Counter()
            sess = collections.defaultdict(float)
            for qi, r in enumerate(reqs):
                conv_prompt.update(r["prompt"])
                # session counts: decay the old ones by the prompt tokens of this request (picks / experts per token), then add this prompt
                k = max(1, max((len(ids) for t in r["dec"] for ids in t.values()), default=1))
                n_layers = max(1, len(layers))
                ptoks = r["ptok"] / (k * n_layers)
                f = math.exp(-lam * ptoks)
                for key in list(sess):
                    sess[key] *= f
                for key, v in r["prompt"].items():
                    sess[key] += v
                if not r["dec"]:
                    continue
                prof = shares(collections.Counter({k: v for k, v in profiles[ci](qi).items() if k[0] in layers}))   # only the traced layers: the bank serves those
                ps = shares(conv_prompt)
                blend = collections.defaultdict(float)
                for key, v in prof.items():
                    blend[key] += 0.3 * v
                for key, v in ps.items():
                    blend[key] += 0.7 * v
                banks = {"profile": top(prof, B), "prompt": top(ps, B), "prompt1": top(shares(r["prompt"]), B), "blend": top(blend, B),
                         "session": top(sess, B), "oracle": top(dec_counts([r]), B)}
                for p in pols:
                    for w in windows + [0]:
                        h, n = hits(banks[p], r["dec"], w)
                        res[p][w][0] += h; res[p][w][1] += n
                # this request's decode then joins the session counts, token by token with decay
                fd = math.exp(-lam)
                for t in r["dec"]:
                    if lam:
                        for key in list(sess):
                            sess[key] *= fd
                    for l, ids in t.items():
                        for e in ids:
                            if e >= 0:
                                sess[(l, e)] += 1
        out[frac] = {"bank_slots": B, "experts": total, "seen_slots": n_slots, "policies": res}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+"); ap.add_argument("--usage")
    ap.add_argument("--fracs", default="0.073,0.125"); ap.add_argument("--windows", default="256,1024,4096")
    ap.add_argument("--halflife", type=float, default=4096.0); ap.add_argument("--json")
    a = ap.parse_args()
    convs = [load(p) for p in a.traces]
    for p, reqs in zip(a.traces, convs):
        n_prompt = sum(1 for r in reqs if r["prompt"])
        print(f"{p}: {len(reqs)} requests ({n_prompt} with prompt records), {sum(len(r['dec']) for r in reqs)} decode tokens")
        if not n_prompt:
            print("  no prompt records: record with MOE_CACHE_TRACE_PROMPT=1; prompt, prompt1 and blend then equal an empty bank")
    fracs = [float(x) for x in a.fracs.split(",")]
    windows = [int(x) for x in a.windows.split(",") if x]
    if a.usage:
        u = load_usage(a.usage); profiles = [lambda qi, u=u: u] * len(convs); src = f"usage profile {a.usage}"
    elif len(convs) > 1:
        loo = [dec_counts([r for j, c in enumerate(convs) if j != i for r in c]) for i in range(len(convs))]
        profiles = [lambda qi, c=c: c for c in loo]; src = "decode counts of the other files (leave-one-out)"
    else:
        reqs0 = convs[0]
        profiles = [lambda qi: dec_counts([r for j, r in enumerate(reqs0) if j != qi])]; src = "decode counts of the other requests (leave-one-out, one file)"
    res = replay(convs, profiles, fracs, windows, a.halflife)
    print(f"profile: {src}; session half-life {a.halflife:g} tokens")
    for frac, d in res.items():
        print(f"\nbank = {frac * 100:.1f} % of {d['experts']} experts = {d['bank_slots']} slots")
        print(f"{'policy':<9}" + "".join(f"{('first ' + str(w)) if w else 'all':>13}" for w in windows + [0]))
        for p, ws in d["policies"].items():
            print(f"{p:<9}" + "".join(f"{(100.0 * h / n if n else float('nan')):>12.1f}%" for (h, n) in ws.values()))
    if a.json:
        json.dump({str(f): d for f, d in res.items()}, open(a.json, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
