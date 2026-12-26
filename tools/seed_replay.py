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


class Reqs(list):
    """the requests of one trace, with what the loader had to skip (warnings)"""
    warnings = ()


VERIFY_MAX_TOKENS = 16      # a batch of at most this many tokens after decode started is a speculative verify batch, not a new prompt (F4)


def load(path):
    """-> Reqs: list of requests {"prompt": Counter((layer, e) -> count), "ptok": prompt picks, "dec": [ {layer: ids} per token ]}.
    A cut last record (a killed server) is dropped with a warning (F5). A short prompt-type group after decode started (at most VERIFY_MAX_TOKENS
    tokens: a speculative verify batch, as with MTP or n-gram drafting) is skipped with a warning: it is neither a new request nor prompt routing (F4).
    Record with drafting off to have none."""
    b = open(path, "rb").read()
    reqs, cur_req, tok, last = Reqs(), None, {}, -1
    warns = []
    k_seen = 0                  # experts per token, from the decode records seen so far
    group = None                # None, "prompt" or "verify": the kind of the run of prompt-type records being read
    n_verify = 0
    i = 0
    def new_req():
        r = {"prompt": collections.Counter(), "ptok": 0, "dec": []}
        reqs.append(r)
        return r
    while i + 4 <= len(b):
        layer, n = struct.unpack_from("<hh", b, i)
        if layer < 0:
            if n < 0 or i + 4 + 4 * n > len(b):
                warns.append(f"cut prompt record at byte {i} (of {len(b)}): dropped, the trace ends there")
                break
            pairs = struct.unpack_from("<%dh" % (2 * n), b, i + 4); i += 4 + 4 * n
            if group is None:
                picks = sum(pairs[1::2])
                started = cur_req is not None and (cur_req["dec"] or tok)
                group = "verify" if started and k_seen and picks / k_seen <= VERIFY_MAX_TOKENS else "prompt"
                if group == "verify":
                    n_verify += 1
                else:
                    if cur_req is None or cur_req["dec"] or tok:
                        if tok and cur_req is not None:
                            cur_req["dec"].append(tok)
                        tok = {}; last = -1
                        cur_req = new_req()
            if group == "verify":
                continue
            L = -1 - layer
            assert cur_req is not None
            for e, c in zip(pairs[0::2], pairs[1::2]):
                cur_req["prompt"][(L, e)] += c; cur_req["ptok"] += c
        else:
            if n < 0 or i + 4 + 2 * n > len(b):
                warns.append(f"cut decode record at byte {i} (of {len(b)}): dropped, the trace ends there")
                break
            ids = struct.unpack_from("<%dh" % n, b, i + 4); i += 4 + 2 * n
            group = None
            k_seen = max(k_seen, n)
            if cur_req is None:
                cur_req = new_req()
            if layer <= last and tok:
                assert cur_req is not None
                cur_req["dec"].append(tok); tok = {}
            tok[layer] = ids; last = layer
    else:
        if i != len(b):
            warns.append(f"{len(b) - i} trailing bytes dropped")
    if tok and cur_req is not None:
        cur_req["dec"].append(tok)
    if n_verify:
        warns.append(f"{n_verify} short batches after decode started skipped as speculative verify batches (<= {VERIFY_MAX_TOKENS} tokens); record with drafting off")
    reqs.warnings = tuple(warns)
    return reqs


def load_usage(path):
    """-> (Counter((layer, e) -> count), experts per layer)"""
    b = open(path, "rb").read(); nl, ne = struct.unpack_from("<ii", b, 4); c = struct.unpack_from("<%df" % (nl * ne), b, 12)
    return collections.Counter({(l, e): c[l * ne + e] for l in range(nl) for e in range(ne) if c[l * ne + e] > 0}), ne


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


def top(score, B, fill):
    """the B best-scored slots; an arm that scores fewer than B slots is padded from `fill` (the profile order, then slot order) so that
    every arm is compared at the same bank size (F3). -> (bank, number of padded slots)"""
    bank = [k for k, v in sorted(score.items(), key=lambda kv: (-kv[1], kv[0])) if v > 0][:B]
    have = set(bank); pad = 0
    for k in fill:
        if len(bank) >= B:
            break
        if k not in have:
            bank.append(k); have.add(k); pad += 1
    return have, pad


def hits(bank, dec, W):
    h = n = 0
    for t in dec[:W] if W else dec:
        for l, ids in t.items():
            for e in ids:
                if e >= 0:
                    n += 1; h += (l, e) in bank
    return h, n


def replay(convs, profiles, fracs, windows, halflife, n_exp=None):
    """convs: list of request lists (one per file); profiles: per conv a function (request index) -> profile Counter or None (no profile).
    n_exp: experts per layer (from the usage file); None = from the ids seen (a lower bound, labelled).
    -> {frac: {"bank_slots", "experts", "padded": {policy: slots}, "policies": {policy: {window: [hits, picks]}}}}"""
    n_slots = len({k for reqs in convs for r in reqs for k in r["prompt"]} | set(dec_counts([r for reqs in convs for r in reqs])))
    layers = {l for reqs in convs for r in reqs for t in r["dec"] for l in t} | {l for reqs in convs for r in reqs for (l, _) in r["prompt"]}
    if n_exp is None:
        n_exp = 1 + max([e for reqs in convs for r in reqs for t in r["dec"] for ids in t.values() for e in ids] +
                        [e for reqs in convs for r in reqs for (_, e) in r["prompt"]] + [0])
    total = len(layers) * n_exp
    pols = ["profile", "prompt", "prompt1", "blend", "session", "oracle"]
    out = {}
    lam = math.log(2) / halflife if halflife > 0 else 0.0
    for frac in fracs:
        B = int(frac * total)
        res = {p: {w: [0, 0] for w in windows + [0]} for p in pols}
        padded = {p: 0 for p in pols}
        for ci, reqs in enumerate(convs):
            conv_prompt = collections.Counter()
            sess = collections.defaultdict(float)
            for qi, r in enumerate(reqs):
                conv_prompt.update(r["prompt"])
                # session counts: decay the old ones by this request's prompt tokens, then add this prompt. The token count is an approximation
                # (F6): prompt picks / (experts per token x traced layers); prompt and decode tokens then count alike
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
                pc = profiles[ci](qi)
                prof = shares(collections.Counter({k: v for k, v in (pc or {}).items() if k[0] in layers}))   # only the traced layers: the bank serves those
                ps = shares(conv_prompt)
                blend = collections.defaultdict(float)
                for key, v in prof.items():
                    blend[key] += 0.3 * v
                for key, v in ps.items():
                    blend[key] += 0.7 * v
                fill = [k for k, _ in sorted(prof.items(), key=lambda kv: (-kv[1], kv[0]))] + [(l, e) for l in sorted(layers) for e in range(n_exp)]
                banks = {}
                for p, sc in (("profile", prof), ("prompt", ps), ("prompt1", shares(r["prompt"])), ("blend", blend), ("session", sess), ("oracle", dec_counts([r]))):
                    banks[p], pad = top(sc, B, fill)
                    if not (p == "profile" and pc is None):
                        padded[p] += pad
                for p in pols:
                    if p == "profile" and pc is None:
                        continue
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
        out[frac] = {"bank_slots": B, "experts": total, "seen_slots": n_slots, "padded": padded, "policies": res}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+"); ap.add_argument("--usage")
    ap.add_argument("--fracs", default="0.073,0.125"); ap.add_argument("--windows", default="256,1024,4096")
    ap.add_argument("--halflife", type=float, default=4096.0); ap.add_argument("--json")
    a = ap.parse_args()
    convs = [load(p) for p in a.traces]
    for p, reqs in zip(a.traces, convs):
        for w in reqs.warnings:
            print(f"WARNING {p}: {w}")
        n_prompt = sum(1 for r in reqs if r["prompt"])
        print(f"{p}: {len(reqs)} requests ({n_prompt} with prompt records), {sum(len(r['dec']) for r in reqs)} decode tokens")
        if not n_prompt:
            print("  no prompt records: record with MOE_CACHE_TRACE_PROMPT=1; prompt, prompt1 and blend then equal an empty bank")
    fracs = [float(x) for x in a.fracs.split(",")]
    windows = [int(x) for x in a.windows.split(",") if x]
    n_exp = None
    if a.usage:
        u, n_exp = load_usage(a.usage); profiles = [lambda qi, u=u: u] * len(convs)
        src = f"usage profile {a.usage} (causal: the profile the plugin starts with; the headline comparison)"
    elif len(convs) > 1:
        loo = [dec_counts([r for j, c in enumerate(convs) if j != i for r in c]) for i in range(len(convs))]
        profiles = [lambda qi, c=c: c for c in loo]; src = "ACAUSAL: decode counts of the other files (leave-one-out); give --usage for the headline"
    else:
        reqs0 = convs[0]
        if sum(1 for r in reqs0 if r["dec"]) < 2:
            profiles = [lambda qi: None]; src = "none: one request and no --usage, so there is no profile to compare with (the profile row is blank)"
        else:
            profiles = [lambda qi: dec_counts([r for j, r in enumerate(reqs0) if j != qi])]
            src = "ACAUSAL: decode counts of the other requests of this conversation, later ones included (leave-one-out); give --usage for the headline"
    res = replay(convs, profiles, fracs, windows, a.halflife, n_exp)
    print(f"profile: {src}; session half-life {a.halflife:g} tokens")
    for frac, d in res.items():
        print(f"\nbank = {frac * 100:.1f} % of {d['experts']} experts{'' if n_exp else ' (expert count from the ids seen: a lower bound)'} = {d['bank_slots']} slots per arm")
        print(f"{'policy':<9}" + "".join(f"{('first ' + str(w)) if w else 'all':>13}" for w in windows + [0]))
        for p, ws in d["policies"].items():
            pad = d["padded"][p]
            print(f"{p:<9}" + "".join(f"{(100.0 * h / n if n else float('nan')):>12.1f}%" for (h, n) in ws.values()) + (f"   ({pad} slots padded from the profile)" if pad else ""))
    if a.json:
        json.dump({str(f): d for f, d in res.items()}, open(a.json, "w", encoding="utf-8"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
