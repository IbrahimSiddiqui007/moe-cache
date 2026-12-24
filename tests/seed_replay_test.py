#!/usr/bin/env python3
"""PREFILL-940: tools/seed_replay.py on synthetic traces (no model), and the recorder's prompt record in src/mc_compute.inl (source level).
   python3 tests/seed_replay_test.py"""
import os, re, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import seed_replay as sr

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def prompt_rec(layer, hist):
    b = struct.pack("<hh", -1 - layer, len(hist))
    for e, c in hist:
        b += struct.pack("<hh", e, c)
    return b


def dec_rec(layer, ids):
    return struct.pack("<hh", layer, len(ids)) + struct.pack("<%dh" % len(ids), *ids)


def conv(reqs):
    """reqs: list of (prompt {layer: [(e, c)]}, decode tokens [{layer: ids}])"""
    b = b""
    for prompt, dec in reqs:
        for L in sorted(prompt):
            b += prompt_rec(L, prompt[L])
        for t in dec:
            for L in sorted(t):
                b += dec_rec(L, t[L])
    return b


tmp = tempfile.mkdtemp(prefix="seedreplay-")
# 2 layers x 32 experts = 64 slots; frac 0.125 -> 8 slots. Request 1 routes to experts 0..3 in both layers, request 2 to 8..11.
pad = {0: [(31, 1)], 1: [(31, 1)]}          # one pick of expert 31 so that every run sees 32 experts per layer
r1p = {L: [(e, 50) for e in range(4)] + pad[L] for L in (0, 1)}
r2p = {L: [(e, 500) for e in range(8, 12)] for L in (0, 1)}
r1d = [{0: [0, 1, 2, 3], 1: [0, 1, 2, 3]} for _ in range(300)]
r2d = [{0: [8, 9, 10, 11], 1: [8, 9, 10, 11]} for _ in range(300)]
p = os.path.join(tmp, "c.bin")
open(p, "wb").write(conv([(r1p, r1d), (r2p, r2d)]))
reqs = sr.load(p)
check(len(reqs) == 2 and len(reqs[0]["dec"]) == 300 and len(reqs[1]["dec"]) == 300, "two requests of 300 decode tokens are found")
check(reqs[1]["prompt"][(0, 8)] == 500 and reqs[0]["prompt"][(1, 31)] == 1, "prompt histograms are summed per (layer, expert)")
profiles = [lambda qi: sr.dec_counts([r for j, r in enumerate(reqs) if j != qi])]
res = sr.replay([reqs], profiles, [0.125], [256], 4096.0)[0.125]
pol = {k: {w: 100.0 * h / n for w, (h, n) in v.items()} for k, v in res["policies"].items()}
check(res["bank_slots"] == 8, f"bank = 12.5 % of 2 x 32 = 8 slots (got {res['bank_slots']})")
check(pol["prompt1"][0] == 100.0 and pol["oracle"][0] == 100.0, f"this request's prompt seeds the bank it decodes from: prompt1 {pol['prompt1'][0]:.0f} %, oracle {pol['oracle'][0]:.0f} %")
check(pol["profile"][0] == 0.0, f"the other request's profile holds none of these experts: profile {pol['profile'][0]:.0f} %")
check(pol["prompt"][0] == 100.0, f"the conversation's prompt so far (request 2's larger counts win): prompt {pol['prompt'][0]:.0f} %")
check(50.0 <= pol["blend"][0] <= 100.0, f"blend 0.3 profile + 0.7 prompt sits between them: {pol['blend'][0]:.0f} %")
check(pol["prompt"][256] == 100.0, "the first-256 window is counted")

# decode-only (old) trace: parses, no prompt records
p2 = os.path.join(tmp, "old.bin")
open(p2, "wb").write(conv([({}, r1d)]))
old = sr.load(p2)
check(len(old) == 1 and not old[0]["prompt"] and len(old[0]["dec"]) == 300, "a decode-only trace reads as one request without prompt records")

# broken files are refused, not read short
p3 = os.path.join(tmp, "cut.bin")
open(p3, "wb").write(open(p, "rb").read()[:-3])
try:
    sr.load(p3); check(False, "a cut trace is refused")
except ValueError:
    check(True, "a cut trace is refused")

# the command line runs end to end
out = subprocess.run([sys.executable, os.path.join(HERE, "tools", "seed_replay.py"), p, "--fracs", "0.125", "--windows", "256"], capture_output=True, text=True)
check(out.returncode == 0 and "prompt1" in out.stdout and "100.0%" in out.stdout, "seed_replay.py prints the policy table")

# recorder (source level): the prompt record is written only with the switch, for batches of 2+ tokens, layer as -1 - layer; the decode record is unchanged
src = re.sub(r"//[^\n]*", "", open(os.path.join(HERE, "src", "mc_compute.inl"), encoding="utf-8").read())
check("if (s.trace_f && s.trace_prompt && n_tok > 1)" in src, "prompt records only with MOE_CACHE_TRACE_PROMPT and a batch of 2+ tokens")
check("(int16_t) (-1 - s.tensors[tidx[0]]->layer)" in src, "the prompt record's layer is -1 - layer")
check("if (s.trace_f && n_tok == 1) {" in src and "int16_t hdr[2] = { (int16_t) s.tensors[tidx[0]]->layer, (int16_t) n_used };" in src, "the decode record is unchanged")
state = open(os.path.join(HERE, "src", "mc_state.inl"), encoding="utf-8").read()
check('trace_prompt = trace_f != nullptr && mcenv::env_on("MOE_CACHE_TRACE_PROMPT")' in state, "MOE_CACHE_TRACE_PROMPT is read only when the trace file opened")

for f in os.listdir(tmp):
    os.remove(os.path.join(tmp, f))
os.rmdir(tmp)
print("seed_replay_test: " + ("PASS (0 failed)" if not fails else f"FAIL ({len(fails)} failed)"))
sys.exit(1 if fails else 0)
