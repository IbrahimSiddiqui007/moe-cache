#!/usr/bin/env python3
"""ENGINE-1316 laptop quality test for MOE_CACHE_DEFER (expert deferral): KL and top-1 against OUR DEFAULT, not against stock.
Arms and the bar are fixed in handover/sessions/engine-deferral-1/files/arms_and_bar.md before the run. Standard library only; reuses tools/quality_gate.py.
  defer_gate.py --perplexity BIN --llama-server BIN --model GGUF --lib PLUGIN --out DIR [--chunks 3] [--n-cpu-moe 999] [--ngl 99] [--text FILE] [--arms A2,C0,D2,D1,F2]
Two base logit files: base.kld (BASE: the default plugin; A2, C0 and F2 are judged against it) and base_C0.kld (the claim-only placement, nothing deferred; D1 and D2 are
judged against it, so the deferral is isolated from the placement change). Every arm is run and kept (R16); DIR/defer_gate.json has the command, environment, commit and
library hash of every run. Exit: 0 = ran, 2 = a run failed, the plugin was not active, or a control / D arm is void (the verdict itself is judged by hand against the bar)."""
import argparse, hashlib, json, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality_gate as qg

ARMS = {                      # name -> plugin env on top of the default (all arms: executor forced, see FORCE)
    "A2": {},                                     # the default again: the run-to-run floor against BASE
    "C0": {"MOE_CACHE_DEFER_CLAIM": "1"},         # placement control: the plugin takes the weighted MUL but defers nothing (CUDA's fused weighted sum is lost, so C0 may differ from BASE in the last bit)
    "D2": {"MOE_CACHE_DEFER": "2"},               # the candidate: 2 lowest-ranked experts one layer later
    "D1": {"MOE_CACHE_DEFER": "1"},               # smaller step
    "F2": {"MOE_CACHE_FEWER": "2"},               # positive control: 2 lowest-ranked experts dropped (a known change; the gate must see it)
}
FORCE = {"MOE_CACHE_EXEC": "2"}
ON_C0_BASE = ("D1", "D2")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_head():
    try:
        return subprocess.run(["git", "-C", qg.ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() + (
            "-dirty" if subprocess.run(["git", "-C", qg.ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip() else "")
    except OSError:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perplexity", required=True); ap.add_argument("--llama-server", required=True); ap.add_argument("--model", required=True); ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--chunks", type=int, default=3); ap.add_argument("--n-cpu-moe", default="999"); ap.add_argument("--ngl", default="99")
    ap.add_argument("--text", default=""); ap.add_argument("--arms", default="A2,C0,D2,D1,F2")
    a = ap.parse_args()
    a.ctx = 512; a.window = 512; a.batch = 8                      # the gate's own protocol: 512-token windows, -b 8 -ub 8 (every step goes through the executor's small-batch path)
    a.common_args = "--no-warmup"                                 # the warm-up decode has other shapes (all experts) and would pollute the deferral counters; same flag in every arm
    os.makedirs(a.out, exist_ok=True)
    if not a.text:
        a.text = os.path.join(a.out, "text.txt")
        with open(a.text, "w", encoding="utf-8") as f:
            for p in [os.path.join(qg.ROOT, "README.md")] + sorted(os.path.join(qg.ROOT, "docs", d, x) for d in ("", "guides", "reference", "results") for x in os.listdir(os.path.join(qg.ROOT, "docs", d)) if x.endswith(".md")):
                f.write(open(p, encoding="utf-8", errors="replace").read())
    plug = dict(qg.plugin_env(a.llama_server, a.lib), MOE_CACHE_GGUF=a.model, MOE_CACHE_SIZE_GIB="auto", MOE_CACHE_STATS="1", **FORCE)
    lim = qg.machine_limit_gb(0.0)
    if lim is not None:
        plug["MOE_CACHE_MAX_RAM_GB"] = f"{lim:.3f}"
    meta = {"commit": git_head(), "lib": os.path.abspath(a.lib), "lib_sha256": sha256(a.lib), "perplexity": os.path.abspath(a.perplexity), "perplexity_sha256": sha256(a.perplexity),
            "model": os.path.basename(a.model), "text_sha256": sha256(a.text), "chunks": a.chunks, "ngl": a.ngl, "n_cpu_moe": a.n_cpu_moe}
    res = {"meta": meta, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": os.uname().nodename, "window": 512, "batch": 8, "common_args": a.common_args, "max_ram_gb": plug.get("MOE_CACHE_MAX_RAM_GB"), "runs": {}, "arms": {}}

    def run(tag, base, test, env):
        cmd = qg.ppl_cmd(a, base, test, [])
        t0 = time.time()
        txt = qg.run_ppl(a, base, test, env, [], os.path.join(a.out, f"kl_{tag}.log"))
        if not re.search(r"moe-cache: (cache mode|pass-through mode)", txt):
            print(f"FAIL: the plugin was not active in run {tag}"); sys.exit(2)
        bm = re.search(r"build: (\S+)", txt)
        res["runs"][tag] = {"cmd": cmd, "env": {k: v for k, v in env.items()}, "base": os.path.basename(base), "seconds": round(time.time() - t0), "llama_build": bm.group(1) if bm else "not recorded"}
        json.dump(res, open(os.path.join(a.out, "defer_gate.json"), "w"), indent=1)
        return txt

    def make_base(tag, env):
        path = os.path.join(a.out, f"{tag}.kld"); mp = path + ".meta.json"
        if os.path.isfile(path):
            old = json.load(open(mp)) if os.path.isfile(mp) else None
            if old != meta:
                print(f"FAIL: {path} exists but was written by another build / text / model ({old}); use a new --out"); sys.exit(2)
            print(f"{tag}: base logits reused (same commit, library, binary and text)")
        else:
            print(f"{tag}: writes the base logits")
            btxt = run(tag, path, False, env)
            if tag == "base_C0" and not re.search(r"expert deferral claim: the plugin computed [1-9]\d* router-weight MULs", btxt):
                print("FAIL: the claim-only base run did not compute any router-weight MUL (the claim did not happen)"); sys.exit(2)
            json.dump(meta, open(mp, "w"))
        return path

    base = make_base("base", plug)
    base_c0 = None
    void = []
    for name in a.arms.split(","):
        env = dict(plug, **ARMS[name])
        if name in ON_C0_BASE and base_c0 is None:
            base_c0 = make_base("base_C0", dict(plug, **ARMS["C0"]))
        txt = run(name, base_c0 if name in ON_C0_BASE else base, True, env)
        kld, kerr = qg.num(txt, r"Mean +KLD"); top, terr = qg.num(txt, r"Same top p"); mx, _ = qg.num(txt, r"Maximum KLD")
        m = re.search(r"expert deferral \(MOE_CACHE_DEFER=\d+\): (\d+) expert outputs moved one layer later, (\d+) gaps", txt)
        moved, gaps = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        m2 = re.search(r"expert deferral added (\d+) of the moved outputs into the next layer, dropped (\d+)", txt)
        added, dropped = (int(m2.group(1)), int(m2.group(2))) if m2 else (None, None)
        m3 = re.search(r"expert deferral claim: the plugin computed (\d+) router-weight MULs", txt)
        claimed = int(m3.group(1)) if m3 else None
        res["arms"][name] = {"env": ARMS[name], "against": "base_C0" if name in ON_C0_BASE else "base", "kld": kld, "kld_err": kerr, "top1": top, "top1_err": terr, "max_kld": mx,
                             "moved": moved, "added": added, "dropped": dropped, "gaps": gaps, "claimed_muls": claimed}
        print(f"{name}: KLD {kld} +- {kerr}, same top {top} % +- {terr}, max KLD {mx}, moved {moved}, added {added}, dropped {dropped}, gaps {gaps}, claimed {claimed}", flush=True)
        why = None
        if name in ("C0", "D1", "D2") and not claimed:
            why = "the claim did not happen (claimed MULs 0 or the line is missing)"
        elif name in ON_C0_BASE and not (moved and added == moved and dropped == 0 and gaps == 0):
            why = "hook did not run (moved 0)" if not moved else f"moved {moved}, added {added}, dropped {dropped}, gaps {gaps}: not a clean deferral"
        if why:
            print(f"VOID: arm {name}: {why}"); res["arms"][name]["void"] = why; void.append(name)
        json.dump(res, open(os.path.join(a.out, "defer_gate.json"), "w"), indent=1)
    print("done; verdict is judged by the bar in arms_and_bar.md" + (f"; VOID arms: {void}" if void else ""))
    sys.exit(2 if void else 0)


if __name__ == "__main__":
    main()
