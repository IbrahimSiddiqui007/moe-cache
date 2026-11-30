#!/usr/bin/env python3
"""ENGINE-1316 laptop quality test for MOE_CACHE_DEFER (expert deferral): KL and top-1 against OUR DEFAULT (plugin, executor forced), not against stock.
Arms are fixed in handover/sessions/engine-deferral-1/files/arms_and_bar.md before the run. Standard library only; reuses tools/quality_gate.py.
  defer_gate.py --perplexity BIN --llama-server BIN --model GGUF --lib PLUGIN --out DIR [--chunks 3] [--n-cpu-moe 999] [--ngl 99] [--text FILE] [--arms A2,D2,D1,F2]
Writes DIR/base.kld (arm BASE: the default plugin writes the base logits), one log per arm, and DIR/defer_gate.json (every arm is kept, R16).
Exit: 0 = ran (the verdict is in the json, judged by the bar in the arms file), 2 = a run failed, the plugin was not active, or a D arm is void (every arm is still run and kept)."""
import argparse, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality_gate as qg

ARMS = {                      # name -> plugin env on top of the default (all arms: executor forced, see FORCE)
    "A2": {},                                     # the default again: the run-to-run floor against BASE
    "D2": {"MOE_CACHE_DEFER": "2"},               # the candidate: 2 lowest-weight experts one layer later
    "D1": {"MOE_CACHE_DEFER": "1"},               # smaller step
    "C0": {"MOE_CACHE_DEFER_CLAIM": "1"},         # placement control: the plugin takes the weighted MUL but defers nothing (must equal A2, else the placement alone changes the output)
    "F2": {"MOE_CACHE_FEWER": "2"},               # positive control: 2 lowest-ranked experts dropped (a known change; the gate must see it)
}
FORCE = {"MOE_CACHE_EXEC": "2"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perplexity", required=True); ap.add_argument("--llama-server", required=True); ap.add_argument("--model", required=True); ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--chunks", type=int, default=3); ap.add_argument("--n-cpu-moe", default="999"); ap.add_argument("--ngl", default="99")
    ap.add_argument("--text", default=""); ap.add_argument("--arms", default="A2,C0,D2,D1,F2"); ap.add_argument("--common-args", default="")
    a = ap.parse_args()
    a.ctx = 512; a.window = 512; a.batch = 8                      # the gate's own protocol: 512-token windows, -b 8 -ub 8 (every step goes through the executor's small-batch path)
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
    base = os.path.join(a.out, "base.kld")
    res = {"model": os.path.basename(a.model), "chunks": a.chunks, "window": 512, "batch": 8, "ngl": a.ngl, "n_cpu_moe": a.n_cpu_moe, "base": "plugin default, executor forced (MOE_CACHE_EXEC=2)",
           "max_ram_gb": plug.get("MOE_CACHE_MAX_RAM_GB"), "arms": {}}
    if not os.path.isfile(base):
        print("BASE: the default plugin writes the base logits")
        txt = qg.run_ppl(a, base, False, plug, [], os.path.join(a.out, "kl_BASE.log"))
        if not re.search(r"moe-cache: (cache mode|pass-through mode)", txt):
            print("FAIL: the plugin was not active in the BASE run"); sys.exit(2)
    void = []
    for name in a.arms.split(","):
        env = dict(plug, **ARMS[name])
        t0 = time.time()
        txt = qg.run_ppl(a, base, True, env, [], os.path.join(a.out, f"kl_{name}.log"))
        if not re.search(r"moe-cache: (cache mode|pass-through mode)", txt):
            print(f"FAIL: the plugin was not active in arm {name}"); sys.exit(2)
        kld, kerr = qg.num(txt, r"Mean +KLD"); top, terr = qg.num(txt, r"Same top p"); mx, _ = qg.num(txt, r"Maximum KLD")
        m = re.search(r"expert deferral \(MOE_CACHE_DEFER=\d+\): (\d+) expert outputs moved one layer later, (\d+) gaps", txt)
        moved, gaps = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        m2 = re.search(r"expert deferral added (\d+) of the moved outputs into the next layer, dropped (\d+)", txt)
        added, dropped = (int(m2.group(1)), int(m2.group(2))) if m2 else (None, None)
        res["arms"][name] = {"env": ARMS[name], "kld": kld, "kld_err": kerr, "top1": top, "top1_err": terr, "max_kld": mx, "moved": moved, "gaps": gaps, "added": added, "dropped": dropped, "seconds": round(time.time() - t0)}
        print(f"{name}: KLD {kld} +- {kerr}, same top {top} % +- {terr}, max KLD {mx}, moved {moved}, added {added}, dropped {dropped}, gaps {gaps}", flush=True)
        if name in ("D1", "D2") and not (moved and added == moved and dropped == 0 and gaps == 0):
            why = "hook did not run (moved 0)" if not moved else f"moved {moved}, added {added}, dropped {dropped}, gaps {gaps}: not a clean deferral"
            print(f"VOID: arm {name}: {why}"); res["arms"][name]["void"] = why; void.append(name)
        json.dump(res, open(os.path.join(a.out, "defer_gate.json"), "w"), indent=1)
    print("done; verdict is judged by the bar in arms_and_bar.md" + (f"; VOID arms: {void}" if void else ""))
    sys.exit(2 if void else 0)


if __name__ == "__main__":
    main()
