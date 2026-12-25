#!/usr/bin/env python3
"""TOOLS-1738: tools/quality_gate.py --passthrough runs every plugin arm with MOE_CACHE_SIZE_GIB unset (pass-through mode), also when the shell
exported it, and every plugin arm must print the mode asked for: a cache-mode line under --passthrough fails, and so does a pass-through line
without it. --passthrough with --no-plugin, or with MOE_CACHE_SIZE_GIB in --env / --ram-env, is refused.
The floor arm (-ub halved) is the base arm: stock with a clean env when the base is stock (also when the shell exported plugin keys), the plugin
base under --base-lib (TOOLS-1738, main 12-25: it used to run the candidate's plugin env, so a plugin error present at both micro-batches cancelled out).

Limit: a fake llama-perplexity stands in for the real one (it prints the plugin's mode line from its own environment, as the plugin does at
mc_state.inl, and a KL block); no model, plugin or GPU runs here. The KL path only (--no-tasks).
   python3 tests/quality_gate_passthrough_test.py"""
import json, os, shutil, stat, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATE = os.path.join(HERE, "tools", "quality_gate.py")

fails = 0
def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what); fails += not ok

d = tempfile.mkdtemp(prefix="qg-pt-")
FAKE = r'''
import json, os, sys
argv = sys.argv[1:]
plugin = bool(os.environ.get("LD_PRELOAD") or os.environ.get("GGML_BACKEND_PATH"))
size = os.environ.get("MOE_CACHE_SIZE_GIB")
force = os.environ.get("QG_PT_FORCE_MODE")          # the test makes the "plugin" print a given mode
if plugin:
    mode = force or ("pass-through mode (no cache), layers 0-1" if size is None else "cache mode, 1.00 GiB, 2 tensors in m.gguf, layers 0-1")
    print("moe-cache: " + mode)
with open(os.environ["QG_PT_LOG"], "a") as f:
    f.write(json.dumps({"kl": "--kl-divergence" in argv, "plugin": plugin, "size": size, "ub": argv[argv.index("-ub") + 1],
                        "preload": os.environ.get("LD_PRELOAD", ""), "moe": sorted(k for k in os.environ if k.startswith("MOE_CACHE"))}) + "\n")
base = argv[argv.index("--kl-divergence-base") + 1]
if "--kl-divergence" not in argv:
    open(base, "wb").write(b"logits")
    print("Final estimate: PPL = 4.0 +/- 0.1")
else:
    kld, top = (os.environ.get("QG_PT_KL") or "0.000000,100.000").split(",") if plugin else ("0.004235", "97.516")   # TOOLS-1756: the stock floor of L28
    if not plugin and argv[argv.index("-ub") + 1] != "4":
        kld, top = "0.000000", "100.000"
    print("Mean PPL(Q)                   :   4.000000 +/-   0.1\nMean PPL(base)                :   4.000000 +/-   0.1\n"
          f"Mean PPL(Q)/PPL(base)         :   1.000000 +/-   0.0\nMean    KLD:   {kld} +/-   0.000000\nMaximum KLD:   0.000001\n"
          f"Same top p: {top} +/- 0.000 %")
'''
fake = os.path.join(d, "llama-perplexity")
open(fake, "w").write(f"#!{sys.executable}\n" + FAKE)
os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
lib = os.path.join(d, "libggml-moe-cache.so"); open(lib, "w").write("")
model = os.path.join(d, "m.gguf"); open(model, "w").write("")
text = os.path.join(d, "t.txt"); open(text, "w").write("text " * 100)


def gate(tag, extra, env_add=None, force=None):
    out = os.path.join(d, tag); log = os.path.join(d, tag + ".runs")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MOE_CACHE", "LD_PRELOAD", "GGML_BACKEND_PATH"))}
    env.update(env_add or {}); env["QG_PT_LOG"] = log
    if force:
        env["QG_PT_FORCE_MODE"] = force
    cmd = [sys.executable, GATE, "--llama-server", fake, "--perplexity", fake, "--model", model, "--level", "exact", "--no-tasks",
           "--no-ram-check", "--text", text, "--out", out, "--report-only", "--ram-env", "MOE_CACHE_MAX_RAM_GB=8"] + extra
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    runs = [json.loads(x) for x in open(log)] if os.path.isfile(log) else []
    return p.returncode, p.stdout + p.stderr, runs


rc, out, runs = gate("pt", ["--lib", lib, "--passthrough"], {"MOE_CACHE_SIZE_GIB": "4"})
plug = [r for r in runs if r["plugin"]]
check(rc == 0, f"--passthrough with MOE_CACHE_SIZE_GIB=4 exported: the gate runs (exit {rc})")
check(len(plug) == 1 and all(r["size"] is None for r in plug), f"the candidate (the only plugin arm with a stock base) ran with MOE_CACHE_SIZE_GIB unset: {plug}")
check(any(not r["plugin"] for r in runs), "the stock base ran without the plugin")
check("inherited MOE_CACHE_SIZE_GIB removed" in out, "the gate says it removed the exported size")
gj = json.load(open(os.path.join(d, "pt", "gate.json"))) if os.path.isfile(os.path.join(d, "pt", "gate.json")) else {}
check(gj.get("passthrough") is True, f"gate.json records passthrough: {gj.get('passthrough')}")

rc, out, runs = gate("cache", ["--lib", lib])
plug = [r for r in runs if r["plugin"]]
check(rc == 0 and plug and all(r["size"] == "auto" for r in plug), f"without --passthrough the plugin arms get MOE_CACHE_SIZE_GIB=auto (exit {rc}): {plug}")

# the floor arm is the base arm with -ub halved: stock and clean with a stock base (TOOLS-1738, main 12-25), the plugin with --base-lib
fl = [r for r in runs if r["kl"] and r["ub"] == "4"]
check(len(fl) == 1 and not fl[0]["plugin"] and not fl[0]["preload"] and not fl[0]["moe"], f"stock base: the floor arm (-ub 4) runs stock with no MOE_CACHE_* key: {fl}")
gj = json.load(open(os.path.join(d, "cache", "gate.json")))
check(gj.get("floor_arm") == "stock", f"gate.json names the floor arm: {gj.get('floor_arm')}")
rc, out, runs = gate("cache-exported", ["--lib", lib], {"MOE_CACHE_SIZE_GIB": "4", "MOE_CACHE_EXEC": "1", "LD_PRELOAD": lib})
fl = [r for r in runs if r["kl"] and r["ub"] == "4"]
check(rc == 0 and len(fl) == 1 and not fl[0]["plugin"] and not fl[0]["moe"], f"stock base, plugin keys exported in the shell: the floor arm still runs stock and clean (exit {rc}): {fl}")
rc, out, runs = gate("baselib", ["--lib", lib, "--base-lib"])
fl = [r for r in runs if r["kl"] and r["ub"] == "4"]
check(rc == 0 and len(fl) == 1 and fl[0]["plugin"] and fl[0]["size"] == "auto", f"--base-lib: the floor arm runs the plugin base (exit {rc}): {fl}")
rc, out, runs = gate("baselib-pt", ["--lib", lib, "--base-lib", "--passthrough"], {"MOE_CACHE_SIZE_GIB": "4"})
pl = [r for r in runs if r["plugin"]]
check(rc == 0 and len(pl) == 3 and all(r["size"] is None for r in pl), f"--base-lib --passthrough: base, candidate and floor all in pass-through (exit {rc}): {pl}")

# TOOLS-1756: level exact uses the absolute rule even with a floor; the lossy levels keep the floor rule
rc, out, _ = gate("ex-abs", ["--lib", lib], {"QG_PT_KL": "0.004101,97.647"})
gj = json.load(open(os.path.join(d, "ex-abs", "gate.json")))
check(gj.get("pass") is False and gj.get("rule") == "absolute" and "judged by the absolute rule" in out,
      f"exact, plugin KLD 0.0041 under a stock floor 0.0042: FAIL by the absolute rule (pass {gj.get('pass')}, rule {gj.get('rule')})")
rc, out, _ = gate("ex-zero", ["--lib", lib])
gj = json.load(open(os.path.join(d, "ex-zero", "gate.json")))
check(gj.get("pass") is True and gj.get("rule") == "absolute", f"exact, plugin KLD 0: PASS (pass {gj.get('pass')}, rule {gj.get('rule')})")
rc, out, _ = gate("kv-floor", ["--lib", lib, "--level", "kv"], {"QG_PT_KL": "0.004101,97.647"})
gj = json.load(open(os.path.join(d, "kv-floor", "gate.json")))
check(gj.get("rule") == "floor" and gj.get("pass") is True, f"kv level, the same numbers: judged against the floor and pass (pass {gj.get('pass')}, rule {gj.get('rule')})")

rc, out, _ = gate("pt-wrong", ["--lib", lib, "--passthrough"], force="cache mode, 1.00 GiB, 2 tensors in m.gguf, layers 0-1")
check(rc == 2 and "ran in cache mode" in out and "not in pass-through mode" in out, f"--passthrough, the plugin says cache mode: FAIL (exit {rc})")

rc, out, _ = gate("cache-wrong", ["--lib", lib], force="pass-through mode (no cache), layers 0-1")
check(rc == 2 and "ran in pass-through mode" in out and "not in cache mode" in out, f"no --passthrough, the plugin says pass-through: FAIL (exit {rc})")

rc, out, _ = gate("pt-noplug", ["--no-plugin", "--passthrough"])
check(rc != 0 and "--passthrough is a plugin mode" in out, f"--passthrough with --no-plugin: refused (exit {rc})")
rc, out, _ = gate("pt-env", ["--lib", lib, "--passthrough", "--env", "MOE_CACHE_SIZE_GIB=2"])
check(rc != 0 and "drop MOE_CACHE_SIZE_GIB" in out, f"--passthrough with --env MOE_CACHE_SIZE_GIB: refused (exit {rc})")
rc, out, _ = gate("pt-ram", ["--lib", lib, "--passthrough", "--ram-env", "MOE_CACHE_SIZE_GIB=2"])
check(rc != 0 and "drop MOE_CACHE_SIZE_GIB" in out, f"--passthrough with --ram-env MOE_CACHE_SIZE_GIB: refused (exit {rc})")

shutil.rmtree(d, ignore_errors=True)
print("quality_gate pass-through checks:", "all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
