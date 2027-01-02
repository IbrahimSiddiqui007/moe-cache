#!/usr/bin/env python3
"""quality_gate_test suite (6 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/quality_gate_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: quality_gate_passthrough_test ====
#!/usr/bin/env python3
"""TOOLS-1738: tools/quality_gate.py --passthrough runs every plugin arm with NJAE_SIZE_GIB unset (pass-through mode), also when the shell
exported it, and every plugin arm must print the mode asked for: a cache-mode line under --passthrough fails, and so does a pass-through line
without it. --passthrough with --no-plugin, or with NJAE_SIZE_GIB in --env / --ram-env, is refused.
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
    print("njae: " + mode)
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
check(rc == 0, f"--passthrough with NJAE_SIZE_GIB=4 exported: the gate runs (exit {rc})")
check(len(plug) == 1 and all(r["size"] is None for r in plug), f"the candidate (the only plugin arm with a stock base) ran with NJAE_SIZE_GIB unset: {plug}")
check(any(not r["plugin"] for r in runs), "the stock base ran without the plugin")
check("inherited NJAE_SIZE_GIB removed" in out, "the gate says it removed the exported size")
gj = json.load(open(os.path.join(d, "pt", "gate.json"))) if os.path.isfile(os.path.join(d, "pt", "gate.json")) else {}
check(gj.get("passthrough") is True, f"gate.json records passthrough: {gj.get('passthrough')}")

rc, out, runs = gate("cache", ["--lib", lib])
plug = [r for r in runs if r["plugin"]]
check(rc == 0 and plug and all(r["size"] == "auto" for r in plug), f"without --passthrough the plugin arms get NJAE_SIZE_GIB=auto (exit {rc}): {plug}")

# the floor arm is the base arm with -ub halved: stock and clean with a stock base (TOOLS-1738, main 12-25), the plugin with --base-lib
fl = [r for r in runs if r["kl"] and r["ub"] == "4"]
check(len(fl) == 1 and not fl[0]["plugin"] and not fl[0]["preload"] and not fl[0]["moe"], f"stock base: the floor arm (-ub 4) runs stock with no NJAE_* key: {fl}")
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
check(rc != 0 and "drop NJAE_SIZE_GIB" in out, f"--passthrough with --env NJAE_SIZE_GIB: refused (exit {rc})")
rc, out, _ = gate("pt-ram", ["--lib", lib, "--passthrough", "--ram-env", "MOE_CACHE_SIZE_GIB=2"])
check(rc != 0 and "drop NJAE_SIZE_GIB" in out, f"--passthrough with --ram-env NJAE_SIZE_GIB: refused (exit {rc})")

shutil.rmtree(d, ignore_errors=True)
print("quality_gate pass-through checks:", "all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
# ==== end: quality_gate_passthrough_test ====
# ==== case: quality_gate_window_test ====
#!/usr/bin/env python3
"""tools/quality_gate.py --window (QUALITY-014): the default window stays 512 with -b 8 -ub 8 (the gate's protocol, unchanged); a longer window sets -c and a 512-token batch; the record says the window."""
import os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import quality_gate as qg      # noqa: E402

fails = 0
def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what); fails += not ok

a = types.SimpleNamespace(perplexity="ppl", model="m.gguf", text="t.txt", chunks=3, ngl="99", n_cpu_moe="999", common_args="")
c = qg.ppl_cmd(a, "base.kld", True, ["-ctk", "q8_0"])
check(c[c.index("-c") + 1] == "512" and c[c.index("-b") + 1] == "8" and c[c.index("-ub") + 1] == "8", "no --window: -c 512, -b 8, -ub 8 (the gate's own protocol, unchanged)")
check(c[-3:] == ["-ctk", "q8_0", "--kl-divergence"] and "--kl-divergence-base" in c, "the candidate command still carries its KV arguments and --kl-divergence")
a.window = 32768
c = qg.ppl_cmd(a, "base.kld", False, [])
check(c[c.index("-c") + 1] == "32768" and c[c.index("-b") + 1] == "512" and c[c.index("-ub") + 1] == "512" and "--kl-divergence" not in c, "--window 32768: -c 32768, -b / -ub 512, the stock side has no --kl-divergence")
a.window = 512
check(qg.ppl_cmd(a, "b", True, []) == qg.ppl_cmd(types.SimpleNamespace(**{k: v for k, v in vars(a).items() if k != "window"}), "b", True, []), "--window 512 equals the old default exactly")
import argparse, subprocess
h = subprocess.run([sys.executable, os.path.join(HERE, "tools", "quality_gate.py"), "--help"], capture_output=True, text=True).stdout
check("--window" in h, "--window is in --help")
# the floor arm (kvwin critic 2026-11-20): --batch gives every window the same -b, the floor halves -ub only, the verdict judges the excess over the floor
a.window = 32768; a.batch = 256
c = qg.ppl_cmd(a, "b", True, [])
check(c[c.index("-b") + 1] == "256" and c[c.index("-ub") + 1] == "256", "--batch 256: -b and -ub 256 at window 32768")
a.window = 512
c = qg.ppl_cmd(a, "b", True, [])
check(c[c.index("-b") + 1] == "256" and c[c.index("-ub") + 1] == "256", "--batch 256: the same -b at window 512")
c = qg.ppl_cmd(a, "b", True, [], ub=qg.floor_ub(a))
check(c[c.index("-b") + 1] == "256" and c[c.index("-ub") + 1] == "128" and "-ctk" not in c, "floor command: -b unchanged, -ub halved, no KV arguments")
a.batch = 0; a.window = 512
check(qg.floor_ub(a) == 4 and qg.ppl_cmd(a, "b", True, []) [qg.ppl_cmd(a, "b", True, []).index("-b") + 1] == "8", "default (no --batch): window 512 keeps -b 8, floor -ub 4")
f, ab = qg.judge(0.399, 91.1, 0.434, 90.3, 0.015, 95.0)
check(f == [] and len(ab) == 2, "judge: KL below the floor passes against the floor, the old absolute rule still fails (both printed)")
f, ab = qg.judge(0.60, 80.0, 0.434, 90.3, 0.015, 95.0)
check(len(f) == 2, "judge: KL 0.166 over the floor and 10 points of top token under it fail")
f, ab = qg.judge(0.012, 96.0, None, None, 0.015, 95.0)
check(f == ab == [], "judge: no floor arm -> the old absolute rule")
f, ab = qg.judge(0.02, 96.0, None, None, 0.015, 95.0)
check(len(f) == 1 and f == ab, "judge: no floor arm, KL over the limit -> fails as before")
# TOOLS-1756: level exact is judged by the absolute rule even with a floor arm (the Inkling 2 Mini numbers: plugin 0.004101 / 97.647 %, stock floor 0.004235 / 97.516 %)
f, ab = qg.judge(0.004101, 97.647, 0.004235, 97.516, 1e-5, 100.0, absolute_only=True)
check(len(f) == 2 and f == ab, "judge exact: KL 0.0041 under the floor still fails the 1e-5 limit and the 100 % top-1 (absolute rule)")
f, ab = qg.judge(0.004101, 97.647, 0.004235, 97.516, 1e-5, 100.0)
check(f == [], "judge without absolute_only (the lossy levels): the same numbers pass against the floor")
f, ab = qg.judge(0.000001, 100.0, 0.004235, 97.516, 1e-5, 100.0, absolute_only=True)
check(f == [], "judge exact: stock vs stock (1e-06, 100 %) passes")
h = subprocess.run([sys.executable, os.path.join(HERE, "tools", "quality_gate.py"), "--help"], capture_output=True, text=True).stdout
check("--no-floor" in h and "--batch" in h, "--batch and --no-floor are in --help")
# --- KV27B-2: the host RAM of a long KL window, and the load mode of the long-window runs ---
g = qg.kld_host_gib(248320, 16384)
check(11.0 < g < 11.8 and 22.0 < qg.kld_host_gib(248320, 32768) < 23.5 and qg.kld_host_gib(248320, 8192) < 6.0, f"kld_host_gib: Qwen3.8-27B vocab 248320: 16k {g:.1f} GiB, 32k {qg.kld_host_gib(248320, 32768):.1f}, 8k {qg.kld_host_gib(248320, 8192):.1f}")
b = types.SimpleNamespace(perplexity="ppl", model="m.gguf", text="t.txt", chunks=2, ngl="99", n_cpu_moe="999", common_args="", window=16384, ppl_load_mode="auto")
c = qg.ppl_cmd(b, "b", True, [])
check(c[c.index("--load-mode") + 1] == "none", "window 16384: --load-mode none (no mapped model pages beside the logits)")
b.window = 8192; check("--load-mode" not in qg.ppl_cmd(b, "b", True, []), "window 8192: llama.cpp's own load mode (the 8k runs worked)")
b.window = 16384; b.common_args = "--load-mode mmap"; check(qg.ppl_cmd(b, "b", True, []).count("--load-mode") == 1, "your own --load-mode in --common-args wins")
b.common_args = ""; b.ppl_load_mode = "mmap"; c = qg.ppl_cmd(b, "b", True, []); check(c[c.index("--load-mode") + 1] == "mmap", "--ppl-load-mode mmap sets it")
import tempfile, struct
class Q: pass
orig = qg.vocab_of
qg.vocab_of = lambda m: 248320
b.window = 32768; ok, line = qg.ram_check(b, avail_gib=22.0); check(not ok and "DOES NOT FIT" in line, "ram_check: 32k on 22 GiB available: refused before the first run")
b.window = 16384; ok, line = qg.ram_check(b, avail_gib=22.0); check(ok and "fits" in line, "ram_check: 16k on 22 GiB: fits")
qg.vocab_of = lambda m: None; ok, line = qg.ram_check(b, avail_gib=22.0); check(ok and "not checked" in line, "ram_check: vocabulary unreadable: said, not refused")
qg.vocab_of = orig
# ENGINE-1939: base_ties counts the positions of a base file whose stored top step is shared (the KL run takes the first such token as the base top token)
def kld_file(path, n_ctx, n_vocab, positions, file_chunks=None):
    """positions: one (scale, min, [steps]) per scored position, n_ctx - 1 - n_ctx//2 per chunk, in the layout of llama-perplexity --kl-divergence-base"""
    per = n_ctx - 1 - n_ctx // 2; nch = file_chunks or len(positions) // per
    with open(path, "wb") as f:
        f.write(b"_logits_" + struct.pack("<Iii", n_ctx, n_vocab, nch) + struct.pack(f"<{n_ctx * nch}i", *range(n_ctx * nch)))
        nv = 2 * ((n_vocab + 1) // 2) + 4
        for sc, mn, st in positions:
            f.write(struct.pack("<ff", sc, mn) + struct.pack(f"<{nv - 4}H", *(st + [0] * (nv - 4 - len(st)))))
td = tempfile.mkdtemp()
p = os.path.join(td, "b.kld")
pos = [(0.0002, -14.0, [10, 65535, 3, 7, 1])] * 3 + [(0.0002, -14.0, [65535, 65535, 3, 7, 1])]
kld_file(p, 10, 5, pos + [(0.0002, -14.0, [1, 2, 3, 4, 65535])] * 4)   # 2 chunks of 4 positions; one tie in chunk 1
check(qg.base_ties(p) == (1, 8), "base_ties: one tie among 8 positions of 2 chunks (odd vocab 5, padded to an even row)")
check(qg.base_ties(p, chunks=1) == (1, 4), "base_ties: --chunks 1 reads the first chunk only, as the KL run does")
kld_file(p, 10, 5, [(0.0002, -14.0, [10, 65535, 3, 7, 1])] * 4)
check(qg.base_ties(p) == (0, 4), "base_ties: no tie, none counted")
kld_file(p, 10, 4, [(0.0, -14.0, [0, 0, 0, 0])] * 4)
check(qg.base_ties(p) == (4, 4), "base_ties: scale 0 (every step 0) is a tie at every position")
kld_file(p, 10, 4, [(1e-12, -14.0, [65534, 65535, 0, 0])] * 4)
check(qg.base_ties(p) == (4, 4), "base_ties: two different steps that give the same float32 log-prob are a tie")
kld_file(p, 10, 5, pos)
with open(p, "r+b") as f: f.truncate(os.path.getsize(p) - 3)
check(qg.base_ties(p) is None, "base_ties: a short file is unreadable (None), not a count")
open(p, "wb").write(b"not a kld file at all")
check(qg.base_ties(p) is None and qg.base_ties(os.path.join(td, "missing.kld")) is None, "base_ties: a wrong magic or a missing file gives None")
check(qg.top1_misses(255, 99.608) == 1 and qg.top1_misses(255, 100.0) == 0, "top1_misses: 99.608 % of 255 is 1 miss, 100 % is 0")
check(round(400000 * (100 - 99.999) / 100) == 4 and qg.top1_misses(400000, 99.999) >= 5, "top1_misses: 5 misses of 400000 (99.99875 %, printed 99.999): round() says 4, top1_misses counts at least 5")
print("PASS (0 failed)" if not fails else f"FAIL ({fails} failed)")
sys.exit(1 if fails else 0)
# ==== end: quality_gate_window_test ====
# ==== case: qg_plugin_base_test ====
#!/usr/bin/env python3
"""CACHE-1421 / TOOLS-1543: tools/quality_gate.py --base-lib: the base runs the plugin too (same load and memory settings) without the candidate's level / --env / --args,
so a hand-over switch is judged on the plugin path alone. Critic 46a103a7 fixes: a cached base (KL logits, task answers) is reused only when its fingerprint
(command, env, model, text, binaries, plugin) matches and it is not empty, and is published atomically after validation; shared settings are resolved once
(--env cannot override --ram-env) and an inherited compute switch or candidate key never reaches the base; the reference arm is labelled 'base', not 'stock'."""
import contextlib, io, json, os, re, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import quality_gate as qg  # noqa: E402

FAILS = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)

ACTIVE = "njae: cache mode\nMean KLD: 0.0 ± 0.0\nSame top p: 100.0 ± 0.0 %\nMaximum KLD: 0.0\nMean PPL(Q): 5.0\nMean PPL(base): 5.0\nMean PPL(Q)/PPL(base): 1.0\n"
OFF = ACTIVE.replace("njae: cache mode\n", "")      # a stock run: the same numbers, no plugin line

def gate(extra, out, plugin_seen=True, parent=None, tasks=False, model="m.gguf", stock_active=False, floor=False, ppl="ppl"):
    runs, served, buf, code = [], [], io.StringIO(), None
    class Rep:
        returncode = 0
        def __init__(self, text): self.stdout = text
    def fake(cmd, env=None, **kw):
        cmd = list(cmd)
        if cmd[:1] != [ppl]:
            return Rep(ACTIVE)            # ldd and other probes: not a gate run
        runs.append((cmd, dict(env or {})))
        if "--kl-divergence" not in cmd:  # a base run writes its logits where it was told
            open(cmd[cmd.index("--kl-divergence-base") + 1], "w").write("logits")
        if "MOE_CACHE_GGUF" not in (env or {}) and not stock_active:
            return Rep(OFF)               # a stock run prints no plugin line
        return Rep(ACTIVE if plugin_seen else OFF)
    def fake_serve(a, env, extra_args, tag, port, drop=()):
        e = {k: v for k, v in os.environ.items() if k not in drop}; e.update(env)
        served.append((tag, e))
        p = os.path.join(a.out, f"tasks_{tag}.json"); json.dump({"tag": tag}, open(p, "w"))
        return p, ("njae: cache mode" if (plugin_seen or tag == "candidate") and ("MOE_CACHE_GGUF" in e or stock_active) else "")
    saved = (qg.subprocess.run, qg.machine_limit_gb, qg.serve_and_run_tasks, sys.argv, dict(os.environ), sys.modules.get("quality_yardstick"))
    qg.subprocess.run, qg.machine_limit_gb, qg.serve_and_run_tasks = fake, (lambda *_: 20.0), fake_serve
    sys.modules["quality_yardstick"] = types.SimpleNamespace(summary=lambda d: {"task_ok": 10, "task_n": 10, "loops": 0})
    for k in [k for k in os.environ if k.startswith(("MOE_CACHE_", "GGML_SCHED", "GGML_BACKEND", "LLAMA_ARG", "LD_PRELOAD"))]:
        del os.environ[k]
    os.environ.update(parent or {})
    sys.argv = ["quality_gate.py", "--llama-server", "srv", "--perplexity", ppl, "--model", model, "--lib", "/x/libggml-moe-cache.so", "--level", "exact",
                "--text", os.devnull, "--out", out] + ([] if floor else ["--no-floor"]) + ([] if tasks else ["--no-tasks"]) + extra
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                qg.main()
            except SystemExit as e:
                code = e.code
    finally:
        qg.subprocess.run, qg.machine_limit_gb, qg.serve_and_run_tasks, sys.argv = saved[:4]
        os.environ.clear(); os.environ.update(saved[4])
        if saved[5] is None:
            sys.modules.pop("quality_yardstick", None)
        else:
            sys.modules["quality_yardstick"] = saved[5]
    return runs, served, buf.getvalue(), code

HO = ["--env", "GGML_SCHED_HANDOVER=1", "--env", "GGML_SCHED_HANDOVER_MAX_NODES=400"]
with tempfile.TemporaryDirectory() as t:
    A = os.path.join(t, "a")
    runs, _, txt, code = gate(["--base-lib"] + HO, A)
    check(len(runs) == 2, f"--base-lib: a base run and a candidate run ({len(runs)})")
    (bcmd, benv), (ccmd, cenv) = runs[0], runs[1]
    check("MOE_CACHE_GGUF" in benv and benv.get("MOE_CACHE_MAX_RAM_GB") == "20.000", "--base-lib: the base loads the plugin with the same memory cap")
    check("GGML_SCHED_HANDOVER" not in benv and cenv.get("GGML_SCHED_HANDOVER") == "1" and cenv.get("GGML_SCHED_HANDOVER_MAX_NODES") == "400",
          "--base-lib: --env reaches the candidate only (the base has the hand-over off)")
    check(any("base_plugin.kld.tmp." in x for x in bcmd) and any("base_plugin.kld.pin." in x for x in ccmd),
          "--base-lib: the base writes a temp file, the candidate reads its own pinned copy of base_plugin.kld (critic 7d636f2a med 1)")
    check("base: plugin base" in txt, "--base-lib: the gate prints which base it used")
    check(json.load(open(os.path.join(A, "gate.json"))).get("base") == "plugin", "--base-lib: gate.json records base 'plugin'")
    check(os.path.isfile(os.path.join(A, "base_plugin.kld.fp.json")) and not any(".tmp" in x for x in os.listdir(A)),
          "a validated base is published with its fingerprint, no temp file left")
    runs, _, txt, code = gate(HO, os.path.join(t, "b"))
    check(len(runs) == 2 and "MOE_CACHE_GGUF" not in runs[0][1] and any((os.sep + "base.kld.tmp.") in x for x in runs[0][0]),
          "without --base-lib: the stock base as before (no plugin, base.kld)")
    runs, _, txt, code = gate(["--base-lib", "--no-plugin"], os.path.join(t, "c"))
    check(code and "choose one" in str(code) and not runs, "--base-lib with --no-plugin is refused before any run")
    # reuse only with a matching fingerprint (critic 46a103a7 finding 1)
    runs, _, txt, code = gate(["--base-lib"] + HO, A)
    check(len(runs) == 1 and "reused" in txt and "fingerprint matches" in txt, "same protocol: the base is reused (only the candidate runs)")
    open(os.path.join(A, "base_plugin.kld"), "w").close()
    runs, _, txt, code = gate(["--base-lib"] + HO, A)
    check(len(runs) == 2 and "empty" in txt, "an emptied base is NOT reused, it is written again")
    runs, _, txt, code = gate(["--base-lib", "--chunks", "5"] + HO, A)
    check(len(runs) == 2 and "fingerprint differs in cmd" in txt, "a changed protocol (--chunks) makes the base stale: written again")
    runs, _, txt, code = gate(["--base-lib", "--batch", "1"] + HO, A)
    check(len(runs) == 2 and "fingerprint differs in cmd" in txt, "a changed batch makes the base stale: written again")
    mdl = os.path.join(t, "model.gguf"); open(mdl, "w").write("weights v1")
    M = os.path.join(t, "m"); gate(["--base-lib"] + HO, M, model=mdl)
    runs, _, txt, code = gate(["--base-lib"] + HO, M, model=mdl)
    check(len(runs) == 1, "same model file: reused")
    open(mdl, "w").write("weights v2")
    runs, _, txt, code = gate(["--base-lib"] + HO, M, model=mdl)
    check(len(runs) == 2 and "fingerprint differs in files" in txt, "a changed model file makes the base stale: written again")
    os.remove(os.path.join(A, "base_plugin.kld.fp.json"))
    runs, _, txt, code = gate(["--base-lib"] + HO, A)
    check(len(runs) == 2 and "no fingerprint" in txt, "a base without a fingerprint (old gate, crash before publish) is NOT reused")
    F = os.path.join(t, "f")
    runs, _, txt, code = gate(["--base-lib"] + HO, F, plugin_seen=False)
    check(code == 2 and "plugin was not active in the base run" in txt and len(runs) == 1 and os.path.isfile(os.path.join(F, "base_plugin.kld.VOID"))
          and not os.path.exists(os.path.join(F, "base_plugin.kld")) and not os.path.exists(os.path.join(F, "base_plugin.kld.fp.json")),
          "a base run without the plugin stops the gate, moves its logits to .VOID and publishes nothing")
    # env resolved once (critic 46a103a7 finding 2)
    runs, _, txt, code = gate(["--base-lib", "--ram-env", "MOE_CACHE_MAX_RAM_GB=17", "--env", "MOE_CACHE_MAX_RAM_GB=12"], os.path.join(t, "g"))
    check(code and "given twice with different values" in str(code) and not runs, "--env and --ram-env with different values for one key: refused before any run")
    runs, _, txt, code = gate(["--base-lib", "--ram-env", "MOE_CACHE_MAX_RAM_GB=17"] + HO, os.path.join(t, "h"))
    check(len(runs) == 2 and runs[0][1].get("MOE_CACHE_MAX_RAM_GB") == "17" and runs[1][1].get("MOE_CACHE_MAX_RAM_GB") == "17", "--ram-env reaches both arms with one value")
    runs, _, txt, code = gate(["--base-lib"] + HO, os.path.join(t, "i"), parent={"GGML_SCHED_HANDOVER": "1", "GGML_SCHED_HANDOVER_MAX_NODES": "400"})
    check(len(runs) == 2 and "GGML_SCHED_HANDOVER" not in runs[0][1] and "GGML_SCHED_HANDOVER_MAX_NODES" not in runs[0][1] and runs[1][1].get("GGML_SCHED_HANDOVER") == "1"
          and "removed" in txt, "an exported GGML_SCHED_HANDOVER does not reach the base arm (it is printed as removed)")
    runs, _, txt, code = gate(["--base-lib"], os.path.join(t, "j"), parent={"GGML_SCHED_HANDOVER": "1"})
    check(len(runs) == 2 and "GGML_SCHED_HANDOVER" not in runs[0][1], "an exported compute switch stays out of the base also when --env does not name it")
    # tasks: fingerprint, atomic publish, label (findings 1 and 4)
    T = os.path.join(t, "t"); C = os.path.join(t, "tc")
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", C] + HO, T, tasks=True)
    res = json.load(open(os.path.join(T, "gate.json")))
    check("tasks_base" in res and "tasks_stock" not in res and "loops_base" in res, "plugin base: task counts are labelled 'base' in gate.json, not 'stock'")
    check("tasks right: base" in txt and "stock" not in txt.split("3. tasks")[1], "plugin base: the task lines say 'base'")
    check(os.path.isfile(os.path.join(C, "tasks_plugin_base.json.fp.json")) and "GGML_SCHED_HANDOVER" not in served[0][1], "the base task run is published with its fingerprint, hand-over off")
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", C] + HO, T, tasks=True)
    check([s[0] for s in served] == ["candidate"], "same protocol: the base task run is reused")
    open(os.path.join(C, "tasks_plugin_base.json"), "w").close()
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", C] + HO, T, tasks=True)
    check([s[0] for s in served] == ["plugin_base", "candidate"], "an emptied base task file is NOT reused")
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", C, "--ctx", "8192"] + HO, T, tasks=True)
    check([s[0] for s in served] == ["plugin_base", "candidate"], "a changed task protocol (--ctx) makes the base task run stale")
    U = os.path.join(t, "u"); UC = os.path.join(t, "uc")
    runs, served, txt, code = gate(["--base-lib", "--cache-dir", UC] + HO, U, tasks=True, plugin_seen=False)
    check(code == 2 and not os.path.exists(os.path.join(UC, "tasks_plugin_base.json")), "a base KL run without the plugin publishes no task file either")
    # critic 3bb9331f fixes
    runs, _, txt, code = gate(HO, os.path.join(t, "k1"), parent={"GGML_BACKEND_PATH": "/x/libggml-moe-cache.so", "MOE_CACHE_ROUTE": "skip",
                                                                 "LD_PRELOAD": "/x/libggml-moe-cache.so:/lib/libfoo.so"})
    be = runs[0][1]
    check(len(runs) == 2 and "GGML_BACKEND_PATH" not in be and "MOE_CACHE_ROUTE" not in be and be.get("LD_PRELOAD") == "/lib/libfoo.so" and "stock arms: inherited" in txt,
          "stock base: an exported plugin loader (GGML_BACKEND_PATH, our LD_PRELOAD entry) and NJAE_* never reach it; other preloads stay; printed")
    K2 = os.path.join(t, "k2")
    gate(HO, K2, parent={"LLAMA_ARG_TEMPERATURE": "0"})
    runs, _, txt, code = gate(HO, K2, parent={"LLAMA_ARG_TEMPERATURE": "0.8"})
    check(len(runs) == 2 and "fingerprint differs in env" in txt, "an inherited LLAMA_ARG_* that changed makes the cached base stale (the fingerprint has the final env)")
    runs, _, txt, code = gate(HO, K2, parent={"LLAMA_ARG_TEMPERATURE": "0.8"})
    check(len(runs) == 1, "the same inherited setting again: reused")
    open(os.path.join(K2, "base.kld"), "w").write("other run's logits")
    runs, _, txt, code = gate(HO, K2, parent={"LLAMA_ARG_TEMPERATURE": "0.8"})
    check(len(runs) == 2 and "content differs" in txt, "a cached file whose content is not the one its manifest names is NOT reused (no data/fingerprint mix-up)")
    check(qg.tmp_name("/d/base.kld") != qg.tmp_name("/d/base.kld") and ".tmp." in qg.tmp_name("/d/base.kld"), "each publish uses its own temp name (concurrent runs)")
    runs, _, txt, code = gate(HO, os.path.join(t, "k3"), stock_active=True)
    check(code == 2 and "active in the STOCK base" in txt and os.path.isfile(os.path.join(t, "k3", "base.kld.VOID")) and not os.path.exists(os.path.join(t, "k3", "base.kld")),
          "a stock base run that shows the plugin stops the gate and publishes nothing")
    runs, _, txt, code = gate(["--base-lib"] + HO, os.path.join(t, "k4"), parent={"GGML_SCHED_HANDOVER_DOORBELL": "1"})
    check(len(runs) == 2 and "GGML_SCHED_HANDOVER_DOORBELL" not in runs[0][1], "every GGML_SCHED_HANDOVER* key is a compute switch (DOORBELL too): kept out of the base")
    runs, _, txt, code = gate(["--base-lib", "--ram-env", "GGML_SCHED_HANDOVER=1"], os.path.join(t, "k5"))
    check(code and "--ram-env is for settings of BOTH arms" in str(code) and not runs, "a compute switch in --ram-env is refused (it would be on in both arms)")
    runs, _, txt, code = gate(["--base-lib", "--stock-only", "--cache-dir", os.path.join(t, "k6c")], os.path.join(t, "k6"))
    check("base KL base ready" in txt and "stock KL base ready" not in txt, "--stock-only --base-lib says it made a plugin base, not a stock one")
    sh = [os.path.join(t, "s-%05d-of-00003.gguf" % i) for i in (1, 2, 3)]
    for i, x in enumerate(sh):
        open(x, "w").write(f"shard {i}")
    S3 = os.path.join(t, "k7"); gate(HO, S3, model=sh[0])
    fp = json.load(open(os.path.join(S3, "base.kld.fp.json")))["fp"]
    check(all(os.path.abspath(x) in fp["files"] for x in sh), "every shard of a split model is in the fingerprint (keyed by full path), not only the first 8")
    open(sh[2], "w").write("shard 2 changed")
    runs, _, txt, code = gate(HO, S3, model=sh[0])
    check(len(runs) == 2 and "fingerprint differs in files" in txt, "a changed last shard makes the base stale")
    big = os.path.join(t, "big.bin"); open(big, "wb").write(b"a" * (3 << 20))
    old_max = qg.FP_FULL_HASH_MAX; qg.FP_FULL_HASH_MAX = 1 << 20
    try:
        st = os.stat(big); i1 = qg.file_id(big)
        with open(big, "r+b") as f:
            f.seek(3 << 19); f.write(b"b")
        os.utime(big, ns=(st.st_atime_ns, st.st_mtime_ns))
        check(qg.file_id(big) != i1 and os.path.getsize(big) == st.st_size, "a big file changed in the middle (same size and mtime) gets another id")
    finally:
        qg.FP_FULL_HASH_MAX = old_max
    res_s = None
    runs, served, txt, code = gate(HO, os.path.join(t, "s"), tasks=True)
    res_s = json.load(open(os.path.join(t, "s", "gate.json")))
    check("tasks_stock" in res_s and "tasks right: stock" in txt, "stock base: the old 'stock' labels stay")

    # critic 7d636f2a high 1: --no-plugin with the floor ON and a parent shell that exported a plugin loader and a plugin setting
    DIRTY = {"GGML_BACKEND_PATH": "/x/plugin.so", "MOE_CACHE_ROUTE": "skip"}
    runs, _, txt, code = gate(["--no-plugin"], os.path.join(t, "np"), parent=DIRTY, floor=True)
    check(len(runs) == 3 and code is None, f"--no-plugin, floor on: base, candidate and floor run ({len(runs)}, exit {code})")
    check(all("GGML_BACKEND_PATH" not in e and "MOE_CACHE_ROUTE" not in e for _, e in runs),
          "--no-plugin: no inherited plugin loader or plugin setting reaches the base, the candidate OR the floor arm")
    runs, _, txt, code = gate(["--no-plugin"], os.path.join(t, "np2"), parent=DIRTY, floor=True, stock_active=True)
    check(code == 2 and "plugin was active in the" in txt, "--no-plugin: an arm that still shows the plugin fails the gate (checked in every arm)")
    runs, _, txt, code = gate(HO, os.path.join(t, "fl"), floor=True)
    check(len(runs) == 3 and "MOE_CACHE_GGUF" not in runs[2][1] and "GGML_SCHED_HANDOVER" not in runs[2][1] and code is None,
          "stock base: the floor arm reruns the stock base (no plugin, no candidate switch; TOOLS-1738)")
    runs, _, txt, code = gate(["--base-lib"] + HO, os.path.join(t, "flb"), floor=True)
    check(len(runs) == 3 and "MOE_CACHE_GGUF" in runs[2][1] and "GGML_SCHED_HANDOVER" not in runs[2][1] and code is None,
          "--base-lib: the floor arm reruns the plugin base (the plugin without the candidate's switch), checked for plugin activity")
    runs, _, txt, code = gate(HO, os.path.join(t, "fl2"), floor=True, plugin_seen=False)
    check(code == 2 and "not active in the candidate run" in txt, "plugin arms: a run without the plugin fails")
    # critic 7d636f2a high 2: credentials stay out of the manifest and gate.json
    C = os.path.join(t, "cred")
    _, _, ctxt, _ = gate(HO + ["--common-args", "--api-key sekrit-flag", "--env", "MY_API_KEY=sekrit-env", "--env", "LLAMA_API_KEY=sekrit-env2", "--cache-dir", C], C,
                         parent={"LLAMA_API_KEY": "sekrit-parent"}, tasks=True)
    blob = "".join(open(os.path.join(C, x), errors="replace").read() for x in os.listdir(C) if x.endswith((".json",)))
    check("sekrit" not in blob and "<redacted>" in blob, "no credential (LLAMA_API_KEY, --api-key, a *_API_KEY setting) in a fingerprint manifest or gate.json")
    check("sekrit" not in ctxt and "<redacted>" in ctxt, "critic b16e4ae9 high 2: no credential in the printed output either (candidate line, commands)")
    _, _, xt, xcode = gate(["--env", "MY_API_KEY=sekrit-a", "--ram-env", "MY_API_KEY=sekrit-b"], os.path.join(t, "clash"))
    check("sekrit" not in str(xcode) + xt and "given twice" in str(xcode), "the --env / --ram-env clash message does not print a credential")
    # critic b16e4ae9 high 1: the engine's own *_TOKENS settings stay in the fingerprint; credentials are matched by name, not by a substring
    nsf = types.SimpleNamespace(model="m.gguf", lib="", text=None)
    fa = qg.fingerprint("k", nsf, {"MOE_CACHE_GPU_MIN_TOKENS": "0"}, ["x"]); fb = qg.fingerprint("k", nsf, {"MOE_CACHE_GPU_MIN_TOKENS": "32"}, ["x"])
    check(fa != fb and fa["env"] == {"MOE_CACHE_GPU_MIN_TOKENS": "0"}, f"a changed NJAE_GPU_MIN_TOKENS changes the fingerprint ({fa['env']})")
    check(not qg.is_secret("MOE_CACHE_SCAN_TOKENS") and not qg.is_secret("MOE_CACHE_GPU_MIN_TOKENS") and qg.is_secret("LLAMA_API_KEY") and qg.is_secret("HF_TOKEN")
          and qg.is_secret("my_service_access_token") and not qg.is_secret("LLAMA_ARG_N_PREDICT_TOKENS"), "is_secret: exact names and endings only")
    # critic c355c01f high 1: bare API_KEY / TOKEN are credentials, and the engine's prefixes give no blanket exemption
    # critic bf6c89db high: a bare SECRET_KEY reached the console and gate.json
    _, _, bs, _ = gate(HO + ["--env", "SECRET_KEY=sk-dummy-val", "--env", "AWS_SECRET_ACCESS_KEY=aws-dummy-val"], os.path.join(t, "skey"))
    gj = open(os.path.join(t, "skey", "gate.json")).read() if os.path.exists(os.path.join(t, "skey", "gate.json")) else ""
    check(qg.is_secret("SECRET_KEY") and qg.is_secret("PRIVATE_KEY") and qg.is_secret("aws_secret_access_key") and not qg.is_secret("MOE_CACHE_SORT_KEY")
          and gj and "sk-dummy-val" not in bs + gj and "aws-dummy-val" not in bs + gj, "SECRET_KEY and *_ACCESS_KEY are kept out of the console and gate.json (a bare _KEY ending is not)")
    check(qg.is_secret("API_KEY") and qg.is_secret("TOKEN") and qg.is_secret("SECRET") and qg.is_secret("PASSWORD") and qg.is_secret("MOE_CACHE_API_KEY")
          and qg.is_secret("GGML_X_TOKEN"), "is_secret: bare API_KEY / TOKEN / SECRET / PASSWORD, and credentials under NJAE_ / GGML_")
    _, _, bt, _ = gate(HO + ["--env", "API_KEY=demo-cred", "--env", "TOKEN=sample-cred", "--env", "MOE_CACHE_API_KEY=mc-cred"], os.path.join(t, "bare"))
    check("demo-cred" not in bt and "sample-cred" not in bt and "mc-cred" not in bt, "the gate prints none of API_KEY, TOKEN, NJAE_API_KEY")
    nsc = types.SimpleNamespace(model="m.gguf", lib="", text=None)
    check("MOE_CACHE_API_KEY" not in qg.fingerprint("k", nsc, {"MOE_CACHE_API_KEY": "x", "MOE_CACHE_SCAN_TOKENS": "64"}, ["x"])["env"]
          and "MOE_CACHE_SCAN_TOKENS" in qg.fingerprint("k", nsc, {"MOE_CACHE_SCAN_TOKENS": "64"}, ["x"])["env"], "fingerprint: a credential out, an allow-listed compute key in")
    import subprocess as _sp
    names = set(re.findall(r"\b(?:MOE_CACHE|GGML)_[A-Z0-9_]+", _sp.run(["git", "-C", HERE, "grep", "-h", "-o", "-E", r"\b(MOE_CACHE|GGML)_[A-Z0-9_]+", "--", "src", "bin", "planner", "tools"],
                                                                         capture_output=True, text=True).stdout))
    flagged = sorted(n for n in names if qg.is_secret(n))
    check(flagged == ["MOE_CACHE_API_KEY"], f"every engine setting name read in code is classified: only NJAE_API_KEY counts as a credential ({flagged})")
    # critic b16e4ae9 high 5: a gate that runs nothing cannot pass
    _, _, nt, ncode = gate(["--no-kl"], os.path.join(t, "none"))
    check(ncode and "checks nothing" in str(ncode), f"--no-kl with --no-tasks is refused ({ncode})")
    # critic b16e4ae9 med: a bare name is the PATH binary, as the OS runs it, even with a same-named file in the working directory
    old_cwd = os.getcwd(); cwdd = os.path.join(t, "cwd"); os.makedirs(cwdd); open(os.path.join(cwdd, "pplq"), "w").write("not the binary")
    bq = os.path.join(t, "binq"); os.makedirs(bq); exq = os.path.join(bq, "pplq"); open(exq, "w").write("#!/bin/sh\n"); os.chmod(exq, 0o755)
    old_path = os.environ.get("PATH", ""); os.environ["PATH"] = bq + os.pathsep + old_path
    try:
        os.chdir(cwdd)
        check(qg.resolve_exe("pplq") == exq and qg.resolve_exe("./pplq") == "./pplq", f"resolve_exe: a bare name comes from PATH ({qg.resolve_exe('pplq')}), a path stays a path")
    finally:
        os.chdir(old_cwd); os.environ["PATH"] = old_path
    # critic c355c01f high 4: a data file is fingerprinted at its own path even when a PATH program has the same name
    old_cwd = os.getcwd(); dd = os.path.join(t, "data"); os.makedirs(dd); open(os.path.join(dd, "corpus"), "w").write("the text")
    bz = os.path.join(t, "binz"); os.makedirs(bz); open(os.path.join(bz, "corpus"), "w").write("#!/bin/sh\n"); os.chmod(os.path.join(bz, "corpus"), 0o755)
    old_path = os.environ.get("PATH", ""); os.environ["PATH"] = bz + os.pathsep + old_path
    try:
        os.chdir(dd)
        fz = qg.fingerprint("k", types.SimpleNamespace(model="m.gguf", lib="", text="corpus"), {}, ["x"], ["corpus"])
        check(os.path.join(bz, "corpus") not in fz["files"] and "<text>" in fz["files"], f"a bare data name is the file in the working directory, not a PATH program ({sorted(fz['files'])})")
    finally:
        os.chdir(old_cwd); os.environ["PATH"] = old_path
    # critic b16e4ae9 med: the task answers are written under a name no other run uses, never in place under the cached name
    src_qg = open(qg.__file__).read()
    sv = src_qg[src_qg.index("def serve_and_run_tasks"):src_qg.index("def ", src_qg.index("def serve_and_run_tasks") + 10)]
    check('out = tmp_name(os.path.join(a.out, f"tasks_{tag}.json"))' in sv and "os.replace(ctmp, canon)" in sv and "atexit.register(lambda: os.path.exists(out) and os.remove(out))" in sv,
          "serve_and_run_tasks: the yardstick writes a private name; the usual name is swapped in by rename")
    # TOOLS-2042: the task servers get --cache-ram 0 (the default 8 GiB prompt cache filled the PC beside a mapped model), unless the caller passes its own
    check(qg.task_cache_ram(["-c", "4096"]) == ["--cache-ram", "0"] and qg.task_cache_ram(["-cram", "512"]) == [] and qg.task_cache_ram(["--cache-ram=256"]) == [],
          "task servers: --cache-ram 0 unless the caller's own cache size is passed")
    check(qg.task_cache_ram(["--cache_ram", "512"]) == [] and qg.task_cache_ram(["--cache_ram=512"]) == [] and qg.task_cache_ram(["-c", "4"], {"LLAMA_ARG_CACHE_RAM": "1024"}) == []
          and qg.task_cache_ram(["-c", "4"], {"LLAMA_ARG_CACHE_RAM": ""}) == ["--cache-ram", "0"], "task servers: --cache_ram and LLAMA_ARG_CACHE_RAM count as the caller's own (critic-2 N1/N2)")
    # critic-2 N3: the command serve_and_run_tasks really builds, with Popen mocked (the fake server exits at once, so the function stops with exit 2 before any request)
    seen = []
    class _P:
        def __init__(self, cmd, env=None, **kw): seen.append((cmd, env))
        def poll(self): return 1
        def terminate(self): pass
        def wait(self, t=None): return 1
    _sp, _env = qg.subprocess.Popen, dict(os.environ)
    qg.subprocess.Popen = _P
    try:
        for ca, ev, want, osenv in (("", {}, True, None), ("--cache-ram 256", {}, False, None), ("", {"LLAMA_ARG_CACHE_RAM": "512"}, False, None),
                                    ("", {}, False, "768")):          # critic-2 low note on a31562cd: LLAMA_ARG_CACHE_RAM set in os.environ before the call
            if osenv is not None:
                os.environ["LLAMA_ARG_CACHE_RAM"] = osenv
            else:
                os.environ.pop("LLAMA_ARG_CACHE_RAM", None)
            na = types.SimpleNamespace(out=t, llama_server="llama-server", model="m.gguf", ngl=99, n_cpu_moe=0, ctx=4096, common_args=ca)
            import contextlib, io
            try:
                with contextlib.redirect_stdout(io.StringIO()):        # its "server exited early" line is the mock's doing, not a test failure
                    qg.serve_and_run_tasks(na, ev, [], "mock", 8199)
            except SystemExit:
                pass
            c = seen[-1][0]
            got = any(c[k:k + 2] == ["--cache-ram", "0"] for k in range(len(c)))
            check(got == want and (osenv is None or seen[-1][1].get("LLAMA_ARG_CACHE_RAM") == osenv),
                  f"serve_and_run_tasks with common_args {ca!r} env {sorted(ev)} os.environ {osenv}: --cache-ram 0 {'added' if want else 'not added'} ({' '.join(c[-4:])})")
    finally:
        qg.subprocess.Popen = _sp; os.environ.clear(); os.environ.update(_env)
    # critic 7d636f2a high 4: a binary given by name is found through PATH and fingerprinted; the yardstick is part of the task fingerprint
    bind = os.path.join(t, "bin"); os.makedirs(bind)
    exe = os.path.join(bind, "pplx"); open(exe, "w").write("#!/bin/sh\n"); os.chmod(exe, 0o755)
    P = os.path.join(t, "path"); env_path = {"PATH": bind + os.pathsep + os.environ.get("PATH", "")}
    gate(HO, P, parent=env_path, ppl="pplx")
    fp = json.load(open(os.path.join(P, "base.kld.fp.json")))["fp"]
    check(os.path.abspath(exe) in fp["files"], "a binary given by its name (found through PATH) is in the fingerprint")
    open(exe, "w").write("#!/bin/sh\n# another build\n")
    runs, _, txt, code = gate(HO, P, parent=env_path, ppl="pplx")
    check("fingerprint differs in files" in txt, "a changed binary on PATH makes the cached base stale")
    tf = json.load(open(os.path.join(C, "tasks_stock.json.fp.json")))["fp"]
    check(any(k.endswith("quality_yardstick.py") for k in tf["files"]) and "--task-n-predict" in tf["cmd"], "the task fingerprint holds the yardstick file and its fixed settings")
    # critic 7d636f2a med 2: the KL text is keyed by content, so the default text (written into each --out) is reused across runs
    d1, d2 = os.path.join(t, "o1"), os.path.join(t, "o2"); os.makedirs(d1); os.makedirs(d2)
    for d in (d1, d2):
        open(os.path.join(d, "text.txt"), "w").write("same text")
    ns = lambda d: types.SimpleNamespace(model="m.gguf", lib="", text=os.path.join(d, "text.txt"))
    f1 = qg.fingerprint("k", ns(d1), {}, ["x", "-f", os.path.join(d1, "text.txt")], [os.path.join(d1, "text.txt")])
    f2 = qg.fingerprint("k", ns(d2), {}, ["x", "-f", os.path.join(d2, "text.txt")], [os.path.join(d2, "text.txt")])
    check(f1 == f2 and "<text>" in f1["files"], "the same KL text in two output dirs gives the same fingerprint")
    open(os.path.join(d2, "text.txt"), "w").write("other text")
    check(qg.fingerprint("k", ns(d2), {}, ["x"], [os.path.join(d2, "text.txt")]) != f1, "another text still changes it")
    # critic 7d636f2a med 1: what is checked is what is read
    R = os.path.join(t, "race"); os.makedirs(R); src = os.path.join(R, "base.kld")
    tmp = qg.tmp_name(src); open(tmp, "w").write("first"); qg.publish(tmp, src, {"k": 1})
    own, why = qg.cached_pin(src, {"k": 1})
    tmp = qg.tmp_name(src); open(tmp, "w").write("second, published by another run"); qg.publish(tmp, src, {"k": 1})
    check(own and open(own).read() == "first", "a pinned base keeps the content that was checked when another run publishes a new one")

print("PASS (0 failed)" if not FAILS else f"FAIL ({len(FAILS)} failed)")
sys.exit(1 if FAILS else 0)
# ==== end: qg_plugin_base_test ====
# ==== case: memory_limit_env_test ====
#!/usr/bin/env python3
"""LAUNCHER-1249: the plugin's whole-server memory cap can never exceed the launcher's own limit, and a user's NJAE_RAM_GIB reaches every plugin run.
(a) launcher start: memory_env_stage passes the limit it computed (available RAM at the start minus the reserve) as NJAE_MAX_RAM_GB when that is below the
    plugin's default cap; the user's --max-ram / NJAE_MAX_RAM_GB / --ram / NJAE_RAM_GIB win. (b) quality gate: every plugin run gets the cap and the
    memory settings given with --env (candidate-only before: the floor arm lost them). Subprocess environments are mocked; no model, no PC. Same code on Linux and Windows."""
import contextlib, io, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import quality_gate as qg   # noqa: E402

GIB = 2 ** 30
TOT = 31.1 * GIB
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c: FAILS.append(w)

class M(mc.Machine):
    def __init__(self, avail, windows): self.avail, self._w = avail, windows
    @property
    def windows(self): return self._w
    def mem_for_server(self, r): return self.avail
    def mem_available(self): return self.avail
    def mem_total(self): return TOT
    def mem_cap(self): return TOT - 4 * GIB
    def cgroup_limit(self): return None
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"

def stage(args, avail, win):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", False, "off", M(avail, win))[3]

for k in ("MOE_CACHE_MAX_RAM_GB", "MOE_CACHE_RAM_GIB", "MOE_CACHE_AVAIL_KEEP_GIB"): os.environ.pop(k, None)
# (a) launcher
for win in (True, False):
    e = stage([], 17.4 * GIB, win); n = "Windows" if win else "Linux"
    got = [v for k, v in e if k == "MOE_CACHE_MAX_RAM_GB"]
    check(len(got) == 1 and abs(float(got[0]) - 13.4 * GIB / 1e9) < 0.01, f"{n}: 17.4 GiB available -> the plugin gets NJAE_MAX_RAM_GB {got} (13.4 GiB = available - 4 GiB reserve)")
    check(float(got[0]) * 1e9 < M(0, win).mem_cap() if got else False, f"{n}: below the plugin's own default cap (physical RAM - 12.5 %)")
    check(not any(k == "MOE_CACHE_MAX_RAM_GB" for k, _ in stage([], 31.1 * GIB, win)), f"{n}: limit equal to the default cap -> nothing added, a normal start is unchanged")
    check([v for k, v in stage(["--max-ram", "20"], 17.4 * GIB, win) if k == "MOE_CACHE_MAX_RAM_GB"] == ["20"], f"{n}: --max-ram 20 wins (passed once, as given)")
    check(not any(k == "MOE_CACHE_MAX_RAM_GB" for k, _ in stage(["--ram", "12"], 17.4 * GIB, win)), f"{n}: --ram 12: no launcher limit added (the user's size)")
os.environ["MOE_CACHE_MAX_RAM_GB"] = "22"
check(not any(k == "MOE_CACHE_MAX_RAM_GB" for k, _ in stage([], 17.4 * GIB, True)), "user's NJAE_MAX_RAM_GB in the environment wins (inherited unchanged)")
os.environ.pop("MOE_CACHE_MAX_RAM_GB")
os.environ["MOE_CACHE_RAM_GIB"] = "12"
check(not any(k in ("MOE_CACHE_MAX_RAM_GB", "MOE_CACHE_RAM_GIB") for k, _ in stage([], 17.4 * GIB, True)), "user's NJAE_RAM_GIB=12: launcher sets neither (the plugin reads the user's value from the inherited environment)")
os.environ.pop("MOE_CACHE_RAM_GIB")
D = mc.ram_cap_decision(17.4 * GIB, TOT, windows=True)
check(mc.avail_limit_gb(None, 1e9) is None and mc.avail_limit_gb(D, None) and abs(mc.avail_limit_gb(D, None) - 13.4 * GIB / 1e9) < 0.01,
      "avail_limit_gb: no decision / no cap")
check(abs(mc.avail_limit_gb({"avail": 3 * GIB, "keep": 4 * GIB, "gib": 0.0}, None) - 4 * GIB / 1e9) < 1e-6, "avail_limit_gb: nothing left -> the 4 GiB floor, not None")
check(abs(mc.avail_limit_gb({"avail": 8 * GIB, "keep": 4 * GIB, "gib": 6.5}, None) - 6.5 * GIB / 1e9) < 1e-6, "avail_limit_gb: under the announced cache size -> that size (6.5 GiB)")
# a realistic busy 31.1 GiB machine: the limit applies and the floor holds (limit never under max(4 GiB, MOE_CACHE_RAM_GIB))
for win in (True, False):
    n = "Windows" if win else "Linux"
    for av in (17.4, 11.0, 7.5, 5.0):
        e = stage([], av * GIB, win); ed = dict(e)
        got = ed.get("MOE_CACHE_MAX_RAM_GB"); rg = float(ed.get("MOE_CACHE_RAM_GIB", 0))
        check(got is not None and float(got) * 1e9 >= max(4.0, rg) * GIB - 1e6 and float(got) * 1e9 < M(0, win).mem_cap(),
              f"{n}: {av} GiB available -> NJAE_MAX_RAM_GB {got} GB >= max(4 GiB, cache {rg:.2f} GiB) and below the default cap")
# ONE consistent cap line: the whole-server cap shown is the limit in force
for win in (True, False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        r = mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", False, "off", M(17.4 * GIB, win))
    txt = buf.getvalue(); lim = float(dict(r[3])["MOE_CACHE_MAX_RAM_GB"])
    capln = [l for l in txt.splitlines() if "for the whole server" in l]
    check(len(capln) == 1 and f"{lim:.1f} GB" in capln[0] and "plugin's own cap is higher" not in txt and "whole-server memory limit" not in txt and abs(r[4] - lim * 1e9) < 1e6,
          f"one cap line showing the limit in force ({capln[:1]})")

# (b) quality gate: which environment each perplexity / server run gets
class R:
    returncode = 0
    stdout = "njae: cache mode\nMean KLD: 0.001 ± 0.0001\nSame top p: 99.0 ± 0.1 %\nMaximum KLD: 0.1\nMean PPL(Q): 5.0\nMean PPL(base): 5.0\nMean PPL(Q)/PPL(base): 1.0\n"
def gate(extra, env_in=None, limit=20.0):
    runs, out = [], io.StringIO()
    def fake(cmd, env=None, **kw):
        runs.append((cmd, dict(env or {})))
        c = list(cmd)
        if "--kl-divergence-base" in c and "--kl-divergence" not in c:   # a base run writes its logits, as the real tool does (the gate checks them)
            open(c[c.index("--kl-divergence-base") + 1], "w").write("logits")
        if "MOE_CACHE_GGUF" not in (env or {}):          # a stock run prints no plugin line (the gate refuses a stock base that shows the plugin)
            return types.SimpleNamespace(returncode=0, stdout=R.stdout.replace("njae: cache mode\n", ""))
        return R()
    saved = (subprocess_run := qg.subprocess.run, qg.machine_limit_gb, sys.argv)
    qg.subprocess.run, qg.machine_limit_gb = fake, (lambda *_: limit)
    old_env = dict(os.environ); os.environ.update(env_in or {})
    sys.argv = ["quality_gate.py", "--llama-server", "srv", "--perplexity", "ppl", "--model", "m.gguf", "--lib", "/x/libggml-moe-cache.so", "--level", "kv",
                "--no-tasks", "--text", os.devnull, "--out", os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249")] + extra
    try:
        with contextlib.redirect_stdout(out):
            try: qg.main()
            except SystemExit: pass
    finally:
        qg.subprocess.run, qg.machine_limit_gb, sys.argv = saved
        os.environ.clear(); os.environ.update(old_env)
    return runs
for k in ("MOE_CACHE_MAX_RAM_GB", "MOE_CACHE_RAM_GIB"): os.environ.pop(k, None)
import tempfile
os.makedirs(os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249"), exist_ok=True)
for f in ("base.kld",):
    open(os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249", f), "w").close()
runs = gate(["--env", "MOE_CACHE_RAM_GIB=12", "--cache-dir", os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249")])
plug_runs = [e for c, e in runs if "MOE_CACHE_GGUF" in e]
# TOOLS-1738: the floor arm reruns the base arm (stock here), so the candidate is the only plugin run; with --base-lib the floor is a plugin run (below)
check(len(plug_runs) == 1, f"gate: the candidate is the only plugin run with a stock base; the floor arm runs stock ({len(plug_runs)} plugin runs)")
check(all(e.get("MOE_CACHE_RAM_GIB") == "12" for e in plug_runs), "--env NJAE_RAM_GIB=12 reaches the candidate")
runs_bl = gate(["--env", "MOE_CACHE_RAM_GIB=12", "--base-lib", "--cache-dir", os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249bl")])
plug_bl = [e for c, e in runs_bl if "MOE_CACHE_GGUF" in e]
check(len(plug_bl) >= 2 and all(e.get("MOE_CACHE_RAM_GIB") == "12" for e in plug_bl), f"--base-lib: every plugin run (base, candidate, floor) gets --env NJAE_RAM_GIB=12 ({len(plug_bl)} plugin runs)")
check(all(e.get("MOE_CACHE_MAX_RAM_GB") == "20.000" for e in plug_runs), "the launcher's machine limit reaches every plugin run as NJAE_MAX_RAM_GB")
check(all("MOE_CACHE_GGUF" not in e for c, e in runs if e not in plug_runs), "the stock run gets no plugin environment")
runs = gate(["--ram-env", "MOE_CACHE_MAX_RAM_GB=15", "--cache-dir", os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249")])
check(all(e.get("MOE_CACHE_MAX_RAM_GB") == "15" for c, e in runs if "MOE_CACHE_GGUF" in e), "--ram-env NJAE_MAX_RAM_GB=15 wins over the machine limit")
runs = gate(["--cache-dir", os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249")], env_in={"MOE_CACHE_MAX_RAM_GB": "18", "MOE_CACHE_RAM_GIB": "9"})
check(all(e.get("MOE_CACHE_MAX_RAM_GB") == "18" and e.get("MOE_CACHE_RAM_GIB") == "9" for c, e in runs if "MOE_CACHE_GGUF" in e), "the user's own process environment reaches every plugin run unchanged")
runs = gate(["--cache-dir", os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249")], limit=None)
check(all("MOE_CACHE_MAX_RAM_GB" not in e for c, e in runs if "MOE_CACHE_GGUF" in e), "no known machine limit: nothing set (the plugin keeps its default cap)")
import json
_gj = lambda: json.load(open(os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249", "gate.json")))
runs = gate(["--cache-dir", os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249")])
check(_gj().get("max_ram_gb") == "20.000", f"gate.json records the NJAE_MAX_RAM_GB the plugin runs had ({_gj().get('max_ram_gb')})")
runs = gate(["--ram-env", "MOE_CACHE_MAX_RAM_GB=15", "--cache-dir", os.path.join(os.environ.get("TMPDIR", "/tmp"), "qg1249")])
check(_gj().get("max_ram_gb") == "15", "gate.json records a --ram-env cap too")
# the 4 GiB floor in machine_limit_gb itself (a tiny available figure): never under 4 GiB
_m = types.SimpleNamespace(mem_total=lambda: TOT, _mem_for_server=lambda r: 5 * GIB, mem_cap=lambda: TOT - 4 * GIB, ram_keep_bytes=lambda t: 4 * GIB)
_old = qg.sys.modules.get("moe_cache"); qg.sys.modules["moe_cache"] = _m
try:
    check(abs(qg.machine_limit_gb() - 4 * GIB / 1e9) < 1e-6 and abs(qg.machine_limit_gb(6.0) - 6 * GIB / 1e9) < 1e-6, "machine_limit_gb: 5 GiB available -> the 4 GiB floor; a 6 GiB announced cache -> 6 GiB")
finally:
    qg.sys.modules["moe_cache"] = _old
lim = qg.machine_limit_gb()
check(lim is None or lim > 0, f"machine_limit_gb() on this machine: {lim and round(lim, 1)} GB")
# (c) LAUNCHER-1249 follow-up: the diffusion run gets the same whole-server limit (the diffusion path was not covered)
def diff_env(avail, win, **kw):
    a = types.SimpleNamespace(model="m.gguf", ngl=0, canvas=256, block=32, eps=0.0, steps=64, seed=42, temp=0.0, algorithm=4, prompt="hi", ram=None, max_ram=None,
                              load_method="auto", stock=False, always_plugin=True, exact=False)
    for k, v in kw.items(): setattr(a, k, v)
    orig = mc.load_env; mc.load_env = lambda cli, lib, method="auto": ([("LD_PRELOAD", lib)], "preload")
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return mc.diffusion_plan(a, [], "cli", "lib.so", bool(a.stock), 20 * GIB, avail, M(avail, win))
    finally:
        mc.load_env = orig
for win in (True, False):
    n = "Windows" if win else "Linux"
    cmd_, env_, notes_, _ = diff_env(17.4 * GIB, win)
    got = [v for k, v in env_ if k == "MOE_CACHE_MAX_RAM_GB"]
    check(len(got) == 1 and abs(float(got[0]) - 13.4 * GIB / 1e9) < 0.01, f"diffusion {n}: 17.4 GiB available -> NJAE_MAX_RAM_GB {got}")
    check(any("at most" in x and "GB of the whole process" in x for x in notes_), f"diffusion {n}: the limit is said in a line")
    check(not any(k == "MOE_CACHE_MAX_RAM_GB" for k, _ in diff_env(31.1 * GIB, win)[1]), f"diffusion {n}: nothing added when the limit is not under the default cap")
    check([v for k, v in diff_env(17.4 * GIB, win, max_ram="20")[1] if k == "MOE_CACHE_MAX_RAM_GB"] == ["20"], f"diffusion {n}: --max-ram 20 wins")
    check(not any(k == "MOE_CACHE_MAX_RAM_GB" for k, _ in diff_env(17.4 * GIB, win, ram="12")[1]), f"diffusion {n}: --ram 12 adds no launcher limit")
    check(not any(k == "MOE_CACHE_MAX_RAM_GB" for k, _ in diff_env(17.4 * GIB, win, stock=True)[1]), f"diffusion {n}: stock run: no plugin variables")
print("PASS (0 failed)" if not FAILS else f"FAIL ({len(FAILS)} failed)")
sys.exit(1 if FAILS else 0)
# ==== end: memory_limit_env_test ====
# ==== case: san_report_test ====
#!/usr/bin/env python3
"""TOOLS-1715: tools/ci/san_report.py, the sanitize job's verdict on a log."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "ci"))
import san_report  # noqa: E402

ACTIVE = "njae: pass-through mode (no cache), layers all\n"
OURS = "==123==ERROR: AddressSanitizer: heap-buffer-overflow\n    #0 0x1 in exec_run_prepared src/mc_exec.inl:400\n"
THEIRS = "==123==ERROR: AddressSanitizer: heap-use-after-free\n    #0 0x1 in llama_free llama.cpp/src/llama.cpp:10\n"
TSAN_THEIRS = "WARNING: ThreadSanitizer: data race\n    #0 ggml_graph_compute ggml-cpu.c:1\n"
fails = 0


def check(name, want_ok, txt, rc=None, need_active=False):
    global fails
    ok, out = san_report.verdict(txt, rc, need_active)
    if ok != want_ok:
        fails += 1
        print(f"FAIL {name}: ok={ok}, wanted {want_ok}: {out}")
    else:
        print(f"ok   {name}")


check("clean active log", True, ACTIVE, 0, True)
check("report in plugin code fails", False, ACTIVE + OURS, 1)
check("report only in llama.cpp passes", True, ACTIVE + THEIRS, 1)
check("tsan llama-only report with tsan's exit 66 passes", True, ACTIVE + TSAN_THEIRS, 66)
check("death by signal 134 fails (ENGINE-1712)", False, ACTIVE, 134)
check("glibc heap message fails, whoever wrote it", False, ACTIVE + "corrupted size vs. prev_size while consolidating\n", 0)
check("double free fails", False, ACTIVE + "free(): double free detected in tcache 2\n" + "double free or corruption (out)\n", 0)
check("inactive plugin fails with --need-active", False, "llama-bench output only\n", 0, True)
check("disabled plugin fails with --need-active", False, ACTIVE + "njae: X - plugin disabled, the model loads the normal way\n", 0, True)
check("inactive plugin passes without --need-active", True, "nothing\n", 0, False)
check("cache mode counts as active", True, "njae: cache mode, 0.20 GiB, 72 tensors in g.gguf, layers all\n", 0, True)
check("platform.h frame counts as ours", False, "==9==ERROR: AddressSanitizer: SEGV\n    #0 x in f src/platform.h:12\n", 1)
sys.exit(1 if fails else 0)
# ==== end: san_report_test ====
# ==== case: qg_server_stop_test ====
#!/usr/bin/env python3
"""TOOLS-2065: tools/quality_gate.py stops its llama-server cleanly first (Windows: Ctrl+Break to the server's own process group, which llama-server
b13565 server.cpp:407 shuts down on; elsewhere SIGTERM), so the server's exit lines reach its log; it kills only after the grace time, and says which.
Limit: a Python stand-in for llama-server on this machine (Linux: the SIGTERM path); the Ctrl+Break path runs only on Windows. The stand-ins sleep in
0.1 s steps: on Windows only SIGINT interrupts time.sleep, so a SIGBREAK handler would wait for a long sleep to end (llama-server handles the break on a console thread)."""
import importlib.util, os, subprocess, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("qg", os.path.join(HERE, "tools", "quality_gate.py")); qg = importlib.util.module_from_spec(spec); spec.loader.exec_module(qg)
fails = 0
def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what); fails += not ok
CLEAN = ("import signal, sys, time\ndef h(*a):\n    print('at exit', flush=True); sys.exit(0)\nsignal.signal(signal.SIGTERM, h)\n"
         "if hasattr(signal, 'SIGBREAK'):\n    signal.signal(signal.SIGBREAK, h)\nprint('up', flush=True)\nfor _ in range(600):\n    time.sleep(0.1)\n")
STUBBORN = ("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nif hasattr(signal, 'SIGBREAK'):\n    signal.signal(signal.SIGBREAK, signal.SIG_IGN)\n"
            "print('up', flush=True)\nfor _ in range(600):\n    time.sleep(0.1)\n")
for name, code in (("clean", CLEAN), ("stubborn", STUBBORN)):
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, creationflags=qg.NEW_GROUP)
    p.stdout.readline()
    r = qg.stop_server(p, grace=2)
    out = p.stdout.read(); p.stdout.close()
    if name == "clean":
        check(r.startswith("stopped by ") and r.endswith("exit code 0") and "at exit" in out, f"a server that exits on the stop signal runs its exit path and is not killed ({r}; {out.strip()!r})")
    else:
        check(r.startswith("killed: no exit 2 s after ") and p.returncode is not None, f"a server that ignores it is killed after the grace time, and the line says its exit lines are missing ({r})")
p = subprocess.Popen([sys.executable, "-c", "pass"]); p.wait()
check(qg.stop_server(p).startswith("had already exited"), "a server that already exited is only reported")
src = open(os.path.join(HERE, "tools", "quality_gate.py"), encoding="utf-8").read()
check("srv.terminate()\n        try:\n            srv.wait(30)" not in src and "stop_server(srv)" in src and "creationflags=NEW_GROUP" in src,
      "serve_and_run_tasks starts the server in its own group and stops it through stop_server")
sys.exit(1 if fails else 0)
# ==== end: qg_server_stop_test ====
