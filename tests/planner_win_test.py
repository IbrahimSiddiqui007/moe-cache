#!/usr/bin/env python3
"""planner_win_test suite (11 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/planner_win_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: avail_reserve_test ====
#!/usr/bin/env python3
"""avail_reserve_test: on Windows (and, since ram-cache-free, Linux without a cgroup limit) the plugin's cache plans with the RAM available now minus what the whole-server cap keeps free (max(4 GiB, 12.5 % of RAM)); --ram, stock and an
environment NJAE_RAM_GIB of your own are untouched. Fake machine, no model (chain's Flash-Next probe 2026-11-13: default cache left 1.3 GB available on a 32 GB PC with apps open)."""
import contextlib, io, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

GIB = 2 ** 30
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


class M(mc.Machine):
    def __init__(self, avail, total=31.1 * GIB, windows=True):
        self.avail, self.total, self._win = avail, total, windows
    @property
    def windows(self): return self._win
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
    def mem_for_server(self, ram_gb): return self.avail
    def mem_available(self): return self.avail
    def mem_total(self): return self.total
    def mem_cap(self): return self.total - max(4 * GIB, self.total / 8)
    def cgroup_limit(self): return None       # the double must not read the real cgroup: inside cool_run's memory-capped scope the test failed (laptop-tests-1)


def env_of(avail, args=(), stock=False, windows=True, total=31.1 * GIB):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin", *args])
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        env = mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", stock, "off", M(avail, total, windows))[3]
    return dict(env).get("MOE_CACHE_RAM_GIB"), out.getvalue()


saved = os.environ.pop("MOE_CACHE_RAM_GIB", None)
try:
    v, say = env_of(16.4 * GIB)
    check(v is not None and abs(float(v) - 12.4) < 0.01 and "kept free for your programs" in say, f"16.4 GiB available on a 31.1 GiB PC: the cache plans with 16.4 - 4 = 12.4 GiB ({v})")
    check("about 6.4 GiB of expert cache" in say or "about 5.4 GiB" in say or "GiB of expert cache" in say, f"the line gives the expected cache ({say.strip()[:140]})")
    v, say = env_of(30 * GIB, total=64 * GIB)
    check(abs(float(v) - 22.0) < 0.01 or abs(float(v) - (30 - 8)) < 0.01, f"64 GiB machine: the reserve is 12.5 % = 8 GiB ({v})")
    v, say = env_of(5 * GIB)
    check(v is not None and float(v) == 4.0 and "very little RAM" in say, f"little RAM available: never below 4 GiB, and a warning that the cache will be tiny ({v})")
    v, say = env_of(12 * GIB)
    check("very little RAM" in say, "12 GiB available: 12 - 4 - 3 - 3.5 = 1.5 GiB of cache: warned (critic V1)")
    v, say = env_of(20 * GIB)
    check("very little RAM" not in say, "20 GiB available: no warning")
    a2, _, _ = mc.parse_server(["m.gguf", "--no-pin"])
    check(abs(mc.avail_reserve_gib(a2, M(16.4 * GIB))[0] - 12.4) < 0.01 and abs(mc.avail_reserve_gib(a2, M(16.4 * GIB, windows=False))[0] - 12.4) < 0.01
          and mc.avail_reserve_gib(a2, M(16.4 * GIB), stock=True) is None,
          "avail_reserve_gib (the figure the MoE planner also gets, critic V5): 12.4 on Windows and on Linux, None for stock")
    v, say = env_of(16.4 * GIB, args=["--ram", "10"])
    check(abs(float(v) - 10 * 1e9 / GIB) < 0.01 and "kept free" not in say, f"--ram wins ({v})")
    v, say = env_of(16.4 * GIB, stock=True)
    check(v is None, "stock: no plugin, nothing set")
    v, say = env_of(16.4 * GIB, windows=False)
    check(v is not None and abs(float(v) - 12.4) < 0.01 and "Linux MemAvailable" in say, f"Linux: the same reserve, source named ({v})")
    os.environ["MOE_CACHE_RAM_GIB"] = "9"
    v, say = env_of(16.4 * GIB)
    check(v is None and "kept free" not in say, "an NJAE_RAM_GIB of your own in the environment: untouched")
    # ENGINE-1969 guard (main 01-01): --fast with a planned cache under half of the CPU-side experts prints one line with the measured cost; no refusal, no default change
    af, _, _ = mc.parse_server(["m.gguf", "--no-pin", "--fast"])
    an, _, _ = mc.parse_server(["m.gguf", "--no-pin"])
    L = dict(expert_bytes_per_layer=0.5 * GIB, n_layers=40)          # 20 GiB of experts
    ln = mc.fast_cache_share_line(af, "m.gguf", 4.0, n_cpu_moe=40, **L)
    check(ln == mc.FAST_SHARE_LINE.format(share=20.0), f"--fast, 4 GiB planned for 20 GiB of CPU-side experts: the one wording ({ln})")
    check(all(p in mc.FAST_SHARE_LINE for p in ("a plan figure", "Qwen4-35B-A3B-UD-Q4_K_M", "drafting off", "one short run", "140 of 202", "against 143",
                                                "89 %", "91 %", "noise floor", "Leave --fast off for same-meaning answers")),
          "the wording names the model, the run, both task counts and the noise floor (critic-2 F1/F2)")
    check(mc.fast_cache_share_line(af, "m.gguf", 4.0, **L) is None, "critic-2 N2: no --n-cpu-moe and no expert -ot (the experts on the GPU): no line")
    check(mc.fast_cache_share_line(af, "m.gguf", 4.0, all_layers=True, **L) == ln, "an expert -ot and no --n-cpu-moe: every layer counts, the line")
    check(mc.experts_moved_by_ot(["-ot", "blk.*ffn_.*_exps.*=CPU"]) and mc.experts_moved_by_ot(["--override-tensor=exps=CPU"])
          and not mc.experts_moved_by_ot(["-ot", "token_embd=CPU"]) and not mc.experts_moved_by_ot([]), "an expert -ot is seen, another -ot is not")
    check(mc.fast_cache_share_line(af, "m.gguf", 4.0, n_cpu_moe=40, **L) is not None, "--n-cpu-moe 40 of 40: the same 20 %: the line")
    check(mc.fast_cache_share_line(af, "m.gguf", 4.0, n_cpu_moe=10, **L) is None,
          "the same 4 GiB with only 10 of 40 expert layers on the CPU side (5 GiB): 80 %, no line (GPU layers turn an under-50 % case into an over-50 % one)")
    check(mc.fast_cache_share_line(af, "m.gguf", 12.0, **L) is None, "--fast, 60 % of the CPU-side experts: no line")
    check(mc.fast_cache_share_line(an, "m.gguf", 4.0, **L) is None, "no --fast: no line")
    check(mc.fast_cache_share_line(af, "no-such-model.gguf", 4.0) is None, "a model whose layout cannot be read: no line, no crash")
    import gguf_plan
    real_layout = gguf_plan.model_layout
    gguf_plan.model_layout = lambda path: {"n_layers": 40, "expert_bytes_per_layer": 0.5 * GIB}
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            r1 = mc.fast_cache_share_stage(af, "m.gguf", [("MOE_CACHE_RAM_GIB", "10.5")], 40, False, environ={})
            r2 = mc.fast_cache_share_stage(af, "m.gguf", [], 40, False, environ={"MOE_CACHE_RAM_GIB": "10.5"})
            r7 = mc.fast_cache_share_stage(af, "m.gguf", [], 40, False, environ={"MOE_CACHE_RAM_GIB": "0"})
            r8 = mc.fast_cache_share_stage(af, "m.gguf", [], 40, False, environ={"MOE_CACHE_RAM_GIB": "nan"})
            r9 = mc.fast_cache_share_stage(af, "m.gguf", [], 40, False, environ={"MOE_CACHE_RAM_GIB": "ten"})
            r10 = mc.fast_cache_share_stage(af, "m.gguf", [("MOE_CACHE_RAM_GIB", "10.5")], None, False, environ={})
            r11 = mc.fast_cache_share_stage(af, "m.gguf", [("MOE_CACHE_RAM_GIB", "10.5")], None, False, environ={}, cmd=["-ot", "exps=CPU"])
            r3 = mc.fast_cache_share_stage(af, "m.gguf", [], None, False, environ={})
            r4 = mc.fast_cache_share_stage(af, "m.gguf", [("MOE_CACHE_RAM_GIB", "10.5")], None, True, environ={})
            r5 = mc.fast_cache_share_stage(af, "m.gguf", [("MOE_CACHE_RAM_GIB", "10.5")], 10, False, environ={})
            r6 = mc.fast_cache_share_stage(an, "m.gguf", [("MOE_CACHE_RAM_GIB", "10.5")], None, False, environ={})
        check(r1 and "about 20 %" in r1 and "about 20 %" in out.getvalue(), f"the plan's NJAE_RAM_GIB 10.5 (10.5 - 6.5 = 4 GiB of cache): the line is printed ({r1})")
        check(r2 and "about 20 %" in r2, "the user's own NJAE_RAM_GIB 10.5 in the environment (the plan sets none): the same line (main 01-01 gap)")
        check(r3 is None and r4 is None and r6 is None, "no RAM figure / stock / no --fast: no line")
        check(r5 is None, "the final plan keeps 10 of 40 expert layers on the CPU side: 80 %, no line")
        check(r7 is None and r8 is None and r9 is None, f"critic-2 N3: NJAE_RAM_GIB 0 / nan / a typo is no figure, as in the plugin: no line ({r7!r} {r8!r} {r9!r})")
        check(r10 is None and r11 and "about 20 %" in r11, "critic-2 N2: no --n-cpu-moe: no line; with an expert -ot every layer counts: the line")
        v, say = env_of(16.4 * GIB, args=["--fast"])
        check("njae: --fast:" not in say, "memory_env_stage no longer prints it (the final placement decides it)")
    finally:
        gguf_plan.model_layout = real_layout
finally:
    os.environ.pop("MOE_CACHE_RAM_GIB", None)
    if saved is not None:
        os.environ["MOE_CACHE_RAM_GIB"] = saved
print("avail reserve test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
# ==== end: avail_reserve_test ====
# ==== case: commit_guard_test ====
#!/usr/bin/env python3
"""LAUNCHER-991: the commit estimate, the pre-load decision (smaller layouts, then refusal) and the runtime guard, with fake commit figures and fake clocks.
   python3 tests/commit_guard_test.py
The incident: Qwen3.8-27B on the PC (RX 9070 XT, Vulkan; GPU allocations count as Windows commit) at 64k / 128k took llama-server to 15.7 / 17.6 GB of commit and
Windows killed claude.exe, dwm.exe and codex.exe (2026-11-09, twice). The model figures below are rounded stand-ins for that 27B (Q3_K_XL), not measurements."""
import os, sys
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import commit_guard as cg   # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def dense27(ctx_gib_f16_per_64k=4.0):
    """~27B hybrid dense: 13.4 GiB file, 0.6 GiB embedding, 64 layers of 0.12 GiB FFN, KV 4 GiB (f16) per 64k."""
    return {"total": 13.4 * GIB, "emb": 0.6 * GIB, "n_layers": 64, "dense": True, "expert_per_layer": 0.0, "ffn_per_layer": 0.12 * GIB, "ffn_layers": list(range(64)),
            "kv": lambda ctx, q8: ctx / 65536 * ctx_gib_f16_per_64k * GIB * (34 / 32 / 2 if q8 else 1.0)}

def moe():
    """A 35B MoE: 40 layers of 0.45 GiB experts, 3 GiB of other weights."""
    return {"total": 21 * GIB, "emb": 0.4 * GIB, "n_layers": 40, "dense": False, "expert_per_layer": 0.45 * GIB, "ffn_per_layer": 0.0, "ffn_layers": [],
            "kv": lambda ctx, q8: ctx * 20e3 * (0.53 if q8 else 1.0)}

def layout(**kw):
    L = {"ctx": 65536, "kv_q8": True, "ub": 512, "n_cpu_moe": 0, "ffn_off": 0, "cpu_only": False, "copy_weights": False, "cache_ram_mib": 2048, "plugin_private_gib": 0.0,
         "fit": False, "vram_free": 14.65 * GIB, "mm_bytes": 0.0}
    L.update(kw)
    return L

print("floors")
check(cg.soft_floor(48 * GIB) == 6 * GIB, "48 GB limit: soft floor is the 6 GB minimum")
check(abs(cg.soft_floor(96 * GIB) - 12 * GIB) < 1, "96 GB limit: 12.5 % = 12 GB")
check(cg.linux_floors(32 * GIB)[0] < 4 * GIB and cg.linux_floors(32 * GIB)[1] == GIB, "Linux soft line stays under the plugin's own 4 GiB RAM margin on 32 GB")

print("estimate")
f = dense27()
e = cg.estimate(f, layout())
ew = cg.estimate(f, layout(), windows=False)
check(e["total"] > ew["total"] + 10 * GIB, f"Windows counts the GPU allocations ({e['total'] / 1e9:.1f} GB), Linux does not ({ew['total'] / 1e9:.1f} GB)")
check(12e9 < e["gpu_total"] < 17e9, f"27B 64k q8_0 on the GPU: {e['gpu_total'] / 1e9:.1f} GB of GPU buffers (incident: llama-server at 15.7 GB)")
e128 = cg.estimate(f, layout(ctx=131072, kv_q8=False))
check(e128["total"] > e["total"] + 5 * GIB, f"128k f16 KV needs far more than 64k q8_0 ({e128['total'] / 1e9:.1f} vs {e['total'] / 1e9:.1f} GB)")
check(cg.estimate(f, layout(ffn_off=30, copy_weights=True))["total"] > cg.estimate(f, layout(ffn_off=30))["total"] + 3 * GIB, "copied weights count (those left in RAM); mapped ones do not")
check(cg.estimate(f, layout(cache_ram_mib=8192))["total"] - e["total"] > 5.9 * GIB, "the prompt cache (8 GiB default) counts")
check(cg.estimate(f, layout(ffn_off=20))["total"] < e["total"] - 2 * GIB, "FFN weights of 20 layers in RAM (mmapped) lower the commit")
cpu = cg.estimate(f, layout(cpu_only=True))
check(cpu["gpu_total"] == 0 and cpu["host_kv"] > 0, "CPU only: the KV cache is private host memory, so it counts")
sp = cg.estimate(f, layout(fit=True, vram_free=8 * GIB))
check(sp["gpu_total"] == 8 * GIB, "--fit: GPU buffers are capped by the free VRAM, the rest is mapped host memory")
# LAUNCHER-1029 review: the KV cache / compute buffers that --fit leaves in host memory are private memory, so they count even when the weights stay mapped
check(sp["spill_private"] > 0 and sp["spill_private"] <= sp["kv"] + sp["compute"], f"--fit spill: its KV/compute share counts as private host memory ({sp['spill_private'] / 1e9:.1f} GB)")
nosp = cg.estimate(f, layout(fit=True, vram_free=200 * GIB))
check(nosp["spill_private"] == 0 and sp["total"] > nosp["total"] - nosp["gpu_total"] + sp["gpu_total"], "--fit with room on the card: nothing spilled, nothing added")
spc = cg.estimate(f, layout(fit=True, vram_free=8 * GIB, copy_weights=True))
check(spc["spill_private"] == 0, "--fit with copied weights: the spill is already counted as copied weights, not twice")
check(sp["total"] > cg.estimate(f, layout()) ["total"] - cg.estimate(f, layout())["gpu_total"] + 8 * GIB, "--fit estimate is above the old one (GPU 8 GiB + host process only)")

print("guard: faster poll while the server is still loading (LAUNCHER-1029 review)")
_sl = []; _ld = [True, True, False, False]
_g = cg.CommitGuard(lambda: 10 * GIB, lambda t: None, lambda r: None, 6 * GIB, loading=lambda: _ld.pop(0) if _ld else False)
_al = iter([True] * 4 + [False]); _g.run(lambda: next(_al), sleep=_sl.append)
check(_sl == [0.25, 0.25, 2.0, 2.0], f"poll every 0.25 s while loading, every 2 s once ready ({_sl})")
_sl = []; _g = cg.CommitGuard(lambda: 10 * GIB, lambda t: None, lambda r: None, 6 * GIB); _al = iter([True, False]); _g.run(lambda: next(_al), sleep=_sl.append)
check(_sl == [2.0], "no loading() given: always 2 s")

print("decision: enough commit")
d = cg.decide(f, layout(), 30 * GIB, 48 * GIB)
check(d["ok"] and d["steps"] == [], "27B 64k q8_0 with 30 GB free of 48: starts as planned")

print("decision: tight commit, the owner's desktop with apps open")
d = cg.decide(f, layout(kv_q8=False, ub=2048, cache_ram_mib=8192, ctx=131072), 22 * GIB, 48 * GIB)
check(d["ok"] and d["steps"], f"27B 128k f16, 22 GB free: a smaller layout is found ({'; '.join(d['steps'])})")
check(d["layout"]["ctx"] == 131072, "the context is never shortened")
check(22 * GIB - d["est"]["total"] >= 6 * GIB, f"it leaves >= 6 GB free after the load ({(22 * GIB - d['est']['total']) / 1e9:.1f} GB)")
check(d["steps"][0].startswith("-ub") and not any("q8_0" in s for s in d["steps"]) and any("FFN weights in RAM" in s for s in d["steps"]), "order (LAUNCHER-1354, owner D3): smaller -ub first, weights go to RAM, and the q8_0 KV cache is NOT taken while that is enough (it is the last step)")
d2 = cg.decide(f, layout(kv_q8=False, ub=2048, cache_ram_mib=8192, ctx=131072), 36 * GIB, 48 * GIB, locked=("ub", "kv", "cache"))
check(d2["ok"] and d2["layout"]["ffn_off"] > 0 and not d2["layout"]["kv_q8"] and d2["layout"]["ub"] == 2048 and d2["layout"]["cache_ram_mib"] == 8192,
      f"user-fixed -ub / KV type / prompt cache stay; FFN of {d2['layout']['ffn_off']} layers go to RAM instead")
d3 = cg.decide(f, layout(kv_q8=False), 22 * GIB, 48 * GIB, allow_q8=False)
check(not any("q8_0" in s for s in d3["steps"]), "--exact: no q8_0 KV step")
d4 = cg.decide(f, layout(ffn_off=30, copy_weights=True), 21 * GIB, 48 * GIB)
check(d4["ok"] and d4["steps"][0].startswith("mmap"), "copied weights: mmap is the first fix")
d4b = cg.decide(f, layout(ffn_off=30, copy_weights=True), 21 * GIB, 48 * GIB, locked=("loadmode",))
check(not any(s.startswith("mmap") for s in d4b["steps"]), "critic L2: locked 'loadmode' (the launcher chose --load-mode none itself): no 'mmap instead of copied weights' step")
d5 = cg.decide(moe(), layout(n_cpu_moe=10, ub=2048, kv_q8=False), 13 * GIB, 40 * GIB)
check(d5["ok"] and d5["layout"]["n_cpu_moe"] >= 10 and "n_cpu_moe" in d5["layout"], f"MoE: {'; '.join(d5['steps'])}")

print("decision: refusal")
d = cg.decide(f, layout(kv_q8=False, ub=2048, cache_ram_mib=8192, ctx=131072), 8 * GIB, 48 * GIB)
check(not d["ok"], "27B 128k with 8 GB free: refused")
txt = cg.refusal_text(d, 8 * GIB, 48 * GIB, ram_total=32 * GIB)
check("needs" in txt and "free commit" in txt and "you have 8.6 GB" in txt and "page file" in txt and "close apps" in txt, "refusal says needs N, you have M, close apps or set the page file")
print("     " + txt)
import re
m = re.search(r"needs (\d+\.\d) GB free commit", txt); pf = re.search(r"page file to at least (\d+) GB", txt)
check(bool(m) and bool(pf) and int(pf.group(1)) * 1e9 + 32e9 > float(m.group(1)) * 1e9 - 8e9, "the page-file size it names would cover the shortfall")
check(cg.decide(f, layout(cpu_only=True, kv_q8=False, ctx=131072), 5 * GIB, 48 * GIB)["ok"] is False, "CPU-only with the KV in private memory and no commit: refused, no weights lever")

print("command round trip")
cmd = ["llama-server", "-m", "m.gguf", "-ngl", "99", "--n-cpu-moe", "12", "-c", "65536", "-fa", "on", "--load-mode", "mmap", "-ub", "2048", "-b", "2048", "--cache-ram", "2048"]
Lc = cg.layout_from_cmd(cmd, [], moe())
check(Lc["ctx"] == 65536 and Lc["ub"] == 2048 and Lc["n_cpu_moe"] == 12 and Lc["cache_ram_mib"] == 2048 and not Lc["copy_weights"] and not Lc["kv_q8"] and not Lc["fit"], "layout read from a MoE command")
new = dict(Lc, ub=512, kv_q8=True, n_cpu_moe=20, cache_ram_mib=1024)
c2, ncmoe, ub, q8, ffn = cg.apply_layout_to_cmd(cmd, Lc, new, moe())
check(c2[c2.index("--n-cpu-moe") + 1] == "20" and c2[c2.index("-ub") + 1] == "512" and c2[c2.index("--cache-ram") + 1] == "1024" and "-ctk" in c2 and c2[c2.index("-ctv") + 1] == "q8_0" and ncmoe == 20 and ub == 512 and q8,
      "ub, --n-cpu-moe, --cache-ram and the q8_0 KV flags are written into the command")
dcmd = ["llama-server", "-m", "m.gguf", "-c", "131072", "-fa", "on", "--load-mode", "mmap", "-fitt", "256"]
Ld = cg.layout_from_cmd(dcmd, [], f, vram_free=14 * GIB)
check(Ld["fit"] and Ld["ffn_off"] == 0, "a dense command without -ngl / -ot is the --fit layout")
c3, _, _, _, ch = cg.apply_layout_to_cmd(dcmd, Ld, dict(Ld, ffn_off=10, fit=False), f)
check(ch and "-ot" in c3 and "-fitt" not in c3 and c3[c3.index("-ngl") + 1] == "99" and "blk\\.(54|55|56|57|58|59|60|61|62|63)\\.ffn_" in c3[c3.index("-ot") + 1], "--fit layout becomes -ngl 99 + FFN of the last 10 layers in RAM")
check(cg.layout_from_cmd(c3, [], f)["ffn_off"] == 10, "...and reads back as 10 layers")
Lm = cg.layout_from_cmd([x if x != "mmap" else "none" for x in cmd], [("MOE_CACHE_WIN_VIEW", "0"), ("MOE_CACHE_RAM_GIB", "9")], moe())
check(Lm["copy_weights"] and Lm["plugin_private_gib"] == 9.0, "--load-mode none is a copy; NJAE_WIN_VIEW=0 makes the plugin cache private memory")
for _v, _want in (("off", 9.0), ("OFF", 9.0), (" no ", 9.0), ("false", 9.0), ("-1", 9.0), ("on", 0.0), ("1", 0.0), ("", 0.0)):
    _L = cg.layout_from_cmd([x if x != "mmap" else "none" for x in cmd], [("MOE_CACHE_WIN_VIEW", _v), ("MOE_CACHE_RAM_GIB", "9")], moe())
    check(_L["plugin_private_gib"] == _want, f"MOE_CACHE_WIN_VIEW={_v!r} reads NJAE_RAM_GIB like =0 does when it says off (X2): {_L['plugin_private_gib']} vs {_want}")

print("runtime guard")
class Rig:
    def __init__(self, series, mode="stop", soft=6e9, hard=2e9):
        self.series, self.t, self.said, self.stops = list(series), 0.0, [], []
        self.g = cg.CommitGuard(lambda: self.series.pop(0) if self.series else None, self.said.append, self.stops.append, soft, hard, mode, clock=lambda: self.t)
    def step(self, dt=2.0):
        self.t += dt
        return self.g.poll()
r = Rig([20e9, 5.5e9, 5.4e9, 5.3e9, 4.0e9, 7.0e9])
res = [r.step() for _ in range(6)]
check(res == ["ok", "soft", "soft", "soft", "soft", "ok"], f"states {res}")
warn = [s for s in r.said if "WARNING" in s]
check(len(warn) == 2 and "5.5 GB" in warn[0] and "4.0 GB" in warn[1], "one warning when it drops under 6 GB, one more when it gets 1 GB worse; none for the small steps in between")
check(any("back to 7.0 GB" in s for s in r.said) and not r.stops, "a recovery line, and llama-server was not stopped")
r = Rig([5e9] * 20)
[r.step() for _ in range(16)]
check(len([s for s in r.said if "WARNING" in s]) == 2, "an unchanged shortage repeats its warning every 30 s (16 samples of 2 s = 2 warnings)")
r = Rig([5e9, 1.9e9, 1.8e9])
res = [r.step() for _ in range(3)]
check(res[:2] == ["soft", "soft"] and res[2] == "hard" and len(r.stops) == 1 and "hard floor" in r.stops[0] and "stopping llama-server" in r.stops[0], "under the hard floor for two samples: llama-server is stopped, with the reason")
check(any(s.startswith("njae: WARNING") and "fell to 1.8 GB" in s for s in r.said), "the stop line is a 'njae: WARNING' line the Monitor / control page lifts")
r = Rig([8e9, 0.9e9])
[r.step() for _ in range(2)]
check(len(r.stops) == 1, "a fall to under half the hard floor stops at once")
r = Rig([8e9, 1.9e9, 8e9, 1.9e9, 8e9])
[r.step() for _ in range(5)]
check(not r.stops, "one dip under the hard floor between healthy samples is not fatal")
r = Rig([1e9] * 5, mode="warn")
[r.step() for _ in range(5)]
check(not r.stops and r.said, "NJAE_COMMIT_GUARD=warn only warns")
r = Rig([None, None, 3e9])
check([r.step() for _ in range(3)] == [None, None, "soft"], "a failed probe is skipped")
check(cg.parse_mode(None) == "stop" and cg.parse_mode("OFF") == "off" and cg.parse_mode("nonsense") == "stop", "mode parsing")
r = Rig([5e9, 4e9])
alive = iter([True, True, True, False])
r.g.run(lambda: next(alive), sleep=lambda s: None)
check(not r.stops, "run() loops until the server is gone")
r = Rig([])
boom = []
r.g.probe = lambda: (_ for _ in ()).throw(OSError("probe broke"))
alive = iter([True] * 8 + [False])
r.g.run(lambda: next(alive), sleep=lambda s: None)
check(len([x for x in r.said if "cannot read" in x]) == 1 and "not protecting" in r.said[0], "a probe that always fails: ONE warning that the guard is not protecting the run")
d_ = cg.decide(dense27(), layout(fit=True, kv_q8=False, ctx=131072, vram_free=14.65 * GIB), 23.5 * GIB, 48 * GIB, locked=("kv", "ub", "cache"))
check(d_["ok"] and 0 < d_["layout"]["ffn_off"] < 64 and not d_["layout"]["fit"] and 23.5 * GIB - d_["est"]["total"] >= cg.soft_floor(48 * GIB),
      f"--fit layout: the weights step is sized on the uncapped layout (auditor case: {d_['layout']['ffn_off']} layers, {d_['est']['total'] / GIB:.1f} GiB), no false refusal")
d_ = cg.decide(dense27(), layout(fit=True, kv_q8=False, ctx=131072, vram_free=14.65 * GIB), 23.5 * GIB, 48 * GIB, locked=("ub", "cache"))
check(d_["ok"] and not d_["layout"]["kv_q8"] and not any("q8_0" in x for x in d_["steps"]), "--fit layout, KV free, 23.5 GB: moving weights to RAM is enough, so no q8_0 (LAUNCHER-1354 owner D3: q8_0 is the last step)")
_found = None
for _free in range(235, 150, -5):          # a tighter commit: the weights step alone no longer fits, and only then the q8_0 step is taken (last: the KV cache --fit leaves in RAM is private memory and a q8_0 one is smaller, LAUNCHER-1029 review)
    _d = cg.decide(dense27(), layout(fit=True, kv_q8=False, ctx=131072, vram_free=14.65 * GIB), _free / 10 * GIB, 48 * GIB, locked=("ub", "cache"))
    if _d["ok"] and any("q8_0" in x for x in _d["steps"]):
        _found = _d; break
check(_found is not None and "q8_0" in _found["steps"][-1] and _found["layout"]["kv_q8"] and any("FFN weights in RAM" in x for x in _found["steps"][:-1]),
      "--fit layout, tighter commit: weights go to RAM first and the q8_0 step comes last, and the plan fits")
check("estimate, not yet measured" in cg.refusal_text(cg.decide(dense27(), layout(), 3 * GIB, 48 * GIB), 3 * GIB, 48 * GIB, 32 * GIB), "the refusal says the estimate is not measured yet")

print("launcher: the plan on a fake Windows PC (synthetic 18 GB MoE header, sparse file)")
import tempfile, types
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "bin"))
import launch_plan_test as lp   # noqa: E402
import moe_cache as mc          # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

print("guard stop: the profile save may not hold the stop while commit is under the floor (LAUNCHER-991 review)")
class _P:
    pid = 4242
    def __init__(self, log): self.log = log
    def terminate(self): self.log.append("terminate")
def _stop(free, hard=2 * GIB, profile=True, windows=True, save_raises=False):
    log = []
    def save(pid, path, timeout=60.0, proc=None):
        log.append(("save", pid, path, timeout))
        if save_raises: raise RuntimeError("event not found")
        return True
    env = {"MOE_CACHE_PROFILE": "C:/p.json"} if profile else {}
    mc.guard_stop(_P(log), env, free, hard, request_save=save, windows=windows)
    return log
lg = _stop(1.5 * GIB)
check(lg and lg[0][0] == "save" and lg[0][3] <= 1.0 and lg[-1] == "terminate" and len(lg) == 2, f"free commit 1.5 GB (under the 2 GB floor, over half of it): the save is tried for at most 1 s, then the process is terminated ({lg})")
lg = _stop(0.5 * GIB)
check(lg == ["terminate"], f"free commit 0.5 GB (under half the floor): no save at all, terminated at once ({lg})")
lg = _stop(None)
check(lg and lg[0][0] == "save" and lg[-1] == "terminate", "free commit unknown: the short save is still tried, then terminate")
lg = _stop(1.5 * GIB, save_raises=True)
check(lg[-1] == "terminate", "the save raising does not stop the termination")
check(_stop(1.5 * GIB, profile=False) == ["terminate"] and _stop(1.5 * GIB, windows=False) == ["terminate"], "no profile, or not Windows: terminate only")
check(mc.GUARD_SAVE_WAIT_S <= 1.0, f"the wait cap is {mc.GUARD_SAVE_WAIT_S} s (was 10 s)")
# through the guard itself: the stop function sees the sample that crossed the floor
_seen = []
_gg = cg.CommitGuard(lambda: 0.9 * GIB, lambda t: None, lambda r: _seen.append(_gg.last_free), 6 * GIB, 2 * GIB, "stop")
_gg.poll(); _gg.poll()
check(_seen and _seen[0] == 0.9 * GIB, "CommitGuard.last_free is the newest sample when the stop function runs")
lp.MACHINES["win_roomy"] = dict(lp.MACHINES["win"], commit=(96e9, 80e9))
lp.MACHINES["win_tight"] = dict(lp.MACHINES["win"], commit=(48e9, 17e9))
lp.MACHINES["win_full"] = dict(lp.MACHINES["win"], commit=(48e9, 7e9))
lp.MACHINES["win_zero"] = dict(lp.MACHINES["win"], commit=(48e9, 0.0))
lp.MACHINES["win_unk"] = dict(lp.MACHINES["win"], commit=(None, None))
with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
    run = lambda m, opts=(), extra=(), flag="--dry-run": lp.run_case(m, ["--ram", "12"] + list(opts), list(extra), model, tmp, flag=flag)
    cmdline = lambda r: next((l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l), "")
    txt = lambda r: r["stdout"] + "\n" + r["stderr"]
    roomy = run("win_roomy", ["--ctx", "65536"])
    check("free commit is tight" not in txt(roomy) and "not starting" not in txt(roomy), "plenty of commit: nothing said, plan unchanged")
    tight = run("win_tight", ["--ctx", "65536"])
    tight_line = next((l for l in tight["stderr"].splitlines() if "free commit is tight" in l), "")
    check(bool(tight_line) and ("(was " in tight_line or "more layer" in tight_line or "q8_0" in tight_line), f"17 GB free of 48: a smaller layout is chosen and the line names the change ({tight_line[100:200]})")
    check("MOE_CACHE_HOST_RESERVE_MIB" in tight["stdout"], "the plan still carries the plugin's host reserve")
    # (4) the reserve follows the prompt cache the stage chose, at every commit level
    import re as _re
    for free in (14e9, 16e9, 18e9, 20e9, 24e9, 30e9):
        lp.MACHINES["win_x"] = dict(lp.MACHINES["win"], commit=(48e9, free))
        r = run("win_x", ["--ctx", "65536"])
        c = _re.search(r"--cache-ram (\d+)", cmdline(r)); rs = _re.search(r'MOE_CACHE_HOST_RESERVE_MIB="(\d+)"', r["stdout"])
        if "not starting" in r["stderr"]:
            continue
        check(bool(c) and bool(rs) and c.group(1) == rs.group(1), f"{free / 1e9:.0f} GB free: --cache-ram {c and c.group(1)} and the plugin's host reserve {rs and rs.group(1)} agree")
    check("-c 65536" in cmdline(tight), "...the context is still 65536")
    zero = run("win_zero", ["--ctx", "65536"])
    check("did not report the commit figures" not in txt(zero) and ("not starting" in txt(zero) or "free commit is tight" in txt(zero)), "free commit of exactly 0 is a figure, not 'not reported': the check runs and refuses / shrinks (LAUNCHER-991 review)")
    unk = run("win_unk", ["--ctx", "65536"])
    check("did not report the commit figures" in txt(unk), "commit figures really not reported (None): the check is skipped, with the warning (unchanged)")
    pinned = run("win_tight", ["--ctx", "65536", "--no-commit-check"])
    check("free commit is tight" not in txt(pinned) and "not starting" not in txt(pinned) and "GPU plan" not in txt(pinned), "--no-commit-check: the first plan stands, nothing said, the old GPU-plan cap is not applied either")
    lp.MACHINES["win_nv"] = dict(lp.MACHINES["win"], commit=(48e9, 17e9), nvidia=True, listing=lp.LINUX_LIST.replace("CUDA0", "CUDA0"))
    _cb = mc.cuda_backend
    mc.cuda_backend = lambda ls: True
    try:
        nv = run("win_nv", ["--ctx", "65536"])
        check("free commit is tight" not in txt(nv) and "not starting" not in txt(nv), "Windows + NVIDIA + the CUDA backend next to llama-server: GPU memory is not counted as commit (only the host side), so 17 GB free of 48 changes nothing")
        mc.cuda_backend = lambda ls: False
        nvk = run("win_nv", ["--ctx", "65536"])
        check("WARNING: free commit may be tight" in txt(nvk) and "not measured" in txt(nvk) and "a warning, not a refusal" in txt(nvk) and "not starting" not in txt(nvk),
              "Windows + NVIDIA card on the Vulkan build (no CUDA backend): the estimate counts the GPU like AMD, so 17 GB free of 48 is tight - and it is a WARNING (not measured on NVIDIA), no refusal")
        check(cmdline(nvk) == cmdline(run("win_nv", ["--ctx", "65536", "--no-commit-check"])), "...and the plan is not changed (same command as with --no-commit-check)")
        lp.MACHINES["win_nv_full"] = dict(lp.MACHINES["win_nv"], commit=(48e9, 7e9))
        nvf = run("win_nv_full", ["--ctx", "65536"])
        check("not starting" not in txt(nvf) and "WARNING: free commit may be tight" in txt(nvf), "Windows + NVIDIA with 7 GB commit free (an AMD PC is refused here): warned and started, never refused")
        amdf = run("win_full", ["--ctx", "65536"])
        check("not starting" in txt(amdf), "the same 7 GB free on an AMD PC is still refused (unchanged)")
    finally:
        mc.cuda_backend = _cb
    import tempfile as _t
    with _t.TemporaryDirectory() as _d:
        _ls = os.path.join(_d, "llama-server"); open(_ls, "w").close()
        check(not mc.cuda_backend(_ls), "cuda_backend: no ggml-cuda next to llama-server -> False")
        open(os.path.join(_d, "libggml-cuda.so"), "w").close()
        check(mc.cuda_backend(_ls), "cuda_backend: ggml-cuda next to llama-server -> True")
    full = run("win_full", ["--ctx", "131072"])
    check("not starting: this model at this context needs" in full["stderr"] and "free commit" in full["stderr"] and "page file" in full["stderr"] and "close apps" in full["stderr"], "7 GB free of 48: the plan carries the refusal text")
    userub = run("win_tight", ["--ctx", "65536", "--ub", "2048"])
    check(("-ub 2048" in cmdline(userub)) or "not starting" in userub["stderr"], "a --ub the user gave is not changed")
    # (1) the refusal comes before anything loads a model, the --approx canary included
    canary_calls = []
    saved_canary = mc.approx_canary
    mc.approx_canary = lambda plan: canary_calls.append(1)
    try:
        ap = run("win_full", ["--ctx", "131072", "--approx", "careful", "--approx-unverified"], flag="--no-warm")
    except SystemExit:
        ap = {"stderr": ""}
    finally:
        mc.approx_canary = saved_canary
    check(not canary_calls and "not starting: this model at this context needs" in ap["stderr"], f"--approx careful on a PC with no commit: refused before the canary runs (canary calls {len(canary_calls)})")
    lin = run("linux", ["--ctx", "65536"])
    check("commit" not in lin["stderr"], "Linux: no commit lines")
    # the refusal stops the real start
    pl = mc.LaunchPlan(); pl.commit_refusal = "njae: not starting: test"
    pl.a, pl.extra, pl.machine = types.SimpleNamespace(dry_run=False), [], None
    for k in ("model", "ls", "port", "ctx", "host", "cmd", "env", "key_env", "method", "win_limit", "api_key", "alias", "slotdir", "kv_q8", "ncmoe_user"):
        setattr(pl, k, None)
    try:
        mc.run_launch_plan(pl); refused = False
    except SystemExit as e:
        refused = "not starting" in str(e.code)
    check(refused, "run_launch_plan refuses to start a plan with a commit refusal")

print("launcher: the 27B incident, dense model on the PC (synthetic ~27B header: 64 layers, 13 GiB, 2 KV heads)")
import struct
def make_dense27(path, n_layers=64, d=8192, kvh=2, heads=64):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 12, d // 256 * 144 * 32000)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers)), ("llama.context_length", 4, struct.pack("<I", 262144)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", heads)), ("llama.attention.head_count_kv", 4, struct.pack("<I", kvh))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)
with tempfile.TemporaryDirectory() as tmp:
    dm = os.path.join(tmp, "dense27.gguf"); make_dense27(dm)
    ff = cg.facts_from_model(dm)
    check(ff["dense"] and ff["n_layers"] == 64 and 10 * GIB < ff["total"] < 16 * GIB and ff["ffn_per_layer"] > 0.1 * GIB, f"facts_from_model reads the dense header ({ff['total'] / GIB:.1f} GiB, {ff['n_layers']} layers, FFN {ff['ffn_per_layer'] / GIB:.2f} GiB per layer)")
    check(abs(ff["kv"](65536, False) / GIB - 4.0) < 0.1, f"KV f16 at 64k from the header: {ff['kv'](65536, False) / GIB:.1f} GiB")
    for name, commit in (("w_ok", (48e9, 40e9)), ("w_tight", (48e9, 17e9)), ("w_full", (48e9, 9e9))):
        lp.MACHINES[name] = dict(lp.MACHINES["win"], commit=commit)
    rund = lambda m, ctx, opts=(), extra=(): lp.run_case(m, ["--ram", "12", "--ctx", str(ctx)] + list(opts), list(extra), dm, tmp)
    cl = lambda r: next((l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l), "")
    for ctx in (65536, 131072):
        ok = rund("w_ok", ctx)
        check("free commit is tight" not in ok["stderr"] and "not starting" not in ok["stderr"], f"27B at {ctx}: 40 GB free commit of 48, started as planned")
        t = rund("w_tight", ctx)
        check("GPU plan" not in t["stderr"], f"27B at {ctx}: the old fixed-4-GiB cap is not applied on top (the layout is cut once)")
        check(f"-c {ctx}" in cl(t), f"27B at {ctx}: 17 GB free commit of 48, context stays {ctx}")
        check(("free commit is tight" in t["stderr"]) or ("not starting" in t["stderr"]), f"27B at {ctx}: 17 GB free commit of 48 changes the plan or refuses ({(t['stderr'].splitlines() or [''])[-1][:150]})")
        fl = rund("w_full", ctx)
        check("not starting: this model at this context needs" in fl["stderr"], f"27B at {ctx}: 9 GB free commit of 48 is refused")
    t = rund("w_tight", 131072, ["--exact"])
    check("-ctk q8_0" not in cl(t), "27B 128k --exact: the q8_0 KV cache is not used to save commit")

print("launcher: the guard on a fake process")
class FakeProc:
    def __init__(self): self.alive, self.terminated = True, False
    def poll(self): return None if self.alive else 0
    def terminate(self): self.terminated, self.alive = True, False
said, saved_say = [], mc.say
mc.say = lambda m, err=False: said.append(m)
try:
    seq = iter([20e9, 5e9, 1.5e9, 1.4e9, 1.3e9])
    saved_w, saved_win, saved_mi = mc.WINDOWS, mc.win_commit, mc.meminfo_available
    mc.WINDOWS, mc.win_commit = True, lambda: (48e9, 20e9)
    p = FakeProc()
    g = mc.start_commit_guard(p, {}, probe=lambda: next(seq, 1e9))
    check(g is not None and g.soft == cg.soft_floor(48e9) and g.hard == cg.HARD_FLOOR, "Windows guard: soft line is max(6 GB, 12.5 % of the limit), hard line 2 GB")
    g.stopped = None
    g.stop_fn("x"); check(p.terminated, "the guard's stop ends the process (terminate)")
    check(mc.start_commit_guard(FakeProc(), {"MOE_CACHE_COMMIT_GUARD": "off"}) is None, "NJAE_COMMIT_GUARD=off: no guard")
    mc.WINDOWS = False
    mc.meminfo_available = lambda: 10e9
    g2 = mc.start_commit_guard(FakeProc(), {})
    check(g2 is not None and g2.label == "available memory" and g2.hard == GIB and g2.mode == "warn", "Linux guard watches MemAvailable with a 1 GiB hard floor and only warns by default")
    g3 = mc.start_commit_guard(FakeProc(), {"MOE_CACHE_COMMIT_GUARD": "stop"})
    check(g3 is not None and g3.mode == "stop", "Linux: NJAE_COMMIT_GUARD=stop turns the stop on")
    mc.WINDOWS = True
    check(mc.start_commit_guard(FakeProc(), {}, probe=lambda: 50e9).mode == "stop", "Windows: stop is the default")
    said.clear()
    r = Rig([5e9, 1.9e9, 1.8e9])
    [r.step() for _ in range(3)]
    mc.say_exit(1, {"guard": r.g, "ready": True, "last": ""}, False)
    check(any("stopped by the memory guard" in m for m in said) and not any("exited" in m for m in said), "say_exit: a guard stop is named as such, not as a crash")
    said.clear()
    r = Rig([5e9, 4e9]); [r.step() for _ in range(2)]
    mc.say_exit(0, {"guard": r.g, "ready": True, "last": ""}, False)
    check(any("lowest free commit seen" in m and "4.0 GB" in m for m in said), "say_exit: the lowest free commit seen is reported when it went under the warning line (calibration data)")
    said.clear()
    mc.win_commit = lambda: (None, None)
    mc.WINDOWS = True
    check(mc.start_commit_guard(FakeProc(), {}) is None and any("memory guard is off" in m for m in said), "no commit figure: the guard says it is off")
    # the stop runs with free commit under the hard floor: the profile save may hold it up for GUARD_SAVE_WAIT_S at most (it was 10 s), then llama-server is ended
    # (test from the outside review of 7c3d024: through start_commit_guard's own stop closure; the function-level cases are above)
    mc.win_commit = lambda: (48e9, 20e9)
    waits, saved_save = [], mc.win_request_save
    mc.win_request_save = lambda pid, path, timeout=60.0, proc=None: waits.append(timeout) or False
    try:
        p4 = FakeProc(); p4.pid = 4242
        g4 = mc.start_commit_guard(p4, {"MOE_CACHE_PROFILE": "x.usage"}, probe=lambda: 50e9)
        g4.stop_fn("x")
        check(waits == [mc.GUARD_SAVE_WAIT_S] and mc.GUARD_SAVE_WAIT_S <= 2.0, f"the guard's stop (its real closure) waits at most {mc.GUARD_SAVE_WAIT_S} s for the profile save (asked: {waits})")
        check(p4.terminated, "the guard's stop ends the process after the short save wait, also when the save did not finish")
        waits.clear(); p5 = FakeProc(); p5.pid = 4243
        g5 = mc.start_commit_guard(p5, {"MOE_CACHE_PROFILE": "x.usage"}, probe=lambda: 0.5e9)
        g5.last_free = 0.5e9
        g5.stop_fn("x")
        check(waits == [] and p5.terminated, "the real closure: free commit under half the hard floor (0.5 GB of 2): no save at all, terminated at once")
    finally:
        mc.win_request_save = saved_save
finally:
    mc.say, mc.WINDOWS, mc.win_commit, mc.meminfo_available = saved_say, saved_w, saved_win, saved_mi

# --- LAUNCHER-1145: the RAM note (read-only, rate limited) ---
GB = 1e9
check(cg.ram_note_state(13.1 * GB, 1.8 * GB, 31.2 * GB) and cg.ram_note_state(13.2 * GB, 2.8 * GB, 31.2 * GB), "ram note: t845 (13.1 GB held, 1.8 GB available of 31.2) and the 27B at 128k (2.8 GB available) both trip it")
check(not cg.ram_note_state(13.1 * GB, 9.0 * GB, 31.2 * GB) and not cg.ram_note_state(2.0 * GB, 1.0 * GB, 31.2 * GB) and not cg.ram_note_state(None, 1.0 * GB, 31.2 * GB) and not cg.ram_note_state(13 * GB, None, 31.2 * GB),
      "ram note: plenty available, a small server (it is not the one holding the RAM) or a missing figure: no note")
check(cg.ram_note_state(8 * GB, 1.5 * GB, 16 * GB) and not cg.ram_note_state(8 * GB, 3.5 * GB, 16 * GB), "ram note: a 16 GB machine: the line is max(3 GiB, 10 %)")
check("holds 13.1 GB of RAM" in cg.ram_note_line(13.1 * GB, 1.2 * GB, 31.2 * GB) and "available 1.2 GB" in cg.ram_note_line(13.1 * GB, 1.2 * GB, 31.2 * GB) and cg.ram_note_line(1, 1, 2).startswith("njae: warning: ")
      and "nothing was stopped" in cg.ram_note_line(1, 1, 2), "ram note: one plain line, a 'njae: warning:' line (the Monitor and the page lift those)")
clock = [0.0]; said = []; samples = [(13.1 * GB, 1.8 * GB, 31.2 * GB)]
rn = cg.RamNote(lambda: samples[0], said.append, repeat=cg.RAM_NOTE_REPEAT_S, clock=lambda: clock[0])
check(rn.poll() is True and len(said) == 1, "ram note: the first sample over the line says it")
for t in (10, 20, 300, 600, 1799):
    clock[0] = t
    check(rn.poll() is False, f"ram note: rate limit, nothing at {t} s")
clock[0] = 1801
check(rn.poll() is True and len(said) == 2, "ram note: again after 30 minutes while it still holds")
samples[0] = (13.1 * GB, 3.4 * GB, 31.2 * GB); clock[0] = 2000
check(rn.poll() is False and len(said) == 2, "ram note: eased a little (not 1 GB over the line): still quiet and not re-armed")
samples[0] = (13.1 * GB, 5.0 * GB, 31.2 * GB); clock[0] = 2010
rn.poll()
samples[0] = (13.1 * GB, 1.5 * GB, 31.2 * GB); clock[0] = 2020
check(rn.poll() is True and len(said) == 3, "ram note: recovered (1 GB over the line) and squeezed again: says it again at once")
rn2 = cg.RamNote(lambda: 1 / 0, said.append)
check(rn2.poll() is False and cg.RamNote(lambda: None, said.append).poll() is False, "ram note: a failing or empty probe says nothing and never raises")
check(not hasattr(rn, "stop_fn") and not hasattr(rn, "stop"), "ram note: read-only: the note has no stop function, it only says a line")
# Flash-Next (2 shards): shard 2 is ONE tensor, the 28.8 GB n-gram table; it never goes on the GPU, so it must not count as GPU weights (PC refusal 2026-11-13: 34.8 GB "GPU buffers")
import gguf_plan as _gp
_fake = {"/m/fn-00001-of-00002.gguf": [("token_embd.weight", int(0.27e9))] + [(f"blk.{l}.ffn_{k}_exps.weight", int(0.49e9)) for l in range(48) for k in ("up", "down", "gate")] + [("blk.0.attn_q.weight", int(4e9))],
         "/m/fn-00002-of-00002.gguf": [("per_layer_token_embd.weight", int(28.8e9))]}
_save = (_gp.shards, _gp.read_tensors)
_gp.shards = lambda path: sorted(_fake)
_gp.read_tensors = lambda path: list(_fake[path])
try:
    ft = cg.facts_from_model("/m/fn-00001-of-00002.gguf")
finally:
    _gp.shards, _gp.read_tensors = _save
ee = cg.estimate(ft, dict(ctx=32768, kv_q8=True, ub=4096, n_cpu_moe=44, cache_ram_mib=2048, fit=False))
check(ee["gpu_total"] < 20 * GB, f"two-shard model with a 28.8 GB n-gram table: GPU buffers {ee['gpu_total'] / GB:.1f} GB with 44 of 48 layers' experts on the CPU, not 34.8 (the table is not GPU weights)")
_L = dict(ctx=32768, kv_q8=True, ub=4096, n_cpu_moe=44, cache_ram_mib=2048, fit=False)
_dd = cg.decide(ft, _L, 44.2e9, 79.1e9, locked={"ub", "kv", "cache", "weights"})
check(_dd["ok"] and not _dd["steps"], f"the PC's figures (44.2 GB free of 79.1): decide() starts the plan as planned ({_dd['est']['total'] / GB:.1f} GB estimate)")
_ec = cg.estimate(ft, dict(_L, copy_weights=True))
check(_ec["copied_weights"] > 28.8e9 and _ec["gpu_total"] < 20 * GB, f"copied weights (--load-mode none): the n-gram table lands in copied_weights ({_ec['copied_weights'] / GB:.1f} GB), not in the GPU buffers ({_ec['gpu_total'] / GB:.1f} GB)")
# LAUNCHER-1163: -ot per_layer_token_embd=<GPU buffer> puts the table on the GPU: it counts as GPU weights then
check(cg.table_on_gpu(["-ot", "per_layer_token_embd=CUDA0"]) and cg.table_on_gpu(["--override-tensor", "blk\\.1\\.ffn=CPU,per_layer_token_embd\\.weight=Vulkan0"])
      and cg.table_on_gpu(["--override-tensor=per_layer=CUDA0"]), "-ot naming the table with a GPU buffer is read (also several rules, also --override-tensor=)")
check(not cg.table_on_gpu(["-ot", "per_layer_token_embd=CPU"]) and not cg.table_on_gpu(["-ot", "blk\\.1\\.ffn_up=CUDA0"]) and not cg.table_on_gpu(["-c", "8192"])
      and not cg.table_on_gpu(["-ot", "per_layer_token_embd=CPU,per_layer_token_embd=CUDA0"]) and not cg.table_on_gpu(["-ot", "[=CUDA0"]), "-ot to CPU, an unrelated rule, no -ot, a first CPU rule and a broken regex: the table stays on the host")
check(cg.table_on_gpu(["-ot", "per_layer_token_embd=CUDA0,.*=CPU"]) and not cg.table_on_gpu(["-ot", ".*=CPU,per_layer_token_embd=CUDA0"]), "-ot: the FIRST matching rule wins, as in llama.cpp")
_Lg = cg.layout_from_cmd(["llama-server", "-c", "32768", "-ot", "per_layer_token_embd=CUDA0", "--n-cpu-moe", "44"], [], ft)
check(_Lg["table_on_gpu"], "layout_from_cmd carries table_on_gpu")
_eg = cg.estimate(ft, dict(_L, table_on_gpu=True))
check(abs((_eg["gpu_total"] - ee["gpu_total"]) - 28.8e9) < 0.1e9 and _eg["gpu_weights"] > ee["gpu_weights"] + 28e9, f"table on the GPU: GPU buffers {ee['gpu_total'] / GB:.1f} -> {_eg['gpu_total'] / GB:.1f} GB (+28.8)")
print("FAIL" if fails else "all ok")
sys.exit(1 if fails else 0)
# ==== end: commit_guard_test ====
# ==== case: load_mode_test ====
#!/usr/bin/env python3
"""load_mode_test (LAUNCHER-1133 follow-up, prepared not merged): a dense model that does not fit the GPU keeps mmap, unless the RAM the server may use is under the model file
plus 4 GiB: then --load-mode none. Fake machine and a sparse file, no model."""
import os, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

FAILS = []
GIB = 2 ** 30


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


class M:
    def __init__(self, windows=True, avail=20 * GIB, total=32 * GIB, cap=28 * GIB):
        self.windows, self.avail, self.total, self.cap = windows, avail, total, cap

    def mem_for_server(self, ram): return self.avail

    def mem_total(self): return self.total

    def mem_cap(self): return self.cap


d = tempfile.mkdtemp()
f = os.path.join(d, "m.gguf")
open(f, "wb").close()
FAKE_SIZE = {f: int(13.5 * GIB)}                       # sizes are faked (a sparse file is not sparse on a Windows runner: 40 GiB failed with "No space left")
_real_getsize = os.path.getsize
os.path.getsize = lambda p: FAKE_SIZE[p] if p in FAKE_SIZE else _real_getsize(p)
A = lambda **k: types.SimpleNamespace(**{"exact": False, "stock": False, "ram": None, **k})
cmd = ["llama-server", "-m", f, "--load-mode", "mmap"]
r = lambda m=M(), a=None, c=cmd, e=(), mod=f, sp=5.0: mc.load_mode_low_ram(a or A(), c, list(e), m, mod, sp)

why = r(M(avail=14 * GIB))
check(why and "13.5 GiB" in why and "14.0 GiB of RAM is available" in why and "stage about 8.5 GiB" in why and "--load-mode none" in why and "5.0 GiB stays in RAM" in why, f"14 GiB available for a 13.5 GiB file: none, and the note says the figures ({why and why[:80]})")
check(r(M(avail=16 * GIB)) is not None and r(M(avail=17 * GIB)) is None and r(M(avail=19 * GIB)) is None, "critic L3 (the default): staging 8.5 GiB + 2 x 4 reserve = 16.5: 16 GiB available -> none, 17 and 19 -> mmap (the whole-file rule is off by default)")
check(r(M(windows=False, avail=1 * GIB)) is None, "Linux: mmap stays (page cache serves it, no spike measured)")
check(r(M(avail=14 * GIB), A(exact=True)) is None and r(M(avail=14 * GIB), A(stock=True)) is None, "--exact and --stock: nothing changed")
check(r(M(avail=14 * GIB), e=["--load-mode", "mmap"]) is None and r(M(avail=14 * GIB), e=["--no-mmap"]) is None and r(M(avail=14 * GIB), e=["-lm=none"]) is None, "a load flag of your own: kept")
check(r(M(avail=14 * GIB), c=cmd + ["-ot", "x"]) is None and r(M(avail=14 * GIB), c=cmd + ["-ngl", "0"]) is None, "-ot or -ngl 0 (FFN in RAM / CPU-only plans): mmap stays")
check(r(M(avail=14 * GIB), mod=os.path.join(d, "missing.gguf")) is None and r(M(avail=None)) is None and r(M(avail=14 * GIB), sp=None) is None, "unreadable file, unknown RAM or unknown spill: mmap stays (no guess)")
# critic R1: a file much bigger than the RAM keeps mmap (none would copy the spilled part into private memory)
big = os.path.join(d, "big.gguf")
open(big, "wb").close()
FAKE_SIZE[big] = 40 * GIB
check(r(M(avail=14 * GIB), mod=big, sp=26.0) is None, "R1: 40 GiB file, 14 GiB available, 26 GiB would stay in RAM: mmap stays (the spill + reserve does not fit)")
check(r(M(avail=30 * GIB), mod=big, sp=8.0) is not None, "40 GiB file, 30 GiB available, 8 GiB stays in RAM: none")
# critic R4: the reserve is what the machine keeps free (RAM minus mem_cap), not a fixed 4 GiB, on a bigger machine
m64 = M(avail=19 * GIB, total=64 * GIB, cap=56 * GIB)
check(r(m64) is not None and r(M(avail=20 * GIB, total=32 * GIB, cap=28 * GIB)) is None, "R4: 13.5 GiB file: 19 GiB available on the 64 GiB machine (8 GiB reserve) -> none; 20 GiB on a 32 GiB machine (4 GiB reserve) -> mmap")
check("8.0 GiB the machine keeps free" in r(m64) and "available to the server" in r(m64), "the note names the margin and says 'available to the server' (R4, R6)")
# MMAP-SPIKE (opt-in, MOE_CACHE_MMAP_SPIKE=1; critic 2026-11-17: a default change needs the owner, and `none` is not measured at a 5-9 GiB spill): the whole file plus the prompt cache against the reserve
E2 = ["--cache-ram", "2048"]                     # command_stage has put the launcher's own value there
os.environ[mc.MMAP_SPIKE_ENV] = "1"
check(r(M(avail=19 * GIB), e=E2) is not None and r(M(avail=20 * GIB), e=E2) is None and r(M(avail=18 * GIB), e=E2) is not None, "opt-in on: the whole file 13.5 + prompt cache 2 + reserve 4 = 19.5: 19 GiB available -> none, 20 -> mmap")
check(mc.mmap_working_set_short(13.3, 17.4, 2.0, 4.0) and not mc.mmap_working_set_short(13.3, 20.0, 2.0, 4.0), "mmap_working_set_short: 13.3 file + 2 prompt cache + 4 reserve = 19.3 GiB: 17.4 short, 20 not")
pcg = mc.prompt_cache_gib
check(pcg(["--cache-ram", "512"]) == 0.5 and pcg(["--cache-ram", "2048"]) == 2.0 and pcg(["-cram", "1024"]) == 1.0, "prompt cache GiB: the --cache-ram MiB in the command")
check(pcg(["--cache-ram", "0"]) == 0.0, "critic fix 4: --cache-ram 0 is OFF (0 GiB), not 2")
check(pcg(["--cache-ram", "-1"]) == 8.0 and pcg([]) == 8.0, "-1 (no limit) and no flag count as llama's own 8 GiB")
check(mc.cram_gib("0", 0.0) == 0.0 and mc.cram_gib(None, 0.0) == 0.0 and mc.cram_gib("-1", 0.0) == 8.0 and mc.cram_gib("2048", 0.0) == 2.0, "one parser: load_mode_cache_none shares it (missing flag stays 0 there)")
pcw = r(M(avail=17.4 * GIB, total=31.1 * GIB, cap=27.1 * GIB), e=E2, mod=f, sp=9.0)          # large spill: stage 4.5 + 8 = 12.5 fits, the old rule kept mmap
check(pcw and "whole 13.5 GiB file" in pcw and "--load-mode none" in pcw and "NJAE_MMAP_SPIKE=1" in pcw and "chain" not in pcw and "guard" not in pcw and "1.2 GB" not in pcw, "large spill, 17.4 GiB available: the staging rule kept mmap; the working-set rule (opt-in) picks none, says so, no internal words, no unrecorded incident")
check(r(M(avail=24 * GIB, total=31.1 * GIB, cap=27.1 * GIB), e=E2, mod=f, sp=9.0) is None, "24 GiB available: mmap stays")
mw = M(avail=17.6 * GIB, total=31.1 * GIB, cap=27.1 * GIB)
check(r(mw, e=["--cache-ram", "0"], mod=f, sp=9.0) is None and r(mw, e=E2, mod=f, sp=9.0) is not None and r(mw, e=["--cache-ram", "-1"], mod=f, sp=9.0) is not None, "--cache-ram 0 counts 0 (13.5 + 4 = 17.5 fits 17.6: mmap), 2048 and -1 count more (none)")
# critic fix 8: the RAM available now (not clipped at mem_cap, which already holds the reserve) and every shard
class MU(M):
    def mem_available(self): return 40 * GIB
check(r(MU(avail=17.6 * GIB), e=E2, mod=f, sp=9.0) is None, "fix 8: a machine with 40 GiB available (the server's figure clipped to 17.6) does not take the reserve twice: mmap stays")
sh = [os.path.join(d, f"s-0000{i}-of-00002.gguf") for i in (1, 2)]
for x in sh:
    open(x, "wb").close(); FAKE_SIZE[x] = int(7 * GIB)
check(mc.model_file_bytes(sh[0]) == 14 * GIB and mc.model_file_bytes(f) == int(13.5 * GIB), "fix 8: a split GGUF counts every shard, a single file its own size")
check(r(M(avail=19 * GIB), e=E2, mod=sh[0], sp=9.0) is not None and r(M(avail=20.5 * GIB), e=E2, mod=sh[0], sp=9.0) is None, "fix 8: 14 GiB in two shards: the whole-file rule sees 14, not 7")
del os.environ[mc.MMAP_SPIKE_ENV]
check(r(M(avail=17.4 * GIB, total=31.1 * GIB, cap=27.1 * GIB), e=E2, mod=f, sp=9.0) is None, "opt-in off (default): the same plan keeps mmap")
# the PC case through the real command_stage (main's request, 2026-11-12): dense, the planner says "does not fit", 12 GiB available for a 13.5 GiB file
import contextlib, io
class PCMachine(mc.Machine):
    windows = True
    def __init__(self, avail): self.avail = avail
    def mem_total(self): return 32 * GIB
    def mem_cap(self): return 28 * GIB
    def mem_for_server(self, ram): return self.avail
    def mem_available(self): return self.avail
    def run(self, cmd, **kw): return types.SimpleNamespace(returncode=0, stdout="--fit-target\n", stderr="")


def stage(avail, fits, extra=(), windows=True, args=(), over=5.0):
    a, ex, _ = mc.parse_server([f, "--no-pin", *args])
    saved = (mc.dense_gpu_fit_pair, mc.dense_ffn_override)
    mc.dense_gpu_fit_pair = lambda *x, **k: [{"fits": fits, "over_gib": 0.0 if fits else over}] * 4
    mc.dense_ffn_override = lambda *x, **k: None
    m = PCMachine(avail); m.windows = windows
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            cmd, _ = mc.command_stage(a, "llama-server", f, 65536, 8080, "0", list(extra), [], None, True, "preload", "p", m)
    finally:
        mc.dense_gpu_fit_pair, mc.dense_ffn_override = saved
    return cmd[cmd.index("--load-mode") + 1], out.getvalue()


mode, say = stage(12 * GIB, fits=False)
check(mode == "none" and "13.5 GiB" in say and "12.0 GiB of RAM is available" in say, f"low RAM through command_stage: dense, does not fit (5 GiB stays), 12 GiB available -> --load-mode none with the plain line ({mode})")
mode, say = stage(30 * GIB, fits=False)
check(mode == "mmap" and "load-mode none" not in say, f"does not fit, 30 GiB available -> mmap stays ({mode})")
mode, say = stage(12 * GIB, fits=True)
check(mode == "none" and "fits fully on the GPU" in say and "less than the file" not in say, f"fits fully -> the older rule (LAUNCHER-1065) decides, not the new one ({mode})")
mode, say = stage(12 * GIB, fits=False, extra=["--load-mode", "mmap"])
check(mode == "mmap" and "less than the file" not in say, f"a --load-mode of your own after -- is kept ({mode})")
mode, say = stage(12 * GIB, fits=False, windows=False)
check(mode == "mmap", f"Linux: mmap stays ({mode})")
mode, say = stage(12 * GIB, fits=False, args=["--exact"])
check(mode == "mmap", f"--exact: mmap stays ({mode})")
mode, say = stage(14 * GIB, fits=False, over=26.0)
check(mode == "mmap", f"plan level, R1: the planner says 26 GiB would stay in RAM, 14 GiB available -> mmap ({mode})")
mode, say = stage(12 * GIB, fits=False, extra=["-ot", "x"])
check(mode == "mmap", f"plan level: -ot in the command (FFN-in-RAM plan) -> no NameError, mmap stays ({mode})")
# chain's rn038_loadcheck28b (28b80a9, 2026-11-13): 27B, planner 0.7 GiB over, 19 GB available, apps open: mmap staged ~11.5 GB through RAM and the guard stopped the load
mode, say = stage(19 * GIB, fits=False, over=0.7)
check(mode == "none" and "takes almost all" in say and "0.7 GiB stays in RAM" in say, f"the PC case through command_stage: small spill (0.7 GiB), 19 GiB available -> --load-mode none ({mode})")
mode, say = stage(30 * GIB, fits=False, over=4.0)
check(mode == "mmap", f"a spill over 3 GiB with plenty of RAM keeps mmap ({mode})")
check(r(M(avail=30 * GIB), sp=3.0) is not None and r(M(avail=30 * GIB), sp=3.1) is None, "the small-spill limit is 3 GiB (13.5 GiB file: 25 % = 3.4)")
smallf = os.path.join(d, "small.gguf"); open(smallf, "wb").close(); FAKE_SIZE[smallf] = 4 * GIB
check(r(M(avail=30 * GIB), mod=smallf, sp=1.5) is None and r(M(avail=30 * GIB), mod=smallf, sp=0.9) is not None, "and at most 25 % of the file (4 GiB file: 1.0)")
mode, say = stage(19 * GIB, fits=False, over=0.7, windows=False)
check(mode == "mmap", f"Linux: mmap stays ({mode})")
mode, say = stage(19 * GIB, fits=False, over=0.7, extra=["--load-mode", "mmap"])
check(mode == "mmap" and "takes almost all" not in say, f"a --load-mode of your own: kept ({mode})")
# critic L2: the commit check must not turn the launcher's own --load-mode none back into mmap
mode, say = stage(19 * GIB, fits=False, over=0.7)
check(mode == "none" and mc.LOAD_NONE_BY_RULE[0] is True, "the rule's own none is marked for the commit check")
mode, say = stage(30 * GIB, fits=False, over=4.0)
check(mode == "mmap" and mc.LOAD_NONE_BY_RULE[0] is False, "mmap: not marked")
# critic fix 6: Windows, dense, the planner's spill (9 GiB at 128k), 17.4 GiB available, the launcher's own --cache-ram 2048, through command_stage
mode, say = stage(17.4 * GIB, fits=False, over=9.0, extra=["--cache-ram", "2048"])
check(mode == "mmap" and "whole" not in say, f"command_stage, default: Windows dense + 9 GiB spill, 17.4 GiB available -> mmap stays ({mode})")
os.environ[mc.MMAP_SPIKE_ENV] = "1"
try:
    mode, say = stage(17.4 * GIB, fits=False, over=9.0, extra=["--cache-ram", "2048"])
    check(mode == "none" and "whole 13.5 GiB file" in say and "NJAE_MMAP_SPIKE=1" in say and "chain" not in say and "guard" not in say and mc.LOAD_NONE_BY_RULE[0] is True, f"command_stage, opt-in: -> none, the plain line, marked for the commit check ({mode})")
    mode, say = stage(20 * GIB, fits=False, over=9.0, extra=["--cache-ram", "0"])
    check(mode == "mmap", f"command_stage, opt-in, prompt cache off, 20 GiB available: mmap ({mode})")
    mode, say = stage(17.4 * GIB, fits=False, over=9.0, extra=["--cache-ram", "2048"], windows=False)
    check(mode == "mmap", f"command_stage, opt-in, Linux: mmap ({mode})")
    mode, say = stage(17.4 * GIB, fits=False, over=9.0, extra=["--cache-ram", "2048"], args=["--exact"])
    check(mode == "mmap", f"command_stage, opt-in, --exact: mmap ({mode})")
finally:
    del os.environ[mc.MMAP_SPIKE_ENV]
print("load mode test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
# ==== end: load_mode_test ====
# ==== case: env_block_test ====
#!/usr/bin/env python3
"""env_block_test (BENCH-1150): the environment block every published number carries ("measured on a working desktop"): RAM total / in use / njae / the rest /
five biggest programs, VRAM per process with the spill, free commit, sampled at start, peak and end. Fake probe, fake gputaskman JSON (the shape of the real
`gtm --json`), chain's .gtm.jsonl lines, the Sampler end to end, the one-line text, and the places that print it (card lines, RESULTS section, claim show, board).
On the real machine: gputaskman is read when installed, and the real probe's commit_free runs (Windows CI exercises the ctypes call)."""
import contextlib, copy, glob, io, json, os, shutil, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache_record as rr  # noqa: E402
import moe_cache_claims as cc  # noqa: E402

FAILS = []
NR = rr.NR
G = 2 ** 30


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


# gputaskman --json, the fields the block reads (real shape: system.ram bytes, system.top_ram [pid, name, rss], processes [pid, name, vram_bytes, shared_bytes])
SERVER, LAUNCHER = 4000, 3999


def gtm(used_gb=22.0, mc_vram=10.9, spill=0.4):
    return {"vram_total": int(16 * G), "shared_is_spill": True,
            "system": {"ram": {"total": int(31.2 * G), "used": int(used_gb * G), "available": int((31.2 - used_gb) * G)},
                       "top_ram": [{"pid": SERVER, "name": "llama-server.exe", "rss": int(8.9 * G)}, {"pid": LAUNCHER, "name": "python.exe", "rss": int(0.1 * G)},
                                   {"pid": 11, "name": "Claude.exe", "rss": int(0.5 * G)}, {"pid": 12, "name": "Claude.exe", "rss": int(0.3 * G)},
                                   {"pid": 13, "name": "Dia.exe", "rss": int(0.4 * G)}, {"pid": 14, "name": "Code.exe", "rss": int(0.3 * G)},
                                   {"pid": 15, "name": "MsMpEng.exe", "rss": int(0.2 * G)}, {"pid": 16, "name": "Teams.exe", "rss": int(0.1 * G)}]},
            "processes": [{"pid": SERVER, "name": "llama-server.exe", "vram_bytes": int(mc_vram * G), "shared_bytes": int(spill * G)},
                          {"pid": 21, "name": "dwm.exe", "vram_bytes": int(1.2 * G), "shared_bytes": 0}, {"pid": 11, "name": "Claude.exe", "vram_bytes": int(0.4 * G), "shared_bytes": 0},
                          {"pid": 22, "name": "Dia.exe", "vram_bytes": None, "vram_inferred_bytes": int(0.2 * G), "shared_bytes": None}]}


class FakeProbe:
    os_name = "windows"
    ncpu = 4

    def __init__(self, used_gb=22.0):
        self.used = used_gb

    def tree(self, pid): return [SERVER, LAUNCHER]

    def proc(self, pids): return {"rss": int(9.0 * G), "private": int(5 * G), "cpu_s": 1.0, "hwm": 0}

    def mem(self): return {"total": int(31.2 * G), "available": int((31.2 - self.used) * G)}

    def vram(self, pids): return 12 * 1024, 10 * 1024, "fake counters"

    def commit_free(self): return int(7.5 * G)

    def sys_cpu(self): return (1.0, 2.0)


# ---- 1. the snapshot from gputaskman
s = rr.env_snapshot(FakeProbe(), {SERVER, LAUNCHER}, gtm(), 3.0)
check(s["ram_total_gb"] == 31.2 and s["ram_used_total_gb"] == 22.0 and s["ram_moe_cache_gb"] == 9.0 and s["ram_rest_of_system_gb"] == 13.0,
      f"RAM: total 31.2, in use 22.0, njae 9.0 (the server tree's working set), rest 13.0 ({s['ram_total_gb']}, {s['ram_used_total_gb']}, {s['ram_moe_cache_gb']}, {s['ram_rest_of_system_gb']})")
check(s["top_programs"] == [["Claude", 0.8], ["Dia", 0.4], ["Code", 0.3], ["MsMpEng", 0.2], ["Teams", 0.1]],
      f"top programs: one program's processes added up, .exe dropped, our own server and launcher left out ({s['top_programs']})")
check(s["vram_total_gb"] == 16.0 and s["vram_per_process"][0] == ["moe-cache", 10.9, 0.4], f"VRAM: njae first with its spill ({s['vram_per_process'][0]})")
check(s["vram_per_process"][1:] == [["dwm", 1.2, 0.0], ["Claude", 0.4, 0.0], ["Dia", 0.2, NR]], f"VRAM: others by size, an inferred figure used when vram_bytes is missing, no spill figure = not recorded ({s['vram_per_process'][1:]})")
check(s["commit_free_gb"] == 7.5 and s["source"].startswith("gputaskman"), f"commit free and the source named ({s['commit_free_gb']}, {s['source']})")
check(not rr.validate(s, {**json.load(open(os.path.join(HERE, "..", "docs", "reference", "bench-record.schema.json")))["$defs"]["environment"], "$defs": json.load(open(os.path.join(HERE, "..", "docs", "reference", "bench-record.schema.json")))["$defs"]}),
      "the snapshot validates against the schema's environment definition")

# ---- 2. no gputaskman: own counters, and what is not known says "not recorded"
s2 = rr.env_snapshot(FakeProbe(), {SERVER, LAUNCHER}, None, 1.0)
check(s2["ram_used_total_gb"] == 22.0 and s2["ram_moe_cache_gb"] == 9.0 and s2["top_programs"] == NR and s2["vram_total_gb"] == NR, f"Windows without gputaskman: totals from the counters, programs and card size 'not recorded' ({s2['top_programs']})")
check(s2["vram_per_process"] == [["moe-cache", 10.0, NR], ["other programs", 2.0, NR]] and s2["source"] == "own counters (no gputaskman)", f"VRAM from the counters: njae and the rest ({s2['vram_per_process']})")
lp = FakeProbe(); lp.os_name = "linux"
files = {"/proc/10/status": "VmRSS:\t 2097152 kB\n", "/proc/10/comm": "firefox\n", "/proc/11/status": "VmRSS:\t 1048576 kB\n", "/proc/11/comm": "firefox\n",
         "/proc/%d/status" % SERVER: "VmRSS:\t 9437184 kB\n", "/proc/%d/comm" % SERVER: "llama-server\n"}
sv = (rr.READ, rr.GLOB)
rr.READ = lambda p: files.get(p, "")
rr.GLOB = lambda pat: sorted(k for k in files if k.endswith("/status")) if pat.endswith("/status") else []
s3 = rr.env_snapshot(lp, {SERVER, LAUNCHER}, None, 1.0)
rr.READ, rr.GLOB = sv
check(s3["top_programs"] == [["firefox", 3.0]] and "programs" in s3["source"], f"Linux without gputaskman: programs from /proc, the server left out ({s3['top_programs']}, {s3['source']})")
broken = FakeProbe(); broken.mem = lambda: {"total": None, "available": None}
s4 = rr.env_snapshot(broken, {SERVER}, None, 0)
check(s4["ram_total_gb"] == NR and s4["ram_used_total_gb"] == NR and s4["ram_rest_of_system_gb"] == NR, "no RAM counter at all: 'not recorded', no exception")

# ---- 3. start / peak / end
tr = rr.EnvTrack()
check(tr.block() == NR, "no sample: the block is 'not recorded'")
for u, t in ((20.0, 0.0), (26.5, 10.0), (21.0, 20.0)):
    tr.add(rr.env_snapshot(FakeProbe(u), {SERVER}, gtm(u), t))
b = tr.block()
check(b["ram_used_total_gb"] == 26.5 and b["sampled_at"]["start"]["ram_used_total_gb"] == 20.0 and b["sampled_at"]["peak"]["t_s"] == 10.0 and b["sampled_at"]["end"]["ram_used_total_gb"] == 21.0 and b["samples"] == 3,
      f"the block is the peak snapshot (26.5 GB in use) with start 20.0 and end 21.0 in sampled_at ({b['ram_used_total_gb']})")

# ---- 4. the Sampler end to end (fake probe, fake gputaskman): start, at least one more, end
saved = (rr.read_gtm, rr.find_gtm)
rr.read_gtm = lambda exe, timeout=25: gtm(24.0)
smp = rr.Sampler(SERVER, pr=FakeProbe(24.0), interval=0.05, vram_interval=0.05, env_every=0.1, gtm="fake-gtm")
smp.start(); time.sleep(0.45); res = smp.stop()
rr.read_gtm, rr.find_gtm = saved
e = res.get("environment")
check(isinstance(e, dict) and e["samples"] >= 3 and e["sampled_at"]["start"]["t_s"] <= e["sampled_at"]["end"]["t_s"] and e["ram_moe_cache_gb"] == 9.0, f"Sampler result carries the environment block ({e and e['samples']} samples)")
smp = rr.Sampler(SERVER, pr=FakeProbe(), interval=0.05, vram_interval=0.05, env_every=None)
smp.start(); time.sleep(0.15); res = smp.stop()
check("environment" not in res, "env_every=None switches the block off (nothing in the result)")
run = rr.run_entry("moe-cache", 1, {"decode_tps": 50.0, "prompt_tps": 900.0}, {**res, "environment": b})
check(run["environment"] == b, "run_entry keeps the block on the run")
check(not rr.validate({"environment": b}, {"type": "object", "properties": {"environment": {"$ref": "#/$defs/environment"}}, "$defs": json.load(open(os.path.join(HERE, "..", "docs", "reference", "bench-record.schema.json")))["$defs"]}),
      "the run's block validates against the schema")

# ---- 5. the one line (the owner's example, with the figures of this fake)
line = rr.env_line(rr.EnvTrack().block() if False else b)
check(line == "working desktop (at peak): 31 GB RAM, njae 9.0 GB, other programs 17.5 GB (Claude 0.8, Dia 0.4, Code 0.3...), GPU: njae 10.9 GB (0.4 GB own shared GPU memory, includes pinned buffers), desktop 1.8 GB", f"the line (TOOLS-2041: our process's own shared figure): {line}")
check(rr.env_line(NR) is None and rr.env_line({"ram_total_gb": NR}) is None, "no block / no total: no line (never a made-up one)")
cut = {k: v for k, v in b.items() if k not in ("vram_per_process", "top_programs")}
check(rr.env_line(cut) == "working desktop (at peak): 31 GB RAM, njae 9.0 GB, other programs 17.5 GB", f"missing parts are left out, not guessed ({rr.env_line(cut)})")

# ---- 6. chain's gtm_sampler.ps1 lines -> the same block, per run window
def chain_line(t, used, tag="sample", g=None):
    return json.dumps({"t": t, "tag": tag, "used_ram_gb": used, "total_ram_gb": 31.2, "llama": [{"pid": SERVER, "name": "llama-server", "ws_gb": 9.0, "private_gb": 5.0}],
                       "top_ram": [{"pid": SERVER, "name": "llama-server", "ws_gb": 9.0}, {"pid": 11, "name": "Claude", "ws_gb": 0.5}, {"pid": 12, "name": "Claude", "ws_gb": 0.3}, {"pid": 13, "name": "Dia", "ws_gb": 0.4}],
                       "gputaskman": g})
lines = [chain_line("2026-11-13T01:00:00", 18.0, "start"), chain_line("2026-11-13T01:10:00", 25.0, g=gtm(25.0)), chain_line("2026-11-13T01:20:00", 20.0), chain_line("2026-11-13T02:30:00", 30.0, "end")]
cb = rr.env_from_lines(lines, "2026-11-13T01:00:00", "2026-11-13T01:30:00")
check(cb["samples"] == 3 and cb["ram_used_total_gb"] == 25.0 and cb["ram_moe_cache_gb"] == 9.0 and cb["vram_per_process"][0][0] == "moe-cache", f"chain lines: the run's time window only, peak = the 25 GB line ({cb['samples']}, {cb['ram_used_total_gb']})")
# TOOLS-2041 (rule 8; critic 45ee6d86 1a/1b/3): the PC's n0102margin2020 shape: card shared 0.462 GiB before our launch, 0.592 with our server up
def _gs(sh, own=None): g = {**gtm(25.0), "shared_used": int(sh * G)}; g["processes"] = [dict(p, shared_bytes=(None if own is None else int(own * G)) if p["pid"] == SERVER else p.get("shared_bytes")) for p in g["processes"]]; return g
_idle = json.dumps({"t": "2027-01-01T08:32:49", "tag": "sample", "used_ram_gb": 6.0, "total_ram_gb": 31.2, "llama": [], "top_ram": [], "gputaskman": _gs(0.462)})
_run = [chain_line("2027-01-01T08:34:05", 11.0, g=_gs(0.592)), chain_line("2027-01-01T08:36:00", 11.5, g=_gs(0.592))]
_ib = rr.env_from_lines([_idle] + _run, "2027-01-01T08:33:00", "2027-01-01T08:40:00")
check(_ib["gpu_shared_idle_gb"] == 0.46 and _ib["gpu_shared_peak_gb"] == 0.59 and _ib["gpu_shared_over_gb"] == 0.13 and _ib["gpu_shared_over_scope"] == "card",
      f"TOOLS-2041: no per-process figure: card-wide shared above the idle figure before launch ({_ib['gpu_shared_idle_gb']}, {_ib['gpu_shared_peak_gb']}, {_ib['gpu_shared_over_gb']})")
check("0.1 GB card-wide shared above idle, other programs included" in (rr.env_line(_ib) or ""), f"TOOLS-2041: the card-wide line says other programs are included ({rr.env_line(_ib)})")
_late = json.dumps({"t": "2027-01-01T08:34:30", "tag": "sample", "used_ram_gb": 6.0, "total_ram_gb": 31.2, "llama": [], "top_ram": [], "gputaskman": _gs(0.300)})
_nb = rr.env_from_lines(_run[:1] + [_late] + _run[1:], "2027-01-01T08:33:00", "2027-01-01T08:40:00")
check(_nb["gpu_shared_over_gb"] == NR and _nb["gpu_shared_idle_gb"] == NR and "no idle" in _nb["gpu_shared_over_basis"],
      f"TOOLS-2041 1a: a sample with none of our pids AFTER the launch is not an idle figure ({_nb['gpu_shared_idle_gb']}, {_nb['gpu_shared_over_gb']})")
check(rr.env_from_lines([_idle] + _run)["gpu_shared_over_gb"] == NR, "TOOLS-2041 1a: neither launch nor start given = no idle figure")
def _kits(ln): d = json.loads(ln); d["gpu_counters"] = {"llama_process_mib": [{"pid": SERVER, "shared_mib": None}]}; return json.dumps(d)      # our kits\ server listed
_other = [_kits(chain_line("2027-01-01T08:34:05", 11.0, g=_gs(0.592, own=0.10))), _kits(chain_line("2027-01-01T08:36:00", 11.5, g=_gs(1.900, own=0.12)))]
_ob = rr.env_from_lines([_idle] + _other, "2027-01-01T08:33:00")
check(_ob["gpu_shared_over_gb"] == 0.12 and _ob["gpu_shared_over_scope"] == "own" and "own shared GPU memory, includes pinned buffers" in rr.env_line(_ob) and "spill" not in rr.env_line(_ob),
      f"TOOLS-2041 1b: another program raising the card's shared memory to 1.9 GiB is not our spill: ours {_ob['gpu_shared_over_gb']} (card peak {_ob['gpu_shared_peak_gb']})")
_cl = json.loads(chain_line("2027-01-01T08:34:05", 11.0, g=_gs(0.592)))
_cl["llama"].append({"pid": 777, "name": "llama-server", "ws_gb": 3.0}); _cl["gpu_counters"] = {"llama_process_mib": [{"pid": SERVER, "shared_mib": 300.0}]}
for p in _cl["gputaskman"]["processes"]:
    p["shared_bytes"] = None
_sc = rr.snapshot_from_gtm_line(_cl)
# critic 004a60b9 a: a foreign llama-server's VRAM and RAM are not ours when the kits\ list is there; without it the row says it sums every llama-server
_fv = json.loads(chain_line("2027-01-01T08:34:05", 11.0, g=_gs(0.592)))
_fv["llama"].append({"pid": 777, "name": "llama-server", "ws_gb": 3.0})
_fv["gputaskman"]["processes"].append({"pid": 777, "name": "llama-server.exe", "vram_bytes": int(2.0 * G), "shared_bytes": 0})
_fv["gpu_counters"] = {"llama_process_mib": [{"pid": SERVER, "shared_mib": 300.0}]}
_vs = rr.snapshot_from_gtm_line(_fv)
check(_vs["vram_per_process"][0][:2] == ["moe-cache", 10.9] and _vs["ram_moe_cache_gb"] == 9.0 and _vs["server_pids_basis"] == "our kits\\ servers"
      and "(all llama-server processes)" not in rr.env_line(_vs), f"foreign llama-server 777 (2 GiB VRAM, 3 GB RAM) is not in our rows ({_vs['vram_per_process'][0]}, {_vs['ram_moe_cache_gb']})")
del _fv["gpu_counters"]
_vn = rr.snapshot_from_gtm_line(_fv)
check(_vn["vram_per_process"][0][1] == 12.9 and _vn["ram_moe_cache_gb"] == 12.0 and "njae (all llama-server processes) 12.0 GB" in rr.env_line(_vn)
      and "njae (all llama-server processes) 12.9 GB" in rr.env_line(_vn), f"no kits\\ list: the rows sum every llama-server and say so ({rr.env_line(_vn)})")
_fl = json.loads(chain_line("2027-01-01T08:34:05", 11.0, g=_gs(0.592, own=0.40))); _fl["llama"] = [{"pid": SERVER, "name": "llama-server", "ws_gb": 9.0}]
_fl["gpu_counters"] = {"llama_process_mib": []}
_fs = rr.snapshot_from_gtm_line(_fl)
_fb = rr.env_from_lines([_idle, json.dumps(_fl)], "2027-01-01T08:33:00")
check(_fs["gpu_shared_own_gb"] == NR and _fb["gpu_shared_over_scope"] == "card" and "other programs included" in (rr.env_line(_fb) or ""),
      f"TOOLS-2041 6aa63c76 a: an empty kits\\ list with a foreign server by name: no own figure, the card-wide labelled path ({_fs['gpu_shared_own_gb']}, {_fb['gpu_shared_over_scope']})")
check(_sc["gpu_shared_own_gb"] == 0.29 and _sc["server_running"], f"TOOLS-2041 3: our pids come from the kits\\ counter list (another llama-server 777 is not ours): own {_sc['gpu_shared_own_gb']}")
check(rr.env_from_lines(lines)["ram_used_total_gb"] == 30.0 and rr.env_from_lines(["not json", ""]) == NR, "chain lines: all lines when no window; nothing readable = 'not recorded'")
tf = os.path.join(tempfile.mkdtemp(), "x.gtm.jsonl"); open(tf, "w").write("\n".join(lines))
with contextlib.redirect_stdout(io.StringIO()) as out:
    rc = rr.main(["env-from-gtm", tf, "--start", "2026-11-13T01:00:00", "--end", "2026-11-13T01:30:00", "--line"])
check(rc == 0 and out.getvalue().startswith("working desktop (at peak): 31 GB RAM, njae (all llama-server processes) 9.0 GB"), f"env-from-gtm --line prints the line (no kits list in these lines: labelled) ({out.getvalue().strip()[:70]})")

# ---- 7. where it is printed: a real record of this repo with the block added to its runs, and the same record without
src = sorted(glob.glob(os.path.join(HERE, "..", "benchmarks", "runs", "*.json")))
rec = None
for f in reversed(src):
    r = json.load(open(f, encoding="utf-8"))
    if any(x["arm"] == "moe-cache" for x in r["runs"]):
        rec, recfile = r, f
        break
rec2 = copy.deepcopy(rec)
for i, r in enumerate(rec2["runs"]):
    r["environment"] = rr.EnvTrack().block() if False else {**{k: v for k, v in b.items() if k != "sampled_at"}, "ram_used_total_gb": 20.0 + i}
d0, d1 = rr.details_lines(rec), rr.details_lines(rec2)
check(len(d1) == len(d0) + 1 and d1[-1].startswith("working desktop (at peak): 31 GB RAM") and (rr.env_of(rec2, "moe-cache")[1] < 2 or "[the busiest of" in d1[-1]), f"card lines: one more line with the block, naming how many runs it is the busiest of ({d1[-1][-40:]})")
check(len(d0) == 4 and not any("working desktop" in l for l in d0), "a record without the block: the four card lines as before (no line, no 'not recorded' noise)")
rec3 = copy.deepcopy(rec2)
rec3["runs"].append({**copy.deepcopy(rec3["runs"][0]), "index": 2, "environment": {**rec3["runs"][0]["environment"], "ram_used_total_gb": 29.0}})
l3 = rr.env_line_for(rec3, "moe-cache")
check(l3.endswith("[the busiest of 2 runs]") and rr.env_of(rec3, "moe-cache")[0]["ram_used_total_gb"] == 29.0, f"two runs of the arm: the busiest run's block, and the line says so ({l3[-30:]})")
rec4 = copy.deepcopy(rec2)
rec4["runs"][0]["arm"] = "stock"
l4 = rr.env_line_for(rec4, "stock")
check("stock llama-server 9.0 GB" in l4 and "GPU: stock llama-server 10.9 GB" in l4 and "moe-cache" not in l4 and "njae" not in l4, f"the stock arm's line says 'stock llama-server', not njae ({l4[:90]})")
sec1, sec0 = rr.results_section(rec2, "T", 1), rr.results_section(rec, "T", 1)
check("Environment: working desktop (at peak)" in sec1 and "Environment: working desktop" not in sec0, "RESULTS section: an 'Environment:' line only when the block exists")
a = rr.assemble({"hardware": rec["hardware"], "software": rec["software"], "model": rec["model"]}, rec["settings"], rec["conditions"], rec["protocol"], rec2["runs"], reproduce=rec["reproduce"])
check(a["conditions"].get("environment", {}).get("ram_used_total_gb") == max(r["environment"]["ram_used_total_gb"] for r in rec2["runs"]), "assemble: conditions.environment = the busiest run's block")
sch = json.load(open(os.path.join(HERE, "..", "docs", "reference", "bench-record.schema.json")))
check(not rr.validate(a, sch), f"a record with the block still validates against schema 1 ({rr.validate(a, sch)[:2]})")
check(not rr.validate(rec, sch), "an old record without the block still validates (the field is optional)")

# claim show and board, in a copy of benchmarks/
bd = os.path.join(tempfile.mkdtemp(), "benchmarks"); shutil.copytree(os.path.join(HERE, "..", "benchmarks"), bd)
cid = "v038-fits-qwen36"
claim = cc.load_claims(bd)[cid]
rid = claim["cells"][0]["run"]
def show():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cc.main(["--dir", bd, "claim", "show", cid])
    return buf.getvalue()
check("Environment: not recorded" in show() and "Measured on a working desktop" not in show(), "claim show on a run without the block: says 'not recorded' (nobody guesses)")
rf = os.path.join(bd, "runs", rid + ".json")
rr_ = json.load(open(rf, encoding="utf-8"))
for i, r in enumerate(rr_["runs"]):
    r["environment"] = {**{k: v for k, v in b.items() if k != "sampled_at"}, "ram_used_total_gb": 20.0 + i}
json.dump(rr_, open(rf, "w", encoding="utf-8"))
sh = show()
check("Measured on a working desktop (at peak): 31 GB RAM" in sh and "Environment: not recorded" not in sh, "claim show on a run with the block: 'Measured on a working desktop ...'")
bt = cc.board_text(cc.load_claims(bd), cc.load_runs(bd), "0.3.8", 12207)
check("| Working desktop |" in bt and "working desktop (at peak): 31 GB RAM" in bt, "board: the 'Working desktop' column appears once a run has the block, with the line on that row")
shutil.rmtree(os.path.dirname(bd), ignore_errors=True)
_runs0 = cc.load_runs(os.path.join(HERE, "..", "benchmarks"))
for _r in _runs0.values():      # real runs recorded since 2026-11-25 carry the block: strip it, this check is about runs without one
    _r.get("conditions", {}).pop("environment", None)
    for _x in _r.get("runs", []):
        _x.pop("environment", None)
bt0 = cc.board_text(cc.load_claims(os.path.join(HERE, "..", "benchmarks")), _runs0, "0.3.8", 12207)
check("Working desktop" not in bt0, "board without any block: no new column")

# a record whose harness clean check said "clean: yes" (apps closed) says so, instead of "working desktop"
rec_closed = json.loads(json.dumps(rec2)); rec_closed["conditions"]["other_programs"] = "clean: yes (harness clean check before the run: programs with a window: none)"
lc = rr.env_line_for(rec_closed, "moe-cache")
check(lc and lc.startswith("desktop with apps closed (at peak): 31 GB RAM") and "working desktop" not in lc, f"apps closed: the line says so ({(lc or '')[:60]})")
rec_open = json.loads(json.dumps(rec2)); rec_open["conditions"]["other_programs"] = "browser and chat open"
lo = rr.env_line_for(rec_open, "moe-cache")
check(lo and lo.startswith("working desktop (at peak)"), "other programs named: still 'working desktop'")
check(rr.env_line_for(rec2, "moe-cache").startswith(("working desktop", "desktop with apps closed")), "no other_programs text: unchanged default")

# ---- 8. the real machine
exe = rr.find_gtm()
if exe:
    g = rr.read_gtm(exe)
    check(isinstance(g, dict) and "system" in g, f"real gputaskman JSON read ({os.path.basename(exe)})")
    real = rr.env_snapshot(rr.probe(), {os.getpid()}, g, 0.0)
    check(isinstance(real["ram_total_gb"], float) and real["ram_total_gb"] > 1 and isinstance(real["ram_used_total_gb"], float), f"real snapshot: RAM {real['ram_total_gb']} GB, {real['ram_used_total_gb']} GB in use")
else:
    print("  skip real gputaskman (not installed here)")
cf = rr.probe().commit_free()
check(cf is None or isinstance(cf, int), f"real probe commit_free: {cf if cf is None else round(cf / G, 1)} GB (Windows CI runs the ctypes call; Linux reads CommitLimit - Committed_AS, advisory when overcommit is on, so it may be negative)")
if os.name == "nt":
    check(cf is not None and cf > 0, "Windows: GlobalMemoryStatusEx gave a positive commit figure")

print("env block test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
# ==== end: env_block_test ====
# ==== case: hw_win_test ====
#!/usr/bin/env python3
"""R15-02: Windows GPU and memory counters in bin/moe_cache_hw.py (PDH GPU Engine + GPU Adapter Memory, DXGI, commit). The parsers and the merge run on recorded
instance names everywhere; on Windows the real readers run too (they may report nothing on a runner without a GPU, but must not raise or crash).
   python3 tests/hw_win_test.py"""
import os, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_hw as hw  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

DGPU, IGPU = (0, 0xA1B2), (0, 0xC3D4)
eng = [("pid_100_luid_0x00000000_0x0000A1B2_phys_0_eng_0_engtype_3D", 40.0), ("pid_200_luid_0x00000000_0x0000A1B2_phys_0_eng_0_engtype_3D", 25.0),
       ("pid_100_luid_0x00000000_0x0000A1B2_phys_0_eng_3_engtype_Compute", 70.0), ("pid_100_luid_0x00000000_0x0000A1B2_phys_0_eng_5_engtype_Copy", 5.0),
       ("pid_300_luid_0x00000000_0x0000C3D4_phys_0_eng_0_engtype_3D", 90.0), ("garbage", 50.0)]
u = hw.parse_gpu_engine(eng)
check(u[DGPU] == 70.0 and u[IGPU] == 90.0 and len(u) == 2, f"engine utilisation per adapter: the busiest engine, processes added on one engine ({u})")
check(hw.parse_gpu_engine([("pid_1_luid_0x00000000_0x0000A1B2_phys_0_eng_0_engtype_3D", 80.0), ("pid_2_luid_0x00000000_0x0000A1B2_phys_0_eng_0_engtype_3D", 60.0)])[DGPU] == 100.0, "capped at 100 %")
check(hw.parse_gpu_engine([]) == {} and hw.parse_gpu_engine(None) == {}, "no counters: empty")
m = hw.parse_adapter_memory([("luid_0x00000000_0x0000A1B2_phys_0", 3.0e9), ("luid_0x00000000_0x0000C3D4_phys_0", 2.0e8), ("junk", 1)])
check(m == {DGPU: 3.0e9, IGPU: 2.0e8}, "adapter memory per LUID")
check(hw.luid_key("luid_0x00000001_0xFFFFFFFF_phys_0") == (1, 0xFFFFFFFF) and hw.luid_key("nope") is None, "LUID parsing")

ad = [{"name": "AMD Radeon RX 9070 XT", "luid": DGPU, "dedicated": 16 * 2**30, "shared": 16 * 2**30, "budget": 15 * 2**30, "usage": 1 * 2**30, "software": False},
      {"name": "AMD Radeon(TM) Graphics", "luid": IGPU, "dedicated": 512 * 2**20, "shared": 16 * 2**30, "budget": 15 * 2**30, "usage": 0, "software": False},
      {"name": "Microsoft Basic Render Driver", "luid": (0, 1), "dedicated": 0, "shared": 8 * 2**30, "budget": 8 * 2**30, "usage": 0, "software": True}]
check(hw.pick_adapter(ad)["name"].endswith("9070 XT"), "the discrete card is the adapter (most dedicated memory)")
check(hw.pick_adapter(ad[2:])["software"], "only a software adapter: it is used")
check(hw.pick_adapter([]) is None, "no adapter: None")

class FakeCounters:
    def __init__(self, ok=True): self.ok, self.collected = ok, 0
    def collect(self): self.collected += 1; return self.ok
    def read(self, key): return {"engine": eng, "dedicated": [("luid_0x00000000_0x0000A1B2_phys_0", 3.5e9)], "shared": [("luid_0x00000000_0x0000A1B2_phys_0", 0.2e9)]}[key]
g = hw.win_gpu_stats(counters=FakeCounters(), adapters=ad)
check(g and g["name"].endswith("9070 XT") and g["util"] == 70.0 and g["mem_used"] == 3.5e9 and g["mem_total"] == 16 * 2**30, f"the AMD card on Windows: name, util, used, total ({ {k: g[k] for k in ('name', 'util', 'mem_used', 'mem_total')} })")
check(g["mem_budget"] == 15 * 2**30 and g["mem_shared"] == 0.2e9 and g["cards"] == 2 and g["temp"] is None and g["power"] is None, "DXGI budget, shared usage, card count; temperature and power stay None (R15-07)")
g2 = hw.win_gpu_stats(counters=FakeCounters(ok=False), adapters=ad)
check(g2 and g2["util"] is None and g2["mem_total"], "a failed collection: no utilisation, the memory facts remain")
check(hw.win_gpu_stats(counters=FakeCounters(), adapters=[]) is None, "no adapters: None")
class Boom(FakeCounters):
    def read(self, key): raise OSError("pdh")
check(hw.win_gpu_stats(counters=Boom(), adapters=ad) is None, "a reader that raises gives None, never an exception")
ig = hw.merge_gpu(ad[1], 12.0, 3e8, 4e9, None, 2)
check(ig["mem_total"] == 15 * 2**30 and ig["mem_used"] == 4e9, "an integrated GPU: the shared-memory budget is its memory, shared usage is its use")

import ctypes
check(hw.pdh_status(ctypes.c_int(0x800007D2).value) == hw.PDH_MORE_DATA and hw.pdh_status(-2147481646) == 0x800007D2 and hw.pdh_status(0) == 0,
      "PDH_MORE_DATA arrives from ctypes as a negative C int and is still recognised (this comparison was the bug that made the Windows reader return nothing)")
ms = hw.parse_memory_status(48 * 2**30, 20 * 2**30, 32 * 2**30, 9 * 2**30)
check(ms["commit_total"] == 48 * 2**30 and ms["commit_used"] == 28 * 2**30 and ms["commit_free"] == 20 * 2**30 and ms["ram_free"] == 9 * 2**30, "commit from the memory status fields")

# the machine-independent part of gpu_stats(): off Windows it is unchanged (nvidia-smi, then sysfs)
if not hw.WINDOWS:
    r_ = hw.gpu_stats()
    check(r_ is None or isinstance(r_, dict), "off Windows gpu_stats() still answers a dict or None (nvidia-smi, then sysfs)")
else:
    t0 = time.time()
    a = hw.dxgi_adapters()
    check(isinstance(a, list) and all("luid" in x and "name" in x for x in a), f"DXGI adapters on this Windows: {[(x['name'], x['dedicated'] >> 20, x['budget']) for x in a]}")
    s1 = hw.win_gpu_stats()
    time.sleep(1.0)
    s2 = hw.win_gpu_stats()
    check(s2 is None or (isinstance(s2, dict) and "mem_total" in s2), f"the real PDH + DXGI reader answers a dict or None without raising ({s2 and {k: s2[k] for k in ('name', 'util', 'mem_used', 'mem_total')}})")
    c = hw._WIN_GPU.get("c")
    if c is not None:
        counts = {k: len(c.read(k)) for k in ("engine", "dedicated", "shared")}
        print(f"       PDH instances read on this Windows: {counts}")
        check(all(isinstance(c.read(k), list) for k in counts), "the real PDH reader returns lists (counted above; a runner without a GPU may have zero instances, the PC must not)")
        if counts["dedicated"] or counts["shared"]:
            check(s2 is not None and s2.get("mem_used") is not None, "PDH found adapter memory instances, so the merged answer carries a memory figure")
    st = hw.win_memory_status()
    check(st and st["commit_total"] > st["ram_total"] * 0.5 and 0 < st["commit_free"] <= st["commit_total"], f"commit from GlobalMemoryStatusEx ({st and round(st['commit_free'] / 2**30, 1)} GiB free)")
    check(time.time() - t0 < 20, "the readers do not hang")

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
# ==== end: hw_win_test ====
# ==== case: win_counters_test ====
#!/usr/bin/env python3
"""LAUNCHER-1725 (E-356 B.1): planner/win_counters.py, the native PDH read of the GPU memory counters that replaced one PowerShell start per read.
The text it builds from PDH instance names must read exactly as the PowerShell text did (the recorded PC capture of 2026-11-12 gives both); the fallback to PowerShell
when the native read gives nothing; on Windows the real readers run (a runner without GPU counters may read nothing, but nothing may raise).
   python3 tests/win_counters_test.py"""
import csv, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import win_counters as wc  # noqa: E402
import gguf_plan as gp  # noqa: E402
import real_room as rr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def capture(name):
    """the recorded typeperf CSV -> (PowerShell-style text, [(wildcard path, [(instance, value)])] as PDH gives it)"""
    rows = [r for r in csv.reader(open(os.path.join(HERE, "tests", "data", name), encoding="utf-8-sig")) if r]
    pairs = [(h, v) for h, v in zip(rows[0][1:], rows[1][1:]) if h and v.strip()]
    text = ";".join(f"{h}|{v}" for h, v in pairs)
    by = {}
    for h, v in pairs:
        p = h.split("\\", 3)[-1]                       # '\\pc\GPU Process Memory(pid_1_luid_..)\Dedicated Usage' -> 'GPU Process Memory(pid_..)\Dedicated Usage'
        obj, rest = p.split("(", 1)
        inst, tail = rest.rsplit(")", 1)
        by.setdefault(f"\\{obj}(*){tail}", []).append((inst, float(v)))
    return text, list(by.items())


ps_p, pdh_p = capture("gpu_counters_pc_20261112_process.csv")
ps_a, pdh_a = capture("gpu_counters_pc_20261112_adapter.csv")
check([p for p, _ in pdh_p] == [wc.PROC_DEDICATED] and [p for p, _ in pdh_a] == [wc.ADAPTER_DEDICATED], "the capture's counters are the paths win_counters asks PDH for")
nat = wc.as_text(pdh_p + pdh_a)
old = gp.others_dedicated_mib(ps_p + ";" + ps_a)
new = gp.others_dedicated_mib(nat)
check(old is not None and new is not None and abs(old - new) < 1e-6, f"real PC capture: the native text gives the same other-programs figure as the PowerShell text ({new} vs {old} MiB)")
check(abs(gp.others_dedicated_mib(wc.as_text(pdh_p)) - gp.others_dedicated_mib(ps_p)) < 1e-6, "process counters only: the same plain sum")
for pid in (10580, 12520, 13676):
    check(gp.parse_gpu_process_counters(nat, pid) == gp.parse_gpu_process_counters(ps_p, pid), f"pid {pid}: the same dedicated figure from both texts")
    check(abs((gp.others_dedicated_mib(nat, pid) or 0) - (gp.others_dedicated_mib(ps_p + ";" + ps_a, pid) or 0)) < 1e-6, f"pid {pid} excluded: the same others figure")
shared = [(wc.PROC_DEDICATED, [("pid_42_luid_0x00000000_0x000145FA_phys_0", 3.0 * 2**30)]), (wc.PROC_SHARED, [("pid_42_luid_0x00000000_0x000145FA_phys_0", 512 * 2**20), ("pid_7_luid_0x00000000_0x000145FA_phys_0", 2**30)])]
d, s = gp.parse_gpu_process_counters(wc.as_text(shared), 42)
check(abs(d - 3072) < 1e-6 and abs(s - 512) < 1e-6, f"the watch's read (dedicated + shared of this pid only): {d} / {s} MiB")
check(wc.as_text([]) == "" and wc.as_text(None) == "" and wc.as_text([(wc.PROC_DEDICATED, [(None, 1.0), ("x", None)])]) == "", "nothing read: empty text")

calls = []
def ps(t):
    def f():
        calls.append(1)
        return t
    return f
wc.LAST_SOURCE[0] = None
check(wc.read([wc.PROC_DEDICATED], ps("PS"), reader=lambda paths: pdh_p) == wc.as_text(pdh_p) and wc.LAST_SOURCE[0] == "native" and not calls, "native text with process counters: used, PowerShell not started")
check(wc.read([wc.PROC_DEDICATED], ps("PS"), reader=lambda paths: []) == "PS" and wc.LAST_SOURCE[0] == "PowerShell" and calls, "native read empty: PowerShell as before")
calls.clear()
check(wc.read([wc.PROC_DEDICATED], ps("PS"), reader=lambda paths: pdh_a) == "PS" and calls, "native text with only the adapter counter: PowerShell too (the old path keeps its cases)")
def boom(paths):
    raise OSError("PdhOpenQuery failed")
check(wc.read([wc.PROC_DEDICATED], ps(""), reader=boom) == "" and wc.LAST_SOURCE[0] is None, "native error and PowerShell empty: '' and no source")
def ps_boom():
    raise OSError("no powershell")
check(wc.read([wc.PROC_DEDICATED], ps_boom, reader=boom) == "", "both raise: '' (never raises)")
if os.name != "nt":
    check(wc.native_text([wc.PROC_DEDICATED]) == "", "not Windows: no native read")

# `moe_cache.py room`: the DXGI budget beside the counters' room (the PC read that decides whether the budget can plan, LAUNCHER-1725 part 2)
ad = [{"name": "AMD Radeon RX 9070 XT", "dedicated": 16304 * 2**20, "budget": 13800 * 2**20, "usage": 0, "software": False},
      {"name": "Microsoft Basic Render Driver", "dedicated": 0, "budget": None, "usage": None, "software": True}]
wc.LAST_SOURCE[0] = "native"
lines = rr.now_text(adapters=ad, counters=nat)
check(len(lines) == 2 and "9070 XT" in lines[1] and "DXGI budget 13800 MiB" in lines[1] and "other programs on this card 1965 MiB (native)" in lines[1] and "(DXGI)" in lines[1]
      and f"room {16304 - new - 300:.0f} MiB" in lines[1] and "Basic Render" not in "".join(lines), f"room: one line per hardware adapter, budget and counters' room side by side ({lines})")
wc.LAST_SOURCE[0] = None
l2 = rr.now_text(adapters=[dict(ad[0], budget=None, usage=None)], counters="")
check("DXGI budget not read" in l2[1] and "other programs on this card not read" in l2[1] and "room " not in l2[1].split("counters:")[1], f"room: missing figures say 'not read', no room without the counters ({l2})")
# critic F4: each adapter gets the other programs' use on ITS LUID (the capture: card 0x145FA, iGPU 0x16A03), not the busiest card's figure
two = [dict(ad[0], luid=(0, 0x145FA)), {"name": "AMD Radeon(TM) Graphics", "luid": (0, 0x16A03), "dedicated": 512 * 2**20, "budget": 400 * 2**20, "usage": 0, "software": False}]
l3 = rr.now_text(adapters=two, counters=nat)
ig = gp.others_dedicated_mib(";".join(x for x in nat.split(";") if "0x00016a03" in x.lower()))
check(len(l3) == 3 and "on this card 1965 MiB" in l3[1] and (f"on this card {ig:.0f} MiB" in l3[2]) and ig != new and "room under 1 GiB" in l3[2],
      f"per-LUID figures: the iGPU line has its own ({ig} MiB) and says its room is under 1 GiB ({l3})")
check(rr.now_text(adapters=[], counters="")[1].strip() == "DXGI: no hardware adapter read", "room: no adapter read: one plain line")
if os.name != "nt":
    check(rr.now_text() == [], "room: not Windows: no section")

if os.name == "nt":
    lines = rr.now_text()
    check(isinstance(lines, list) and lines and lines[0].startswith("this machine now"), f"Windows: room's live section answers ({lines})")
    # the real readers: a CI runner has no GPU process counters (or only some); any answer is fine, a raise or a wrong type is not
    t = wc.native_text([wc.PROC_DEDICATED, wc.ADAPTER_DEDICATED])
    check(isinstance(t, str), f"Windows: the real native read returns text ({len(t)} characters)")
    t2 = gp.counters_text()
    check(isinstance(t2, str) and wc.LAST_SOURCE[0] in ("native", "PowerShell", None), f"Windows: counters_text answers (source {wc.LAST_SOURCE[0]}, {len(t2)} characters)")
    t3 = rr.process_counters_text(os.getpid())
    check(isinstance(t3, str), f"Windows: process_counters_text answers ({len(t3)} characters)")

print(f"\n{'FAIL' if fails else 'PASS'}: {len(fails)} failed")
sys.exit(1 if fails else 0)
# ==== end: win_counters_test ====
# ==== case: room_test ====
#!/usr/bin/env python3
"""LAUNCHER-1133 (build's LAUNCHER-1131 WIP, pre-load half): the planner plans against the room the GPU really gives (Windows AMD / Intel): card size minus the other programs' dedicated use. Fake counters, no model server.
   python3 tests/room_test.py
PC 2026-11-11, RX 9070 XT 16 GB: llama-server --list-devices said 15.4 GiB free, the process kept 13.1-13.5 GiB in dedicated memory and paged the rest; the default launch at 64k picked q8_0 KV (18.5 tok/s) where q4_0 gives 27.8."""
import json, os, struct, sys, tempfile, types
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-room-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc   # noqa: E402
import gguf_plan as gp   # noqa: E402

GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def make_dense(path, n_layers=24, d=2048):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers)), ("llama.context_length", 4, struct.pack("<I", 131072)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 16)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 4))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)


def line(pid, kind, mib):
    return f"\\\\pc\\gpu process memory(pid_{pid}_luid_0x0_0x1_phys_0)\\{kind} usage|{mib * 1048576}"

# --- pure helpers ---
txt = ";".join([line(100, "dedicated", 1500), line(200, "dedicated", 900), line(300, "shared", 50), line(300, "dedicated", 13000), line(300, "shared", 1700)])
check(abs(gp.others_dedicated_mib(txt, 300) - 2400) < 1e-6, "others_dedicated_mib: the other processes' dedicated use (2400 MiB), not ours, not shared")
# 2026-11-12 PC (RX 9070 XT + the CPU's iGPU): the process counters summed to 3.9 GiB, the card's own adapter counter read 1.92 GiB
def pl(pid, luid, mib, kind="dedicated"):
    return f"\\\\pc\\gpu process memory(pid_{pid}_luid_{luid}_phys_0)\\{kind} usage|{mib * 1048576}"
def al(luid, mib):
    return f"\\\\pc\\gpu adapter memory(luid_{luid}_phys_0)\\dedicated usage|{mib * 1048576}"
CARD, IGPU = "0x00000000_0x0000a1b2", "0x00000000_0x0000c3d4"
pc = ";".join([pl(10, CARD, 700), pl(11, CARD, 500), pl(12, CARD, 400), pl(13, CARD, 380), pl(10, IGPU, 300), pl(14, IGPU, 250), pl(15, CARD, 800), pl(16, CARD, 600), pl(17, CARD, 20),
               al(CARD, 1970), al(IGPU, 560)])
plain = ";".join(x for x in pc.split(";") if "adapter" not in x)
check(abs(gp.others_dedicated_mib(plain) - (700 + 500 + 400 + 380 + 300 + 250 + 800 + 600 + 20)) < 1e-6, "no adapter counters in the text: the plain sum over every adapter, as before (3950 MiB: the 3.9 GiB of the PC)")
check(abs(gp.others_dedicated_mib(pc) - 1970) < 1e-6, f"the PC case: processes sum to 3400 MiB on the card, the card's own counter says 1970 MiB: the figure is capped to 1970 ({gp.others_dedicated_mib(pc)})")
check(abs(gp.others_dedicated_mib(pc.replace(f"{1970 * 1048576}", f"{9000 * 1048576}")) - 3400) < 1e-6, "adapter figure above the processes' sum: the sum stays (the cap only lowers)")
only_card = ";".join([pl(10, CARD, 700), pl(10, IGPU, 5000), al(CARD, 900), al(IGPU, 5200)])
check(abs(gp.others_dedicated_mib(only_card) - 5000) < 1e-6, "the card is the adapter with the most dedicated use (a limit: an iGPU holding more than the card would win; the counters do not say which one llama.cpp uses)")
two = ";".join([pl(10, CARD, 700), pl(10, IGPU, 100), al(CARD, 2000), al(IGPU, 300)])
check(abs(gp.others_dedicated_mib(two) - 700) < 1e-6, "instances of the other adapter (the iGPU) are left out")
mine = ";".join([pl(100, CARD, 9000), pl(10, CARD, 700), al(CARD, 9800)])
check(abs(gp.others_dedicated_mib(mine, 100) - 700) < 1e-6, "our own process excluded; the cap is the adapter figure minus our share (9800 - 9000 = 800 >= 700)")
mine2 = ";".join([pl(100, CARD, 9000), pl(10, CARD, 2500), al(CARD, 10500)])
check(abs(gp.others_dedicated_mib(mine2, 100) - 1500) < 1e-6, "cap with our share taken off: min(2500, 10500 - 9000) = 1500")
# the REAL capture (PC 2026-11-12 22:54, RX 9070 XT, typeperf CSV turned into the 'path|value;' text counters_text returns): luids 0x145FA (card), 0x16A03 (iGPU), 0x16982
import csv as _csv
def _csv_text(name):
    rows = list(r for r in _csv.reader(open(os.path.join(HERE, "tests", "data", name), encoding="utf-8-sig")) if r)
    return ";".join(f"{h}|{v}" for h, v in zip(rows[0][1:], rows[1][1:]) if h and v.strip())
_real_p, _real_a = _csv_text("gpu_counters_pc_20261112_process.csv"), _csv_text("gpu_counters_pc_20261112_adapter.csv")
check(abs(gp.others_dedicated_mib(_real_p) - 3.89 * 1024) < 15, f"real capture, process counters only: the plain sum {gp.others_dedicated_mib(_real_p) / 1024:.2f} GiB (the planner's 3.9 GiB)")
_real = gp.others_dedicated_mib(_real_p + ";" + _real_a)
check(abs(_real - 2060398592 / 1048576) < 1, f"real capture with the adapter counter: capped to the card's {_real / 1024:.2f} GiB (adapter 1.92 GiB, gputaskman 1.93)")
check(gp.real_room_mib(15.9 * 1024, _real) / 1024 > 13.5, f"the room with the real figure: {gp.real_room_mib(15.9 * 1024, _real) / 1024:.2f} GiB (was 11.75)")
check(gp.others_dedicated_mib("") is None and gp.others_dedicated_mib("junk|x") is None, "others_dedicated_mib: no counter -> None")
check(gp.real_room_mib(16304, 2400) == 16304 - 2400 - 300 and gp.real_room_mib(16304, None) is None and gp.real_room_mib(16304, 16304) is None and gp.real_room_mib(None, 100) is None and gp.real_room_mib(2000, 1500) is None,
      "real_room_mib: size - others - reserve; None without figures or when the result is implausible")

# --- the launcher: gpu_stage fills a.room_gib; the dense fit uses it ---
class M:
    windows = True
    others = 2400
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15400 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 15400, 16304)
    def nvidia_reports(self): return False
    def win_dedicated_vram(self): return {"AMD Radeon RX 9070 XT": 16304 << 20}
    def gpu_process_text(self): return line(100, "dedicated", self.others)
    def free_vram_bytes(self): return None
def stage(vram=None, m=None):
    a = types.SimpleNamespace(vram=vram, cpu_only=False, gpu_margin=None)
    said = []; sv = mc.say; mc.say = lambda t, err=False: said.append(t)
    try:
        mc.gpu_stage(a, "llama-server", True, m or M())
    finally:
        mc.say = sv
    return a, said
a, said = stage()
check(a.vram == "15.04" and abs(a.room_gib - (15400 - 2400 - 300) / 1024) < 0.01 and any("GPU room: planning with 12.40 GiB" in x and "free figure minus that" in x for x in said), f"gpu_stage: a.vram {a.vram}, room {getattr(a, 'room_gib', None)}, line: {[x for x in said if 'room' in x]}")
check(abs(a.room_used_gib - 2400 / 1024) < 1e-6, "gpu_stage: the other programs' use is kept for the desk reserve")
# critic R1: the room is the smaller of (card - others - reserve) and (llama-server's free figure - others): 16304 - 2400 - 300 = 13604 vs 15400 - 2400 = 13000 -> 13000
check(abs(a.room_gib * 1024 - 12700) < 1, "room = the smaller of the two readings (13000 MiB, not 13604) minus the 300 MiB reserve (critic N1)")
m4 = M(); m4.gpu_process_text = lambda: _real_p + ";" + _real_a
m4.total_mib = 16304
c4, said4 = stage(m=m4)
check(abs(c4.room_gib - (15.04 * 1024 - 2060398592 / 1048576 - 300) / 1024) < 0.01, f"the real PC capture through gpu_stage: room {c4.room_gib:.2f} GiB (driver 15.04 minus the adapter's 1.92 minus the 300 MiB reserve), not 11.75 and not 13.69")
f, gap = mc.dense_fit_free(a, M())
check(abs(f / GIB - a.room_gib) < 1e-6 and gap == 0.0, "dense_fit_free: min(driver figure, real room)")
b, said = stage(vram="15.4")
check(not hasattr(b, "room_gib") and mc.dense_fit_free(b, M())[0] == 15.4 * GIB and not any("GPU room" in x for x in said), "the user's own --vram is taken as given: no room line, no cap")
m2 = M(); m2.others = 300
c, said = stage(m=m2)
check(abs(c.room_gib - (15400 - 300) / 1024) < 0.01 and any("GPU room: planning with" in x for x in said),
      f"a nearly empty card: the room is applied (critic N3: {c.room_gib:.2f} GiB) and said (LAUNCHER-1480, R22: it replaced the driver's figure silently)")
# critic N2: a driver figure that already counts the others (here 12000 MiB free of 16304 with others 2400: below card - others = 13904) is taken as it is, not reduced again
class M5(M):
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 12000 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 12000, 16304)
c5, said5 = stage(m=M5())
# LAUNCHER-1649: 12000 is inside the band where it cannot be told (card - 2 x others = 11504 .. card - others = 13904): the careful side, card - 2 x others - reserve
check(abs(c5.room_gib - (16304 - 2 * 2400 - 300) / 1024) < 0.01, f"N2 (LAUNCHER-1649): a figure inside the band: room = card - 2 x others - reserve ({c5.room_gib:.2f} GiB), not driver - others - reserve (the old rule's other side)")
class M5b(M):
    def list_devices(self, ls): return "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 11000 MiB free)\n"
    def pick_gpu_full(self, listing): return ("Vulkan0", "AMD Radeon RX 9070 XT", 11000, 16304)
c5b, said5b = stage(m=M5b())
check(abs(c5b.room_gib - (11000 - 300) / 1024) < 0.01, f"N2: a figure under card - 2 x others already counts them: room = driver - reserve ({c5b.room_gib:.2f} GiB), the others are not subtracted twice")
m3 = M(); m3.gpu_process_text = lambda: ""
c, said = stage(m=m3)
check(getattr(c, "room_gib", None) is None and sum("GPU room: the other programs' GPU memory use could not be read" in x and "free figure as before" in x for x in said) == 1,
      f"no counters: the driver figure stands and one line says so ({[x for x in said if 'room' in x]})")
m4 = M(); m4.gpu_process_text = lambda: 1 / 0
c, said = stage(m=m4)
check(c.vram == "15.04" and getattr(c, "room_gib", None) is None, "a counter read that raises never stops the plan")
check(mc.dense_fit_free(types.SimpleNamespace(vram="15.04", room_gib=13.27, gpu_margin=None), M())[0] == 13.27 * GIB, "dense_fit_free takes the smaller room")

# --- the ladder: q8_0 fits the driver's figure but not the real room -> the planner steps down ---
model = os.path.join(TMP, "dense-7b-Q4.gguf"); make_dense(model)
ctx = 16384
need8 = gp.dense_gpu_fit(model, ctx, 64 * GIB, True, 0.0, 0.0, 0.20)["need_gib"]
need4 = gp.dense_gpu_fit(model, ctx, 64 * GIB, "q4_0", 0.0, 0.0, 0.20)["need_gib"]
check(need4 < need8, f"synthetic model: q4_0 needs {need4:.2f} GiB, q8_0 {need8:.2f}")
drv, room = need8 + 0.3, (need8 + need4) / 2
x = types.SimpleNamespace(vram=f"{drv:.3f}", room_gib=None, gpu_margin=None)
t = mc.dense_gpu_fit_pair(x, model, ctx, M(), with_q4=True)
check(t and t[1]["fits"], "driver figure alone: q8_0 KV fits (the old default)")
x.room_gib = room
t = mc.dense_gpu_fit_pair(x, model, ctx, M(), with_q4=True)
check(t and not t[1]["fits"] and t[3]["fits"], "real room: q8_0 does not fit, q4_0 does -> the ladder steps down")
# --- the counter read is kept for a few seconds (the page plans a whole model list) ---
reads = []
_ct = gp.counters_text
gp.counters_text = lambda pid=None, timeout=8: (reads.append(1), line(100, "dedicated", 1000))[1]
mc._GPU_PROC[:] = [0.0, ""]
t1 = mc.win_gpu_process_text(); t2 = mc.win_gpu_process_text(); t3 = mc.win_gpu_process_text()
check(len(reads) == 1 and t1 == t2 == t3 != "", f"win_gpu_process_text: three plans, one PowerShell read ({len(reads)})")
mc._GPU_PROC[0] -= mc.GPU_PROC_TTL_S + 1
mc.win_gpu_process_text()
check(len(reads) == 2, "...and a new read after the time is up")
gp.counters_text = lambda pid=None, timeout=8: (reads.append(1), "")[1]
mc._GPU_PROC[:] = [0.0, ""]
mc.win_gpu_process_text(); mc.win_gpu_process_text()
check(len(reads) == 4, "a failed read ('') is not kept: the next plan tries again")
# LAUNCHER-1725 critic F3: the reader that gave the cached text is kept WITH it; a later read by another caller (the paging watch) does not rename it
import win_counters as _wc
def _ps_read(pid=None, timeout=8):
    _wc.LAST_SOURCE[0] = "PowerShell"
    return line(100, "dedicated", 1000)
gp.counters_text = _ps_read
mc._GPU_PROC[:] = [0.0, ""]
mc.win_gpu_process_text()
_wc.LAST_SOURCE[0] = "native"                 # the watcher's native read in between
mc.win_gpu_process_text()
check(mc._GPU_PROC[2] == "PowerShell", f"the cached text keeps its own reader ({mc._GPU_PROC[2:]})")
_wc.LAST_SOURCE[0] = None
gp.counters_text = _ct
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
# ==== end: room_test ====
# ==== case: vram_watch_test ====
#!/usr/bin/env python3
"""LAUNCHER-1744: the GPU spill watch (planner/vram_watch.py) on fake PDH readings and recorded log lines. No server, no GPU, no Windows needed.
   python3 tests/vram_watch_test.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import vram_watch as vw   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# the PC's ready lines (LAUNCHER-1716 probe, -ub 2048): llama.cpp's Vulkan_Host buffers, then the plugin's pinned lines
HOST = ["sched_reserve:  Vulkan_Host compute buffer size =   342.45 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB"]
def pc_pinned(plugin=317.0):
    p = vw.Pinned(); p.set_llama(HOST, True)
    p.feed(f"njae: pinned host buffer: +{plugin:.2f} MiB for hand-over compute, plugin total {plugin:.2f} MiB")
    return p

def feed_all(det, rows, t0=0.0, dt=2.0):
    out = []
    for i, (ded, sha) in enumerate(rows):
        ev = det.feed(t0 + i * dt, ded, sha)
        if ev:
            out.append(ev)
    return out

print("pinned sizes")
p = pc_pinned()
check(p.known and abs(p.total() - (342.45 + 3.79 + 317.0)) < 0.01, f"llama.cpp _Host lines + the plugin total are the pinned figure ({p.total():.2f} MiB)")
p.feed("njae: pinned host buffer: +16.00 MiB for read-back, plugin total 333.00 MiB")
check(abs(p.plugin_mib - 333.0) < 0.01, "a later plugin line replaces the plugin total (not added)")
p.feed(b"moe-cache: pinned host buffer: +1.00 MiB for x, plugin total 334.00 MiB")
check(abs(p.plugin_mib - 334.0) < 0.01, "bytes lines are read too")
q = vw.Pinned(); q.set_llama([], True)
check(q.known and q.total() == 0.0, "buffer sizes printed, none pinned: known, 0 MiB")
u = vw.Pinned(); u.set_llama([], False)
check(not u.known, "no buffer sizes at all (a lowered log level): not known")

print("no false warning on the PC's steady state (pinned 663 MiB, no paging)")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(12522, 663.0)] * 3 + [(13129 + i % 80, 663.0 + (i % 5)) for i in range(200)])
check(ev == [], f"flat residual: no warning ({len(ev)})")
check(det.base is not None and abs(det.base) < 5, f"baseline is the residual near 0 ({det.base})")

print("a spill: residual +200 MiB for 2 readings")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(13100, 663.0)] * 3 + [(13100, 663.0), (12900, 863.0), (12900, 863.0), (12900, 870.0), (12900, 870.0)])
check(len(ev) == 1 and ev[0]["kind"] == "spill" and 195 <= ev[0]["moved"] <= 210, f"one warning, about 200 MiB ({[e['moved'] for e in ev]})")
check(det.warnings == 1, "said once while it lasts")

print("one high reading only: no warning")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(13100, 663.0)] * 3 + [(13100, 900.0), (13100, 663.0), (13100, 900.0), (13100, 663.0)])
check(ev == [], "a single reading over the line, twice apart, is not a spill")

print("the plugin allocates more pinned memory (its line is read): no warning")
p = pc_pinned()
det = vw.SpillDetector(p, room_mib=13505)
feed_all(det, [(13100, 663.0)] * 3)
p.feed("njae: pinned host buffer: +300.00 MiB for read-back, plugin total 617.00 MiB")
ev = feed_all(det, [(13100, 963.0)] * 5, t0=10)
check(ev == [], "shared up by exactly the new pinned buffer: residual flat")

print("re-arm: back under baseline + 64 MiB and 10 min later")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
feed_all(det, [(13100, 663.0)] * 3)
e1 = feed_all(det, [(12900, 900.0)] * 3, t0=10)
e2 = feed_all(det, [(13100, 663.0)] * 2 + [(12900, 900.0)] * 3, t0=20)          # back, then up again 20 s later: still disarmed (10 min)
e3 = feed_all(det, [(13100, 663.0)] * 2 + [(12900, 900.0)] * 3, t0=20 + 700)     # back after 10 min: armed, a new spill warns again
check(len(e1) == 1 and e2 == [] and len(e3) == 1, f"warn, quiet inside 10 min, warn again after ({len(e1)}, {len(e2)}, {len(e3)})")
e4 = feed_all(det, [(12900, 900.0)] * 3, t0=2000)
check(e4 == [], "still up (never fell back): no new warning")

print("spill already present at start (B4)")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(13300, 663.0 + 600)] + [(13300, 1263.0)] * 4)      # LAUNCHER-1937: the at-start level is AT_START_MIB (512), so 600 here
check(len(ev) == 1 and ev[0]["kind"] == "at_start" and ev[0]["moved"] > 590, f"first reading 600 MiB over the pinned buffers near the room: warned at start ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(pc_pinned(), room_mib=13505)
ev = feed_all(det, [(9000, 1063.0)] + [(9000, 1063.0)] * 4)
check(ev == [], "the same residual with dedicated far below the room: staging, not a spill at start")
det = vw.SpillDetector(pc_pinned(), room_mib=None)
ev = feed_all(det, [(9000, 1263.0)])
check(len(ev) == 1 and ev[0]["kind"] == "at_start", "room unknown: the residual alone counts at the first reading")

print("P2 12-26 (PC, Qwen3.6-35B-A3B UD-IQ3_XXS 64k, our default ncmoe 4): shared rose 8 -> 1142 MiB with about 920 MiB of the room left: no warning")
p2 = vw.Pinned(); p2.set_llama(["sched_reserve:  Vulkan_Host compute buffer size =   337.09 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB"], True)
p2.feed("njae: pinned host buffer: +96.00 MiB for the long-prompt block's read-back, plugin total 96.00 MiB")
det = vw.SpillDetector(p2, room_mib=13998)                    # the plan's 13.67 GiB
ev = feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3 + [(13090, 1141.8)] * 4 + [(13075, 1141.8)] * 3 + [(13147, 1141.8)] * 3)
check(ev == [], f"the P2 run's readings: no spill warning (was a false one) ({[e['kind'] for e in ev]})")
check(700 < det.grew < 710 and "cannot be told from a slow block in system memory" in det.summary(), "the summary says the shared rise with room left is not judged without the block's placement (LAUNCHER-1937: the baseline floored at 0, 1141.8 - 437 = ~705 MiB beyond the pinned buffers; was ~1134 from a negative baseline)")
det = vw.SpillDetector(p2, room_mib=13998)
ev = feed_all(det, [(12780, 8.0)] * 3 + [(13850, 875.3)] * 3)
check(len(ev) == 1, "the same rise with dedicated within 256 MiB of the room: a spill")
det = vw.SpillDetector(p2, room_mib=13998)
ev = feed_all(det, [(13090, 8.0)] * 3 + [(12900, 875.3)] * 3)
check(len(ev) == 1, "the same rise while dedicated fell 190 MiB (Windows evicted): a spill")
det = vw.SpillDetector(p2, room_mib=13998)
ev = feed_all(det, [(13300, 8.0 + 437 + 400)] + [(13300, 845.0)] * 4)
check(ev == [], "at start: 400 MiB residual with 700 MiB of the room left is not a spill")

print("critic F1 on fa5e9f69: other programs fill the card after the plan (the room is stale), dedicated flat: still a spill")
oth = [1118.0]
det = vw.SpillDetector(p2, room_mib=13998, total_mib=16304, others=lambda: oth[0])
ev = feed_all(det, [(13100, 450.0)] * 3, t0=0)
oth[0] = 3100.0                                                # another program took 2 GiB of the card
ev = feed_all(det, [(13100, 450.0 + 1450), (13100, 450.0 + 1950), (13100, 2400.0)], t0=100)
check(len(ev) == 1 and ev[0]["kind"] == "spill", f"dedicated 13100 + others 3100 is the card's 16304 MiB: warned ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(p2, room_mib=13998, total_mib=16304, others=lambda: 1118.0)
ev = feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3 + [(13090, 1141.8)] * 4 + [(13147, 1141.8)] * 3)
check(ev == [], "P2 with the card's size and the others' 1118 MiB: no warning (about 2 GiB left on the card)")
def boom():
    raise OSError("counters")
det = vw.SpillDetector(p2, room_mib=13998, total_mib=16304, others=boom)
ev = feed_all(det, [(12780, 8.0)] * 3 + [(13090, 1141.8)] * 4)
check(ev == [], "the others' use cannot be read: only the room and eviction tests decide (no exception)")
calls = []
det = vw.SpillDetector(p2, room_mib=13998, total_mib=16304, others=lambda: calls.append(1) or 1118.0)
feed_all(det, [(12780, 8.0)] * 3 + [(13090, 1141.8)] * 20, dt=2.0)
check(1 <= len(calls) <= 3, f"the others' use is read at most every {vw.OTHERS_EVERY_S} s ({len(calls)} reads in 40 s)")
check("within 256 MiB of full" in vw.RULE_LABEL, "the warning's rule label names the full test (critic F2)")

print("pinned sizes not known: eviction signature only (F-3)")
det = vw.SpillDetector(u, room_mib=13505)
ev = feed_all(det, [(13100, 663.0)] * 3 + [(13100, 900.0)] * 4)
check(ev == [], "shared up with dedicated flat: not counted (it may be a pinned buffer)")
det = vw.SpillDetector(vw.Pinned(), room_mib=13505)
ev = feed_all(det, [(13100, 663.0)] * 3 + [(12850, 900.0)] * 3)
check(len(ev) == 1 and ev[0]["weak"], "dedicated down 250 and shared up 237: a spill, marked weak")
det = vw.SpillDetector(vw.Pinned(), room_mib=13505)
ev = feed_all(det, [(13300, 5000.0)])
check(ev == [], "no at-start warning when the pinned sizes are not known")

print("lines")
ln = vw.warning_line({"kind": "spill", "ded": 12900, "sha": 900, "moved": 237, "ded_peak": 13100, "pinned": 663, "weak": False}, others_mib=2400, ncmoe="7")
check(ln.startswith("njae: warning: GPU spill:") and "237 MiB" in ln and "other programs hold 2400 MiB" in ln and "--n-cpu-moe 8" in ln and "not measured" in ln, "warning line: figures, the others, the labelled hint")
check("another program" in ln and "own memory grew" in ln and "moves back" not in ln, "both causes named, no promise that it moves back (F-1)")
ln2 = vw.warning_line({"kind": "spill", "ded": 1, "sha": 2, "moved": 3, "ded_peak": 4, "pinned": None, "weak": True}, ncmoe=None)
check("--n-cpu-moe" not in ln2 and "not known at this log level" in ln2, "no hint without a known --n-cpu-moe; the weak mode is said")
check(vw.start_line(False, True) is None and vw.start_line(True, True).startswith("njae: GPU spill watch: on") and "--no-vram-watch" in vw.start_line(True, True), "start line: none on Linux, one on Windows naming the off flag")
check("off" in vw.start_line(True, False) and "dedicated to shared" in vw.start_line(True, True, pinned_known=False), "start line: off, and the weak mode")
check(vw.plan_line(False, True).startswith("GPU spill watch: off (Windows only"), "plan line on Linux")
check(vw.enabled([], {}) and not vw.enabled(["--no-vram-watch"], {}) and not vw.enabled([], {"MOE_CACHE_VRAM_WATCH": "0"}) and vw.enabled(["--exact"], {}), "off flag and env; --exact keeps it")

print("recorded PDH instance names (F-8)")
items = [("pid_4242_luid_0x00000000_0x0000d1a5_phys_0", 734003200.0), ("pid_4242_luid_0x00000000_0x0000e2b6_phys_0", 10485760.0),
         ("pid_42_luid_0x00000000_0x0000d1a5_phys_0", 999999999.0), ("pid_14242_luid_0x00000000_0x0000d1a5_phys_0", 1.0)]
check(abs(vw.sum_items(items, 4242) - 710.0) < 0.01, f"this pid only, both adapters summed ({vw.sum_items(items, 4242):.2f} MiB)")
check(abs(vw.sum_items(items, 4242, (0, 0xD1A5)) - 700.0) < 0.01, "the picked adapter's LUID only")
check(vw.sum_items(items, 7) is None, "no instance of the pid: None (not 0)")
check(vw.counter_paths(4242)["sha"] == r"\GPU Process Memory(pid_4242_*)\Shared Usage", "the counter path names the pid")

class FakeCounters:
    def __init__(self, rows):
        self.rows = list(rows); self.cur = None; self.closed = False
    def collect(self):
        self.cur = self.rows.pop(0) if self.rows else None
        return self.cur is not None
    def read(self, key):
        d, s = self.cur
        return [("pid_9_luid_0x00000000_0x00000001_phys_0", (d if key == "ded" else s) * 1048576.0)]
    def close(self):
        self.closed = True

print("the loop, fake clock and fake counters")
steps = [(13100, 663.0)] * 4 + [(12900, 900.0)] * 3
fc = FakeCounters(steps)
smp = vw.PdhSampler(9, counters=fc)
n = {"i": 0}
def alive():
    n["i"] += 1
    return n["i"] < 40 and bool(fc.rows)
said, st, slept = [], {}, []
det = vw.run(9, said.append, alive, lambda: True, pc_pinned(), room_mib=13505, ncmoe="7", others=lambda: 2400.0, sampler=smp, sleep=slept.append, clock=lambda: 0.0, state=st)
check(det is st.get("det") and det.n >= 6, f"the loop read every fake sample ({det.n if det else None})")
check(sum(1 for m in said if m.startswith("njae: warning: GPU spill:")) == 1 and any("other programs hold 2400 MiB" in m for m in said), "one warning, with the others read at the warning")
check(slept[0] == vw.SETTLE_S and set(slept[1:]) == {vw.EVERY_S}, f"settle, then every {vw.EVERY_S} s ({slept[:3]})")
check(fc.closed, "the PDH query is closed when the server ends")
s = vw.summary_line(st)
check(s and s.startswith("njae: GPU spill watch:") and "1 warning(s)" in s and "readings" in s, f"exit summary line ({s})")
check(vw.summary_line({}) is None, "no summary before the first reading")
check("no reading taken" in (vw.summary_line({"said": True}) or ""), "main 12-31 (rule 8): ready, then ended before the first reading: one line, not silence")
# critic-2 N1 (rule 8): the counters cannot be built after the settle (PdhSampler raises): the exit line names the stop, never "ended within N s of ready"
_real_pdh = vw.PdhSampler
class _NoPdh:
    def __init__(self, *a, **k):
        raise OSError("PDH not here")
vw.PdhSampler = _NoPdh
try:
    said, st = [], {"said": True}
    r = vw.run(9, said.append, lambda: True, lambda: True, pc_pinned(), sleep=lambda s: None, clock=lambda: 0.0, state=st)
finally:
    vw.PdhSampler = _real_pdh
s = vw.summary_line(st) or ""
check(r is None and st.get("settled") and "OSError: PDH not here" in st.get("stopped", ""), f"N1: the watch marks the settle and its stop ({st})")
check("the watch stopped before its first reading: OSError: PDH not here" in s and "within" not in s, f"N1: the exit line names the stop, no 5 s claim ({s})")
check(any("GPU spill watch: stopped (OSError: PDH not here)" in m for m in said), "N1: the stop itself is still said once")
s = vw.summary_line({"said": True, "settled": True}) or ""
check("no reading taken" in s and "within" not in s, f"N1: past the settle with no reading: no time claim ({s})")
check("within %d s of ready" % vw.SETTLE_S in (vw.summary_line({"said": True}) or ""), "N1: ended inside the settle: the time claim stays")

print("slow samples move the interval to 10 s")
fc = FakeCounters([(13100, 663.0)] * 8)
t = {"v": 0.0}
def clock():
    t["v"] += 0.06              # every reading 60 ms (start and end calls each add)
    return t["v"]
said, slept = [], []
vw.run(9, said.append, lambda: bool(fc.rows), lambda: True, pc_pinned(), sampler=vw.PdhSampler(9, counters=fc), sleep=slept.append, clock=clock)
check(any("reading every 10 s" in m for m in said) and slept[-1] == vw.SLOW_EVERY_S, f"said once, interval 10 s ({slept[-2:]})")

print("counters never readable: one stop line")
said = []
fc = FakeCounters([])
vw.run(9, said.append, lambda: True, lambda: True, pc_pinned(), sampler=vw.PdhSampler(9, counters=fc), sleep=lambda s: None, clock=lambda: 0.0)
check(len(said) == 1 and "stopped" in said[0] and "at all" in said[0], f"stop line ({said})")

print("the server ends before ready: nothing said")
said = []
r = vw.run(9, said.append, lambda: False, lambda: False, pc_pinned(), sampler=vw.PdhSampler(9, counters=FakeCounters([])), sleep=lambda s: None)
check(r is None and said == [], "no reading, no line")

print("a sampler that raises: one stop line, no exception")
class Boom:
    def sample(self):
        raise RuntimeError("x")
said = []
vw.run(9, said.append, lambda: True, lambda: True, pc_pinned(), sampler=Boom(), sleep=lambda s: None, clock=lambda: 0.0)
check(len(said) == 1 and "stopped (RuntimeError" in said[0], f"({said})")

print("ENGINE-1876 (review item 16): a reading needs both counters; a missing one stops the watch with a warning that names it")
class SeqSampler:
    def __init__(self, rows):
        self.rows = list(rows)
    def sample(self):
        return self.rows.pop(0) if self.rows else (None, None)
for rows, lost, ever in (([(13100.0, None)] * 3, "'Shared Usage'", False), ([(13100.0, 663.0)] + [(13100.0, None)] * 3, "'Shared Usage'", True),
                         ([(None, 663.0)] * 3, "'Dedicated Usage'", False)):
    said = []
    smp = SeqSampler(rows); n = {"i": 0}
    def alive():
        n["i"] += 1
        return n["i"] < 20
    det = vw.run(9, said.append, alive, lambda: True, pc_pinned(), sampler=smp, sleep=lambda s: None, clock=lambda: 0.0)
    check(len(said) == 1 and said[0].startswith("njae: warning: GPU spill watch: stopped") and lost in said[0]
          and (("3 times in a row" in said[0]) if ever else ("at all" in said[0])), f"{rows[-1]} x{len(rows)}: one warning stop naming {lost} ({said})")
    check(det is not None and det.n == (1 if ever else 0), f"the half readings never reach the detector ({det.n if det else None})")
said = []
smp = SeqSampler([(13100.0, None), (13100.0, None), (13100.0, 663.0), (13100.0, None), (13100.0, None)]); n = {"i": 0}
def alive():
    n["i"] += 1
    return n["i"] < 6
vw.run(9, said.append, alive, lambda: True, pc_pinned(), sampler=smp, sleep=lambda s: None, clock=lambda: 0.0)
check(not any("stopped" in m for m in said), f"two half readings, a full one, two more: no stop (the count restarts) ({said})")

print("ENGINE-1876 (review item 11): the card's adapter LUID")
A = lambda name, lo, ded_gib, sw=False: {"name": name, "luid": (0, lo), "dedicated": int(ded_gib * 2**30), "software": sw}
basic = A("Microsoft Basic Render Driver", 0x99, 0, True)
r = vw.resolve_luid("AMD Radeon RX 9070 XT (RADV GFX1201)", 16304, [A("AMD Radeon RX 9070 XT", 0xd1a5, 15.9), basic], "")
check(r[0] == (0, 0xd1a5) and not r[2], f"one hardware adapter (the software one skipped) ({r})")
igpu = A("AMD Radeon(TM) Graphics", 0xe2b6, 0.5)
r = vw.resolve_luid("AMD Radeon RX 9070 XT", 16304, [igpu, A("AMD Radeon RX 9070 XT", 0xd1a5, 15.9), basic], "")
check(r[0] == (0, 0xd1a5) and not r[2], f"iGPU + card: the card by name ({r})")
r = vw.resolve_luid("NVIDIA GeForce RTX 4070", 12282, [A("NVIDIA GeForce RTX 4070", 1, 12), A("NVIDIA GeForce RTX 4070", 2, 12)], "")
check(r[0] is None and r[2] and "2 of the 2" in r[1], f"two identical cards: ambiguous, said ({r})")
r = vw.resolve_luid("NVIDIA GeForce RTX 4070", 12282, [A("NVIDIA GeForce RTX 4070", 1, 12), A("NVIDIA GeForce RTX 4070 Ti SUPER", 2, 16)], "")
check(r[0] == (0, 1) and not r[2], f"two cards of one name family: the one of the listed size ({r})")
r = vw.resolve_luid("Radeon RX 9070 XT (RADV GFX1201)", 16304, [igpu, A("AMD Radeon(TM) RX 9070 XT Graphics", 0xd1a5, 15.9)], "")
check(r[0] == (0, 0xd1a5) and not r[2] and "16304 MiB" in r[1], f"critic F1: iGPU + card, the names spelled differently: the only adapter of the card's size ({r})")
r = vw.resolve_luid("Intel(R) Arc(TM) A770", 16000, [A("AMD Radeon RX 7600", 1, 8), A("NVIDIA GeForce RTX 3060", 2, 12)], "")
check(r[0] is None and r[2] and "none of the 2" in r[1], f"no adapter by that name among several: ambiguous ({r})")
TXT = (r"\GPU Adapter Memory(luid_0x00000000_0x0000D1A5_phys_0)\Dedicated Usage|2013265920;"
       r"\GPU Adapter Memory(luid_0x00000000_0x0000E2B6_phys_0)\Dedicated Usage|4194304000")
r = vw.resolve_luid("AMD Radeon RX 9070 XT", 16304, [], TXT)
check(r[0] is None and r[2], f"no DXGI list, two adapters in the counters: ambiguous ({r})")
r = vw.resolve_luid("AMD Radeon RX 9070 XT", 16304, [], TXT.split(";")[0])
check(r[0] == (0, 0xd1a5) and not r[2], f"no DXGI list, one adapter in the counters: that one ({r})")
r = vw.resolve_luid("AMD Radeon RX 9070 XT", 16304, [], "")
check(r[0] is None and not r[2], f"nothing names an adapter: not known, not ambiguous (nothing to mix) ({r})")

print("ENGINE-1876 (review item 11): the others' use and the server's own use read only the card's adapter")
import gguf_plan as gp   # noqa: E402
# the iGPU (e2b6) is the busiest adapter here: before, the others came from it and were compared with the card's room
T = TXT + (r";\GPU Process Memory(pid_7_luid_0x00000000_0x0000d1a5_phys_0)\Dedicated Usage|1048576000"
           r";\GPU Process Memory(pid_8_luid_0x00000000_0x0000e2b6_phys_0)\Dedicated Usage|3145728000"
           r";\GPU Process Memory(pid_9_luid_0x00000000_0x0000d1a5_phys_0)\Dedicated Usage|524288000"
           r";\GPU Process Memory(pid_9_luid_0x00000000_0x0000d1a5_phys_0)\Shared Usage|104857600"
           r";\GPU Process Memory(pid_9_luid_0x00000000_0x0000e2b6_phys_0)\Dedicated Usage|209715200"
           r";\GPU Process Memory(pid_9_luid_0x00000000_0x0000e2b6_phys_0)\Shared Usage|314572800")
old = gp.others_dedicated_mib(T, exclude_pid=9)
new = gp.others_dedicated_mib(T, exclude_pid=9, luid=(0, 0xd1a5))
check(abs(old - 3000) < 1 and abs(new - 1000) < 1, f"others: busiest adapter {old:.0f} MiB (old), the card {new:.0f} MiB with its LUID")
d0, s0 = gp.parse_gpu_process_counters(T, 9)
d1, s1 = gp.parse_gpu_process_counters(T, 9, (0, 0xd1a5))
check(abs(d0 - 700) < 1 and abs(s0 - 400) < 1 and abs(d1 - 500) < 1 and abs(s1 - 100) < 1, f"own use: all adapters {d0:.0f}/{s0:.0f} MiB, the card {d1:.0f}/{s1:.0f} MiB")
items = [("pid_9_luid_0x00000000_0x0000d1a5_phys_0", 524288000.0), ("pid_9_luid_0x00000000_0x0000e2b6_phys_0", 209715200.0)]
check(abs(vw.sum_items(items, 9, (0, 0xd1a5)) - 500) < 1 and abs(vw.sum_items(items, 9) - 700) < 1, "the spill watch's sampler sums only the card's instances with its LUID")

print("LAUNCHER-1744 n1228p1869 (PC RX 9070 XT, Qwen4-35B-A3B UD-Q4_K_M 64k -ub 4096, kit 77bafb5f; raw records kept outside this repository): the block's own placement line")
P1869_HOST = ["llama_context: Vulkan_Host  output buffer size =     3.79 MiB", "sched_reserve: Vulkan_Host compute buffer size =   321.95 MiB"]
def p1869(place=None, mib=977.0):
    p = vw.Pinned(); p.set_llama(P1869_HOST, True)
    p.feed("njae: pinned host buffer: +484.13 MiB for a hand-over compute buffer, plugin total 484.13 MiB")
    if place:      # the plugin's 0131 line, said at warm-up before ready (block size about 980 MiB, from the run notes: the old kit printed no line)
        p.feed(f"njae: GPU block buffer: {mib:.1f} MiB in {place} memory (Vulkan0)")
    p.feed("njae: pinned host buffer: +32.00 MiB for the long-prompt block's read-back, plugin total 516.13 MiB")
    return p
q = p1869("host_visible")
check(q.block_place == "host_visible" and abs(q.block_mib - 977.0) < 0.01 and abs(q.total() - (325.74 + 516.13)) < 0.01, "the block line is read and is not counted as pinned")
r = vw.Pinned(); r.feed(b"moe-cache: GPU block buffer: 67.8 MiB in device_local memory (Vulkan1_DeviceLocal)")
check(r.block_place == "device_local" and abs(r.block_mib - 67.8) < 0.01, "the laptop smoke's real line (bytes) is read")
ROOM_1869 = 13701                                              # the plan's 13.38 GiB
ARM_P = [(12307, 1834.0)] * 3 + [(12462, 1834.0)] * 4         # gtm samples of arm P: the block was placed at warm-up, so the baseline already holds it
det = vw.SpillDetector(p1869("host_visible"), room_mib=ROOM_1869)
ev = feed_all(det, ARM_P)
check(len(ev) == 1 and ev[0]["kind"] == "block_host_visible" and 985 <= ev[0]["moved"] <= 1000, f"arm P (host_visible block, residual ~990 MiB, block 7.85x slower): one warning ({[(e['kind'], round(e['moved'])) for e in ev]})")
w = vw.warning_line(ev[0], None, "27") if ev else ""
check("GPU block buffer (977.0 MiB) is in host-visible memory" in w and "rule of ours" in w and "--n-cpu-moe 28" not in w and "NJAE_GPU_DEVICE_LOCAL=1" in w
      and "would not move it" in w, f"its line names the block, the rule label and, with room left (12462 + 977 under 13701), the buffer-type hint, not a CPU layer (LAUNCHER-1685) ({w[:160]})")
wf = vw.warning_line(dict(ev[0], ded=13000.0), None, "27") if ev else ""
check("--n-cpu-moe 28" in wf and "NJAE_GPU_DEVICE_LOCAL" not in wf, "a block on a full card (13000 + 977 over 13701) keeps the one-more-layer hint")
wn = vw.warning_line(dict(ev[0], room_mib=None), None, "27") if ev else ""
check("--n-cpu-moe 28" in wn and "NJAE_GPU_DEVICE_LOCAL" not in wn, "room not known: the old hint")
# LAUNCHER-1685 (PC 12-31, n1230night8h item 020, kit 71b6f292): the real readings, block reported host_visible, shared beyond the pinned buffers +505 MiB, card with room
pn = vw.Pinned(); pn.set_llama(P1869_HOST, True)
pn.feed("njae: pinned host buffer: +242.06 MiB for a hand-over compute buffer, plugin total 242.06 MiB")
pn.feed("njae: GPU block buffer: 170.0 MiB in host_visible memory (Vulkan0)")      # the night's first blocks (113-170 MiB) sat in VRAM: no rise
dn = vw.SpillDetector(pn, room_mib=13972)
evn = feed_all(dn, [(12589.0, pn.total() + 64.0)] * 3)
pn.feed("njae: GPU block buffer: 501.1 MiB in host_visible memory (Vulkan0)")      # the 8035-token turn grows it: shared rises ~505 MiB, dedicated does not fall
evn += feed_all(dn, [(12589.0, pn.total() + 569.0)] * 4, t0=6.0)
wl = vw.warning_line(evn[0], 1147, "7") if evn else ""
check([e["kind"] for e in evn] == ["block_host_visible"] and "NJAE_GPU_DEVICE_LOCAL=1" in wl and "--n-cpu-moe 8" not in wl, f"the 12-31 night: a block warning with the buffer-type hint ({[e['kind'] for e in evn]}, {wl[-200:]})")
check("did not report where" not in dn.summary(), f"the summary does not say the plugin did not report a block it reported ({dn.summary()[-220:]})")
check(det.warnings == 1 and "GPU block buffer 977.0 MiB in host_visible memory" in det.summary(), "the summary names the block's placement")
det = vw.SpillDetector(p1869(None), room_mib=ROOM_1869)
ev = feed_all(det, ARM_P)
check(ev == [] and "GPU block placement not reported" in det.summary(), "the same readings with no block line (the old kit): the old rule, no warning, the summary says the placement was not reported (the silent miss stays visible)")
ARM_H = [(13152, 1358.0)] * 3 + [(13387, 1358.0)] * 4         # arm H (GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1): residual 516 MiB, block fast (0.96x)
det = vw.SpillDetector(p1869("device_local"), room_mib=ROOM_1869)
ev = feed_all(det, ARM_H)
check(ev == [], f"arm H (device_local block, residual 516 MiB): no warning ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(p1869("host_visible"), room_mib=ROOM_1869)
ev = feed_all(det, ARM_H)
check(ev == [], "residual 516 MiB under 90 % of a 977 MiB host_visible block: no block warning")
det = vw.SpillDetector(p1869("host_visible"), room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 1834.0), (12307, 900.0), (12307, 1834.0), (12307, 900.0)])
check(ev == [], "a host_visible block covered in one reading at a time: no warning (2 in a row needed)")
det = vw.SpillDetector(p1869("host", 178.5), room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 842.0)] * 4)
check(len(ev) == 1 and ev[0]["kind"] == "block_host" and "in host memory, not on the card" in vw.warning_line(ev[0]), "a host block warns at once, whatever the residual")
det = vw.SpillDetector(p1869("unknown"), room_mib=ROOM_1869)
ev = feed_all(det, ARM_P)
check(ev == [] and "the plugin's line said unknown" in det.summary(), "unknown: the old rule, and the summary says so")
p = p1869(None); det = vw.SpillDetector(p, room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 842.0)] * 3)
p.feed("njae: GPU block buffer: 977.0 MiB in host_visible memory (Vulkan0)")       # a later first long prompt places the block after the baseline
ev += feed_all(det, [(12307, 1834.0)] * 3, t0=6.0)
check([e["kind"] for e in ev] == ["block_host_visible"] and det.warnings == 1, f"a block placed after the baseline: one warning, not two ({[e['kind'] for e in ev]})")
check(vw.demand_spill({"kind": "block_host_visible", "moved": 990.0}, 0, {"device": "x"}, None) is False, "a block warning writes no demand record (kind 'spill' only)")
print("critic-2 F1-F3 on fd48af3f: a healthy residual, a full card, no plugin")
det = vw.SpillDetector(p1869("host_visible", 96.0), room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 841.9 + 875.0)] * 6)
check(ev == [], f"F1: a 96 MiB host_visible block placed at warm-up with a healthy 875 MiB residual (P2 12-26's size): no warning ({[e['kind'] for e in ev]})")
det = vw.SpillDetector(p1869("host_visible", 500.0), room_mib=ROOM_1869)
ev = feed_all(det, [(12307, 841.9 + 516.0)] * 6)
check(ev == [], "F1: a 500 MiB host_visible block with arm H's 516 MiB residual: no warning (the level rule needs 900 MiB)")
def later_block(mib, rise, room=ROOM_1869, ded=12307, base=300.0):
    p = p1869(None); det = vw.SpillDetector(p, room_mib=room)
    ev = feed_all(det, [(ded, 841.9 + base)] * 4)
    p.feed(f"njae: GPU block buffer: {mib:.1f} MiB in host_visible memory (Vulkan0)")
    ev += feed_all(det, [(ded, 841.9 + base + rise)] * 4, t0=8.0)
    return det, ev
det, ev = later_block(178.5, 180.0)
check([e["kind"] for e in ev] == ["block_host_visible"], f"F1: a 178.5 MiB block placed after the readings began, residual rose 180 MiB with it: one warning ({[e['kind'] for e in ev]})")
det, ev = later_block(178.5, 60.0)
check(ev == [], "F1: the same block with a residual rise of 60 MiB (it stayed on the card): no warning")
p = p1869("host_visible"); det = vw.SpillDetector(p, room_mib=ROOM_1869)
ev = feed_all(det, ARM_P[:1])
p.feed("njae: GPU block buffer: 977.0 MiB in host_visible memory (Vulkan0)")       # the same line again at the next upload
ev += feed_all(det, ARM_P[1:], t0=2.0)
check([e["kind"] for e in ev] == ["block_host_visible"], f"F1: the same line repeated at the next upload is no news: arm P still warns once ({[e['kind'] for e in ev]})")
det, ev = later_block(977.0, 992.0, room=12500, ded=12400, base=0.0)
check([e["kind"] for e in ev] == ["block_host_visible"] and det.warnings == 1, f"F2: a full card (dedicated within 256 MiB of the room): the block warning only, no second 'spill' warning ({[e['kind'] for e in ev]})")
nop = vw.Pinned(); nop.set_llama(P1869_HOST, True)
det = vw.SpillDetector(nop, room_mib=ROOM_1869); feed_all(det, [(12307, 330.0)] * 4)
check("placement" not in det.summary(), "F3: no plugin line at all (stock llama-server): the summary says nothing about a block")
det = vw.SpillDetector(p2, room_mib=13998)
feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3)
check("cannot be told from a slow block" in det.summary(), "P2's grown residual without a block line no longer says 'not a spill'")
p2.feed("njae: GPU block buffer: 96.0 MiB in device_local memory (Vulkan0_DeviceLocal)")
det = vw.SpillDetector(p2, room_mib=13998)
feed_all(det, [(12780, 8.0)] * 3 + [(12781, 875.3)] * 3)
check("host-visible memory, not the plugin's GPU block" in det.summary(), "with a device_local block line it says the growth is not the block")

print("LAUNCHER-1932 (PC 12-29, the 09:22 bluescreen run: llama-server dedicated 12731 MiB, shared 2718 MiB, pinned 1720 MiB, room 13.5 GiB, plan 2.4 GiB over)")
pb = vw.Pinned(); pb.set_llama(["sched_reserve:  Vulkan_Host compute buffer size =   150.49 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB",
                                "load_tensors:  Vulkan_Host model buffer size =  1566.19 MiB"], True)
det = vw.SpillDetector(pb, room_mib=13824)
check(feed_all(det, [(12731, 2718.0)] * 4) == [], "as before: dedicated 800 MiB under the room, no plan figure: nothing said (the gap of 09:22)")
det = vw.SpillDetector(pb, room_mib=13824, plan_over_mib=2.4 * 1024)
ev = feed_all(det, [(12731, 2718.0)] * 4)
check(len(ev) == 1 and ev[0]["kind"] == "at_start" and 2555 < ev[0]["moved"] < 2575, f"with the launcher's over-room figure: warned at start, ~2564 MiB beyond compute + output (LAUNCHER-1937: the model buffer is not in shared; was ~998) ({[(e['kind'], e['moved']) for e in ev]})")
line = vw.warning_line(ev[0]) if ev else ""
check("estimated 2.4 GiB over the GPU room" in line and "beyond its compute and output host buffers" in line, f"the line names the plan's over-room estimate ({line[:160]})")
det = vw.SpillDetector(pb, room_mib=13824, plan_over_mib=2.4 * 1024)
check(feed_all(det, [(12731, 214.0)] * 4) == [], "the plan figure alone is not a warning: the residual must be there too (60 MiB)")

print("LAUNCHER-1937 (PC 12-29, the LAUNCHER-1932 screen warm-up: pinned 2425.25 MiB = compute 150.49 + output 3.79 + model 2270.97, shared 308 MiB, clean)")
pw = vw.Pinned(); pw.set_llama(["sched_reserve:  Vulkan_Host compute buffer size =   150.49 MiB", "llama_context:  Vulkan_Host  output buffer size =     3.79 MiB",
                                "load_tensors:  Vulkan_Host model buffer size =  2270.97 MiB"], True)
check(abs(pw.total() - 154.28) < 0.01 and abs(pw.llama_model_mib - 2270.97) < 0.01, f"only compute + output count as pinned in shared memory ({pw.total():.2f} MiB)")
check(abs(pb.total() - 154.28) < 0.01, "the 09:22 lines: compute + output only, the model buffer apart")
det = vw.SpillDetector(pw, room_mib=14221)
ev = feed_all(det, [(14566, 308.0)] * 6)
check(ev == [], f"the clean warm-up start (residual 154 MiB, card full) does not warn at start ({[(e['kind'], e['moved']) for e in ev]})")
det = vw.SpillDetector(pw, room_mib=14221)
ev = feed_all(det, [(14566, 2718.0)] * 4)
check(len(ev) == 1 and ev[0]["kind"] == "at_start", f"the same plan with the 09:22 shared figure warns at start ({[(e['kind'], e['moved']) for e in ev]})")
line = vw.warning_line({"kind": "spill", "ded": 14811.0, "sha": 335.0, "moved": 334.0, "ded_peak": 15003.0, "pinned": pw.total(), "weak": False}, others_mib=898)
check("shared GPU memory beyond its compute and output host buffers rose about 334 MiB since its first readings" in line and "Windows moved" not in line and "pinned compute + output host buffers 154 MiB" in line,
      f"main 12-29: the growth line says the measured rise, not a cause, and names what the pinned figure counts ({line[:200]})")
det = vw.SpillDetector(pw, room_mib=14221)      # screen run 1's trace (hand watch, every 10 s; the launcher reads every 2 s): 1.7 MiB after ready, 127 at the first request, 335 at 17:26
ev = feed_all(det, [(13200, 1.7)] * 5 + [(15003, 127.4)] * 5 + [(14811, 335.0)] * 3)
line = vw.warning_line(ev[0], others_mib=898) if ev else ""
check("beyond its compute and output host buffers rose about 181 MiB" in line and "shared 335 MiB" in line, f"critic-2 F1 on 6c2b49a0: the line's own figures agree (181 beyond the buffers, shared 335) ({line[:220]})")
check(len(ev) == 1 and ev[0]["kind"] == "spill" and 175 < ev[0]["moved"] < 185, f"LAUNCHER-1937: the baseline is floored at 0, so run 1 reads about 181 MiB, not 334 (dedicated 192 MiB under its peak: a likely real move) ({[(e['kind'], round(e['moved'])) for e in ev]})")
chk = vw.SpillDetector(pw, room_mib=14221)
feed_all(chk, [(14566, 308.0)] * 3)
check("residual (shared minus pinned) 154 to 154 MiB" in chk.summary(), f"the summary's residual uses compute + output ({chk.summary()[:120]})")

# LAUNCHER-1937 note (critic-2 12-29): with the plugin on, its pinned buffers are subtracted too, and every text says so
lp = vw.warning_line({"kind": "spill", "ded": 12900, "sha": 900, "moved": 237, "ded_peak": 13100, "pinned": 599, "plugin_mib": 258, "weak": False}, others_mib=None, ncmoe=None)
check("beyond its compute and output host buffers and the plugin's pinned buffers rose about 237 MiB" in lp and "pinned compute + output host buffers 341 MiB + the plugin's 258 MiB" in lp, f"plugin on: the rise line names the plugin's buffers ({lp[:220]})")
la = vw.warning_line({"kind": "at_start", "ded": 12900, "sha": 900, "moved": 600, "ded_peak": 13100, "pinned": 599, "plugin_mib": 258, "weak": False})
check("shared system memory beyond its compute and output host buffers and the plugin's pinned buffers" in la, "plugin on: the at-start line names them too")
lo = vw.warning_line({"kind": "spill", "ded": 12900, "sha": 900, "moved": 237, "ded_peak": 13100, "pinned": 154, "plugin_mib": 0.0, "weak": False})
check("plugin" not in lo and "pinned compute + output host buffers 154 MiB" in lo, "plugin off: as before")
check("and the plugin's pinned buffers" in vw.start_line(True, True, True, plugin=True) and "plugin" not in vw.start_line(True, True, True), "ready line: names the plugin's buffers only when it is on")
print(f"\n{'FAILED: ' + str(len(fails)) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
# ==== end: vram_watch_test ====
# ==== case: vram_watch_wiring_test ====
#!/usr/bin/env python3
"""LAUNCHER-1744: the launcher's wiring of the GPU spill watch and the stall heartbeat (bin/moe_cache.py watches_start / watches_end, the reader-thread feed, the off flags).
A fake child process, fake PDH readings and a fake /slots: no server, no GPU.   python3 tests/vram_watch_wiring_test.py"""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-vramwatch-wiring-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ.pop("MOE_CACHE_VRAM_WATCH", None); os.environ.pop("MOE_CACHE_STALL_WATCH", None)
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

said = []
mc.say = lambda m, err=False: said.append(m)

class FakeP:
    def __init__(self, polls):
        self.pid, self.n = 4242, polls
    def poll(self):
        self.n -= 1
        return None if self.n > 0 else 0

class FakeSampler:
    def __init__(self, rows):
        self.rows = list(rows)
    def sample(self):
        return self.rows.pop(0) if self.rows else (None, None)

HOST = [b"sched_reserve:  Vulkan_Host compute buffer size =   342.45 MiB\n", b"llama_context:  Vulkan_Host  output buffer size =     3.79 MiB\n"]
CMD = ["llama-server", "-m", "x.gguf", "-ub", "2048", "--n-cpu-moe", "7", "--port", "8080"]
SLOTS = json.dumps([{"id": 0, "is_processing": False, "id_task": 1, "n_prompt_tokens_processed": 0, "next_token": [{"n_decoded": 0}]}])

print("Windows: spill watch and heartbeat start at ready, the pinned lines are fed, a spill is said, the summary comes at the end")
said.clear(); mc.WATCH_OFF[:] = []
seen = {"ready": True, "host_buf": HOST, "any_buf": True}
rows = [(13100, 663.0)] * 4 + [(12900, 900.0)] * 3
mc.watches_start(CMD, {}, FakeP(30), seen, 8080, windows=True, thread=False, http_get=lambda: (200, SLOTS), others=lambda: 2400.0,
                 sampler=FakeSampler(rows), sleep=lambda s: None, clock=lambda: 0.0)
check(len(seen.get("watch_feed") or []) == 2, f"two line feeds: the pinned lines and the heartbeat ({len(seen.get('watch_feed') or [])})")
check(any(m.startswith("njae: GPU spill watch: on") for m in said), "spill watch start line at ready")
check(not any("dedicated to shared" in m for m in said if m.startswith("njae: GPU spill watch: on")), "pinned sizes known from the ready lines: the full mode")
said.clear()
seen = {"ready": True, "host_buf": HOST, "any_buf": True}
class FeedFirst(FakeSampler):
    """the plugin's pinned line reaches the reader feed before the first reading, as in a real start (it is printed at its allocation)"""
    def sample(self):
        if not getattr(self, "fed", False):
            self.fed = True
            for f in seen["watch_feed"]:
                f(b"moe-cache: pinned host buffer: +317.00 MiB for hand-over compute, plugin total 317.00 MiB\n")
        return FakeSampler.sample(self)
mc.watches_start(CMD, {}, FakeP(30), seen, None, windows=True, thread=False, others=lambda: 2400.0,
                 sampler=FeedFirst([(13100, 663.0)] * 4 + [(12900, 900.0)] * 3), sleep=lambda s: None, clock=lambda: 0.0)
check(sum(m.startswith("njae: warning: GPU spill:") for m in said) == 1, f"one spill warning, with the plugin's pinned line fed through the reader feed ({[m[:60] for m in said]})")
check(any("--n-cpu-moe 8" in m and "other programs hold 2400 MiB" in m for m in said), "the warning names the others and the labelled hint from the command's --n-cpu-moe")
check(not any("stall heartbeat" in m for m in said), "no port: no heartbeat")
said.clear()
mc.watches_end(seen)
check(len(said) == 1 and said[0].startswith("njae: GPU spill watch:") and "readings" in said[0], f"the summary line at the end ({said})")

print("Linux: no spill watch, the heartbeat only")
said.clear()
seen = {"ready": True}
mc.watches_start(CMD, {}, FakeP(4), seen, 8080, windows=False, thread=False, http_get=lambda: (200, SLOTS), sleep=lambda s: None, clock=lambda: 0.0)
check(not any("spill" in m for m in said) and "vram_state" not in seen, "no spill line, no state")
check(any(m.startswith("njae: stall heartbeat: on") for m in said) and len(seen["watch_feed"]) == 1, "the heartbeat's start line and its line feed")
said.clear(); mc.watches_end(seen)
check(said == [], "no summary on Linux")

print("the off flags")
said.clear(); mc.WATCH_OFF[:] = ["--no-vram-watch", "--no-stall-watch"]
seen = {"ready": True}
mc.watches_start(CMD, {}, FakeP(4), seen, 8080, windows=True, thread=False, http_get=lambda: (200, SLOTS), sleep=lambda s: None, clock=lambda: 0.0)
check(any("GPU spill watch: off" in m for m in said) and any("stall heartbeat: off" in m for m in said) and len(seen["watch_feed"]) == 1 and seen.get("pinned") is not None, f"both off, one line each; only the pinned lines are still fed (the opt-in paging watch reads them) ({said})")
mc.WATCH_OFF[:] = []
os.environ["MOE_CACHE_STALL_WATCH"] = "0"
said.clear(); seen = {"ready": True}
mc.watches_start(CMD, {}, FakeP(4), seen, 8080, windows=False, thread=False, http_get=lambda: (200, SLOTS), sleep=lambda s: None, clock=lambda: 0.0)
check(said == ["njae: stall heartbeat: off (--no-stall-watch or NJAE_STALL_WATCH=0)"], f"the env turns the heartbeat off ({said})")
os.environ.pop("MOE_CACHE_STALL_WATCH")
a, extra, _ = mc.parse_args(["x.gguf", "--no-vram-watch"]) if hasattr(mc, "parse_args") else (None, None, None)
if a is not None:
    check(mc.WATCH_OFF == ["--no-vram-watch"] and a.no_vram_watch, "the launcher flag is parsed into WATCH_OFF")
mc.WATCH_OFF[:] = []

print("--device none: no spill watch")
said.clear(); seen = {"ready": True}
mc.watches_start(CMD + ["--device", "none"], {}, FakeP(4), seen, None, windows=True, thread=False, sleep=lambda s: None, clock=lambda: 0.0)
check(said == [] and "vram_state" not in seen, f"nothing ({said})")

print("the API key reaches the /slots poll")
got = {}
def fake_http(url, body=None, api_key=None, timeout=10):
    got.update(url=url, key=api_key, timeout=timeout)
    return 200, SLOTS
old = mc.http; mc.http = fake_http
said.clear()
mc.watches_start(CMD, {"LLAMA_API_KEY": "k123"}, FakeP(4), {"ready": True}, 8080, windows=False, thread=False, sleep=lambda s: None, clock=lambda: 0.0)
mc.http = old
check(got.get("url") == "http://127.0.0.1:8080/slots" and got.get("key") == "k123", f"loopback /slots with the server's key ({got.get('url')})")

print("critic F1: --sleep-idle-seconds N: no /slots request (it would wake the server and keep it awake), the start line says log-only")
for sleep_arg in (["--sleep-idle-seconds", "300"], ["--sleep-idle-seconds=60"]):
    got.clear(); said.clear(); mc.http = fake_http
    mc.watches_start(CMD + sleep_arg, {}, FakeP(4), {"ready": True}, 8080, windows=False, thread=False, sleep=lambda s: None, clock=lambda: 0.0)
    mc.http = old
    check("url" not in got, f"{sleep_arg}: no /slots request ({got.get('url')})")
    check(any("stall heartbeat: log-only (--sleep-idle-seconds" in m for m in said), f"{sleep_arg}: log-only start line ({said[:2]})")
got.clear(); said.clear(); mc.http = fake_http
mc.watches_start(CMD + ["--sleep-idle-seconds", "-1"], {}, FakeP(4), {"ready": True}, 8080, windows=False, thread=False, sleep=lambda s: None, clock=lambda: 0.0)
mc.http = old
check(got.get("url") == "http://127.0.0.1:8080/slots", "--sleep-idle-seconds -1 (llama.cpp's 'disabled'): /slots is polled as usual")

print("the reader feed in run_child_once: every line reaches the watches (source check)")
sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src  # noqa: E402  (the launcher as one text, include files spliced in)
src = launcher_src.read_launcher_src()
i = src.index("def run_child_once(")
body = src[i:i + 40000]
check('for f in seen.get("watch_feed") or ():' in body and "watches_start(cmd, env, p, seen, port)" in body and "watches_end(seen)" in body, "feed, start and end are wired in run_child_once")
check(body.index("watches_end(seen)") < body.index("say_exit(rc, seen"), "the summary comes before the exit verdict")

print(f"\n{'FAILED: ' + str(len(fails)) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
# ==== end: vram_watch_wiring_test ====
# ==== case: stall_watch_test ====
#!/usr/bin/env python3
"""LAUNCHER-1744: the stall heartbeat (planner/stall_watch.py) on fake /slots JSON (the b13565 shape: server-context.cpp:884-903) and recorded log lines. No server.
   python3 tests/stall_watch_test.py"""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import stall_watch as sw   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def slot(sid, task, proc, pp, dec, flat=False):
    """One slot as b13565's to_json gives it (the fields the watch reads, plus a few it does not); flat=True: an older build's top-level n_decoded."""
    s = {"id": sid, "n_ctx": 65536, "speculative": False, "is_processing": proc}
    if task is not None:
        s.update(id_task=task, n_prompt_tokens=pp + 10, n_prompt_tokens_processed=pp, n_prompt_tokens_cache=0, params={})
        if flat:
            s["n_decoded"] = dec
        else:
            s["next_token"] = [{"has_next_token": proc, "has_new_line": False, "n_remain": -1, "n_decoded": dec}]
    return s

def J(*slots):
    return json.dumps(list(slots))

def run_seq(w, seq):
    """seq: [(t, slots json or 'noanswer')] -> every event of the ticks, in order."""
    out = []
    for t, x in seq:
        if x == "noanswer":
            w.feed_noanswer(t)
        else:
            w.feed_slots(t, sw.parse_slots(x))
        out += w.tick(t)
    return out

print("parse /slots")
p = sw.parse_slots(J(slot(0, 7, True, 2048, 15), slot(1, None, False, 0, 0)))
check(p == [(0, 7, True, 2048, 15), (1, None, False, 0, 0)], f"next_token[0].n_decoded and n_prompt_tokens_processed are read ({p})")
check(sw.parse_slots(J(slot(0, 7, True, 5, 9, flat=True)))[0][4] == 9, "an older build's top-level n_decoded too")
check(sw.parse_slots("not json") is None and sw.parse_slots('{"error": 1}') is None, "a non-list answer is not a slot list")

print("healthy decode at 20 tok/s: no alarm")
w = sw.StallWatch(ub=2048)
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 + 2 * i, J(slot(0, 1, True, 4096, 40 * (i + 1)))) for i in range(100)]
ev = run_seq(w, seq)
check(ev == [], f"no event ({ev[:1]})")
check(w.phase == "decode" and w.decode_s() == sw.DECODE_FLOOR_S, f"decode threshold is the 10 s floor at 2 s gaps... ({w.decode_s()})")

print("decode stalls: one warning at 10 s, one resumed line")
w = sw.StallWatch(ub=2048)
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 + 2 * i, J(slot(0, 1, True, 4096, 40 * (i + 1)))) for i in range(10)]
seq += [(22 + 2 * i, J(slot(0, 1, True, 4096, 400))) for i in range(8)]              # flat from t=20
seq += [(40, J(slot(0, 1, True, 4096, 401)))]
ev = run_seq(w, seq)
kinds = [e["kind"] for e in ev]
check(kinds == ["stall", "resumed"], f"stall then resumed ({kinds})")
check(ev and ev[0]["phase"] == "decode" and ev[0]["answered"] is True and 10 <= ev[0]["for"] <= 12, f"decode stall, /slots answered, said at 10-12 s ({ev[0] if ev else None})")
check("at least" in sw.event_line(ev[0]) and "not stopped" in sw.event_line(ev[0]) and "not measured" in sw.event_line(ev[0]), "the stall line (N2 'at least', never stops the server, labelled)")

print("B2: a slow first prompt batch (-ub 4096 at 24 tok/s = 170 s) does not alarm; a really stuck one does")
w = sw.StallWatch(ub=4096)
check(abs(w.prompt_s() - 4096 / 20) < 0.01, f"first-batch limit -ub / 20 tok/s ({w.prompt_s():.0f} s)")
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 * i, J(slot(0, 1, True, 0, 0))) for i in range(1, 86)] + [(172, J(slot(0, 1, True, 4096, 0)))]
check(run_seq(w, seq) == [], "170 s first batch: no alarm")
check(abs(w.prompt_s() - 3 * 172) < 0.01, f"then the limit is 3 x the slowest batch ({w.prompt_s():.0f} s)")
w = sw.StallWatch(ub=512)
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 * i, J(slot(0, 1, True, 0, 0))) for i in range(1, 20)]
ev = run_seq(w, seq)
check([e["kind"] for e in ev] == ["stall"] and ev[0]["phase"] == "prompt" and 30 <= ev[0]["for"] <= 32, f"-ub 512 prompt flat for 30 s: one prompt stall ({ev[:1]})")

print("the first decode step after a long prompt takes the prompt limit")
w = sw.StallWatch(ub=2048)
seq = [(0, J(slot(0, 1, True, 0, 0))), (2, J(slot(0, 1, True, 2048, 0))), (4, J(slot(0, 1, True, 4096, 0))), (6, J(slot(0, 1, True, 4096, 1)))]
seq += [(6 + 2 * i, J(slot(0, 1, True, 4096, 1))) for i in range(1, 9)]          # 16 s with one token: still under the prompt limit (>= 30 s)
check(run_seq(w, seq) == [], "16 s after the first token: no decode alarm yet")

print("V2-2: two slots: one decodes, the other's long prompt batch is the progress")
w = sw.StallWatch(ub=2048)
seq = [(0, J(slot(0, 1, True, 100, 5), slot(1, 2, True, 0, 0)))]
for i in range(1, 15):          # slot 0 is flat while slot 1's prompt moves every 4 s (llama.cpp runs them in one batch loop)
    seq.append((2 * i, J(slot(0, 1, True, 100, 5), slot(1, 2, True, 2048 * (i // 2), 0))))
check(run_seq(w, seq) == [], "a flat slot during another slot's progress is not a stall (server-level progress)")

print("V2-4: back-to-back requests on one slot (n_prompt_tokens_processed resets)")
w = sw.StallWatch(ub=512)
seq = [(0, J(slot(0, 1, True, 0, 0))), (2, J(slot(0, 1, True, 512, 0))), (4, J(slot(0, 1, True, 512, 3))), (6, J(slot(0, 1, True, 512, 6))),
       (8, J(slot(0, 2, True, 0, 0))), (10, J(slot(0, 2, True, 512, 0))), (12, J(slot(0, 2, True, 512, 2)))]
ev = run_seq(w, seq)
check(ev == [] and w.last_move_t == 12, f"a new id_task counts as progress, the drop of its counters is not read as going back ({ev}, {w.last_move_t})")

print("idle: no alarm, a stall ends when the server goes idle")
w = sw.StallWatch()
check(run_seq(w, [(10 * i, J(slot(0, 1, False, 4096, 300))) for i in range(30)]) == [], "idle for 5 min: nothing")
w = sw.StallWatch(ub=512)
seq = [(0, J(slot(0, 1, True, 0, 0)))] + [(2 * i, J(slot(0, 1, True, 0, 0))) for i in range(1, 17)] + [(40, J(slot(0, 1, False, 0, 0)))]
ev = run_seq(w, seq)
check([e["kind"] for e in ev] == ["stall", "resumed"] and ev[1]["idle"] and "idle again" in sw.event_line(ev[1]), f"stalled, then the request ended ({[e['kind'] for e in ev]})")

print("V2-3: /slots not answering")
w = sw.StallWatch(ub=512)
seq = [(0, J(slot(0, 1, True, 0, 0))), (2, J(slot(0, 1, True, 512, 1)))] + [(2 + 2 * i, "noanswer") for i in range(1, 25)]
ev = run_seq(w, seq)
check(ev == [], f"50 s without an answer (a slot restore or a checkpoint can do that): no alarm ({ev[:1]})")
seq = [(52 + 2 * i, "noanswer") for i in range(1, 8)]
ev = run_seq(w, seq)
check([e["kind"] for e in ev] == ["stall"] and ev[0]["answered"] is False and "does not answer" in sw.event_line(ev[0]), f"over 60 s: one 'does not answer' stall ({ev[:1]})")
w = sw.StallWatch()
check(run_seq(w, [(0, J(slot(0, 1, False, 0, 0)))] + [(10 * i, "noanswer") for i in range(1, 20)]) == [], "no answer while idle: nothing (not busy)")

print("B5: log-only mode never alarms on decode")
w = sw.StallWatch(ub=512)
w.feed_unavailable(0, 401)
ev = w.tick(0)
check([e["kind"] for e in ev] == ["log_only"] and "HTTP 401" in sw.event_line(ev[0]) and "not seen" in sw.event_line(ev[0]), "one line: log-only, decode stalls not seen")
out = []
for t in range(0, 300, 2):
    out += w.tick(t)
check(out == [], "5 min with no log line at all (a healthy decode): nothing")
w.feed_log(300, "slot update_slots: id  0 | task 3 | prompt processing, n_tokens =   2048, progress = 0.25, t =   3.10 s / 660.32 tokens per second")
w.feed_log(304, b"slot update_slots: id  0 | task 3 | prompt processing, n_tokens =   4096, progress = 0.50, t =   7.10 s / 576.90 tokens per second")
out = []
for t in range(304, 304 + 40, 2):
    out += w.tick(t)
check([e["kind"] for e in out] == ["stall"] and out[0]["phase"] == "prompt" and out[0]["answered"] is None, f"prompt progress stopped at 50 %: one log-only prompt stall ({out[:1]})")
w.feed_log(350, "slot update_slots: id  0 | task 3 | prompt processing, n_tokens =   6144, progress = 0.75, t =  50 s / 120 tokens per second")
check([e["kind"] for e in w.tick(350)] == ["resumed"], "the next progress line: resumed")
w2 = sw.StallWatch()
w2.feed_unavailable(0, 404)
w2.tick(0)
w2.feed_log(1, "slot update_slots: prompt processing, n_tokens = 100, progress = 1.00, t = 3.0 s / 33 tokens per second")
check(all(w2.tick(t) == [] for t in range(1, 200, 2)), "a prompt that reached 100 % is not watched (decode follows: not visible)")

print("V2-1: device lost (Vulkan, b13565 texts)")
w = sw.StallWatch()
w.feed_log(5, "ggml_vulkan: device lost on Vulkan0, likely caused by previous submission (nodes 10 to 20):")
w.feed_log(5, "ggml_vulkan: device lost on Vulkan0")
ev = w.tick(5)
check([e["kind"] for e in ev] == ["device_lost"], f"said once ({[e['kind'] for e in ev]})")
ln = sw.event_line(ev[0])
check("still running" in ln and "every request" in ln and "stop it and start again" in ln and "exit" not in ln, "the line: still running, every request fails, stop and start (no 'exits')")
w = sw.StallWatch()
w.feed_log(1, "srv  update_slots: decode() failed: some other error")
check(w.tick(1) == [], "a decode() failure without a device-lost line is not called a device lost")

print("lines, flags")
check(sw.start_line(True).startswith("njae: stall heartbeat: on") and "--no-stall-watch" in sw.start_line(True) and "never stops" in sw.start_line(True), "start line names the off flag and that it takes no action")
check("off" in sw.start_line(False) and sw.plan_line(True).startswith("stall heartbeat: on"), "off line, plan line")
check(sw.enabled([], {}) and not sw.enabled(["--no-stall-watch"], {}) and not sw.enabled([], {"MOE_CACHE_STALL_WATCH": "0"}) and sw.enabled(["--exact", "--stock"], {}), "off flag and env; --exact / --stock keep it")

print("the poller, fake /slots and clock")
answers = [(200, J(slot(0, 1, True, 0, 0)))] + [(200, J(slot(0, 1, True, 512, 1)))] * 20 + [(404, "")] + [(200, J(slot(0, 1, True, 512, 1)))] * 3
calls, said, slept, t = [], [], [], {"v": 0.0}
def get_slots():
    calls.append(1)
    return answers.pop(0)
def sleep(s):
    slept.append(s); t["v"] += s
w = sw.StallWatch(ub=512)
sw.run(w, get_slots, said.append, lambda: t["v"] < 200, lambda: True, sleep=sleep, clock=lambda: t["v"])
check(said and said[0].startswith("njae: stall heartbeat: on"), "start line first")
check(any("no progress for at least" in m for m in said), f"the flat decode was said ({said[1:3]})")
check(any("not available here (HTTP 404)" in m for m in said), "404: log-only, said")
check(len(calls) == 22, f"no /slots poll after log-only ({len(calls)})")
check(slept[0] == sw.POLL_BUSY_S, "busy: polls every 2 s")
said = []
sw.run(sw.StallWatch(), lambda: (200, J(slot(0, None, False, 0, 0))), said.append, iter([True] * 4 + [False] * 5).__next__, lambda: True, sleep=slept.append, clock=lambda: 0.0)
check(slept[-1] == sw.POLL_IDLE_S, "idle: polls every 10 s")
said = []
sw.run(sw.StallWatch(), lambda: 1 / 0, said.append, lambda: True, lambda: True, sleep=lambda s: None, clock=lambda: 0.0)
check(len(said) == 2 and "stopped (ZeroDivisionError" in said[1], f"an error stops it with one line, no exception ({said})")
said = []
sw.run(sw.StallWatch(), get_slots, said.append, lambda: False, lambda: False, sleep=lambda s: None)
check(said == [], "the server ends before ready: nothing said")

print("critic N1: each error status 401 / 403 / 405 / 501 switches the poller to log-only, and it stops polling")
for st in (401, 403, 405, 501):
    calls = {"n": 0}; said = []; t = {"v": 0.0}
    def get_st(st=st):
        calls["n"] += 1
        return (st, "")
    def sl(x):
        t["v"] += x
    sw.run(sw.StallWatch(), get_st, said.append, lambda: t["v"] < 30, lambda: True, sleep=sl, clock=lambda: t["v"])
    check(calls["n"] == 1 and any(f"(HTTP {st})" in m for m in said), f"HTTP {st}: log-only after one request ({calls['n']} requests)")

print("critic N3: /slots never answers from the start: log-only, said once, no more requests")
calls = {"n": 0}; said = []; t = {"v": 0.0}
def get_none():
    calls["n"] += 1
    return (0, "")
def sl(x):
    t["v"] += x
sw.run(sw.StallWatch(), get_none, said.append, lambda: t["v"] < 400, lambda: True, sleep=sl, clock=lambda: t["v"])
lo = [m for m in said if "not available here" in m]
check(len(lo) == 1 and "no answer for" in lo[0] and "since the start" in lo[0], f"one log-only line naming the silence ({lo})")
n_at = calls["n"]
check(n_at <= 61 // 10 + 3, f"it stopped polling after the switch ({n_at} requests in 400 s)")
w3 = sw.StallWatch(); w3.feed_slots(0, [(0, 1, True, 10, 0)]); w3.feed_noanswer(1)
check(not w3.noanswer_from_start(500), "a server that answered once is not switched by a later silence (the busy-no-answer stall rule covers it)")

print("critic F1: log-only from the start (--sleep-idle-seconds): no /slots request at all, and the start line says why")
calls = {"n": 0}; said = []; t = {"v": 0.0}
def get_any():
    calls["n"] += 1
    return (200, J(slot(0, None, False, 0, 0)))
w4 = sw.StallWatch(); w4.start_log_only("--sleep-idle-seconds 300: a /slots request would wake the server")
sw.run(w4, get_any, said.append, lambda: t["v"] < 60, lambda: True, sleep=sl, clock=lambda: t["v"])
check(calls["n"] == 0, f"no /slots request ({calls['n']})")
check(said and "log-only (--sleep-idle-seconds 300" in said[0] and "no /slots requests" in said[0], f"start line ({said[:1]})")
w4.feed_log(1.0, "ggml_vulkan: device lost on Vulkan0")
check([e["kind"] for e in w4.tick(2.0)] == ["device_lost"], "device lost is still said in log-only mode")

print("critic N2: the event list is only touched under the lock (a threaded test could not hit the race in CPython; checked on the source instead)")
src = open(os.path.join(HERE, "planner", "stall_watch.py"), encoding="utf-8").read()
uses = [l.strip() for l in src.splitlines() if "self.pending" in l]
check(uses == ["self.pending = []", "self.pending.append(ev)", "out, self.pending = self.pending, []"], f"self.pending: set once, appended in _emit, swapped in tick ({uses})")
check("def _emit(self, ev):\n        with self.lock:\n            self.pending.append(ev)" in src and "with self.lock:\n            out, self.pending = self.pending, []" in src, "_emit and tick hold the lock")
import threading as _th
check(isinstance(sw.StallWatch().lock, type(_th.Lock())), "the lock is a real threading lock")

print(f"\n{'FAILED: ' + str(len(fails)) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
# ==== end: stall_watch_test ====
# ==== case: desk_margin_test ====
#!/usr/bin/env python3
"""The GPU margin grows with the VRAM other programs hold (desktop, browser): headless card keeps the default, a busy desktop leaves more, capped."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "planner"))
from gguf_plan import desk_reserve_gb, tune  # noqa: E402
GIB = 2**30
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)
r, u = desk_reserve_gb(16 * GIB, 15.8 * GIB)
check(r == 0.5 and abs(u - 0.2) < 0.01, f"idle card (0.2 GiB used): default {r} GB")
r, u = desk_reserve_gb(16 * GIB, 13.2 * GIB)
check(abs(u - 2.8) < 0.01 and abs(r - 1.65) < 0.01, f"dwm + browser (2.8 GiB used): {r:.2f} GB")
r, u = desk_reserve_gb(16 * GIB, 6 * GIB)
check(r == 2.5, f"10 GiB held by others: capped at {r} GB")
check(desk_reserve_gb(None, None) == (0.5, 0.0) and desk_reserve_gb(16 * GIB, None) == (0.5, 0.0), "no GPU numbers: default")
sys.exit(1 if fails else 0)
# ==== end: desk_margin_test ====
