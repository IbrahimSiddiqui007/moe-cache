#!/usr/bin/env python3
"""LAUNCHER-1770: --preset exact|fast|max. exact and fast change nothing, max picks per class the strongest mode with a passing gate record for this model and says what is left out,
and every max plan it builds is accepted by ax.resolve. Gate records are built here as lists of dicts, no model, no GPU.
   python3 tests/preset_test.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_approx as ax  # noqa: E402
import moe_cache_preset as pr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def rec(**modes):
    """One gate record matching testmodel; modes are given as pass flags."""
    return {"match": "testmodel", "modes": {k: {"pass": v} for k, v in modes.items()}}

MODEL = "testmodel-q4.gguf"          # matches no name list in ax.MODES: the records decide everything

def mx(records, model=MODEL, dense=False):
    return pr.preset_settings("max", model, records=records, dense=dense)

def resolves(r, records, model=MODEL, dense=False):
    """Rule 5: a max result with an approx tier must be accepted by ax.resolve with the same records."""
    if r["approx"] is None:
        return True
    try:
        ax.resolve(r["approx"], model, off=r["approx_off"], records=records, dense=dense)
        return True
    except ax.ApproxError:
        return False

# --- exact and fast: nothing approximate, nothing left out ---
r = pr.preset_settings("exact", MODEL, records=[])
check((r["preset"], r["exact"], r["approx"], r["approx_off"], r["left_out"]) == ("exact", True, None, [], []), "exact: exact=True, no approx, nothing off, nothing left out")
check(r["lines"] == ["moe-cache: --preset exact: every speed feature off; the output is the same as plain llama.cpp (= --exact)"], "exact: the one line says the output equals stock")
r = pr.preset_settings("fast", MODEL, records=[])
check((r["preset"], r["exact"], r["approx"], r["approx_off"], r["left_out"]) == ("fast", False, None, [], []), "fast: exact=False, no approx, nothing off, nothing left out")
check(r["lines"] == ["moe-cache: --preset fast: the default plan (every built speed feature that passed its check)"], "fast: the one line says it is the default plan")

# --- unknown name refuses with ApproxError ---
try:
    pr.preset_settings("bogus", MODEL, records=[]); check(False, "an unknown preset name is refused")
except ax.ApproxError as e:
    check("unknown preset" in str(e) and "bogus" in str(e), "an unknown preset name is refused with ApproxError")

# --- all of kv8, fast1, fast2 verified -> aggressive; fast1 left out as the weaker expert ---
r = mx([rec(kv8=True, fast1=True, fast2=True)])
check(r["approx"] == "aggressive" and r["approx_off"] == [], "all verified: aggressive tier, nothing off")
check(r["left_out"] == [("fast1", "a stronger expert mode is used")], "all verified: only fast1 is left out, as the weaker expert")
check(r["lines"][0] == "moe-cache: --preset max: aggressive tier (fast2, spec-exact)", "all verified: the first line names the tier and its modes")
check(r["lines"][1] == "moe-cache: --preset max: fast1 left out: a stronger expert mode is used", "all verified: the left-out line says fast1's reason")
check(resolves(r, [rec(kv8=True, fast1=True, fast2=True)]), "all verified: ax.resolve accepts the aggressive plan")

# --- fast2 failed, fast1 + kv8 verified -> careful; fast2 left out as FAILED ---
r = mx([rec(kv8=True, fast1=True, fast2=False)])
check(r["approx"] == "careful" and r["approx_off"] == [], "fast2 failed: careful tier, nothing off")
check(r["left_out"] == [("fast2", "its gate record FAILED for this model")], "fast2 failed: left out with the FAILED reason")
check(resolves(r, [rec(kv8=True, fast1=True, fast2=False)]), "fast2 failed: ax.resolve accepts the careful plan")

# --- kv8 unverified, fast1 + fast2 verified -> safe with kv8 off; the experts need kv8 ---
r = mx([rec(fast1=True, fast2=True)])
check(r["approx"] == "safe" and r["approx_off"] == ["kv8"], "kv8 unverified: safe tier, kv8 off")
check(r["left_out"] == [("fast2", "needs kv8 (8-bit KV cache), which has no passing gate record for this model"),
                        ("fast1", "needs kv8 (8-bit KV cache), which has no passing gate record for this model"),
                        ("kv8", "no gate record for this model")], "kv8 unverified: both experts left out as needing kv8, kv8 as unrecorded")
check(r["lines"][0] == "moe-cache: --preset max: safe tier (spec-exact)", "kv8 unverified: only spec-exact stays on")
check(resolves(r, [rec(fast1=True, fast2=True)]), "kv8 unverified: ax.resolve accepts safe with kv8 off")

# --- only kv8 verified -> safe; both experts left out as unrecorded ---
r = mx([rec(kv8=True)])
check(r["approx"] == "safe" and r["approx_off"] == [], "only kv8: safe tier, nothing off")
check(r["left_out"] == [("fast2", "no gate record for this model"), ("fast1", "no gate record for this model")],
      "only kv8: both experts left out with the no-record reason")
check(resolves(r, [rec(kv8=True)]), "only kv8: ax.resolve accepts the safe plan")

# --- (review addition) nothing passes: spec-exact FAILED and no other record -> nothing approximate, the default plan, all four said ---
recs = [rec(**{"spec-exact": False})]
r = mx(recs)
check(r["approx"] is None and r["approx_off"] == [] and not r["exact"], "nothing passes: no tier, nothing off (the default plan)")
check(r["lines"][0] == "moe-cache: --preset max: no accelerator has a passing gate record for this model; the plan is the default (fast)", "nothing passes: the first line says so")
check(r["left_out"] == [("fast2", "no gate record for this model"), ("fast1", "no gate record for this model"), ("kv8", "no gate record for this model"),
                        ("spec-exact", "its gate record FAILED for this model")], "nothing passes: all four modes left out with their reasons")

# --- (review addition) spec-exact FAILED next to a verified expert: aggressive without drafting ---
recs = [rec(kv8=True, fast2=True, **{"spec-exact": False})]
r = mx(recs)
check(r["approx"] == "aggressive" and r["approx_off"] == ["spec-exact"], "spec-exact failed: aggressive tier with spec-exact off")
check(r["left_out"] == [("fast1", "no gate record for this model"), ("spec-exact", "its gate record FAILED for this model")], "spec-exact failed: fast1 and spec-exact left out")
check(resolves(r, recs), "spec-exact failed: ax.resolve accepts aggressive with spec-exact off")

# --- dense=True on a dense file of a verified MoE family: the lists do not count, safe with kv8 off ---
DENSE = "qwen3.6-27b-q4.gguf"
r = pr.preset_settings("max", DENSE, records=[], dense=True)
check(r["approx"] == "safe" and r["approx_off"] == ["kv8"], "dense file: safe tier with kv8 off (the name lists are MoE-only)")
check([m for m, _ in r["left_out"]] == ["fast2", "fast1", "kv8"] and all(why == "no gate record for this model" for _, why in r["left_out"]),
      "dense file: kv8 and both experts left out as unrecorded, spec-exact is used")
check(resolves(r, [], model=DENSE, dense=True), "dense file: ax.resolve accepts safe with kv8 off")

# --- a model in the MODES lists, no records, dense False: whatever mode_status says, resolve takes it ---
LISTED = "Qwen3.6-35B-A3B-Q4.gguf"
r = pr.preset_settings("max", LISTED, records=[], dense=False)
try:
    if r["approx"] is not None:
        ax.resolve(r["approx"], LISTED, off=r["approx_off"], records=[], dense=False)
    check(True, "listed model: ax.resolve accepts the plan mode_status picked")
except ax.ApproxError:
    check(False, "listed model: ax.resolve accepts the plan mode_status picked")
check(r["lines"][0].startswith("moe-cache: --preset max:"), "listed model: the first line is a --preset max line")

# --- the launcher's parse step (bin/moe_cache.py parse_server): --preset exact is --exact; a preset next to the switches it sets is refused ---
import moe_cache as mc  # noqa: E402
a, _, _ = mc.parse_server(["m.gguf", "--preset", "exact"])
check(a.exact is True and a.preset == "exact", "parse: --preset exact sets --exact")
a, _, _ = mc.parse_server(["m.gguf", "--preset", "fast"])
check(not a.exact and a.approx is None, "parse: --preset fast changes nothing")
for extra, what in ((["--exact"], "--exact"), (["--approx", "safe"], "--approx"), (["--approx-off", "kv8"], "--approx-off"), (["--approx-unverified"], "--approx-unverified")):
    try:
        mc.parse_server(["m.gguf", "--preset", "max", *extra]); check(False, f"parse: --preset max with {what} is refused")
    except SystemExit as e:
        check("--preset max does not go with" in str(e), f"parse: --preset max with {what} is refused ({e})")
a, _, _ = mc.parse_server(["m.gguf", "--preset", "exact", "--exact"])
check(a.exact is True, "parse: --preset exact with --exact is the same thing, not refused")

# --- P3 helpers: the stock diff and the canary step-down argv ---
check(pr.without_preset(["m.gguf", "--preset", "max", "--ram", "12", "--preset=fast"]) == ["m.gguf", "--ram", "12"], "without_preset drops both forms")
check(pr.flag_map(["ls", "-m", "x", "-ub", "2048", "--no-warmup", "-ot", "a", "-ot", "b", "--n-gpu-layers", "-1"]) ==
      {"-m": "x", "-ub": "2048", "--no-warmup": None, "-ot": "a b", "--n-gpu-layers": "-1"}, "flag_map: values, bare flags, repeats, a negative number is a value")
rows = [{"setting": "ub", "source": "probe", "why": "room for 2048"}, {"setting": "engine", "source": "probe", "why": "does not fit"}]
d = pr.diff_lines("max", ["ls", "-m", "x", "--port", "1", "-ub", "2048", "-fa", "on", "--no-warmup"], ["ls", "-m", "y", "--port", "2", "-ub", "512", "-fa", "on"], rows, "plugin", "stock")
check(d[0].startswith("moe-cache: --preset max vs stock") and "  engine: plugin (stock: stock)  [probe: does not fit]" in d, "diff: the engine line with its source")
check("  -ub 2048 (stock: 512)  [probe: room for 2048]" in d and "  --no-warmup on (stock: (not set))  [source not recorded for this flag]" in d, "diff: a changed value with its source, a flag stock does not set")
check(not any(x.startswith("  -m ") or x.startswith("  --port ") or x.startswith("  -fa ") for x in d), "diff: the model, the port and equal flags are not listed")
check(pr.diff_lines("fast", ["ls", "-ub", "512"], ["ls", "-ub", "512"], [])[1:] == ["  none: the same llama-server flags as stock"], "diff: no difference is said")
TI = {"safe": {"modes": ["kv8", "spec-exact"]}, "careful": {"modes": ["fast1", "spec-exact"]}}
check(pr.canary_argv(["m.gguf", "--preset", "max", "--ram", "12"], "safe", ["kv8", "fast2"], TI) == ["m.gguf", "--ram", "12", "--approx-off", "kv8", "--approx=safe"],
      "canary_argv: the preset becomes --approx TIER (last) with the preset's --approx-off for that tier only")

# --- Codex cfc5c2fa #10: the "--" separator: launcher words go before it, forwarded words stay as they are ---
SEP = ["m.gguf", "--preset", "max", "--ram", "12", "--", "-t", "8", "--preset", "x"]
check(pr.without_preset(SEP) == ["m.gguf", "--ram", "12", "--", "-t", "8", "--preset", "x"], "#10: without_preset leaves the forwarded words after -- alone")
ca = pr.canary_argv(SEP, "safe", ["kv8"], TI)
check(ca == ["m.gguf", "--ram", "12", "--approx-off", "kv8", "--approx=safe", "--", "-t", "8", "--preset", "x"], f"#10: canary_argv puts the tier before -- ({ca})")
check(pr.approx_index(ca) == 5 and pr.approx_index(["m.gguf", "--", "--approx=safe"]) is None, "#10: approx_index finds the launcher's --approx only, never a forwarded one")
a, ex, _ = mc.parse_server(pr.canary_argv(["m.gguf", "--preset", "max", "--", "-t", "8"], "safe", ["kv8"], TI))
check(a.approx == "safe" and "--approx=safe" not in ex and "-t" in ex, f"#10: the step-down argv with -- parses: --approx safe for the launcher, -t 8 forwarded ({ex})")
st = pr.with_launcher_args(pr.without_preset(["m.gguf", "--preset", "max", "--", "-t", "8"]), ["--stock"])
check(st == ["m.gguf", "--stock", "--", "-t", "8"], f"#10: the stock comparison puts --stock before -- ({st})")
a, ex, _ = mc.parse_server(st)
check(a.stock and "--stock" not in ex and "-t" in ex, f"#10: the stock argv with -- parses: --stock for the launcher ({ex})")
check(pr.with_launcher_args(["m.gguf"], ["--stock"]) == ["m.gguf", "--stock"], "#10: no separator: the words are added at the end as before")
# the caller (mcinc_planobj) uses approx_index, not the old last-word rewrite
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin", "mcinc_planobj.py")).read()
check("i = len(argv_full) - 1" not in _src and "mp_.approx_index(argv_full)" in _src, "#10: the step-down caller finds --approx before --, not the last word")

# --- critic a184d6ea fixes ---
import moe_cache_approx as ax_  # noqa: E402
ca = pr.canary_argv(["m.gguf", "--preset", "max"], "exact", ["kv8"], ax_.TIERS)
check(ca == ["m.gguf", "--approx=exact"], f"F1: every tier failed its canary: --approx=exact, no KeyError ({ca})")
a, _, _ = mc.parse_server(ca)
check(a.approx == "exact" and a.preset is None, "F1: the step-down argv parses (the launcher's own --approx exact)")
REC = {}
ps = pr.preset_settings("max", "x.gguf", records=REC, no_mtp=True)
check(("spec-exact", "your --no-mtp turns it off") in ps["left_out"], f"N6: --no-mtp: spec-exact left out as the user's off ({ps['left_out']})")
check(not any("spec-exact" in l and "tier (" in l for l in ps["lines"]), "N6: --no-mtp: the tier line does not name spec-exact as on")
try:
    mc.parse_server(["m.gguf", "--preset", "max", "--stock"]); check(False, "N4: --preset max --stock refused")
except SystemExit as e:
    check("--stock" in str(e) and "--approx" not in str(e), f"N4: --preset max --stock refused naming --stock ({e})")
try:
    res = ax_.resolve("safe", "Qwen3.8-Flash-Next-IQ3_XXS.gguf", off=["kv8"], records=[])
    txt = " ".join(str(x) for x in (res.get("lines") if isinstance(res, dict) else getattr(res, "lines", [res])))
except ax_.ApproxError as e:
    txt = str(e)
first = [l for l in txt.split("moe-cache:") if "--approx safe:" in l][:1]
check(first and "8-bit KV cache" not in first[0] and "only spec-exact runs (kv8 taken out by --approx-off)" in first[0], f"N3: the --approx line with kv8 off does not say 8-bit KV cache ({first[0][:160] if first else txt[:160]})")

# --- critic a68a5b7b N1 / a184d6ea N1 follow-up ---
res = ax_.resolve("safe", "Qwen3.8-Flash-Next-IQ3_XXS.gguf", off=["kv8", "spec-exact"], records=[])
check(any("nothing of this tier runs" in l for l in res["lines"]) and not any("only  runs" in l for l in res["lines"]), "every mode of the tier taken out: said plainly, no empty list")
d = pr.diff_lines("max", ["ls", "--top-k", "20"], ["ls"], [], notes=["moe-cache: sampling from the Qwen3.6 model card (thinking ...)"])
check("  --top-k 20 (stock: (not set))  [the launcher's sampling defaults: sampling from the Qwen3.6 model card]" in d, f"a sampling flag names the launcher's sampling line as its source ({d[1:]})")
d = pr.diff_lines("max", ["ls", "--top-k", "20"], ["ls"], [], notes=[])
check("  --top-k 20 (stock: (not set))  [source not recorded for this flag]" in d, "with no sampling line, the source is still said to be unrecorded")

print("preset tests: all passed" if not fails else f"preset tests: {len(fails)} FAILED")
sys.exit(1 if fails else 0)
