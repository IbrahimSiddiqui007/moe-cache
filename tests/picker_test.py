#!/usr/bin/env python3
"""Model picker (bin/moe_cache_pick.py): the machine -> model table on fake machines, the settings it writes, and `server` / `on-demand` /
`connect` reading the pick. No model, no llama-server, nothing downloaded; Linux and Windows; standard library only.
   python3 tests/picker_test.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sparsefile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-pick-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")          # before the import: the launcher reads it once
os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
os.environ["HOME"] = os.environ["USERPROFILE"] = os.path.join(TMP, "home")      # not this machine's ~/.ollama or ~/models
os.environ.pop("OLLAMA_MODELS", None)
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402
import moe_cache_pick as pk  # noqa: E402
pk.OLLAMA_SYSTEM_ROOTS = []                                  # the Linux service's stores of this machine do not count

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GIB = 2**30
def cap(ram_gib):         # the launcher's hard cap, as mem_cap() computes it from the total
    t = ram_gib * GIB
    return t - max(4 * GIB, t / 8)

def machine(ram_gib, vram_gib, disk_gb=500, kind="SSD", build=11966, local=None, avx2=True):
    return {"os": "test", "ram_total": ram_gib * GIB, "ram_cap": cap(ram_gib), "gpu": "GPU" if vram_gib else None,
            "vram": vram_gib * GIB if vram_gib else None, "disk_path": "/models", "disk_free": disk_gb * 1e9, "disk_kind": kind,
            "avx2": avx2, "avx512": False, "llama_build": build, "local": local or {}}

check(abs(cap(32) - 28 * GIB) < 1 and abs(cap(16) - 12 * GIB) < 1 and abs(cap(64) - 56 * GIB) < 1, "fake caps follow RAM minus max(4 GiB, 12.5 %)")

# ---- the table: (machine, use) -> model id, context, measured or not ----
TABLE = [
    ("16 GB RAM / 6 GB VRAM laptop", machine(16, 6), {"agents": ("qwen3.6-35b", 65536), "chat": ("qwen3.6-35b", 32768), "docs": ("qwen3.6-35b", 65536)}),
    ("32 GB / 8 GB", machine(32, 8), {"agents": ("bolt", 65536), "chat": ("flash-next-q2_0", 32768), "docs": ("bolt", 65536)}),
    ("32 GB / 16 GB (the PC)", machine(32, 16), {"agents": ("bolt", 131072), "chat": ("flash-next-iq3_xxs", 32768), "docs": ("bolt", 131072)}),
    ("64 GB / 16 GB", machine(64, 16), {"agents": ("bolt", 131072), "chat": ("flash-next-iq3_xxs", 32768), "docs": ("bolt", 131072)}),
    ("32 GB, no GPU", machine(32, 0), {"agents": ("qwen3.6-35b", 65536), "chat": ("qwen3.6-35b", 32768), "docs": ("qwen3.6-35b", 65536)}),
]
recs = {}
for label, m, want in TABLE:
    for use, (mid, ctx) in want.items():
        r = pk.recommend(m, use)
        recs[(label, use)] = r
        check(r["id"] == mid and r["ctx"] == ctx, f"{label}, {use}: {mid} at {ctx} (got {r['id']} at {r['ctx']})")

# measured vs untested wording: only where docs/RESULTS has a number for that class
pc = "32 GB / 16 GB (the PC)"
check(not recs[(pc, "agents")]["untested"] and "190/202 tasks" in recs[(pc, "agents")]["measured"], "PC agents: measured (190/202 tasks, no speed figure)")
check(not recs[(pc, "chat")]["untested"] and "193/202 tasks" in recs[(pc, "chat")]["measured"], "PC chat: IQ3_XXS, the default Flash-Next file (owner 2026-10-30), measured 193/202 tasks")
check(any(a["id"] == "flash-next-q2_0" and "smaller" in a["why"] for a in recs[(pc, "chat")]["alternatives"]), "PC chat: Q2_0 offered as the smaller alternative")
check(recs[("32 GB / 8 GB", "agents")]["untested"] and recs[("32 GB / 8 GB", "agents")]["measured"] == "untested on this class of machine",
      "32/8 agents (Bolt, measured only with a 16 GB GPU): 'untested on this class of machine'")
check(recs[("32 GB / 8 GB", "chat")]["untested"] and "IQ2_XS" in recs[("32 GB / 8 GB", "chat")]["why"][0], "32/8 chat: untested, names the sibling file that was measured")
# owner 2026-11-07: IQ3_XXS is the default Flash-Next file again, Q2_0 is the smaller option (v0.3.8)
check(recs[(pc, "chat")]["id"] == "flash-next-iq3_xxs" and recs[(pc, "chat")]["alternatives"][0]["id"] == "flash-next-q2_0" and "smaller option" in recs[(pc, "chat")]["alternatives"][0]["why"],
      "PC chat: IQ3_XXS first, Q2_0 named as the smaller option")
check(pk.SIBLINGS_WHY["flash-next-iq3_xxs"].startswith("the default Flash-Next file") and pk.SIBLINGS_WHY["flash-next-q2_0"].startswith("the smaller option") and not any("owner 20" in v for v in pk.SIBLINGS_WHY.values()),
      "the sibling texts say which file is the default and which is the smaller option")
check(not any("86.9" in v or "50.7" in v for v in pk.SIBLINGS_WHY.values()), "no unrecorded 2026-11-05 percentages in the sibling texts")
check(recs[("64 GB / 16 GB", "chat")]["id"] == "flash-next-iq3_xxs" and not recs[("64 GB / 16 GB", "chat")]["untested"], "64/16 chat: IQ3_XXS with the 16 GB GPU numbers")
check(not recs[("16 GB RAM / 6 GB VRAM laptop", "agents")]["untested"] and "measured" in recs[("16 GB RAM / 6 GB VRAM laptop", "agents")]["measured"],
      "16/6 agents: Qwen3.6 with moe-cache at 12 GB was measured (no speed figure)")
check("no GPU" in recs[("32 GB, no GPU", "agents")]["measured"], "no GPU: the no-GPU measurement is named (no speed figure)")
check(any("without a GPU" in w for w in recs[("32 GB, no GPU", "agents")]["warnings"]), "no GPU + agents: warns that long prompts are slow")

# engine follows the launcher's own stock-or-plugin rule (moe_cache.decide: model + 1.5 GB in the memory the server may use)
check(recs[(pc, "agents")]["engine"].startswith("stock") and recs[(pc, "chat")]["engine"].startswith("moe-cache"), "engine: Bolt stock, Flash-Next moe-cache on 32 GB")
check(recs[("16 GB RAM / 6 GB VRAM laptop", "chat")]["engine"].startswith("moe-cache"), "engine: Qwen3.6 (21.7 GB) needs moe-cache on 16 GB")
check(recs[(pc, "agents")]["args"] == ["--agent", "--ctx", "131072"] and "--agent" not in recs[(pc, "chat")]["args"], "args: --agent only for agents")
check(any(a["id"] == "flash-next-iq3_xxs" for a in recs[(pc, "agents")]["alternatives"]), "PC agents: the Flash-Next line (IQ3_XXS) is offered as the alternative")
_alt = next((a for a in recs[("16 GB RAM / 6 GB VRAM laptop", "chat")]["alternatives"] if a["id"] == "flash-next-q2_0"), None)
check(_alt is not None and "--fast" not in _alt["why"] and "untested" in _alt["why"] and "slow" in _alt["why"],
      "16/6 chat: Flash-Next offered as an alternative with no --fast speed quoted (--fast is off and --apply does not set it): 'slow', 'untested' (QUALITY-014 text audit)")

# downloads: printed with size and source, never run here
d = recs[(pc, "agents")]["download"]
check(d and d["size"] == pk.MODELS["bolt"]["size"] and "huggingface.co/nvidia/" in d["source"] and d["command"].startswith("hf download nvidia/"),
      f"download command with size and source ({d and d['command']})")
check("ollama" in recs[("32 GB, no GPU", "chat")]["download"] and "pull" not in recs[("32 GB, no GPU", "chat")]["download"]["ollama"],
      "Qwen3.6: a copy in Ollama's store is named, with no pull command of another tool (TEST-146)")

# ---- memory with the context, and a model of the user's own choosing is warned about, never refused ----
# DOCS-774: a card that reports a hair under 6 or 12 GiB (5.9, 11.9) is picked like the 6 / 12 GiB card, a real 5 / 11 GiB card is not
for lo, hi in ((5.9, 6), (11.9, 12)):
    a_, b_ = pk.recommend(machine(32, lo), "agents"), pk.recommend(machine(32, hi), "agents")
    check(a_["id"] == b_["id"] and a_["ctx"] == b_["ctx"] and a_["args"] == b_["args"], f"DOCS-774: {lo} GiB is picked like {hi} GiB ({a_['id']} {a_['ctx']} vs {b_['id']} {b_['ctx']})")
check(pk.snap_gib(5.0) == 5.0 and pk.snap_gib(5.7) == 5.7 and pk.snap_gib(11.9) == 12.0 and pk.snap_gib(0) == 0, "DOCS-774: only a rounding-size gap (up to 0.2 GiB) is snapped")
r = pk.recommend(machine(32, 16), "agents")
mem = r["memory"]
check(mem["model"] == pk.MODELS["bolt"]["size"] and mem["kv"] > 0 and abs(mem["total"] - mem["model"] - mem["kv"]) < 1 and mem["available"] > mem["total"],
      f"memory estimate = model + KV at the chosen context ({mem['kv'] / 1e9:.1f} GB, {mem['kv_how']})")
fn = pk.kv_estimate("flash-next-q2_0", 262144)["bytes"] / 2**20
check(abs(fn - (6144 + 1536 + 450)) < 1, f"Flash-Next KV at 256k = the PC's measured buffers ({fn:.0f} MiB)")
check(pk.kv_estimate("bolt", 131072)["bytes"] > pk.kv_estimate("bolt", 65536)["bytes"], "KV grows with the context")
r = pk.recommend(machine(16, 6), "chat", model="glm-5.3")
check(r["id"] == "glm-5.3" and r["ctx"] > 0 and r["untested"], f"a model the user picks is used even if too big for the machine ({r['id']})")
r = pk.recommend(machine(16, 6, disk_gb=20), "agents", model="flash-next-iq3_xxs")
check(r["id"] == "flash-next-iq3_xxs" and any("free disk" in w for w in r["warnings"]) and "chosen by you" in r["why"][0],
      "chosen model without disk space: used, with the disk warning")
r = pk.recommend(machine(32, 16, build=9000), "agents", model="bolt")
check(r["id"] == "bolt" and any("b11966" in w for w in r["warnings"]), "chosen Bolt on an old llama.cpp: used, with the version warning")
r = pk.recommend(machine(16, 6), "chat", model="bolt")
check(r["id"] == "bolt", "chosen model not in the rules for this machine: still used")
try:
    pk.recommend(machine(32, 16), "chat", model="gpt-5"); check(False, "unknown model refused")
except ValueError:
    check(True, "unknown model id refused")

# ---- special cases ----
r = pk.recommend(machine(32, 16, build=9000), "agents")
check(r["id"] == "qwen3.6-35b" and any("b11966" in w for w in r["warnings"]), f"llama.cpp older than b11966: no Bolt, and why ({r['id']})")
r = pk.recommend(machine(32, 16, build=None), "agents")
check(r["id"] == "bolt" and any("could not be read" in w for w in r["warnings"]), "llama.cpp build unknown: Bolt, with the version note")
r = pk.recommend(machine(32, 16, kind="HDD"), "chat")
check(r["id"] == "bolt" and any("hard disk" in w for w in r["warnings"]), f"HDD: only models that fit in RAM ({r['id']})")
r = pk.recommend(machine(32, 16, disk_gb=50), "chat")
check(r["id"] == "qwen3.5-122b" and any("free disk" in w for w in r["warnings"]), f"50 GB free disk: the 122B instead of Flash-Next ({r['id']})")
r = pk.recommend(machine(32, 16, disk_gb=10), "chat")
check(r["id"] == "flash-next-iq3_xxs" and r["fits_disk"] is False and r["download"] is None and r["local"] is None,
      f"10 GB free disk, nothing local: still the model that suits the machine, but no download is offered ({r['id']})")
check(abs(r["disk_missing"] - (pk.MODELS["flash-next-iq3_xxs"]["size"] + 2e9 - 10e9)) < 1 and "disk is too small" in r["why"][0] and "missing" in r["why"][0]
      and any("GB of disk missing" in w for w in r["warnings"]), f"10 GB free disk: says plainly how much disk is missing ({r['disk_missing'] / 1e9:.1f} GB)")
check(any("not on this machine and" in l and "no download is offered" in l for l in pk.rec_lines(r)) and not any("download (you run it" in l for l in pk.rec_lines(r)),
      "10 GB free disk: the text output has no download line")
r = pk.recommend(machine(32, 16, disk_gb=10, local={"qwen3.6-35b": "/m/q36.gguf"}), "chat")
check(r["id"] == "qwen3.6-35b" and r["fits_disk"] and r["local"], "no disk for the best fit but a smaller model is already here: that one, no shortage message")
r = pk.recommend(machine(32, 16, disk_gb=10, local={"glm-5.3": "/m/glm-00001-of-00004.gguf"}), "agents")
check(r["id"] == "bolt" and not r["fits_disk"] and any(a["id"] == "glm-5.3" and "already on this machine" in a["why"] for a in r["alternatives"]),
      "a local model that is not the best fit is listed as 'already here' next to the shortage message")
r = pk.recommend(machine(32, 16, disk_gb=10), "agents", model="flash-next-q2_0")
check(r["id"] == "flash-next-q2_0" and not r["fits_disk"] and r["download"] is None, "a model chosen by the user without disk space: used, warned, no download line")
r = pk.recommend(machine(32, 16, disk_gb=10, local={"flash-next-q2_0": "/m/Q2_0-00001-of-00002.gguf"}), "chat")
check(r["id"] == "flash-next-q2_0" and r["local"] and r["download"] is None, "a model already here needs no disk and no download")
r = pk.recommend(machine(32, 8, local={"flash-next-iq3_xxs": "/m/IQ3.gguf"}), "chat")
check(r["id"] == "flash-next-iq3_xxs" and "already on this machine" in r["why"][0], "the other Flash-Next file is already here: used instead of a 66 GB download")
r = pk.recommend(machine(128, 16), "chat")
check(r["id"] == "glm-5.3" and r["untested"], "128 GB RAM chat: GLM-5.3 fits in RAM, untested on this class")
r = pk.recommend(machine(32, 16, avx2=False), "chat")
check(any("AVX2" in w for w in r["warnings"]), "no AVX2: warned")
try:
    pk.recommend(machine(32, 16), "gaming"); check(False, "unknown use refused")
except ValueError:
    check(True, "unknown use refused")

# ---- gpt-oss-120b and DeepSeek-V4.1-Flash: untested on this class of machine, chat only, DeepSeek needs disk, a fast drive and b11870+ ----
g, d = pk.MODELS["gpt-oss-120b"], pk.MODELS["deepseek-v41-flash"]
check(g["size"] == 63_387_346_208 and g["repo"] == "ggml-org/gpt-oss-120b-GGUF" and g["include"] == "gpt-oss-120b-MXFP4.gguf" and g["sha256"].startswith("582bd40f"), "gpt-oss-120b: repo, file, size and sha256 from the model card")
check(d["size"] == sum((5_780_704, 39_340_012_896, 38_698_805_888, 39_707_055_008, 2_969_539_840, 110_595_290_816)) and d["include"] == ["*IQ1_M*", "*Engram*"]
      and d["min_free"] == 240e9, "DeepSeek: the six files' bytes (231.3 GB), the two include patterns, 240 GB free")
import re as _re
check(_re.search(g["pattern"], "gpt-oss-120b-MXFP4.gguf") and _re.search(d["pattern"], "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf")
      and not _re.search(d["pattern"], "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00002-of-00006.gguf"), "file patterns find the file / the first shard only")
for use in ("agents", "docs", "chat"):
    for label, m in (("PC", machine(32, 16)), ("128 GB", machine(128, 24, disk_gb=900))):
        check(pk.recommend(m, use)["id"] not in ("gpt-oss-120b", "deepseek-v41-flash"), f"{label}, {use}: neither untested model is the automatic pick")
r = pk.recommend(machine(32, 16), "chat", model="gpt-oss-120b")
check(r["id"] == "gpt-oss-120b" and r["untested"] and r["measured"] == "untested on this class of machine" and not r["key"] and r["engine"].startswith("moe-cache"),
      "gpt-oss-120b chosen: untested, no speed quoted, moe-cache (63 GB > the memory)")
check(r["download"]["steps"][0].startswith("hf download ggml-org/gpt-oss-120b-GGUF --include \"gpt-oss-120b-MXFP4.gguf\"") and len(r["download"]["steps"]) == 1
      and r["download"]["sha256"] == g["sha256"], f"gpt-oss-120b download: one hf command and the sha256 ({r['download']['steps']})")
check(any("reasoning" in w for w in pk.recommend(machine(32, 16), "agents", model="gpt-oss-120b")["warnings"]), "gpt-oss-120b for agents: warned (untested)")
ok_ds = machine(32, 16, disk_gb=500, kind="SSD", build=12012)
r = pk.recommend(ok_ds, "chat", model="deepseek-v41-flash")
check(r["id"] == "deepseek-v41-flash" and r["untested"] and r["fits_disk"] and r["ctx"] == 8192 and not [w for w in r["warnings"] if "b11870" in w or "SSD" in w or "free disk" in w],
      f"DeepSeek on a big SSD with a new build: chosen, untested, no disk / drive / build warning ({r['warnings']})")
steps = r["download"]["steps"]
check(len(steps) == 2 and steps[0].startswith("hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF --include \"DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf\"") and "*" not in steps[0]
      and steps[0].count("--include") == len(pk.CAT["deepseek-v41-flash"]["files"]) and "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" in steps[0]
      and ("mklink /H" in steps[1] or steps[1].startswith("ln ")) and "00006-of-00006.gguf" in steps[1] and "Engram-IQ4_NL.gguf" in steps[1], f"DeepSeek download: the files, then the hard link for shard 6 ({steps})")
check(any("then:" in l and "00006-of-00006" in l for l in pk.rec_lines(r)) and "\n" in r["download"]["command"], "DeepSeek: the text output and the command show the link step")
for kw, want, label in ((dict(disk_gb=200), "free disk", "200 GB free"), (dict(build=11800), "b11870", "llama-server b11800"), (dict(build=None), "b11870", "build unknown"),
                        (dict(kind="HDD"), "hard disk", "an HDD"), (dict(kind=None), "SSD", "drive kind unknown")):
    m = dict(machine(32, 16, disk_gb=500, kind="SSD", build=12012)); mm = machine(32, 16, **{**dict(disk_gb=500, kind="SSD", build=12012), **kw})
    r = pk.recommend(mm, "chat", model="deepseek-v41-flash")
    check(r["id"] == "deepseek-v41-flash" and any(want in w for w in r["warnings"]), f"DeepSeek, {label}: used as asked, warned ({[w[:60] for w in r['warnings']]})")
r = pk.recommend(machine(32, 16, disk_gb=235), "chat", model="deepseek-v41-flash")
check(not r["fits_disk"] and r["download"] is None and abs(r["disk_missing"] - (240e9 - 235e9)) < 1 and "240 GB free needed" in r["why"][0], "DeepSeek with 235 GB free: 240 GB needed, 5 GB missing, no download offered")
r = pk.recommend(machine(32, 16, disk_gb=235, local={"deepseek-v41-flash": "/m/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf"}), "chat", model="deepseek-v41-flash")
check(r["fits_disk"] and r["download"] is None and r["local"], "DeepSeek already here: no disk needed, no download")
for use in ("agents", "docs"):
    r = pk.recommend(ok_ds, use, model="deepseek-v41-flash")
    check(any("chat and short answers only" in w and "--agent" in w for w in r["warnings"]), f"DeepSeek for {use}: warned, never for agents")
check(not any(a["id"] == "deepseek-v41-flash" for use in ("agents", "docs") for a in pk.recommend(machine(128, 24, disk_gb=900, kind="SSD", build=12012), use)["alternatives"]),
      "DeepSeek is never offered as an alternative for agents or documents")
r = pk.recommend(machine(32, 16, disk_gb=100, kind="SSD", build=12012), "chat")
check(all(a["id"] != "deepseek-v41-flash" for a in r["alternatives"]), "DeepSeek is not offered as an alternative with 100 GB free")
r = pk.recommend(machine(32, 16, disk_gb=500, kind="HDD", build=12012), "chat")
check(all(a["id"] != "deepseek-v41-flash" for a in r["alternatives"]), "DeepSeek is not offered as an alternative on an HDD")
# the link step on this OS, and the files found in a model folder (only the first shard counts)
fdir = os.path.join(TMP, "dsmodels"); os.makedirs(fdir)
# small stand-in sizes (1/4096 of the catalogue's): the size rules are relative, and 231 GB + 63 GB of fake files filled the hosted Windows
# runner's disk (v0.3.10.1 CI, "No space left on device"); restored after the find_local checks
_size_saved = ([dict(f) for f in pk.CAT["deepseek-v41-flash"]["files"]], pk.MODELS["gpt-oss-120b"]["size"], pk.MODELS["deepseek-v41-flash"]["size"])
for f in pk.CAT["deepseek-v41-flash"]["files"]:
    f["bytes"] = int(f["bytes"]) // 4096
pk.MODELS["gpt-oss-120b"]["size"] = int(pk.MODELS["gpt-oss-120b"]["size"]) // 4096
pk.MODELS["deepseek-v41-flash"]["size"] = sum(int(f["bytes"]) for f in pk.CAT["deepseek-v41-flash"]["files"])
for i_ in range(1, 7):         # critic m8: a shard set counts only when every shard is there and the sizes add up to the catalogue's
    n_ = os.path.join(fdir, f"DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-{i_:05d}-of-00006.gguf")
    _fb = {f["name"]: f["bytes"] for f in pk.CAT["deepseek-v41-flash"]["files"]}
    open(n_, "wb").close(); sparsefile.truncate_path(n_, int(_fb.get(os.path.basename(n_)) or _fb["DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"]))        # shard 6 is the Engram file (a hard link)
open(os.path.join(fdir, "gpt-oss-120b-MXFP4.gguf"), "wb").close()
inc = os.path.join(TMP, "incomplete"); os.makedirs(inc)
for i_ in (1, 2):
    open(os.path.join(inc, f"DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-{i_:05d}-of-00006.gguf"), "wb").close()
check("deepseek-v41-flash" not in pk.find_local([inc]), "find_local: 2 of 6 shards is a partial download, not the model (critic m8)")
check(any(x[4].startswith("incomplete: 2 of 6") for x in pk.catalogue_skips([inc])), "catalogue_skips says 'incomplete: 2 of 6 shards present'")
sparsefile.truncate_path(os.path.join(fdir, "gpt-oss-120b-MXFP4.gguf"), int(pk.MODELS["gpt-oss-120b"]["size"]))       # critic m3: a single file carries its catalogue size
loc = pk.find_local([fdir])
check(set(loc) == {"deepseek-v41-flash", "gpt-oss-120b"} and loc["deepseek-v41-flash"].endswith("00001-of-00006.gguf"), f"find_local: the first DeepSeek shard and gpt-oss ({sorted(loc)})")
pk.CAT["deepseek-v41-flash"]["files"][:] = _size_saved[0]; pk.MODELS["gpt-oss-120b"]["size"], pk.MODELS["deepseek-v41-flash"]["size"] = _size_saved[1], _size_saved[2]

# llama-server's build number from --version (the PC's own output, and a distro build with no number)
import subprocess
class _R:
    def __init__(s, t): s.stdout, s.stderr = "", t
for text, want in (("version: 0.7.0-dev (build 11669, commit 620d2225c)\nbuilt with Clang", 11669), ("version: 0.5.0-dev (build 1, commit 7fe450e)", None),
                   ("version: 11966 (ff0d396e3)", 11966), ("no version here", None)):
    real, pk.subprocess.run = pk.subprocess.run, (lambda *a, **k: _R(text))
    got = pk.llama_build("x"); pk.subprocess.run = real
    check(got == want, f"llama_build({text.splitlines()[0]!r}) = {got}")
r = pk.recommend(machine(32, 16, build=11669), "agents")
check(r["id"] == "qwen3.6-35b" and any("b11966" in w for w in r["warnings"]), "the PC's llama-vk (build 11669): no Bolt, the version note says why")

# ---- settings: apply() writes ui.json; server / on-demand without a model read it ----
model = os.path.join(TMP, "models", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf")
os.makedirs(os.path.dirname(model))
open(model, "wb").write(b"GGUF" + b"\0" * 60)
sparsefile.truncate_path(model, int(pk.MODELS["bolt"]["size"]))         # critic m3: a file named like a catalogue row must also have its size (+-10 %)
check(pk.find_local([os.path.dirname(model)]) == {"bolt": model}, "find_local: the Bolt file is found by name")
os.makedirs(mc.CACHE_DIR, exist_ok=True)
json.dump({"last": {"port": 8085, "model": "/old.gguf"}, "folders": ["/x"]}, open(pk.SETTINGS_FILE, "w"))
check(pk.picked() is None, "no pick yet: picked() is None")
r = pk.recommend(machine(32, 16, local={"bolt": model}), "agents")
pk.apply(r)
s = json.load(open(pk.SETTINGS_FILE))
check(s["last"]["model"] == model and s["last"]["ctx"] == 131072 and s["last"]["agent"] is True and s["last"]["port"] == 8085 and s["folders"] == ["/x"],
      f"apply: 'last' points at the file with the context and agent mode, the rest kept ({s['last']})")
check(s["pick"]["id"] == "bolt" and s["pick"]["use"] == "agents", "apply: 'pick' records what and why")
check(pk.picked() == (model, 131072, True), f"picked(): (file, context, agent) ({pk.picked()})")
r2 = pk.recommend(machine(32, 16), "chat")
pk.apply(r2)
s = json.load(open(pk.SETTINGS_FILE))
check(s["pick"]["id"] == "flash-next-iq3_xxs" and s["pick"]["model"] is None and s["last"]["model"] == model,
      "apply of a model not downloaded yet: remembered, but Start keeps the last file")
check(pk.picked() is None, "picked(): None while the picked file is not here")
check("you picked" in pk.pick_missing() and "--use chat --apply" in pk.pick_missing(), f"pick_missing: names the pick and the next step ({pk.pick_missing()[:80]})")
try:
    mc.server(["--dry-run"]); _m = ""
except SystemExit as e:
    _m = str(e)
check("you picked" in _m, f"server without a model, pick not downloaded: says so, not 'none picked' ({_m[:100]})")
check("-ggml0.26-" in mc.api_advice("3") and "-ggml0.26-" not in mc.api_advice("2") or os.name == "nt", f"api_advice: the right tarball per API ({mc.api_advice('3')[:70]})")
pk.apply(r)
# audit 2026-10-29 R4-2: ui.json private, written atomically under a lock; the page's save keeps what `pick --apply` wrote meanwhile
if os.name != "nt":
    check(os.stat(pk.SETTINGS_FILE).st_mode & 0o777 == 0o600, f"apply: ui.json is private (0600, {oct(os.stat(pk.SETTINGS_FILE).st_mode & 0o777)})")
import threading
def _writer(i):
    for j in range(25):
        pk.update_settings(lambda d, i=i, j=j: d.__setitem__(f"w{i}", j))
_ts = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
[t.start() for t in _ts]; [t.join() for t in _ts]
s = json.load(open(pk.SETTINGS_FILE))
check(all(s.get(f"w{i}") == 24 for i in range(4)) and s["folders"] == ["/x"] and s["pick"]["id"] == "bolt",
      f"update_settings: 4 writers x 25 updates, none lost, other keys kept ({ {k: v for k, v in s.items() if k != 'last'} })")
for i in range(4):
    pk.update_settings(lambda d, i=i: d.pop(f"w{i}", None))
import moe_cache_ui as _ui
_st = _ui.Store("llama-server")                      # the page opened before the pick below
pk.apply(r)                                          # `pick --apply` while the page is open
_st.saved.setdefault("folders", []).append("/y"); _st.save("folders")
s = json.load(open(pk.SETTINGS_FILE))
check(s["pick"]["id"] == "bolt" and s["folders"] == ["/x", "/y"] and _st.saved["pick"]["id"] == "bolt",
      f"the page's save keeps the pick made meanwhile and takes it in ({s['pick']['id']}, {s['folders']})")
_st.saved["folders"] = ["/x"]; _st.save("folders")

# ---- Ollama: its manifests map a tag to a GGUF blob that llama-server reads; found and listed as local ----
import hashlib
oroot = os.path.join(TMP, "ollama", "models")
def ollama_model(tag_path, payload):
    dg = "sha256:" + hashlib.sha256(payload).hexdigest()
    os.makedirs(os.path.join(oroot, "blobs"), exist_ok=True)
    blob = os.path.join(oroot, "blobs", dg.replace(":", "-"))
    open(blob, "wb").write(payload)
    man = os.path.join(oroot, "manifests", *tag_path.split("/"))
    os.makedirs(os.path.dirname(man), exist_ok=True)
    json.dump({"schemaVersion": 2, "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": dg, "size": len(payload)},
                                              {"mediaType": "application/vnd.ollama.image.params", "digest": "sha256:" + "0" * 64, "size": 1}]}, open(man, "w"))
    return blob
b36 = ollama_model("registry.ollama.ai/library/qwen3.6/35b-a3b", b"GGUF" + b"\0" * 5000)
bhf = ollama_model("hf.co/someone/Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/Q2_K", b"GGUF" + b"\0" * 7000)
open(os.path.join(oroot, "blobs", "sha256-" + "f" * 64), "wb").write(b"GGUF")      # a blob no manifest names
check(pk.ollama_manifests(oroot) and sorted(n for n, _ in pk.ollama_manifests(oroot)) == ["library/qwen3.6:35b-a3b", "someone/Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF:Q2_K"],
      f"ollama manifests: tag -> blob, the unnamed blob is ignored ({[n for n, _ in pk.ollama_manifests(oroot)]})")
check(pk.ollama_name(b36) == "qwen3.6:35b-a3b" and pk.ollama_name(os.path.join(oroot, "blobs", "sha256-" + "f" * 64)) is None, "ollama_name: the tag of a blob; None for an unnamed one")
found = pk.find_ollama(roots=[oroot])
check(found == {"qwen3.6-35b": b36, "bolt": bhf}, f"find_ollama: Qwen3.6 and Bolt tags are recognised ({sorted(found)})")
os.environ["OLLAMA_MODELS"] = oroot
check(pk.ollama_roots() == [oroot], "ollama_roots: $OLLAMA_MODELS first")
check(pk.find_local([os.path.join(TMP, "empty-folder")])["qwen3.6-35b"] == b36, "find_local: Ollama's blob counts as local")
fl = pk.find_local([os.path.dirname(model)])
check(fl["bolt"] == model and fl["qwen3.6-35b"] == b36, "find_local: a file in the model folders wins over Ollama's copy")
check(pk.size_of("qwen3.6-35b", {"qwen3.6-35b": b36}) == os.path.getsize(b36) and pk.size_of("bolt", {}) == pk.MODELS["bolt"]["size"], "size_of: the file's own size when it is here")
ro = pk.recommend(machine(16, 6, local={"qwen3.6-35b": b36}), "agents")
check(ro["id"] == "qwen3.6-35b" and ro["local"] == b36 and ro["download"] is None and ro["size"] == os.path.getsize(b36), "a picked Ollama model is local: no download offered")
check(mc.default_alias(b36) == "qwen3.6-35b-a3b" and mc.default_alias("/m/Big-00001-of-00002.gguf") == "Big" and mc.default_alias("/m/sha256-" + "e" * 64) == "sha256-" + "e" * 64,
      "launcher alias: an Ollama blob gets its tag as the name; ordinary files as before")
del os.environ["OLLAMA_MODELS"]

# `connect claude`: the env block, never a file without --write, a merge with the first backup kept, a private file
env = mc.claude_env("http://127.0.0.1:8080/", "my-model", "KEY123")
check(env == {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8080", "ANTHROPIC_AUTH_TOKEN": "KEY123", "ANTHROPIC_MODEL": "my-model", "ANTHROPIC_SMALL_FAST_MODEL": "my-model", "CLAUDE_CODE_ATTRIBUTION_HEADER": "0"},
      f"connect claude: base URL without /v1 or a trailing slash, token, model ({env})")
check(mc.claude_env("http://h:1", "m", None)["ANTHROPIC_AUTH_TOKEN"] == "none", "connect claude: a server without a key gets the placeholder token 'none'")
txt = mc.claude_snippets(env, 65536)
check('export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"' in txt and '$env:ANTHROPIC_MODEL = "my-model"' in txt, "connect claude: bash and PowerShell lines")
check("KEY123" not in mc.claude_snippets(env, 65536, hide_key=True), "connect claude: the key can be hidden")
cfgdir = os.path.join(TMP, "proj", ".claude")
cfg = os.path.join(cfgdir, "settings.local.json")
check(not os.path.exists(cfg), "connect claude: nothing written before --write")
os.makedirs(cfgdir)
json.dump({"permissions": {"allow": ["Bash(ls)"]}, "env": {"FOO": "1"}}, open(cfg, "w"))
mc.write_claude_settings(cfg, env)
d = json.load(open(cfg))
check(d["permissions"] == {"allow": ["Bash(ls)"]} and d["env"]["FOO"] == "1" and d["env"]["ANTHROPIC_MODEL"] == "my-model", "connect claude --write: merged, the user's other settings kept")
mc.write_claude_settings(cfg, dict(env, ANTHROPIC_MODEL="other"))
check(json.load(open(mc.claude_backup_path(cfg)))["env"] == {"FOO": "1"} and not os.path.exists(cfg + ".bak") and json.load(open(cfg))["env"]["ANTHROPIC_MODEL"] == "other", "connect claude --write twice: the first .bak (what the user had) is kept")
if os.name != "nt":
    check(os.stat(cfg).st_mode & 0o077 == 0 and os.stat(mc.claude_backup_path(cfg)).st_mode & 0o077 == 0, "connect claude: the settings file and its backup are private")
open(cfg, "w").write("{ not json")
try:
    mc.write_claude_settings(cfg, env); check(False, "connect claude: broken JSON refused")
except SystemExit:
    check(open(cfg).read() == "{ not json", "connect claude: broken JSON is not touched")

# prompt cache line (item 1): what the launcher chose for agents, in one plain line (the control page lists every 'moe-cache:' line it logs)
n = mc.prompt_cache_note("2048", ["--ctx-checkpoints", "8"], True)
check(n.startswith("moe-cache: prompt cache: up to 2048 MiB") and "8 checkpoints per slot" in n and "default number of slots" in n and "--cache-ram MiB" in n, f"prompt cache line: size, slots, checkpoints ({n})")
n = mc.prompt_cache_note("0", ["-np", "2"], True)
check("off (--cache-ram 0)" in n and "2 slots (-np)" in n, f"prompt cache line: off below 16 GB, -np named ({n})")
check("share the one --ctx pool" in n and "failed to find a memory slot" in n, f"prompt cache line: off + several slots says idle conversations are not cleared (LAUNCHER-1462) ({n})")
check("share the one --ctx pool" not in mc.prompt_cache_note("0", ["-np", "1"], True) and "share the one --ctx pool" not in mc.prompt_cache_note("2048", [], True), "prompt cache line: no pool sentence with -np 1 or with a prompt cache")
check("share the one --ctx pool" in mc.prompt_cache_note("0", [], False), "prompt cache line: default slots + off says it too")
check("no --cache-ram" in mc.prompt_cache_note(None, [], False) and "checkpoint" not in mc.prompt_cache_note("2048", ["--ctx-checkpoints", "8"], False), "prompt cache line: old llama-server; no checkpoints outside agent mode")

# the margin the launcher keeps next to what it places (--gpu-margin) is taken off the VRAM in the estimate
a0 = pk.recommend(machine(32, 16), "agents")["memory"]["available"]
a2 = pk.recommend(dict(machine(32, 16), gpu_margin=2), "agents")["memory"]
check(abs(a0 - a2["available"] - (2 - pk.GPU_MARGIN_GIB) * GIB) < 1 and a2["gpu_margin_gib"] == 2, f"gpu margin: --gpu-margin 2 takes 2 GiB off the VRAM in the estimate ({(a0 - a2['available']) / GIB:.2f} GiB less)")
check(any("--gpu-margin 2" in w for w in pk.recommend(machine(32, 16), "agents")["warnings"]), "gpu margin: the long-context agent pick names --gpu-margin 2 for a GPU that also draws the screen")

# `server` without a model uses the pick (stops right after the model check: MOE_CACHE_LIB points to a missing file)
import io, contextlib
os.environ["MOE_CACHE_LIB"] = os.path.join(TMP, "no-plugin.so")
err = io.StringIO()
with contextlib.redirect_stderr(err), contextlib.redirect_stdout(err):
    try:
        mc.server(["--llama-server", os.path.join(TMP, "no-llama-server"), "--always-plugin", "--dry-run"])
    except SystemExit as e:
        msg = str(e)
check("no model given: using the picked one" in err.getvalue() and "context 131072, agent mode" in err.getvalue(),
      f"server without a model: uses the pick ({err.getvalue().strip()[:160]})")
check("MOE_CACHE_LIB points to a file that does not exist" in msg, f"server without a model: got past the model check ({msg[:120]})")
os.remove(pk.SETTINGS_FILE)
try:
    mc.server(["--dry-run"]); msg = ""
except SystemExit as e:
    msg = str(e)
check("moe_cache.py pick" in msg, f"server without a model and no pick: points at `pick` ({msg[:120]})")

# `connect` with no server answering names the picked model
pk.apply(r)
try:
    mc.connect(["opencode", "--url", "http://127.0.0.1:9"]); msg = ""
except SystemExit as e:
    msg = str(e)
check("picked model" in msg and os.path.basename(model) in msg, f"connect without a server: names the picked model ({msg[:160]})")

# `pick --use agents --apply --json` end to end on this machine (real specs; nothing downloaded)
out = io.StringIO()
with contextlib.redirect_stdout(out):
    rc = pk.pick(["--use", "agents", "--json", "--models-dir", os.path.dirname(model)])
j = json.loads(out.getvalue())
check(rc == 0 and j["recommendations"][0]["use"] == "agents" and "ram_cap" in j["machine"], "pick --json: machine and one recommendation")

# ---- AUD-036: a damaged / non-object ui.json is kept as ui.json.bad, not silently replaced ----
os.makedirs(mc.CACHE_DIR, exist_ok=True)
for body, what in (("{not json", "truncated JSON"), ('["folders"]', "valid JSON that is not an object")):
    for f in (pk.SETTINGS_FILE, pk.SETTINGS_FILE + ".bad"):
        if os.path.exists(f):
            os.unlink(f)
    open(pk.SETTINGS_FILE, "w").write(body)
    check(pk.load_settings() == {}, f"ui.json {what}: read as empty settings (no AttributeError)")
    out = pk.update_settings(lambda d: d.update({"folders": ["/x"]}))
    check(out == {"folders": ["/x"]} and json.load(open(pk.SETTINGS_FILE)) == {"folders": ["/x"]}, f"ui.json {what}: new settings written")
    check(os.path.isfile(pk.SETTINGS_FILE + ".bad") and open(pk.SETTINGS_FILE + ".bad").read() == body, f"ui.json {what}: the old file is kept as ui.json.bad")
if os.path.exists(pk.SETTINGS_FILE + ".bad"):
    os.unlink(pk.SETTINGS_FILE + ".bad")
pk.update_settings(lambda d: d.update({"a": 1}))
check(not os.path.exists(pk.SETTINGS_FILE + ".bad"), "a healthy ui.json is not backed up")

# ---- AUD-035: the Windows lock never lets the caller go on without it ----
import types
class _Mt:
    LK_LOCK, LK_UNLCK = 1, 0
    calls = 0
    def locking(self, fd, mode, n):
        _Mt.calls += 1
        raise OSError("locked by another process")
_fake = types.ModuleType("msvcrt"); _fake.LK_LOCK, _fake.LK_UNLCK = 1, 0; _fake.locking = _Mt().locking
_saved = (pk.WINDOWS, pk.time.sleep, sys.modules.get("msvcrt"))
pk.WINDOWS, pk.time.sleep, sys.modules["msvcrt"] = True, (lambda s: None), _fake
ran = []
try:
    pk.update_settings(lambda d: ran.append(1)); err = None
except OSError as e:
    err = str(e)
finally:
    pk.WINDOWS, pk.time.sleep = _saved[0], _saved[1]
    if _saved[2] is None: sys.modules.pop("msvcrt", None)
    else: sys.modules["msvcrt"] = _saved[2]
check(err and "could not lock" in err and not ran, f"msvcrt lock that never succeeds: refused, the change is not made ({err})")

# ---- AUD-039: a store folder with glob characters ----
odd = os.path.join(TMP, "oll[a]ma")
os.makedirs(os.path.join(odd, "manifests", "reg", "lib", "m"))
blob = "sha256:" + "a" * 64
os.makedirs(os.path.join(odd, "blobs"))
open(os.path.join(odd, "blobs", "sha256-" + "a" * 64), "wb").write(b"GGUF")
json.dump({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": blob}]}, open(os.path.join(odd, "manifests", "reg", "lib", "m", "tag"), "w"))
check(len(pk.ollama_manifests(odd)) == 1, "ollama_manifests: a folder name with [ ] is found (glob.escape)")

# ---- AUD-030: sha256 check of a downloaded file against the catalogue ----
import hashlib
dl = os.path.join(TMP, "dl"); os.makedirs(dl)
data = b"tiny model" * 1000
open(os.path.join(dl, "t.gguf"), "wb").write(data)
good = hashlib.sha256(data).hexdigest()
lines = []
ent = lambda sha: [{"name": "t.gguf", "path": "t.gguf", "bytes": len(data), "sha256": sha}]
bad, n = pk.verify_download("x", dl, say=lines.append, files=ent(good))
check(bad == [] and n == 1 and any("100 %" in l for l in lines), f"verify: matching hash passes, progress reported ({lines[-1:]})")
bad, n = pk.verify_download("x", dl, say=lambda l: None, files=ent("0" * 64))
check(n == 1 and len(bad) == 1 and "sha256" in bad[0] and good in bad[0], f"verify: a wrong hash is reported ({bad})")
bad, n = pk.verify_download("x", dl, say=lambda l: None, files=ent(good.upper()))
check(bad == [], "verify: an upper-case hash in the catalogue still matches")
bad, n = pk.verify_download("x", dl, say=lambda l: None, files=[{"name": "u", "path": "sub/u.gguf", "sha256": good}])
check(n == 0 and len(bad) == 1 and "not found" in bad[0], "verify: a file the download did not produce is reported")
bad, n = pk.verify_download("x", dl, say=lambda l: None, files=[{"name": "t.gguf", "path": "t.gguf"}])
check(bad == [] and n == 0, "verify: no hash in the catalogue -> nothing checked, nothing failed")
# end to end through pick(): a fake `hf` that writes a wrong file; the pick must refuse and apply nothing
k = "bolt"
fake_files = pk.CAT[k]["files"]
pk.CAT[k]["files"] = [{"name": "t.gguf", "path": "t.gguf", "bytes": len(data), "sha256": "1" * 64}]
_calls = []
class _TTY:
    def isatty(self): return True
    def readline(self): return ""
_si, _ask, _call, _which, _ms = sys.stdin, pk.ask, pk.subprocess.call, pk.shutil.which, pk.machine_specs
sys.stdin, pk.ask = _TTY(), (lambda q, d="": "y" if "download" in q else d)
pk.subprocess.call = lambda cmd: _calls.append(cmd) or 0
_fcf = pk.fetch_catalogue_files
pk.fetch_catalogue_files = lambda k_, folder, say=print, fetched=None: _calls.append(["fetch", k_, folder]) or None        # the row has sha256 + bytes: pick fetches itself (critic pe1), no network here
pk.shutil.which = lambda n: "/usr/bin/hf" if n == "hf" else _which(n)
pk.machine_specs = lambda dirs, ls: machine(32, 16, local={})
_home = os.environ["HOME"]
try:
    # the download folder is ~/models (a fake HOME): the fake hf call put a wrong t.gguf there
    dest = os.path.join(os.path.expanduser("~"), "models"); os.makedirs(dest, exist_ok=True)
    open(os.path.join(dest, "t.gguf"), "wb").write(data)
    try:
        pk.pick(["--use", "agents", "--model", k, "--apply"]); refused = ""
    except SystemExit as e:
        refused = str(e)
    check("do not match" in refused and "NOT used" in refused and "Move the file(s) away" in refused and _calls, f"pick: a downloaded file with the wrong sha256 is refused ({refused[:90]})")
    _calls.clear()
    try:
        pk.pick(["--use", "agents", "--model", k, "--no-verify", "--apply"]); refused = ""
    except SystemExit as e:
        refused = str(e)
    check("does not match" not in refused, f"pick --no-verify: the check is skipped ({refused[:90]})")
finally:
    sys.stdin, pk.ask, pk.subprocess.call, pk.shutil.which, pk.machine_specs = _si, _ask, _call, _which, _ms
    pk.fetch_catalogue_files = _fcf
# DOCS-1546 (Codex 11c56798 M): on a hard disk the alternatives follow the same rule: a model already here but bigger than RAM is not offered
for use in ("agents", "chat", "docs"):
    r_ = pk.recommend(machine(32, 16, kind="HDD", local={"flash-next-iq3_xxs": "/models/f.gguf"}), use)
    big = [a["id"] for a in r_["alternatives"] if a["id"].startswith(("flash-next", "gpt-oss", "deepseek", "qwen3.5-122b"))]
    check(r_["id"] == "bolt" and not big, f"HDD, 32 GB RAM + 16 GB GPU, Flash-Next here, {use}: Bolt, and no alternative bigger than RAM ({[a['id'] for a in r_['alternatives']]})")
r_ = pk.recommend(machine(32, 16, kind="SSD", local={"flash-next-iq3_xxs": "/models/f.gguf"}), "agents")
check(any(a["id"] == "flash-next-iq3_xxs" for a in r_["alternatives"]), "SSD: the Flash-Next file that is here is still offered as an alternative")
# DOCS-1546 (Codex 2d40ec48 M): a result with no recommendation is never saved, by apply(), --apply or the question
r_ = pk.recommend(machine(16, 0, kind="HDD", local={"qwen3.6-35b": "/models/q.gguf"}), "chat")
st_ = {"last": {"model": "/models/old.gguf"}}
try:
    pk.apply(r_, st_); ok_ = False
except ValueError:
    ok_ = True
check(r_.get("nothing_fits") and ok_ and st_ == {"last": {"model": "/models/old.gguf"}}, "apply(): a nothing-fits result is refused and the settings are untouched (also when the file is here)")
_asked = []
_si, _ask, _ms, _as = sys.stdin, pk.ask, pk.machine_specs, pk.apply
sys.stdin, pk.ask = _TTY(), (lambda q, d="": _asked.append(q) or "y")
pk.machine_specs = lambda dirs, ls: machine(16, 0, kind="HDD")
pk.apply = lambda rec, settings=None: _asked.append("APPLIED")
try:
    try:
        pk.pick(["--use", "chat", "--apply"]); refused = ""
    except SystemExit as e:
        refused = str(e)
    check("nothing was saved" in refused and "APPLIED" not in _asked, f"pick --apply on an HDD where nothing fits: refused, nothing saved ({refused[:70]})")
    _asked.clear()
    rc_ = pk.pick(["--use", "chat"])
    check(rc_ == 0 and not any("use it" in q for q in _asked) and "APPLIED" not in _asked, f"pick (interactive): no 'use it? [Y/n]' question for a nothing-fits result ({_asked})")
finally:
    sys.stdin, pk.ask, pk.machine_specs, pk.apply = _si, _ask, _ms, _as
    pk.CAT[k]["files"] = fake_files

# ---- AUD-034: Windows helpers by full System32 path (fake SystemRoot) ----
import moe_cache_wintool as wt
_root = os.path.join(TMP, "Win")
os.makedirs(os.path.join(_root, "System32", "WindowsPowerShell", "v1.0"))
for rel in ("taskkill.exe", "tasklist.exe", os.path.join("WindowsPowerShell", "v1.0", "powershell.exe")):
    open(os.path.join(_root, "System32", rel), "w").close()
_sr = os.environ.get("SystemRoot")
os.environ["SystemRoot"] = _root
check(wt.win_tool("taskkill", windows=True) == os.path.join(_root, "System32", "taskkill.exe"), "win_tool: taskkill -> System32\\taskkill.exe")
check(wt.win_tool("tasklist", windows=True) == os.path.join(_root, "System32", "tasklist.exe"), "win_tool: tasklist -> System32\\tasklist.exe")
check(wt.win_tool("powershell", windows=True) == os.path.join(_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"), "win_tool: powershell -> WindowsPowerShell\\v1.0")
check(wt.win_tool("nosuchtool", windows=True) == "nosuchtool", "win_tool: a tool that is not in System32 keeps its bare name")
check(wt.win_tool("taskkill", windows=False) == "taskkill" and wt.win_tool("powershell", windows=False) == "powershell", "win_tool: elsewhere the bare name")

# ---- GUI-1155: an 8 GB machine is told plainly that nothing fits; no model, no speeds, no download; a 16 GB PC is not shown as "our PC" speeds ----
for ram, vr in ((8, 0), (8, 4)):
    for use in ("agents", "chat", "docs"):
        r = pk.recommend(machine(ram, vr), use)
        check(r.get("nothing_fits") is True and "Nothing fits" in r["why"][0] and r["download"] is None and r["alternatives"] == [] and not r["key"] and r["untested"],
              f"{ram} GB RAM + {vr} GB VRAM, {use}: nothing fits well, no recommendation, no speed, no download")
        check("Nothing fits" in "\n".join(pk.rec_lines(r)) and "tok/s" not in "\n".join(pk.rec_lines(r)), f"{ram} GB, {use}: the CLI prints the plain message only")
check(pk.recommend(machine(16, 6), "chat").get("nothing_fits") is False, "16 GB RAM + 6 GB VRAM still gets a recommendation")
check(pk.recommend(machine(8, 0), "chat", "qwen3.6-35b").get("nothing_fits") is False, "8 GB: a model the user chose is only warned about, never refused")
# DOCS-1546 (Codex 7144d059 M): on a hard disk nothing bigger than RAM is suggested, also when only the last (always-true) rule is left
for use in ("agents", "chat", "docs"):
    r = pk.recommend(machine(16, 0, kind="HDD"), use)
    check(r.get("nothing_fits") is True and "hard disk" in r["why"][0] and r["download"] is None and r["alternatives"] == [] and r["untested"],
          f"16 GB RAM (12 GiB cap), no GPU, HDD, {use}: no model bigger than RAM is suggested ({r['id']}, nothing_fits={r.get('nothing_fits')})")
    check(pk.recommend(machine(16, 0, kind="SSD"), use).get("nothing_fits") is False, f"16 GB RAM (12 GiB cap), no GPU, SSD, {use}: still a recommendation")
    check(pk.recommend(machine(16, 0, kind="HDD"), use, "qwen3.6-35b").get("nothing_fits") is False, f"HDD, {use}: a model the user chose is only warned about")
check("our test PC" in pk.recommend(machine(32, 16), "agents")["measured"], "the PC's speeds are labelled 'our test PC'")

if _sr is None: os.environ.pop("SystemRoot", None)
else: os.environ["SystemRoot"] = _sr

# a failing nvidia-smi (driver / library mismatch) is named in the "no GPU" warning, not hidden
class _R:
    returncode = 18; stdout = "Failed to initialize NVML: Driver/library version mismatch\nNVML library version: 620.85\n"; stderr = ""
_run = pk.subprocess.run
pk.subprocess.run = lambda *a, **k: _R()
try:
    _n, _v = pk.dedicated_vram()
    _prob = pk.GPU_PROBLEM[0]
    _w = pk.recommend(dict(machine(32, 0), gpu_problem=pk.GPU_PROBLEM[0], gpu_exit=pk.GPU_EXIT[0]), "chat")
    _ws = " | ".join(_w.get("warnings", []))
finally:
    pk.subprocess.run = _run
check("mismatch" in _prob and "Driver/library version mismatch" in _ws and "no GPU with its own memory found" in _ws, f"nvidia-smi failing: the no-GPU warning names the reason ({_prob!r})")
pk.dedicated_vram()
class _R2:
    returncode = 18; stdout = "\n"; stderr = "Failed to initialize NVML: Driver/library version mismatch\n"
pk.subprocess.run = lambda *a, **k: _R2()
try:
    pk.dedicated_vram(); _prob2 = pk.GPU_PROBLEM[0]
    _ws2 = " | ".join(pk.recommend(dict(machine(32, 0), gpu_problem=pk.GPU_PROBLEM[0], gpu_exit=pk.GPU_EXIT[0]), "chat").get("warnings", []))
finally:
    pk.subprocess.run = _run
check("mismatch" in _prob2 and "usually clears" not in _ws2 and "nvidia-smi is installed but failed and said" in _ws2 and "reboot" not in _ws2, f"nvidia-smi: whitespace stdout + stderr message is still named ({_prob2!r})")
class _R3:
    returncode = 9; stdout = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n"; stderr = ""
class _R4:
    returncode = 18; stdout = "stdout line\n"; stderr = "\nFailed to initialize NVML: Unknown Error\n"
for _rr, _want in ((_R3, "couldn't communicate"), (_R4, "Unknown Error")):
    pk.subprocess.run = lambda *a, _rr=_rr, **k: _rr()
    try:
        pk.dedicated_vram(); _p3 = pk.GPU_PROBLEM[0]
        _w3 = " | ".join(pk.recommend(dict(machine(32, 0), gpu_problem=pk.GPU_PROBLEM[0], gpu_exit=pk.GPU_EXIT[0]), "chat").get("warnings", []))
    finally:
        pk.subprocess.run = _run
    check(_want in _p3 and "stdout line" not in _p3 and _want in _w3 and "mismatch" not in _w3 and "reboot" not in _w3, f"nvidia-smi failure (no mismatch): said verbatim, stderr first, no invented cause ({_p3!r})")
class _R5:
    returncode = 18; stdout = ""; stderr = "  \n"
pk.subprocess.run = lambda *a, **k: _R5()
try:
    pk.dedicated_vram()
    _w5 = " | ".join(pk.recommend(dict(machine(32, 0), gpu_problem=pk.GPU_PROBLEM[0], gpu_exit=pk.GPU_EXIT[0]), "chat").get("warnings", []))
finally:
    pk.subprocess.run = _run
check("failed (exit 18, no message)" in _w5 and "said" not in _w5, f"nvidia-smi failing with no output: our exit code is not quoted as its words")
pk.dedicated_vram()

print("picker test:", "PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
