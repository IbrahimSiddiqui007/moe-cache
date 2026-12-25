#!/usr/bin/env python3
"""LAUNCHER-1521 (PC 2026-12-14, kit 0f6ccfc7): the first start of a new kit planned Qwen3.6-35B-A3B with the compute-buffer table (1750 MiB, "a stored load ... was skipped:
another llama.cpp build") and put 25 expert layers on the CPU; the next start, from its own load, 21. Checks of the fix (planner/load_record.py lookup base=):
  1. a load of another build of the SAME llama.cpp base tag (PATCHES-moe-cache.txt) sizes the compute buffer, plus max(10 %, 256 MiB); the plan row names the build, the date
     and the margin, and the --n-cpu-moe equals the plan made from that figure;
  2. another base tag: the table, and the row says the stored load was skipped;
  3. no tag on either side (older record, official build): the table, as before;
  4. this build's own load wins over another build's; the newest other-build load wins among several;
  5. the margin is max(10 %, 256 MiB).
Model-free (a header twin, fake llama-server files)."""
import atexit
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "tests"))
import gguf_plan            # noqa: E402
import load_record as lr    # noqa: E402

MIB = 1048576
kv_name_ = lambda kv: lr.kv_name(kv)
fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


if os.name == "nt":
    print("SKIP other build checks: run on Linux and macOS only (the header twin is a sparse file)")
    sys.exit(0)

from twin35b import make_twin   # noqa: E402
tmp = tempfile.mkdtemp(prefix="lr1521-")
atexit.register(shutil.rmtree, tmp, True)
TWIN = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
make_twin(TWIN)
lay = gguf_plan.model_layout(TWIN)
import moe_cache as mc   # noqa: E402
mc.say = lambda *a, **k: None

with open(os.path.join(HERE, "tests", "data", "load_logs", "laptop_35b_32k_lv4.txt"), encoding="utf-8", errors="replace") as f:
    lv4 = lr.parse_log(f.read().splitlines())            # compute 660.02 MiB at -ub 2048, 32k
GID = "listdev:AMD Radeon RX 9070 XT:16304;driver 32.0.21025.1"
MID = lr.model_id(TWIN)


class _M:
    def gpu_identity(self): return GID


A = types.SimpleNamespace(vram=None, vram_user=None)


def kit(name, tag, body):
    d = os.path.join(tmp, name)
    os.makedirs(d)
    p = os.path.join(d, "llama-server")
    open(p, "w").write(body)
    if tag:
        open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(f"llama.cpp {tag} + moe-cache patches 0004,0020 built in, switches all off\n")
    return p


def rows(measured):
    t = gguf_plan.tune(TWIN, 32768, free=8161 * MIB, want_cache=False, kv_q8=False, plugin=True, measured=measured, free_source="room", mtp=False)
    return {r["setting"]: r for r in t["inputs"]}, t


def store(ls, tag, at="2026-12-14T12:39:00", scale=1.0, engine="plugin", mtp=False, fa="on", ctx=32768, ub=2048, kv=("f16", "f16"), gid=GID):
    ent = lr.entries(lv4, ctx, ub, kv, engine, False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
    ent["buffers"] = dict(ent["buffers"], at=at, compute_mib=ent["buffers"]["compute_mib"] * scale)
    ent["at_ub"], ent["at_kv"] = ub, kv_name_(kv)
    lr.save(CACHE, gid, lr.build_id(ls), MID, ctx, ub, kv, engine, mtp, ent, free_source="room", base=tag, fa=fa)


def fresh():
    global CACHE
    CACHE = tempfile.mkdtemp(prefix="lr1521-cache-", dir=tmp)
    mc.CACHE_DIR = CACHE


class _M2(_M):
    def gpu_identity(self): return GID + "-other"


def ml(ls, plugin=True, mtp=False, fa="on", ctx=32768, kv=False, machine=None):
    return mc.measured_loads(A, ls, TWIN, ctx, kv, machine or _M(), plugin, mtp, None, "room", fa=fa)


KA = kit("kit-a", "b12969", "build a")
KB = kit("kit-b", "b12969", "build b")
KC = kit("kit-c", "b13000", "build c")
KD = kit("kit-d", "b12969", "build d")             # a third build of the same tag
KG = kit("kit-g", "b12969x", "build g")            # a garbage tag: no match of the tag pattern, so no tag
KH = kit("kit-h", None, "build h")
open(os.path.join(os.path.dirname(KH), "PATCHES-moe-cache.txt"), "w").write("something else b12969\n")
KN = kit("kit-n", None, "build n")
check(len({lr.build_id(k) for k in (KA, KB, KC, KD, KG, KH, KN)}) == 7, "seven different build ids")
check(mc.llama_base_tag(KA) == "b12969" and mc.llama_base_tag(KN) == "" and mc.llama_base_tag(KG) == "" and mc.llama_base_tag(KH) == "",
      "the base tag comes from PATCHES-moe-cache.txt ('' without it, with a suffixed tag or with another first line)")

# 1
fresh()
store(KA, "b12969", scale=3.0)
raw = 660.02 * 3.0
want = raw + max(raw * 0.10, 256.0)
m = ml(KB)
got = m.get("buffers", {}).get(2048, {}).get("compute_mib")
check(got is not None and abs(got - want) < 0.1, f"build B (same tag) plans from build A's compute buffer + max(10 %, 256 MiB): {got} vs {want:.2f}")
r, t = rows(m)
row = r["gpu_compute_mib"]
check(row["source"] == "measured" and "measured on build" in row["why"] and lr.build_id(KA)[:8] in row["why"] and "2026-12-14" in row["why"] and "+256 MiB margin" in row["why"],
      f"the plan row names the build, the date and the margin ({row['why']})")
fresh()
own = lr.entries(lv4, 32768, 2048, ("f16", "f16"), "plugin", False, gguf_plan.gpu_expert_bytes(lay, 27) / MIB, None, "room", n_cpu_moe=27)
own["buffers"] = dict(own["buffers"], compute_mib=want)
lr.save(CACHE, GID, lr.build_id(KB), MID, 32768, 2048, ("f16", "f16"), "plugin", False, own, free_source="room")
r_own, t_own = rows(ml(KB))
check(t["n_cpu_moe"] == t_own["n_cpu_moe"], f"--n-cpu-moe of the fallback plan ({t['n_cpu_moe']}) equals the plan from a load of build B's own at that figure ({t_own['n_cpu_moe']})")
r_tab, t_tab = rows({"miss": "x"})
check(t["n_cpu_moe"] != t_tab["n_cpu_moe"], f"...and differs from the table's plan ({t['n_cpu_moe']} vs {t_tab['n_cpu_moe']}: the fallback really sized it)")

# 2
fresh()
store(KA, "b12969")
m2 = ml(KC)
r2, _ = rows(m2)
check("buffers" not in m2 and r2["gpu_compute_mib"]["source"] == "constant" and "another llama.cpp build" in r2["gpu_compute_mib"]["why"],
      f"another base tag: the table, and the row says the stored load was skipped ({r2['gpu_compute_mib']['why'][:120]})")

# 3
fresh()
store(KA, None)
check("buffers" not in ml(KB), "a record with no tag is not used by another build")
fresh()
store(KA, "b12969")
check("buffers" not in ml(KN), "a build with no tag does not borrow another build's load")

# 4
fresh()
raw1 = 660.02
want1 = raw1 + max(raw1 * 0.10, 256.0)
store(KA, "b12969", at="2026-12-13T10:00:00", scale=2.0)
store(KD, "b12969", at="2026-12-14T09:00:00", scale=1.0)           # the same tag under another build id: the newest of the two
mw = ml(KB)
check(abs(mw["buffers"][2048]["compute_mib"] - want1) < 0.05, f"the newest other-build load wins ({mw['buffers'][2048]['compute_mib']:.1f})")
store(KB, "b12969", at="2026-12-14T11:00:00", scale=1.5)
mo = ml(KB)
check(abs(mo["buffers"][2048]["compute_mib"] - 660.02 * 1.5) < 0.05 and "from_build" not in mo["buffers"][2048], "this build's own load wins, with no margin and no 'measured on build' note")

# 6: what must match (critic 96f8753e F1-F3, F6): each mismatch alone sends the plan to the table
fresh()
store(KA, "b12969")
check(ml(KB).get("buffers", {}).get(2048, {}).get("compute_mib"), "baseline: the matching record is used")
for what, kw in (("engine (a stock plan, a plugin record)", dict(plugin=False)), ("MTP (an MTP plan, a record without)", dict(mtp=True)),
                 ("flash attention (-fa off plan, -fa on record)", dict(fa="off")), ("no -fa figure in the plan", dict(fa=None)),
                 ("context (65536)", dict(ctx=65536)), ("KV type (q8_0)", dict(kv=True)), ("GPU (another identity)", dict(machine=_M2()))):
    got = ml(KB, **kw)
    check(not got.get("buffers", {}).get(2048, {}).get("compute_mib"), f"{what}: not used ({sorted(got)})")
fresh()
store(KA, "b12969", engine="stock")
check("buffers" not in ml(KB), "a stock record does not feed a plugin plan")
check(ml(KB, plugin=False).get("buffers", {}).get(2048, {}).get("compute_mib"), "...and feeds a stock plan")
fresh()
store(KA, "b12969", mtp=True)
check("buffers" not in ml(KB), "an MTP record does not feed a plan without MTP")
fresh()
store(KA, "b12969", fa="off")
check("buffers" not in ml(KB) and ml(KB, fa="off").get("buffers", {}).get(2048), "a -fa off record feeds only a -fa off plan")
fresh()
store(KA, "b12969", ub=4096)
check(2048 not in ml(KB).get("buffers", {}) and 4096 in ml(KB).get("buffers", {}), "a record at -ub 4096 sizes only -ub 4096")
fresh()
store(KA, "b12969")
check("buffers" not in ml(KG) and "buffers" not in ml(KH), "a build with a garbage tag (b12969x, another first line) borrows nothing")
fresh()
store(KA, "b12969")
d = lr._read(CACHE)
for k in d["buffers"]:
    for f in ("engine", "mtp", "fa", "by_engine"):          # an older store: no per-engine window either (LAUNCHER-1688)
        d["buffers"][k].pop(f, None)
lr._write(CACHE, d)
check("buffers" not in ml(KB), "an entry that does not say its engine, MTP and -fa (older store) is not used")

# 8: LAUNCHER-1521 L1/L2: an own-build record that says it ran with another -fa is not used; a bare -fa means on
fresh()
store(KB, "b12969", fa="off")
check("buffers" not in ml(KB) and ml(KB, fa="off").get("buffers", {}).get(2048), "an own-build record made with -fa off does not feed a -fa on plan (and feeds a -fa off one)")
w_ = (ml(KB).get("miss") or " ".join((ml(KB).get("miss_by_ub") or {}).values()))
check("flash attention off (this plan: on)" in w_, f"...and the row names it ({w_[:140]})")
fresh()
store(KB, "b12969", fa="on")
d_ = lr._read(CACHE)
for k_ in d_["buffers"]:
    d_["buffers"][k_].pop("fa", None)
lr._write(CACHE, d_)
check(ml(KB).get("buffers", {}).get(2048, {}).get("compute_mib"), "an own-build record that says nothing about -fa (older store) is used as before")
check(mc.fa_key(["-fa"], "on") == "on" and mc.fa_key(["-fa", "-ub", "512"], "on") == "on" and mc.fa_key(["-fa", "off"], "on") == "off" and mc.fa_key([], "on") == "on"
      and mc.fa_key(["--no-flash-attn"], "on") == "off", "a bare -fa (last token, or before another flag) is on, as -fa on; -fa off and --no-flash-attn are off")

# the start-up warning for a bare -fa (source check: the warning is in main's flow)
_src = launcher_src.read_launcher_src()
check("your -fa has no value (on, off or auto)" in _src and '(i_ + 1 >= len(ex_) or ex_[i_ + 1].startswith("-"))' in _src, "a bare -fa after -- gets a start-up warning (llama.cpp's -fa needs a value)")

# 7: the row says the real reason (critic 9653046d N1, L1, L2)
def why(ls, **kw):
    g = ml(ls, **kw)
    return g.get("miss") or " ".join((g.get("miss_by_ub") or {}).values())
fresh()
store(KA, "b12969", engine="stock")
w = why(KB)
check("engine stock (this plan: plugin)" in w and "same llama.cpp base tag (b12969)" in w and "libraries changed" not in w, f"a stock record, a plugin plan: the row names the engine ({w[:160]})")
fresh()
store(KA, "b12969", fa="off")
w = why(KB)
check("flash attention off (this plan: on)" in w and "libraries changed" not in w, f"a -fa off record: the row names flash attention ({w[:160]})")
fresh()
store(KA, "b12969", mtp=True)
w = why(KB)
check("MTP on (this plan: MTP off)" in w, f"an MTP record: the row names MTP ({w[:160]})")
fresh()
store(KA, "b12969")
w = why(KC)
check("b12969, this build is b13000" in w, f"another base tag: the row names both tags ({w[:200]})")
w = why(KN)
check("this build has no llama.cpp base tag" in w, f"a build with no tag: the row says so ({w[:200]})")
fresh()
store(KA, None)
w = why(KB)
check("that load has no llama.cpp base tag" in w, f"a record with no tag: the row says so ({w[:200]})")

# 5
check(lr.other_build_margin(100) == 256.0 and abs(lr.other_build_margin(4000) - 400.0) < 1e-9, "the margin is max(10 %, 256 MiB)")

# 6: LAUNCHER-1592 (PC 2026-12-20): the kit with patch 0108 (CPU-only) planned its first start from the old kit's 2775.78 MiB + 10 % (3053) and the second from its own load (2775.78)
OLD = "0004,0020,0030,0040,0090,0091,0092,0093,0094,0095,0096,0097,0098,0099,0101,0106,0107".split(",")
H1 = "h0123456789abcdef"
OLD = OLD + [H1]
ND = "n" + lr.NEUTRAL_PATCH_DIGESTS["0108"]
NEW = OLD + ["0108", ND]
check(lr.other_build_margin(2775.78, NEW, OLD) == 0.0 and lr.other_build_margin(2775.78, OLD, NEW) == 0.0, "builds that differ only by the CPU-only patch 0108: no margin (both starts plan from 2775.78)")
check(abs(lr.other_build_margin(2775.78, NEW, OLD + ["0109"]) - 277.578) < 1e-6, "another patch in the difference keeps the 10 % margin")
check(abs(lr.other_build_margin(2775.78, NEW, None) - 277.578) < 1e-6 and abs(lr.other_build_margin(2775.78, None, OLD) - 277.578) < 1e-6, "an unknown patch list on either side keeps the margin")
check(lr.other_build_margin(100, NEW, OLD) == 0.0 and lr.other_build_margin(100, NEW, OLD[:-1] + ["0108", ND]) == 256.0, "a removed non-neutral patch keeps the margin")
cache6 = os.path.join(tmp, "c6"); os.makedirs(cache6)
ent6 = {"buffers": {"compute_mib": 2775.78, "context_mib": 100.0}}
lr.save(cache6, GID, "a" * 16, MID, 65536, 512, None, "plugin", False, dict(ent6, buffers=dict(ent6["buffers"])), base="b12969", fa="on", patches=OLD)
m6 = lr.lookup(cache6, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=NEW)
check(m6.get("compute_mib") == 2775.78 and m6["compute_from"]["margin_mib"] == 0.0, f"lookup: a load of the build without 0108 sizes the compute buffer as measured ({m6.get('compute_mib')})")
m6b = lr.lookup(cache6, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=None)
check(abs(m6b.get("compute_mib", 0) - 3053.358) < 1e-3, f"lookup with no patch list: the 10 % margin as before ({m6b.get('compute_mib')})")

# 7: Codex f77b6761 H1 / M8: identical lists keep the margin; invalid cached metadata never raises and keeps the margin
check(abs(lr.other_build_margin(2775.78, OLD, OLD) - 277.578) < 1e-6 and lr.neutral_patch_diff(OLD, OLD) is None, "identical patch lists (two different binaries): the margin stays")
check(lr.neutral_patch_diff(NEW, OLD) == ["0108"], "the exempt difference is exactly the neutral patch")
for bad in (5, "0004,0108", [4, 108], ["0004", "0004"], [], ["0004", "108x"], {"a": 1}, None):
    try:
        mg = lr.other_build_margin(2775.78, NEW, bad)
    except Exception as e:                      # noqa: BLE001
        mg = f"raised {type(e).__name__}"
    check(isinstance(mg, float) and abs(mg - 277.578) < 1e-6, f"invalid cached patch metadata {bad!r}: no exception, the margin stays ({mg})")
cache7 = os.path.join(tmp, "c7"); os.makedirs(cache7)
lr.save(cache7, GID, "a" * 16, MID, 65536, 512, None, "plugin", False, {"buffers": {"compute_mib": 2775.78, "context_mib": 100.0}}, base="b12969", fa="on", patches=OLD)
m7 = lr.lookup(cache7, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=OLD)
check(abs(m7.get("compute_mib", 0) - 3053.358) < 1e-3 and not m7["compute_from"]["neutral_patches"], "lookup with identical patch lists: the 10 % margin")
m7b = lr.lookup(cache7, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=NEW)
check(m7b["compute_from"]["neutral_patches"] == ["0108"], "lookup: the exemption is recorded in compute_from (the plan line names it)")
# the plan line says why there is no margin (Codex M7)
fresh()
store(KA, "b12969", scale=3.0)
m8 = ml(KB)
m8["buffers"][2048]["from_build"] = dict(m8["buffers"][2048]["from_build"], margin_mib=0.0, neutral_patches=["0108"])
r8, t8 = rows(m8)
w8 = r8["gpu_compute_mib"]["why"]
check("+0 MiB margin (none: the two builds differ only by patch 0108, a CPU-only patch by reading its source, with one equal GPU compute figure on our PC (n=1, forecast)" in w8 and "PATCHES-moe-cache.txt next to the server" in w8 and "applied-patches manifest" in w8 and "max of 10 %" not in w8, f"the plan row explains the zero margin ({w8[:200]})")
# 8: the strict PATCHES parser (Codex H2)
import moe_cache as mc8
def codes_of(line):
    d = os.path.join(tmp, "ls8"); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "PATCHES-moe-cache.txt"), "w", newline="").write(line)
    return mc8.llama_patch_codes(os.path.join(d, "llama-server"))
NUMS = [c for c in NEW if not c.startswith(("h", "n"))]
good = "llama.cpp b12969 + moe-cache patches " + ",".join(NUMS) + " built in, switches all off"
check(codes_of(good + "\n") == sorted(NUMS) and codes_of(good + "\r\n") == sorted(NUMS), "the bundler's line (LF or CRLF) parses to the full sorted list")
check(codes_of(good + "\npatch content " + H1[1:] + "\npatch 0108 content " + ND[1:] + "\n") == sorted(NEW) and codes_of(good + "\npatch content zz\n") == sorted(NUMS), "the second line adds the content hash; a malformed one adds nothing (no exemption)")
# Codex ac112b91 (4): 0108 with other content, or no digest, gets no exemption
check(lr.other_build_margin(100, OLD + ["0108", "n0123456789abcdef"], OLD) == 256.0 and lr.other_build_margin(100, OLD + ["0108"], OLD) == 256.0 and lr.other_build_margin(100, OLD, OLD + ["0108"]) == 256.0, "0108 with another digest or none: the margin stays")
check(lr.neutral_patch_diff(["0108", H1, ND], [H1]) is None and not lr.patch_list_ok([H1, ND]), "a list of only hash tokens is not a patch list (critic-fable-1 L2)")
# M1 (critic-opus-20): equal numbers but a different content hash, or no hash on one side, keep the margin
H2 = "hfedcba9876543210"
check(lr.other_build_margin(100, NEW, [c for c in OLD if c != H1] + [H2]) == 256.0 and lr.other_build_margin(100, NEW, [c for c in OLD if c != H1]) == 256.0 and lr.other_build_margin(100, [c for c in NEW if c != H1], OLD) == 256.0, "a different or missing content hash keeps the margin")
for bad_line in ("llama.cpp b12969 + moe-cache patches 0004,0108, 0109 built in, switches all off", "llama.cpp b12969 + moe-cache patches 0004,0108,0109x built in, switches all off",
                 "llama.cpp b12969 + moe-cache patches 0004,0004 built in, switches all off", good + " extra", "llama.cpp b12969 + moe-cache patches 0004,0108", "official build", "",
                 "llama.cpp b12969 + moe-cache patches " + ",".join(["%04d" % i for i in range(4, 80)]) + " built in, switches all off X"):
    check(codes_of(bad_line + "\n") is None, f"odd PATCHES line is refused (None, margin kept): {bad_line[:70]!r}")
long_ok = "llama.cpp b12969 + moe-cache patches " + ",".join(["%04d" % i for i in range(4, 60)]) + " built in, switches all off"
check(len(long_ok) > 200 and codes_of(long_ok + "\n") == ["%04d" % i for i in range(4, 60)], "a long but complete list (over 200 characters) is read whole, not truncated")
check(mc8.llama_patch_codes(os.path.join(tmp, "nonexistent", "llama-server")) is None, "no PATCHES file: None")

# 9: critic-sonnet-12 M1: the exact PC case: the old kit's record was saved BEFORE the patches field existed -> no list -> the margin stays (the exemption helps from the next kit on)
cache9 = os.path.join(tmp, "c9"); os.makedirs(cache9)
lr.save(cache9, GID, "a" * 16, MID, 65536, 512, None, "plugin", False, {"buffers": {"compute_mib": 2775.78, "context_mib": 100.0}}, base="b12969", fa="on")        # no patches= at all
m9 = lr.lookup(cache9, GID, "b" * 16, MID, 65536, 512, None, "plugin", False, base="b12969", fa="on", patches=NEW)
check(abs(m9.get("compute_mib", 0) - 3053.358) < 1e-3 and not m9["compute_from"]["neutral_patches"], "a record saved before the patch list existed (the PC's old kit): the 10 % margin stays, no exemption line")

print("\nother build checks: " + ("FAILED: " + "; ".join(fails) if fails else "all passed"))
sys.exit(1 if fails else 0)
