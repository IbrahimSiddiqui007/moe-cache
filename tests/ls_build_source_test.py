#!/usr/bin/env python3
"""LAUNCHER-1646 (floor-1, 12-24): where llama-server's build number comes from (bin/moe_cache.py ls_build, ls_build_note). A llama.cpp built from a shallow clone or a
source tarball reports 'build 1' or a small count; before this, that meant 'unknown' and a looped model silently fell back to the old dense-bias rule (-ub 128, slower
prompts) even on the pinned build. Fake llama-server scripts print each --version form; no model, no GPU. Standard library only.
   python3 tests/ls_build_source_test.py"""
import os, re, stat, sys, tempfile, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
import gguf_plan  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(prefix="lsbuild-")
def fake(name, version_text, kit_note=None):
    d = os.path.join(tmp, name); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "llama-server")
    with open(p, "w") as f:
        f.write("#!/bin/sh\ncat <<'EOF' >&2\n" + version_text + "\nEOF\n")
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
    if kit_note:
        open(os.path.join(d, "PATCHES-moe-cache.txt"), "w").write(kit_note + "\n")
    return p

def build(p):
    mc._LS_BUILD.clear(); mc._LS_BUILD_SRC.clear()
    return mc.ls_build_cached(p), mc.ls_build_note(p)

os.environ.pop("MOE_CACHE_LS_BUILD", None)
# 1. a real count: as before, no note
p = fake("real", "version: 1.1.0-dev (build 12969, commit 74e7f4465)\nbuilt with GNU 11.4.0 for Linux x86_64")
n, note = build(p)
check(n == 12969 and note == "", f"--version build 12969: 12969, no note [got {n}, {note!r}]")
# 2. a shallow clone of the pin: 'build 38' + the pin's commit -> named by the commit
p = fake("shallow", "version: 1.1.0-dev (build 38, commit 74e7f4465)\nbuilt with GNU 16.2.1 for Linux x86_64")
n, note = build(p)
check(n == 12969 and "commit 74e7f4465 = b12969" in note and "build 38" in note, f"shallow clone of the pin (build 38): b12969 from its commit, printed [got {n}, {note!r}]")
# 3. 'build 1' + an unknown commit: unknown, and the note says why and how to name it
p = fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)")
n, note = build(p)
check(n is None and "build 1" in note and "5c1d42e" in note and "MOE_CACHE_LS_BUILD" in note, f"build 1, unknown commit: None, the note names the reason and the switch [got {n}, {note!r}]")
# 4. the kit's own note next to it names the base tag
p = fake("kit", "version: 1.1.0-dev (build 1, commit 0123456ab)", kit_note="llama.cpp b13565 + moe-cache patches 0004,0020 built in, switches off")
n, note = build(p)
check(n == 13565 and "PATCHES-moe-cache.txt (b13565)" in note, f"kit note b13565 with build 1: 13565 from the kit note [got {n}, {note!r}]")
# 5. MOE_CACHE_LS_BUILD names it and wins
os.environ["MOE_CACHE_LS_BUILD"] = "13000"
n, note = build(fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)"))
check(n == 13000 and "MOE_CACHE_LS_BUILD" in note, f"MOE_CACHE_LS_BUILD=13000: 13000, printed [got {n}, {note!r}]")
os.environ["MOE_CACHE_LS_BUILD"] = "7"
n, _ = build(fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)"))
check(n is None, f"MOE_CACHE_LS_BUILD=7 (not a real count) is ignored [got {n}]")
os.environ.pop("MOE_CACHE_LS_BUILD", None)
# 6. the old '--version' form and a missing binary
n, note = build(fake("old", "version: 4567 (abcdef1)"))
check(n == 4567 and "untrusted" not in note and "under b12207" in note and "MOE_CACHE_LS_BUILD" in note,
      f"old form 'version: 4567 (abcdef1)': 4567 is used, and the note says a number under the oldest pin with an unknown commit may be a short count [got {n}, {note!r}]")
n, _ = build(os.path.join(tmp, "missing", "llama-server"))
check(n is None, f"no binary: None [got {n}]")

# 7. the table matches CI: every identity.yml row with a bNNNNN name, and llama_patched.yml's LLAMA_COMMIT with its 'release bNNNNN' comment
rows = {}
for line in open(os.path.join(HERE, ".github", "workflows", "identity.yml")):
    m = re.search(r'name: "[^"]*-b(\d{4,6})-[^"]*", sha: "([0-9a-f]{40})"', line)
    if m:
        rows[m.group(2)[:9]] = int(m.group(1))
m = re.search(r"LLAMA_COMMIT: ([0-9a-f]{40})\s+# llama\.cpp release b(\d+)", open(os.path.join(HERE, ".github", "workflows", "llama_patched.yml")).read())
check(bool(m), "llama_patched.yml names LLAMA_COMMIT and its release tag")
if m:
    rows[m.group(1)[:9]] = int(m.group(2))
missing = {k: v for k, v in rows.items() if mc.KNOWN_LLAMA_COMMITS.get(k) != v}
check(rows and not missing, f"KNOWN_LLAMA_COMMITS holds every CI pin with its build ({len(rows)} pins; missing or wrong: {missing})")
check(all(k in mc.KNOWN_LLAMA_COMMITS for k in mc.TESTED_COMMITS), "every TESTED_COMMITS entry has a known build")

# 8. end to end: a looped model on Vulkan, the default switches; the shallow clone of the pin gets the compact-bias -ub, an unknown build says so
META = {"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24, "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3,
        "inkling2_loop.attention.head_count": [24] * 24}
gguf_plan.read_meta = lambda p: dict(META)
MiB = 1048576
gguf_plan.model_layout = lambda p: {"expert_bytes_by_layer": {i: 547 * MiB for i in range(24)}}
mc.model_parts = lambda m: [m]
said = []
mc.say = lambda msg, *a, **k: said.append(msg)
mc.FLOOR_DEFAULT_ON = False
os.environ.pop("MOE_CACHE_LOOP_UB", None)
def loop_ub(ls):
    mc._LS_BUILD.clear(); mc._LS_BUILD_SRC.clear(); said.clear()
    a = types.SimpleNamespace(exact=False, cpu_only=False, n_cpu_moe=None, ub="auto", loop_armed=True, vulkan_listing=True, cuda_listing=False)
    extra = ["-ub", "512", "-b", "2048"]
    r = mc.inkling_loop_stage(a, extra, "m.gguf", "512", "12", None, False, ctx=65536, tuned={"compute_mib": 4660}, ls=ls)
    why = (mc.loop_compact_ub(a, ls, extra, mc.loop_meta("m.gguf")) or (None, None))[1] or ""
    return r[0], why, list(said)
ub, why, out = loop_ub(fake("shallow", "version: 1.1.0-dev (build 38, commit 74e7f4465)"))
check(ub == "512" and "b12969" in why and "commit 74e7f4465" in why, f"shallow clone of the pin: compact-bias -ub 512, the source printed [got {ub}, {why[:160]!r}]")
ub, why, out = loop_ub(fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)"))
note = [m for m in out if "build is unknown" in m]
check(ub == "128" and note and "dense-bias rule" in note[0] and "MOE_CACHE_LS_BUILD" in note[0], f"unknown build: -ub 128, and a start line says why (no silent fallback) [got {ub}, {note}]")
ub, why, out = loop_ub(fake("real", "version: 1.1.0-dev (build 12969, commit 74e7f4465)"))
check(ub == "512" and not [m for m in out if "build is unknown" in m], f"real b12969: -ub 512, no unknown-build line [got {ub}]")

# 9. critic b0985538 (L1-L5)
said.clear()
n, note = build(fake("short1000", "version: 1000 (74e7f44)"))
check(n == 12969 and "commit 74e7f44 = b12969" in note and "build 1000" in note, f"L1: a shallow clone of 1000 commits of the pin: the pin wins over the number, printed [got {n}, {note!r}]")
check(any(m.startswith("moe-cache: llama-server build b12969 (build number from its commit") for m in said), f"L4: the start line names the source once [said {said[-2:]}]")
said.clear()
n, note = build(fake("short1000u", "version: 1.1.0-dev (build 1000, commit 0badc0de1)"))
check(n == 1000 and "under b12207" in note and "MOE_CACHE_LS_BUILD" in note and any("llama-server build b1000 (from --version" in m for m in said),
      f"L1: 1000 with an unknown commit is used but not silently: the start line says it may be a short count [got {n}, {said[-1:]}]")
os.environ["MOE_CACHE_LS_BUILD"] = "13000"
p_a, p_b = fake("rank_a", "version: 1.1.0-dev (build 12969, commit 74e7f4465)"), fake("rank_b", "version: 1.1.0-dev (build 13565, commit 223a76a1f)")
check(mc.ls_build(p_a) == 13000 == mc.ls_build(p_b) and mc.ls_build(p_a, use_env=False) == 12969 and mc.ls_build(p_b, use_env=False) == 13565,
      "L2: MOE_CACHE_LS_BUILD names the server you run, the ranking of several servers reads their own numbers (use_env=False)")
_rank_src = launcher_src.read_launcher_src()
check(_rank_src.count("ls_build(c, use_env=False)") == 3 and "ls_build(c) or 0" not in _rank_src, "L2: the three server rankings call ls_build(c, use_env=False)")
for bad in ("b12969", "7", "abc"):
    os.environ["MOE_CACHE_LS_BUILD"] = bad; said.clear(); mc._LS_BUILD_WARNED.clear()
    build(fake("unknown", "version: 1.1.0-dev (build 1, commit 5c1d42e)"))
    check(any(f"MOE_CACHE_LS_BUILD={bad}: not understood" in m for m in said), f"L3: MOE_CACHE_LS_BUILD={bad} is not ignored silently [said {said[:1]}]")
os.environ.pop("MOE_CACHE_LS_BUILD", None)
n, note = build(fake("swapped", "version: 1.1.0-dev (build 38, commit 74e7f4465)", kit_note="llama.cpp b13565 + moe-cache patches 0004,0020 built in, switches off"))
check(n == 12969 and "kit note PATCHES-moe-cache.txt says b13565" in note, f"L5: a kit note that disagrees with the binary's commit: the commit wins, the conflict is printed [got {n}, {note!r}]")
n, note = build(fake("kitreal", "version: 1.1.0-dev (build 13565, commit 223a76a1f)", kit_note="llama.cpp b13565 + moe-cache patches 0004,0020 built in, switches off"))
check(n == 13565 and note == "", f"a CI kit whose note, number and commit agree: no note [got {n}, {note!r}]")

print(f"ls build source test: {'PASS' if not fails else 'FAIL (' + str(len(fails)) + ')'}")
sys.exit(1 if fails else 0)
