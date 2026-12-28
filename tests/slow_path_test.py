#!/usr/bin/env python3
"""LAUNCHER-001: the launcher turns the plugin's slow-path log lines into one plain sentence each. The lines are the ones src/mc_backend.inl prints (checked
against the source here, so a reworded plugin message breaks this test instead of the warning).   python3 tests/slow_path_test.py"""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

lines = {
    "no-mem-1": "moe-cache: a long-prompt block needs 539 MiB of GPU memory but only 538 MiB are free: it stays on the CPU (a smaller --moe-cache-mib or --gpu-margin leaves room; about 704 MiB per layer for this model)",
    "no-mem-big": "moe-cache: a long-prompt block needs 2300 MiB of GPU memory but only 900 MiB are free: it stays on the CPU (a smaller ...)",
    "no-op": "moe-cache: the GPU backend does not support MUL_MAT_ID with iq2_xxs weights: such expert blocks stay on the CPU",
    "no-ram": "moe-cache: a long-prompt block would upload whole expert tensors with experts not in RAM: it stays on the CPU",
    "alloc": "moe-cache: could not allocate GPU memory for a long-prompt block: blocks stay on the CPU for 64 graphs, then the GPU is tried again",
    "no-pin": "moe-cache: no pinned host buffer for the long-prompt block's result (out of memory): it is read back the plain way",
}
kinds = {k: (mc.slow_path_note(v) or (None, ""))[0] for k, v in lines.items()}
check(kinds == {"no-mem-1": "no-mem", "no-mem-big": "no-mem", "no-op": "no-op", "no-ram": "no-ram", "alloc": "alloc", "no-pin": "no-pin"}, f"all five kinds are recognised ({kinds})")
check("short by 1 MiB" in mc.slow_path_note(lines["no-mem-1"])[1] and "539" in mc.slow_path_note(lines["no-mem-1"])[1], "538 vs 539 MiB says it is short by 1 MiB")
check("short by" not in mc.slow_path_note(lines["no-mem-big"])[1] and "lower --vram" in mc.slow_path_note(lines["no-mem-big"])[1], "a big gap does not say 'short by'")
check(mc.slow_path_note("moe-cache: long-prompt block for 8192 tokens: uploading only the 40 of 256 experts it uses") is None, "'uploading only the n of m experts' is expected and stays quiet")
check(mc.slow_path_note("moe-cache: long-prompt block for 8192 tokens: uploading whole expert tensors (shown once)") is None, "ENGINE-1616: the whole-tensor upload line is expected and stays quiet (it is not the no-RAM slow path)")
check(mc.slow_path_note("llama-server: prompt processing 100 %") is None, "other lines stay quiet")
# the patterns still match the plugin source's format strings
src = open(os.path.join(HERE, "src", "mc_backend.inl"), encoding="utf-8").read()
src = re.sub(r'"\s*\n\s*"', "", src)
for kind, text in (("no-mem", "a long-prompt block needs %.0f MiB of GPU memory but only %.0f MiB are free"), ("no-op", "such expert blocks stay on the CPU"),
                   ("no-ram", "would upload whole expert tensors with experts not in RAM: it stays on the CPU"),
                   ("alloc", "could not allocate GPU memory for a long-prompt block: blocks stay on the CPU for 64 graphs"), ("no-pin", "no pinned host buffer for the long-prompt block")):
    check(text in src, f"src/mc_backend.inl still prints the {kind} line")
# LAUNCHER-1462 side bug 3: llama-server's idle-slot purge (laptop log 2026-12-10, ctx 52224, --cache-ram 0) gets one plain sentence: recovery, not a crash
purge = "0.54.518.438 W srv  try_clear_id: purging slot 0 with 31460 tokens"
pn = mc.slot_purge_note(purge)
check(bool(pn) and "not a crash" in pn and "slot 0, 31460 tokens" in pn and "-np 1" in pn, f"purging slot line gets the recovery note ({pn})")
check(mc.slot_purge_note("0.54.515.879 W decode: failed to find a memory slot for batch of size 2048") is None, "the note keys on the purge line only (printed once it is known what happened)")
# the line is still the one this llama.cpp prints (the pinned tree, when it is checked out next to this repo)
srv = os.path.join(HERE, "..", "llama-0098", "tools", "server", "server-context.cpp")
if os.path.exists(srv):
    check('"purging slot %d with %zu tokens\\n"' in open(srv, encoding="utf-8").read(), "server-context.cpp still prints 'purging slot %d with %zu tokens'")
else:
    print(f"  skip server-context.cpp check: no llama.cpp tree at {os.path.normpath(srv)} (the pattern is checked where the tree is checked out next to this repo)")

# TOOLS-1419: every other plugin line the launcher or the page reads is still printed by the plugin, in the words the reader looks for
import glob  # noqa: E402
import moe_cache_logclass as logs  # noqa: E402
import moe_cache_monitor as mm  # noqa: E402

def joined(*patterns):
    """The files' text with string literals split over lines glued back together."""
    return "".join(re.sub(r'"[ \t]*\n[ \t]*f?"', "", open(p, encoding="utf-8").read()) for pat in patterns for p in sorted(glob.glob(os.path.join(HERE, *pat.split("/")))))

plugin = joined("src/*.inl", "src/*.h", "src/*.cpp")
sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src  # noqa: E402
# The launcher is bin/moe_cache.py with its include files (CLEANUP-1697), plus moe_cache_draft.py (CLEANUP-812: the MTP lines moved there).
launcher = re.sub(r'"[ \t]*\n[ \t]*f?"', "", launcher_src.read_launcher_src()) + joined("bin/moe_cache_draft.py")
for text, reader in (("plugin disabled", "plugin_off_line"), ("not loaded, the model loads the normal way", "plugin_off_line"), ("moe-cache: cache mode", "check --run"),
                     (logs.STATS_PREFIX, "the page's counters"), ("moe-cache: approximate routing (skip): %llu low-ranked picks looked at, %llu given up", "the Monitor"),
                     ("moe-cache: approximate: fewer experts (MOE_CACHE_FEWER=%d): %llu of the lowest-ranked picks", "the Monitor")):
    check(text in plugin, f"the plugin still prints '{text[:60]}' (read by {reader})")
check(mm.APPROX_RE.search("moe-cache: approximate routing (skip): 10 low-ranked picks looked at, 3 given up") is not None, "the Monitor reads the approximate-routing line")
check(mm.FEWER_RE.search("moe-cache: approximate: fewer experts (MOE_CACHE_FEWER=2): 10 of the lowest-ranked picks on executor layers dropped") is not None, "the Monitor reads the fewer-experts line")
check(mc.plugin_off_line(b"moe-cache: x - plugin disabled") and mc.plugin_off_line(b"moe-cache: x: not loaded, the model loads the normal way"), "plugin_off_line reads both of those")
for name in sorted(n for n in dir(logs) if n.startswith("PHRASE_") and n != "PHRASE_ALL_GPU"):
    text = getattr(logs, name)
    text = text[len("moe-cache: "):] if text.startswith("moe-cache: ") else text
    check(text in launcher, f"the launcher still prints logs.{name} ('{text[:50]}')")
check("all experts fit in your GPU memory" in launcher, "the launcher still prints logs.PHRASE_ALL_GPU (built from two parts)")

check(logs.PHRASE_ALL_GPU not in logs.PHRASE_PLACED_CPU and logs.PHRASE_CACHED_LAYERS not in logs.PHRASE_PLACED_CPU, "the -ot variant of the all-on-GPU line has its own phrase")

# one classifier: whatever the page lifts as a warning, the Monitor does not call plain info
for l in ("moe-cache: llama-server exited with code -9", "moe-cache: llama-server was stopped by signal 9", "llama-server: invalid argument: --foo",
          "moe-cache: MOE_CACHE_WIN_VIEW: Windows refused a working-set minimum of 21.97 GiB (error 1314): resident experts may be trimmed"):
    check(logs.is_warning(l) and mm.classify(l, False)[1] == "warn", f"page and Monitor both warn: {l[:60]}")
check(not logs.is_warning("warning: no usable GPU found, --gpu-layers option will be ignored"), "'no usable GPU found' stays out of the page's warnings")

# every bin module the launcher and the page import is in the kits (they copy bin/*.py) and the post-update import check names the shared classifier
import moe_cache_update as up  # noqa: E402
for f in glob.glob(os.path.join(HERE, "bin", "moe_cache*.py")):
    for mod in re.findall(r"^[ \t]*(?:import|from) (moe_cache\w*)", open(f, encoding="utf-8").read(), re.M):
        if not os.path.isfile(os.path.join(HERE, "bin", mod + ".py")):
            check(False, f"{os.path.basename(f)} imports {mod}, which is not in bin/")
kit = open(os.path.join(HERE, "tools", "make_windows_kit.sh"), encoding="utf-8").read()
ui_src = open(os.path.join(HERE, "bin", "moe_cache_ui.py"), encoding="utf-8").read()
check('"$X"/bin/*.py' in kit and "moe_cache_logclass" in kit, "the Windows kit copies every bin/*.py and its import check names the classifier")
# the updater's list is also run against an OLDER kit (--allow-downgrade): newer modules are reached through the imports of the listed ones
check("import moe_cache_logclass" in ui_src and "moe_cache_ui" in up.KIT_MODULES and "moe_cache_logclass" not in up.KIT_MODULES,
      "the updater reaches the classifier through moe_cache_ui, so a downgrade to a version without it is not rolled back")
sys.exit(1 if fails else 0)
