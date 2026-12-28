#!/usr/bin/env python3
"""LAUNCHER-1225 step 2: the never-list (planner/never_list.json + never_list.py). Every row is well formed and names its evidence; a listed setting is vetoed only
inside its scope (backend, dense/MoE, context); the auto-tune's candidate filter drops a listed candidate and keeps C0; a setting the user gave gets a note, never a refusal."""
import json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
sys.path.insert(0, os.path.join(HERE, "bin"))
import never_list as nl              # noqa: E402
import moe_cache as mc               # noqa: E402
import moe_cache_autotune as at      # noqa: E402

fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += not ok


with open(nl.PATH, encoding="utf-8") as f:
    raw = json.load(f)
check(raw.get("schema") == 1 and len(raw["rows"]) == len(nl.rows()) >= 5, f"never_list.json loads, every row kept ({len(nl.rows())} rows)")
ids = [r["id"] for r in nl.rows()]
check(len(ids) == len(set(ids)), "row ids are unique")
check(all(r.get("loss") and r.get("source") and ("value" in r or "min" in r) for r in nl.rows()), "every row says the measured loss, its source row and the value it lists")
_code = re.compile(r"\b[A-Z][A-Z0-9]{1,15}-[0-9]{3,4}\b")
check(all(nl.title(r) == r.get("title", "").strip() and r["title"] and not _code.search(r["title"] + " " + r["loss"]) for r in nl.rows()),
      "every row has a plain title, and neither the title nor the loss (the printed parts) carries a row code (TOOLS-1783)")
check(nl.title({"source": "PREFILL-185"}) == "a setting measured as a loss", "a row without a title prints plain words, never its source code")
check({"dflash-draft", "vk-no-host-visible-vidmem", "ub-8192", "mtp-dense-128k"} <= set(ids), "seeded from the ledger losses: DFlash draft, Vulkan host-visible vidmem off, -ub 8192, MTP dense 128k")

vk = {"backend": "vulkan", "model": "moe", "ctx": 65536}
cu = {"backend": "cuda", "model": "moe", "ctx": 65536}
check(nl.backend_of("Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n") == "vulkan", "backend from the device listing: Vulkan")
check(nl.backend_of("Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 (8188 MiB, 7600 MiB free)\n") == "cuda", "backend from the device listing: CUDA")
check(nl.backend_of("") is None, "no listing: backend unknown")
env_edit = [{"dim": "vk", "env": "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "value": "1"}]
check(nl.veto(env_edit, vk) and not nl.veto(env_edit, cu) and not nl.veto(env_edit, {"ctx": 65536}), "Vulkan env row: vetoed on Vulkan only (CUDA and an unknown backend: not)")
ub8k = [{"dim": "ub", "flag": "-ub", "value": "8192", "also": ["--ubatch-size"]}]
check(nl.veto(ub8k, vk) and not nl.veto([dict(ub8k[0], value="4096")], vk) and not nl.veto(ub8k, cu), "-ub 8192 (and up) vetoed on Vulkan MoE 64k (where it was measured), -ub 4096 not, CUDA not")
check(nl.veto([{"dim": "ub", "flag": "--ubatch-size", "value": "16384"}], vk), "-ub row also matches the long spelling")
mtp = [{"dim": "mtp", "flag": "--spec-type", "value": "draft-mtp"}]
check(nl.veto(mtp, {"backend": "vulkan", "model": "dense", "ctx": 131072}) and not nl.veto(mtp, {"backend": "vulkan", "model": "dense", "ctx": 65536})
      and not nl.veto(mtp, {"backend": "vulkan", "model": "moe", "ctx": 131072}), "MTP row: dense at 128k+ only (64k dense and 128k MoE stay tunable)")
check(nl.veto([{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}], cu) is None, "placement deltas are never listed")

# the auto-tune filter in the launcher
cands = [at.Candidate("C0", "plan", []), at.Candidate("ub8192", "-ub 8192", ub8k), at.Candidate("np1", "-np 1", [{"dim": "np", "flag": "-np", "value": "1"}])]
kept, out = mc.never_filter(cands, vk)
check([c.id for c in kept] == ["C0", "np1"] and out == ["ub8192 (a micro-batch of 8192 or more for a MoE model at 64k and up on Vulkan)"], f"never_filter drops the listed candidate, keeps C0 and the rest ({[c.id for c in kept]}, {out})")
kept, out = mc.never_filter(cands[:1], cu)
check([c.id for c in kept] == ["C0"] and out == [], "C0 alone: kept")

# notes for the user's own settings
vkd = {"backend": "vulkan", "model": "dense", "ctx": 65536}
notes = nl.user_notes(["llama-server", "-ub", "8192", "--spec-type", "draft-dflash"], [], vkd, environ={}) + nl.user_notes(["llama-server", "-ub", "8192"], [], vk, environ={})
check(len(notes) == 2 and all("yours is kept" in n for n in notes) and any("(a micro-batch of 8192 or more for a MoE model at 64k and up on Vulkan)" in n for n in notes)
      and any("(DFlash drafting on a dense model at 64k and up on Vulkan)" in n for n in notes) and not any(_code.search(n) for n in notes),
      "user's -ub 8192 (Vulkan MoE 64k) and DFlash (Vulkan dense 64k): a note each with the row's plain title and its measured loss, no row code, nothing refused")
n16 = nl.user_notes(["llama-server", "-ub", "16384"], [], vk, environ={})
n64 = nl.user_notes(["llama-server"], [], vk, environ={"GGML_VK_SUBALLOCATION_BLOCK_SIZE": "64M"})
check(len(n16) == 1 and "-ub 16384 (a micro-batch of 8192 or more" in n16[0] and len(n64) == 1 and "(a changed Vulkan memory block size (measured at 256 MiB))" in n64[0],
      f"a title stays true for every value its row vetoes: -ub 16384 and a 64M block size (critic compact-1 F1, F2 on b93147d9) ({n16}, {n64})")
check(nl.user_notes(["llama-server", "-ub", "8192", "--spec-type", "draft-dflash"], [], cu, environ={}) == [],
      "...on CUDA (not measured there) neither is noted: the rows stay inside their measured scope (backend, model, context)")
check(nl.user_notes(["llama-server", "-ub", "8192"], [], dict(vk, ctx=32768), environ={}) == [], "...-ub 8192 at 32k: out of the measured scope")
check(nl.user_notes(["llama-server", "-ub", "4096"], [], cu, environ={}) == [], "an unlisted value: no note")
check(len(nl.user_notes(["llama-server"], [], vk, environ={"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"})) == 1, "the user's environment variable on Vulkan: one note")
check(nl.user_notes(["llama-server"], [], cu, environ={"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"}) == [], "...on CUDA: out of scope, no note")
check(nl.user_notes(["llama-server", "-ub=8192"], [], vk, environ={}) != [], "-ub=8192 spelling is seen too")
check(nl.rows(os.path.join(HERE, "no-such-file.json")) == [], "a missing list vetoes nothing")

# answer classes (LAUNCHER-1225 step 2): exact / placement picked freely, quality only with a passed gate, unknown = quality without a gate
check(nl.answer_class("ncmoe") == ("placement", None) and nl.answer_class("ub")[0] == "placement" and nl.answer_class("np")[0] == "placement"
      and nl.answer_class("threads")[0] == "placement" and nl.answer_class("ramlock")[0] == "exact",
      "classes: --n-cpu-moe, -ub, -np, threads placement (not shown token-identical: critic of 59abd70); RAM lock exact")
check(nl.answer_class("kv") == ("quality", "kv8") and nl.answer_class("fast")[0] == "quality" and nl.answer_class("approx")[0] == "quality" and nl.answer_class("mtp") == ("quality", "mtp"),
      "classes: KV type, --fast, --approx, MTP are quality, each with its gate row")
check(nl.answer_class("no-such-dim") == ("quality", None) and nl.answer_class("gpu_kv_mib")[0] == "input", "an unknown setting counts as quality without a gate; gpu_* sizes are inputs")
check(nl.tuner_may_pick([{"dim": "ncmoe", "flag": "--n-cpu-moe", "delta": -2}])[0] and nl.tuner_may_pick([{"dim": "ub", "flag": "-ub", "value": "1024"}])[0], "the tuner may pick placement and exact settings")
ok_q4, why_q4 = nl.tuner_may_pick([{"dim": "fast", "flag": "--fast", "value": "1"}])
check(not ok_q4 and "fast1" in why_q4, f"--fast (gate fast1 lost) is never picked on its own ({why_q4})")
check(not nl.tuner_may_pick([{"dim": "mystery", "flag": "--x", "value": "1"}])[0], "an unknown dimension is never picked on its own (fail closed)")
check(nl.tuner_may_pick([{"dim": "kv", "flag": "-ctk", "value": "q8_0"}])[0] == nl.gate_passed("kv8") and nl.gate_passed("kv8") is False, "q8_0 KV: never picked by the tuner on its own, its gate row kv8 is 'lost' since 2026-12-03 (the KV cache stays f16)")
import moe_cache_approx as _ax_mtp
# DECODE-1860 (2026-12-28): the row mtp is "lost" (wrong-output guard), so the tuner may not pick MTP on its own; with the row "kept" (in this process only) it may again
check(nl.tuner_may_pick([{"dim": "mtp", "flag": "--spec-type", "value": "draft-mtp"}])[0] is False and not nl.gate_passed("mtp"), "DECODE-1860 guard: the tuner never picks MTP on its own while its row mtp is 'lost'")
_ax_mtp.token_mode("mtp")["status"] = "kept"
try:
    check(nl.tuner_may_pick([{"dim": "mtp", "flag": "--spec-type", "value": "draft-mtp"}])[0] is True and nl.gate_passed("mtp"), "DEFAULTS-1613: MTP may be picked by the tuner: its row mtp is 'kept' (owner 2026-12-21, drafting ON for users; dense models stay vetoed in never_filter)")
finally:
    _ax_mtp.token_mode("mtp")["status"] = "lost"
cq = [at.Candidate("C0", "plan", []), at.Candidate("fast", "--fast", [{"dim": "fast", "flag": "--fast", "value": "1"}]), at.Candidate("np1", "-np 1", [{"dim": "np", "flag": "-np", "value": "1"}])]
kept, out = mc.never_filter(cq, cu)
check([c.id for c in kept] == ["C0", "np1"] and out and "changes answers" in out[0], f"the launcher's filter drops a quality candidate whose gate did not pass ({out})")
missing = os.path.join(HERE, "no-such-never-list.json")
check(nl.answer_class("ub", missing) == ("placement", None) and nl.answer_class("kv", missing) == ("quality", "kv8") and nl.answer_class("mystery", missing) == ("quality", None),
      "missing never_list.json: the built-in classes keep the known dimensions (an unknown one still counts as changing answers)")
with open(nl.PATH, encoding="utf-8") as f:
    table = {k: v for k, v in json.load(f)["answer_classes"].items() if k != "about"}
check({k: (v["class"], v.get("gate")) for k, v in table.items()} == nl.BUILTIN_CLASSES, "the built-in table is the same as the file's")
import moe_cache_planfile as pf
check(pf._row("n_cpu_moe", "20", "probe", "x")["class"] == "placement" and pf._row("kv_type", "q8_0", "probe", "x")["class"] == "quality" and pf._row("free_gpu_gib", 7.5, "probe", "x")["class"] == "input",
      "plan file rows carry their answer class")

print("PASS (0 failed)" if not fails else f"FAIL ({fails} failed)")
sys.exit(1 if fails else 0)
