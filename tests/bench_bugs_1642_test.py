#!/usr/bin/env python3
"""bench_bugs_1642_test (TOOLS-1642): the bench-report, record and check bugs an outside tester found on Windows 10 + an NVIDIA 8 GB laptop (v0.3.10.2, 2026-12-21).
One block per item from the outside tester's 2026-12-21 findings (kept outside this repository). No model, no server, no GPU, no Windows: the Windows parts are pure
functions driven with the tester's own strings. Same file on Linux and Windows CI."""
import contextlib, io, os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import moe_cache_bench as mb  # noqa: E402
import moe_cache_record as rr  # noqa: E402
import moe_cache_ui as ui  # noqa: E402
import gguf_plan as gp  # noqa: E402

FAILS = []
GIB = 2 ** 30


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


# ---- item 1: the record names the plugin DLL the plan loads, not the newest DLL by date
d = tempfile.mkdtemp(prefix="bench bugs 1642 ")
api4 = os.path.join(d, "ggml-moe-cache-api4.dll")
api2 = os.path.join(d, "ggml-moe-cache-api2.dll")
for p_ in (api4, api2):
    open(p_, "wb").write(b"x")
os.utime(api4, (1, 1)); os.utime(api2, (2_000_000_000, 2_000_000_000))        # api2 is the NEWER file
line = f'$env:GGML_BACKEND_PATH="{api4}"; $env:MOE_CACHE_SIZE_GIB="auto"; & C:\\x\\llama-server.exe -m x.gguf -c 8192'
check(mb.plan_plugin_lib(line) == api4, "item 1: the plan's GGML_BACKEND_PATH (a path with spaces, PowerShell quotes) is the DLL the record names, not the newer api2 file")
d2 = tempfile.mkdtemp(prefix="bb1642-")
so = os.path.join(d2, "libggml-moe-cache.so")
open(so, "wb").write(b"x")
if os.name != "nt":      # a Linux list syntax (colon separated)
    check(mb.plan_plugin_lib(f"env LD_PRELOAD=/other.so:{so} llama-server -m x") == so, "item 1: LD_PRELOAD (a list) works the same on Linux")
check(mb.plan_plugin_lib("llama-server -m x") is None, "item 1: no plugin in the plan: None (the record keeps its own search)")

# ---- item 2: the server process under the launcher at any depth (a venv python.exe redirector adds a level)
procs = [(10, 1, "python.exe"), (11, 10, "python.exe"), (12, 11, "llama-server.exe"), (20, 10, "conhost.exe"), (30, 1, "llama-server.exe")]
check(ui.pick_descendant(procs, 10) == 12, "item 2: launcher -> python redirector -> python -> llama-server: found at depth 2 (a direct-child match gave None)")
check(ui.pick_descendant([(10, 1, "python.exe"), (12, 10, "Llama-Server.exe")], 10) == 12, "item 2: a direct child still found, any letter case")
check(ui.pick_descendant(procs, 20) is None and ui.pick_descendant([], 10) is None, "item 2: none below the pid: None (not a server elsewhere in the table)")
check(ui.pick_descendant([(10, 11, "python.exe"), (11, 10, "python.exe")], 10) is None, "item 2: a parent-id cycle ends (never loops)")

# ---- item 3: PowerShell env syntax in the plan line
ps = '$env:MOE_CACHE_SIZE_GIB="auto"; $env:LLAMA_NO_MMAP_PREFETCH="1"; $env:MOE_CACHE_RAM_GIB="11.293"; & llama-server.exe -m x.gguf -ngl 99 --n-cpu-moe 35 -c 8192 -ub 2048'
check(rr.env_in_line(ps) == {"MOE_CACHE_SIZE_GIB": "auto", "LLAMA_NO_MMAP_PREFETCH": "1", "MOE_CACHE_RAM_GIB": "11.293"}, f"item 3: record env without quotes or ';' ({rr.env_in_line(ps)})")
check(rr.env_in_line("env MOE_CACHE_SIZE_GIB=auto GGML_VK_X=1 llama-server") == {"MOE_CACHE_SIZE_GIB": "auto", "GGML_VK_X": "1"}, "item 3: the Linux 'env A=1 B=2' form is unchanged")
check("cache size: auto" in mb.plan_summary(ps) and '"' not in mb.plan_summary(ps) and ";" not in mb.plan_summary(ps), f"item 3: the report says 'cache size: auto' ({mb.plan_summary(ps)})")
check("cache 11.293 GiB" in mb.plan_summary(ps.replace('"auto"', '"11.293"')), "item 3: a number is still 'cache N GiB'")

# ---- item 5: the 'Fits in RAM' row is the real comparison, apart from the launcher's pick
ft = mb.fits_text(15.5, 34, "plugin", False)
check(ft.startswith("yes: model 15.5 GB, RAM 34 GB") and "launcher picked moe-cache" in ft, f"item 5: a 15.5 GB model on 34 GB RAM fits although the launcher picked the plugin ({ft})")
check(mb.fits_text(66, 32, "plugin", False).startswith("no:") and "forced" in mb.fits_text(15.5, 34, "stock", True), "item 5: a model over the RAM is 'no'; a forced report says so")
check(mb.fits_text(None, 34, "stock", False).startswith("not known"), "item 5: a missing figure is said, not guessed")

# ---- item 6: the commit bar of `check` follows the detected GPU, no '16 GB GPU' literal
bar8, keep = mc.commit_bar(46.7e9, 8192)
bar0, _ = mc.commit_bar(46.7e9, None)
check(abs(bar8 - (keep + 8192 * 2 ** 20)) < 1 and keep == max(6e9, 0.125 * 46.7e9) and bar0 == keep, f"item 6: bar = GPU memory + the launcher's kept commit ({bar8 / 1e9:.1f} GB for 8 GB, {bar0 / 1e9:.1f} GB without a GPU)")
w8 = mc.commit_bar_words(bar8, keep, 8192)
check("16 GB" not in w8 and "8 GB GPU" in w8, f"item 6: the words name the detected 8 GB card ({w8[:70]})")
src = launcher_src.read_launcher_src()
check("tight for a 16 GB GPU" not in src and "cfree >= 20e9" not in src, "item 6: neither the 16 GB text nor the 20e9 bar is in the launcher")

# ---- item 14.6: the commit limit cross-check against Windows' own counter
tp_ok = '"(PDH-CSV 4.0)","\\\\PC\\Memory\\Commit Limit"\n"12/22/2026 10:00:00.123","49400000000"\n\nThe command completed successfully.\n'
ag, tx = mc.commit_limit_crosscheck(40.9e9, tp_ok)
check(ag is False and "40.9 GB" in tx and "49.4 GB" in tx and "report both numbers" in tx, f"item 14.6: the tester's 40.9 vs 49.4 GB is reported as a difference ({tx[:80]})")
check(mc.commit_limit_crosscheck(49.3e9, tp_ok)[0] is True and mc.commit_limit_crosscheck(49.4e9, "")[0] is None, "item 14.6: equal figures agree; an unreadable counter is None")

# ---- item 7: the MTP head of a dense model is counted
def tensors(names):
    return [(n, 100) for n in names]
saved = (gp.shards, gp.read_tensors)
gp.shards = lambda p: [p]
try:
    gp.read_tensors = lambda p: tensors(["blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.2.nextn.eh_proj.weight", "blk.2.ffn_up.weight"])
    dense = gp.model_layout("x.gguf")
    gp.read_tensors = lambda p: tensors(["blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.nextn.eh_proj.weight"])
    moe = gp.model_layout("x.gguf")
finally:
    gp.shards, gp.read_tensors = saved
check(dense["mtp_head_blocks"] == 1 and dense["mtp_blocks"] == 0, f"item 7: a dense model's head (no experts) is 1 block for display, mtp_blocks (experts) stays 0 ({dense['mtp_head_blocks']}, {dense['mtp_blocks']})")
check(moe["mtp_head_blocks"] == 1 and moe["mtp_blocks"] == 1, "item 7: a MoE head is counted both ways")

# ---- item 11: a dense model gets the RAM warning on the stock path
class M(mc.Machine):
    def __init__(self, avail, total=31.4 * GIB):
        self.avail, self.total = avail, total
    def mem_for_server(self, ram_gb): return self.avail
    def mem_available(self): return self.avail
    def mem_total(self): return self.total

out = io.StringIO()
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    r_low = mc.dense_weights_ram_warn(9.0, M(1.0 * GIB), 8192)           # the tester's dense 27B: 1.0 GiB available
    r_ok = mc.dense_weights_ram_warn(9.0, M(20 * GIB), 8192)
    r_none = mc.dense_weights_ram_warn(0, M(1.0 * GIB), 8192)
check(r_low and "warning" in out.getvalue() and "RAM" in out.getvalue(), "item 11: 9 GiB left in RAM with 1 GiB available warns")
check(r_ok is None and r_none is None, "item 11: enough RAM, or nothing left in RAM: silent")

# ---- item 13: the record collects the thread count; the model hash says it is head-only
facts = mb._log_facts(["llama threadpool init, n_threads = 16", "print_info: n_layer = 65", "unrelated line"])["lines"]
check(len(facts) == 2 and any("n_threads" in l for l in facts), "item 13: the server's n_threads line is kept")
st = rr.settings_from("llama-server -m x.gguf -c 8192", log_lines=facts)
check(st["threads"] == 16, f"item 13: threads {st['threads']} from the server log")
mdl = os.path.join(d, "m.gguf")
open(mdl, "wb").write(b"GGUF" + b"\0" * 64)
env = rr.collect_environment(mdl, None, listing="", version_line="", backend="Vulkan", lib=api4, identity={"quant": "Q4"})
check(env["model"]["sha256_full"] == rr.HEAD_ONLY and rr.NR not in env["model"]["sha256_full"], "item 13: sha256_full says 'head 16 MiB only', not 'not recorded'")
check(env["software"]["plugin_file"] == "ggml-moe-cache-api4.dll", "item 1: collect_environment names the lib it is given")

# ---- item 14.1: the path scrubber keeps the flags between two paths
home = os.path.expanduser("~")
cmd = f'& {home}\\llama\\llama-server.exe -m D:\\models\\Qwen3.8-27B.gguf -c 8192 -fa on --jinja --chat-template-file {home}\\AppData\\Local\\Temp\\midsystem-6c38.jinja --min-p 0 -ctk q8_0'
sc = mb.scrubber()(cmd)
check("-c 8192 -fa on --jinja --chat-template-file" in sc and "Qwen3.8-27B.gguf" in sc and "-ctk q8_0" in sc and "midsystem-6c38.jinja" in sc, f"item 14.1: flags between -m and the template path survive ({sc})")
sp = mb.scrubber()(r"D:\Private Stuff\models\x.gguf and C:\Users\Someone Else\y.gguf")
check("Private" not in sp and "Someone" not in sp and "x.gguf" in sp and "y.gguf" in sp, f"item 14.1: a folder with a space is still removed ({sp})")

# ---- item 14.2: -ot patterns count as CPU expert layers
ot = r"-ngl 99 --n-cpu-moe 0 -c 8192 -ot blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|18|19|20|21|22|23)\.ffn_(gate_up|gate|up|down)_exps\.weight=CPU --no-op-offload"
check(rr.ot_cpu_layers(ot) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 18, 19, 20, 21, 22, 23], "item 14.2: the launcher's -ot form is read (20 layers)")
st = rr.settings_from("llama-server -m x.gguf " + ot, log_lines=["print_info: n_layer          = 44"])
check(st["n_cpu_moe"] == 20 and st["gpu_expert_layers"] == 24, f"item 14.2: 44 layers, 20 experts on the CPU by -ot: {st['gpu_expert_layers']} on the GPU ({st['n_cpu_moe']} on the CPU)")
st2 = rr.settings_from("llama-server -m x.gguf --n-cpu-moe 5 -ot blk\\.(3|4|9)\\.ffn_up_exps\\.weight=CPU", log_lines=["print_info: n_layer = 44"])
check(st2["n_cpu_moe"] == 6, f"item 14.2: --n-cpu-moe 5 (layers 0-4) and -ot 3|4|9 together: 6 layers ({st2['n_cpu_moe']})")
check(rr.ot_cpu_layers("llama-server -m x --n-cpu-moe 3") is None and rr.parse_cmdline("llama-server -m x")["ot_cpu_layers"] is None, "item 14.2: no -ot: None, nothing changes")

# ---- item 14.3: the table shows the tokens the servers counted
check(mb.real_prompt_tokens([{"prompt_tokens": 1741}, {"prompt_tokens": 1741}], 2000) == "1741", "item 14.3: 1741 counted, not the 2000 asked for")
check(mb.real_prompt_tokens([{"prompt_tokens": 1741}, {"prompt_tokens": 1848}], 2000) == "1741 / 1848", "item 14.3: two tokenizers: both numbers")
check(mb.real_prompt_tokens([{"error": "x"}], 2000) == "2000 requested", "item 14.3: no run counted: says 'requested'")

# ---- item 14.4: the auto-tune probe: a slow model is stopped with the real reason, and status 0 is a timeout
why = mc.decode_probe_too_slow(2.05, 512, 150)
check(why and "too slow" in why and "2.0 tok/s" in why.replace("2.1", "2.0") or (why and "tok/s" in why), f"item 14.4: 2 tok/s, 512 tokens, 150 s left: stopped at once ({str(why)[:80]})")
check(mc.decode_probe_too_slow(40.0, 512, 150) is None and mc.decode_probe_too_slow(None, 512, 150) is None, "item 14.4: a fast model, or no pre-check figure: the probe runs")
check("HTTP 0" not in mc.probe_failure_text("decode", 0, 12) and "no answer" in mc.probe_failure_text("decode", 0, 12), "item 14.4: status 0 is worded as no answer in the time left")
check(mc.probe_failure_text("prompt", 500, 12) == "the prompt probe failed (HTTP 500)", "item 14.4: a real HTTP code is still shown")

# ---- item 14.5: the NVIDIA commit warning no longer claims the estimate is only for AMD / Intel
wv = mc.nvidia_commit_warning("3.5 GPU buffers = 5.4 GB", 11.8e9, 40.8e9, True)
wc = mc.nvidia_commit_warning("3.5 GPU buffers = 5.4 GB", 11.8e9, 40.8e9, False)
check("AMD / Intel GPUs)" not in wv and "counts the card's memory" in wv and "not a refusal" in wv, "item 14.5: Vulkan build: says the card IS counted, and that it is a warning")
check("leaves the card's memory out" in wc, "item 14.5: CUDA build: says the card is left out")

# ---- item 14.8 / 14.9: both arms get the same --cache-ram; the notes declare the remaining differences
moe_l = "& x -m a.gguf -ngl 99 --n-cpu-moe 35 -c 8192 -fa on --min-p 0 -ub 2048 -b 2048 --cache-ram 0 --chat-template-file C:/t/m.jinja --jinja"
stk_l = "& x -m a.gguf -ngl 99 --n-cpu-moe 33 -c 8192 -fa on -ub 512 -b 2048 --cache-ram 2048"
check(mb.cache_ram_pin(moe_l, []) == ["--", "--cache-ram", "0"] and mb.cache_ram_pin(moe_l, ["--cache-ram", "5"]) == [] and mb.cache_ram_pin(stk_l.replace(" --cache-ram 2048", ""), []) == [],
      "item 14.8: the moe-cache plan's --cache-ram goes to both arms; the user's own wins; none in the plan: nothing")

# main 12-23 (identity 51172314336 on f5495b66): the pin goes through the launcher's REAL parser, as the plan probe and every arm send it (no model is opened)
import types as _ty
mc_ = mb.mc
_pin = mb.cache_ram_pin(moe_l, [])
for _mode in ("stock", "moe-cache"):
    _a = _ty.SimpleNamespace(llama_server="llama-server", ctx=2048, ram=None, extra=list(_pin))
    _argv = mb.arm_argv("m.gguf", _mode, _a, 8099)
    try:
        _o, _ex, _ = mc_.parse_server(_argv[1:])
        _ok = _ex == ["--cache-ram", "0"] and _o.model == "m.gguf"
    except SystemExit as _e:
        _ok, _ex = False, f"refused: {_e}"
    check(_argv[0] == "server" and _ok, f"the {_mode} arm's command with the --cache-ram pin parses in the launcher and hands --cache-ram 0 to llama-server ({_ex})")
for _ext in (["--stock"] + _pin, list(_pin), ["--exact", "--no-long-prompt"] + _pin):
    try:
        _o, _ex, _ = mc_.parse_server(mb.plan_argv("m.gguf", "llama-server", None, 2048, _ext)[1:])
        _ok = _ex == ["--cache-ram", "0"] and _o.plan_json
    except SystemExit as _e:
        _ok, _ex = False, f"refused: {_e}"
    check(_ok, f"the plan probe {_ext[:-3] or 'default'} with the pin parses in the launcher ({_ex})")
try:
    mc_.parse_server(["m.gguf", "--cache-ram", "0"]); _old_ok = True
except SystemExit:
    _old_ok = False
check(not _old_ok, "the old pin (--cache-ram as a launcher flag) is refused by the launcher's parser: the check above can fail")
note = mb.arm_differences(moe_l, stk_l)
check(len(note) == 1 and "-ub: stock 512, moe-cache 2048" in note[0] and "--min-p: stock default, moe-cache 0" in note[0] and "--cache-ram: stock 2048, moe-cache 0" in note[0]
      and "--n-cpu-moe" not in note[0], f"item 14.9: -ub, --min-p and --cache-ram differences are declared, the engine split is not ({note[0][:90]})")
check(mb.arm_differences(moe_l, moe_l) == [], "item 14.9: equal arms: no note")

# ---- the cache-hit note (item 2): the report says why the counters are empty
src_b = open(os.path.join(HERE, "..", "bin", "moe_cache_bench.py"), encoding="utf-8").read()
check('res["stats_note"]' in src_b and "cache hit rate and logical expert reads are empty" in src_b, "item 2: a run records why its counters are missing and the report prints it")

print("bench-bugs-1642 test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
