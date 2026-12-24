#!/usr/bin/env python3
"""Public-use audit fixes (audit of d18c1375, findings 1-8, 10 and the control page's dense awareness). Model-free: sparse GGUF headers, fake machine, dry-runs only.
   python3 tests/public_fixes_test.py
1 the Qwen3.6-35B-A3B file pattern; 2 the page's verdict for a dense model; 3 other .gguf files listed; 4 `check` on a dense model; 5 dense_ffn_override says why it skips;
6 dense Qwen sampling cards; 7 --exact names the launcher's own flags; 8 the -fitt text follows the command; 10 --ctx in the commit refusal."""
import contextlib, io, json, os, re, struct, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP0 = tempfile.mkdtemp(prefix="moe-pubfix-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP0, "cache")
os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP0, "config")
os.environ["HOME"] = os.environ["USERPROFILE"] = os.path.join(TMP0, "home")
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import sparsefile                      # noqa: E402
import launch_plan_test as lp          # noqa: E402
import moe_cache as mc                 # noqa: E402
import moe_cache_pick as pk            # noqa: E402
import moe_cache_ui as ui              # noqa: E402
import commit_guard as cg              # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GIB = 2**30

def string(x):
    b = x.encode(); return struct.pack("<Q", len(b)) + b

def make_gguf(path, arch="llama", n_layers=24, d=2048, extra_kv=(), moe=False, size_pad=0):
    """a sparse GGUF header: attention + FFN per layer (dense), or with one expert tensor per layer (moe=True)"""
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        if moe:
            add(f"blk.{l}.ffn_up_exps.weight", [d, 4 * d, 8], 12, d // 256 * 144 * 4 * d * 8)
        else:
            add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    kv = [("general.architecture", 8, string(arch)), (f"{arch}.block_count", 4, struct.pack("<I", n_layers)), (f"{arch}.context_length", 4, struct.pack("<I", 8192)),
          (f"{arch}.embedding_length", 4, struct.pack("<I", d)), (f"{arch}.attention.head_count", 4, struct.pack("<I", 16)), (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 4))]
    if moe:
        kv.append((f"{arch}.expert_count", 4, struct.pack("<I", 8)))
    kv += list(extra_kv)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off + size_pad)

# ---- 1: the Qwen3.6-35B-A3B local pattern ----
pat = pk.MODELS["qwen3.6-35b"]["pattern"]
for name, want in (("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", True), ("Qwen3.6-35B-A3B-Q4_K_M.gguf", True), ("qwen3.6-35b-a3b-q4_k_m.gguf", True),
                   ("Qwen3.6-27B-Q4_K_M.gguf", False), ("mmproj-Qwen3.6-35B-A3B-F16.gguf", False), ("Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf", False),
                   ("Qwen3.6-35B-A3B-Q8_0.gguf", False), ("Qwen3.6.gguf", False)):
    check(bool(re.search(pat, name)) == want, f"1: qwen3.6-35b pattern {'matches' if want else 'skips'} {name}")

with tempfile.TemporaryDirectory() as tmp:
    fol = os.path.join(tmp, "models"); os.makedirs(fol)
    cat = os.path.join(fol, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(cat, arch="qwen35moe", moe=True); sparsefile.truncate_path(cat, int(pk.MODELS["qwen3.6-35b"]["size"]))
    d27 = os.path.join(fol, "Qwen3.6-27B-Q4_K_M.gguf"); make_gguf(d27, arch="qwen35")
    mm = os.path.join(fol, "mmproj-Qwen3.6-35B-A3B-F16.gguf"); open(mm, "wb").write(b"GGUF")
    fl = pk.find_local([fol], ollama_stores=[])
    check(fl.get("qwen3.6-35b") == os.path.abspath(cat), "1: find_local: only the 35B-A3B Q4_K_M file is taken for the catalogue entry (not the dense 27B, not the projector)")

    # ---- 3 (a): other .gguf files listed with type, size and a fit verdict ----
    other = pk.other_local([fol], fl.values(), ram_cap=64 * GIB)
    names = [e["name"] for e in other]
    check(names == ["Qwen3.6-27B-Q4_K_M.gguf"], f"3a: other_local lists the dense 27B, not the catalogue file or the projector ({names})")
    e = other[0]
    check(e["kind"] == "dense" and e["arch"] == "qwen35" and e["size"] == os.path.getsize(d27) and "dense" in e["verdict"] and "fits in RAM" in e["verdict"], f"3a: dense, arch, size, fit verdict ({e['verdict'][:60]})")
    small_cap = pk.other_local([fol], fl.values(), ram_cap=1 * GIB)[0]
    check("bigger than the RAM" in small_cap["verdict"] or "fits in RAM" not in small_cap["verdict"], "3a: a model over the RAM cap says so")
    # M1: imatrix, draft head and a file with no architecture are not models to run
    imx = os.path.join(fol, "imatrix_unsloth.gguf"); make_gguf(imx, arch="llama", extra_kv=[("general.type", 8, string("imatrix"))])
    dfl = os.path.join(fol, "Qwen3.8-27B-DFlash2-Q4_K_M.gguf"); make_gguf(dfl, arch="dflash")
    noarch = os.path.join(fol, "weird.gguf"); open(noarch, "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    nm = [e["name"] for e in pk.other_local([fol], fl.values())]
    check("imatrix_unsloth.gguf" not in nm and "Qwen3.8-27B-DFlash2-Q4_K_M.gguf" not in nm and "weird.gguf" not in nm, f"M1: imatrix, DFlash draft and a no-arch file are not listed ({nm})")
    for q in (imx, dfl, noarch):
        os.remove(q)
    # M2 (picker): RAM vs GPU memory
    check(pk.dense_fit_words(10e9, 8e9, 24e9)[0] == "gpu" and pk.dense_fit_words(10e9, 20e9, None)[0] == "ram" and pk.dense_fit_words(10e9, 8e9, 4e9)[0] == "split"
          and pk.dense_fit_words(30e9, 8e9, 4e9)[0] == "drive" and pk.dense_fit_words(1e9, None, None)[0] == "unknown", "M2: dense_fit_words: gpu / ram / split / drive / unknown")
    # M8: a symlink to a catalogue file is the same file
    lnk = os.path.join(fol, "link-to-cat.gguf")
    try:
        os.symlink(cat, lnk)
        check("link-to-cat.gguf" not in [e["name"] for e in pk.other_local([fol], fl.values())], "m8: a symlinked copy of a catalogue file is not listed again")
        os.remove(lnk)
    except OSError:
        pass
    mo = os.path.join(fol, "Some-MoE-Q4.gguf"); make_gguf(mo, arch="llama", moe=True)
    mv = [e for e in pk.other_local([fol], fl.values(), ram_cap=64 * GIB) if e["kind"] == "moe"][0]["verdict"]
    check("launcher runs stock llama-server" in mv, f"m10: a MoE file that fits RAM: says stock, not 'plugin applies' ({mv[:70]})")
    os.remove(mo)
    moe_other = os.path.join(fol, "Some-MoE-Q4.gguf"); make_gguf(moe_other, arch="llama", moe=True)
    junk = os.path.join(fol, "broken.gguf"); open(junk, "wb").write(b"notgguf")
    kinds = {e["name"]: e["kind"] for e in pk.other_local([fol], fl.values())}
    check(kinds.get("Some-MoE-Q4.gguf") == "moe" and kinds.get("broken.gguf") == "unreadable", f"3a: a MoE file outside the catalogue and an unreadable file are listed too ({kinds})")
    check(any("Qwen3.6-27B" in l for l in pk.other_local_lines(other)) and pk.other_local_lines([]) == [], "3a: the picker text names the file; nothing to say when there is none")
    os.remove(moe_other); os.remove(junk)

    # ---- 2: the page's verdict for a dense model bigger than the memory ----
    ui.default_folders = lambda: [fol]
    ui.ollama_roots = lambda: []
    big = os.path.join(fol, "Dense-70B-Q4_K_M.gguf"); make_gguf(big, arch="llama", size_pad=6 * GIB)
    r = ui.plan_model(big, ram="4", vram="0.5", ctx=8192)
    check(r["kind"] == "dense" and "cannot plan" not in r["verdict"] and "dense" in r["verdict"], f"2: dense model bigger than RAM: verdict says dense, not 'cannot plan this model' ({r['verdict']})")
    check("drive" in r["verdict"], "M2: bigger than RAM and the GPU together: layers run from the drive")
    rs = ui.plan_model(big, ram="4", vram="4.5", ctx=8192)
    check("part of the layers run on the CPU" in rs["verdict"] and "drive" not in rs["verdict"], f"M2: bigger than RAM but RAM + GPU hold it: not 'from the drive' ({rs['verdict']})")
    rg = ui.plan_model(big, ram="4", vram="16", ctx=8192)
    check("fits in GPU memory" in rg["verdict"], f"M2: fits the GPU: says so ({rg['verdict']})")
    check("not a MoE" not in " ".join(r["reasons"]) and r["summary"].startswith("Dense model"), "2: its summary is the dense one")
    _si = ui.system_info                    # the page reads the machine's free GPU memory: with a card that has room the 27B file fits it ("fits in GPU memory"), so the test pins the free-VRAM reading to None (no free-memory figure; the check wants the plain "fits in RAM" verdict)
    ui.system_info = lambda *a_, **k_: dict(_si(*a_, **k_), vram_free=None)
    try:
        r2 = ui.plan_model(d27, ram="40", ctx=8192)
    finally:
        ui.system_info = _si
    check(r2["kind"] == "dense" and "fits in RAM" in r2["verdict"], f"2: dense model that fits: plain llama-server verdict ({r2['verdict']})")
    html = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
    check('dense-model' in html and html.count("moe-only") >= 8 and 'id="approx" class="moe-only"' in html and 'p.kind == "dense"' in html,
          "GUI: dense model hides the --approx dropdown, the expert Monitor cards and tiles (moe-only), and shows a dense hint")

    # ---- 4: check on a dense model ----
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        rc = mc.check([d27, "--llama-server", os.path.join(tmp, "no-such-llama-server")])
    txt = out.getvalue()
    check("[WARN] MoE model" not in txt and "moe-cache will not help" not in txt and "[INFO] dense model" in txt, "4: check MODEL on a dense file: an INFO line, no 'moe-cache will not help' warning")
    check("[WARN] plugin" not in txt and "[FAIL] plugin" not in txt, "4: check on a dense file: no plugin warning or failure")
    mcheck = io.StringIO()
    with contextlib.redirect_stdout(mcheck), contextlib.redirect_stderr(mcheck):
        mc.check([cat, "--llama-server", os.path.join(tmp, "no-such-llama-server")])
    check("[INFO] dense model" not in mcheck.getvalue(), "4: a MoE file is not called dense")
    f_d = mc.fit_line(10.0, 8.0, dense=True)
    check(f_d and f_d[0] is False and "dense" in f_d[1] and "moe-cache does not change this" in f_d[1], "4: fit line for a dense model over memory does not say 'moe-cache helps most'")
    check("helps most" in mc.fit_line(10.0, 8.0)[1], "4: fit line for a MoE model is unchanged")

    # ---- 5: dense_ffn_override says why it returns None ----
    class M:
        def __init__(self, free): self.free = free
        def free_vram_bytes(self): return self.free
    A = lambda **k: types.SimpleNamespace(**dict(dict(vram=None, gpu_margin=None, no_ffn_ram=False), **k))
    def run_override(a, model, machine, extra=()):
        o = io.StringIO()
        with contextlib.redirect_stdout(o):
            r = mc.dense_ffn_override(a, model, 8192, False, None, machine, list(extra))
        return r, o.getvalue()
    r, o = run_override(A(no_ffn_ram=True), d27, M(1 * GIB))
    check(r is None and "--no-ffn-ram" in o, "5: --no-ffn-ram: says so")
    r, o = run_override(A(), d27, M(1 * GIB), ["-ot", "x"])
    check(r is None and "your own -ot" in o, "5: your own -ot: says so")
    r, o = run_override(A(), d27, M(None))
    check(r is None and "free GPU memory is unknown" in o, f"5: no GPU memory: says why ({o.strip()[:80]})")
    hyb = os.path.join(fol, "hybrid-Q4.gguf")
    make_gguf(hyb, arch="qwen35", extra_kv=[("qwen35.full_attention_interval", 4, struct.pack("<I", 4))])
    r, o = run_override(A(), hyb, M(1 * GIB))
    check(r is None and "hybrid" in o and "no FFN-in-RAM placement" in o, "5: a hybrid-recurrent model: says why")
    r, o = run_override(A(), os.path.join(tmp, "missing.gguf"), M(1 * GIB))
    check(r is None and "no FFN-in-RAM placement" in o and ("Error" in o or "not be read" in o), f"5: an unreadable file: says why, with the error type ({o.strip()[-70:]})")
    r, o = run_override(A(), d27, M(0.6 * GIB))
    check(r is None or isinstance(r, str), "5: a model that needs it still returns an -ot text or a printed reason")

    # ---- 6: sampling cards for dense Qwen, and a line for an unknown architecture ----
    args, why = mc.sampling_decide({"arch": "qwen35", "name": "Qwen3.6-27B"}, "Qwen3.6-27B-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check("--temp" in args and "--top-k" in args and why and "Qwen-family dense (Qwen3.6-27B) model card" in why, f"6: dense Qwen3.5/3.6 (arch qwen35) gets the card values, and says so ({why[:50] if why else why})")
    args, why = mc.sampling_decide({"arch": "qwen3", "name": "Qwen3-14B"}, "Qwen3-14B-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check(args[:2] == ["--temp", "0.6"] and "Qwen-family dense (Qwen3-8B/32B) model card" in why and "--presence-penalty" not in " ".join(args), "6/M5: dense Qwen3 (arch qwen3): thinking card 0.6, neutral label, no presence value (the card gives none)")
    args, why = mc.sampling_decide({"arch": "glm4moe", "name": "GLM-4.5-Air"}, "GLM-4.5-Air-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check(why and "card of another model" in why, f"741 a: a glm* architecture that is not GLM-5.3 gets the GLM card with the another-model note ({why[:60] if why else why})")
    args, why = mc.sampling_decide({"arch": "glm4moe", "name": "GLM-5.3-Flash"}, "GLM-5.3-Flash-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check(why and "card of another model" not in why, "741 a: the GLM-5.3 file keeps the plain card line")
    args, why = mc.sampling_decide({"arch": "llama", "name": "L"}, "L.gguf", [], False)
    check(args == [] and why and "no model card on file for architecture 'llama'" in why and "llama.cpp's own defaults" in why, "6: an architecture with no card: a printed line, no flags")
    args, why = mc.sampling_decide({"arch": "llama"}, "L.gguf", ["--temp", "0.2"], False)
    check(args == [] and why is None, "6: your own sampling flag: no note needed")
    args, why = mc.sampling_decide({}, "L.gguf", [], False)
    check(args == [] and why is None, "6: no architecture read: nothing to say")

    # ---- 7, 8, 10: the launcher on a dense model (dry-runs) ----
    def run(opts, extra=(), help_extra=""):
        old = lp.HELP_TEXT
        lp.HELP_TEXT = old + help_extra
        try:
            r = lp.run_case("linux", ["--ram", "12"] + opts, list(extra), d27, tmp)
        finally:
            lp.HELP_TEXT = old
        cmd = next((ln for ln in r["stdout"].splitlines() if "llama-server -m" in ln or "llama-server " in ln and " -m " in ln), "")
        return r["stdout"] + r["stderr"], cmd
    out, cmd = run(["--exact"])
    check("--exact: no token-changing mode is on" in out and "-fa on" in out.split("--exact: no token-changing mode is on")[1].split("\n")[0], "7: --exact names the launcher's own flags (-fa on ...)")
    # critics 9bbbccb3 / 858ac81a: the list is read from the real command, not a fixed set; a value you passed in any spelling is yours
    _cmd = ["llama-server", "-m", "M.gguf", "-ngl", "99", "--n-cpu-moe", "24", "-c", "131072", "-fa", "on", "--load-mode", "mmap", "--no-warmup", "--port", "8080",
            "-C", "0x1", "--cpu-strict", "1", "-Cb", "0x3", "--cpu-strict-batch", "1", "-tb", "4", "--device", "Vulkan0", "-ub", "512", "-b", "2048", "--cache-ram", "0",
            "-ot", "blk\\.(0|1|2|3|4|5|6|7|8|9|10|11|12)\\.ffn_.*=CPU", "-ot", "x=CPU", "--ctx-checkpoints", "0", "--moe-cache-mib", "900",
            "-lm", "none", "-cram", "4096"]
    _got = mc.exact_launcher_flags(_cmd, ["--", "-lm", "none", "-cram", "4096"])
    _want = ["-ngl 99", "--n-cpu-moe 24", "-fa on", "--no-warmup", "-C 0x1", "--cpu-strict 1", "-Cb 0x3", "--cpu-strict-batch 1", "-tb 4", "--device Vulkan0",
             "-ot x2", "--ctx-checkpoints 0", "--moe-cache-mib 900"]
    check(_got == _want, f"7: --exact lists every launcher flag from the command; -lm / -cram you passed are yours; -ub 512 / -b 2048 are llama-server's own ({_got})")
    _got = mc.exact_launcher_flags(["llama-server", "-ot", "a" * 60 + "=CPU", "--cache-ram=0"], ["--cache-ram=4096"])
    check(_got == ["-ot " + "a" * 37 + "..."], f"7: a long value is cut; --cache-ram=N you passed is yours ({_got})")
    import tempfile as _tf
    _d = _tf.mkdtemp(); _p1 = os.path.join(_d, "x" * 50 + ".gguf"); _p2 = os.path.join(_d, "y" * 50 + ".jinja"); open(_p1, "w").close(); open(_p2, "w").close()
    _got = mc.exact_launcher_flags(["llama-server", "--mmproj", _p1, "--chat-template-file", _p2], ["M.gguf"])
    check(_got == ["--mmproj " + _p1, "--chat-template-file " + _p2], f"7: a long path of a file that exists is shown whole, not cut ({_got})")
    _got = mc.exact_launcher_flags(["llama-server", "--mmproj-url", "https://example.org/some/long/folder/" + "x" * 50 + ".gguf"], ["M.gguf"])
    check(len(_got) == 1 and _got[0].endswith("...") and len(_got[0]) < 60, f"L5: a URL (a slash, but no file) is cut ({_got})")
    _got = mc.exact_launcher_flags(["llama-server", "-m", "M.gguf", "-ub", "1024", "-ngl", "99", "--n-cpu-moe", "40", "--ctx-checkpoints", "0", "-t", "8", "-c", "8192"],
                                   ["M.gguf", "--ub", "1024", "--agent", "--gpu-cache", "900", "--leave-room"])
    check(_got == ["-ub 1024", "-ngl 99", "--n-cpu-moe 40", "--ctx-checkpoints 0", "-t 8"],
          f"7: flags the launcher added from its plan or from a launcher option are all listed ('settings the launcher added'); only llama flags you typed are left out (critic cbbe8687; {_got})")
    _got = mc.exact_launcher_flags(["llama-server", "-m", "M.gguf", "--no-warmup", "--jinja", "-fa", "on", "--warmup", "--no-jinja"], ["M.gguf", "--", "--warmup", "--no-jinja"])
    check(_got == ["-fa on"], f"7: an opposite flag you typed (--warmup, --no-jinja) replaces ours (critic 3a5c59bb; {_got})")
    out, cmd = run([])
    check("--exact: no token-changing mode" not in out, "7: without --exact that line is not printed")
    check("Nothing else to tune for a dense model" in out, "10: a dense start says there is nothing else to tune, and what --ctx does")
    out, cmd = run([], help_extra="  --fit-target MiB\n")
    check(("-fitt 256" in cmd) == ("keeps 256 MiB" in out) and "-fitt 256" in cmd, f"8: help knows --fit-target: -fitt 256 on the command and the line says 256 MiB ({'-fitt 256' in cmd})")
    out, cmd = run([], extra=["--fit-target", "512"], help_extra="  --fit-target MiB\n")
    check("-fitt" not in cmd.replace("--fit-target", "") and "keeps 256 MiB" not in out and "your own --fit" in out, "8: your own --fit-target: no -fitt of ours and no 256 MiB text")
    out, cmd = run([])
    check("-fitt" not in cmd and "keeps 256" not in out and "no --fit-target" in out, "8: a llama-server without --fit-target: no flag, no 256 MiB text, the line says why")
    # critic fda6e34e L7: a help that failed to run says so, not "has no --fit-target" (the build may well have it)
    _lh = mc.ls_help
    mc.ls_help = lambda ls, run=None: mc.FailedHelp("")
    try:
        out, cmd = run([], help_extra="  --fit-target MiB\n")
    finally:
        mc.ls_help = _lh
    check("-fitt" not in cmd and "has no --fit-target" not in out and "help could not be read" in out, "L7: a failed --help: no -fitt, and the line says the help could not be read")
    out, cmd = run([], extra=["-fit", "off"], help_extra="  --fit-target MiB\n")
    check("keeps 256" not in out and "-fitt 256" not in cmd, "8: your own -fit off: no -fitt added, no text")

    full = cg.refusal_text(dict(need=20e9, floor=3e9, est=dict(total=17e9, gpu_total=5e9, copied_weights=9e9, host_kv=1e9, prompt_cache=0.0, plugin_cache=0.0, process=1e9, side_files=1e9)), 5e9, 40e9)
    check("--ctx N" in full, "10: the commit refusal names --ctx")
    check("--ctx" in mc.SERVER_HELP and "NOT \"plain llama-server\"" in mc.SERVER_HELP, "7: the --exact help says it is not plain llama-server")

for name, want in (("Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf", True), ("bartowski-Qwen3.6-35B-A3B-Q4_K_M.gguf", True), ("mmproj-Qwen3.6-35B-A3B-Q4_K_M.gguf", False), ("xQwen3.6-35B-A3B-Q4_K_M.gguf", False)):
    check(bool(re.search(pat, name)) == want, f"m7: pattern {'matches' if want else 'skips'} {name}")
a_, w_ = mc.sampling_decide({"arch": "llama", "sampling": {"temp": 0.3}}, "L.gguf", [], False)
check(a_ == [] and w_ and "general.sampling.temp" in w_ and "no model card" in w_, "m6: the no-card line names the GGUF's own general.sampling.* values")
check(mc.sampling_decide({"arch": "qwen35", "sampling": {}}, "Q.gguf", [], False)[1] is not None, "M5: dense card still prints its line")
# M3: the monitor's expert views follow the RUNNING server's model; the planner block follows the selection, scoped
fdense = os.path.join(TMP0, "d.gguf"); make_gguf(fdense); fmoe = os.path.join(TMP0, "m.gguf"); make_gguf(fmoe, arch="llama", moe=True)
check(ui.running_model_kind(["llama-server", "-m", fdense], {}) == "dense" and ui.running_model_kind(["llama-server", "-m", fmoe], {"model": fdense}) == "moe"
      and ui.running_model_kind([], {"model": fdense}) == "dense" and ui.running_model_kind([], {}) == "", "M3: running_model_kind reads the running -m, else the page's model, else ''")
html = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check('$("mondlg").classList.toggle("dense-model", p.model_kind == "dense")' in html and 'document.body.classList.toggle("dense-model"' not in html
      and '$("approx").parentElement' in html, "M3: Monitor toggled from the running plan, planner toggle scoped to the approx block, nothing page-wide")
import shutil, subprocess
node = shutil.which("node")
if node:
    fn = re.search(r"function tierSent\(\).*?\n", html).group(0) + re.search(r"function settings\(\) \{.*?\n\}\n", html, re.S).group(0)
    js = ("const els = {}; const $ = id => els[id] || (els[id] = { value: '', checked: false, parentElement: { classList: { contains: c => globalThis.denseOn } } });\n"
          "const S = { sel: 'm', engine: 'auto', mode: 'default', mtp: null, ctx: 8192, kinds: {} };\n" + fn + "\n"
          "els.approx = { value: 'careful' };\n"
          "S.kinds.m = 'cache'; const a = settings().approx; S.kinds.m = 'dense'; const b = settings().approx; const c = els.approx.value; delete S.kinds.m; const d = settings().approx; S.kinds.m = 'error'; const e = settings().approx; const f = settings().approx_raw; console.log(JSON.stringify([a, b, c, d, e, f]));\n")
    jf = os.path.join(TMP0, "settings.js"); open(jf, "w").write(js)
    o = subprocess.run([node, jf], capture_output=True, text=True, timeout=30)
    try:
        got = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        got = [o.stdout[-200:], o.stderr[-300:]]
    check(got == ["careful"] * 6, f"m2/m-f: settings() always sends the chosen tier (dense, unknown kind, error: the launcher refuses a dense one with its printed line); the plan key uses the raw value ({got})")
else:
    print("  skip M4 node check: no node")
with tempfile.TemporaryDirectory() as tmp2:
    dm = os.path.join(tmp2, "dense.gguf"); make_gguf(dm)
    def run2(opts, extra=()):
        r = lp.run_case("linux", ["--ram", "12"] + opts, list(extra), dm, tmp2)
        o_ = r["stdout"] + r["stderr"]
        ln = [l for l in o_.splitlines() if "--exact: no token-changing" in l]
        return ln[0] if ln else ""
    l_ = run2(["--exact"])
    check("-ub 512" not in l_ and "-fa on" in l_, f"m9: --exact line leaves out -ub 512 (llama-server's own default)")
    l_ = run2(["--exact"], ["-fa", "on", "--cache-ram", "100"])
    check("-fa on" not in l_ and "--cache-ram" not in l_, f"m9: values you passed after -- are not listed as the launcher's own ({l_[100:200]})")

# ---- critic e4568c12 m1-m6 ----
w = pk.dense_fit_words
check(w(10e9, 8e9, 11e9, kv=3e9)[0] != "gpu" and w(10e9, 8e9, 14e9, kv=3e9)[0] == "gpu" and "KV cache fit" in w(10e9, 8e9, 14e9, kv=3e9)[1]
      and "not counted" in w(10e9, 8e9, 14e9, kv=None)[1], "m1: GPU fit counts the KV cache of the context; without it the words say 'weights fit' and what is not counted")
check(w(10e9, 8e9, 1.7e9)[0] == "drive" and w(10e9, 8e9, 3.6e9)[0] == "split" and "and GPU memory together" not in w(10e9, 8e9, None)[1] and "no GPU memory found" in w(10e9, 8e9, None)[1],
      "m2: the split step has the same headroom as the RAM step; no GPU: no 'and GPU memory' wording")
with tempfile.TemporaryDirectory() as t3:
    fi = os.path.join(t3, "models"); os.makedirs(fi)
    real = os.path.join(fi, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(real, arch="qwen35moe", moe=True); sparsefile.truncate_path(real, int(pk.MODELS["qwen3.6-35b"]["size"]))
    ft = os.path.join(fi, "Huihui-Qwen3.6-35B-A3B-abliterated-Q4_K_M.gguf"); make_gguf(ft, arch="qwen35moe", moe=True); sparsefile.truncate_path(ft, int(pk.MODELS["qwen3.6-35b"]["size"] * 0.8))
    f3 = pk.find_local([fi], ollama_stores=[])
    check(f3.get("qwen3.6-35b") == os.path.abspath(real), "m3: the file with the catalogue's size is the catalogue row")
    os.remove(real)
    check("qwen3.6-35b" not in pk.find_local([fi], ollama_stores=[]), "m3: a finetune with the name's prefix but 20 % off the size is not taken for the catalogue row")
    row = pk.other_local([fi], [])[0]
    check(pk.size_matches(ft, pk.MODELS["qwen3.6-35b"]) is False, "m3: size_matches refuses a file 20 % off")
    check("no measured plan" in row["note"] and "no measured plan" in "\n".join(pk.other_local_lines([row])), "m3: it is listed with a note (finetune by its name here; a plain size mismatch says 'a different build')")
a_, w_ = mc.sampling_decide({"arch": "qwen35", "name": "Qwen3.8-27B"}, "Qwen3.8-27B-Q4_K_M.gguf", ["--reasoning", "on"], False)
a2_, w2_ = mc.sampling_decide({"arch": "qwen35", "name": "Qwen3.6-27B"}, "Qwen3.6-27B-Q4_K_M.gguf", ["--reasoning", "on"], False)
check("card of another model in this family" in w_ and "card of another model" not in w2_, "m5: the family note appears for a file that is not the card's model, not for the card's own model")
with tempfile.TemporaryDirectory() as t4:
    unk = os.path.join(t4, "dense.gguf"); make_gguf(unk)
    ru = ui.dense_verdict({"reasons": []}, unk, os.path.getsize(unk), None, False, None, 8192, None)
    check("not known here" in ru["summary"] and "not judged" in ru["summary"], f"m6: unknown memory: the summary says it is not judged ({ru['summary'][-70:]})")
    ru2 = ui.dense_verdict({"reasons": []}, unk, os.path.getsize(unk), None, True, None, 8192, None)
    check("Fits in RAM" in ru2["summary"], "m6: unknown memory but the stock rule fits: says fits in RAM")
html = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("Your --approx choice" in html and '$("approx").value = ""' not in html and "S.kinds" in html, "m4: the --approx choice is kept in the dropdown (never wiped), the hint says so, settings() uses the remembered kind")

# ---- critic 672084a3: M1, m-a .. m-h ----
import moe_cache_approx as ax
check(ax.mode_status("kv8", "Qwen3.8-27B-mixed-G.gguf") == "verified" and ax.mode_status("kv8", "Qwen3.8-27B-mixed-G.gguf", dense=True) == "unverified"
      and ax.mode_status("kv8", "Qwen3.6-35B-A3B.gguf", dense=True) == "unverified", "M1: the gate's name match never marks a dense file verified")
with tempfile.TemporaryDirectory() as t5:
    d38 = os.path.join(t5, "Qwen3.8-27B-mixed-G.gguf"); make_gguf(d38, arch="qwen35")
    r = lp.run_case("linux", ["--ram", "12", "--approx", "safe"], [], d38, t5)
    o = r["stdout"] + r["stderr"]
    cmdl = next((l for l in o.splitlines() if "llama-server" in l and " -m " in l), "")
    check("--approx safe is NOT applied: this model is dense" in o and "-ctk" not in cmdl and "[verified]" not in o and "--approx safe" in o, "M1: launcher: --approx on a dense file prints it is not applied, no q8_0 KV, no [verified]")
    r = lp.run_case("linux", ["--ram", "12", "--approx", "careful"], [], d38, t5)
    o = r["stdout"] + r["stderr"]
    check("NOT applied" in o and "--fast" not in next((l for l in o.splitlines() if "llama-server" in l and " -m " in l), ""), "M1: careful on dense: not applied, no --fast")
# m-a: the whole printed line
a_, w_ = mc.sampling_decide({"arch": "qwen35", "name": "Qwen3.8-27B"}, "Qwen3.8-27B-Q4_K_M.gguf", ["--reasoning", "on"], False)
check(w_.startswith("moe-cache: sampling from the Qwen-family dense (Qwen3.6-27B) model card (thinking): ") and "; this is the card of another model in this family, so this file's own card may differ" in w_
      and "model card, a card" not in w_ and "card, a card of another" not in w_, f"m-a: the family note is its own clause after the card text ({w_[:110]})")
# m-b / m-g / m-h
check("total GPU memory" in w(10e9, 64e9, 24e9, kv=1e9)[1] and "free GPU memory" in w(10e9, 64e9, 24e9, kv=1e9, vram_free=True)[1] and w(10e9, 64e9, 24e9, kv=1e9)[1].startswith("estimate"),
      "m-b/m-h: the GPU fit is labelled an estimate and says total or free GPU memory honestly")
check(w(10e9, 8e9, 10.5e9, kv=0.4e9)[0] != "gpu" and w(10e9, 8e9, 11.4e9, kv=0.4e9)[0] == "gpu", "m-h: the margin includes the compute-buffer allowance (0.8 GiB)")
check("no free GPU memory right now" in w(10e9, 8e9, 0, vram_free=True)[1] and "no GPU memory found" in w(10e9, 8e9, None, vram_free=True)[1] and "no free GPU memory right now" not in w(10e9, 8e9, 0)[1],
      "m-g: 0 free is 'no free GPU memory right now', None is 'no GPU memory found'")
# m-c / m-d / m-e
with tempfile.TemporaryDirectory() as t6:
    f6 = os.path.join(t6, "models"); os.makedirs(f6)
    sz = int(pk.MODELS["qwen3.6-35b"]["size"])
    one = os.path.join(f6, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(one, arch="qwen35moe", moe=True); sparsefile.truncate_path(one, sz)
    two = os.path.join(f6, "copy"); os.makedirs(two); two = os.path.join(two, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(two, arch="qwen35moe", moe=True); sparsefile.truncate_path(two, sz)
    hui = os.path.join(f6, "Huihui-Qwen3.6-35B-A3B-abliterated-Q4_K_M.gguf"); make_gguf(hui, arch="qwen35moe", moe=True, extra_kv=[("general.finetune", 8, string("abliterated"))]); sparsefile.truncate_path(hui, sz)
    f6l = pk.find_local([f6], ollama_stores=[])
    check(f6l.get("qwen3.6-35b") == os.path.abspath(one) or f6l.get("qwen3.6-35b") == os.path.abspath(two), "m-d: the same-size file that SAYS finetune is not the catalogue row")
    rows = {e["name"] + "@" + os.path.basename(os.path.dirname(e["path"])): e for e in pk.other_local([f6], f6l.values())}
    hn = [e for e in rows.values() if "Huihui" in e["name"]][0]["note"]
    cn = [e for e in rows.values() if e["name"].startswith("Qwen3.6")][0]["note"]
    check("finetune" in hn and "abliterat" in hn and "second copy" in cn and "different build" not in cn, f"m-c/m-d: finetune by name/header labelled; a same-size duplicate is a second copy ({cn[:50]})")
    sk = pk.catalogue_skips([f6])
    check(any("finetune" in x[4] for x in sk) and not any("copy" in x[0] for x in sk), "m-e: catalogue_skips names the skipped finetune and why")
    # MJ1: an exact-size file wins over a word in its NAME; only its header can still reject it; merged shards are the same model; whole words only
    with tempfile.TemporaryDirectory() as t7:
        mg = os.path.join(t7, "Qwen3.6-35B-A3B-UD-Q4_K_M-merged.gguf"); make_gguf(mg, arch="qwen35moe", moe=True); sparsefile.truncate_path(mg, sz)
        check(pk.find_local([t7], ollama_stores=[]).get("qwen3.6-35b") == os.path.abspath(mg), "MJ1: an exact-size llama-gguf-split --merge output (-merged.gguf) is taken as the catalogue file")
        nm = os.path.join(t7, "Qwen3.6-35B-A3B-UD-Q4_K_M-abliterated.gguf"); os.rename(mg, nm)
        check(pk.find_local([t7], ollama_stores=[]).get("qwen3.6-35b") == os.path.abspath(nm), "MJ1: exact catalogue size wins over a finetune word in the file name (documented: only the header can reject it then)")
        sparsefile.truncate_path(nm, int(sz * 0.93))
        check("qwen3.6-35b" not in pk.find_local([t7], ollama_stores=[]) and pk.catalogue_skips([t7]) and "finetune" in pk.catalogue_skips([t7])[0][4], "MJ1: a name word at a size that is within 10 % but not exact still rejects it")
    for nm_, want in (("Flora-Q4_K_M.gguf", None), ("endpoint-model.gguf", None), ("Emergent-7B.gguf", None), ("Model-DPO-Q4.gguf", "dpo"), ("x_abliterated_y.gguf", "abliterated"), ("m-lora-q4.gguf", "lora"), ("Qwen3.6-merged.gguf", None)):
        check(pk.FINETUNE_WORDS.search(nm_) is None if want is None else (pk.FINETUNE_WORDS.search(nm_) and pk.FINETUNE_WORDS.search(nm_).group(0).lower() == want), f"MJ1: finetune word match on {nm_}: {want}")
    # m4: draft heads and non-model files are not reported as skipped catalogue files
    with tempfile.TemporaryDirectory() as t8:
        dr = os.path.join(t8, "mtp-Qwen3.6-35B-A3B-Q4_K_M.gguf"); open(dr, "wb").write(b"GGUF"); sparsefile.truncate_path(dr, 1000)
        im = os.path.join(t8, "Qwen3.6-35B-A3B-imatrix-Q4_K_M.gguf"); make_gguf(im, arch="llama", extra_kv=[("general.type", 8, string("imatrix"))])
        check(pk.catalogue_skips([t8]) == [], "m4: a draft head and an imatrix file named like a catalogue row are not 'skipped catalogue files'")
    sm = os.path.join(f6, "x"); os.makedirs(sm); small = os.path.join(sm, "Qwen3.6-35B-A3B-Q4_K_M.gguf"); make_gguf(small, arch="qwen35moe", moe=True); sparsefile.truncate_path(small, int(sz * 0.7))
    check(any("not within 10 %" in x[4] for x in pk.catalogue_skips([sm])), "m-e: a size mismatch is reported with the sizes")
    import moe_cache_launch as ml
    check("download_precheck" in open(os.path.join(HERE, "bin", "moe_cache_launch.py")).read() and "already exists" in open(os.path.join(HERE, "bin", "moe_cache_pick.py")).read(),
          "m-e: launch prints why a same-named file was skipped and never downloads over an existing file (source check)")

# ---- critic 69bb214d: m3, m6, m7, m8 ----
with tempfile.TemporaryDirectory() as t9:
    moe9 = os.path.join(t9, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"); lp.make_synthetic_model(moe9)
    r = lp.run_case("linux", ["--ram", "12", "--approx", "safe", "--vram", "15"], [], moe9, t9)
    o = r["stdout"] + r["stderr"]
    check("NOT applied" not in o and "-ctk q8_0" in o and "[verified]" in o, "m7: a MoE model's --approx safe is still applied (q8_0 KV, kv8 [verified]) after the dense refusal")
    d9 = os.path.join(t9, "Qwen3.6-27B-Q4_K_M.gguf"); make_gguf(d9, arch="qwen35")
    o = (lambda r_: r_["stdout"] + r_["stderr"])(lp.run_case("linux", ["--ram", "12", "--approx", "safe"], [], d9, t9))
    check("-- -ctk q8_0 -ctv q8_0 to choose a KV type yourself" in o and "--kv-4bit" not in o.split("NOT applied")[1].split("\n")[0], "m3: the dense refusal points only at -- -ctk q8_0 -ctv q8_0")
import moe_cache_launch as ML
class FakeDeps(ML.Deps):
    def __init__(self): super().__init__(); self.lines = []; self.say = self.lines.append; self.ask_fn = lambda q, d="": d
    def llama(self): return {"path": "/x/llama-server", "source": "test"}
    def machine(self, dirs, lp_): return {"os": "test", "ram_total": 32 * GIB, "ram_cap": 28 * GIB, "gpu": None, "vram": None, "disk_path": "/m", "disk_free": 1e12, "disk_kind": "SSD", "avx2": True, "avx512": False, "llama_build": 12064, "local": {}}
    def find_local(self, dirs): return {}
    def which(self, n): return None
    def recommend(self, spec, use, model=None):
        return {"id": "bolt", "name": "Bolt", "use": use, "size": 40e9, "ctx": 32768, "args": [], "engine": "x", "measured": "m", "untested": True, "key": [], "why": ["w"], "warnings": [], "alternatives": [],
                "memory": {}, "local": None, "fits_disk": FakeDeps.fits, "disk_missing": 0 if FakeDeps.fits else 30e9, "download": {"size": 40e9, "source": "s", "folder": FakeDeps.folder, "steps": ["x"], "command": "x"} if FakeDeps.fits else None}
    fits, folder = True, ""
with tempfile.TemporaryDirectory() as t10:
    FakeDeps.folder = os.path.join(t10, "dl"); md = os.path.join(t10, "models"); os.makedirs(md)
    bf = os.path.join(md, "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"); open(bf, "wb").write(b"GGUF"); sparsefile.truncate_path(bf, int(pk.MODELS["bolt"]["size"] * 0.5))
    for fits_ in (True, False):
        FakeDeps.fits = fits_
        fd = FakeDeps()
        rc = ML.launch(["--model", "bolt", "--models-dir", md, "--yes", "--dry-run"], fd)
        t_ = "\n".join(fd.lines)
        check("Skipped your file" in t_ and "not within 10 %" in t_ and "--model PATH" in t_, f"m-e/m1: launch prints why the file was skipped ({'download offered' if fits_ else 'disk too small, before the return'})")
    FakeDeps.fits = True
    check(ML.needs_hf({"id": "bolt"}) is False, "m8: a row with sha256 + bytes needs no hf")
    os.makedirs(FakeDeps.folder); clashf = os.path.join(FakeDeps.folder, pk.CAT["bolt"]["files"][0]["path"]); os.makedirs(os.path.dirname(clashf), exist_ok=True); open(clashf, "wb").write(b"x")
    fd0 = FakeDeps(); ML.launch(["--model", "bolt", "--models-dir", md, "--yes", "--dry-run"], fd0)
    t_ = "\n".join(fd0.lines)
    check("Not downloading" in t_ and "never replaces or deletes a file of yours" in t_ and "--model PATH" in t_ and "replaces it" not in t_ and open(clashf, "rb").read() == b"x",
          "MA2/hard rule: a wrong-size file at the catalogue path is refused with the way forward and left untouched (no 'replaces it' path)")
    sparsefile.truncate_path(clashf, int(pk.CAT["bolt"]["files"][0]["bytes"]) + 5)
    fd = FakeDeps(); ML.launch(["--model", "bolt", "--models-dir", md, "--yes"], fd)
    check("Not downloading" in "\n".join(fd.lines) and "more: another build" in "\n".join(fd.lines), "m6/MA2: a file that is larger than the catalogue's is refused too, with the byte count")
    # HARD RULE: neither launch nor pick may fetch over / replace a final-name file that is not byte-exact
    import moe_cache_fetch as fx2
    bolt_f = pk.catalogue_files("bolt")[0]
    for size_ in (1, int(bolt_f["bytes"]) + 5, int(bolt_f["bytes"]) - 7):
        sparsefile.truncate_path(clashf, size_)
        calls_ = []
        _fetch = fx2.fetch; fx2.fetch = lambda *a_, **k_: calls_.append(a_) or None
        _rep = os.replace; os.replace = lambda *a_, **k_: calls_.append(("os.replace",) + a_)
        try:
            e1 = pk.fetch_catalogue_files("bolt", FakeDeps.folder, lambda *_: None)
            fdx = FakeDeps(); ML.launch(["--model", "bolt", "--models-dir", md, "--yes", "--download"], fdx)
        finally:
            fx2.fetch = _fetch; os.replace = _rep
        check(e1 and "Not downloading" in e1 and not calls_ and os.path.getsize(clashf) == size_, f"hard rule: fetch_catalogue_files and launch refuse a final-name file of {size_:,} bytes; fetch/os.replace never called, file untouched")
    r2 = fx2.fetch("http://127.0.0.1:1/x", clashf, int(bolt_f["bytes"]), bolt_f["sha256"], lambda *_: None)
    check(r2 and os.path.getsize(clashf) == int(bolt_f["bytes"]) - 7, "hard rule: fx.fetch itself returns an error for a final-name file of the wrong size and leaves it alone")
# node: planKey ignores the kind record (no second plan)
if node:
    pk_fn = re.search(r"function planKey\(m\) \{.*?\n", html).group(0)
    js2 = ("const els = {}; const $ = id => els[id] || (els[id] = { value: '', checked: false });\nconst S = { sel: 'm', engine: 'auto', mode: 'default', mtp: null, ctx: 8192, kinds: {} };\n"
           + re.search(r"function tierSent\(\).*?\n", html).group(0) + re.search(r"function settings\(\) \{.*?\n\}\n", html, re.S).group(0) + pk_fn +
           "els.approx = { value: 'safe' }; const k1 = planKey('m'); S.kinds.m = 'dense'; const k2 = planKey('m'); console.log(JSON.stringify([k1 == k2, settings().approx]));\n")
    jf2 = os.path.join(TMP0, "pk.js"); open(jf2, "w").write(js2)
    o2 = subprocess.run([node, jf2], capture_output=True, text=True, timeout=30)
    try:
        g2 = json.loads(o2.stdout.strip().splitlines()[-1])
    except Exception:
        g2 = [o2.stdout[-200:], o2.stderr[-300:]]
    check(g2 == [True, "safe"], f"m7/m-f: recording the plan kind does not change planKey (no second plan) and the tier is still sent ({g2})")

# ---- critic 33aa0bff: MA1, mi1-mi8, pe1, pe2 (the critic's m8.py scenarios A / B / C as tests) ----
qf = pk.CAT["qwen4-35b"]["files"]
def mkf(root, fe, frac=1.0, part=False):
    pth = os.path.join(root, *fe["path"].split("/")) + (".part" if part else ""); os.makedirs(os.path.dirname(pth), exist_ok=True)
    with open(pth, "wb") as f_:
        f_.truncate(int(fe["bytes"] * frac))
    return pth
with tempfile.TemporaryDirectory() as tA:
    mkf(tA, qf[0])                                                  # A: shard 1 present, shard 2 missing
    spec = {"ram_cap": 64e9, "vram": 16 * GIB, "disk_free": 25e9, "local": pk.find_local([tA], []), "disk_kind": "SSD", "partial": pk.find_partial([tA])}
    check(spec["partial"] == {"qwen4-35b": tA} and pk.remaining_bytes("qwen4-35b", tA) == qf[1]["bytes"], "MA1: find_partial and remaining_bytes: only shard 2 is still to fetch")
    r = pk.recommend(spec, "chat", "qwen4-35b")
    check(r["fits_disk"] and r["download"] and r["download"]["folder"] == tA and abs(r["download"]["remaining"] - qf[1]["bytes"]) < 1, f"MA1: Qwen4 1 of 2 shards present, 25 GB free: fits, the download continues in the partial folder ({r['fits_disk']})")
    r0 = pk.recommend(dict(spec, partial={}), "chat", "qwen4-35b")
    check(not r0["fits_disk"], "MA1: without the partial set the whole 35 GB is needed (25 GB free is too little)")
    fdp = FakeDeps if "FakeDeps" in globals() else None
    class PDeps(ML.Deps):
        def __init__(self): super().__init__(); self.lines = []; self.say = self.lines.append; self.ask_fn = lambda q, d="": d
        def llama(self): return {"path": "/x/llama-server", "source": "test"}
        def machine(self, dirs, lp_): return dict(spec, os="test", ram_total=64 * GIB, gpu="g", disk_path=tA, avx2=True, avx512=False, llama_build=12064)
        def find_local(self, dirs): return {}
        def which(self, n): return None
        def recommend(self, sp, use, model=None): return pk.recommend(sp, use, model)
    pd = PDeps(); rc = ML.launch(["--model", "qwen4-35b", "--models-dir", tA, "--yes", "--dry-run"], pd); tt = "\n".join(pd.lines)
    check("Skipped your file" in tt and "incomplete: 1 of 2 shards present" in tt and "Not downloading" not in tt and "too little room" not in tt and "fetches these files itself" in tt and "no `hf` tool needed" in tt and "still to fetch" in tt,
          "MA1/mi3: launch on a partial set: skip line, no disk refusal, no clash refusal, says it fetches the files itself (no hf)")
    check(pk.file_state(os.path.join(tA, *qf[0]["path"].split("/")), pk.MODELS["qwen4-35b"])[0] == "incomplete", "mi8: file_state is incomplete for 1 of 2 shards")
with tempfile.TemporaryDirectory() as tB:
    mkf(tB, qf[1])                                                  # B: shard 2 present, shard 1 missing (mi1)
    sk = pk.catalogue_skips([tB])
    check(len(sk) == 1 and sk[0][4].startswith("incomplete: 1 of 2") and pk.find_partial([tB]) == {"qwen4-35b": tB} and pk.find_local([tB], []) == {}, f"mi1: shard 2 only is reported as incomplete and found as a partial set ({sk and sk[0][4]})")
with tempfile.TemporaryDirectory() as tC:
    mkf(tC, qf[0]); mkf(tC, qf[1], 0.95)                            # C: both shards present, shard 2 cut short (mi5)
    st = pk.file_state(os.path.join(tC, *qf[0]["path"].split("/")), pk.MODELS["qwen4-35b"])
    check(st[0] == "ok" and pk.find_local([tC], []) != {}, f"MA1: all shards present, total within tolerance: 'ok, not exact' and found ({st[:2]})")
    mkf(tC, qf[1], 0.5)
    st5 = pk.file_state(os.path.join(tC, *qf[0]["path"].split("/")), pk.MODELS["qwen4-35b"])
    check(st5[0] == "incomplete" and pk.find_local([tC], []) == {}, f"mi5/MA1: a shard set whose total is far off (a shard half there) is incomplete ({st5[1][:70]})")
    mkf(tC, qf[1])
    check(pk.file_state(os.path.join(tC, *qf[0]["path"].split("/")), pk.MODELS["qwen4-35b"])[0] == "exact" and "qwen4-35b" in pk.find_local([tC], []), "mi6: every shard at its catalogue bytes is exact")
with tempfile.TemporaryDirectory() as tD:
    q36 = pk.CAT["qwen3.6-35b"]["files"][0]
    one = os.path.join(tD, "x.gguf"); make_gguf(one, arch="qwen35moe", moe=True); sparsefile.truncate_path(one, q36["bytes"] + 20_000_000)      # within 10 % but not the catalogue's bytes
    ren = os.path.join(tD, "Qwen3.6-35B-A3B-UD-Q4_K_M-abliterated.gguf"); os.rename(one, ren)
    check(pk.file_state(ren, pk.MODELS["qwen3.6-35b"])[0] == "ok" and "qwen3.6-35b" not in pk.find_local([tD], []), "mi6: 20 MB off the catalogue bytes is only 'ok', so the finetune name in the file name rejects it")
    sparsefile.truncate_path(ren, q36["bytes"])
    check(pk.file_state(ren, pk.MODELS["qwen3.6-35b"])[0] == "exact" and "qwen3.6-35b" in pk.find_local([tD], []), "mi6: byte-equal to the catalogue file: exact, wins over the name word")
    ro = [e for e in pk.other_local([tD], []) ] 
    sparsefile.truncate_path(ren, q36["bytes"] + 20_000_000)
    note = [e for e in pk.other_local([tD], [])][0]["note"]
    check("its name says 'abliterated'" in note, f"mi7: the note says what was read: the name ({note[:70]})")
    h = os.path.join(tD, "plain.gguf"); make_gguf(h, arch="qwen35moe", moe=True, extra_kv=[("general.finetune", 8, string("abliterated"))]); os.rename(h, os.path.join(tD, "Qwen3.6-35B-A3B-Q4_K_M.gguf"))
    os.remove(ren); sparsefile.truncate_path(os.path.join(tD, "Qwen3.6-35B-A3B-Q4_K_M.gguf"), q36["bytes"])
    note = pk.other_local([tD], [])[0]["note"]
    check("its header says 'abliterated'" in note, f"mi7: the note says header when the header was read ({note[:70]})")
# mi2: a partial set elsewhere is named, the download goes to the model folder from zero, nothing is replaced silently
with tempfile.TemporaryDirectory() as tE:
    far = os.path.join(tE, "elsewhere"); os.makedirs(far)
    flat = os.path.join(far, os.path.basename(qf[0]["path"])); open(flat, "wb").close(); sparsefile.truncate_path(flat, qf[0]["bytes"])        # not at the catalogue path
    dl = os.path.join(tE, "dl")
    class EDeps(PDeps if "PDeps" in globals() else ML.Deps):
        def machine(self, dirs, lp_): return dict(spec, os="test", ram_total=64 * GIB, gpu="g", disk_path=tE, disk_free=200e9, partial={}, avx2=True, avx512=False, llama_build=12064)
        def recommend(self, sp, use, model=None):
            r_ = pk.recommend(sp, use, model); r_["download"] = dict(r_["download"], folder=dl) if r_["download"] else r_["download"]; return r_
    ed = EDeps(); ML.launch(["--model", "qwen4-35b", "--models-dir", far, "--yes", "--dry-run"], ed); te = "\n".join(ed.lines)
    check("Your partial download" in te and "from zero" in te and "leaves those files where they are" in te and os.path.exists(flat), "mi2: a partial set outside the catalogue layout is named; the download goes to the model folder from zero; the user's file stays")
# mi4: the monitor shows a dense run's tier as not applied
src = open(os.path.join(HERE, "bin", "moe_cache_ui.py"), encoding="utf-8").read()
check("not applied: dense model" in src and "approx=applied" in src, "mi4: the monitor plan and the token-mode row show a tier as not applied for a dense model (source check; a live monitor needs a running server)")
# pe1 / pe2
check(all("*" not in st_ for st_ in [pk.download_cmd(k_)["steps"][0] for k_ in pk.MODELS if pk.catalogue_files(k_)]) and pk.download_cmd("qwen4-35b")["steps"][0].count("--include") == 2 and pk.download_cmd("qwen4-35b")["own_fetch"],
      "pe2: every download step lists exactly the catalogue files (no glob) and the row is fetched by moe-cache itself")
check("fetch_catalogue_files(r[\"id\"], d[\"folder\"]" in open(os.path.join(HERE, "bin", "moe_cache_pick.py"), encoding="utf-8").read() and callable(pk.fetch_catalogue_files), "pe1: pick's download path uses the same resumable fetch (the wrong-sha256 case is in picker_test)")

# MA3: catalogue_skips judges a shard set exactly once, whatever order the folder is listed in
import glob as _glob
with tempfile.TemporaryDirectory() as tM:
    mkf(tM, qf[0]); mkf(tM, qf[1], 0.5)                             # both shards, shard 2 half there: one incomplete set
    res_ = {}
    _g = _glob.glob
    for name_, rev_ in (("forward", False), ("reversed", True)):
        _glob.glob = lambda pat, _r=rev_: sorted(_g(pat), reverse=_r)
        try:
            res_[name_] = [(os.path.basename(x[0]), x[1], x[4][:12]) for x in pk.catalogue_skips([tM])]
        finally:
            _glob.glob = _g
    check(res_["forward"] == res_["reversed"] and len(res_["forward"]) == 1, f"MA3: one entry for the set in either listing order ({res_})")
# minors: DeepSeek min_free = remaining + (min_free - total); the disk need counts only what is left
with tempfile.TemporaryDirectory() as tN:
    for k_, m_ in pk.MODELS.items():
        if m_.get("min_free"):
            full = pk.need_free(k_, tN)
            check(abs(full - max(pk.remaining_bytes(k_, tN) + 2e9, m_["min_free"])) < 1, f"minor: need_free of {k_} with nothing on disk = max(remaining + 2 GB, min_free)")
            break
    f0 = pk.catalogue_files("qwen4-35b")[0]; mkf(tN, f0)
    check(pk.need_free("qwen4-35b", tN) < pk.need_free("qwen4-35b", tN + "/none"), "minor: need_free drops by the bytes already present")

# ---- critic 8abf73b5: B1 (GUI download obeys the hard rule), M1, m1-m7 ----
import moe_cache_download as dl
with tempfile.TemporaryDirectory() as tG:
    kg = "qwen3.6-35b"; feg = pk.CAT[kg]["files"][0]; pg = os.path.join(tG, *feg["path"].split("/")); os.makedirs(os.path.dirname(pg), exist_ok=True)
    with open(pg, "wb") as f_:
        f_.write(b"USERS OWN FILE"); f_.truncate(int(feg["bytes"] * 0.85))
    dl.free_disk = lambda f_: 10 ** 13
    D = dl.Downloads(); D.get = lambda j, url, part, have, want: open(part, "ab").truncate(want); D.verify = lambda j: None
    try:
        D.start(kg, tG, [feg["path"]]); err_g = ""
        D.job.thread.join(30)
        err_g = err_g or D.status()["message"]
    except ValueError as e_:
        err_g = str(e_)
    with open(pg, "rb") as f_:
        head_g = f_.read(14)
    check("Not downloading" in err_g and "never replaces or deletes" in err_g and head_g == b"USERS OWN FILE" and not os.path.exists(pg + ".part"),
          f"B1: the GUI download refuses a non-exact final-name file with the reason, and the file is untouched ({err_g[:60]})")
    # a file that appears after start is never replaced by the job's rename (fetch re-checks right before os.replace)
    os.remove(pg)
    D2 = dl.Downloads(); D2.verify = lambda j: None
    def get2(j, url, part, have, want):
        open(part, "ab").truncate(want)
        with open(pg, "wb") as f_:
            f_.write(b"APPEARED")
    D2.get = get2
    D2.start(kg, tG, [feg["path"]]); D2.job.thread.join(30)
    with open(pg, "rb") as f_:
        h2 = f_.read(8)
    check(D2.status()["status"] == "failed" and h2 == b"APPEARED" and os.path.exists(pg + ".part"), "B1: a file that appears while downloading is not replaced; the .part is kept")
    src_dl = open(os.path.join(HERE, "bin", "moe_cache_download.py"), encoding="utf-8").read()
    check("download_conflicts" in src_dl and src_dl.count("os.path.lexists(dest)") >= 2, "B1: Downloads.start and Downloads.fetch check the hard rule (source check)")
# m4: fx.fetch re-checks before the rename
import moe_cache_fetch as fx3
with tempfile.TemporaryDirectory() as tF:
    dest_f = os.path.join(tF, "m.gguf"); part_f = dest_f + ".part"
    with open(part_f, "wb") as f_:
        f_.write(b"x" * 10)
    class _R:
        status = 206; headers = {"Content-Range": "bytes 10-19/20"}
        def __enter__(s): return s
        def __exit__(s, *a): return False
        def read(s, n=-1):
            with open(dest_f, "wb") as f_:
                f_.write(b"APPEARED")
            return b"y" * 10 if not getattr(s, "done", False) and not setattr(s, "done", True) else b""
    _uo = fx3.urllib.request.urlopen; fx3.urllib.request.urlopen = lambda *a, **k: _R()
    try:
        e_f = fx3.fetch("http://x/m", dest_f, 20, None, lambda *_: None)
    finally:
        fx3.urllib.request.urlopen = _uo
    check(e_f and "appeared while downloading" in e_f and open(dest_f, "rb").read() == b"APPEARED" and os.path.exists(part_f), f"m4: fx.fetch never renames over a file that appeared meanwhile ({(e_f or '')[:50]})")
# M1: the not-byte-equal note reaches the recommendation, launch's candidate lines and the models rows
with tempfile.TemporaryDirectory() as tH:
    mkf(tH, qf[0]); mkf(tH, qf[1], 0.97)
    sp_ = dict(spec, local=pk.find_local([tH], []), partial={}, partial_free={}, download_free=1e13, download_path=tH)
    rc_ = pk.recommend(sp_, "agents", "qwen4-35b")
    check(rc_["local_note"] and "not byte-equal" in rc_["local_note"] and any("not byte-equal" in w for w in rc_["warnings"]), f"M1: pick/page get the not-byte-equal note as a warning ({rc_['local_note'][:50]})")
    check("not byte-equal" in "\n".join(ML.candidate_lines(1, rc_, True)), "M1: launch prints the note in the candidate lines")
    import moe_cache_models as mm
    check(any(r_["note"] and "not byte-equal" in r_["note"] for r_ in mm.rows(sp_, "agents", 65536, True)), "M1: the models rows carry the note")
# m3: the disk warning names the folder it measured and counts the 2 GB margin, once
sp3 = dict(spec, local={}, partial={}, partial_free={}, download_free=5e9, download_path="/some/dl/folder")
r3 = pk.recommend(sp3, "agents", "qwen3.6-35b")
w3 = [w for w in r3["warnings"] if "free at" in w or "disk missing" in w]
check(w3 and all("/some/dl/folder" in w for w in w3) and len(set(w3)) == len(w3) and any("2 GB margin" in w for w in w3 + r3["why"]) or "/some/dl/folder" in r3["why"][0], f"m3: the disk warning names the folder measured and the margin, printed once ({w3[:2]})")
# m5 wording; m7 hf guard; pre-existing: no --model PATH advice for a partial set that is continued
src_l = open(os.path.join(HERE, "bin", "moe_cache_launch.py"), encoding="utf-8").read(); src_p = open(os.path.join(HERE, "bin", "moe_cache_pick.py"), encoding="utf-8").read()
check("Delete the file" not in src_l + src_p and "Move the file(s) away" in src_p, "m5: no 'Delete the file(s)' advice; a pre-existing file is not called 'the downloaded file'")
check(src_l.count("download_conflicts") >= 1 and "conf_ = download_conflicts" in src_p, "m7: the hf branches use the same conflict guard (source check)")
with tempfile.TemporaryDirectory() as tI:
    mkf(tI, qf[0]); mkf(tI, qf[1], part=True)
    nl, rf = pk.download_precheck("qwen4-35b", tI, [tI])
    check(not any("--model PATH" in x for x in nl), f"pre-existing: no '--model PATH' advice for a partial set that is being continued ({nl})")
# m6: a set find_local already takes is not reported as partial
with tempfile.TemporaryDirectory() as tJ:
    mkf(tJ, qf[0]); mkf(tJ, qf[1], 0.97)
    check(pk.find_local([tJ], []) != {} and pk.find_partial([tJ]) == {}, "m6: find_partial leaves out a set that find_local already takes")

# batch: M1 gaps (server start / launch --model PATH / the page's plan) and m1 / m2 tests
with tempfile.TemporaryDirectory() as tK:
    mkf(tK, qf[0]); mkf(tK, qf[1], 0.97)
    mp = os.path.join(tK, *qf[0]["path"].split("/"))
    ns = types.SimpleNamespace(exact=False, fast=0, mtp=False, long_prompt=False, approx="", approx_off=None, approx_unverified=None, stock=False)
    buf_ = []; _say = mc.say; mc.say = lambda m_, *a_, **k_: buf_.append(m_)
    try:
        try:
            mc.approx_stage(ns, mp)
        except BaseException:
            pass
    finally:
        mc.say = _say
    check(any("not byte-equal" in x for x in buf_), f"M1: the server start (also launch --model PATH and the page's --plan-json) says the not-byte-equal note ({buf_[:1]})")
    buf_.clear(); mkf(tK, qf[1]); mc.say = lambda m_, *a_, **k_: buf_.append(m_)
    try:
        try:
            mc.approx_stage(ns, mp)
        except BaseException:
            pass
    finally:
        mc.say = _say
    check(not any("not byte-equal" in x for x in buf_), "M1: a byte-exact file prints no note")
# m1: Deps.verify skips the files our own fetch checked, whatever the folder form
with tempfile.TemporaryDirectory() as tL:
    rec_ = {"id": "qwen4-35b", "download": {"folder": tL}}
    for fe in qf:
        mkf(tL, fe)
    dv = ML.Deps(); dv.fetched = [fe["path"] for fe in qf]
    hashed = []
    _sf = ML.sha256_file; ML.sha256_file = lambda *a_, **k_: hashed.append(a_) or "x"
    try:
        res_v = dv.verify(rec_, lambda *_: None)
    finally:
        ML.sha256_file = _sf
    check(res_v is None and not hashed, "m1: launch verify hashes nothing for files our own fetch already sha256-checked")
    dv2 = ML.Deps(); dv2.fetched = []
    ML.sha256_file = lambda *a_, **k_: hashed.append(a_) or "x"
    try:
        dv2.verify(rec_, lambda *_: None)
    finally:
        ML.sha256_file = _sf
    check(len(hashed) == len(qf), "m1: files that were already there are hashed")
# m2: the launch question shows what is still to fetch
with tempfile.TemporaryDirectory() as tQ:
    mkf(tQ, qf[0])
    asked = []
    class QDeps(ML.Deps):
        def __init__(self): super().__init__(); self.lines = []; self.say = self.lines.append; self.prompts = []
        def ask(self, q, d=""): self.prompts.append(q); return "n"
        def llama(self): return {"path": "/x/llama-server", "source": "test"}
        def machine(self, dirs, lp_): return dict(spec, os="test", ram_total=64 * GIB, gpu="g", disk_path=tQ, disk_free=200e9, partial={"qwen4-35b": tQ}, partial_free={"qwen4-35b": 200e9}, download_free=200e9, avx2=True, avx512=False, llama_build=12064)
        def find_local(self, dirs): return {}
        def which(self, n): return None
        def recommend(self, sp, use, model=None): return pk.recommend(sp, use, model)
    qd = QDeps()
    try:
        ML.launch(["--model", "qwen4-35b", "--models-dir", tQ], qd)
    except BaseException:
        pass
    check(any("still to fetch" in x and "now? [y/N]" in x for x in qd.prompts), f"m2: the download question shows the GB still to fetch ({qd.prompts[-1:]})")

# ---- batch critic 7e05131e: MA1-MA3, m1-m8 ----
q36 = pk.CAT["qwen3.6-35b"]["files"][0]
def single(root, delta=0, name=None):
    pth = os.path.join(root, name or os.path.basename(q36["path"])); open(pth, "wb").write(b"GGUF"); sparsefile.truncate_path(pth, int(q36["bytes"]) + delta); return pth
for lab_, dl_ in (("-1 byte", -1), ("+5 %", int(q36["bytes"] * 0.05)), ("-5 %", -int(q36["bytes"] * 0.05))):
    with tempfile.TemporaryDirectory() as tS:
        p_ = single(tS, dl_); st_ = pk.file_state(p_, pk.MODELS["qwen3.6-35b"], "qwen3.6-35b")
        check(st_[0] == "ok" and "not byte-equal" in st_[1] and pk.local_note("qwen3.6-35b", p_) == st_[1], f"MA1: a single file {lab_} from the catalogue is 'ok' with the not-byte-equal note ({st_[1][:60]})")
with tempfile.TemporaryDirectory() as tS:
    check(pk.file_state(single(tS), pk.MODELS["qwen3.6-35b"], "qwen3.6-35b") == ("exact", ""), "MA1: the byte-exact single file has no note")
with tempfile.TemporaryDirectory() as tS:        # a renamed shard set, one shard a little short
    for i_, fe in enumerate(qf, 1):
        pth = os.path.join(tS, f"Qwen4-35B-A3B-renamed-0000{i_}-of-0000{len(qf)}.gguf"); open(pth, "wb").write(b"GGUF"); sparsefile.truncate_path(pth, int(fe["bytes"] * (0.97 if i_ == 2 else 1)))
    st_ = pk.file_state(os.path.join(tS, f"Qwen4-35B-A3B-renamed-00001-of-0000{len(qf)}.gguf"), pk.MODELS["qwen4-35b"], "qwen4-35b")
    check(st_[0] == "ok" and "not byte-equal" in st_[1], f"MA1: a renamed shard set within tolerance but not byte-equal gets the note ({st_})")
with tempfile.TemporaryDirectory() as tS:        # reaches pick, launch and the models list through one function
    p_ = single(tS, -1)
    sp_ = dict(spec, local=pk.find_local([tS], []), partial={}, partial_free={}, download_free=1e13, download_path=tS)
    r_ = pk.recommend(sp_, "agents", "qwen3.6-35b")
    check("not byte-equal" in r_["local_note"] and "not byte-equal" in "\n".join(ML.candidate_lines(1, r_, True)) and any(x["note"] for x in mm.rows(sp_, "agents", 65536, True) if x["id"] == "qwen3.6-35b"), "MA1: pick, launch and the models list all carry the note for a -1 byte single file")
# MA2: README line 33 holds the v0.3.10 sentence word for word; links say what they point at
rd = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
old33 = subprocess.run(["git", "-C", HERE, "show", "8bb961f2:README.md"], capture_output=True, text=True).stdout.split("\n")
sent = next((l for l in old33 if l.startswith("**What's new in v0.3.10.**")), None)
wn = open(os.path.join(HERE, "docs", "releases", "whats-new-history.md"), encoding="utf-8").read()    # DOCS-1546: the release paragraphs moved out of the README
check(sent is None or sent.replace("](docs/", "](../").replace("](CHANGELOG.md)", "](../../CHANGELOG.md)") in wn, "MA2: whats-new-history.md keeps the v0.3.10 sentence word for word")
check("[release notes v0.3.10.3](docs/releases/RELEASE_NOTES_v0.3.10.3.md), [v0.3.10.2](docs/releases/RELEASE_NOTES_v0.3.10.2.md), [v0.3.10.1](docs/releases/RELEASE_NOTES_v0.3.10.1.md), [v0.3.10](docs/releases/RELEASE_NOTES_v0.3.10.md)" in rd and len(rd.split("\n")) < 130, "MA2: the release-notes links say the file they point at; README under 130 lines")
# MA3: PLUGIN-1383 b has an off switch, a start line, documented, and honest text
src_b = open(os.path.join(HERE, "src", "mc_backend.inl"), encoding="utf-8").read(); src_x = open(os.path.join(HERE, "src", "mc_exec.inl"), encoding="utf-8").read()
cfg = open(os.path.join(HERE, "docs", "reference", "configuration.md"), encoding="utf-8").read(); cl = open(os.path.join(HERE, "CHANGELOG.md"), encoding="utf-8").read()
rn = open(os.path.join(HERE, "docs", "releases", "RELEASE_NOTES_v0.3.10.1.md"), encoding="utf-8").read()
check("s.gpu_giveback && mcgiveback::drop_held(" in src_b and "MOE_CACHE_GPU_GIVEBACK" in open(os.path.join(HERE, "src", "mc_state.inl"), encoding="utf-8").read() and "gpu_block_giveback=on" in src_x and "`MOE_CACHE_GPU_GIVEBACK=0`" in cfg, "MA3: give-back has its off switch, a start line and a configuration row")
check("new default, not measured on a PC" in cl and "MOE_CACHE_GPU_GIVEBACK=0" in cl and "not measured on a PC" in rn and "MOE_CACHE_GPU_GIVEBACK=0" in rn, "MA3: CHANGELOG and release notes say it is a new default, not measured, with the off switch")
# m1, m2, m3, m4, m5, m7
i_h = src_p.index("Nothing was started. Run the same command again"); check("hf download" not in src_p[i_h:i_h + 330], "m1: the own-fetch failure hint does not talk about hf")
check("names which sampling keys" in cl and "general.sampling.temp" in cl and "not print their values" in cl, "m2: CHANGELOG says the line names the keys, as the code prints")
check("Known bug in 0.3.10" not in cfg and "Do not use it on Vulkan" not in cfg and "fixed in 0.3.10.1" in cfg, "m3: configuration.md says the GPU_COMPACT split bug is fixed in 0.3.10.1")
check("fix's first build" in cl and "fix's first build" in cfg, "m4: the 1383a laptop check is labelled as the first build")
check('*([fe["path"] for fe in catalogue_files(r["id"])]' in src_p and '*([fe["path"] for fe in pk.catalogue_files(rec["id"])]' in src_l and "*includes(m_)" not in src_p, "m5: the hf branches pass the exact catalogue file list")
html_ = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("a dense model sends no --approx tier" not in html_ and "settings() sends no tier" not in html_, "m7: the stale GUI comments are gone")
# m6: the GUI .bad rename never overwrites
with tempfile.TemporaryDirectory() as tB6:
    kb = "qwen3.6-35b"; fb = pk.CAT[kb]["files"][0]; pb = os.path.join(tB6, *fb["path"].split("/")); os.makedirs(os.path.dirname(pb), exist_ok=True)
    open(pb + ".bad", "wb").write(b"EARLIER BAD")
    with open(pb, "wb") as f_:
        f_.write(b"NEW"); f_.truncate(fb["bytes"])
    dl.free_disk = lambda f_: 10 ** 13
    Dm = dl.Downloads(); Dm.get = lambda j, url, part, have, want: None
    _vd = pk.verify_download; pk.verify_download = lambda k_, folder_, say=None, files=None: ([f"{fb['path']}: sha256 x is not the expected y"], 1)
    try:
        class _J: pass
        jj = dl.Job(kb, pk.CAT[kb], tB6, [fb["path"]]); Dm.verify(jj)
    except Exception:
        pass
    finally:
        pk.verify_download = _vd
    check(open(pb + ".bad", "rb").read() == b"EARLIER BAD" and os.path.exists(pb + ".bad2"), "m6: an existing .bad is never overwritten (the new one is .bad2)")
# m8: GUI and launch agree on an exact-name, within-tolerance, non-exact single file
with tempfile.TemporaryDirectory() as tG8:
    k8 = "qwen3.6-35b"; f8 = pk.CAT[k8]["files"][0]; p8 = os.path.join(tG8, *f8["path"].split("/")); os.makedirs(os.path.dirname(p8), exist_ok=True)
    open(p8, "wb").write(b"GGUF"); sparsefile.truncate_path(p8, f8["bytes"] - 1)
    dl.free_disk = lambda f_: 10 ** 13
    D8 = dl.Downloads()
    try:
        D8.start(k8, tG8, [f8["path"]]); e8 = ""
    except ValueError as e_:
        e8 = str(e_)
    check("uses it as it is" in e8 and "not byte-equal" in e8 and os.path.getsize(p8) == f8["bytes"] - 1 and pk.find_local([tG8], []).get(k8), f"m8: the page's download says the launcher uses a within-tolerance file as it is, with the note ({e8[:70]})")

# n5: --mmproj auto is the launcher's pick (listed); --mmproj FILE, -nkvo and -cmoe are yours (hidden, in any spelling)
_b = ["llama-server", "-m", "M.gguf", "--n-cpu-moe", "40", "--mmproj", "/x/mmproj.gguf", "--no-kv-offload", "-fa", "on"]
check("--mmproj /x/mmproj.gguf" in mc.exact_launcher_flags(_b, ["M.gguf", "--mmproj", "auto"]), "n5: --mmproj auto: the launcher's file is listed")
check(not any(x.startswith("--mmproj") for x in mc.exact_launcher_flags(_b, ["M.gguf", "--mmproj", "/x/mmproj.gguf"])), "n5: --mmproj FILE is yours: not listed")
check(not any(x.startswith("--no-kv-offload") for x in mc.exact_launcher_flags(_b, ["M.gguf", "--", "-nkvo"])), "n5: -nkvo hides --no-kv-offload")
check(any(x.startswith("--n-cpu-moe") for x in mc.exact_launcher_flags(_b, ["M.gguf", "--", "-cmoe"])), "n5: -cmoe does not hide the launcher's --n-cpu-moe (llama.cpp adds both overrides; the flag is still on the command)")
check(not any(x.startswith("--n-cpu-moe") for x in mc.exact_launcher_flags(_b, ["M.gguf", "--", "-ncmoe", "20"])), "n5: -ncmoe is a spelling of --n-cpu-moe")
class _A: exact = True; agent = False
_l = "\n".join(mc.server_default_lines(_A(), _b, False, ["M.gguf", "--", "-fa", "off"]))
check("flash attention" not in _l.split("--exact:")[-1], "n5: the flash-attention clause is not printed when you set -fa yourself")
_l = "\n".join(mc.server_default_lines(_A(), _b, False, ["M.gguf"]))
check("flash attention (-fa on)" in _l.split("--exact:")[-1] and "last digits" not in _l and "environment settings are not in this list" in _l, "n5: the --exact note names its scope and the flash-attention clause only when -fa on is listed")
# n3: the page's file list shows a within-tolerance file as here (not 'to fetch'), and a click on Download does not refuse for it
with tempfile.TemporaryDirectory() as tG9:
    f9 = pk.CAT[k8]["files"][0]; p9 = os.path.join(tG9, *f9["path"].split("/")); os.makedirs(os.path.dirname(p9), exist_ok=True)
    open(p9, "wb").write(b"GGUF"); sparsefile.truncate_path(p9, f9["bytes"] - 1)
    d9 = dl.describe(k8, dl.catalogue()[k8], tG9)
    check(d9["complete"] and d9["files"][0]["complete"] and d9["files"][0]["as_is"] and d9["missing"] == 0, "n3: the page lists a within-tolerance file as here, not as to fetch")
# n3 / critic F2: shard sets. All shards here, one 5 % short: as is, named in the note, nothing fetched. A shard missing: not as is, Download refuses (hard rule)
with tempfile.TemporaryDirectory() as tG11:
    k11 = "qwen4-35b"; fs11 = pk.CAT[k11]["files"]
    if len(fs11) >= 2:
        paths11 = [os.path.join(tG11, *f["path"].split("/")) for f in fs11]; os.makedirs(os.path.dirname(paths11[0]), exist_ok=True)
        for i_, (pp_, f_) in enumerate(zip(paths11, fs11)):
            open(pp_, "wb").write(b"GGUF"); sparsefile.truncate_path(pp_, int(f_["bytes"] * (0.95 if i_ == 0 else 1)))
        dl.free_disk = lambda f_: 10 ** 13
        st11 = dl.state_of(dl.catalogue()[k11], tG11, k11)
        check(st11["files"][0]["as_is"] and not st11["files"][1].get("as_is") and st11["complete"], "n3/F2: a shard 5 % short in a complete set is as is, the exact shard is not marked")
        note11 = pk.local_note(k11, paths11[0])
        check(os.path.basename(paths11[0]) in note11, f"n3/F2: the note names the short shard ({note11[:90]})")
        try:
            dl.Downloads().start(k11, tG11, []); e11 = ""
        except ValueError as e_:
            e11 = str(e_)
        check("every file" in e11 and os.path.basename(paths11[0]) in e11, f"n3/F2: Download names the kept short shard ({e11[:100]})")
        os.unlink(paths11[1])
        st11 = dl.state_of(dl.catalogue()[k11], tG11, k11)
        check(not any(f.get("as_is") for f in st11["files"]), "n3/F2: with a shard missing nothing is marked as is")
        D11 = dl.Downloads(); D11.run = lambda j: None
        try:
            D11.start(k11, tG11, [f["path"] for f in st11["files"] if not f["complete"]]); e11 = ""
        except ValueError as e_:
            e11 = str(e_)
        check(e11 != "" and os.path.getsize(paths11[0]) == int(fs11[0]["bytes"] * 0.95), f"n3/F2: a short shard beside a missing one: Download refuses and keeps the file ({e11[:80]})")
# critic aac85b4d: a set whose total is right but whose shards are 0.85x and 1.31x of their own sizes: neither shard is as is (the per-shard check, not the total)
with tempfile.TemporaryDirectory() as tG12:
    k12 = "qwen4-35b"; fs12 = pk.CAT[k12]["files"]
    if len(fs12) == 2:
        tot12 = int(fs12[0]["bytes"]) + int(fs12[1]["bytes"]); a12 = int(fs12[0]["bytes"] * 0.85); b12 = tot12 - a12
        for pp_, sz_ in zip((os.path.join(tG12, *f["path"].split("/")) for f in fs12), (a12, b12)):
            os.makedirs(os.path.dirname(pp_), exist_ok=True); open(pp_, "wb").write(b"GGUF"); sparsefile.truncate_path(pp_, sz_)
        st12 = dl.state_of(dl.catalogue()[k12], tG12, k12)
        check([f.get("as_is") for f in st12["files"]] == [False, False], f"F2: shards at 0.85x and {b12 / fs12[1]['bytes']:.2f}x with the right total are not as is ({[f.get('as_is') for f in st12['files']]})")
# critic 7abfde22 items 1, 3, 4: the page's per-file note, the conflict filter with a two-file entry, the positive shard path
import copy
_e2 = copy.deepcopy(pk.CAT["qwen3.6-35b"]); _e2["id"] = "fake2"; _e2["files"] = [dict(_e2["files"][0], path="A.gguf", name="A.gguf", bytes=4_000_000_000), dict(_e2["files"][0], path="B.gguf", name="B.gguf", bytes=3_000_000_000)]
_e2["bytes"] = 4_000_000_000      # the set size file_state compares a file with: only the first file is judged as the model file (a fixture for the conflict filter, which is otherwise defensive)
pk.CAT["fake2"] = _e2; pk.MODELS["fake2"] = pk.cat.legacy(_e2)
try:
    with tempfile.TemporaryDirectory() as tG13:
        pa_ = os.path.join(tG13, "A.gguf"); open(pa_, "wb").write(b"GGUF"); sparsefile.truncate_path(pa_, 4_000_000_000 - 1)
        dl.free_disk = lambda f_: 10 ** 13
        d13 = dl.describe("fake2", _e2, tG13)
        fa_ = [f for f in d13["files"] if f["path"] == "A.gguf"][0]
        check(fa_["as_is"] and "not byte-equal" in fa_["note"] and not [f for f in d13["files"] if f["path"] == "B.gguf"][0].get("note"), f"item 1: describe() carries the not-byte-equal note on the as-is file only ({fa_.get('note', '')[:60]})")
        check("f.note" in open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read(), "item 1: the page shows the per-file note")
        D13 = dl.Downloads(); D13.run = lambda j: None
        try:
            D13.start("fake2", tG13, ["B.gguf"]); e13 = ""
        except ValueError as e_:
            e13 = str(e_)
        check(e13 == "" and os.path.getsize(pa_) == 4_000_000_000 - 1 and D13.job.files == ["B.gguf"], f"item 3: an as-is file beside a missing file is no conflict: only B is fetched, A is kept ({e13[:80]})")
finally:
    pk.CAT.pop("fake2", None); pk.MODELS.pop("fake2", None)
with tempfile.TemporaryDirectory() as tG14:
    fs14 = pk.CAT["qwen4-35b"]["files"]
    assert len(fs14) == 2, f"qwen4-35b is a 2-shard set in the catalogue ({len(fs14)} files)"
    p0_ = os.path.join(tG14, *fs14[0]["path"].split("/")); os.makedirs(os.path.dirname(p0_), exist_ok=True)
    open(p0_, "wb").write(b"GGUF"); sparsefile.truncate_path(p0_, int(fs14[0]["bytes"]))
    D14 = dl.Downloads(); D14.run = lambda j: None
    try:
        D14.start("qwen4-35b", tG14, [fs14[1]["path"]]); e14 = ""
    except ValueError as e_:
        e14 = str(e_)
    check(e14 == "" and D14.job.files == [fs14[1]["path"]] and D14.job.total == int(fs14[1]["bytes"]), f"item 4: every present shard exact + one missing: only the missing shard is fetched ({e14[:80]})")
# critic ccfb6ac6 item 1: when local_note has nothing to say, the page's note says what happened (unreadable / 0 bytes), not "not byte-equal"
for what_, act_, want_ in (("unreadable", os.unlink, "could not be read"), ("zero bytes", lambda q: sparsefile.truncate_path(q, 0), "0 bytes")):
    with tempfile.TemporaryDirectory() as tG16:
        f16 = pk.CAT["qwen3.6-35b"]["files"][0]; p16 = os.path.join(tG16, *f16["path"].split("/")); os.makedirs(os.path.dirname(p16), exist_ok=True)
        open(p16, "wb").write(b"GGUF"); sparsefile.truncate_path(p16, f16["bytes"] - 1)
        _ln = pk.local_note
        pk.local_note = lambda k_, q_, _a=act_: (_a(q_), "")[1]
        try:
            n16 = [f for f in dl.describe("qwen3.6-35b", pk.CAT["qwen3.6-35b"], tG16)["files"] if f.get("as_is")]
        finally:
            pk.local_note = _ln
        check(n16 and want_ in n16[0]["note"] and "not byte-equal" not in n16[0]["note"], f"ccfb6ac6 1: {what_}: the note says what happened ({n16 and n16[0]['note']})")
# critic 7abfde22 item 5: the no-GPU warning takes the nvidia-smi reason from the spec of the same machine_specs call, not from a module global
class _R6:
    returncode = 18; stdout = ""; stderr = "Failed to initialize NVML: Driver/library version mismatch\n"
_run6 = pk.subprocess.run; pk.subprocess.run = lambda *a, **k: _R6()
try:
    with tempfile.TemporaryDirectory() as tG15:
        sp15 = pk.machine_specs([tG15])
finally:
    pk.subprocess.run = _run6
pk.GPU_PROBLEM[0] = "STALE GLOBAL"; pk.GPU_EXIT[0] = 99
_w15 = " | ".join(pk.recommend(dict(sp15, vram=None), "chat").get("warnings", []))
pk.GPU_PROBLEM[0] = ""; pk.GPU_EXIT[0] = 0
check("version mismatch" in sp15.get("gpu_problem", "") and "Driver/library version mismatch" in _w15 and "STALE" not in _w15, f"item 5: the warning's nvidia-smi reason comes from the spec ({sp15.get('gpu_problem')!r})")
# critic 7abfde22 item 6: --mmproj=auto is the launcher's own option like --mmproj auto
_bm = ["llama-server", "-m", "M.gguf", "--mmproj", "/x/mmproj.gguf"]
check("--mmproj /x/mmproj.gguf" in mc.exact_launcher_flags(_bm, ["M.gguf", "--mmproj=auto"]) and not any(x.startswith("--mmproj") for x in mc.exact_launcher_flags(_bm, ["M.gguf", "--mmproj=/x/mmproj.gguf"])), "item 6: --mmproj=auto is listed, --mmproj=FILE is yours")
# n2: '1 byte', and the joined sentence of the download refusal
check(pk.nbytes(1) == "1 byte" and pk.nbytes(2) == "2 bytes" and pk.nbytes(1500) == "1,500 bytes", "n2: nbytes is singular for 1")
check(not re.search(r"(?<![\d,])1 bytes", e8) and "not byte-equal" in e8 and ". Nothing is downloaded" in e8 and ".. " not in e8, f"n2: the refusal sentences are joined cleanly ({e8[-120:]})")
with tempfile.TemporaryDirectory() as tS:
    check("1 byte less" in pk.file_state(single(tS, -1), pk.MODELS["qwen3.6-35b"], "qwen3.6-35b")[1] and not re.search(r"(?<![\d,])1 bytes", pk.file_state(single(tS, -1), pk.MODELS["qwen3.6-35b"], "qwen3.6-35b")[1]), "n2: one byte off says '1 byte less'")
# n1: renamed shards with the same total but other per-file sizes are not silent
with tempfile.TemporaryDirectory() as tS:
    sizes_ = [int(fe["bytes"]) for fe in qf]
    if len(sizes_) >= 2 and sizes_[0] > 4096:
        sizes_[0] -= 1000; sizes_[1] += 1000
        for i_, sz_ in enumerate(sizes_, 1):
            pth = os.path.join(tS, f"Qwen4-35B-A3B-renamed-0000{i_}-of-0000{len(qf)}.gguf"); open(pth, "wb").write(b"GGUF"); sparsefile.truncate_path(pth, sz_)
        st_ = pk.file_state(os.path.join(tS, f"Qwen4-35B-A3B-renamed-00001-of-0000{len(qf)}.gguf"), pk.MODELS["qwen4-35b"], "qwen4-35b")
        check(st_[0] == "ok" and "not byte-equal" in st_[1], f"n1: renamed shards, equal total, other per-file sizes get a note ({st_})")

if fails:
    print(f"\n{len(fails)} FAILED")
    sys.exit(1)
print("\nall public-fix checks passed")

# CACHE-1199: --hybrid on a CUDA llama-server of build b12207 is refused with a clear message; nothing else is claimed
import importlib.util as _iu
_sp = _iu.spec_from_file_location("mc_hyb", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "moe_cache.py"))
_mc = _iu.module_from_spec(_sp); _sp.loader.exec_module(_mc)
_cuda = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7000 MiB free)\n"
_vk = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n"
_ref = _mc.hybrid_cuda_refusal(True, _cuda, 12207)
assert _ref and "b12207" in _ref and "illegal memory access" in _ref, _ref
assert _mc.hybrid_cuda_refusal(False, _cuda, 12207) is None, "no --hybrid: no refusal"
assert _mc.hybrid_cuda_refusal(True, _cuda, 12969) is None, "another build: not refused (not claimed to fail)"
assert _mc.hybrid_cuda_refusal(True, _vk, 12207) is None, "not CUDA: not refused"
assert _mc.hybrid_cuda_refusal(True, None, 12207) is None and _mc.hybrid_cuda_refusal(True, _cuda, None) is None, "unknown listing or build: not refused"
print("  ok   CACHE-1199: --hybrid on a CUDA b12207 llama-server is refused with the reason; other builds, backends and unknown values are not")

# TEST-1439: pick_free_port (learn / run_check defaults) and AuditJob.free_port give way to a free port; a busy range is not an error any more
import socket as _sock
_hold = _sock.socket(); _hold.bind(("127.0.0.1", 0)); _hold.listen(1); _busy = _hold.getsockname()[1]
_got = _mc.pick_free_port(_busy)
assert _got != _busy and not _mc.port_busy(_got), ("a busy preferred port gives a free one", _busy, _got)
_k = _sock.socket(); _k.bind(("127.0.0.1", 0)); _free = _k.getsockname()[1]; _k.close()
assert _mc.pick_free_port(_free) == _free, "a free preferred port is kept"
_hold.close()
import inspect as _insp
assert "default=None" in _insp.getsource(_mc._subcmds_mod().learn).split('"--port"')[1].split(")")[0] + ")", "learn --port no longer pins 8097"
_sys_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _sys_path not in sys.path: sys.path.insert(0, _sys_path)
import moe_cache_ui as _ui
_orig_busy = _ui.mc.port_busy
try:
    _ui.mc.port_busy = lambda p: 8190 <= p <= 8199 or p == 8090          # the whole range and near + 10 busy
    _fp = _ui.AuditJob().free_port(8080)
    assert not (8190 <= _fp <= 8199) and _fp != 8090, ("a fully busy 8190-8199 gives another port, not an error", _fp)
    _ui.mc.port_busy = lambda p: p in (8190, 8191)
    assert _ui.AuditJob().free_port(8080) == 8192, "the first free port of the range"
finally:
    _ui.mc.port_busy = _orig_busy
print("  ok   TEST-1439: pick_free_port, learn's default port, AuditJob.free_port with a busy range")

# LAUNCHER-1429 #16: put_env_line never replaces an .env it cannot read (it used to count it as empty and drop the user's other lines)
import tempfile as _tf
_d = _tf.mkdtemp(); _f = os.path.join(_d, ".env")
open(_f, "wb").write(b"OTHER_KEY=keep\xff\xfe\n")                    # not UTF-8
try:
    _mc.put_env_line(_f, "MOE_CACHE_API_KEY", "abc"); raise AssertionError("a non-UTF-8 .env must be refused")
except SystemExit as _e:
    assert "nothing was changed" in str(_e)
assert open(_f, "rb").read() == b"OTHER_KEY=keep\xff\xfe\n", "the unreadable .env is untouched"
_g = os.path.join(_d, "new.env"); _mc.put_env_line(_g, "MOE_CACHE_API_KEY", "abc"); assert open(_g).read() == "MOE_CACHE_API_KEY=abc\n", "a missing .env is created"
open(_g, "w").write("A=1\nMOE_CACHE_API_KEY=old\nB=2\n"); _mc.put_env_line(_g, "MOE_CACHE_API_KEY", "new")
assert open(_g).read() == "A=1\nMOE_CACHE_API_KEY=new\nB=2\n", "other lines kept, ours replaced in place"
if os.name != "nt" and os.geteuid() != 0:
    _h = os.path.join(_d, "locked.env"); open(_h, "w").write("K=1\n"); os.chmod(_h, 0)
    try:
        _mc.put_env_line(_h, "MOE_CACHE_API_KEY", "abc"); raise AssertionError("an unreadable .env must be refused")
    except SystemExit:
        pass
    os.chmod(_h, 0o600); assert open(_h).read() == "K=1\n"
print("  ok   LAUNCHER-1429 #16: an unreadable .env is refused and left alone; a missing one is created; other lines are kept")

# LAUNCHER-1429 #15: the printed command line quotes an argument with a space on Linux too; arguments without one are printed as before
_pl = type("P", (), {})()
_pl.machine = type("M", (), {"windows": False})(); _pl.env = [("A", "x y"), ("B", "z")]; _pl.key_env = []
_pl.cmd = ["llama-server", "-m", "/tmp/a b/m.gguf", "-ot", "blk\\.(1|2)\\.=CPU", "--port", "8080"]
_line = _mc.Plan.command_line(_pl) if hasattr(_mc, "Plan") else None
if _line is None:
    _cls = next(c for c in vars(_mc).values() if isinstance(c, type) and "command_line" in vars(c) and "job_limit_note" in vars(c))
    _line = _cls.command_line(_pl)
assert _line == "env A='x y' B=z llama-server -m '/tmp/a b/m.gguf' -ot blk\\.(1|2)\\.=CPU --port 8080", _line
print("  ok   LAUNCHER-1429 #15: a space in a path or value is quoted in the printed line; -ot patterns stay as they were")

# LAUNCHER-1429 #11: MOE_CACHE_MAX_RAM_GB=0 (no cap) is all RAM for the picker, not 0 GB
import moe_cache_pick as _pk
_old = os.environ.get("MOE_CACHE_MAX_RAM_GB")
try:
    os.environ["MOE_CACHE_MAX_RAM_GB"] = "0"
    _sp0 = _pk.machine_specs()
    assert _sp0["ram_cap"] and _sp0["ram_cap"] == _sp0["ram_total"], ("no cap = all RAM", _sp0["ram_cap"], _sp0["ram_total"])
    os.environ["MOE_CACHE_MAX_RAM_GB"] = "8"
    assert abs(_pk.machine_specs()["ram_cap"] - 8e9) < 1, "a number of GB is the cap"
finally:
    if _old is None: os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
    else: os.environ["MOE_CACHE_MAX_RAM_GB"] = _old
print("  ok   LAUNCHER-1429 #11: MOE_CACHE_MAX_RAM_GB=0 gives the picker all RAM; a number of GB is its cap")
