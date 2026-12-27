#!/usr/bin/env python3
"""MM6 + MM7 prototypes through the real launcher on FAKE machines (no model download: sparse GGUF headers).
   python3 tests/dense_share_test.py
MM6 --auto-fit: a dense model gets no -ngl / --n-cpu-moe (llama.cpp's --fit places the layers); a MoE model and a user's own -ngl are untouched.
MM6 --mmproj: auto-finds mmproj*.gguf next to the model, passes it, counts it in RAM and VRAM; a missing one is an error.
MM7 / MULTIMODEL-003 (default on, --no-share-ram off): other llama-servers' RSS shrinks this server's share; --ram stays; nothing running = no line (--share-ram: one line)."""
import copy, os, re, struct, sys, tempfile
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp         # noqa: E402
import moe_cache as mc                # noqa: E402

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
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", n_layers)), ("llama.context_length", 4, struct.pack("<I", 8192)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 16)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 4))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)

def make_dense_unequal(path, mults, d=2048):
    """a dense header whose layers have different FFN sizes (mults[i] x the base FFN width)"""
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, 32000], 1, d * 32000 * 2)
    for l, mu in enumerate(mults):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d * mu], 12, d // 256 * 144 * 4 * d * mu)
    kv = [("general.architecture", 8, string("llama")), ("llama.block_count", 4, struct.pack("<I", len(mults))), ("llama.context_length", 4, struct.pack("<I", 8192)),
          ("llama.embedding_length", 4, struct.pack("<I", d)), ("llama.attention.head_count", 4, struct.pack("<I", 16)), ("llama.attention.head_count_kv", 4, struct.pack("<I", 4))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)

def cmdline(r):
    m = re.search(r"^.*llama-server\S* -m .*$", r["stdout"], re.M)
    return m.group(0) if m else ""

with tempfile.TemporaryDirectory() as tmp:
    moe = os.path.join(tmp, "moe", "synthetic-moe.gguf"); os.makedirs(os.path.dirname(moe)); lp.make_synthetic_model(moe)
    dense = os.path.join(tmp, "dense", "vision-7b-Q4.gguf"); os.makedirs(os.path.dirname(dense)); make_dense(dense)
    proj = os.path.join(tmp, "dense", "mmproj-vision-7b-f16.gguf"); open(proj, "wb").write(b"GGUF"); sparsefile.truncate_path(proj, 600 * 2**20)
    other = {"pids": []}
    mc.other_llama_servers = lambda: other["pids"]
    run = lambda model, opts, extra=(), mach="linux": lp.run_case(mach, ["--ram", "12"] + opts, list(extra), model, tmp)

    base = run(moe, [])
    check(cmdline(base) == cmdline(run(moe, ["--auto-fit"])), "MoE model with --auto-fit: same command line (nothing to fit by layers)")
    check("-ngl" not in cmdline(run(dense, [])) and "--n-cpu-moe" not in cmdline(run(dense, [])), "LAUNCHER-732: dense, no flags: no -ngl 99 (llama.cpp's --fit places the layers; -ngl 99 aborts a file bigger than the GPU)")
    check("-ngl 99" in cmdline(run(dense, ["--no-auto-fit"])), "dense + --no-auto-fit: -ngl 99 as before")
    r = run(dense, ["--auto-fit"])
    check("-ngl" not in cmdline(r) and "--n-cpu-moe" not in cmdline(r) and "--fit" in r["stdout"], "dense + --auto-fit: no -ngl, no --n-cpu-moe, says why")
    check("-ngl 40" in cmdline(run(dense, ["--auto-fit"], ["-ngl", "40"])), "dense + --auto-fit + user -ngl 40: the user's value stands")
    try:                       # LAUNCHER-732: a real dense header has no <arch>.expert_count at all; the planner used to die with TypeError (int(None)) before saying "not a MoE"
        import plan as planmod                       # the real planner (launch_plan_test replaces mc.planner_answer with a fixed answer)
        planmod.plan_info(dense, ctx=8192)
        got = "no error"
    except Exception as e:
        got = type(e).__name__ + ": " + str(e)
    check(got.startswith("PlanError") and "does not look like a MoE" in got, "LAUNCHER-732: planner on a dense header (no expert_count): PlanError 'not a MoE', not TypeError (" + got[:40] + ")")
    import gguf_plan as gp                  # LAUNCHER-732 lever (a): FFN weights in RAM for a dense model bigger than the GPU
    big, small = 64 * GIB, 0.85 * GIB
    TIED = 2048 * 32000 * 2      # LAUNCHER-1067: this header has no output.weight, so its token_embd copy is the GPU output layer and is counted on the GPU
    r_fit = gp.dense_ffn_split(dense, 8192, big)
    r_some = gp.dense_ffn_split(dense, 8192, 1.20 * GIB + TIED, margin_gib=0.0)
    r_none = gp.dense_ffn_split(dense, 8192, small, margin_gib=0.0)
    check(r_fit and r_fit["fits_all"] and r_fit["n_off"] == 0, "dense_ffn_split: model fits the GPU -> nothing moved")
    check(r_some and r_some["n_off"] and r_some["first_layer"] + r_some["n_off"] == r_some["n_layers"], "dense_ffn_split: too big -> the FFN of the LAST layers goes to RAM (%s)" % str(r_some and (r_some["first_layer"], r_some["n_off"])))
    check(r_none is not None and r_none["n_off"] is None, "dense_ffn_split: even every FFN in RAM too big -> n_off None (caller keeps --fit)")
    check(gp.dense_ffn_split(moe, 8192, 4 * GIB) is None, "dense_ffn_split: a MoE model is not its business")
    check(gp.dense_ffn_split(dense, 8192, None) is None, "dense_ffn_split: GPU memory unknown -> None")
    import types                             # LAUNCHER-732: the launcher side of the FFN plan and the dense thread rule, with fixed machine answers
    class GpuMachine:
        def __init__(self, free): self.free = free
        def free_vram_bytes(self): return self.free
    A = types.SimpleNamespace(vram=None, gpu_margin=None, no_ffn_ram=False)
    import contextlib, io as _io
    with contextlib.redirect_stdout(_io.StringIO()):
        ot = mc.dense_ffn_override(A, dense, 8192, False, None, GpuMachine(1.5 * GIB + TIED), [])
        mc.MMPROJ_VRAM_HEADROOM = int(0.02 * GIB)
        ot_mm = mc.dense_ffn_override(A, dense, 8192, False, None, GpuMachine(1.5 * GIB + TIED), [], mm_bytes=int(0.05 * GIB))
        ot_user = mc.dense_ffn_override(A, dense, 8192, False, None, GpuMachine(1.5 * GIB + TIED), ["-ot", "x"])
        ot_off = mc.dense_ffn_override(types.SimpleNamespace(vram=None, gpu_margin=None, no_ffn_ram=True), dense, 8192, False, None, GpuMachine(1.5 * GIB + TIED), [])
        ot_big = mc.dense_ffn_override(A, dense, 8192, False, None, GpuMachine(64 * GIB), [])
    check(bool(ot) and ot.startswith("blk\\.(") and ot.endswith("\\.weight=CPU"), "dense_ffn_override: too big for the GPU -> an -ot text for the last layers")
    check(bool(ot_mm) and len(ot_mm) > len(ot), "dense_ffn_override: a vision projector takes GPU memory -> more FFN layers in RAM")
    check(ot_user is None and ot_off is None and ot_big is None, "dense_ffn_override: your own -ot, --no-ffn-ram, a model that fits -> nothing")
    class PinMachine:
        def has_cpu_atom(self): return False
        def win_core_groups(self): return 1
        def has_cpu_core(self): return True
        def perf_core_mask(self): return "0x555"
        def dense_core_mask(self): return ("0xff", 8)
        def win_cores(self): return None
        def free_vram_bytes(self): return 8 * GIB
    P = lambda dense_, cpu_only=False, extra=(): mc.cpu_pin_stage(types.SimpleNamespace(no_ecores=True, no_pin=False, cpu_only=cpu_only), [], list(extra), True, False, PinMachine(), dense_)
    with contextlib.redirect_stdout(_io.StringIO()):
        pd, pd_cpu, pm, pu = P(True), P(True, cpu_only=True), P(False), P(True, extra=["-t", "3"])
    check(pd == ["-C", "0xff", "--cpu-strict", "1", "-t", "8", "-Cb", "0x555", "--cpu-strict-batch", "1", "-tb", "6"], "dense thread rule: 8 decode threads on 4 cores, 6 single batch threads (%s)" % " ".join(pd))
    check(pd_cpu == ["-C", "0x555", "--cpu-strict", "1"] and pm == pd_cpu, "dense thread rule: --cpu-only and non-dense models keep one thread per performance core")
    check(pu == ["-C", "0x555", "--cpu-strict", "1"], "dense thread rule: your own -t stands")
    # the rule only pays when part of the model runs on the CPU: a dense model that fits the free GPU memory keeps one thread per performance core
    class SmallGpu(PinMachine):
        def free_vram_bytes(self): return 64 * GIB
    class NoGpu(PinMachine):
        def free_vram_bytes(self): return None
    Pm = lambda machine, model_, vram=None: mc.cpu_pin_stage(types.SimpleNamespace(no_ecores=True, no_pin=False, cpu_only=False, vram=vram), [], [], True, False, machine, True, model_)
    with contextlib.redirect_stdout(_io.StringIO()):
        fits, spills, nogpu, vram_flag = Pm(SmallGpu(), dense), Pm(PinMachine(), dense), Pm(NoGpu(), dense), Pm(PinMachine(), dense, vram="64")
    sz = os.path.getsize(dense)
    check(fits == ["-C", "0x555", "--cpu-strict", "1"], "dense thread rule: the model fits the free GPU memory -> nothing runs on the CPU -> one thread per performance core")
    check(nogpu == ["-C", "0x555", "--cpu-strict", "1"] and vram_flag == fits, "dense thread rule: no GPU, or --vram large enough -> the same")
    check(sz + mc.DENSE_FIT_TARGET_MIB * 2**20 <= 8 * GIB and spills == fits, "dense thread rule: a tiny test file on an 8 GiB card also fits (rule unchanged for it)")
    big_dense = os.path.join(tmp, "big-dense.gguf")
    with open(big_dense, "wb") as f:
        sparsefile.truncate(f, 9 * GIB)
    with contextlib.redirect_stdout(_io.StringIO()):
        spill9 = Pm(PinMachine(), big_dense)
    check(spill9[:4] == ["-C", "0xff", "--cpu-strict", "1"], "dense thread rule: a 9 GiB dense file on an 8 GiB card spills to the CPU -> the 8-thread rule")
    class PlanError(Exception):
        pass
    class DenseMachine:
        def mem_cap(self): return None
        def mem_for_server(self, ram): return 12 * GIB
        def planner_answer(self, *a): raise PlanError("no expert tensors (blk.N.ffn_{gate,up,down,gate_up}_exps) found: this does not look like a MoE GGUF")
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        nc, info, err = mc.plan_placement(type("A", (), {"ram": 12, "vram": None})(), dense, 8192, None, DenseMachine())
    check(nc == "999" and info is None and "no expert tensors (dense)" in buf.getvalue() and "planner failed" not in buf.getvalue(),
          "LAUNCHER-732: the planner's 'not a MoE' failure on a dense model prints one honest line (no experts), plan unchanged (999)")
    DenseMachine.planner_answer = lambda self, *a: (_ for _ in ()).throw(PlanError("disk on fire"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mc.plan_placement(type("A", (), {"ram": 12, "vram": None})(), dense, 8192, None, DenseMachine())
    check("planner failed (disk on fire)" in buf.getvalue(), "any other planner failure keeps the old line")

    _real_lp, _seen = mc.launch_plan, []
    mc.launch_plan = lambda *a_, **k_: _seen.append(_real_lp(*a_, **k_)) or _seen[-1]
    try:
        r = run(dense, ["--mmproj", "auto"])
    finally:
        mc.launch_plan = _real_lp
    check(_seen and _seen[-1].mm_bytes == 600 * 2**20, f"LAUNCHER-1324: the plan carries the projector's bytes for the out-of-memory re-plans ({_seen and _seen[-1].mm_bytes})")
    _nomm = []
    mc.launch_plan = lambda *a_, **k_: _nomm.append(_real_lp(*a_, **k_)) or _nomm[-1]
    try:
        run(dense, [])
    finally:
        mc.launch_plan = _real_lp
    check(_nomm and _nomm[-1].mm_bytes == 0, "LAUNCHER-1324: no projector: mm_bytes is 0 on the plan (read directly, never a getattr default)")
    check(f"--mmproj {dense.replace('vision-7b-Q4.gguf', 'mmproj-vision-7b-f16.gguf')}".replace(tmp, "<TMP>") in cmdline(r), "--mmproj auto finds the projector next to the model and passes it")
    check("600" in r["stdout"] or "0.63 GB" in r["stdout"], "its size is reported")
    big = run(dense, ["--mmproj", "auto", "--ram", "12"])
    check(big["rc"] == 0, "runs")
    r2 = lp.run_case("linux", ["--ram", "12", "--mmproj", os.path.join(tmp, "nope.gguf")], [], dense, tmp)
    check(r2["rc"] not in (0, None) and "not found" in r2["stderr"], "a missing projector file is an error, not a silent run")
    r3 = lp.run_case("linux", ["--ram", "12", "--mmproj", "auto"], [], moe, tmp)
    check(r3["rc"] not in (0, None), "--mmproj auto with no projector next to the model: an error that says to pass the file")
    r4 = lp.run_case("linux", ["--ram", "12", "--mmproj", "auto"], ["--mmproj", "nope.gguf"], moe, tmp)
    check(r4["rc"] not in (0, None) and "file not found: nope.gguf" in r4["stderr"] and "no single" not in r4["stderr"], f"--mmproj auto with -- --mmproj nope.gguf: the error names the missing file ({r4['stderr'][-120:]})")
    r5 = lp.run_case("linux", ["--ram", "12", "--mmproj", "auto"], ["--mmproj=auto"], dense, tmp)
    check(r5["rc"] == 0 and "mmproj-vision-7b-f16.gguf" in cmdline(r5), "--mmproj auto with -- --mmproj=auto: the launcher's projector is found and passed")
    _cnt = lambda r_: sum(1 for x in cmdline(r_).split() if x in ("--mmproj", "-mm") or x.startswith(("--mmproj=", "-mm=")))
    check(_cnt(r5) == 1, f"--mmproj auto with -- --mmproj=auto: the command carries exactly one --mmproj ({_cnt(r5)})")
    for ex_ in (["--mmproj", "auto"], ["-mm", "auto"], ["-mm=auto"]):
        r5b = lp.run_case("linux", ["--ram", "12", "--mmproj", "auto"], ex_, dense, tmp)
        check(r5b["rc"] == 0 and _cnt(r5b) == 1 and "mmproj-vision-7b-f16.gguf" in cmdline(r5b), f"-- {' '.join(ex_)}: one --mmproj on the command, the launcher's file ({_cnt(r5b)})")
    for ex_ in (["--mmproj="], ["--mmproj"], ["-mm"]):
        r7 = lp.run_case("linux", ["--ram", "12", "--mmproj", "auto"], ex_, dense, tmp)
        check(r7["rc"] not in (0, None) and "no projector file given" in r7["stderr"], f"-- {' '.join(ex_)}: a clear error ({r7['stderr'][-100:]})")
    # critic 7a70bb23: ONE function for every spelling. Table: launcher {none, auto, FILE} x user tokens; each row = the final projector tokens and the message / error
    fa_, fb_ = os.path.join(tmp, "mmA.gguf"), os.path.join(tmp, "mmB.gguf")
    for q_ in (fa_, fb_): open(q_, "wb").write(b"GGUF")
    found_ = lambda: fa_                                  # what the launcher's finder returns for `auto`
    nofind_ = lambda: None
    def nm(launcher, extra, finder=found_, base=None):
        buf_ = io.StringIO()
        with contextlib.redirect_stdout(buf_):
            rest, f, err = mc.normalize_mmproj(launcher, list(extra), finder, base)
        toks = [t for t in rest if t in ("--mmproj", "-mm") or t.startswith(("--mmproj=", "-mm="))]
        return rest, f, err, toks, buf_.getvalue()
    for launcher in (None, "auto", fb_):
        L = launcher
        base_f = None if L is None else (fa_ if L == "auto" else fb_)
        for sp_ in (["--mmproj", "auto"], ["--mmproj=auto"], ["-mm", "auto"], ["-mm=auto"]):
            rest, f, err, toks, out = nm(L, ["-t", "4"] + sp_)
            check(err is None and f == fa_ and not toks and rest == ["-t", "4"] and (L != fb_ or "ignored" in out), f"table launcher={L and os.path.basename(L)} user {sp_} auto: the finder's file, no user token left, {'one ignored line' if L == fb_ else 'no message'}")
        for sp_ in (["--mmproj", fb_], ["--mmproj=" + fb_], ["-mm", fb_], ["-mm=" + fb_]):
            rest, f, err, toks, out = nm(L, sp_ + ["-t", "4"])
            check(err is None and f == fb_ and not toks and rest == ["-t", "4"] and (L is None or "ignored" in out or L == fb_), f"table launcher={L and os.path.basename(L)} user {sp_} FILE: the user's file wins, tokens removed")
        rest, f, err, toks, out = nm(L, ["--mmproj", "auto", "--mmproj", fb_])
        check(err is None and f == fb_ and not toks and f"--mmproj auto ignored: a later --mmproj wins" in out, f"table launcher={L and os.path.basename(L)} auto then FILE: FILE wins, auto named as ignored")
        rest, f, err, toks, out = nm(L, ["--mmproj", fb_, "-mm=auto"])
        check(err is None and f == fa_ and not toks and "ignored" in out and fb_ in out, f"table launcher={L and os.path.basename(L)} FILE then auto: auto wins, FILE named as ignored")
        for dang_ in (["--mmproj"], ["-mm"], ["--mmproj="], ["-mm="], ["--mmproj", "-t", "4"]):
            rest, f, err, toks, out = nm(L, dang_)
            check(err is not None and "no projector file given" in err and f is None, f"table launcher={L and os.path.basename(L)} dangling/empty {dang_}: an error")
        rest, f, err, toks, out = nm(L, ["-t", "4"])
        check(err is None and f == base_f and rest == ["-t", "4"] and out == "", f"table launcher={L and os.path.basename(L)} no user token: the launcher's value ({f and os.path.basename(f)})")
    rest, f, err, toks, out = nm("auto", ["-mm=auto"], nofind_)
    check(f is None and "no single mmproj" in err, "table: auto with no projector next to the model: the error says so")
    rest, f, err, toks, out = nm(None, ["-mm=/x/nope.gguf"])
    check(f is None and "file not found" in err, "table: a named file that does not exist: file not found")
    check(nm(None, ["--mmproj", fb_, "--mmproj", fa_])[1] == fa_ and nm(None, ["--mmproj", fa_, "--mmproj", fb_])[1] == fb_, "table: two user files, either order: the last one wins")
    check(all(f_ in mc.LLAMA_VALUE_FLAGS for f_ in ("-mm", "--mmproj", "--mmproj-url", "-mmu")) and "--no-mmproj" not in mc.LLAMA_VALUE_FLAGS, "cc3ed9ea N6: the projector flags are value flags in LLAMA_VALUE_FLAGS (so flag_positions never reads their value as a flag), --no-mmproj is not")
    # critic cc3ed9ea F1, N1-N5
    rest, f, err, toks, out = nm("", ["-t", "4"])
    check(f is None and err and "no projector file given" in err, "F1: the launcher's own --mmproj \"\" is an error")
    for L_ in ("auto", fb_, None):
        for oo_ in (["--no-mmproj"], ["--no-mmproj-auto"], ["--mmproj-url", "http://h/x.gguf"], ["-mmu", "http://h/x.gguf"]):
            rest, f, err, toks, out = nm(L_, ["-t", "4"] + oo_)
            check(err is None and f is None and rest == ["-t", "4"] + oo_ and (L_ is None or ("not added" in out and oo_[0] in out)), f"N1: launcher={L_ and os.path.basename(L_)} user {oo_}: the launcher adds no projector{'' if L_ is None else ' and says so'}, the URL is not a projector token")
    rest, f, err, toks, out = nm(None, ["--mmproj-url", fa_])
    check(f is None and err is None and rest == ["--mmproj-url", fa_], "N1: -mmu's value is never taken as a projector file even when it is one")
    for au_ in ("AUTO", "Auto"):
        check(nm(None, ["--mmproj", au_])[1] == fa_ and nm(au_, [])[1] == fa_, f"N2: {au_} means auto (user and launcher)")
    rest, f, err, toks, out = nm(fb_, ["--mmproj", "auto"])
    check(f == fa_ and fb_ in out and fa_ in out and "(auto)" not in out, f"N3: the ignored line names the resolved file ({out.strip()[-120:]})")
    rest, f, err, toks, out = nm(None, ["--mmproj", fb_, "--mmproj", "/x/nope.gguf"])
    check(f is None and err and out == "", "N4: an error comes before any ignored line (none printed)")
    rest, f, err, toks, out = nm(fb_, ["--mmproj", "auto"], nofind_)
    check(f is None and err and out == "", "N4: auto not found + a launcher value: the error, no ignored line")
    _cwd = os.getcwd(); os.chdir(tmp)
    try:
        open("-dash.gguf", "wb").write(b"GGUF")
        rest, f, err, toks, out = nm(None, ["--mmproj", "-dash.gguf", "-t", "4"])
        check(err is None and f == "-dash.gguf" and rest == ["-t", "4"] and "takes the file" in out, f"N5: an existing file whose name starts with - is a value ({f}, {err})")
        rest, f, err, toks, out = nm(None, ["--mmproj", "-nofile.gguf"])
        check(f is None and err and "no projector file given" in err and "'-nofile.gguf' starts with -" in err, f"N5: a -name that is no file says why ({err})")
    finally:
        os.chdir(_cwd)
    # critic 7a749826 F1-F3 and the next-batch N5 line
    rest, f, err, toks, out = nm(None, ["--no-mmproj", "--mmproj", fb_])
    check(err is None and f is None and rest == ["--no-mmproj"] and "dropped" in out, f"7a749826 F1: --no-mmproj --mmproj Y: no projector token left ({rest})")
    rest, f, err, toks, out = nm(None, ["-mm", fb_, "-mmu", "http://h/x"])
    check(err is None and f is None and rest == ["-mmu", "http://h/x"], f"7a749826 F1: -mm Y -mmu U: only -mmu U stays ({rest})")
    rest, f, err, toks, out = nm("auto", ["-mm", fa_, "-mm", fb_, "--no-mmproj-auto"])
    check(err is None and f is None and rest == ["--no-mmproj-auto"] and "not added" in out and out.count("dropped") == 2, f"7a749826 F1: two -mm values + opt-out: both dropped, launcher's not added ({rest})")
    rest, f, err, toks, out = nm(None, ["--no-mmproj"])
    check(err is None and f is None and rest == ["--no-mmproj"] and out == "", "7a749826 F3: --no-mmproj alone, no launcher projector: nothing is printed")
    for au_ in ("AUTO", "Auto"):
        for ex_ in (["--mmproj", au_], ["--mmproj=" + au_], ["-mm", au_], ["-mm=" + au_]):
            fa_shown_ = fa_        # the --exact list cuts a value over 40 characters unless it is an existing path; the quick suite's own temp folder (TOOLS-1440) makes this path longer than that
            check("--mmproj " + fa_shown_ in mc.exact_launcher_flags(["llama-server", "-m", "M.gguf", "--mmproj", fa_], ["M.gguf"] + ex_), f"7a749826 F2: user {ex_} counts as auto in the --exact list")
    rest, f, err, toks, out = nm(None, ["--mmproj", "-dash2.gguf"], base=tmp)
    check(f is None and err and "no projector file given" in err, "N5: a dash name that exists nowhere is still a dangling flag")
    open(os.path.join(tmp, "--jinja"), "wb").write(b"GGUF")
    sub_ = os.path.join(tmp, "elsewhere"); os.makedirs(sub_, exist_ok=True)
    _cwd2 = os.getcwd(); os.chdir(sub_)
    try:
        rest, f, err, toks, out = nm(None, ["--mmproj", "--jinja"], base=tmp)
        check(err is None and f == os.path.join(tmp, "--jinja") and "takes the file" in out and "model's folder" in out, f"N5: a file named --jinja in the model's folder is taken, with a line ({out.strip()[-100:]})")
        rest, f, err, toks, out = nm(None, ["--mmproj", "mmB.gguf"], base=tmp)
        check(err is None and f == os.path.join(tmp, "mmB.gguf") and "found in the model's folder" in out, f"N5: a relative file is looked for in the model's folder too ({out.strip()[-100:]})")
    finally:
        os.chdir(_cwd2)
    # critic 2aae3cd0: whole launches, projector tokens counted on the FINAL command (not the function's return value)
    _pt = lambda r_: [x for x in cmdline(r_).split() if x in ("--mmproj", "-mm") or x.startswith(("--mmproj=", "-mm="))]
    for L_, ex_, want_ in ((["--mmproj", "auto"], ["--no-mmproj", "--mmproj", fa_], 0), ([], ["--no-mmproj", "--mmproj", fa_], 0),
                           ([], ["-mm", fa_, "-mmu", "http://h/x"], 0), ([], ["-mm=" + fa_, "--no-mmproj-auto"], 0), (["--mmproj", "auto"], ["--no-mmproj"], 0),
                           (["--mmproj", "auto"], ["--mmproj-url", "http://h/x"], 0),
                           ([], ["--mmproj", fa_], 1), (["--mmproj", "auto"], ["-mm", fa_, "-mm", fa_], 1), ([], ["-mm=" + fa_, "--mmproj", fa_], 1), (["--mmproj", "auto"], [], 1)):
        rw_ = lp.run_case("linux", ["--ram", "12"] + L_, ex_, dense, tmp)
        check(rw_["rc"] == 0 and len(_pt(rw_)) == want_, f"whole launch {L_} -- {' '.join(ex_)}: {want_} projector token(s) on the final command ({_pt(rw_)})")
    rw_ = lp.run_case("linux", ["--ram", "12"], ["-mmu", "http://h/x"], dense, tmp)
    check("-mmu" in cmdline(rw_) and "http://h/x" in cmdline(rw_), "whole launch: the user's -mmu and its URL stay on the command")
    _c3 = os.getcwd(); os.chdir(tmp)
    try:
        open("-eq.gguf", "wb").write(b"GGUF")
        rest, f, err, toks, out = nm(None, ["--mmproj=-eq.gguf"])
        check(err is None and f == "-eq.gguf" and "takes the file" in out, f"2aae3cd0: --mmproj=-name from the current folder gets the same line ({out.strip()[-90:]})")
    finally:
        os.chdir(_c3)
    rest, f, err, toks, out = nm(None, ["-mm=" + fb_, "-mm=auto"])
    check(f == fa_ and f"-mm={fb_} ignored" in out, f"release: the ignored line prints the user's own spelling ({out.strip()[:90]})")
    rest, f, err, toks, out = nm(None, ["-mm=" + fb_, "--no-mmproj"])
    check(f"-mm={fb_} dropped" in out, "release: the dropped line prints the user's own spelling")
    for ex_ in (["-mm=" + fa_], ["--mmproj", "auto", "--mmproj", fa_]):          # through the whole launcher: one projector token on the real command
        rz = lp.run_case("linux", ["--ram", "12"], ex_, dense, tmp)
        check(rz["rc"] == 0 and sum(1 for x in cmdline(rz).split() if x in ("--mmproj", "-mm") or x.startswith(("--mmproj=", "-mm="))) == 1, f"whole launch -- {' '.join(ex_)}: one --mmproj on the command")
    r6 = lp.run_case("linux", ["--ram", "12", "--mmproj", "auto"], ["--mmproj=auto"], moe, tmp)
    check(r6["rc"] not in (0, None) and "no single mmproj" in r6["stderr"] and "--mmproj auto:" in r6["stderr"], f"--mmproj auto with -- --mmproj=auto and no projector: says no projector was found ({r6['stderr'][-120:]})")
    # RAM floor: a model that just fits stock without the projector no longer fits with it
    sz = os.path.getsize(dense)
    fit = str(round((sz + mc.STOCK_HEADROOM) / 1e9 + 0.05, 2))
    a1 = lp.run_case("linux", ["--ram", fit], [], dense, tmp); a2 = lp.run_case("linux", ["--ram", fit, "--mmproj", "auto"], [], dense, tmp)
    check("running stock" in a1["stdout"] and "running stock" not in a2["stdout"], "the projector's size is added to the RAM floor (stock without it, plugin decision with it)")

    # MM7 / MULTIMODEL-003 (on by default since 2026-12-23; --no-share-ram turns it off)
    nothing = run(moe, ["--share-ram"])
    check("no other llama-server" in nothing["stdout"] and cmdline(nothing) == cmdline(base), "--share-ram, nothing else running: one line, same command line")
    check("other llama-server" not in run(moe, [])["stdout"], "default, nothing else running: no line at all (the goldens are unchanged)")
    other["pids"] = [(111, 10 * 10**9), (222, 6 * 10**9)]
    mc.other_servers_vram = lambda pids: {111: 3 * 10**9}       # pid 222's VRAM cannot be read (another user's process, or no GPU)
    r = lp.run_case("linux", ["--always-plugin"], [], moe, tmp)
    check("other llama-server(s) running: 2" in r["stdout"] and "pid 111: RAM 10.0 GB, VRAM 3.0 GB" in r["stdout"] and "pid 222: RAM 6.0 GB, VRAM not readable" in r["stdout"] and "16.0 GB of their own RAM (not counting mapped model files), left untouched" in r["stdout"]
          and "budget is cut to" in r["stdout"], "default with 16 GB held elsewhere: each one reported (pid, RAM, VRAM) and this budget shrunk")
    m = re.search(r"budget is cut to ([\d.]+) GB", r["stdout"])
    check(bool(m) and float(m.group(1)) <= 28 * GIB / 1e9 - 16 + 0.1, f"the new share ({m.group(1) if m else '?'} GB) fits under the 28 GiB cap next to them")
    r = run(moe, [])
    check("as given" in r["stdout"], "--ram stays as the user gave it")
    off = lp.run_case("linux", ["--always-plugin", "--no-share-ram"], [], moe, tmp)
    check("other llama-server" not in off["stdout"] and "budget is cut" not in off["stdout"], "--no-share-ram while others run: no check, no line")
    other["pids"] = []
    check(cmdline(off) == cmdline(lp.run_case("linux", ["--always-plugin"], [], moe, tmp)), "--no-share-ram with others running = the plan with nobody running (full budget)")
    other["pids"] = [(1, 30 * 10**9)]
    r = lp.run_case("linux", [], [], moe, tmp)
    check("only" in r["stderr"] + r["stdout"] and "left" in r["stderr"] + r["stdout"], "others hold nearly the whole cap: a warning, not a silent tiny size")
    other["pids"] = []

print("FAILED: " + "; ".join(fails) if fails else "all ok")
# LAUNCHER-1324: the layers sent to the CPU are the LAST ones: their real FFN sizes are added up, not the average layer
import gguf_plan as _gp
with tempfile.TemporaryDirectory() as _t2:
    unit = 2048 // 256 * 144 * 4 * 2048          # bytes of one base FFN (mult 1)
    def split(mults, overflow_units):
        pth = os.path.join(_t2, "u%d.gguf" % abs(hash(tuple(mults)))); make_dense_unequal(pth, mults)
        need = _gp.dense_ffn_split(pth, 8192, 10000 * GIB)["need_gib"]
        free_bytes = (need - overflow_units * unit / GIB + _gp.SMI_GAP_GIB) * GIB          # the planner takes the 0.40 GiB gap off again
        return _gp.dense_ffn_split(pth, 8192, free_bytes)
    r1 = split([1] * 7 + [8], 4)       # a big LAST layer (8 units) covers a 4-unit overflow alone; the average layer (1.9 units) said 3
    r2 = split([8] * 7 + [1], 4)       # a small last layer (1 unit) then big ones: the average (7.1 units) said 1 layer, which frees 1 unit: two are needed (1 + 8)
    r3 = split([1] * 8, 4)             # equal layers: unchanged, 4 layers
    check(r1 and r1["n_off"] == 1 and r1["first_layer"] == 7, f"dense_ffn_split: one big last layer covers the overflow ({r1 and r1['n_off']} layers)")
    check(r2 and r2["n_off"] == 2 and r2["first_layer"] == 6, f"dense_ffn_split: a small last layer: two needed, not the average's one ({r2 and r2['n_off']} layers)")
    check(r1 and abs(r1["off_gib"] - 8 * unit / GIB) < 1e-9 and r2 and abs(r2["off_gib"] - 9 * unit / GIB) < 1e-9, "dense_ffn_split: off_gib is the real size of the layers sent to the CPU (8 and 9 units), not n_off x the average")
    check(r3 and r3["n_off"] == 4, "dense_ffn_split: equal layers give the same count as before")
    check(split([1] * 8, 100)["n_off"] is None, "dense_ffn_split: overflow bigger than every FFN together -> None")

sys.exit(1 if fails else 0)
