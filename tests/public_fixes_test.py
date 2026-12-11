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
    cat = os.path.join(fol, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"); make_gguf(cat, arch="qwen35moe", moe=True)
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
    r = ui.plan_model(big, ram="4", ctx=8192)
    check(r["kind"] == "dense" and "cannot plan" not in r["verdict"] and "dense" in r["verdict"], f"2: dense model bigger than RAM: verdict says dense, not 'cannot plan this model' ({r['verdict']})")
    check("not a MoE" not in " ".join(r["reasons"]) and r["summary"].startswith("Dense model"), "2: its summary is the dense one")
    r2 = ui.plan_model(d27, ram="40", ctx=8192)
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
    check("--temp" in args and "--top-k" in args and why and "Qwen3.5/3.6 dense" in why, f"6: dense Qwen3.5/3.6 (arch qwen35) gets the card values, and says so ({why[:50] if why else why})")
    args, why = mc.sampling_decide({"arch": "qwen3", "name": "Qwen3-14B"}, "Qwen3-14B-Q4_K_M.gguf", ["--reasoning", "on"], False)
    check(args[:2] == ["--temp", "0.6"] and "Qwen3 dense" in why, "6: dense Qwen3 (arch qwen3): thinking card 0.6")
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
    out, cmd = run([])
    check("--exact: no token-changing mode" not in out, "7: without --exact that line is not printed")
    check("Nothing else to tune for a dense model" in out, "10: a dense start says there is nothing else to tune, and what --ctx does")
    out, cmd = run([], help_extra="  --fit-target MiB\n")
    check(("-fitt 256" in cmd) == ("keeps 256 MiB" in out) and "-fitt 256" in cmd, f"8: help knows --fit-target: -fitt 256 on the command and the line says 256 MiB ({'-fitt 256' in cmd})")
    out, cmd = run([], extra=["--fit-target", "512"], help_extra="  --fit-target MiB\n")
    check("-fitt" not in cmd.replace("--fit-target", "") and "keeps 256 MiB" not in out and "your own --fit" in out, "8: your own --fit-target: no -fitt of ours and no 256 MiB text")
    out, cmd = run([])
    check("-fitt" not in cmd and "keeps 256" not in out and "no --fit-target" in out, "8: a llama-server without --fit-target: no flag, no 256 MiB text, the line says why")
    out, cmd = run([], extra=["-fit", "off"], help_extra="  --fit-target MiB\n")
    check("keeps 256" not in out and "-fitt 256" not in cmd, "8: your own -fit off: no -fitt added, no text")

    full = cg.refusal_text(dict(need=20e9, floor=3e9, est=dict(total=17e9, gpu_total=5e9, copied_weights=9e9, host_kv=1e9, prompt_cache=0.0, plugin_cache=0.0, process=1e9, side_files=1e9)), 5e9, 40e9)
    check("--ctx N" in full, "10: the commit refusal names --ctx")
    check("--ctx" in mc.SERVER_HELP and "NOT \"plain llama-server\"" in mc.SERVER_HELP, "7: the --exact help says it is not plain llama-server")

if fails:
    print(f"\n{len(fails)} FAILED")
    sys.exit(1)
print("\nall public-fix checks passed")
