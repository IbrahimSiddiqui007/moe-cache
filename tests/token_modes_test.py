#!/usr/bin/env python3
"""LAUNCHER-984: the table of token-changing modes (TOKEN_MODES in bin/moe_cache_approx.py). The default launch enables exactly the rows whose status is "won"; --exact enables none and
gives stock-identical settings; the old --fast / --approx names still work. Fake machine and a synthetic MoE header (as tests/long_prompt_test.py); no model, no GPU.
   python3 tests/token_modes_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp  # noqa: E402
lp.mc.FLOOR_DEFAULT_ON = False          # LAUNCHER-1646: this test checks the rules beneath the never-slower floor; the floor itself: tests/floor_test.py
import moe_cache_approx as ax  # noqa: E402
import gguf_plan  # noqa: E402
mc = lp.mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# --- the table ---
ids = [m["id"] for m in ax.TOKEN_MODES]
check(len(ids) == len(set(ids)), "mode ids are unique")
check(all(m["status"] in ("won", "kept", "lost", "unmeasured", "opt-in") and m["reason"] and m["what"] and m["switch"] for m in ax.TOKEN_MODES), "every row has a status (won / kept / lost / unmeasured / opt-in), a reason, a description and its switch")
check(all("owner" in m["reason"] for m in ax.TOKEN_MODES if m["status"] == "opt-in"), "an opt-in row names the owner decision that keeps it off")
check(all("owner" in m["reason"] and ("approximate" in m["reason"] or "not measured" in m["reason"]) for m in ax.TOKEN_MODES if m["status"] == "kept"),
      "a 'kept' row says the owner kept it, and that it is approximate or not measured")
check(ax.default_ids() == ["kv-fit", "long-prompt", "tune-ub"], f"today's rows on by default (2026-12-03; MTP off since 2026-12-28, DECODE-1860 wrong-output guard): 8-bit KV only when f16 cannot fit, long-prompt (f16, not measured) from 32k, auto-tune's micro-batch (tune-ub); the q8_0 KV default from 128k (kv8) and the dense 4-bit KV steps are off ({ax.default_ids()})")
check(all(m["status"] == "lost" and "2026-11-09" in m["reason"] for m in ax.TOKEN_MODES if m["id"] in ("fast1", "fast2", "fewer", "approx-tiers")), "expert skipping and the tiers are marked lost with the 2026-11-09 screen as the reason, so off by default")

def cmd(r):
    return next((l for l in (r["stdout"] + r["stderr"]).split("\n") if " -m " in l and "llama-server" in l), "")
def on(r):
    c = cmd(r)
    return {"kv": "-ctk q8_0 -ctv q8_0" in c, "ub4096": " -ub 4096 " in c + " ", "route": 'MOE_CACHE_ROUTE="skip"' in r["stdout"], "drop": "MOE_CACHE_ROUTE_DROP" in r["stdout"], "fewer": "MOE_CACHE_FEWER" in r["stdout"]}

with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "synthetic-moe.gguf"); lp.make_synthetic_model(m)
    run = lambda *o: lp.run_case("win", ["--ram", "12", *o], [], m, t)
    d64, d128, d8 = run("--ctx", "65536"), run("--ctx", "131072"), run("--ctx", "8192")
    check(not on(d64)["kv"] and on(d64)["ub4096"] and not on(d64)["route"], "default at 64k: long-prompt (-ub 4096, f16 KV cache), no expert skipping")
    check(not on(d128)["kv"], "default at 128k: f16 KV cache (owner 2026-12-03)")
    check(not on(d8)["kv"] and not on(d8)["ub4096"], "default at 8k: nothing token-changing")
    for ctx in ("8192", "65536", "131072"):
        ex = run("--ctx", ctx, "--exact")
        o = on(ex)
        check(ex["rc"] == 0 and not any(o.values()), f"--exact at {ctx}: no q8_0 KV, no -ub 4096, no expert skipping (stock-identical settings)")
    check(cmd(run("--ctx", "65536", "--exact")) == cmd(run("--ctx", "65536", "--exact", "--no-long-prompt")), "--exact gives the same command as --exact --no-long-prompt")
    for bad in ("--fast", "--mtp"):
        r = run("--ctx", "65536", "--exact", bad)
        check(r["rc"] != 0 and "does not go with" in r["stderr"], f"--exact {bad}: refused (exact means every mode off)")
    r = run("--ctx", "65536", "--exact", "--approx", "safe", "--approx-unverified")
    check(r["rc"] != 0, "--exact --approx safe: refused")


    # --- LAUNCHER-985: a token mode only adds its own environment on top of the normal plan (long-prompt -ub / KV, same layers) ---
    import re
    def split(r):
        c = cmd(r)
        env = dict(re.findall(r'\$env:(\w+)="([^"]*)"', c))
        return env, c.split("& ", 1)[1] if "& " in c else c
    base_env, base_argv = split(d64)
    check(" -ub 4096 " in base_argv + " " and "--n-cpu-moe" in base_argv and "-ctk" not in base_argv, "reference: the default plan at 64k has -ub 4096 and the f16 KV cache")
    EXTRA_OK = {"MOE_CACHE_ROUTE", "MOE_CACHE_ROUTE_DROP", "MOE_CACHE_FEWER", "MOE_CACHE_GPU_MIN_TOKENS"}
    for name, opts in (("--fast", ["--fast"]), ("--fast=2", ["--fast=2"]), ("--fast=fewer", ["--fast=fewer"]), ("--fast=kv", ["--fast=kv"]),
                       ("--approx careful", ["--approx", "careful", "--approx-unverified", "--no-approx-canary"]),
                       ("--approx aggressive", ["--approx", "aggressive", "--approx-unverified", "--no-approx-canary"]),
                       ("--approx safe", ["--approx", "safe", "--approx-unverified", "--no-approx-canary"])):
        r = run("--ctx", "65536", *opts)
        env, argv = split(r)
        extra_keys = set(env) - set(base_env)
        check(r["rc"] == 0 and re.sub(r"--n-cpu-moe \d+", "", argv.replace(" -ctk q8_0 -ctv q8_0", "")) == re.sub(r"--n-cpu-moe \d+", "", base_argv) and " -ctk q8_0 -ctv q8_0" in argv and extra_keys <= EXTRA_OK and all(env.get(k) == v for k, v in base_env.items()),
              f"{name} at 64k: the same command as the default plan (-ub 4096) plus its own q8_0 KV cache (the default is f16; the smaller KV cache may let more expert layers on the GPU) and only its own environment {sorted(extra_keys)}")
        check("changes nothing" not in r["stdout"], f"{name}: no 'changes nothing' line")
    check(split(run("--ctx", "65536", "--fast"))[0].get("MOE_CACHE_ROUTE") == "skip" and split(run("--ctx", "65536", "--fast=2"))[0].get("MOE_CACHE_ROUTE_DROP") == "4"
          and split(run("--ctx", "65536", "--fast=fewer"))[0].get("MOE_CACHE_FEWER") == "2", "each mode's own environment is there (skip, drop 4, fewer 2)")
    low = lp.run_case("linux", ["--ram", "12", "--ctx", "65536", "--fast"], [], m, t)
    check(low["rc"] == 0 and "-ub 4096" not in cmd(low) and "-ctk q8_0" in cmd(low), "8 GB card, --fast: -ub 4096 does not fit, the 8-bit KV cache of --fast stays with the usual micro-batch")
    check(not any(on(run("--ctx", "65536", "--exact")).values()), "--exact is still all off")

    # the old names still work (aliases that force the mode on)
    f1 = run("--ctx", "8192", "--fast"); f2 = run("--ctx", "8192", "--fast=2")
    check(on(f1)["route"] and on(f1)["kv"] and on(f2)["drop"], "--fast and --fast=2 still switch their modes on")
    ap = run("--ctx", "8192", "--approx", "careful", "--approx-unverified", "--no-approx-canary")
    check(on(ap)["route"], "--approx careful still works")
    check("DEPRECATED" in mc.SERVER_HELP.split("--fast ")[1][:60] and "--approx safe|careful|aggressive  DEPRECATED" in mc.SERVER_HELP, "--fast and --approx are marked deprecated in the help")

    # the default follows the table: flip a row and the default follows
    try:
        ax.token_mode("kv8")["status"] = "won"
        check(not on(run("--ctx", "131072"))["kv"], "kv8 marked won again does not bring the q8_0 default back: the code no longer reads that row (owner 2026-12-03)")
        ax.token_mode("long-prompt")["status"] = "lost"
        check(not on(run("--ctx", "65536"))["kv"] and not on(run("--ctx", "65536"))["ub4096"], "long-prompt marked lost: not on by default at 64k")
    finally:
        ax.token_mode("kv8")["status"] = "lost"; ax.token_mode("long-prompt")["status"] = "kept"
    try:
        ax.token_mode("fast1")["status"] = "won"
        w = run("--ctx", "8192"); wex = run("--ctx", "8192", "--exact")
        check(on(w)["route"] and not on(wex)["route"], "fast1 marked won: on by default; --exact turns it off")
        ax.token_mode("fast2")["status"] = "won"
        check(on(run("--ctx", "8192"))["drop"], "fast2 marked won as well: the stronger level is the default")
    finally:
        ax.token_mode("fast1")["status"] = "lost"; ax.token_mode("fast2")["status"] = "lost"
    check(cmd(run("--ctx", "65536")) == cmd(d64), "the table is back to today's state after the flips")

# --- MTP: default in agent mode follows the table; --exact turns it off ---
gguf_plan_mtp, mc_ls_help = gguf_plan.mtp_layers, mc.ls_help
gguf_plan.mtp_layers = lambda model: (1, 1); mc.ls_help = lambda ls: "--spec-type draft-mtp"
mc.say = lambda s, err=False: None
try:
    # DEFAULTS-1613 (owner 2026-12-21): drafting is ON for users (off only in our speed tests, which pass --no-mtp); the 12-07 opt-in was a misread
    # DECODE-1860 (2026-12-28): the shipped row is off (wrong-output guard) until the same-meaning gate passes; the checks below set it back on in this process to keep the default-on path tested
    check(ax.token_mode("mtp")["status"] == "lost" and not ax.default_on("mtp") and "mtp" not in ax.default_ids(), "row mtp is OFF by default (DECODE-1860 guard)")
    check(mc.mtp_args(None, False, "ls", "m.gguf", [], dense=False) == [] and mc.mtp_args(True, False, "ls", "m.gguf", [], dense=False) == mc.MTP_ARGS, "guard: no MTP by default, --mtp still turns it on")
    ax.token_mode("mtp")["status"] = "kept"
    check(mc.mtp_args(None, True, "ls", "m.gguf", [], dense=False) == mc.MTP_ARGS, "MTP head + agent mode: on by default")
    check(mc.mtp_args(None, False, "ls", "m.gguf", [], dense=False) == mc.MTP_ARGS, "no agent mode: on by default too")
    check(mc.mtp_args(None, False, "ls", "m.gguf", [], dense=True) == mc.MTP_ARGS, "a dense model: on by default too (LAUNCHER-1641: mtp_dense_stage decides per machine after the fit)")
    check(mc.mtp_args(True, True, "ls", "m.gguf", []) == mc.MTP_ARGS and mc.mtp_args(True, False, "ls", "m.gguf", []) == mc.MTP_ARGS, "--mtp turns it on, with or without agent mode")
    check(mc.mtp_args(True, True, "ls", "m.gguf", [], exact=True) == [], "--exact: no MTP")
    # LAUNCHER-1433: a server that knows --spec-draft-n-ubatch gets a 512 draft micro-batch, unless the user set it (either form)
    mc.ls_help = lambda ls: "--spec-type draft-mtp --spec-draft-n-ubatch N"
    check(mc.mtp_args(True, False, "ls", "m.gguf", []) == mc.MTP_ARGS + ["--spec-draft-n-ubatch", "512"], "draft micro-batch 512 added when the server has the flag")
    check(mc.mtp_args(True, False, "ls", "m.gguf", ["--spec-draft-n-ubatch", "256"]) == mc.MTP_ARGS, "user's --spec-draft-n-ubatch N is left as given")
    check(mc.mtp_args(True, False, "ls", "m.gguf", ["--spec-draft-n-ubatch=256"]) == mc.MTP_ARGS, "user's --spec-draft-n-ubatch=N is left as given")
    check(mc.mtp_args(False, False, "ls", "m.gguf", []) == [], "--no-mtp: no draft micro-batch either")
    # LAUNCHER-1565: --spec-draft-n-max is a launcher flag; the plan keeps the number and says it
    a_, ex_, _ = mc.parse_server(["m.gguf", "--mtp", "--spec-draft-n-max", "4"])
    check(a_.spec_draft_n_max == 4 and ex_ == ["--spec-draft-n-max", "4"], f"--spec-draft-n-max 4 as a launcher flag reaches the server flags ({ex_})")
    a_, ex_, _ = mc.parse_server(["m.gguf", "--mtp", "--", "--spec-draft-n-max", "3"])
    check(ex_ == ["--spec-draft-n-max", "3"], "the old way (after --) still works")
    a_, ex_, _ = mc.parse_server(["m.gguf", "--spec-draft-n-max", "4", "--", "--spec-draft-n-max=4"])
    check(a_.spec_draft_n_max == 4, "the same number given twice is accepted")
    for bad, why in ((["m.gguf", "--spec-draft-n-max", "0"], "0"), (["m.gguf", "--spec-draft-n-max", "4", "--", "--spec-draft-n-max", "2"], "two different numbers")):
        try:
            mc.parse_server(bad); ok_ = False
        except SystemExit:
            ok_ = True
        check(ok_, f"--spec-draft-n-max: {why} is refused")
    r4 = mc.mtp_args(True, False, "ls", "m.gguf", ["--spec-draft-n-max", "4"])
    check(r4 == ["--spec-type", "draft-mtp"] + (["--spec-draft-n-ubatch", "512"] if "--spec-draft-n-ubatch" in r4 else []), f"your draft length: the launcher adds none of its own ({list(r4)})")
    os.environ["LLAMA_ARG_SPEC_DRAFT_N_MAX"] = "5"
    try:
        said = []
        real_say = mc.say; mc.say = lambda m, **k: said.append(m)
        r5 = mc.mtp_args(True, False, "ls", "m.gguf", [])
        check("--spec-draft-n-max" not in r5, "LLAMA_ARG_SPEC_DRAFT_N_MAX is yours: no launcher flag over it")
        check(any("--spec-draft-n-max 5 (yours)" in m for m in said), f"the MTP-on line names your draft length 5 ({said[:1]})")
    finally:
        mc.say = real_say; os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_MAX", None)
    def boom(ls):
        raise OSError("no server")
    mc.ls_help = boom
    check(mc.mtp_draft_ub_args("ls", []) == [], "help text unreadable: flag not added")
    # critic f7c54b6b M3: the user's environment value is kept, given as the flag (so the plan sizes the draft at it), and said
    mc.ls_help = lambda ls: "--spec-type draft-mtp --spec-draft-n-ubatch N"
    os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "1024"
    check(mc.mtp_draft_ub_args("ls", []) == ["--spec-draft-n-ubatch", "1024"], "LLAMA_ARG_SPEC_DRAFT_N_UBATCH=1024: kept, not replaced by 512")
    check(mc.mtp_draft_ub_args("ls", ["--spec-draft-n-ubatch", "256"]) == [], "the CLI flag still wins over the environment")
    # a36c155b N2: the environment value counts for the plan when the flag is not on the command (your own --spec-type)
    check(mc.draft_ub_of(["--spec-type", "draft-mtp"], "ls") == 1024 and mc.draft_ub_of(["--spec-draft-n-ubatch", "256"], "ls") == 256 and mc.draft_ub_of(["--spec-type", "draft-mtp"]) is None,
      "N2: draft_ub_of falls back to the environment value on a server that has the flag (P1: not without a server); the flag still wins")
    # N1: a server without the flag: the environment value is ignored by it, nothing is added (an unknown flag would stop the start)
    mc.ls_help = lambda ls: "--spec-type draft-mtp"
    _out = []; _say = mc.say; mc.say = lambda t, err=False: _out.append(t)
    try:
        check(mc.mtp_draft_ub_args("ls", []) == [] and any("ignores it" in t for t in _out), "N1: no flag on the server: the environment value adds nothing and is said to be ignored")
    finally:
        mc.say = _say
    # N5 (critic 58d40489 F1): a value that is not a whole number is refused on a server that has the flag; 0 is valid (the server then drafts at the target's -ub)
    mc.ls_help = lambda ls: "--spec-type draft-mtp --spec-draft-n-ubatch N"
    for bad in ("abc", "-5", "1.5"):
        os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = bad
        try:
            mc.mtp_draft_ub_args("ls", []); _ok = False
        except SystemExit:
            _ok = True
        check(_ok, f"N5: LLAMA_ARG_SPEC_DRAFT_N_UBATCH={bad} is refused with a message")
    os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "0"
    _out = []; _say = mc.say; mc.say = lambda t, err=False: _out.append(t)
    try:
        check(mc.mtp_draft_ub_args("ls", []) == [] and mc.draft_ub_of(["--spec-type", "draft-mtp"], "ls") is None and any("target's -ub" in t for t in _out),
              "F1: LLAMA_ARG_SPEC_DRAFT_N_UBATCH=0 is accepted: adds no flag, the draft is planned at the target's -ub, said")
    finally:
        mc.say = _say
    # F1: a stale non-number does not stop a server that ignores it
    mc.ls_help = lambda ls: "--spec-type draft-mtp"
    os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "abc"
    _out = []; mc.say = lambda t, err=False: _out.append(t)
    try:
        check(mc.mtp_draft_ub_args("ls", []) == [] and mc.draft_ub_of(["--spec-type", "draft-mtp"], "ls") is None, "F1: 'abc' on a server without the flag: ignored, no abort")
    finally:
        mc.say = _say
    # critic 8c86cfaa Low: a set-but-empty variable is refused like the server does, on a server that has the flag only
    mc.ls_help = lambda ls: "--spec-type draft-mtp --spec-draft-n-ubatch N"
    os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = ""
    try:
        mc.mtp_draft_ub_args("ls", []); _ok = False
    except SystemExit as _e:
        _ok = "set but empty" in str(_e)
    check(_ok, "LLAMA_ARG_SPEC_DRAFT_N_UBATCH='' (set, empty): refused with a message on a server that has the flag")
    mc.ls_help = lambda ls: "--spec-type draft-mtp"
    check(mc.mtp_draft_ub_args("ls", []) == [], "... and ignored on a server without the flag")
    mc.ls_help = lambda ls: "--spec-type draft-mtp --spec-draft-n-ubatch N"
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
    # critic 8c86cfaa: the served-OOM advice names where MTP is set
    check(mc.mtp_off_advice(["x", "--spec-type", "draft-mtp"], {}, launcher_added=True) == "Restart with --no-mtp", "advice: the launcher's own MTP flags: --no-mtp is enough")
    _a = mc.mtp_off_advice(["x", "--spec-type", "draft-mtp"], {})
    check("--spec-type on your command line" in _a and "--no-mtp does not" in _a and "Restart with --no-mtp" not in _a, f"advice: MTP from your own --spec-type is named, --no-mtp is not promised [{_a}]")
    _a = mc.mtp_off_advice(["x"], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp,ngram-simple"})
    check("LLAMA_ARG_SPEC_TYPE" in _a, f"advice: MTP from the environment (comma list) is named [{_a}]")
    _ini2 = os.path.join(__import__("tempfile").mkdtemp(), "config.ini"); open(_ini2, "w").write("[*]\nspec-type = draft-mtp\n")
    _o2 = mc.LLAMA_SYSTEM_CONFIG; mc.LLAMA_SYSTEM_CONFIG = _ini2
    try:
        _a = mc.mtp_off_advice(["x"], {})
        check("config.ini" in _a, f"advice: MTP from a config.ini is named [{_a}]")
        check(_a.count("config.ini") == 1 and "LLAMA_ARG_SPEC_TYPE" not in _a and "command line" not in _a, f"advice: a config.ini spec-type is named exactly once and no other source is blamed [{_a}]")
        check("Restart with --no-mtp" not in mc.mtp_off_advice(["x"], {}, launcher_added=False), "advice: launcher_added=False: --no-mtp is not promised")
        check(mc.mtp_off_advice(["x"], {}, launcher_added=True).startswith("Restart with --no-mtp"), "advice: launcher_added=True: --no-mtp")
        mc.LLAMA_SYSTEM_CONFIG = "/nonexistent/config.ini"          # no config.ini source for the cases below
        import gguf_plan as _gp, tempfile as _tf2
        _md = os.path.join(_tf2.mkdtemp(), "draft.gguf"); open(_md, "wb").write(b"x")
        _old_is = _gp.draft_gguf_is_mtp
        try:
            _gp.draft_gguf_is_mtp = lambda path: True
            _a = mc.mtp_off_advice(["x", "-md", _md], {})
            check(f"your draft model ({_md}" in _a and "--no-mtp does not" in _a, f"advice: MTP inferred from your draft model (an MTP head) is named [{_a}]")
            _gp.draft_gguf_is_mtp = lambda path: False
            _a = mc.mtp_off_advice(["x", "-md", _md], {})
            check("your draft model" not in _a, f"advice: a draft model that is not an MTP head is not named as the MTP source [{_a}]")
        finally:
            _gp.draft_gguf_is_mtp = _old_is
        # config.ini named once, not three times (critic 54829abb Low), and the plan's own answer beats the global

        _a = mc.mtp_off_advice(["x"], {})
        check("--no-mtp" in _a and "does not" not in _a.split("--no-mtp")[0] and "Restart with --no-mtp" not in _a, f"advice: no source found and not the launcher's: never promises --no-mtp [{_a}]")
        check(mc.mtp_off_advice(["x"], {}, launcher_added=True) == "Restart with --no-mtp", "advice: launcher's own MTP, nothing else: --no-mtp")
        # the answer travels with mtp_args' result, no global
        check(getattr(mc.mtp_args(True, False, "ls", "m.gguf", []), "added", False) is True and getattr(mc.mtp_args(False, False, "ls", "m.gguf", []), "added", False) is False and getattr(mc.mtp_args(True, False, "ls", "m.gguf", ["--spec-type", "ngram-simple"]), "added", False) is False, "mtp_args(...).added: True when the launcher put the flags on, False otherwise")
        check(not hasattr(mc, "LAUNCHER_ADDED_MTP"), "no process-global LAUNCHER_ADDED_MTP")
        # an uncached -hfd draft is named as not checked yet
        _o3 = (mc.hf_draft_cached, mc.resolve_draft_model)
        try:
            mc.resolve_draft_model = lambda args, env=None: (None, "org/repo")
            mc.hf_draft_cached = lambda *a_, **k_: (None, None)
            _oc = mc.hf_repo_in_cache; mc.hf_repo_in_cache = lambda repo, env: False
            _a = mc.mtp_off_advice(["x", "-hfd", "org/repo"], {})
            check("-hfd org/repo" in _a and "was not checked for an MTP head" in _a, f"advice: an uncached -hfd draft is named as not checked yet [{_a}]")
            check("MTP is also set by" not in _a, "advice: no MTP claim for an unchecked draft")
            check(mc.mtp_head_unchecked(["x", "-hfd", "org/repo"], {}) == "org/repo" and mc.mtp_head_unchecked(["x", "--spec-type", "ngram-simple", "-hfd", "org/repo"], {}) is None, "mtp_head_unchecked: only with no spec-type and nothing downloaded")
        finally:
            mc.hf_draft_cached, mc.resolve_draft_model = _o3
            mc.hf_repo_in_cache = _oc
        # a repo that IS cached but where no file was picked is not "unchecked" (finding 1b): real cache layout
        _hc = __import__("tempfile").mkdtemp(); _snap = os.path.join(_hc, "models--org--cached", "snapshots", "abc"); os.makedirs(_snap); open(os.path.join(_snap, "x.gguf"), "wb").write(b"x")
        _env = {"HF_HUB_CACHE": _hc}
        _snap2 = os.path.join(_hc, "models--org--subonly", "snapshots", "abc", "sub"); os.makedirs(_snap2); open(os.path.join(_snap2, "mtp-head.gguf"), "wb").write(b"x")
        check(mc.hf_pick_draft_file(["sub/mtp-head.gguf"], "", None, []) == (None, None) and mc.mtp_head_unchecked(["x", "-hfd", "org/subonly"], _env) is None, "a repo with only a subfolder sidecar: no file picked (the server skips it too), not unchecked")
        check(mc.hf_repo_in_cache("org/cached", _env) is True and mc.hf_repo_in_cache("org/other", _env) is False, "hf_repo_in_cache: cached vs not")
        check(mc.mtp_head_unchecked(["x", "-hfd", "org/cached"], _env) is None and mc.mtp_head_unchecked(["x", "-hfd", "org/other"], _env) == "org/other", "mtp_head_unchecked: a cached repo is not unchecked, an uncached one is")
    finally:
        mc.LLAMA_SYSTEM_CONFIG = _o2
    # F2: spec-draft-n-ubatch in a config.ini counts like the variable (the command line beats both; the variable beats the file)
    import tempfile as _tf
    _ini = os.path.join(_tf.mkdtemp(), "config.ini"); open(_ini, "w").write("[*]\nspec-draft-n-ubatch = 4096\n")
    _old = mc.LLAMA_SYSTEM_CONFIG; mc.LLAMA_SYSTEM_CONFIG = _ini
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", None)
    mc.ls_help = lambda ls: "--spec-type draft-mtp --spec-draft-n-ubatch N"
    _out = []; mc.say = lambda t, err=False: _out.append(t)
    try:
        check(mc.draft_ub_of(["--spec-type", "draft-mtp"], "ls") == 4096 and mc.mtp_draft_ub_args("ls", []) == ["--spec-draft-n-ubatch", "4096"] and any("config.ini" in t for t in _out),
              "F2: spec-draft-n-ubatch = 4096 in a config.ini is planned at 4096 and kept (not replaced by 512), said")
        os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "256"
        check(mc.draft_ub_of(["--spec-type", "draft-mtp"], "ls") == 256, "F2: the variable beats the file")
        check(mc.draft_ub_of(["--spec-draft-n-ubatch", "128"], "ls") == 128, "F2: the flag beats both")
        os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
        mc.ls_help = lambda ls: "--spec-type draft-mtp"
        check(mc.draft_ub_of(["--spec-type", "draft-mtp"], "ls") is None and mc.mtp_draft_ub_args("ls", []) == [], "F2: a server without the flag ignores the file value too")
    finally:
        mc.say = _say; mc.LLAMA_SYSTEM_CONFIG = _old
    mc.ls_help = lambda ls: "--spec-type draft-mtp --spec-draft-n-ubatch N"
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", None)
    check(mc.mtp_draft_ub_args("ls", []) == ["--spec-draft-n-ubatch", "512"], "no environment value: 512 again")
    mc.ls_help = lambda ls: "--spec-type draft-mtp"
    ax.token_mode("mtp")["status"] = "won"
    check(mc.mtp_args(None, True, "ls", "m.gguf", []) == mc.MTP_ARGS, "the table still decides: were the row won, agent mode would turn it on")
finally:
    ax.token_mode("mtp")["status"] = "opt-in"
    gguf_plan.mtp_layers, mc.ls_help = gguf_plan_mtp, mc_ls_help
print("FAILED: " + "; ".join(fails) if fails else "token_modes_test: all passed")
sys.exit(1 if fails else 0)
