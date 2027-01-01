#!/usr/bin/env python3
"""DECODE-1612 (owner box "Yes, build it" 12-21; plan_1612.md v3, R21 review F1/F5/F7): prompt n-gram drafting (--spec-type ngram-simple) as a launcher default for a dense Qwen3 model that
fits the GPU whole. Pure decision table, the user-spec spellings, the GPU fit with the flag's output buffers counted, and the REAL launch path (lp.run_case with the real stage chain, fake
machine probes only). DEFAULTS-1613 (owner 2026-12-21): NGRAM_DEFAULT_ON is True in the built commit, so a default start in scope gets --spec-type ngram-simple and says so; --no-ngram,
NJAE_NGRAM=0 (set through a stage wrapper, run_case clears NJAE_*) and --exact turn it off.   python3 tests/ngram_default_test.py"""
import os, struct, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import sparsefile   # noqa: E402
import launch_plan_test as lp   # noqa: E402
import gguf_plan   # noqa: E402
import speed_feature_probe as sfp   # noqa: E402
mc = lp.mc
fails = []
SHIPPED = mc.NGRAM_DEFAULT_ON


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def make_qwen3(path, arch="qwen3", n_layers=24, d=2048, vocab=100000, extra_kv=()):
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    infos, off = [], 0

    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off)); off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [d, vocab], 1, d * vocab * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_q.weight", [d, d], 12, d // 256 * 144 * d)
        add(f"blk.{l}.ffn_up.weight", [d, 4 * d], 12, d // 256 * 144 * 4 * d)
    toks = struct.pack("<IQ", 8, vocab) + b"".join(struct.pack("<Q", 1) + b"a" for _ in range(vocab))
    kv = [("general.architecture", 8, string(arch)), (f"{arch}.block_count", 4, struct.pack("<I", n_layers)), (f"{arch}.context_length", 4, struct.pack("<I", 131072)),
          (f"{arch}.embedding_length", 4, struct.pack("<I", d)), (f"{arch}.attention.head_count", 4, struct.pack("<I", 16)), (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 4)),
          ("tokenizer.ggml.tokens", 9, toks)] + list(extra_kv)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + off)


check(SHIPPED is True, "DEFAULTS-1613: the shipped default is ON (owner 2026-12-21: drafting is on for users, off only in our speed tests)")

# ---- 1. the decision table (pure) ----
base = dict(exact=False, stock=False, env="", user_spec=None, mtp_on=False, arch="qwen3", recurrent=False, mmproj=False, embeddings=False, np_user=None, in_scope_hint=True, server_has=True, fits=True, dense=True)
mc.NGRAM_DEFAULT_ON = True
on, why, say = mc.ngram_decide(None, dict(base))
check(on and say and "--no-ngram" in why and "NJAE_NGRAM=0" in why and "forecast" in why, f"default on, everything holds: on, said, with the way out and the label ({why[:90]}...)")
for lab, over, want, needle in (("--exact", dict(exact=True), None, "--exact"), ("--no-ngram", {}, False, "--no-ngram"), ("kill switch", dict(env="0"), None, "NJAE_NGRAM=0"),
                                ("--stock", dict(stock=True), None, "--stock"), ("user spec", dict(user_spec="your own --spec-type"), None, "runs as you gave it"), ("MTP on", dict(mtp_on=True), None, "MTP is on"),
                                ("MoE", dict(dense=False), None, "mixture-of-experts"), ("recurrent", dict(recurrent=True), None, "recurrent"), 
                                ("embeddings", dict(embeddings=True), None, "embeddings"), ("no server support", dict(server_has=False), None, "ngram-simple"),
                                ):
    on, why, say = mc.ngram_decide(want, {**base, **over})
    check(not on and needle in why, f"off: {lab}: {why[:110]}")
for lab, over in (("another dense architecture", dict(arch="llama")), ("GPU unknown", dict(fits=None)), ("partly on the CPU", dict(fits=False)), ("agent mode", dict(agent=True)), ("vision projector", dict(mmproj=True)), ("-np 2", dict(np_user=2))):
    on, why, say = mc.ngram_decide(None, {**base, **over})
    check(on and "not measured" in why, f"DEFAULTS-1613 widening (main 12-21): {lab}: on, and the line says what is not measured")
on, why, say = mc.ngram_decide(None, {**base, "np_user": 1})
check(on, "your own -np 1 stays in scope")
on, why, say = mc.ngram_decide(None, {**base, "arch": "qwen3moe", "dense": False, "in_scope_hint": False})
check(not on and say is True and "mixture-of-experts" in why and "--ngram turns it on anyway" in why, "DEFAULTS-1703: a MoE model by default: off, and the line says why (rule 6: every start says it)")
on, why, say = mc.ngram_decide(True, {**base, "arch": "qwen3moe", "dense": False, "in_scope_hint": False})
check(on and say and "because you asked for it" in why and "NOT measured on a mixture-of-experts" in why, "DEFAULTS-1703: --ngram on a MoE model is honoured, and the line says it is not measured there")
on, why, say = mc.ngram_decide(None, {**base, "env": "1", "recurrent": True, "in_scope_hint": False})
check(on and say and "NOT measured on a recurrent" in why, "DEFAULTS-1703: NJAE_NGRAM=1 on a recurrent model is honoured, and said")
on, why, say = mc.ngram_decide(None, {**base, "recurrent": True, "in_scope_hint": False})
check(not on and say and "recurrent" in why, "DEFAULTS-1703: a recurrent model by default: off, said")
on, why, say = mc.ngram_decide(None, {**base, "exact": True})
check(not on and say and "--exact" in why, "DEFAULTS-1703: --exact: off, said")
on, why, say = mc.ngram_decide(False, dict(base))
check(not on and say and "--no-ngram" in why, "DEFAULTS-1703: --no-ngram: off, said")
mc.NGRAM_DEFAULT_ON = False
on, why, say = mc.ngram_decide(None, dict(base))
check(not on and say and "off by default" in why and why.startswith("njae: "), "DEFAULTS-1703: a build with NGRAM_DEFAULT_ON False: off, and said")
on, why, say = mc.ngram_decide(True, dict(base))
check(on, "--ngram turns it on while the default is off")
on, why, say = mc.ngram_decide(None, {**base, "env": "1"})
check(on, "NJAE_NGRAM=1 turns it on while the default is off")
for _dflt in (True, False):
    mc.NGRAM_DEFAULT_ON = _dflt
    on, why, say = mc.ngram_decide(None, {**base, "arch": "qwen3moe", "dense": False, "in_scope_hint": False, "user_spec": "your own --spec-type"})
    check(not on and say and "runs as you gave it" in why and "drafting off" not in why, f"DEFAULTS-1703 (engine-b2-1): your own --spec-type on a MoE model (build default {'on' if _dflt else 'off'}): not called off; it runs as you gave it")
mc.NGRAM_DEFAULT_ON = False
on, why, say = mc.ngram_decide(True, {**base, "user_spec": "your own --spec-type"})
check(not on and say and "your --spec-type wins over --ngram" in why, "DEFAULTS-1703 (compact-1 N2): --ngram with your own --spec-type: said that --ngram is not used")
import types
_a = types.SimpleNamespace(ngram=True, mtp=None, exact=False, stock=False)
mc.ngram_over_mtp(_a, [], env={}, will_ngram=True)
check(_a.mtp is False, "DEFAULTS-1703 (main N1): --ngram turns the MTP default off")
_a = types.SimpleNamespace(ngram=True, mtp=None, exact=False, stock=False)
mc.ngram_over_mtp(_a, [], env={}, will_ngram=False)
check(_a.mtp is None, "DEFAULTS-1703 (compact-1 3956a2ca F1): --ngram that will not go on (no ngram-simple, embeddings, --cpu-only, bad header): MTP default stays")
_ra = mc.ngram_args
mc.ngram_args = lambda *x, **k: []
_a = types.SimpleNamespace(ngram=True, mtp=None, exact=False, stock=False)
mc.ngram_over_mtp(_a, [], env={}, ls="ls", model="m.gguf")
check(_a.mtp is None, "DEFAULTS-1703 (compact-1 3956a2ca F1): the quiet n-gram probe says off (server without ngram-simple): MTP default stays")
mc.ngram_args = lambda *x, **k: ["--spec-type", "ngram-simple"]
_a = types.SimpleNamespace(ngram=True, mtp=None, exact=False, stock=False)
mc.ngram_over_mtp(_a, [], env={}, ls="ls", model="m.gguf")
check(_a.mtp is False, "DEFAULTS-1703: the quiet n-gram probe says on: MTP default off")
mc.ngram_args = _ra
# main 12-25: the three real reasons the quiet probe says no, through the real ngram_args; MTP stays and the line says why
_said = []; _rs, _rw, _rh = mc.say, mc.mtp_will_run, mc.ls_help
mc.say = lambda m, err=False: _said.append(m); mc.mtp_will_run = lambda *x, **k: True
_tmpd = tempfile.mkdtemp(); _q = os.path.join(_tmpd, "q.gguf"); make_qwen3(_q)
_mach = types.SimpleNamespace()
for _lab, _kw, _model, _help, _needle in (("--cpu-only", dict(cpu_only=True), _q, "--spec-type ngram-simple", "--cpu-only"),
                                          ("an unreadable header", {}, os.path.join(_tmpd, "missing.gguf"), "--spec-type ngram-simple", "header could not be read"),
                                          ("a server without ngram-simple", {}, _q, "--spec-type none,draft-mtp", "no ngram-simple")):
    _said.clear(); mc.ls_help = lambda ls, _h=_help: _h
    _a = types.SimpleNamespace(ngram=True, mtp=None, exact=False, stock=False, agent=False, project=None, **_kw)
    mc.ngram_over_mtp(_a, ["-c", "8192"], env={}, ls="ls", model=_model, ctx=8192, machine=_mach)
    check(_a.mtp is None and any("MTP stays on" in x for x in _said), f"DEFAULTS-1703 (main 12-25): --ngram with {_lab}: MTP stays on, said ({_said[-1][:120] if _said else 'nothing said'})")
    # compact-1 a10210de N1: the real ngram_args, run after mtp_args put MTP in the command, says the probe's reason, never "MTP is on"
    _said.clear()
    _out = mc.ngram_args(_a, "ls", _model, ["-c", "8192", "--spec-type", "draft-mtp"], 8192, _mach)
    check(_out == [] and any(_needle in x for x in _said) and not any("MTP is on" in x for x in _said) and _needle in str(_a.ngram_why),
          f"DEFAULTS-1703 (compact-1 a10210de N1): --ngram with {_lab}: the n-gram line gives the true reason, not 'MTP is on' ({_said})")
# compact-1 cc2d555e N1: the same a planned again on a server with ngram-simple decides afresh
_said.clear(); mc.ls_help = lambda ls: "--spec-type ngram-simple"
_a2 = types.SimpleNamespace(ngram=True, mtp=None, exact=False, stock=False, agent=False, project=None, ngram_blocked_why="njae: n-gram drafting off: stale")
mc.ngram_over_mtp(_a2, ["-c", "8192"], env={}, ls="ls", model=_q, ctx=8192, machine=_mach)
check(_a2.mtp is False and not _a2.ngram_blocked_why and mc.ngram_args(_a2, "ls", _q, ["-c", "8192"], 8192, _mach) != [], "DEFAULTS-1703 (compact-1 cc2d555e N1): no reason carried over from an earlier plan")
mc.say, mc.mtp_will_run, mc.ls_help = _rs, _rw, _rh
_said = []; _rs = mc.say; _rw = mc.mtp_will_run
mc.say = lambda m, err=False: _said.append(m)
for _will in (True, False):
    _said.clear(); mc.mtp_will_run = lambda *x, **k: _will
    _a = types.SimpleNamespace(ngram=True, mtp=None, exact=False, stock=False)
    mc.ngram_over_mtp(_a, [], env={}, ls="ls", model="m.gguf", will_ngram=True)
    check(_a.mtp is False and (any("MTP off because you asked for --ngram" in x for x in _said) == _will), f"DEFAULTS-1703 (main N1): the MTP-off line is said only when MTP would have run (would run: {_will}; said: {_said})")
mc.say, mc.mtp_will_run = _rs, _rw
# TEST-1789 (DEFAULTS-1761 critic N1): doing what you asked is information (stdout); a drafting of yours that cannot run is a warning (stderr)
_streams = []; _rs = mc.say; _rw = mc.mtp_will_run
mc.say = lambda m, err=False: _streams.append((m, err))
mc.mtp_will_run = lambda *x, **k: True
for _ng, _env, _src in ((True, {}, "--ngram"), (None, {"MOE_CACHE_NGRAM": "1"}, "NJAE_NGRAM=1")):
    for _will, _needle, _want in ((True, f"MTP off because you asked for {_src}", [False]), (False, f"MTP stays on: your {_src} cannot run here", [True])):
        _streams.clear()
        mc.ngram_over_mtp(types.SimpleNamespace(ngram=_ng, mtp=None, exact=False, stock=False), [], env=_env, ls="ls", model="m.gguf", will_ngram=_will)
        _got = [e for m, e in _streams if _needle in m]
        check(_got == _want, f"TEST-1789 (N1): '{_needle}' said once, on {'stderr' if _want[0] else 'stdout'} (said: {_streams})")
mc.say, mc.mtp_will_run = _rs, _rw
# TEST-1789 (DEFAULTS-1761 critic N2): _ngram_asked reads --ngram and MOE_CACHE_NGRAM=1 (the env path had no test)
for _ng, _env, _want in ((None, {}, False), (True, {}, True), (None, {"MOE_CACHE_NGRAM": "1"}, True), (None, {"MOE_CACHE_NGRAM": " 1 "}, True), (None, {"MOE_CACHE_NGRAM": "0"}, False)):
    check(mc._ngram_asked(types.SimpleNamespace(ngram=_ng), env=_env) is _want, f"TEST-1789 (N2): _ngram_asked(ngram={_ng}, env={_env}) is {_want}")
_a = types.SimpleNamespace(ngram=None, mtp=None, exact=False, stock=False)
mc.ngram_over_mtp(_a, [], env={"MOE_CACHE_NGRAM": "1"}, will_ngram=True)
check(_a.mtp is False, "DEFAULTS-1703 (main N1): NJAE_NGRAM=1 turns the MTP default off")
_a = types.SimpleNamespace(ngram=True, mtp=True, exact=False, stock=False)
try:
    mc.ngram_over_mtp(_a, [], env={}); _ref = None
except SystemExit as e:
    _ref = str(e)
_a2 = types.SimpleNamespace(ngram=None, mtp=True, exact=False, stock=False)
try:
    mc.ngram_over_mtp(_a2, [], env={"MOE_CACHE_NGRAM": "1"}); _ref2 = None
except SystemExit as e:
    _ref2 = str(e)
check(_ref2 and "--mtp and NJAE_NGRAM=1 both" in _ref2, f"DEFAULTS-1703 (compact-1 3956a2ca N2): NJAE_NGRAM=1 with --mtp: refused, names the variable ({str(_ref2)[:70]})")
check(_ref and "--mtp and --ngram both" in _ref, f"DEFAULTS-1703 (main N1): --mtp with --ngram: refused, said ({str(_ref)[:80]})")
for _kw, _lab in ((dict(ngram=None, mtp=None), "no --ngram"), (dict(ngram=True, mtp=False), "--no-mtp"), (dict(ngram=True, mtp=None, exact=True), "--exact")):
    _a = types.SimpleNamespace(**{"exact": False, "stock": False, **_kw}); _m = _a.mtp
    mc.ngram_over_mtp(_a, [], env={})
    check(_a.mtp == _m, f"DEFAULTS-1703: MTP untouched with {_lab}")
_a = types.SimpleNamespace(ngram=True, mtp=None, exact=False, stock=False)
mc.ngram_over_mtp(_a, ["--spec-type", "draft-mtp"], env={})
check(_a.mtp is None, "DEFAULTS-1703: a --spec-type of yours wins: MTP default untouched")
import moe_cache_planfile as _pf
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
_src = open(_pf.__file__).read()
check("counted in the expert placement" in _src and "ngram_moe_bytes" in _src and "ngram_moe_bytes" in launcher_src.read_launcher_src().split("def gpu_room_inputs", 1)[1][:3000],
      "DEFAULTS-1703 (compact-1 F1, source check): the MoE placement takes the n-gram buffers off its free figure, and the plan file says so")
mc.NGRAM_DEFAULT_ON = False
on, why, say = mc.ngram_decide(True, {**base, "user_spec": "your own --spec-type"})
check(not on and say, "--ngram with your own spec-type: refused, and said")

# ---- 2. the user's own speculation, every spelling (review F7) ----
os.environ.pop("LLAMA_ARG_SPEC_TYPE", None)
# LAUNCHER-1855 (rule 8, main 12-27): only a flag that picks a drafter is your own speculation; tuning flags pass through beside the launcher's (they picked none: no drafting ran)
for arg in ("--spec-type", "--spec-type=draft-mtp", "--spec-default", "-md", "--model-draft", "--spec-draft-model=x.gguf", "-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf"):
    check(mc.ngram_user_spec(["-c", "8192", arg, "x"]) is not None, f"user spec detected (picks a drafter): {arg}")
for arg in ("--spec-draft-n-max", "--draft-max", "--draft", "--lookup-cache-static", "-ctkd", "--spec-ngram-simple-size-n=4", "--spec-ngram-simple-size-m", "--spec-draft-p-min",
            "--spec-draft-n-min", "-ngld", "--spec-draft-ngl", "-devd"):
    check(mc.ngram_user_spec(["-c", "8192", arg, "4"]) is None, f"LAUNCHER-1855: tuning flag {arg} is not your own speculation (it picks no drafter)")
    check(arg.split("=", 1)[0] in mc.ngram_user_tuning(["-c", "8192", arg, "4"]), f"LAUNCHER-1855: {arg} is listed as your tuning flag")
check(mc.ngram_user_tuning(["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "16"]) == ["--spec-ngram-simple-size-m"], "LAUNCHER-1855: --spec-type is not a tuning flag")
check(mc.ngram_user_spec(["-c", "8192", "-fa", "on"]) is None, "no speculation arguments: None")
for k in ("LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_SPEC_DRAFT_MODEL", "LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_ARG_MODEL_DRAFT"):
    check(mc.ngram_user_spec(["-c", "8"], {k: "x"}) is not None, f"user spec detected: {k}")
for k in ("LLAMA_ARG_DRAFT_MAX", "LLAMA_ARG_SPEC_DRAFT_N_MAX", "LLAMA_ARG_LOOKUP_CACHE_STATIC"):
    check(mc.ngram_user_spec(["-c", "8"], {k: "x"}) is None, f"LAUNCHER-1855: tuning variable {k} is not your own speculation")
check(mc.ngram_user_spec(["-c", "8"], {"LLAMA_ARG_SPEC_TYPE": " "}) is None, "an empty variable does not count")

# critic L1 / L2 / L3 / M1
check(mc.ngram_user_spec(["-c", "8", "--special"]) is None, "L1: llama-server's own --special is not speculation")
check(mc.ngram_user_spec(["-c", "8", "--spec_type=x"]) is not None, "the underscore spelling still counts")
with tempfile.TemporaryDirectory() as _d:
    _ini = os.path.join(_d, "c.ini"); open(_ini, "w").write("[*]\ndraft-max = 16\n")
    _old = mc.LLAMA_SYSTEM_CONFIG
    mc.LLAMA_SYSTEM_CONFIG = _ini
    try:
        check(mc.ngram_user_spec(["-c", "8"], {}) is None, "LAUNCHER-1855: a tuning key in a config.ini (draft-max) is not your own speculation")
        open(_ini, "w").write("[*]\nmodel-draft = d.gguf\n")
        check("config.ini" in str(mc.ngram_user_spec(["-c", "8"], {})), "L2: a draft model in a config.ini counts as your own speculation")
    finally:
        mc.LLAMA_SYSTEM_CONFIG = _old
# LAUNCHER-1855: the reported case: --ngram plus --spec-ngram-simple-size-m 16 -> n-gram on, and the line names the tuning flag (it said "your --spec-type wins" and no drafting ran)
_t = mc.ngram_user_tuning(["--spec-ngram-simple-size-m", "16"])
mc.NGRAM_DEFAULT_ON = True
on, why, say = mc.ngram_decide(True, {**base, "user_spec": mc.ngram_user_spec(["--spec-ngram-simple-size-m", "16"], {}), "user_tuning": _t})
check(on and "your --spec-ngram-simple-size-m tunes it" in why and "--spec-type wins" not in why, f"LAUNCHER-1855: --ngram + a tuning flag: n-gram on, the flag named ({why[-120:]})")
on, why, say = mc.ngram_decide(True, {**base, "user_tuning": mc.ngram_user_tuning(["-td", "4", "--spec-draft-p-min", "0.5"])})
check(on and "tunes it" not in why and "-td, --spec-draft-p-min pass through but do nothing for ngram-simple" in why, f"LAUNCHER-1855 (critic F1): flags ngram-simple does not read are not said to tune it ({why[-140:]})")
on, why, say = mc.ngram_decide(True, {**base, "user_tuning": mc.ngram_user_tuning(["--spec-ngram-simple-min-hits", "2", "-td", "4"])})
check(on and "your --spec-ngram-simple-min-hits tunes it" in why and "your -td passes through but does nothing" in why, "LAUNCHER-1855 (critic F1): a mixed set names each kind")
on, why, say = mc.ngram_decide(True, {**base, "user_spec": "your own -md", "user_tuning": []})
check(not on and "your -md wins over --ngram" in why and "--spec-type" not in why, "LAUNCHER-1855: a draft model of yours wins, and the line names it (not --spec-type)")
on, why, say = mc.ngram_decide(False, {**base, "user_tuning": _t})
check(not on and "picks no drafter, so no drafting runs" in why, "LAUNCHER-1855: --no-ngram + a tuning flag: the off line says the flag tunes nothing")
on, why, say = mc.ngram_decide(False, {**base, "user_tuning": _t, "mtp_on": True})
check(not on and "picks no drafter" not in why, "LAUNCHER-1855: with MTP on, a tuning flag tunes MTP: no such note")
mc.NGRAM_DEFAULT_ON = False
mc.NGRAM_DEFAULT_ON = True
on, why, say = mc.ngram_decide(None, {**base, "agent": True})
check(on, "M1: --agent / --project: on (DEFAULTS-1613: not measured is on)")
mc.NGRAM_DEFAULT_ON = False

# ---- 3. the fit counts the flag's buffers (review F1) ----
GIB = 2 ** 30
with tempfile.TemporaryDirectory() as tmp:
    q = os.path.join(tmp, "qwen3-dense.gguf"); make_qwen3(q)
    facts = gguf_plan.ngram_header_facts(q)
    check(facts["arch"] == "qwen3" and facts["vocab"] == 100000 and not facts["recurrent"], f"header facts of a Qwen3-like file: {facts}")
    per = gguf_plan.ngram_gib_per_slot(facts["vocab"])
    check(abs(per * GIB / 2 ** 20 - 48 * 100000 * 4 / 2 ** 20) < 1e-6, f"per-slot bound = 48 rows x vocab x 4 B ({per * 1024:.1f} MiB for vocab 100000)")
    hy = os.path.join(tmp, "hybrid.gguf"); make_qwen3(hy, extra_kv=[("qwen3.ssm.inner_size", 4, struct.pack("<I", 1))])
    check(gguf_plan.ngram_header_facts(hy)["recurrent"], "a file with an ssm key is recurrent / hybrid")
    free = 4 * GIB
    f0 = gguf_plan.dense_gpu_fit(q, 8192, free, n_seq=4)
    f1 = gguf_plan.dense_gpu_fit(q, 8192, free, n_seq=4, spec_gib_per_slot=per)
    check(f0 and f1 and abs((f1["need_gib"] - f0["need_gib"]) - per * 4) < 1e-9, f"4 slots: the need grows by 4 x the per-slot figure ({(f1['need_gib'] - f0['need_gib']) * 1024:.0f} MiB)")
    f2 = gguf_plan.dense_gpu_fit(q, 8192, free, n_seq=4, one_slot=True, spec_gib_per_slot=per)
    check(abs(f2["spec_gib"] - per) < 1e-9, "one slot: one slot's figure")
    edge = f0["need_gib"] + per * 2           # between the plain need and the need with the flag at 4 slots
    a_fit = gguf_plan.dense_gpu_fit(q, 8192, int((edge) * GIB) + 0, n_seq=4)
    b_fit = gguf_plan.dense_gpu_fit(q, 8192, int(edge * GIB), n_seq=4, spec_gib_per_slot=per)
    check(a_fit and a_fit["fits"] and b_fit and not b_fit["fits"], "a plan that just fits without the flag does not fit with it: the decision sees it before the placement")

    # H1 (critic): a stored dense load that ran WITHOUT n-gram does not hold the flag's buffers: they go on top of it; one that ran with it already holds them
    import real_room as rr
    cmd_off = ["llama-server", "-m", q, "-c", "8192"]
    cmd_on = cmd_off + ["--spec-type", "ngram-simple"]
    bufs = {"gpu": {"model": 1000.0, "kv": 200.0, "compute": 100.0}, "offloaded": (24, 24)}
    for lab, cmd in (("off", cmd_off), ("on", cmd_on)):
        d = os.path.join(tmp, "rr_" + lab); os.makedirs(os.path.join(d, "measured"))
        key = rr.measure_save(d, cmd, "dev0", bufs)
        rec = rr._read_json(rr._measure_file(d, key))
        check(rec.get("spec") is (lab == "on"), f"real_room stores spec={lab == 'on'} for a load run {'with' if lab == 'on' else 'without'} --spec-type ngram-simple")
        os.environ.pop("LLAMA_ARG_SPEC_TYPE", None)
    _real_free = mc.dense_fit_free
    saved = (mc.REAL_ROOM.copy(), rr.enabled, rr.measure_load, rr.measured_need_gib, mc.measured_kv_applies)
    try:
        mc.REAL_ROOM.update({"device": "dev0", "ls": None})
        rr.enabled = lambda env=None: True
        rr.measured_need_gib = lambda m, ub, t: (1.0, "x")
        mc.measured_kv_applies = lambda *a, **k: True
        rr.measure_load = lambda *a, **k: {"spec": False}
        v0 = mc.measured_need(q, 8192, ("f16", "f16"), 512, False, 4)
        v1 = mc.measured_need(q, 8192, ("f16", "f16"), 512, False, 4, spec_gib_per_slot=0.05)
        check(v0 == 1.0 and abs(v1 - 1.2) < 1e-9, f"H1: a measured load without the flag + the flag: 4 slots x 0.05 GiB on top ({v0} -> {v1})")
        rr.measure_load = lambda *a, **k: {"spec": True}
        check(mc.measured_need(q, 8192, ("f16", "f16"), 512, False, 4, spec_gib_per_slot=0.05) == 1.0, "H1: a measured load that ran with the flag is used as it is")
        # a just-fits measured plan must not fit with the flag: through the real pair function
        a_ = type("A", (), {"vram": None, "gpu_margin": None, "ub": "auto", "plan_ub": None, "ngram_gib_per_slot": 0.0})()
        rr.measure_load = lambda *a, **k: {"spec": False}
        rr.measured_need_gib = lambda m, ub, t: (3.0, "x")
        mc.dense_fit_free = lambda a, m_: (int(3.25 * 2 ** 30 + 1), 0.0)
        t0 = mc.dense_gpu_fit_pair(a_, q, 8192, None, with_q4=True, n_seq=4)
        a_.ngram_gib_per_slot = 0.05
        t1 = mc.dense_gpu_fit_pair(a_, q, 8192, None, with_q4=True, n_seq=4)
        check(t0 and t1 and t0[0]["fits"] and not t1[0]["fits"], "H1: a measured just-fits dense load fits without the flag and does not fit with it")
    finally:
        mc.dense_fit_free = _real_free
        mc.REAL_ROOM.clear(); mc.REAL_ROOM.update(saved[0]); rr.enabled, rr.measure_load, rr.measured_need_gib, mc.measured_kv_applies = saved[1:]
    # ---- 4. the real launch path ----
    lp.HELP_TEXT = lp.HELP_TEXT + "\n--spec-type none,draft-simple,draft-mtp,ngram-simple,ngram-map-k\n"
    real_stage = mc.ngram_args
    box = {"env": {}}

    def with_env(*a, **k):
        os.environ.update(box["env"])
        try:
            return real_stage(*a, **k)
        finally:
            for key in box["env"]:
                os.environ.pop(key, None)
    mc.ngram_args = with_env

    def go(model, opts=(), extra=(), env=None, free_mib=15000, flag="--dry-run"):
        box["env"] = env or {}
        lp.MACHINES["lin_t"] = dict(lp.MACHINES["win"], listing=f"Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, {free_mib} MiB free)\n", free_vram=free_mib * 2 ** 20)
        r = lp.run_case("lin_t", ["--ctx", "8192"] + list(opts), list(extra), model, tmp, flag=flag)
        cmdl = [l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l]
        return r["stderr"] + r["stdout"], (cmdl[0] if cmdl else ""), r
    mc.NGRAM_DEFAULT_ON = SHIPPED
    o, c, r = go(q)
    check("--spec-type ngram-simple" in c and "n-gram drafting on" in o and "--no-ngram" in o, f"default start (shipped default on): --spec-type ngram-simple, and the start line says it is on and how to turn it off ({c[-80:]})")
    sfp.on(check, "n-gram drafting", o, "default start")
    o, c, r = go(q, ["--no-ngram"])
    check("--spec-type" not in c and "n-gram drafting off (--no-ngram)" in o, "--no-ngram on a default start: off, said")
    sfp.off(check, "n-gram drafting", o, "--no-ngram")
    o, c, r = go(q, env={"MOE_CACHE_NGRAM": "0"})
    check("--spec-type" not in c and "NJAE_NGRAM=0" in o, "NJAE_NGRAM=0 on a default start: off, said")
    o, c, r = go(q, ["--exact"])
    check("--spec-type" not in c, "--exact on a default start: off")
    sfp.off(check, "n-gram drafting", o, "--exact")
    o, c, r = go(q, free_mib=1500)
    check("ngram-simple" in c, "a default start on a card too small for the whole model: on with layers on the CPU (DEFAULTS-1613 widening)")
    o, c, r = go(q, ["--agent"])
    check("ngram-simple" in c, "a default start in agent mode: on (DEFAULTS-1613: not measured is on)")
    o, c, r = go(q, ["--ngram"])
    check("--spec-type ngram-simple" in c and "n-gram drafting on" in o, f"--ngram: the command carries --spec-type ngram-simple and the start line says why ({c[-100:]})")
    o, c, r = go(q, env={"MOE_CACHE_NGRAM": "1"})
    check("--spec-type ngram-simple" in c, "NJAE_NGRAM=1: on")
    o, c, r = go(q, ["--ngram", "--no-ngram"])
    check("--spec-type" not in c, "--no-ngram after --ngram: off")
    o, c, r = go(q, ["--ngram"], env={"MOE_CACHE_NGRAM": "0"})
    check("--spec-type" not in c and "NJAE_NGRAM=0" in o, "the kill switch wins over --ngram")
    o, c, r = go(q, ["--ngram", "--exact"])
    check("--spec-type" not in c, "--exact: off")
    o, c, r = go(q, ["--ngram"], extra=["--spec-type", "draft-mtp"])
    check(c.count("--spec-type") == 1 and "draft-mtp" in c and "left as given" in o, "your own --spec-type after --: untouched, said")
    o, c, r = go(q, ["--ngram"], extra=["-np", "2"])
    check("ngram-simple" in c, "your own -np 2: on (DEFAULTS-1613; the plan counts the buffers per slot)")
    o, c, r = go(q, ["--ngram", "--agent"])
    check("ngram-simple" in c, "--agent: on")
    o, c, r = go(q, ["--ngram"], extra=["-np", "1"])
    check("ngram-simple" in c, "your own -np 1: on")
    mm = os.path.join(tmp, "mmproj-x.gguf"); make_qwen3(mm, arch="clip", n_layers=1, d=64, vocab=10)
    o, c, r = go(q, ["--ngram"], extra=["--mmproj", mm])
    check("ngram-simple" in c, "a vision projector: on (DEFAULTS-1613)")
    o, c, r = go(q, ["--ngram"], free_mib=1500)
    check("ngram-simple" in c, "a card too small for the whole model: on (DEFAULTS-1613 widening)")
    hy = os.path.join(tmp, "hy2.gguf"); make_qwen3(hy, extra_kv=[("qwen3.ssm.inner_size", 4, struct.pack("<I", 1))])
    o, c, r = go(hy, ["--ngram"])
    check("ngram-simple" in c and "NOT measured on a recurrent" in o, "DEFAULTS-1703: --ngram on a hybrid / recurrent file is honoured, and the line says it is not measured")
    o, c, r = go(hy, [])
    check("ngram-simple" not in c and "recurrent" in o, "DEFAULTS-1703: a hybrid / recurrent file by default: off, said")
    mo = os.path.join(tmp, "moe.gguf"); make_qwen3(mo, arch="qwen3moe")
    o, c, r = go(mo, ["--ngram"])
    check("ngram-simple" in c, "another architecture, dense: on (DEFAULTS-1613 widening; the test file has no expert tensors)")
    o, c, r = go(q, ["--cpu-only"])
    check("n-gram drafting off: --cpu-only" in o, "DEFAULTS-1703 (compact-1 F2): --cpu-only: the n-gram line is printed")
    # TEST-1789 (DEFAULTS-1761 critic N2): the stream of the off line on the real launch path: stdout for a plain default, stderr when you asked (flag or env)
    check("n-gram drafting off: --cpu-only" in r["stdout"] and "n-gram drafting off" not in r["stderr"], "TEST-1789 (N2): a plain default under --cpu-only: the off line is information (stdout)")
    for _opts, _env, _lab in ((["--cpu-only"], {"MOE_CACHE_NGRAM": "1"}, "NJAE_NGRAM=1"), (["--cpu-only", "--ngram"], None, "--ngram")):
        o, c, r = go(q, _opts, env=_env)
        check("n-gram drafting off: --cpu-only" in r["stderr"] and "n-gram drafting off" not in r["stdout"], f"TEST-1789 (N2): {_lab} that cannot run (--cpu-only): the off line is a warning (stderr)")
    o, c, r = go(q, ["--ngram"], flag="--plan-json")
    import json
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}
    check((rows.get("ngram_spec") or {}).get("value") == "on" and "MiB per slot" in str((rows.get("ngram_spec") or {}).get("why")), f"plan-json row ngram_spec on, with the counted buffer: {rows.get('ngram_spec')}")
    o, c, r = go(q, flag="--plan-json")
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}
    check((rows.get("ngram_spec") or {}).get("value") == "on", f"plan-json row ngram_spec on by default: {rows.get('ngram_spec')}")
    o, c, r = go(q, ["--no-ngram"], flag="--plan-json")
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}
    check((rows.get("ngram_spec") or {}).get("value") == "off", f"plan-json row ngram_spec off with --no-ngram, with a reason: {rows.get('ngram_spec')}")

    # ---- 5. the late undo is gone (DEFAULTS-1613): a command with layers on the CPU keeps the flag ----
    class A: ngram_on = True; ngram_why = ""; ngram_gib_per_slot = 0.1
    cmd = ["llama-server", "-m", "x", "--spec-type", "ngram-simple", "--n-cpu-moe", "5"]
    check(mc.ngram_verify(A(), cmd) == cmd, "the finished plan puts layers on the CPU: the flag stays")

# ---- 6. user text matches the widened scope (critic 09e5f6a7 #4, #5) ----
import launcher_src   # noqa: E402  (CLEANUP-1697: bin/moe_cache.py as one text, include files spliced in)
for rel, txt in [("bin/moe_cache.py", launcher_src.read_launcher_src())] + [(r, open(os.path.join(HERE, r), encoding="utf-8").read())
                                                                       for r in ("bin/moe_cache_ui.py", "docs/guides/install.md", "docs/reference/configuration.md", "README.md")]:
    check("dense Qwen3 wholly on the GPU" not in txt and "dense Qwen3 that fits the GPU" not in txt, f"{rel}: no old 'n-gram only on a dense Qwen3 on the GPU' text (the default is any dense, non-recurrent model)")
check("any dense, non-recurrent model" in mc.SERVER_HELP, "--help says n-gram is on for any dense, non-recurrent model")
check("DEFAULTS-" not in mc.NGRAM_MEASURED, "the user-facing n-gram start line carries no ticket code")
for _n, _t in (("n-gram", mc.NGRAM_MEASURED), ("hand-over", mc.HANDOVER_MEASURED)):      # owner 12-21: "I care about same meaning", never identical text
    check("identical" not in _t and "same answers" not in _t and "same-meaning" in _t, f"the {_n} start line rests on the same-meaning check, not on identical answers")

print("FAIL" if fails else "ok", len(fails), "failed" if fails else "")
sys.exit(1 if fails else 0)
