#!/usr/bin/env python3
"""Every key and decision that depends on the KV cache type reads it from one helper, kv_given (DeepSeek c203654e, R22): -ctk / -ctv on the command, else
LLAMA_ARG_CACHE_TYPE_K / _V from llama-server's environment (per type, as llama-server reads them; an empty value is unset). Checked here: the auto-tune
stored-pick key (old keys still match when no type is set), the warm-keeper's saved-state name (never reused across KV types), the cache-failure record key,
the trap-13 line for an empty variable, the auto-tune lock and the plan file's kv_type row. Synthetic MoE header, FAKE machines, no model run, no GPU.
   python3 tests/kv_keys_test.py"""
import contextlib, io, os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner")); sys.path.insert(0, os.path.join(HERE, "bin"))
import launch_plan_test as lp   # noqa: E402
import moe_cache_autotune as at  # noqa: E402

mc = lp.mc
LS = "llama" + "-server"
fails = 0


def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what)
    fails += 0 if ok else 1


@contextlib.contextmanager
def env_kv(k=None, v=None):
    old = {n: os.environ.get(n) for n in mc.KV_ENV}
    for n, x in zip(mc.KV_ENV, (k, v)):
        if x is None:
            os.environ.pop(n, None)
        else:
            os.environ[n] = x
    try:
        yield
    finally:
        for n, x in old.items():
            if x is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = x


# --- kv_given: flags win per type, else the environment; empty = unset ---
with env_kv():
    check(mc.kv_given(["x"]) == (None, None) and mc.kv_given(["x", "-ctk", "q8_0", "-ctv", "q4_0"]) == ("q8_0", "q4_0"), "kv_given: nothing set -> (None, None); flags as given")
with env_kv("q4_0", "q4_0"):
    check(mc.kv_given(["x"]) == ("q4_0", "q4_0") and mc.kv_given(["x", "-ctk", "q8_0", "-ctv", "q8_0"]) == ("q8_0", "q8_0"), "kv_given: the environment when no flag; a flag wins")
    check(mc.kv_given(["x", "-ctk", "q8_0"]) == ("q8_0", "q4_0"), "kv_given: per type, as llama-server reads it (-ctk q8_0 + LLAMA_ARG_CACHE_TYPE_V=q4_0 -> q8_0 / q4_0)")
with env_kv("", ""):
    check(mc.kv_given(["x"]) == (None, None) and mc.kv_user_set(["x"]) is False, "kv_given: an empty LLAMA_ARG_CACHE_TYPE_K / _V counts as unset")

# --- kv_key (cache-failure record, load-record edge lookup) ---
with env_kv():
    check(mc.kv_key(["x"]) == ("f16", "f16") and mc.kv_key(["x", "-ctk", "q8_0", "-ctv", "q8_0"]) == ("q8_0", "q8_0"), "kv_key: unchanged without the environment")
with env_kv("q4_0", "q4_0"):
    check(mc.kv_key(["x"]) == ("q4_0", "q4_0"), "kv_key: the environment's q4_0 (was f16)")

# --- trap 13: an empty KV variable is named as empty and ignored ---
ln = mc.llama_arg_env_lines([LS, "-m", "m.gguf"], {"LLAMA_ARG_CACHE_TYPE_K": ""})
check(len(ln) == 1 and "empty" in ln[0] and "ignored" in ln[0] and "sizes it" not in ln[0], f"trap 13: LLAMA_ARG_CACHE_TYPE_K='' says empty and ignored ({ln})")
ln = mc.llama_arg_env_lines([LS, "-m", "m.gguf"], {"LLAMA_ARG_CACHE_TYPE_K": "q4_0"})
check(len(ln) == 1 and "sizes it" in ln[0], "trap 13: a set value still says it is used and planned")

# --- auto-tune lock: your environment types lock the kv dimension ---
a0 = types.SimpleNamespace(exact=False, ub="auto", n_cpu_moe=None, hybrid=False, mtp=None)
check("kv" not in at.locked_dims(a0, [], {}) and "kv" not in at.locked_dims(a0, [], {"LLAMA_ARG_CACHE_TYPE_K": ""}), "auto-tune: kv not locked without types (an empty variable is unset)")
lk = at.locked_dims(a0, [], {"LLAMA_ARG_CACHE_TYPE_K": "q4_0"})
check(lk.get("kv") == "your LLAMA_ARG_CACHE_TYPE_K / _V", f"auto-tune: LLAMA_ARG_CACHE_TYPE_K locks kv ({lk.get('kv')})")

# --- DeepSeek e4692071 note 2: kv_fit_index: an unset V is f16 (not K's type); off the ladder = the nearest entry that is NOT smaller; f32 = unknown ---
with env_kv():
    check([mc.kv_fit_index(*t) for t in ((None, None), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0"))] == [0, 1, 2, 3], "kv_fit_index: the ladder entries as before")
    check(mc.kv_fit_index("q4_0") == 0 and mc.kv_fit_index("q8_0", None) == 0 and mc.kv_fit_index(*mc.kv_given(["x", "-ctk", "q4_0"])) == 0,
          "kv_fit_index: -ctk q4_0 alone (V f16) is sized with the f16 entry, not q4_0 / q4_0 (was 3: too small)")
    check(mc.kv_fit_index("q5_1", "q5_1") == 2 and mc.kv_fit_index("bf16", "bf16") == 0 and mc.kv_fit_index("f32", "f32") is None,
          "kv_fit_index: q5_1 / q5_1 -> K q8_0 / V q4_0 (1.625 >= 1.5 bytes), bf16 -> f16, f32 -> None (every entry is smaller)")
    check(mc.kv_fit_entry(["f16", "q8"], "q4_0", "q4_0") == "q8" and mc.kv_fit_entry(["f16", "q8"], "f32", "f32") is None, "kv_fit_entry: a 2-entry ladder takes its larger last entry; f32 unknown")
with env_kv("q4_0", None):
    check(mc.kv_fit_index(*mc.kv_given(["x"])) == 0, "kv_fit_index: LLAMA_ARG_CACHE_TYPE_K=q4_0 alone (V f16) -> the f16 entry")
# --- note 3: the pick key's V part: K-only is not K = V ---
check([mc.autotune_ctv_key(*t) for t in ((None, None), ("q8_0", "q8_0"), ("q4_0", None), ("q8_0", "q4_0"), (None, "q4_0"), ("f16", None))] == [None, None, "f16", "q4_0", "q4_0", None],
      "pick key V part: none / q8 q8 -> no entry (old keys match); K q4_0 alone -> ctv f16; a mix -> its V; V alone -> its V; f16 alone -> none")
# --- note 1: the real-room measurement key: the environment's types; unset V = f16 ---
import real_room as rr
with env_kv():
    f0 = rr.cmd_facts(["x", "-m", "m.gguf", "-c", "8192"]); fk = rr.cmd_facts(["x", "-m", "m.gguf", "-ctk", "q4_0"])
with env_kv("q4_0", "q4_0"):
    fe = rr.cmd_facts(["x", "-m", "m.gguf", "-c", "8192"])
with env_kv("q4_0", None):
    fek = rr.cmd_facts(["x", "-m", "m.gguf", "-c", "8192"])
check(f0[2:4] == ("f16", "f16") and fe[2:4] == ("q4_0", "q4_0") and fk[2:4] == ("q4_0", "f16") and fek[2:4] == ("q4_0", "f16"),
      f"real_room.cmd_facts: f16 with nothing set (key unchanged); the environment's q4_0; K-only by flag and by env -> V f16 ({f0[2:4]}, {fe[2:4]}, {fk[2:4]}, {fek[2:4]})")
check(rr.measure_key("m.gguf", 8192, *fe[2:4], "CUDA0") != rr.measure_key("m.gguf", 8192, *f0[2:4], "CUDA0"), "real_room: an environment q4_0 measurement has its own key")
# --- note 8: the draft model's KV types from LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K / _V ---
old = {n: os.environ.pop(n, None) for n in mc.KV_ENV_DRAFT}
try:
    d0 = mc.kv_given(["x"], draft=True)
    os.environ["LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"] = "q8_0"
    d1, d2 = mc.kv_given(["x"], draft=True), mc.kv_given(["x", "-ctkd", "q4_0"], draft=True)
    ln = mc.llama_arg_env_lines([LS, "-m", "m.gguf"], {"LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "q8_0"})
    lw = mc.llama_arg_env_lines([LS, "-m", "m.gguf", "-ctkd", "q4_0"], {"LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "q8_0"})
finally:
    for n, x in old.items():
        os.environ.pop(n, None) if x is None else os.environ.__setitem__(n, x)
check(d0 == (None, None) and d1 == ("q8_0", None) and d2 == ("q4_0", None), f"draft KV: the environment's q8_0, a -ctkd flag wins ({d0}, {d1}, {d2})")
check(len(ln) == 1 and "no draft in this command" in ln[0] and len(lw) == 1 and "NOT used" in lw[0], f"trap 13, draft KV: no draft -> no effect; NOT used under -ctkd ({ln}, {lw})")
# Codex 3a3f83f4 note 3: the draft line is exact for each path
E = {"LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "q8_0"}
dl = [mc.llama_arg_env_lines([LS, "-m", "m.gguf"] + x, E)[0] for x in (["-md", "d.gguf"], ["--spec-type", "draft-mtp"], ["-md", "d.gguf", "--spec-type", "draft-mtp"])]
check("sizes the draft model's KV cache (-md)" in dl[0] and "MTP draft estimate sizes the draft KV cache as f16" in dl[1]
      and "weights and the MTP draft estimate" in dl[2] and "f16, not as this type" in dl[2] and "sizes the draft model's KV cache" not in dl[2],
      f"trap 13, draft KV: -md sized with it; MTP says f16; -md with draft-mtp says weights + the f16 MTP estimate ({dl})")
# --- notes 4-6: the labels: record Settings, bench plan summary, monitor ---
import moe_cache_record as rec, moe_cache_monitor as mon, moe_cache_bench as bench
st = rec.settings_from(LS + " -m m.gguf -c 8192", env={"LLAMA_ARG_CACHE_TYPE_K": "q4_0", "LLAMA_ARG_CACHE_TYPE_V": "q4_0"})
s0 = rec.settings_from(LS + " -m m.gguf -c 8192", env={})
check("q4_0" in st["kv_type_k"] and "environment" in st["kv_type_k"] and "LLAMA_ARG_CACHE_TYPE_V" in st["fact_sources"]["kv_type_v"] and s0["kv_type_k"] == rec.KV_DEFAULT,
      f"record Settings: the environment's q4_0, said to come from the environment; f16 default without it ({st['kv_type_k']!r})")
with env_kv("q4_0", "q4_0"):
    b4 = bench.plan_summary(LS + " -m m.gguf -c 8192 -ub 512")
with env_kv():
    b0 = bench.plan_summary(LS + " -m m.gguf -c 8192 -ub 512")
check("-ctk q4_0 (from LLAMA_ARG_CACHE_TYPE_K)" in b4 and "ctk" not in b0, f"bench plan summary names the environment's KV type ({b4})")
pq = mon.plan_from_args([LS, "-m", "m.gguf", "-ctk", "q8_0"], kv_env=None)
check("V not known" in (pq.get("kv_approx") or "") and "V f16" not in (pq.get("kv_approx") or ""), f"monitor: -ctk q8_0 alone, environment not known -> 'approximate: K q8_0 / V not known' ({pq.get('kv_approx')})")
pm = [mon.plan_from_args([LS, "-m", "m.gguf"], kv_env=e) for e in (None, {}, {"LLAMA_ARG_CACHE_TYPE_K": "q4_0", "LLAMA_ARG_CACHE_TYPE_V": "q4_0"})]
check("not known" in pm[0].get("kv_source", "") and "kv_k" not in pm[0] and "kv_source" not in pm[1] and pm[2].get("kv_k") == "q4_0" and "environment" in pm[2].get("kv_source", "")
      and pm[2].get("kv_approx"), f"monitor: environment not known -> said so (not f16); read and empty -> f16; read with q4_0 -> q4_0, approximate ({pm})")

# --- Codex aa551d2b note 1: the Windows commit check reads the KV types per side (a flag wins per type, else the environment, empty = unset, unset = f16) ---
import commit_guard as cg, gguf_plan as gp, multigpu
FM = {"total": 21 * 2**30, "emb": 0.4 * 2**30, "n_layers": 40, "dense": False, "expert_per_layer": 0.45 * 2**30, "ffn_per_layer": 0.0, "ffn_layers": [], "kv": lambda ctx, q8: ctx * 20e3}
CG = [LS, "-m", "m.gguf", "-ngl", "99", "--n-cpu-moe", "12", "-c", "65536"]
with env_kv(None, "q4_0"):
    c1 = cg.layout_from_cmd(CG + ["-ctk", "q8_0"], [], FM)["kv_type"]
with env_kv("", "q4_0"):
    c2 = cg.layout_from_cmd(CG, [], FM)["kv_type"]
with env_kv():
    c3, c4 = cg.layout_from_cmd(CG, [], FM)["kv_type"], cg.layout_from_cmd(CG + ["-ctk", "q4_0"], [], FM)["kv_type"]
check(c1 == ("q8_0", "q4_0") and c2 == ("f16", "q4_0") and c3 is False and c4 == ("q4_0", "f16"),
      f"commit check: -ctk q8_0 + env V q4_0 -> q8_0 / q4_0; empty env K + env V q4_0 -> f16 / q4_0; nothing -> f16; K alone -> V f16 ({c1}, {c2}, {c3}, {c4})")
# --- note 4: llama-fit-params never inherits LLAMA_ARG_CACHE_TYPE_*: the planned types go as flags (f16: none, and none in its environment) ---
with env_kv("q4_0", "q4_0"):
    fe = gp.fit_env()
check(not any(n in fe for n in gp.KV_ENV_ALL) and "PATH" in fe, "fit_env: the KV variables are removed, the rest is kept")
seen_env = []
real_run = gp.subprocess.run
gp.subprocess.run = lambda cmd, **kw: (seen_env.append((cmd, kw.get("env"))), types.SimpleNamespace(stdout="", returncode=1))[1]
try:
    with env_kv("q4_0", "q4_0"):
        multigpu.fit_check("fp-x", "m.gguf", 65536, 512, [], 10, [{"dev": "CUDA0", "free_mib": 7600}], kv_q8=False)
        real_disk = gp._fit_disk_read
        gp._fit_disk_read = lambda: {}
        try:
            gp.fit_params_buffer_mib("fp-x", "m-kvkeys-test.gguf", 65536, 512, False)
        finally:
            gp._fit_disk_read = real_disk
finally:
    gp.subprocess.run = real_run
seen_env = [(c, e) for c, e in seen_env if c[0] == "fp-x"]; check(len(seen_env) == 2 and all(e is not None and "LLAMA_ARG_CACHE_TYPE_K" not in e and "-ctk" not in c for c, e in seen_env),
      f"fit subprocesses: an f16 plan runs with no -ctk and no LLAMA_ARG_CACHE_TYPE_K in their environment ({len(seen_env)} run(s))")
# --- note 5: bench: a flag, short or long, wins over the environment; the UI says "not known" ---
with env_kv("q4_0", None):
    bl = bench.plan_summary(LS + " -m m.gguf --cache-type-k q8_0 --cache-type-v q8_0")
check("-ctk q8_0" in bl and "q4_0" not in bl, f"bench plan summary: --cache-type-k q8_0 wins over LLAMA_ARG_CACHE_TYPE_K=q4_0 ({bl})")
ui = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check('includes("not known")' in ui and "kv_source" in ui and '"not known"' in ui, "UI: the KV label reads kv_source and shows 'not known' when llama-server's environment is not readable")

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
    # --- Codex aa551d2b note 3: the over-full -ub warning is said once, for the FINAL plan only; no long-prompt block named when the plan reserves none ---
    def over_case(fit_q8, block=1024):
        real_tune = gp.tune
        def fake(*a_, **k_):
            r = dict(real_tune(*a_, **k_))
            if k_.get("kv_q8") and fit_q8:
                r.pop("ub_over", None); r["hard_room_mib"] = 500
            else:
                r["ub_over"] = {"over_mib": 300, "fit": 512, "draft_mib": 0, "block_mib": block}; r["hard_room_mib"] = -200
            return r
        gp.tune = fake
        try:
            with env_kv():
                r = lp.run_case("linux", ["--ram", "12", "--ctx", "65536", "--ub", "4096"], [], model, tmp)
        finally:
            gp.tune = real_tune
        return [l for l in r["stderr"].splitlines() if "does not fit on the GPU by this plan" in l], r["stdout"]
    w1, o1 = over_case(True)
    w2, _ = over_case(False)
    w3, _ = over_case(False, block=0)
    check(not w1 and "-ctk q8_0" in o1, f"over-full: the provisional f16 plan's warning is not said when the kv-fit retune (q8_0) fits ({w1})")
    check(len(w2) == 1 and "with the block" in w2[0], f"over-full: said once for the final plan when it stays over-full ({w2})")
    check(len(w3) == 1 and "block" not in w3[0], f"over-full: a plan without a long-prompt block promises no block ({w3})")
    # Codex 3a3f83f4 note 1: --multi-gpu that splits the model across the cards: one card's over-full estimate is not said (the split's own fit check judges it)
    import copy, re
    lp.MACHINES["linux2"] = dict(copy.deepcopy(lp.MACHINES["linux"]), listing="Available devices:\n  CUDA0: NVIDIA RTX A (8188 MiB, 7600 MiB free)\n  CUDA1: NVIDIA RTX B (8188 MiB, 7600 MiB free)\n")
    real_tune, real_fc, real_ffp = gp.tune, multigpu.fit_check, gp.find_fit_params
    def fake_tune(*a_, **k_):
        r = dict(real_tune(*a_, **k_)); r["ub_over"] = {"over_mib": 300, "fit": 512, "draft_mib": 0, "block_mib": 1024}; r["hard_room_mib"] = -200
        return r
    gp.tune, gp.find_fit_params = fake_tune, (lambda ls=None: "fp")
    multigpu.fit_check = lambda *a_, **k_: real_fc(*a_, **dict(k_, runner=lambda c: "CUDA0 3000 1000 500\nCUDA1 3000 1000 500\n"))
    try:
        with env_kv():
            rm = lp.run_case("linux2", ["--ram", "12", "--ctx", "65536", "--ub", "4096", "--always-plugin", "--multi-gpu"], [], model, tmp)
    finally:
        gp.tune, multigpu.fit_check, gp.find_fit_params = real_tune, real_fc, real_ffp
    lm = next((l for l in rm["stdout"].splitlines() if re.search(r"llama-server\S* -m ", l)), "")
    check("--device CUDA0,CUDA1" in lm and "does not fit on the GPU by this plan" not in rm["stderr"],
          f"over-full: not said when --multi-gpu splits the model across the cards (split: {'--device CUDA0,CUDA1' in lm})")
    ls = os.path.join(tmp, LS); open(ls, "w").close()

    # --- auto-tune stored-pick key: K and V; the same limits as before when no type is set, or when K == V ---
    class Stop(Exception):
        pass
    def limits_of(cmd, argv=("--dry",), keys=("ctk", "ctv"), **attrs):
        got = {}
        real = at.key_parts
        def spy(*args, **kw):
            got["limits"] = dict(args[6]) if len(args) > 6 else dict(kw.get("limits") or {})
            raise Stop
        at.key_parts = spy
        a = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=False)
        for k_, v_ in attrs.items():
            setattr(a, k_, v_)
        saved_cd = mc.CACHE_DIR
        mc.CACHE_DIR = os.path.join(tmp, "cache")
        try:
            mc.autotune_stage(a, list(argv), [LS, "-m", model, "-c", "65536"] + cmd, [], [], model, 65536, ls, lp.FakeMachine(tmp), "plugin", 40, say_fn=lambda t, err=False: None)
        except Stop:
            pass
        finally:
            at.key_parts, mc.CACHE_DIR = real, saved_cd
        return {k: v for k, v in got.get("limits", {}).items() if k in keys}
    with env_kv():
        l_none, l_q8, l_mix = limits_of([]), limits_of(["-ctk", "q8_0", "-ctv", "q8_0"]), limits_of(["-ctk", "q8_0", "-ctv", "q4_0"])
    with env_kv("q4_0", "q4_0"):
        l_env = limits_of([])
    with env_kv():
        l_k = limits_of(["-ctk", "q4_0"]); l_kk = limits_of(["-ctk", "q4_0", "-ctv", "q4_0"])
    with env_kv("q4_0", None):
        l_ke = limits_of([])
    check(l_k == {"ctk": "q4_0", "ctv": "f16"} and l_kk == {"ctk": "q4_0"} and l_ke == l_k, f"pick key: K q4_0 alone (flag or env) is not q4_0 / q4_0 ({l_k}, {l_kk}, {l_ke})")
    check(l_none == {} and l_q8 == {"ctk": "q8_0"}, f"pick key: no type -> no KV entry, q8_0 / q8_0 -> ctk only: the keys stored before still match ({l_none}, {l_q8})")
    check(l_mix == {"ctk": "q8_0", "ctv": "q4_0"}, f"pick key: K q8_0 / V q4_0 is its own key (was the same as q8_0 / q8_0) ({l_mix})")
    check(l_env == {"ctk": "q4_0"} and l_env != l_none, f"pick key: LLAMA_ARG_CACHE_TYPE q4_0 is its own key (was the f16 one) ({l_env})")

    # LAUNCHER-1986 (Codex review ded466e7 finding 22): the pick key carries the VALUES of what the user fixed, not only the names of the dimensions
    with env_kv():
        ex = lambda *u: limits_of(list(u), argv=list(u), keys=("explicit",))
        e_none, e_t4, e_t16, e_t4b = ex(), ex("-t", "4"), ex("-t", "16"), ex("-t", "4")
        e_ub, e_ub2 = ex("-ub", "256"), ex("-ub", "512")
        e_ot = ex("-ot", "blk\\.1\\.ffn=CPU")
    check(e_none == {} and e_t4 == e_t4b != e_t16 and e_t4 and e_t16, f"pick key: -t 4 and -t 16 are two keys, the same -t twice is one, nothing fixed adds nothing ({e_none}, {e_t4}, {e_t16})")
    check(e_ub != e_ub2 and e_ub and e_ub2 and e_ot and "ncmoe" in e_ot["explicit"], f"pick key: -ub 256 / 512 differ, a -ot placement is keyed ({e_ub}, {e_ub2}, {e_ot})")

    # LAUNCHER-1986 (critic 1233d7d3, rule 8): the key is built from the RESOLVED values (a.ub, a.n_cpu_moe, a.hybrid, a.mtp), so a value a profile or the environment set, with no flag in
    # argv and none in the command, still changes the key
    with env_kv():
        r = lambda **kw: limits_of([], argv=["--dry"], keys=("explicit",), **kw)
        r_none, r_ub256, r_ub512, r_nc8, r_nc9, r_hy, r_mtp, r_nomtp = (r(), r(ub="256"), r(ub="512"), r(n_cpu_moe="8"), r(n_cpu_moe="9"), r(hybrid=True), r(mtp=True), r(mtp=False))
    check(r_none == {} and r_ub256 and r_ub256 != r_ub512 and r_nc8 and r_nc8 != r_nc9 and r_hy and r_hy != r_nc8 and r_mtp and r_mtp != r_nomtp,
          f"pick key: values a profile or the environment resolved (no flag in argv) change the key ({r_none}, {r_ub256}, {r_ub512}, {r_nc8}, {r_nc9}, {r_hy}, {r_mtp}, {r_nomtp})")

    # LAUNCHER-1986 (critic 1233d7d3): a model above the full-hash limit says once that its pick is keyed by a sample; a small one says nothing
    def said_for(path):
        lines, real = [], at.key_parts
        def spy2(*args, **kw):
            raise Stop
        at.key_parts = spy2
        a2 = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=True)
        saved_cd = mc.CACHE_DIR
        mc.CACHE_DIR = os.path.join(tmp, "cache")
        try:
            for _ in range(2):
                try:
                    mc.autotune_stage(a2, ["--dry"], [LS, "-m", path, "-c", "65536"], [], [], path, 65536, ls, lp.FakeMachine(tmp), "plugin", 40, say_fn=lambda t, err=False: lines.append(t))
                except Stop:
                    pass
        finally:
            at.key_parts, mc.CACHE_DIR = real, saved_cd
        return [x for x in lines if "keyed by the model's name, size and a sample" in x]
    big = os.path.join(tmp, "big-sample.gguf")
    with open(big, "wb") as f_:
        f_.truncate(300 * 2**20)
    small = os.path.join(tmp, "small-sample.gguf")
    with open(small, "wb") as f_:
        f_.truncate(1 * 2**20)
    mc._SAMPLE_SAID.discard(big)
    got_big, got_small = said_for(big), said_for(small)
    check(len(got_big) == 1 and "256 MiB" in got_big[0] and got_small == [], f"auto-tune: a model above the full-hash limit says once that its pick is keyed by a sample; a small one says nothing ({got_big}, {got_small})")

    # --- warm-keeper saved-state name: a real start (run_child faked) with --agent; the name carries the KV types llama-server runs with ---
    def warm(opts, extra):
        idents, tags = [], []
        real_mi = mc.model_identity
        saved = (mc.run_child, mc.port_busy, mc.warm_keeper, mc.model_identity, mc.time.sleep)
        mc.run_child, mc.port_busy = (lambda cmd, env, **kw: 1), (lambda port: False)
        mc.warm_keeper = lambda *a_, **k_: tags.append(a_[3])
        mc.model_identity = lambda m, c=None, k=None, v=None: (idents.append((k, v)), real_mi(m, c, k, v))[1]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                lp.run_case("linux", ["--ram", "12", "--ctx", "65536"] + opts, extra, model, tmp, flag="--agent")
        except SystemExit:
            pass
        finally:
            mc.run_child, mc.port_busy, mc.warm_keeper, mc.model_identity, mc.time.sleep = saved
        return idents, tags
    with env_kv():
        i0, t0 = warm([], [])
        i8, t8 = warm(["--fast=kv"], [])
    with env_kv("q4_0", "q4_0"):
        i4, t4 = warm([], [])
    with env_kv("", ""):
        ie, te = warm([], [])
    check(i0 and i0[-1] == (None, None) and t0 and t0[0].endswith("f16-f16"), f"warm state, no type: named f16-f16 as before ({i0[-1:]}, {t0[:1]})")
    check(i8 and i8[-1] == ("q8_0", "q8_0") and t8 and t8[0].endswith("q8_0-q8_0"), f"warm state, the launcher's q8_0: named q8_0 ({i8[-1:]})")
    check(i4 and i4[-1] == ("q4_0", "q4_0") and t4 and t4[0].endswith("q4_0-q4_0") and t4[0] != t0[0],
          f"warm state, LLAMA_ARG_CACHE_TYPE q4_0: its own name, never the f16 state's ({i4[-1:]}, {t4[:1]})")
    check(te and t0 and te[0] == t0[0], "warm state, empty variables: the same name as no type")

    # --- LAUNCHER-1985: after the f16 KV retry the warm keeper names its saved states after the f16 command that runs, not the quantized one that failed ---
    def warm_retry(opts):
        got = {}
        saved = (mc.run_child, mc.port_busy, mc.warm_keeper)
        def fake_keeper(*a_, **k_):
            got["tag"], got["fn"], got["on_tag"] = a_[3], k_.get("tag_fn"), k_.get("on_tag")
        def fake_run_child(cmd, env, **kw):
            for _ in range(100):
                if "fn" in got:
                    break
                time.sleep(0.02)
            got["before"] = got["fn"]() if got.get("fn") else None
            r = kw.get("kv_retry")
            got["retried"] = r() if r else None
            got["after"] = got["fn"]() if got.get("fn") else None
            return 1
        mc.run_child, mc.port_busy, mc.warm_keeper = fake_run_child, (lambda port: False), fake_keeper
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                lp.run_case("linux", ["--ram", "12", "--ctx", "65536"] + opts, [], model, tmp, flag="--agent")
        except SystemExit:
            pass
        finally:
            mc.run_child, mc.port_busy, mc.warm_keeper = saved
        return got
    with env_kv():
        wr = warm_retry(["--fast=kv"])
    check(wr.get("tag", "").endswith("q8_0-q8_0") and (wr.get("before") or "").endswith("q8_0-q8_0") and wr.get("retried") and (wr.get("after") or "").endswith("f16-f16"),
          f"warm state: the name follows the f16 KV retry (start {wr.get('tag')}, before the retry {wr.get('before')}, after {wr.get('after')})")
    check(callable(wr.get("on_tag")), "warm state: the old-save cleanup runs with the final name, inside the keeper (after the retry)")

    # --- LAUNCHER-2025: the readiness name is pinned to the file of the launch; a replaced file, or one that cannot be identified after the KV retry, means no restore and no save ---
    def warm_swap(mode):
        got = {}
        saved = (mc.run_child, mc.port_busy, mc.warm_keeper, mc.model_identity)
        with open(model, "rb") as f_:
            orig = f_.read(1)          # the file is a huge sparse one: only its first byte is changed and put back
        real_mi = mc.model_identity
        def fake_keeper(*a_, **k_):
            got["tag"], got["fn"] = a_[3], k_.get("tag_fn")
        def fake_run_child(cmd, env, **kw):
            for _ in range(100):
                if "fn" in got:
                    break
                time.sleep(0.02)
            r = kw.get("kv_retry")
            if mode == "replace":          # another file of the same size under the same name: other content in the sampled header
                with open(model, "r+b") as f_:
                    f_.write(bytes([orig[0] ^ 0xFF]))
            elif mode == "unreadable":
                if r:
                    r()
                mc.model_identity = lambda m, c=None, k=None, v=None: ""
            got["after"] = got["fn"]() if got.get("fn") else None
            return 1
        mc.run_child, mc.port_busy, mc.warm_keeper = fake_run_child, (lambda port: False), fake_keeper
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                lp.run_case("linux", ["--ram", "12", "--ctx", "65536", "--fast=kv"], [], model, tmp, flag="--agent")
        except SystemExit:
            pass
        finally:
            mc.run_child, mc.port_busy, mc.warm_keeper, mc.model_identity = saved
            with open(model, "r+b") as f_:
                f_.write(orig)
        return got
    with env_kv():
        w_same, w_rep, w_unr = warm_swap("none"), warm_swap("replace"), warm_swap("unreadable")
    check(w_same.get("tag") and w_same.get("after") == w_same.get("tag"), f"warm state, nothing changed: the readiness name is the launch name ({w_same.get('tag')}, {w_same.get('after')})")
    check(w_rep.get("tag") and w_rep.get("after") == "", f"warm state, the model file replaced between launch and readiness: no name ({w_rep.get('after')!r})")
    check(w_unr.get("tag") and w_unr.get("after") == "", f"warm state, the file cannot be identified after the KV retry: no name, never the first one ({w_unr.get('after')!r})")
    calls_k = []
    saved_k = (mc.healthy, mc.http, mc.start_check_wait, mc.say)
    mc.healthy, mc.http, mc.start_check_wait, mc.say = (lambda port, key=None: True), (lambda *a_, **k_: (calls_k.append(a_), (200, "{}"))[1]), (lambda *a_, **k_: None), (lambda *a_, **k_: None)
    try:
        mc.warm_keeper(1, None, tmp, "t-q8_0-q8_0", tag_fn=lambda: "")
    finally:
        mc.healthy, mc.http, mc.start_check_wait, mc.say = saved_k
    check(calls_k == [], f"warm keeper: a tag_fn that gives no name restores and saves nothing ({calls_k})")
    src_w = lp.launcher_src.read_launcher_src() if hasattr(lp, "launcher_src") else open(os.path.join(HERE, "bin", "mcinc_warm.py"), encoding="utf-8").read()
    i_r = src_w.index("def restore():")
    check(0 < src_w.find("healthy(port, api_key)", i_r) < src_w.find("project_id_ok(slotdir, a.project)", i_r) < src_w.find("/slots/0?action=restore", i_r),
          "project restore: the identity is judged once the server is up (the f16 retry rewrites server.id), then the state is restored")
    # --- LAUNCHER-1984 F1: a split model with a part missing stops the launch and names the part; the complete set starts ---
    spl = os.path.join(tmp, "spl2"); os.makedirs(spl, exist_ok=True)
    for nm in ("gap-00001-of-00003.gguf", "gap-00003-of-00003.gguf"):
        if not os.path.lexists(os.path.join(spl, nm)):
            os.symlink(model, os.path.join(spl, nm))
    with env_kv():
        r_gap = lp.run_case("linux", ["--ram", "12", "--ctx", "65536"], [], os.path.join(spl, "gap-00001-of-00003.gguf"), tmp)
    check(r_gap["rc"] not in (0, None) and "gap-00002-of-00003.gguf" in r_gap["stderr"] and "not found next to it" in r_gap["stderr"],
          f"split model with part 2 missing: the launch stops and names the part ({r_gap['rc']}, {r_gap['stderr'][-200:]!r})")
    os.symlink(model, os.path.join(spl, "gap-00002-of-00003.gguf"))
    with env_kv():
        r_full = lp.run_case("linux", ["--ram", "12", "--ctx", "65536"], [], os.path.join(spl, "gap-00001-of-00003.gguf"), tmp)
    check("not found next to it" not in r_full["stderr"], "split model with every part: no missing-part stop")
    # --- LAUNCHER-1981 F1: a split model's warm states made under the old key (first shard only) are named once at the start, only when such files exist ---
    def split_start(old_file, split=True, fresh=True, days=None):
        import shutil as _sh2
        mdl = os.path.join(tmp, "spl", "sp-00001-of-00002.gguf") if split else model
        if split:
            os.makedirs(os.path.dirname(mdl), exist_ok=True)
            for nm in ("sp-00001-of-00002.gguf", "sp-00002-of-00002.gguf"):      # links: the synthetic model is a big sparse file, a copy would fill the disk
                if not os.path.lexists(os.path.join(tmp, "spl", nm)):
                    try:
                        os.symlink(model, os.path.join(tmp, "spl", nm))
                    except OSError:                  # Windows without the symlink right: a hard link is the same file, nothing copied
                        os.link(model, os.path.join(tmp, "spl", nm))
        slotdir = os.path.join(tmp, "cache", "slots", "agent")
        if fresh:
            _sh2.rmtree(slotdir, ignore_errors=True)
            _sh2.rmtree(os.path.join(tmp, "cache", "notes"), ignore_errors=True)      # the once-per-model marker lives in the launcher's own folder
        os.makedirs(slotdir, exist_ok=True)
        old_ident = mc.legacy_model_identity(mdl, 65536) if split else mc.model_identity(mdl, 65536)
        if old_file:
            open(os.path.join(slotdir, re.sub(r"[^A-Za-z0-9_-]", "_", f"{mc.default_alias(mdl)}-{old_ident}").rstrip("-_") + "-s0.bin"), "wb").write(b"x")
        said = []
        saved = (mc.run_child, mc.port_busy, mc.warm_keeper, mc.say)
        mc.run_child, mc.port_busy, mc.warm_keeper = (lambda cmd, env, **kw: 1), (lambda port: False), (lambda *a_, **k_: None)
        mc.say = lambda m, err=False: said.append(str(m))
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                lp.run_case("linux", ["--ram", "12", "--ctx", "65536"], [], mdl, tmp, flag="--agent",
                            call=(lambda: os.environ.update({"MOE_CACHE_SLOT_SAVE_DAYS": days})) if days is not None else None)      # run_case clears MOE_CACHE_* first and restores it after
        except SystemExit:
            pass
        finally:
            mc.run_child, mc.port_busy, mc.warm_keeper, mc.say = saved
        return [x for x in said if "older version" in x]
    import re
    with env_kv():
        s_yes, s_no, s_single = split_start(True), split_start(False), split_start(True, split=False)
    check(len(s_yes) == 1 and "split model" in s_yes[0] and "removed after 30 days" in s_yes[0], f"split model with an old-key warm state: one line says it is not reused ({s_yes})")
    check(not s_no and not s_single, f"no old-key file, or a single-file model: no line ({s_no}, {s_single})")
    # critic c303efb9 F1: the clause follows the days the cleanup really uses; F2: said once per split model (a marker next to the old files)
    with env_kv():
        s_d7, s_d0 = split_start(True, days="7"), split_start(True, days="0")
        s_off = split_start(True, days="off")
        s_first = split_start(True); s_again = split_start(True, fresh=False)
    check(len(s_d7) == 1 and "removed after 7 days" in s_d7[0], f"split model line: the clause says the number of days in use ({s_d7})")
    check(len(s_d0) == 1 and "removed" not in s_d0[0] and len(s_off) == 1 and "removed" not in s_off[0], f"split model line: cleanup off (0 / off): no removal promised ({s_d0}, {s_off})")
    check(len(s_first) == 1 and s_again == [], f"split model line: said once, not again at the next start ({len(s_first)}, {s_again})")
    check(not [n for n in os.listdir(os.path.join(tmp, "cache", "slots", "agent")) if n.endswith(".legacy-noted")] and os.listdir(os.path.join(tmp, "cache", "notes")),
          "split model line: the marker is in the launcher's own notes folder, never in the slot folder")
    # critic acc72d09 N1: when no old file is left the marker goes, so the line comes back if old files appear again
    with env_kv():
        s_gone = split_start(False, fresh=False)                 # same folder, the old file removed below by hand
    sdir = os.path.join(tmp, "cache", "slots", "agent")
    for n in os.listdir(sdir):
        os.remove(os.path.join(sdir, n))
    with env_kv():
        split_start(False, fresh=False)
        s_back = split_start(True, fresh=False)                  # the old file is back, the marker was removed
    check(len(s_back) == 1, f"split model line: comes back when old files reappear after they were gone ({s_back})")
    # critic e97fde4b N3: two slot folders, one model: each folder has its own marker; the clean one never removes the other's
    with env_kv():
        sa = split_start(True)                                    # folder "agent": the line, its marker written
        notes = os.path.join(tmp, "cache", "notes")
        m_agent = sorted(os.listdir(notes))
        other = os.path.join(tmp, "cache", "slots", "other")
        os.makedirs(other, exist_ok=True)
    def start_in(folder, with_old):
        said = []
        saved2 = (mc.run_child, mc.port_busy, mc.warm_keeper, mc.say)
        mc.run_child, mc.port_busy, mc.warm_keeper = (lambda cmd, env, **kw: 1), (lambda port: False), (lambda *a_, **k_: None)
        mc.say = lambda m, err=False: said.append(str(m))
        mdl = os.path.join(tmp, "spl", "sp-00001-of-00002.gguf")
        old_tag = re.sub(r"[^A-Za-z0-9_-]", "_", f"{mc.default_alias(mdl)}-{mc.legacy_model_identity(mdl, 65536)}").rstrip("-_")
        for n in os.listdir(folder):
            os.remove(os.path.join(folder, n))
        if with_old:
            open(os.path.join(folder, old_tag + "-s0.bin"), "wb").write(b"x")
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                lp.run_case("linux", ["--ram", "12", "--ctx", "65536"], ["--slot-save-path", folder], mdl, tmp, flag="--agent")
        except SystemExit:
            pass
        finally:
            mc.run_child, mc.port_busy, mc.warm_keeper, mc.say = saved2
        return [x for x in said if "older version" in x]
    with env_kv():
        o1 = start_in(other, True)                                # folder "other" has old files too: its own line, its own marker
        m_both = sorted(os.listdir(notes))
        o2 = start_in(other, True)                                # said once there
        for n in os.listdir(os.path.join(tmp, "cache", "slots", "agent")):
            os.remove(os.path.join(tmp, "cache", "slots", "agent", n))
        a_clean = split_start(False, fresh=False)                 # folder "agent" without old files: removes ITS marker only
        m_after = sorted(os.listdir(notes))
    check(len(sa) == 1 and len(o1) == 1 and o2 == [] and len(m_both) == len(m_agent) + 1,
          f"two slot folders, one model: each says it once and has its own marker ({len(sa)}, {len(o1)}, {o2}, {m_agent} -> {m_both})")
    # exactly the other folder's marker survives, and the cleaned folder's own marker is the one that went
    only_other = sorted(set(m_both) - set(m_agent))
    check(len(only_other) == 1 and m_after == only_other and not (set(m_agent) & set(m_after)),
          f"two slot folders: the folder with no old files removes only its own marker; the other folder's marker stays ({m_both} -> {m_after})")
    # the marker follows the folder, not how it is spelled (a trailing slash, a dotted path): one folder, one marker
    import hashlib as _hl
    _one = os.path.join(tmp, "cache", "slots", "agent")
    _id = lambda x: _hl.sha256(os.path.normcase(os.path.realpath(x)).encode()).hexdigest()[:12]
    _ids = {_id(x) for x in (_one, _one + os.sep, os.path.join(_one, "..", "agent"))}
    check(len(_ids) == 1, f"one slot folder spelled three ways is one marker id ({_ids})")
    # a case variant: one folder on Windows (normcase), two on Linux (the case is part of the name)
    _case = {_id(_one), _id(os.path.join(os.path.dirname(_one), "AGENT"))}
    check(len(_case) == (1 if os.name == "nt" else 2), f"a case variant of the folder name: {'one' if os.name == 'nt' else 'two'} marker id(s) here ({len(_case)})")
    # an upgrade that changes the id: the marker under the old id (sha256 of the real path, as the version before normcase wrote it) is removed, the new one is written
    _cased = os.path.join(tmp, "cache", "slots", "CaseDir"); os.makedirs(_cased, exist_ok=True)
    _real_nc = os.path.normcase
    _fold = lambda p_: os.path.join(os.path.dirname(p_), os.path.basename(p_).swapcase()) if os.path.basename(p_) == 'CaseDir' else _real_nc(p_)      # a folding of this folder's name that differs from none and from lower case; every other path is folded as before
    with env_kv():
        os.path.normcase = lambda p_: p_                          # no folding: the id is the old one, sha256(realpath), on every system: marker O
        try:
            start_in(_cased, True)
        finally:
            os.path.normcase = _real_nc
        _before = set(os.listdir(notes))
        os.path.normcase = _fold                                  # the new id B differs from O
        try:
            start_in(_cased, True)
        finally:
            os.path.normcase = _real_nc
        _after = set(os.listdir(notes))
    _gone, _new = sorted(_before - _after), sorted(_after - _before)
    check(len(_gone) == 1 and len(_new) == 1 and not (set(_gone) & _after), f"the id changed (normcase): the old marker is removed and the new one written ({_gone} -> {_new})")

    # --- LAUNCHER-1985 N2 / N3: the project restore thread against a fake server (mc.healthy, mc.http, mc.run_child patched): restored when the saved state's identity is
    #     the one the server runs with NOW, refused (and said) when it was saved with the other KV type, also after the f16 retry rewrote server.id ---
    import threading as _th, time as _time, shutil as _sh
    def project_restore(fast, saved_with, retry):
        """saved_with: "q8" or "f16": the identity the saved project file carries; retry: run kv_retry (the f16 command) before the server is healthy."""
        sd = os.path.join(tmp, "cache", "slots", "p")         # the project folder the launcher chooses (CACHE_DIR of launch_plan_test)
        _sh.rmtree(sd, ignore_errors=True); os.makedirs(sd)
        open(os.path.join(sd, "p.bin"), "wb").write(b"x")     # there before the launch: the restore thread only starts for a saved file
        box = {"sd": sd}
        other = mc.model_identity(model, 65536, "q8_0", "q8_0") if saved_with == "q8" else mc.model_identity(model, 65536, None, None)   # the identity the file was saved under
        open(os.path.join(sd, "p.bin.id"), "w", encoding="utf-8").write(other + "\n")       # there before the launch, as a real `project save` left it
        up, calls, said = _th.Event(), [], []
        saved = (mc.run_child, mc.port_busy, mc.healthy, mc.http, mc.start_check_wait, mc.say)
        def fake_run_child(cmd, env, **kw):
            r = kw.get("kv_retry")
            if retry and r:
                r()                                           # the f16 command: the launcher rewrites server.id
            up.set()
            end = _time.time() + 30                           # leaves at once when the restore or the refusal came; the long bound is for a slow runner (critic 375b533a N2)
            while _time.time() < end and not calls and not any("not restoring" in x for x in said):
                _time.sleep(0.02)
            return 1
        mc.run_child, mc.port_busy = fake_run_child, (lambda port: False)
        mc.healthy = lambda *a_, **k_: up.wait(30)
        mc.http = lambda url, *a_, **k_: (calls.append(url), (200, "{}"))[1]
        mc.start_check_wait = lambda *a_, **k_: None
        mc.say = lambda m, err=False: said.append(str(m))
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                try:
                    lp.run_case("linux", ["--ram", "12", "--ctx", "65536", "--project", "p"] + fast, [], model, tmp, flag="--agent")
                except SystemExit:
                    pass
        finally:
            mc.run_child, mc.port_busy, mc.healthy, mc.http, mc.start_check_wait, mc.say = saved
        _sh.rmtree(sd, ignore_errors=True)
        return [c for c in calls if "action=restore" in c], [x for x in said if "not restoring" in x]
    with env_kv():
        r_ok, m_ok = project_restore(["--fast=kv"], "q8", False)
        r_x1, m_x1 = project_restore(["--fast=kv"], "q8", True)
        r_x2, m_x2 = project_restore(["--fast=kv"], "f16", True)
        r_f, m_f = project_restore([], "f16", False)
        r_x3, m_x3 = project_restore([], "q8", False)
    check(len(r_ok) == 1 and not m_ok, f"project restore: a q8_0 state on a q8_0 server is restored ({r_ok}, {m_ok})")
    check(not r_x1 and len(m_x1) == 1, f"project restore: after the f16 retry a state saved with q8_0 is NOT restored, and it is said ({r_x1}, {m_x1})")
    check(len(r_x2) == 1 and not m_x2, f"project restore: after the f16 retry a state saved with f16 is restored ({r_x2}, {m_x2})")
    check(len(r_f) == 1 and not m_f, f"project restore: an f16 state on an f16 server is restored ({r_f}, {m_f})")
    check(not r_x3 and len(m_x3) == 1, f"project restore: a q8_0 state is not restored into an f16 server ({r_x3}, {m_x3})")

    # --- plan file: the kv_type row names the environment ---
    def kv_row(extra):
        import re
        m = re.search(r'"setting": "kv_type"[^}]*', lp.run_case("linux", ["--ram", "12", "--ctx", "65536"], extra, model, tmp, flag="--plan-json")["stdout"])
        return m.group(0) if m else None
    with env_kv():
        r0 = kv_row([])
    with env_kv("q4_0", "q4_0"):
        r4 = kv_row([])
    check(r0 is not None and r4 is not None and "f16" in str(r0) and "q4_0/q4_0" in str(r4) and "LLAMA_ARG_CACHE_TYPE" in str(r4),
          f"plan file: kv_type f16 without types; q4_0/q4_0 from the environment, named so ({r0}, {r4})")
sys.exit(1 if fails else 0)
