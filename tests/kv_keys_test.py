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

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(model)
    ls = os.path.join(tmp, LS); open(ls, "w").close()

    # --- auto-tune stored-pick key: K and V; the same limits as before when no type is set, or when K == V ---
    class Stop(Exception):
        pass
    def limits_of(cmd):
        got = {}
        real = at.key_parts
        def spy(*args, **kw):
            got["limits"] = dict(args[6]) if len(args) > 6 else dict(kw.get("limits") or {})
            raise Stop
        at.key_parts = spy
        a = types.SimpleNamespace(exact=False, stock=False, retune=False, agent=False, project=None, ub="auto", n_cpu_moe=None, hybrid=False, port=8080, autotune_probe=False)
        saved_cd = mc.CACHE_DIR
        mc.CACHE_DIR = os.path.join(tmp, "cache")
        try:
            mc.autotune_stage(a, ["--dry"], [LS, "-m", model, "-c", "65536"] + cmd, [], [], model, 65536, ls, lp.FakeMachine(tmp), "plugin", 40, say_fn=lambda t, err=False: None)
        except Stop:
            pass
        finally:
            at.key_parts, mc.CACHE_DIR = real, saved_cd
        return {k: v for k, v in got.get("limits", {}).items() if k in ("ctk", "ctv")}
    with env_kv():
        l_none, l_q8, l_mix = limits_of([]), limits_of(["-ctk", "q8_0", "-ctv", "q8_0"]), limits_of(["-ctk", "q8_0", "-ctv", "q4_0"])
    with env_kv("q4_0", "q4_0"):
        l_env = limits_of([])
    check(l_none == {} and l_q8 == {"ctk": "q8_0"}, f"pick key: no type -> no KV entry, q8_0 / q8_0 -> ctk only: the keys stored before still match ({l_none}, {l_q8})")
    check(l_mix == {"ctk": "q8_0", "ctv": "q4_0"}, f"pick key: K q8_0 / V q4_0 is its own key (was the same as q8_0 / q8_0) ({l_mix})")
    check(l_env == {"ctk": "q4_0"} and l_env != l_none, f"pick key: LLAMA_ARG_CACHE_TYPE q4_0 is its own key (was the f16 one) ({l_env})")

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
