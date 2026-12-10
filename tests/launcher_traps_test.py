#!/usr/bin/env python3
"""LAUNCHER-1464 (owner R22: silent defaults are bugs): the launcher says what it sets where plain llama-server would do otherwise.
  trap 13: a LLAMA_ARG_* variable that a launcher flag overrides, or that the plan does not count, gets a WARNING; every flag of a default command is
           mapped to its LLAMA_ARG_* name or listed as having none (so the mapping cannot rot when a flag is added).
  trap 14: the default context (8192, 65536 with --agent) and -fa on are said at start; a context of yours is not repeated as a default.
  trap 15: agent configs say "reasoning" from the model's template and the output cap is said.
Model-free: the synthetic GGUF and fake machines of launch_plan_test, dry-runs only."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "planner"), os.path.join(HERE, "bin")]
import launch_plan_test as lp   # noqa: E402
import moe_cache as mc          # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def cmd_of(r):
    return next((l for l in (r["stdout"] + r["stderr"]).split("\n") if " -m " in l and "llama-server" in l), "")


# --- trap 13: the line builder ---
lines = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "-c", "8192", "-ctk", "f16"],
                               {"LLAMA_ARG_CACHE_TYPE_K": "q8_0", "LLAMA_ARG_REPACK": "1", "LLAMA_ARG_HOST": "0.0.0.0", "PATH": "/bin"})
check(len(lines) == 2 and "LLAMA_ARG_CACHE_TYPE_K=q8_0" in lines[0] and "-ctk f16" in lines[0] and "NOT used" in lines[0],
      "an env setting a launcher flag overrides: named with the flag that wins")
check("LLAMA_ARG_REPACK=1" in lines[1] and "do not count it" in lines[1], "an env setting the plan does not see: said")
check(mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf"], {"LLAMA_ARG_HOST": "0.0.0.0", "LLAMA_ARG_LOG_VERBOSITY": "3"}) == [], "host and logging settings: no warning")
check(mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf"], {}) == [], "nothing set: no line")
check(mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf"], {"LLAMA_ARG_TOP_P": "0.9", "LLAMA_ARG_REASONING": "on"}) == [],
      "third critic 1: sampling / thinking variables are read by the launcher (sampling_args): no warning")
_l = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "--jinja", "-fa", "on"], {"LLAMA_ARG_JINJA": "0"})
check(len(_l) == 1 and _l[0].endswith("-- --jinja)") and "VALUE" not in _l[0], f"third critic 2: a switch gets no VALUE in the advice [{_l}]")
# llama.cpp reads LLAMA_ARG_NO_<X> only for a switch with a --no- twin (common/arg.cpp get_value_from_env): --jinja yes; -fa and --host no
_l = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "--jinja"], {"LLAMA_ARG_NO_JINJA": "1"})
check(len(_l) == 1 and "LLAMA_ARG_NO_JINJA=1" in _l[0] and "--jinja" in _l[0] and "NOT used" in _l[0], f"critic 12: LLAMA_ARG_NO_JINJA is matched to the --jinja the launcher passes [{_l}]")
_l = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "--host", "0.0.0.0"], {"LLAMA_ARG_NO_HOST": "1"})
check(len(_l) == 1 and "NOT used" not in _l[0] and "do not count it" in _l[0], f"2nd critic 1: LLAMA_ARG_NO_HOST is --no-host's own variable, not a negated --host [{_l}]")
_l = mc.llama_arg_env_lines(["llama-server", "-m", "m.gguf", "-fa", "on"], {"LLAMA_ARG_NO_FLASH_ATTN": "1"})
check(len(_l) == 1 and "NOT used" not in _l[0], f"2nd critic 1: -fa has no negated variable: LLAMA_ARG_NO_FLASH_ATTN is not tied to -fa [{_l}]")

with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "synthetic-moe.gguf")
    lp.make_synthetic_model(m)

    # every flag of the default commands is mapped (or listed as having no environment name)
    known = {f for fl in mc.LLAMA_ARG_ENV for f in fl} | mc.LLAMA_ARG_NO_ENV
    for opts in (["--ctx", "65536"], ["--ctx", "8192"], ["--agent"], ["--ctx", "65536", "--exact"], ["--ctx", "65536", "--stock"]):
        r = lp.run_case("linux", ["--ram", "12"] + opts, [], m, t)
        toks = cmd_of(r).split()
        flags = {x.split("=", 1)[0] for x in toks if x.startswith("-") and not x.lstrip("-").replace(".", "").isdigit()}
        missing = sorted(flags - known)
        check(r["rc"] == 0 and toks and not missing, f"{' '.join(opts)}: every flag of the command has a LLAMA_ARG_* name or is listed without one (missing: {missing})")

    # LAUNCHER-1464 follow-up (R22): every flag of the launcher's own commands that is followed by a value is in LLAMA_VALUE_FLAGS (llama-server
    # has no positional words), so arg_after's flag/value split cannot rot when a flag is added
    for opts in (["--ctx", "65536"], ["--agent"], ["--ctx", "65536", "--exact"], ["--ctx", "65536", "--stock"]):
        toks = cmd_of(lp.run_case("linux", ["--ram", "12"] + opts, [], m, t)).split()
        toks = toks[next((k for k, x in enumerate(toks) if x.endswith("llama-server")), 0) + 1:]
        bad = sorted({x for k, x in enumerate(toks[:-1]) if x.startswith("-") and not x.lstrip("-").replace(".", "").isdigit()
                      and not (toks[k + 1].startswith("-") and not toks[k + 1].lstrip("-").replace(".", "").isdigit()) and x not in mc.LLAMA_VALUE_FLAGS})
        check(toks and not bad, f"{' '.join(opts)}: every flag with a value is in LLAMA_VALUE_FLAGS (missing: {bad})")
    r = lp.run_case("linux", ["--ram", "12"], ["--alias", "-c", "-c", "4096"], m, t)
    check("--alias -c" in cmd_of(r) and "-c 4096" in cmd_of(r) and "context 4096 from the flags" in r["stdout"] + r["stderr"],
          "follow-up: --alias -c -c 4096: the alias '-c' is kept and the real -c 4096 is adopted")

    # a setting in the environment that the launcher overrides is said, at the real start path's dry run
    os_env = dict(os.environ)
    try:
        os.environ["LLAMA_ARG_CTX_SIZE"] = "4096"
        r = lp.run_case("linux", ["--ram", "12", "--ctx", "65536"], [], m, t, call=lambda: os.environ.__setitem__("LLAMA_ARG_CTX_SIZE", "4096"))
        out = r["stdout"] + r["stderr"]
        check("LLAMA_ARG_CTX_SIZE=4096 is set" in out and "NOT used" in out, "LLAMA_ARG_CTX_SIZE set: the dry run warns that -c wins")
    finally:
        os.environ.clear(); os.environ.update(os_env)

    # --- trap 14: the default context and -fa are said ---
    r = lp.run_case("linux", ["--ram", "12"], [], m, t)
    out = r["stdout"] + r["stderr"]
    check("context 8192 tokens (the launcher's default;" in out, "no --ctx: the 8192 default is said")
    check("flash attention on (-fa on;" in out, "-fa on is said")
    r = lp.run_case("linux", ["--ram", "12", "--agent"], [], m, t)
    check("context 65536 tokens (the launcher's default for --agent" in r["stdout"] + r["stderr"], "--agent without --ctx: the 65536 default is said")
    r = lp.run_case("linux", ["--ram", "12", "--ctx", "16384"], [], m, t)
    check("the launcher's default" not in r["stdout"] + r["stderr"], "your own --ctx: not called a default")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "0"], m, t)
    _own = mc.model_train_ctx(m)
    check("the launcher's default" not in r["stdout"] + r["stderr"], "2nd critic 3: your -c 0 (the model's own context): not called the launcher's default")
    check(_own and f"-c 0 = the model's own context: {_own} tokens" in r["stdout"] + r["stderr"] and f"-c {_own}" in cmd_of(r) and " -c 0" not in cmd_of(r),
          f"third critic 4: -c 0 is planned and passed at the GGUF's own context ({_own})")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "0", "-c", "8192"], m, t)
    check("own context" not in r["stdout"] + r["stderr"] and "-c 8192" in cmd_of(r) and " -c 0" not in cmd_of(r) and f"-c {_own}" not in cmd_of(r),
          "fourth critic F1: -c 0 -c 8192 is 8192 (llama-server takes the last -c)")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "8192", "-c", "0"], m, t)
    check(f"-c {_own}" in cmd_of(r) and "-c 8192" not in cmd_of(r) and "from the flags after '--'" not in r["stdout"] + r["stderr"],
          "fourth critic F1/F2: -c 8192 -c 0 is the model's own context, said once")
    _mtc = mc.model_train_ctx
    try:
        mc.model_train_ctx = lambda model: None
        r = lp.run_case("linux", ["--ram", "12"], ["-c", "0"], m, t)
    finally:
        mc.model_train_ctx = _mtc
    check("WARNING: -c 0 asks for the model's own context, which could not be read" in r["stdout"] + r["stderr"], "fourth critic gap: unreadable context -> WARNING")
    try:
        mc.model_train_ctx = lambda model: None
        r = lp.run_case("linux", ["--ram", "12"], ["-c", "4096", "-c", "0"], m, t)
    finally:
        mc.model_train_ctx = _mtc
    _o = r["stdout"] + r["stderr"]
    check("the memory plan uses 8192 tokens" in _o and "context 4096 from the flags" not in _o and "-c 8192" in cmd_of(r),
          "fifth critic F1: -c 4096 -c 0 with an unreadable context: the earlier 4096 is not planned, the WARNING names the plan's number")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "00"], m, t)
    check(f"-c {_own}" in cmd_of(r) and "-c 00 = the model's own context" in r["stdout"] + r["stderr"], "fifth critic F2: -c 00 is 0 (as llama.cpp's stoi reads it)")
    for _z in ("+0", "-0"):
        r = lp.run_case("linux", ["--ram", "12"], ["-c", _z], m, t)
        check(f"-c {_own}" in cmd_of(r) and f"-c {_z} = the model's own context" in r["stdout"] + r["stderr"], f"sixth critic F1: -c {_z} is 0")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "foo", "-c", "8192"], m, t)
    check("-c foo" in cmd_of(r), "sixth critic F3: an earlier -c foo stays for llama-server to refuse (it would not start without the launcher either)")
    r = lp.run_case("linux", ["--ram", "12"], ["-c", "8192", "-c"], m, t)
    _t = cmd_of(r).split(); _i = [k for k, x in enumerate(_t) if x == "-c"]
    check(len(_i) == 2 and _t[_i[0] + 1] == "8192" and (_i[1] + 1 == len(_t) or not _t[_i[1] + 1].lstrip("+-").isdigit()), "fifth critic F4: a trailing -c with no value is kept for llama-server to report")
    r = lp.run_case("linux", ["--ram", "12", "--ctx", "8192"], ["-nopo"], m, t)
    check(r["rc"] == 0 and "-nopo" not in cmd_of(r).split() and "--no-op-offload" in cmd_of(r) and "-nopo is not a llama.cpp flag" in r["stdout"] + r["stderr"],
          "2nd critic 2: -nopo (not a llama.cpp flag) is passed as --no-op-offload and said")
    r = lp.run_case("linux", ["--ram", "12", "--ctx", "16384"], ["-fa", "off"], m, t)
    check("flash attention on" not in r["stdout"] + r["stderr"] and "-fa off" in cmd_of(r), "your own -fa off: kept, and no -fa on line")

# --- LAUNCHER-1464 follow-up (R22): a flag that is another flag's value ---
check(mc.arg_after(["--alias", "-c", "8192"], "-c") is None and mc.arg_after(["--alias", "x", "-c", "8192"], "-c") == "8192", "arg_after: --alias -c is a value, not -c")
check(mc.arg_after(["--alias", "--alias", "-c", "5"], "-c") == "5", "arg_after: --alias --alias -c 5: the second --alias is the value, -c is a flag")
check(mc.adopt_user_flags(["--alias", "-c", "8192"]) == ({}, ["--alias", "-c", "8192"]), "adopt_user_flags: --alias -c 8192 is not a context")
check(mc.flag_positions(["--jinja", "-c", "1"]) == {0, 1}, "flag_positions: a switch (--jinja) takes no value")

# --- trap 15: agent configs ---
rows = mc.model_rows("http://127.0.0.1:8080/v1", ["m"], 65536, "k", reasoning=True)
check(rows["models"][0]["reasoning"] is True and rows["models"][0]["maxTokens"] == 16384, "a thinking model: reasoning true; the cap is a quarter of the context")
check(mc.model_rows("u", ["m"], 65536, "k")["models"][0]["reasoning"] is False, "default (template unknown or not thinking): reasoning false")
ln = mc.agent_limits_line(65536)
check("16384 tokens" in ln and "57344-token window" in ln and "is cut" in ln, f"the limits line names the cap and the window [{ln[:80]}...]")
_http = mc.http
try:
    mc.http = lambda url, api_key=None, **k: (200, '{"chat_template": "{% if enable_thinking %}<think>{% endif %}"}')
    check(mc.server_thinks("http://x") is True, "a template with enable_thinking: thinks")
    mc.http = lambda url, api_key=None, **k: (200, '{"chat_template": "{{ messages }}"}')
    check(mc.server_thinks("http://x") is False, "a plain template: does not think")
    mc.http = lambda url, api_key=None, **k: (500, "")
    check(mc.server_thinks("http://x") is None, "no /props: unknown")
finally:
    mc.http = _http

print(f"\n{len(fails)} failed" if fails else "\nlauncher traps: all passed")
sys.exit(1 if fails else 0)
