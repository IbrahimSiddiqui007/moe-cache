#!/usr/bin/env python3
"""TOOLS-1419: rules written twice (launcher in Python, plugin in C++) give the same answer for every row of tests/rules_fixtures.tsv, so a change on one side
fails here until the other side and the table follow. The C++ side is the plugin's own headers, built by tests/rules_parity.cpp (needs g++; without it the C++
half is skipped, which is a failure in CI).   python3 tests/rules_parity_test.py"""
import os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def unescape(s):
    out, i = "", 0
    esc = {"t": "\t", "n": "\n", "v": "\v", "f": "\f", "r": "\r", "\\": "\\"}
    while i < len(s):
        if s[i] == "\\":
            out += esc[s[i + 1]]; i += 2
        else:
            out += s[i]; i += 1
    return out

def value(s):
    return None if s == "<unset>" else "" if s == "<empty>" else unescape(s)

def number(v, hi):
    if v is None:
        return "typo"
    try:
        x = float(mc.leading_number(v, hi))
    except ValueError:
        return "typo"
    return "%.17g" % (x if x else 0.0)

def ramcap(v, total):
    old = os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
    total_fn, say = mc.mem_total, mc.say
    try:
        if v is not None:
            os.environ["MOE_CACHE_MAX_RAM_GB"] = v
        mc.mem_total, mc.say = (lambda: total or None), (lambda *a, **k: None)
        c = mc.mem_cap()
        return "off" if c is None else str(int(c))
    finally:
        mc.mem_total, mc.say = total_fn, say
        os.environ.pop("MOE_CACHE_MAX_RAM_GB", None)
        if old is not None:
            os.environ["MOE_CACHE_MAX_RAM_GB"] = old

def api(v):
    try:
        major, minor = (int(x) for x in v.split(".")[:2])
    except (ValueError, AttributeError):
        return "-"
    return mc.ggml_api_of(major, minor) or "-"

on_off = lambda b: "on" if b else "off"
PY = {
    "api": api,
    "number": lambda v: number(v, 1e9),
    "gib": lambda v: number(v, 1048576),
    "prefetch": lambda v: on_off(mc._prefetch_switch_on(v)),
    "offload": lambda v: on_off(mc.prompt_offload_wanted(v)),
    "pack": lambda v: on_off(mc.pack_wanted(v)),
    "view": lambda v: on_off(mc.view_switch_on(v)),
    "chunks": lambda v: "whole" if mc.gpu_chunks_off([] if v is None else [("MOE_CACHE_GPU_CHUNKS", v)]) else "split",
}

os.environ.pop("MOE_CACHE_GPU_CHUNKS", None)
rows = []
for n, line in enumerate(open(os.path.join(HERE, "tests", "rules_fixtures.tsv"), encoding="utf-8"), 1):
    line = line.rstrip("\n")
    if not line or line.startswith("#"):
        continue
    f = line.split("\t")
    # an input may itself be a lone blank, so split on real tabs only
    if len(f) not in (4, 5):
        check(False, f"line {n}: 4 or 5 tab-separated columns")
        continue
    rule, text, want_py, want_cpp = f[:4]
    why = f[4] if len(f) == 5 else ""
    total = None
    if rule == "ramcap":
        text, total = text.rsplit("|", 1)
        total = int(total)
    rows.append((n, rule, text, total, want_py, want_cpp, why))
    if want_py != want_cpp and not why.startswith("known: "):
        check(False, f"line {n}: different answers need a 'known: ...' reason")

bad = []
for n, rule, text, total, want_py, _, _ in rows:
    got = ramcap(value(text), total) if rule == "ramcap" else PY[rule](value(text))
    if got != want_py:
        bad.append(f"line {n} {rule} {text!r}: launcher says {got}, table says {want_py}")
check(not bad, f"launcher: {len(rows)} rows as the table says" + "".join("\n         " + b for b in bad))

gxx = shutil.which("g++")
if not gxx:
    check(not os.environ.get("CI"), "no g++: the plugin half was not checked (CI needs it)")
else:
    with tempfile.TemporaryDirectory() as t:
        exe = os.path.join(t, "rules_parity")
        subprocess.run([gxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-I" + os.path.join(HERE, "src"), os.path.join(HERE, "tests", "rules_parity.cpp"), "-o", exe], check=True)
        ask = "".join(f"{rule} {'unset' if text == '<unset>' else 'set'} {(value(text) or '').encode().hex()} {total if total is not None else 0}\n" for _, rule, text, total, _, _, _ in rows)
        got = subprocess.run([exe], input=ask, capture_output=True, text=True, check=True).stdout.splitlines()
    bad = [f"line {r[0]} {r[1]} {r[2]!r}: plugin says {g}, table says {r[5]}" for r, g in zip(rows, got) if g != r[5]]
    check(len(got) == len(rows) and not bad, f"plugin: {len(rows)} rows as the table says" + "".join("\n         " + b for b in bad))
    # the plugin really compiles these headers (not a copy of the rules)
    plugin = open(os.path.join(HERE, "src", "moe_cache_plugin.cpp"), encoding="utf-8").read()
    for h in ("mc_api_pick.h", "mc_args.h", "mc_env.h", "mc_prompt_offload.h", "mc_ramcap.h"):
        check(f'#include "{h}"' in plugin, f"the plugin includes {h}")
    src = "".join(open(os.path.join(HERE, "src", x), encoding="utf-8").read() for x in ("mc_common.inl", "mc_backend.inl", "mc_state.inl", "mc_state_pack.inl", "mc_buffer.inl"))
    for call in ("mcram::cap_of(", "mcenv::gpu_chunks_value(", "mcenv::pack_value(", "mcenv::view_value(", "mcpo::threshold("):
        check(call in src, f"the plugin calls {call})")

# D7: a MOE_CACHE_RAM_GIB the plugin cannot read does not switch the launcher's RAM sizing off
said = []
say = mc.say
mc.say = lambda m, **k: said.append(m)
mc._SAID_ONCE.discard("ram_gib_typo")
check(mc.env_ram_gib({"MOE_CACHE_RAM_GIB": "20G"}) is None and mc.env_ram_gib({"MOE_CACHE_RAM_GIB": "20G"}) is None and len(said) == 1 and "'20G'" in said[0],
      "a typo counts as unset and is named once")
check(mc.env_ram_gib({"MOE_CACHE_RAM_GIB": "20"}) == "20" and mc.env_ram_gib({}) is None and mc.env_ram_gib({"MOE_CACHE_RAM_GIB": "0"}) == "0", "a number (also 0) is the user's value, unset is None")
mc.say = say
sys.exit(1 if fails else 0)
