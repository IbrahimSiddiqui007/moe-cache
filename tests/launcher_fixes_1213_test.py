#!/usr/bin/env python3
"""Launcher bug batch 2026-12-13 (R22): one section per ledger row, model-free (fake runners, temp folders).
   python3 tests/launcher_fixes_1213_test.py"""
import contextlib, io, os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

TMP = tempfile.mkdtemp(prefix="moe-fixes1213-")
mc.CACHE_DIR = os.path.join(TMP, "cache")
bad = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        bad.append(what)
def quiet(fn, *a, **k):
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
        r = fn(*a, **k)
    return r, o.getvalue() + e.getvalue()

# ---- LAUNCHER-1471: a --list-devices probe that crashes at exit after listing its devices ----
DEVS = "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7001 MiB free)\n"
def fake_run(rc, text=DEVS):
    return lambda cmd, **kw: types.SimpleNamespace(returncode=rc, stdout=text, stderr="")
saved = mc.subprocess.run
try:
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear()
    mc.subprocess.run = fake_run(-11)
    t, out = quiet(mc.list_devices, "/x/llama-server")
    check("Vulkan0" in t and "crashed while exiting (signal 11)" in out and "list is complete and is used" in out, "1471: a probe killed by SIGSEGV after the list: the list is used and one line says why")
    mc._LIST_DEVICES_CACHE.clear()
    t, out = quiet(mc.list_devices, "/x/llama-server")
    check("crashed while exiting" not in out, "1471: the line is printed once per llama-server, not at every stage")
    for rc in (0, 1):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(rc)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("crashed" not in out, f"1471: exit code {rc} is not a crash")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(3221225477)
    t, out = quiet(mc.list_devices, "/x/ls")
    check("exit code 0xC0000005" in out, "1471: a Windows access violation code is named in hex")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(-11, "ggml_vulkan: no devices\n")
    t, out = quiet(mc.list_devices, "/x/ls")
    check("crashed" not in out, "1471: a crash with no device line printed is a different problem: no claim that the list is complete")
    for rc in (3221225786, -1073741510):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(rc)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("crashed" not in out, f"1471 L1: {rc} is STATUS_CONTROL_C_EXIT (Ctrl-C), not a crash")
    mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(-1073741819)
    t, out = quiet(mc.list_devices, "/x/ls")
    check("0xC0000005" in out and "signal" not in out, "1471 L1: a signed NTSTATUS code is labelled in hex, never as a signal number")
    for rc in (-2, -9):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(rc)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("crashed" not in out, f"1471 round 2 L4: {rc} (Ctrl-C / kill) is not a driver crash")
    for txt in ("warning: failed to load something\n", "error: vkCreateInstance failed\n", "Note: x\n", "Available devices:\n"):
        mc._LIST_DEVICES_CACHE.clear(); mc._LIST_DEVICES_CRASH_SHOWN.clear(); mc.subprocess.run = fake_run(-11, txt)
        t, out = quiet(mc.list_devices, "/x/ls")
        check("listed the devices" not in out, f"1471 M1: a crash after only {txt.strip()!r} is no complete device list (no claim)")
finally:
    mc.subprocess.run = saved

# ---- critic c4ea6270 M2: the draft model's own memory reads the same draft model as the MTP decision (config.ini, environment, command line) ----
sys.path.insert(0, os.path.join(HERE, "tests"))
D = os.path.join(TMP, "draft.gguf"); open(D, "wb").write(b"GGUF")
A = types.SimpleNamespace(mtp=None)
saved_env = {k: os.environ.get(k) for k in ("LLAMA_ARG_SPEC_DRAFT_MODEL", "LLAMA_ARG_SPEC_DRAFT_HF_REPO", "HOME", "USERPROFILE", "XDG_CONFIG_HOME", "APPDATA", "LLAMA_CACHE", "HF_HOME", "HF_HUB_CACHE")}
for k in ("LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_CACHE", "HF_HOME", "HF_HUB_CACHE"):
    os.environ.pop(k, None)
for k in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME"):
    os.environ[k] = os.path.join(TMP, "h-" + k)
old_cfg = mc.LLAMA_SYSTEM_CONFIG; mc.LLAMA_SYSTEM_CONFIG = os.path.join(TMP, "none.ini")
try:
    os.environ["LLAMA_ARG_SPEC_DRAFT_MODEL"] = D
    sp = mc.user_draft_spec(A, [], "/m/model.gguf")
    check(sp and sp["path"] == D, "M2: a draft model given only by LLAMA_ARG_SPEC_DRAFT_MODEL is sized")
    sp = mc.user_draft_spec(A, ["-md", os.path.join(TMP, "cli.gguf")], "/m/model.gguf")
    check(sp and sp["path"].endswith("cli.gguf"), "M2: the command line replaces the environment")
    del os.environ["LLAMA_ARG_SPEC_DRAFT_MODEL"]
    check(mc.user_draft_spec(A, [], "/m/model.gguf") is None, "M2: no draft anywhere: none")
    cfgp = mc.llama_config_ini_paths(os.environ)[-1]; os.makedirs(os.path.dirname(cfgp), exist_ok=True)
    open(cfgp, "w").write("[*]\nmd = " + D + "\n")
    sp = mc.user_draft_spec(A, [], "/m/model.gguf")
    check(sp and sp["path"] == D, "M2: a draft model from config.ini is sized")
    os.remove(cfgp)
    snap = os.path.join(mc.hf_cache_base(os.environ), "models--acme--dr", "snapshots", "abc"); os.makedirs(snap)
    open(os.path.join(snap, "dr-Q4_K_M.gguf"), "wb").write(b"GGUF")
    sp = mc.user_draft_spec(A, ["-hfd", "acme/dr:Q4_K_M"], "/m/model.gguf")
    check(sp and sp["path"].endswith("dr-Q4_K_M.gguf"), "M2: a downloaded -hfd draft is sized from its cached file")
    check(mc.user_draft_spec(A, ["-hfd", "acme/other"], "/m/model.gguf") is None, "M2: a draft repo not downloaded yet cannot be sized: none")
    # critic 1b730f7e M1: the file llama-server picks from a cached draft repo (download.cpp find_best_model / find_best_sibling), not the first by name
    def mkrepo(name, files):
        sn = os.path.join(mc.hf_cache_base(os.environ), "models--" + name.replace("/", "--"), "snapshots", "abc")
        for f in files:
            os.makedirs(os.path.dirname(os.path.join(sn, f)), exist_ok=True); open(os.path.join(sn, f), "wb").write(b"GGUF")
        return sn
    def pick(spec, md=None, types=()):
        path, kind = mc.hf_draft_cached(spec, os.environ, md, types)
        return [os.path.relpath(path, mc.hf_cache_base(os.environ)).split("snapshots/abc/")[-1] if path else None, kind]
    mkrepo("a/b", ["B-BF16.gguf", "B-Q4_K_M.gguf"])
    check(pick("a/b")[0] == "B-Q4_K_M.gguf", "M1: no tag: Q4_K_M before the first name (the server loads Q4_K_M, not BF16)")
    mkrepo("a/c", ["C-Q4_K_M.gguf", "C-Q8_0.gguf"])
    check(pick("a/c:Q4_K")[0] is None, "M1: a tag is a whole token: Q4_K does not match Q4_K_M")
    check(pick("a/c:q8_0")[0] == "C-Q8_0.gguf", "M1: the tag matches in any case")
    mkrepo("a/d", ["D-Q4_K_M.gguf", "mtp-D-Q8_0.gguf"])
    check(pick("a/d") == ["mtp-D-Q8_0.gguf", "mtp"], "M1: a repo with an mtp- sidecar resolves to the sidecar when no type is given")
    check(pick("a/d", None, ["draft-mtp"])[1] == "mtp" and pick("a/d", None, ["draft-dflash"]) == ["D-Q4_K_M.gguf", ""], "M1: a sidecar only when its type is asked (or no type at all)")
    check(pick("a/d", "D-Q4_K_M.gguf")[0] == "D-Q4_K_M.gguf" and pick("a/d", "D-Q4_K_M.gguf")[1] == "", "M1: -md names the file: no sidecar resolution")
    mkrepo("a/e", ["E-imatrix.gguf", "E-F16.gguf", "E-Q8_0-00002-of-00002.gguf", "E-Q8_0-00001-of-00002.gguf"])
    check(pick("a/e")[0] == "E-Q8_0-00001-of-00002.gguf", "M1: imatrix is no model; Q8_0 after Q4_K_M; a split model resolves to part 1")
    mkrepo("a/f", ["z-F16.gguf", "a-F32.gguf"])
    check(pick("a/f")[0] == "a-F32.gguf", "M1: no Q4_K_M or Q8_0: the first model file")
    # the MTP decision uses the same pick
    mkrepo("a/g", ["G-Q4_K_M.gguf"])
    check(mc.mtp_in_args(["-hfd", "a/d"], dict(os.environ)) is True and mc.mtp_in_args(["-hfd", "a/d", "--spec-type", "draft-dflash"], dict(os.environ)) is False,
          "M1: mtp_in_args: an mtp- sidecar in the draft repo means MTP; an explicit other type does not")
    # L2: -md names the exact repo path (download.cpp: f.path == hf_file)
    mkrepo("acme/dr", ["sub/x.gguf", "other/x.gguf"])
    check(pick("acme/dr", "sub/x.gguf")[0] == "sub/x.gguf" and pick("acme/dr", "x.gguf")[0] is None, "L2: -md must be the exact repo path; a bare name at the wrong depth does not match")
    # L1 / L3: a draft that cannot be sized is said; the line names the missing file of a downloaded repo
    mc._MTP_NOTE_SHOWN.clear()
    _, msg = quiet(mc.mtp_in_args, ["--spec-type", "draft-simple", "-hfd", "acme/nothere"])
    check("not downloaded yet" in msg, "L1: a --spec-type does not hide that a -hfd repo is not downloaded")
    mc._MTP_NOTE_SHOWN.clear()
    _, msg = quiet(mc.user_draft_spec, A, ["-hfd", "acme/nothere2"], "/m/model.gguf")
    check("not downloaded yet" in msg, "L1: user_draft_spec says it too")
    mc._MTP_NOTE_SHOWN.clear()
    _, msg = quiet(mc.mtp_in_args, ["-hfd", "acme/dr", "-md", "missing.gguf"])
    check("file missing.gguf of draft repo acme/dr is not in the cache" in msg and "not downloaded yet" not in msg, "L3 (round 1): the line names the missing file of a downloaded repo")
    # L3 (round 2): an empty LLAMA_ARG_SPEC_DRAFT_MODEL= replaces a config.ini draft
    open(cfgp, "w").write("md = " + D + "\n")
    check(mc.user_draft_spec(A, [], "/m/model.gguf")["path"] == D, "config.ini draft is read")
    os.environ["LLAMA_ARG_SPEC_DRAFT_MODEL"] = ""
    check(mc.user_draft_spec(A, [], "/m/model.gguf") is None, "L3: the variable set but empty replaces the config.ini draft, as on the server")
    del os.environ["LLAMA_ARG_SPEC_DRAFT_MODEL"]; os.remove(cfgp)
    # L4: blanks after "[" are skipped, as the server does
    ini = mc.parse_llama_ini("[ default]\nspec-type = draft-mtp\n")
    check(ini.get("default", {}).get("spec-type") == "draft-mtp", "L4: '[ default]' is the default section")
finally:
    mc.LLAMA_SYSTEM_CONFIG = old_cfg
    for k, v in saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

print("FAIL" if bad else "ok")
sys.exit(1 if bad else 0)
