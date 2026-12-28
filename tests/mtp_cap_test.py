#!/usr/bin/env python3
"""LAUNCHER-1433 (critic a36c155b M2 / N3): an MTP start whose draft runs at the target's -ub (a llama-server without --spec-draft-n-ubatch, or your own --spec-type so the launcher
adds no flag) is planned at -ub 2048 when the launcher picks the micro-batch, with the cause named; a -ub you asked for stays, with the warning. Laptop only, synthetic GGUF + a fake
server whose --help text decides what it "has"."""
import contextlib, io, os, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "planner")); sys.path.insert(0, os.path.join(R, "bin")); sys.path.insert(0, os.path.join(R, "tests"))
import moe_cache as mc
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
import launch_plan_test as lpt
import struct

bad = 0


def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)


tmp = tempfile.mkdtemp()
mdl = os.path.join(tmp, "q36mtp.gguf")
MiB = 1 << 20


def write_gguf(path, meta, tensors):
    def s(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<I", 4) + struct.pack("<I", v)) for k, v in meta.items()]
    infos, off = [], 0
    for name, size in tensors:
        infos.append(s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<IQ", 0, off)); off += size
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head); f.seek(len(head) + off + 63); f.write(b"\0")


meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 41, "qwen35moe.nextn_predict_layers": 1, "qwen35moe.context_length": 262144,
        "qwen35moe.embedding_length": 2048, "qwen35moe.attention.head_count": 16, "qwen35moe.attention.head_count_kv": 2, "qwen35moe.attention.key_length": 256,
        "qwen35moe.attention.value_length": 256, "qwen35moe.expert_count": 256, "qwen35moe.expert_used_count": 8, "qwen35moe.expert_feed_forward_length": 512,
        "qwen35moe.full_attention_interval": 4}
t = [("token_embd.weight", 250 * MiB), ("output.weight", 300 * MiB)]
for b in range(41):
    t += [(f"blk.{b}.attn_q.weight", 12 * MiB), (f"blk.{b}.ffn_gate_exps.weight", 100 * MiB), (f"blk.{b}.ffn_up_exps.weight", 100 * MiB), (f"blk.{b}.ffn_down_exps.weight", 100 * MiB)]
t += [("blk.40.nextn.eh_proj.weight", 10 * MiB), ("blk.40.nextn.enorm.weight", 1 * MiB)]
write_gguf(mdl, meta, t)
open(os.path.join(tmp, "libggml-moe-cache.so"), "w").close()
mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False


def fake_server(name, has_flag):
    f = os.path.join(tmp, name)
    help_ = "--spec-type draft-mtp" + (" --spec-draft-n-ubatch N" if has_flag else "")
    open(f, "w").write("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'version: 12969 (abcdef0)'; fi\nif [ \"$1\" = \"--help\" ]; then echo '%s'; fi\n" % help_)
    os.chmod(f, 0o755)
    return f


def run(ls, args):
    mc._LS_BUILD.clear()
    for k in list(getattr(mc, "_HELP_CACHE", {})):
        mc._HELP_CACHE.pop(k, None)
    a, ex, argv = mc.parse_server([mdl, "--llama-server", ls, "--ctx", "65536", "--ram", "24", *args])
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        m = lpt.FakeMachine(tmp, 16304, 15400)
        # DEFAULTS-1613: the fake server's own --help, also through the machine (FakeMachine.run's stub help would be cached for this binary when a plan with your own MTP
        # settings asks the machine first: mtp_layer_skipped; before MTP was a default, mtp_args always asked the real binary first)
        m.run = lambda cmd, **kw: __import__("subprocess").run(cmd, capture_output=True, text=True, timeout=30)
        pl = mc.launch_plan(a, ex, argv, machine=m, quiet=False)
    return pl, out.getvalue()


def ub_of(pl):
    return pl.cmd[pl.cmd.index("-ub") + 1] if "-ub" in pl.cmd else None


# 1. server WITHOUT the flag, the launcher picks -ub (long-prompt mode picks 4096 otherwise): capped at 2048, cause: the server
pl, txt = run(fake_server("ls_noflag", False), ["--mtp", "--long-prompt"])
check(ub_of(pl) == "2048" and "planned at -ub 2048 instead of 4096" in txt and "has no --spec-draft-n-ubatch" in txt, f"no flag on the server: planned at -ub 2048 (not 4096), cause named ({ub_of(pl)})")
# 2. same server, -ub asked: stays, with the warning naming the same cause
pl, txt = run(fake_server("ls_noflag", False), ["--mtp", "--ub", "4096"])
check(ub_of(pl) == "4096" and "WARNING: the MTP draft runs at -ub 4096" in txt and "has no --spec-draft-n-ubatch" in txt, f"no flag, -ub 4096 asked: stays 4096 with the warning ({ub_of(pl)})")
# 3. server WITH the flag but your own --spec-type: no flag added by the launcher, the cap names the other cause
pl, txt = run(fake_server("ls_flag", True), ["--long-prompt", "--", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
check("--spec-draft-n-ubatch" not in pl.cmd and ub_of(pl) == "2048" and "you gave your own MTP settings" in txt and "has no --spec-draft-n-ubatch" not in txt,
      f"own --spec-type on a server that has the flag: capped at 2048, cause is your own flags, not the server ({ub_of(pl)})")
# 4. own --spec-type and -ub asked: stays with the warning naming your own flags
pl, txt = run(fake_server("ls_flag", True), ["--ub", "4096", "--", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
check(ub_of(pl) == "4096" and "WARNING: the MTP draft runs at -ub 4096" in txt and "you gave your own MTP settings" in txt, f"own --spec-type, -ub 4096 asked: stays with the warning naming your flags ({ub_of(pl)})")
# 5. server with the flag, launcher's own MTP: draft at 512, no cap line
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
check("--spec-draft-n-ubatch" in pl.cmd and ub_of(pl) == "4096" and "MTP draft at the target's -ub" not in txt, f"server with the flag, launcher's MTP: -ub 4096 kept, draft micro-batch added ({ub_of(pl)})")
# 6. P1: LLAMA_ARG_SPEC_DRAFT_N_UBATCH=512 and a server WITHOUT the flag: the server ignores it and drafts at the target's -ub, so the cap fires
os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "512"
try:
    pl, txt = run(fake_server("ls_noflag", False), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "ignores it" in txt and "planned at -ub 2048 instead of 4096" in txt, f"env 512 + server without the flag: the variable is ignored (said) and -ub is capped at 2048 ({ub_of(pl)})")
    # 7. env 512 and a server WITH the flag: planned at 512, no cap, the flag is on the command
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    i = pl.cmd.index("--spec-draft-n-ubatch") if "--spec-draft-n-ubatch" in pl.cmd else -1
    check(i >= 0 and pl.cmd[i + 1] == "512" and ub_of(pl) == "4096" and "MTP draft at the target's -ub" not in txt, f"env 512 + server with the flag: draft planned at 512, no cap ({ub_of(pl)})")
    # 8. env + own --spec-type on a flagless server: still the cap (the reader ignores the variable there)
    pl, txt = run(fake_server("ls_noflag", False), ["--long-prompt", "--", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
    check(ub_of(pl) == "2048", f"env 512 + own --spec-type + server without the flag: capped at 2048 ({ub_of(pl)})")
    check(mc.draft_ub_of(["--spec-type", "draft-mtp"], fake_server("ls_noflag", False)) is None and mc.draft_ub_of(["--spec-type", "draft-mtp"], fake_server("ls_flag", True)) == 512 and mc.draft_ub_of(["--spec-type", "draft-mtp"]) is None,
          "draft_ub_of: the environment value only on a server that has the flag")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
# 9. P5: the cap also holds when the auto-tune is off
os.environ["MOE_CACHE_NO_AUTOTUNE"] = "1"
try:
    pl, txt = run(fake_server("ls_noflag", False), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "planned at -ub 2048 instead of 4096" in txt, f"MOE_CACHE_NO_AUTOTUNE=1: the cap still holds ({ub_of(pl)})")
finally:
    os.environ.pop("MOE_CACHE_NO_AUTOTUNE")
# 10. P4 (critic 24d15b7c): a config.ini spec-type is your own MTP flag too: no --spec-draft-n-ubatch added, so the cap fires with the cause "your own MTP settings"
_ini = os.path.join(tmp, "config.ini")
open(_ini, "w").write("[*]\nspec-type = draft-mtp\n")
_old_sys = mc.LLAMA_SYSTEM_CONFIG
mc.LLAMA_SYSTEM_CONFIG = _ini
try:
    pl, txt = run(fake_server("ls_flag", True), ["--long-prompt"])
    check(ub_of(pl) == "2048" and "your own MTP settings" in txt, f"config.ini spec-type on a server with the flag: capped at 2048, cause is your own flags ({ub_of(pl)})")
finally:
    mc.LLAMA_SYSTEM_CONFIG = _old_sys
# 11. F2 (critic 58d40489): a config.ini spec-draft-n-ubatch is the draft's real micro-batch: planned at it, so the target is not capped
open(_ini, "w").write("[*]\nspec-type = draft-mtp\nspec-draft-n-ubatch = 512\n")
mc.LLAMA_SYSTEM_CONFIG = _ini
try:
    pl, txt = run(fake_server("ls_flag", True), ["--long-prompt"])
    check(ub_of(pl) == "4096" and "MTP draft at the target's -ub" not in txt, f"config.ini spec-draft-n-ubatch = 512 + spec-type: the draft is planned at 512, no cap ({ub_of(pl)})")
finally:
    mc.LLAMA_SYSTEM_CONFIG = _old_sys
# 12. critic dc2b260a: a draft micro-batch of 0 (variable or config.ini) names itself as the cause, not "your own MTP settings"
os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "0"
try:
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "LLAMA_ARG_SPEC_DRAFT_N_UBATCH=0 makes the draft run at the target's -ub: unset it, or give a number" in txt and "your own MTP settings" not in txt and "add --spec-draft-n-ubatch 512" not in txt, f"variable = 0: capped at 2048 with its own cause ({ub_of(pl)})")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
open(_ini, "w").write("[*]\nspec-draft-n-ubatch = 0\n")
mc.LLAMA_SYSTEM_CONFIG = _ini
try:
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "spec-draft-n-ubatch = 0 in the llama.cpp config.ini makes the draft" in txt, f"config.ini = 0: capped at 2048 with its own cause ({ub_of(pl)})")
finally:
    mc.LLAMA_SYSTEM_CONFIG = _old_sys
# 13. critic 6ab969f4: a 0 on the command line ("--spec-draft-n-ubatch 0", "=0", "00") and "00" in the variable name themselves
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt", "--", "--spec-draft-n-ubatch", "0"])
check(ub_of(pl) == "2048" and "--spec-draft-n-ubatch 0 on the command line makes the draft run at the target's -ub" in txt and "your own MTP settings" not in txt, f"command-line 0: named ({ub_of(pl)})")
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt", "--", "--spec-draft-n-ubatch=00"])
check(ub_of(pl) == "2048" and "on the command line makes the draft run at the target's -ub" in txt, f"command-line =00: named ({ub_of(pl)})")
os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "00"
try:
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    check(ub_of(pl) == "2048" and "LLAMA_ARG_SPEC_DRAFT_N_UBATCH=00 makes the draft run at the target's -ub" in txt, f"variable 00: named ({ub_of(pl)})")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
# 14. critic 54829abb F1: a draft micro-batch you set above 2048 is kept, with a warning naming the measured risk; 512 and 0 give none
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt", "--", "--spec-draft-n-ubatch", "4096"])
check(ub_of(pl) == "4096" and "the MTP draft micro-batch is 4096 (set by you)" in txt and "--spec-draft-n-ubatch 512" in txt and "those runs also placed a different number of expert layers on the CPU" in txt, f"draft ub 4096 set by you: kept, warned ({ub_of(pl)})")
pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt", "--", "--spec-draft-n-ubatch", "512"])
check("the MTP draft micro-batch is" not in txt, "draft ub 512 set by you: no warning")
os.environ["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] = "4096"
try:
    pl, txt = run(fake_server("ls_flag", True), ["--mtp", "--long-prompt"])
    check("the MTP draft micro-batch is 4096 (set by you)" in txt, "draft ub 4096 from the variable: warned")
finally:
    os.environ.pop("LLAMA_ARG_SPEC_DRAFT_N_UBATCH")
print("mtp_cap_test:", "ok" if not bad else f"{bad} failure(s)")
sys.exit(1 if bad else 0)
