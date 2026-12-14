#!/usr/bin/env python3
"""LAUNCHER-1497 lows (critic ab3a4e3b): the -hfd draft is read from the snapshot refs/main names; with explicit --spec-type the sidecar order is the server's
(mtp, dflash, eagle3, dspark); the probe's shell crash codes 132/135/136 are crashes like 134/139. Model-free."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc   # noqa: E402
fails = 0
def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += 0 if ok else 1

# L1: two snapshots, refs/main names the new one
with tempfile.TemporaryDirectory() as d:
    repo = os.path.join(d, "models--n--snap")
    for snap, name in (("aaold", "Q-Q8_0.gguf"), ("zznew", "Q-Q4_K_M.gguf")):
        os.makedirs(os.path.join(repo, "snapshots", snap)); open(os.path.join(repo, "snapshots", snap, name), "w").close()
    os.makedirs(os.path.join(repo, "refs")); open(os.path.join(repo, "refs", "main"), "w").write("zznew\n")
    env = {"LLAMA_CACHE": d}
    p, k = mc.hf_draft_cached("n/snap:Q8_0", env)
    check(p is None, f"-hfd n/snap:Q8_0: the old snapshot's Q8_0 is not the server's cached view ({p})")
    p, k = mc.hf_draft_cached("n/snap", env)
    check(p and p.endswith(os.path.join("zznew", "Q-Q4_K_M.gguf")), f"-hfd n/snap: the refs/main snapshot's file is sized ({p})")
    os.remove(os.path.join(repo, "refs", "main"))
    p, k = mc.hf_draft_cached("n/snap:Q8_0", env)
    check(p and "aaold" in p, f"no refs/main: every snapshot is read, as before ({p})")
    check(mc.hf_snapshot_dir(os.path.join(repo, "snapshots")).endswith("*"), "no refs/main: the wildcard folder")

# L2: both sidecars cached, explicit types: the server's order
files = ["m-Q4_K_M.gguf", "dspark-x.gguf", "dflash-x.gguf"]
check(mc.hf_pick_draft_file(files, "", None, ["draft-dflash", "draft-dspark"])[1] == "dflash", "--spec-type draft-dflash,draft-dspark with both cached: dflash first (the server's order)")
check(mc.hf_pick_draft_file(files, "", None, [])[1] == "dspark", "no type: dspark before dflash (inferred order unchanged)")

# L4: probe exit codes
txt = "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 (8188 MiB, 7000 MiB free)\n"
for rc in (132, 134, 135, 136, 139, -11):
    check(mc.list_devices_crash_note("ls", rc, txt) is not None, f"probe exit {rc} after the device list: noted")
for rc in (0, 1, -2, -9, 130, 137):
    check(mc.list_devices_crash_note("ls", rc, txt) is None, f"probe exit {rc}: no crash note")
print("draft pick lows: " + (f"{fails} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
