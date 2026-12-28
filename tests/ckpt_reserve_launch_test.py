#!/usr/bin/env python3
"""LAUNCHER-1650 (critic 2eac1dfd C3/C4): the context-checkpoint reserve through the REAL launch path (lp.run_case runs launch_plan with its real stage chain,
fake machine probes only). The checkpoint size itself comes from the model header and is checked in tests/ckpt_reserve_test.py; here it is fixed
(8 checkpoints of 163.7 MiB, Inkling-2-Mini at PC 030) so the test checks the wiring: the plugin's host reserve, the start line, the plan-file row,
--no-ckpt-reserve, its environment twin MOE_CACHE_CKPT_RESERVE=0, --exact (keeps it: a memory safety margin, main ruling 12-24) and plain mode (none).
CPU only, no model weights.   python3 tests/ckpt_reserve_launch_test.py"""
import json, os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import launch_plan_test as lp   # noqa: E402
import floor_test as ft   # noqa: E402
mc = lp.mc

fails = []
def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

CK = (int(8 * 163.7), 8, 163.7)
mc.ckpt_reserve_mib = lambda model, ctx, kv, extra: CK
box = {"env": {}}
_stage = mc.prompt_cache_stage
def with_env(*a, **k):          # run_case clears MOE_CACHE_* from the environment: the switch goes in at the stage
    saved = {x: os.environ.get(x) for x in box["env"]}
    os.environ.update(box["env"])
    try:
        return _stage(*a, **k)
    finally:
        for x, v in saved.items():
            os.environ.pop(x, None) if v is None else os.environ.__setitem__(x, v)
mc.prompt_cache_stage = with_env

tmp = tempfile.mkdtemp(prefix="ckpt-launch-")
model = os.path.join(tmp, "Inkling-2-Mini-twin.gguf"); ft.make_looped_model(model)


def go(opts, env=None):
    box["env"] = env or {}
    r = lp.run_case("linux", ["--ctx", "8192"] + list(opts), [], model, tmp, flag="--plan-json")
    js = json.loads(r["stdout"][r["stdout"].index("{"):])
    rows = {x["setting"]: x for x in (js.get("settings") or {}).get("settings", js.get("settings") or [])}
    env_l = js.get("environment") or js.get("env") or []
    hr = next((int(v) for k, v in (env_l if isinstance(env_l, list) else env_l.items()) if k == "MOE_CACHE_HOST_RESERVE_MIB"), -1)
    text = (r.get("stdout") or "") + "\n" + (r.get("stderr") or "")
    return rows.get("ckpt_reserve_mib") or {}, hr, text


row, hr, text = go(["--agent"])
check(row.get("value") == CK[0] and row.get("source") == "constant" and "8 checkpoints" in row.get("why", ""), f"agent mode: the plan file shows the reserve ({row})")
check(hr >= CK[0], f"agent mode: the plugin's host reserve holds the checkpoints ({hr} MiB >= {CK[0]})")
check("kept free for them before the expert cache is sized" in text, "agent mode: the start line says it")
hr_on = hr
row, hr, text = go(["--agent", "--no-ckpt-reserve"])
check(row.get("value") == 0 and row.get("source") == "user" and "--no-ckpt-reserve" in row.get("why", ""), f"--no-ckpt-reserve: the row says off and why ({row})")
check(hr is not None and hr < hr_on and "no host RAM kept free for them (--no-ckpt-reserve)" in text, f"--no-ckpt-reserve: the old reserve ({hr} MiB < {hr_on}), said")
row, hr, text = go(["--agent"], env={"MOE_CACHE_CKPT_RESERVE": "0"})
check(row.get("value") == 0 and "MOE_CACHE_CKPT_RESERVE=0" in row.get("why", "") and "(MOE_CACHE_CKPT_RESERVE=0)" in text and hr < hr_on,
      f"MOE_CACHE_CKPT_RESERVE=0: the same as the flag, and named as the switch ({row})")
row, hr, text = go(["--agent", "--exact"])
check(row.get("value") == CK[0] and hr is not None and hr >= CK[0], f"--exact keeps the reserve (a memory safety margin, not a speed feature) ({row}, {hr})")
row, hr, text = go([])
check(row.get("value") == 0 and "not agent mode" in row.get("why", ""), f"plain mode: no checkpoint reserve, the row says why ({row})")

# the re-plan after the commit check shrinks the prompt cache (bin/moe_cache.py, launch_plan: new_cram) keeps the checkpoints in the reserve
a = type("A", (), {"agent": True, "ckpt_reserve": CK})()
check(mc.host_reserve_mib("512", True, (getattr(a, "ckpt_reserve", None) or (0,))[0]) > mc.host_reserve_mib("512", True, 0),
      "the re-plan's formula (host_reserve_mib with a.ckpt_reserve) keeps the checkpoints; without them it falls back to the old reserve")
src = launcher_src.read_launcher_src()
check(src.count('host_reserve_mib(new_cram, a.agent, (getattr(a, "ckpt_reserve", None) or (0,))[0])') == 1, "the re-plan line passes a.ckpt_reserve (the line this test mirrors)")

print("ckpt reserve launch test: " + ("PASS" if not fails else f"FAIL ({len(fails)})"))
sys.exit(1 if fails else 0)
