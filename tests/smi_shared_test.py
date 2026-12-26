#!/usr/bin/env python3
"""LAUNCHER-1752: one nvidia-smi query serves the whole plan (planner/gguf_plan.py smi_rows): the free/total figure, the free figure, the GPU identity and
nvidia_reports() share it for SMI_TTL_S seconds instead of starting nvidia-smi six times. Checks: one start for all four asks; the same answers as the
old separate queries; a reading older than SMI_TTL_S, or dropped by list_devices(ttl=0) (the launcher's "fresh numbers" ask), is read again; an
nvidia-smi that refuses the combined query (an old one) falls back to the old queries with the old answers; a failed query is not kept; a GPU name with a
comma keeps its identity text. No GPU needed.   python3 tests/smi_shared_test.py"""
import os, sys, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
import gguf_plan as gp  # noqa: E402

fails = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


calls = []
GPU = {"name": "NVIDIA GeForce RTX 4060 Laptop GPU", "driver": "620.85.02", "total": 8188, "free": 7819, "used": 40, "combined": True}


def fake_run(cmd, *a, **k):
    calls.append(list(cmd))
    q = next((x.split("=", 1)[1] for x in cmd if x.startswith("--query-gpu=")), "")
    vals = {"memory.total": GPU["total"], "memory.free": GPU["free"], "memory.used": GPU["used"], "name": GPU["name"], "driver_version": GPU["driver"]}
    fields = q.split(",")
    if len(fields) > 3 and not GPU["combined"]:
        return types.SimpleNamespace(returncode=6, stdout="Field \"memory.free\" is not a valid field to query.\n", stderr="")
    return types.SimpleNamespace(returncode=0, stdout=", ".join(str(vals[f]) for f in fields) + "\n", stderr="")


real_gp, real_mc = gp.subprocess.run, mc.subprocess.run
gp.subprocess.run = mc.subprocess.run = fake_run
real_drm = gp.drm_driver_version
gp.drm_driver_version = lambda: "drm-x"
try:
    def fresh():
        gp.smi_forget()
        gp._GPU_ID.clear()
        calls.clear()

    fresh()
    a = gp.nvidia_total_free_bytes()
    b = gp.free_vram_bytes()
    c = gp.gpu_identity()
    d = mc.nvidia_reports()
    e = gp.gpu_total_free_bytes()
    check(len(calls) == 1, f"one nvidia-smi start for five asks (got {len(calls)})")
    check(a == (8188 * 1048576, 7819 * 1048576, "memory.free") and b == 7819 * 1048576 and e == (8188 * 1048576, 7819 * 1048576),
          "the free and total figures are the memory.free ones")
    check(gp.LAST_FREE_SOURCE[0] == "nvidia-smi-free", "the free figure keeps its source label")
    check(c == "nvidia:NVIDIA GeForce RTX 4060 Laptop GPU, 620.85.02", f"the identity text is the old 'NAME, DRIVER' form ({c!r})")
    check(d is True, "nvidia_reports is True")

    old_ttl = gp.SMI_TTL_S
    gp.SMI_TTL_S = 0.0
    gp.free_vram_bytes()
    check(len(calls) == 2, "a reading older than SMI_TTL_S is read again")
    gp.SMI_TTL_S = old_ttl

    gp.free_vram_bytes()
    n = len(calls)
    mc._LIST_DEVICES_CACHE.clear()
    mc.list_devices("/nonexistent/llama-server", ttl=0)
    gp.free_vram_bytes()
    check(len([x for x in calls[n:] if x[0] == "nvidia-smi"]) == 1, "list_devices(ttl=0) drops the shared reading")

    # an old nvidia-smi: the combined query fails, every ask falls back to its own query with the old answer
    GPU["combined"] = False
    fresh()
    a2, c2, d2 = gp.nvidia_total_free_bytes(), gp.gpu_identity(), mc.nvidia_reports()
    check(a2 == a and c2 == c and d2 is True, "an nvidia-smi without the combined query gives the same answers")
    n = len(calls)
    gp.nvidia_total_free_bytes()
    check(sum(1 for x in calls[n:] if len(x[1].split(",")) > 3) == 1, "a failed combined query is not kept (asked again)")
    GPU["combined"] = True

    # planner/plan.py (the planner's answer, loaded in this process) asked nvidia-smi for memory.free on its own: it now takes the shared reading
    import tempfile
    sys.path.insert(0, os.path.join(HERE, "tests"))
    import launch_plan_test as lp  # noqa: E402
    with tempfile.TemporaryDirectory() as td:
        model = os.path.join(td, "synthetic-moe.gguf")
        lp.make_synthetic_model(model)
        fresh()
        gp.free_vram_bytes()
        info = mc.planner_answer(model, 32768)
        check(len([x for x in calls if x[0] == "nvidia-smi"]) == 1, f"plan.py's free VRAM takes the shared reading (nvidia-smi starts: {len(calls)})")
        check(abs(info["free_vram_GiB"] - 7819 / 1024) < 1e-9, f"plan.py's free VRAM is the memory.free figure ({info['free_vram_GiB']!r} GiB)")

    GPU["name"] = "NVIDIA RTX PRO 6000 Blackwell, Max-Q"
    fresh()
    c3 = gp.gpu_identity()
    check(c3 == "nvidia:NVIDIA RTX PRO 6000 Blackwell, Max-Q, 620.85.02", f"a name with a comma keeps the old text ({c3!r})")
    # critic 76048f4a F1: the control page plans on request threads while another one calls smi_forget(); reading the shared entry must never raise
    import threading, time as _t
    errs, stop = [], _t.monotonic() + 2.0
    def reader():
        while _t.monotonic() < stop:
            try:
                gp.smi_rows()
            except Exception as ex:      # noqa: BLE001
                errs.append(type(ex).__name__)
    def forgetter():
        while _t.monotonic() < stop:
            gp.smi_forget()
    ths = [threading.Thread(target=reader) for _ in range(4)] + [threading.Thread(target=forgetter)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    check(not errs, f"4 reader threads and 1 forgetter for 2 s: no error ({len(errs)}: {sorted(set(errs))})")
    check(len(gp._SMI) <= 1, "the shared reading is one entry at most (replaced, never appended)")
finally:
    gp.subprocess.run, mc.subprocess.run = real_gp, real_mc
    gp.drm_driver_version = real_drm
    gp.smi_forget()
    gp._GPU_ID.clear()
print(f"{'FAIL' if fails else 'PASS'}: smi_shared_test ({len(fails)} failed)")
sys.exit(1 if fails else 0)
