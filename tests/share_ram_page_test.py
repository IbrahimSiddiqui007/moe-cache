#!/usr/bin/env python3
"""MULTIMODEL-003 critic notes N4 / N8 (12-23), model-free:
   N4: the control page's plan previews leave out the page's own running server (a Start stops it first): PagePlanMachine and dry_run's MOE_CACHE_SHARE_RAM_SKIP.
   N8: bench-report refuses to start while another llama-server runs (its RAM would be taken off every arm's budget), unless --allow-other-servers.
   python3 tests/share_ram_page_test.py"""
import os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc            # noqa: E402
import moe_cache_ui as ui         # noqa: E402
import moe_cache_bench as bench   # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GB = 10**9
real = (mc.other_llama_servers, ui.alive, ui.subprocess.run)
try:
    mc.other_llama_servers = lambda: [(500, 6 * GB), (600, 2 * GB)]
    ui.alive = lambda pid: pid in (500, 600)
    ui.PAGE_RUNNER[0] = types.SimpleNamespace(pid=500)
    check(ui.restart_skip_pids() == {500}, "the page's main server is the one a Start stops first")
    check(ui.PagePlanMachine().other_llama_servers() == [(600, 2 * GB)], "in-page preview: the page's own server is not 'another' one; a different server still is")
    ui.PAGE_RUNNER[0] = types.SimpleNamespace(pid=None)
    check(ui.PagePlanMachine().other_llama_servers() == [(500, 6 * GB), (600, 2 * GB)], "page server not running: nothing left out")
    ui.PAGE_RUNNER[0] = types.SimpleNamespace(pid=500)
    seen = {}
    def fake_run(cmd, **k):
        seen["env"] = k.get("env") or {}
        return types.SimpleNamespace(stdout='{"dry_run_lines": ["x"]}', stderr="", returncode=0)
    ui.subprocess.run = fake_run
    ui.dry_run({"model": "m.bin"})
    check(seen["env"].get("MOE_CACHE_SHARE_RAM_SKIP") == "500", f"dry_run: the launcher subprocess is told to leave the page's server out ({seen['env'].get('MOE_CACHE_SHARE_RAM_SKIP')!r})")
    ui.PAGE_RUNNER[0] = types.SimpleNamespace(pid=None)
    ui.dry_run({"model": "m.bin"})
    check("MOE_CACHE_SHARE_RAM_SKIP" not in seen["env"], "dry_run with no page server: no skip list")
finally:
    mc.other_llama_servers, ui.alive, ui.subprocess.run = real
    ui.PAGE_RUNNER[0] = None

# N8: bench-report (a fake model file: nothing is loaded, the plan probe is replaced)
real = (mc.other_llama_servers, bench.doctor_facts, bench.launcher_plan, mc.say)
said, planned = [], []
fd, model = tempfile.mkstemp(suffix=".bin")
os.close(fd)
try:
    mc.say = lambda m, err=False: said.append(m)
    bench.doctor_facts = lambda *a: (False, [], [])
    bench.launcher_plan = lambda *a, **k: (planned.append(a), (None, "stop here"))[1]
    mc.other_llama_servers = lambda: [(77, 5 * GB)]
    rc = bench.bench_report([model, "--port", "8399"])
    check(rc == 2 and any("1 other llama-server(s) running (pid 77: 5.0 GB)" in m and "--allow-other-servers" in m for m in said) and not planned,
          f"another server runs: bench-report refuses before any plan (rc {rc})")
    said.clear()
    rc = bench.bench_report([model, "--port", "8399", "--allow-other-servers"])
    check(bool(planned) and rc == 3, f"--allow-other-servers: it goes on (to the plan probe, rc {rc})")
    mc.other_llama_servers = lambda: []
    planned.clear(); said.clear()
    rc = bench.bench_report([model, "--port", "8399"])
    check(bool(planned) and rc == 3 and not any("other llama-server" in m for m in said), "nobody else running: no refusal, no note")
    mc.other_llama_servers = lambda: [(77, 5 * GB)]
    rows = {r["id"]: r for r in bench.readiness(model)["checks"]}
    check(rows.get("servers", {}).get("level") == "bad" and "pid 77" in rows["servers"]["text"], "the readiness panel names the other server as a problem")
finally:
    mc.other_llama_servers, bench.doctor_facts, bench.launcher_plan, mc.say = real
    os.unlink(model)
print("all ok" if not fails else f"{len(fails)} failed")
sys.exit(1 if fails else 0)
