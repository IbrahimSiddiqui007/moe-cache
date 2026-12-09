#!/usr/bin/env python3
"""planner-fixes-3 (LAUNCHER-1182 known limits): Vulkan / HIP out-of-memory lines are seen as failed edges, and two launcher PROCESSES writing loads.json at
the same time do not lose each other's entries. Model-free.
   python3 tests/load_record_test.py"""
import json, multiprocessing, os, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "planner"))
import load_record as lr  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# 1. out-of-memory lines of other backends set "oom" in the parsed load, and Recorder.feed keeps them (it filters lines by text)
OOM_LINES = ["ggml_vulkan: Device memory allocation of size 940714752 failed.", "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory",
             "llama_model_load: error loading model: unable to allocate Vulkan0 buffer", "hipMalloc failed: out of memory", "CUDA error: out of memory",
             "llama_init_from_model: failed to allocate Vulkan0 compute buffer"]
NOT_OOM = ["llama_model_load: error loading model: unable to allocate CPU buffer", "srv  log: model loaded", "ggml_vulkan: Found 1 Vulkan devices:"]
for line in OOM_LINES:
    check(bool(lr.parse_log([line]).get("oom")), "parse_log: oom from: " + line[:60])
for line in NOT_OOM:
    check(not lr.parse_log([line]).get("oom"), "parse_log: not oom: " + line[:60])
CT = tempfile.mkdtemp(prefix="loadrec-ent-")
ctx = {"cache_dir": CT, "machine": "m", "build": "b", "model": "mod", "ctx": 65536, "ub": 512, "kv": True, "engine": "stock", "mtp": False, "gpu_expert_mib": 3000, "free_plan_mib": 7000, "free_source": "nvidia-smi", "n_cpu_moe": 27, "free_now_mib": 6900}
for line in OOM_LINES:
    r = lr.Recorder(dict(ctx))
    r.feed("load_tensors:   Vulkan0 model buffer size =  5000.00 MiB")
    r.feed(line)
    ent = r.finish()
    check(ent.get("edges", {}).get("fail_ncmoe") == 27, "Recorder: a failed edge at --n-cpu-moe 27 is recorded from: " + line[:60])
r = lr.Recorder(dict(ctx))                                  # the running server's failure after "model loaded" is not a failed load
r.feed("srv  load_model: model loaded"); r.feed(OOM_LINES[0])
check("edges" not in r.finish(), "Recorder: an out-of-memory line after 'model loaded' records no edge")

# 1b. LAUNCHER-1433: the MTP draft's own micro-batch is recorded with its buffers, and a draft recorded at a smaller micro-batch is not used for a larger one
MTP_LOG = ["llama_context: n_ctx         = 32768", "llama_context: n_ubatch      = 2048",
           "llama_kv_cache:    Vulkan1 KV buffer size =   640.00 MiB", "sched_reserve:    Vulkan1 compute buffer size =   811.70 MiB",
           "common_speculative_init_result: creating MTP draft context against the target model 'x.gguf'",
           "llama_context: n_ubatch              = 512",
           "llama_kv_cache:    Vulkan1 KV buffer size =    64.00 MiB", "sched_reserve:    Vulkan1 compute buffer size =   226.41 MiB"]
rec = lr.parse_log(MTP_LOG)
check(rec.get("draft_ubatch") == 512 and rec.get("n_ubatch") == 2048, f"parse_log: draft micro-batch 512 told apart from the target's 2048 [{rec.get('draft_ubatch')} {rec.get('n_ubatch')}]")
ent = lr.entries(rec, 32768, 2048, False, "plugin", True, 0, 7000, "nvidia-smi")
check(ent.get("drafts", {}).get("draft_ub") == 512 and abs(ent["drafts"]["draft_mib"] - 290.4) < 0.5, f"entries: drafts carry draft_ub 512 and 64+226 MiB [{ent.get('drafts')}]")
CD = tempfile.mkdtemp(prefix="loadrec-draft-")
lr.save(CD, "m", "b", "mod", 32768, 2048, False, "plugin", True, ent)
look = lambda dub: lr.lookup(CD, "m", "b", "mod", 32768, 2048, False, "plugin", True, draft_ub=dub).get("draft_mib")
check(look(512) and look(None) and abs(look(512) - 290.4) < 0.5, "lookup: a 512 draft record serves a 512 plan (and a plan that names none)")
check(look(1024) is None, "lookup: a 512 draft record is not used for a 1024 draft plan (it would undercount)")
old = {"drafts": {"draft_mib": 940.0, "at": "2026-12-09 12:00"}}      # an older record: no draft_ub, the draft then took the target's -ub
CO = tempfile.mkdtemp(prefix="loadrec-draft-old-")
lr.save(CO, "m", "b", "mod", 32768, 2048, False, "plugin", True, old)
check(lr.lookup(CO, "m", "b", "mod", 32768, 2048, False, "plugin", True, draft_ub=512).get("draft_mib") == 940.0, "lookup: an older record (draft at the target's 2048) still serves a 512 plan (overcounts until re-recorded)")

# 1c. LAUNCHER-1433: an MTP server that ran out of GPU memory while serving is stored apart from the load edges; a load that comes up at the same value does not clear it
CS = tempfile.mkdtemp(prefix="loadrec-served-")
sctx = dict(ctx, cache_dir=CS, mtp=True, n_cpu_moe=40, ub=2048, ctx=32768, engine="plugin")
r = lr.Recorder(dict(sctx)); r.feed("srv  load_model: model loaded")
check(r.served_oom() is True, "served_oom: stored for an MTP server")
edge = lambda: lr.lookup_edge(CS, "m", "b", "mod", 32768, 2048, True, "plugin", True)
check(edge() == 40, f"lookup_edge: the served failure at 40 counts as an edge (next plan >= 41) [{edge()}]")
lr.save(CS, "m", "b", "mod", 32768, 2048, True, "plugin", True, {"edge_ok": 40})
check(edge() == 40, "lookup_edge: a later load that came up at 40 (edge_ok) does not clear the served failure")
lr.save_served_oom(CS, "m", "b", "mod", 32768, 2048, True, "plugin", True, 38)
check(edge() == 40, "save_served_oom keeps the highest failing value")
check(lr.lookup_edge(CS, "m", "b", "mod", 32768, 2048, True, "plugin", False) is None, "the served failure of an MTP plan does not touch the plan without MTP")
check(lr.Recorder(dict(sctx, mtp=False)).served_oom() is False, "served_oom: nothing stored without MTP")

# 1d. critic 832d5aa3: a served failure still counts when the load edge is not trusted (free memory drift), and one recorded with a larger draft micro-batch
# than the plan's says nothing about it (an older entry without draft_ub took the target's -ub)
CE = tempfile.mkdtemp(prefix="loadrec-served2-")
lr.save(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, {"edges": {"fail_ncmoe": 30, "free_mib": 5000, "at": time.strftime("%Y-%m-%d %H:%M")}})
lr.save_served_oom(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, 40, draft_ub=512)
check(lr.lookup_edge(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, free_now_mib=7000, draft_ub=512) == 40, "served failure counts when the load edge drifted")
lr.save_served_oom(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, 40, draft_ub=2048)
check(lr.lookup_edge(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, draft_ub=512) == 30, "served failure at a 2048 draft is not used for a 512-draft plan (the load edge 30 remains)")
check(lr.lookup_edge(CE, "m", "b", "mod", 32768, 2048, True, "plugin", True, draft_ub=2048) == 40, "... and is used for a 2048-draft plan")
CF = tempfile.mkdtemp(prefix="loadrec-served3-")
lr.save_served_oom(CF, "m", "b", "mod", 32768, 2048, True, "plugin", True, 40)       # an entry without draft_ub (the draft took the target's 2048)
check(lr.lookup_edge(CF, "m", "b", "mod", 32768, 2048, True, "plugin", True, draft_ub=512) is None, "an entry without draft_ub (target -ub 2048) is not used for a 512-draft plan")

# 2. two processes saving different entries at the same time: nothing is lost
def worker(args):
    cache, i = args
    for j in range(15):
        ok = lr.save(cache, "m", "b", f"model{i}", 4096 + j, 512, True, "stock", False, {"buffers": {"compute_mib": float(i * 100 + j), "at": "2026-11-25 12:00"}})
        if not ok:
            sys.exit(3)
    sys.exit(0)

def run_workers(cache, n=6):
    ps = [multiprocessing.Process(target=worker, args=((cache, i),)) for i in range(n)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(120)
    return all(p.exitcode == 0 for p in ps)

if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="loadrec-")
    check(run_workers(tmp), "6 processes x 15 saves all returned True")
    d = json.load(open(lr.store_path(tmp)))
    check(len(d["buffers"]) == 6 * 15, f"no entry lost across processes ({len(d['buffers'])} of 90)")
    check(not [f for f in os.listdir(tmp) if f.endswith(".tmp")], "no temp file left behind")
    # a lock file that cannot be created (the cache dir is a file path inside a read-only spot) never raises and still saves or returns False
    bad = os.path.join(tmp, "loads.json.lock")
    os.remove(bad)
    os.mkdir(bad)                                            # opening a directory as the lock file fails: save goes on without the file lock
    ok = lr.save(tmp, "m", "b", "modelX", 1, 512, True, "stock", False, {"buffers": {"compute_mib": 1.0, "at": "2026-11-25 12:00"}})
    check(ok is True, "an unusable lock file does not stop a save")
    print("FAIL: %d" % len(fails) if fails else "all ok")
    sys.exit(1 if fails else 0)
