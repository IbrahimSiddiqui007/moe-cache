#!/usr/bin/env python3
"""XA-2 golden test: `njae server --dry-run` must print the same lines (argv, environment, reasons, warnings) before and after the launch decisions
move into one LaunchPlan. A matrix of option sets runs in-process on two FAKE machines (a Linux box with an 8 GB NVIDIA card, a Windows PC with a 16 GB AMD
card); every outside fact (memory, GPU list, commit, driver, CPU topology, the planner and llama-server child processes) is replaced, so the output depends
only on the launcher's code and on the model's GGUF header.
   python3 tests/launch_plan_test.py                       the same on a synthetic 18 GB MoE header (sparse file, no download): tests/launch_plan_golden_synth.json
   python3 tests/launch_plan_test.py MODEL.gguf            compare with tests/launch_plan_golden.json (fails, with the reason, when the model is not the recorded one)
   python3 tests/launch_plan_test.py MODEL.gguf --record   write the golden file from the current code
   python3 tests/launch_plan_test.py --twin35b             compare tests/launch_plan_golden.json on the model's header twin (tests/twin35b.py; CI, tests/launch_plan_twin_test.py)
The recorded model is Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (13 211 155 424 bytes, the dense_fits file; re-recorded 2026-11-23 from the code at experimental 9114606 because the first recorded Ollama blob was deleted): reading its header is cheap, nothing is loaded."""
import contextlib, io, json, os, sys, tempfile, types
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
sys.path.insert(0, os.path.join(HERE, "planner"))
GOLDEN = os.path.join(HERE, "tests", "launch_plan_golden.json")
GIB = 2**30
_OWN_TMP = []      # the temp folders THIS process made: the finally removes only these, so two suites at once do not delete each other's


def _mkdtemp():
    d = tempfile.mkdtemp(prefix="launch-plan-")
    _OWN_TMP.append(d)
    return d

import moe_cache as mc            # noqa: E402
mc.cgroup_mem_limit = lambda *a, **k: None   # the plans must not depend on the cgroup this test runs in (cool_run's MemoryMax changed one plan: release-prep-3, LAUNCHER-1267 follow-up)
import gguf_plan                  # noqa: E402

LINUX_LIST = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7600 MiB free)\n"
WIN_LIST = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n  Vulkan1: AMD Radeon(TM) Graphics (512 MiB, 400 MiB free)\n"
PLANNER_ANSWER = {"arch": "qwen35moe", "layers": 40, "experts": 256, "used": 8, "n_cpu_moe": 21, "cache_GiB": 6.0, "cpu_experts_GiB": 18.0, "free_vram_GiB": 7.5, "note": ""}
HELP_TEXT = "usage: llama-server\n  --cache-ram N\n  --spec-type draft-mtp\n"

MACHINES = {
    "linux": dict(windows=False, total=32 * GIB, avail=24e9, listing=LINUX_LIST, nvidia=True, free_vram=7600 * 2**20, total_vram=8188 * 2**20,
                  win_mem=(None, None), commit=(None, None), ded={}, driver="", cores=[]),
    "win": dict(windows=True, total=32e9, avail=24e9, listing=WIN_LIST, nvidia=False, free_vram=15000 * 2**20, total_vram=16304 * 2**20,
                win_mem=(32e9, 24e9), commit=(96e9, 80e9), ded={"AMD Radeon RX 9070 XT": 16 * GIB, "AMD Radeon(TM) Graphics": 512 * 2**20},
                driver="32.0.21001.1", cores=[(1, [0, 2, 4, 6, 8, 10, 12, 14]), (0, [16, 17, 18, 19])]),
}

# (name, launcher options before --, options after --)
CASES = [
    ("plain_ram12", ["--ram", "12"], []),
    ("fits_stock_ram32", ["--ram", "32"], []),
    ("fits_stock_optout", ["--ram", "32", "--stock"], []),            # v0.3.8: --stock keeps plain llama-server for a model that fits RAM but has CPU expert layers
    ("fits_always_plugin", ["--ram", "32", "--always-plugin"], []),
    ("stock_flag", ["--ram", "12", "--stock"], []),
    ("fast", ["--ram", "12", "--fast"], []),
    ("fast2", ["--ram", "12", "--fast=2"], []),
    ("fast_kv", ["--ram", "12", "--fast=kv"], []),
    ("fast_fewer", ["--ram", "12", "--fast=fewer"], []),
    ("hybrid", ["--ram", "12", "--hybrid"], []),
    ("exact_128k", ["--ram", "12", "--ctx", "131072", "--exact"], []),
    ("preset_exact", ["--ram", "12", "--preset", "exact"], []),          # LAUNCHER-1770: the presets, with the knob diff against the stock plan
    ("preset_fast", ["--ram", "12", "--preset", "fast"], []),
    ("preset_max", ["--ram", "12", "--preset", "max"], []),
    ("ctx_8k", ["--ram", "12", "--ctx", "8192"], []),
    ("ctx_64k", ["--ram", "12", "--ctx", "65536"], []),
    ("ctx_128k", ["--ram", "12", "--ctx", "131072"], []),
    ("ctx_256k", ["--ram", "12", "--ctx", "262144"], []),
    ("ctx_256k_vram", ["--ram", "12", "--ctx", "262144", "--vram", "12"], []),
    ("ctx_128k_stock", ["--ram", "12", "--ctx", "131072", "--stock"], []),
    ("ctx_128k_ctk_user", ["--ram", "12", "--ctx", "131072"], ["-ctk", "f16", "-ctv", "f16"]),
    ("agent", ["--ram", "12", "--agent"], []),
    ("agent_ctx32k", ["--ram", "12", "--agent", "--ctx", "32768"], []),
    ("agent_no_warm", ["--ram", "12", "--agent", "--no-warm"], []),
    ("vram8", ["--ram", "12", "--vram", "8"], []),
    ("vram2_margin", ["--ram", "12", "--vram", "2", "--gpu-margin", "1"], []),
    ("ub1024", ["--ram", "12", "--ub", "1024"], []),
    ("ub2048_vram8", ["--ram", "12", "--ub", "2048", "--vram", "8"], []),
    ("ub_user_after", ["--ram", "12"], ["-ub", "256"]),
    ("port_user_after", ["--ram", "12"], ["--port", "9000"]),             # A3-03: the plan, health checks and snippets must use the user's port
    ("ctx_user_after", ["--ram", "12"], ["-c", "65536"]),                 # A3-03: the VRAM plan must use the user's context
    ("ncmoe_user_after", ["--ram", "12"], ["--n-cpu-moe", "20"]),         # A3-03: counts as a user-fixed value
    ("gpu_cache_auto", ["--ram", "12", "--vram", "8", "--gpu-cache", "auto"], []),
    ("gpu_cache_2000", ["--ram", "12", "--vram", "8", "--gpu-cache", "2000"], []),
    ("n_cpu_moe_20", ["--ram", "12", "--n-cpu-moe", "20"], []),
    ("n_cpu_moe_0", ["--ram", "12", "--n-cpu-moe", "0"], []),
    ("no_pin_no_ecores", ["--ram", "12", "--no-pin", "--no-ecores"], []),
    ("max_ram_20", ["--ram", "12", "--max-ram", "20"], []),
    ("cache_ram_user", ["--ram", "12"], ["--cache-ram", "512"]),
    ("ram_low_cram0", ["--ram", "8"], []),
    ("mtp", ["--ram", "12", "--mtp"], []),
    ("no_mtp", ["--ram", "12", "--no-mtp"], []),
    ("port_alias_extra", ["--ram", "12", "--port", "8123"], ["--alias", "xyz", "--host", "0.0.0.0"]),
    ("no_ram_arg", [], []),
    ("profile_name", ["--ram", "12", "--profile", "work"], []),
    # ENGINE-029: paths the cases above did not reach, recorded on the code before the launch plan was split into stages
    ("leave_room", ["--ram", "12", "--leave-room"], []),
    ("leave_room_agent", ["--ram", "12", "--agent", "--leave-room"], []),
    ("project", ["--ram", "12", "--project", "p1"], []),
    ("share_ram", ["--ram", "12", "--share-ram"], []),
    ("peers", ["--ram", "12", "--peers"], []),
    ("auto_fit", ["--ram", "12", "--auto-fit"], []),
    ("multi_gpu", ["--ram", "12", "--multi-gpu"], []),
    ("mmproj_auto", ["--ram", "12", "--mmproj", "auto"], []),
    ("load_path", ["--ram", "12", "--load-method", "path"], []),
    ("load_preload", ["--ram", "12", "--load-method", "preload"], []),
    ("vram0", ["--ram", "12", "--vram", "0"], []),
    ("stock_agent", ["--ram", "12", "--stock", "--agent"], []),
    ("mtp_agent", ["--ram", "12", "--agent", "--mtp"], []),
    ("api_key_given", ["--ram", "12", "--api-key", "K-test-123"], []),
    ("no_sampling_defaults", ["--ram", "12", "--no-sampling-defaults"], []),
    ("hybrid_128k", ["--ram", "12", "--hybrid", "--ctx", "131072"], []),
    ("gpu_cache_auto_128k", ["--ram", "12", "--vram", "8", "--gpu-cache", "auto", "--ctx", "131072"], []),
    ("extra_threads_user", ["--ram", "12"], ["-t", "4"]),
    ("extra_jinja_user", ["--ram", "12", "--agent"], ["--no-jinja"]),
    ("old_plugin_8k", ["--ram", "12", "--ctx", "8192", "@oldplugin"], []),       # LAUNCHER-1303 critic (pick-3): a plugin build without the block cap keeps the full block room, says so once
    ("old_plugin_64k", ["--ram", "12", "--ctx", "65536", "@oldplugin"], []),     # ...and says nothing at 64k, where no cut would apply
    ("ngram_user", ["--ram", "12", "--ngram"], []),          # DEFAULTS-1761 (compact-1 a10210de N3): a --ngram of yours the server cannot run (no ngram-simple in HELP_TEXT): one warning with the reason
]


def make_synthetic_model(path, n_layers=40, n_expert=256, ne0=2048, ne1=512):
    """A MoE GGUF with a real header and no data: the file is sparse (its size is what the launcher's decisions read), 40 layers x 3 expert tensors of
    [2048, 512, 256] Q4_K (18 GB in all, like a mid-size MoE), so every decision (fits or not, GPU layers, micro-batch) can be recorded without a download."""
    import struct
    def string(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    infos, off = [], 0
    def add(name, dims, ty, nbytes):
        nonlocal off
        infos.append((name, dims, ty, off))
        off += (nbytes + 31) // 32 * 32
    add("token_embd.weight", [ne0, 32000], 1, ne0 * 32000 * 2)
    for l in range(n_layers):
        add(f"blk.{l}.attn_norm.weight", [ne0], 0, ne0 * 4)
        add(f"blk.{l}.attn_q.weight", [ne0, ne0], 12, ne0 // 256 * 144 * ne0)
        add(f"blk.{l}.ffn_gate_inp.weight", [ne0, n_expert], 0, ne0 * n_expert * 4)
        for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            add(f"blk.{l}.{nm}.weight", [ne0, ne1, n_expert], 12, ne0 // 256 * 144 * ne1 * n_expert)
    kv = [("general.architecture", 8, string("qwen35moe")), ("general.name", 8, string("synthetic-moe")),
          ("qwen35moe.block_count", 4, struct.pack("<I", n_layers)), ("qwen35moe.expert_count", 4, struct.pack("<I", n_expert)),
          ("qwen35moe.expert_used_count", 4, struct.pack("<I", 8)), ("qwen35moe.context_length", 4, struct.pack("<I", 262144)),
          ("qwen35moe.embedding_length", 4, struct.pack("<I", ne0)), ("qwen35moe.attention.head_count", 4, struct.pack("<I", 16)),
          ("qwen35moe.attention.head_count_kv", 4, struct.pack("<I", 2))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    for name, dims, ty, o in infos:
        head += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head)
        sparsefile.truncate(f, len(head) + off)        # sparse: the tensor data is never written


_REAL_OTHER_SERVERS = mc.other_llama_servers
NEW_CASES = {c[0] for c in CASES[CASES.index(next(x for x in CASES if x[0] == "leave_room")):]}


def fake_machine(m, tmp):
    """Patch every outside fact in the launcher module (restored by the caller)."""
    mc.WINDOWS = m["windows"]
    mc.CACHE_DIR = os.path.join(tmp, "cache")
    mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
    mc.mem_total = lambda: m["total"]
    mc._mem_for_server = lambda ram_gb: float(ram_gb) * 1e9 if ram_gb else m["avail"]
    mc.win_memory = lambda: m["win_mem"]
    mc.win_commit = lambda: m["commit"]
    mc.win_dedicated_vram = lambda: m["ded"]
    def _others_mib(m=m):           # LAUNCHER-1133: the other programs' GPU use the counters report: default = the card's total minus the driver's free figure (what the plans were recorded with)
        if "others_mib" in m:
            return m["others_mib"]
        g = mc.pick_gpu_full(m["listing"]) if m.get("listing") else None
        return max(g[3] - g[2], 0) if g else 0
    mc.win_gpu_process_text = lambda: m.get("gpu_proc", "\\\\pc\\gpu process memory(pid_4_luid_0x0_0x1_phys_0)\\dedicated usage|%d" % (_others_mib() * 1048576))
    mc.win_driver_version = lambda name: m["driver"]
    mc.win_cores = lambda: m["cores"]
    mc.list_devices = lambda ls, ttl=60.0: m["listing"]
    mc.list_devices_env = lambda ls, env: m["raw_env"](env) if "raw_env" in m else (1, "")      # LAUNCHER-1501: the raw Vulkan order (no machine has one unless a test sets it)
    mc.nvidia_reports = lambda: m["nvidia"]
    mc.nvidia_driver_present = lambda: m.get("nvidia_driver", False)      # ENGINE-1863: the goldens do not depend on this machine's driver (no exit library on LD_PRELOAD)
    mc.ls_found_line = lambda ls: None
    mc.ls_looked = lambda: "(fake)"
    mc.ls_api = lambda ls: "3"
    mc.lib_api = lambda lib: "3"
    mc.ldd = lambda path: "\tlibggml-base.so.0 => /x/libggml-base.so.0.26.0 (0x0)\n\tlibggml-cpu.so.0 => /x/libggml-cpu.so.0 (0x0)\n"
    mc.stored_key = lambda create=False: "TESTKEY-" + "x" * 24
    mc.vk_cache_cap = lambda ls, model, listing=None: (None, None)
    mc.default_llama_server = lambda refresh=False: os.path.join(tmp, "llama-server")
    mc.python_cmd = lambda: "python3"
    mc.physical_cores = lambda: 10                      # --leave-room leaves two cores free: the golden says -t 8 on any machine (a 2-core CI runner said -t 1)
    mc.planner_answer = lambda model, ctx, ram_gib=None, vram_gib=None: dict(PLANNER_ANSWER)       # ENGINE-029: the planner runs in this process; the answer is fixed here
    # --share-ram counts the llama-servers running on the machine: Linux reads /proc (none, whatever runs here); Windows asks tasklist through subprocess.run,
    # which is faked below and recorded in `calls`
    if mc.other_llama_servers is _REAL_OTHER_SERVERS and not m["windows"]:       # (a test that fakes the list itself, as dense_share_test does, keeps its own)
        mc.other_llama_servers = lambda: []
    mc.win_llama_processes = lambda: []          # MULTIMODEL-003: Windows reads the process list through the process API (no tasklist call): none running
    gguf_plan.free_vram_bytes = lambda: m["free_vram"]
    gguf_plan.gpu_total_free_bytes = lambda: (m["total_vram"], m["free_vram"])
    real_access = os.access
    os.access = lambda p, mode, *a, **k: False if str(p).startswith("/sys/devices/cpu_") else real_access(p, mode, *a, **k)

    calls = []
    def fake_run(cmd, *a, **k):
        calls.append(list(cmd) if isinstance(cmd, (list, tuple)) else cmd)
        out = ""
        if isinstance(cmd, (list, tuple)) and "--help" in cmd:
            out = HELP_TEXT
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")
    mc.subprocess.run = fake_run
    return calls, real_access


def run_case(machine_name, opts, extra, model, tmp, flag="--dry-run", call=None):
    m = MACHINES[machine_name]
    old_plugin = "@oldplugin" in opts           # test-only marker: the plugin library file has no block cap string
    opts = [o for o in opts if o != "@oldplugin"]
    saved = (mc.WINDOWS, mc.CACHE_DIR, mc.KEY_FILE, mc.subprocess.run, os.access, os.environ.copy(), mc.other_llama_servers)
    for k in [k for k in os.environ if k.startswith("MOE_CACHE_") or k in ("LLAMA_API_KEY", "LLAMA_ARG_HOST", "LLAMA_SERVER", "GGML_OP_OFFLOAD_MIN_BATCH", "LD_LIBRARY_PATH")]:
        del os.environ[k]
    out, err = io.StringIO(), io.StringIO()
    rc = None
    extra_result = None
    calls, _ = fake_machine(m, tmp)
    ls = os.path.join(tmp, "llama-server")
    lib = os.path.join(tmp, "libggml-moe-cache.so")
    open(ls, "w").close(); open(lib, "w").write("moe-cache-api=3" if old_plugin else "MOE_CACHE_GPU_BLOCK_CAP_MIB")   # a current build: the plugin reads the block cap (LAUNCHER-1303 c)
    mc.pick_lib = lambda ls_: lib
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if call:
                extra_result = call()
            try:
                rc = mc.server([model, "--llama-server", ls, flag, *opts] + (["--"] + extra if extra else []))
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
                print("SystemExit:", e.code, file=sys.stderr)
    finally:
        mc.WINDOWS, mc.CACHE_DIR, mc.KEY_FILE, mc.subprocess.run, os.access = saved[:5]
        os.environ.clear(); os.environ.update(saved[5])
        mc.other_llama_servers = saved[6]

    def norm(s):
        for a, b in ((model, "<MODEL>"), (tmp, "<TMP>"), (HERE, "<HERE>")):
            s = s.replace(a, b)
        return s
    res = {"rc": rc, "stdout": norm(out.getvalue()), "stderr": norm(err.getvalue()), "calls": [norm(" ".join(map(str, c))) for c in calls]}
    if call:
        res["call"] = extra_result
    return res


class FakeMachine(mc.Machine):
    """Fixed answers, no probes: what a test (or a caller that already measured the machine) passes to launch_plan."""
    def __init__(self, tmp, vram_mib=8188, free_mib=7600, avail=24e9):
        self.tmp, self.vram_mib, self.free_mib, self.avail = tmp, vram_mib, free_mib, avail
    windows = False
    def mem_total(self): return 32 * GIB
    def mem_cap(self): return 28 * GIB
    def mem_for_server(self, ram_gb): return float(ram_gb) * 1e9 if ram_gb else self.avail
    def list_devices(self, ls): return f"Available devices:\n  CUDA0: Fake GPU ({self.vram_mib} MiB, {self.free_mib} MiB free)\n"
    def nvidia_reports(self): return True
    def nvidia_driver(self): return False                  # ENGINE-1863: fixed (no exit library); exit_preload_plan_test turns it on
    def pick_lib(self, ls): return os.path.join(self.tmp, "libggml-moe-cache.so")
    def lib_has_block_cap(self, lib): return True
    def ls_found_line(self, ls): return None
    def ls_looked(self): return "(fake)"
    def ls_api(self, ls): return "3"
    def lib_api(self, lib): return "3"
    def cgroup_limit(self): return None                    # the real one reads this process's cgroup: under cool_run's MemoryMax the plans changed (release-prep-3)
    def llama_candidates(self): return []                 # no other installed llama-server (the real search would read this computer's folders)
    def other_llama_servers(self): return []              # MULTIMODEL-003: the start check is on by default; a llama-server running on this computer must not change the plans
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib), ("MOE_CACHE_PRELOAD", "1")], "preload"
    def vk_cache_cap(self, ls, model, listing=None): return None, None
    def free_vram_bytes(self): return self.free_mib * 2**20
    def gpu_total_free_bytes(self): return (self.vram_mib * 2**20, self.free_mib * 2**20)
    def has_cpu_atom(self): return False
    def has_cpu_core(self): return False
    def planner_answer(self, model, ctx, ram_gib, vram_gib): return {"n_cpu_moe": 21}
    def run(self, cmd, **kw):
        return types.SimpleNamespace(returncode=0, stdout="--cache-ram N\n", stderr="")


def injection_test(model):
    """launch_plan() takes its facts from the Machine it is given, prints nothing when quiet, and a bigger GPU changes the plan."""
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("llama-server", "libggml-moe-cache.so"):
            open(os.path.join(tmp, f), "w").close()
        saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS)
        mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
        mc.WINDOWS = False
        mc.default_llama_server = lambda refresh=False: os.path.join(tmp, "llama-server")
        try:
            plans = []
            for vram, free in ((8188, 7600), (24576, 23000)):
                a, extra, argv = mc.parse_server([model, "--llama-server", os.path.join(tmp, "llama-server"), "--ram", "12", "--no-pin", "--always-plugin", "--plan-json"])
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    plan = mc.launch_plan(a, extra, argv, machine=FakeMachine(tmp, vram, free), quiet=True)
                plans.append(plan)
                ok = out.getvalue() == "" and plan.engine == "plugin" and plan.reasons and plan.cmd[0].endswith("llama-server") and "--n-cpu-moe" in plan.cmd
                print("  " + ("ok  " if ok else "FAIL") + f" injected machine ({vram} MiB GPU): engine {plan.engine}, --n-cpu-moe {plan.n_cpu_moe}, -ub {plan.ub}, nothing printed")
                bad += not ok
            # strictly fewer CPU layers, unless the small GPU already holds every layer (a tiny model such as CI's granite)
            ok = int(plans[1].n_cpu_moe) < int(plans[0].n_cpu_moe) or int(plans[0].n_cpu_moe) == 0
            print("  " + ("ok  " if ok else "FAIL") + f" a bigger GPU keeps more expert layers on the GPU ({plans[0].n_cpu_moe} -> {plans[1].n_cpu_moe} on the CPU)")
            bad += not ok
        finally:
            mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved
    return bad


def vk_pin_test(model):
    """LAUNCHER-1501 through the whole plan (critic of 0194c389, finding 2): the PC layout (iGPU listed as Vulkan0, the 9070 as Vulkan1; raw order the same, plus a
    lavapipe device first in one case) with the hand-over on, and every case where the pin must stay off."""
    raw_devs = [("AMD Radeon(TM) Graphics", 512), ("AMD Radeon RX 9070 XT", 16304)]
    def raw_env(devs):
        def f(env):
            want = [int(x) for x in env["GGML_VK_VISIBLE_DEVICES"].split(",")]
            if max(want) >= len(devs):
                return 134, "Invalid Vulkan device index"
            return 0, "Available devices:\n" + "".join(f"  Vulkan{k}: {devs[i][0]} ({devs[i][1]} MiB, 100 MiB free)\n" for k, i in enumerate(want))
        return f
    igpu_first = ("Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (512 MiB, 400 MiB free)\n  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n")
    MACHINES["win_igpu"] = dict(MACHINES["win"], listing=igpu_first, raw_env=raw_env(raw_devs))
    MACHINES["win_lavapipe"] = dict(MACHINES["win"], listing=igpu_first, raw_env=raw_env([("llvmpipe (LLVM 19.1.7, 256 bits)", 32000)] + raw_devs))
    bad = 0
    def env(**kv):
        return lambda: os.environ.update(kv)
    HO = dict(GGML_SCHED_HANDOVER="1")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            def case(name, mach, opts, extra, setenv, want, no):
                nonlocal bad
                r = run_case(mach, ["--ram", "12"] + opts, extra, model, tmp, call=env(**setenv))
                text = r["stdout"] + r["stderr"]
                miss = [w for w in want if w not in text]
                extra_ = [w for w in no if w in text]
                ok = r["rc"] in (0, None) and not miss and not extra_
                print(("  ok   " if ok else "  FAIL ") + f"vk pin plan: {name}" + ("" if ok else f" (rc {r['rc']}; missing {miss}; unwanted {extra_})"))
                bad += 0 if ok else 1
            case("PC layout, hand-over on -> raw 1, --device Vulkan0, said", "win_igpu", [], [], HO,
                 ["GGML_VK_VISIBLE_DEVICES=1", "--device Vulkan0", "llama.cpp sees only AMD Radeon RX 9070 XT", "so it is Vulkan0 there"], ["--device Vulkan1"])
            case("hand-over 2 (the PC pairs' value) -> pinned, the start line prints =2 not =1", "win_igpu", [], [], dict(GGML_SCHED_HANDOVER="2"),
                 ["GGML_VK_VISIBLE_DEVICES=1", "the hand-over is on (GGML_SCHED_HANDOVER=2)"], ["(GGML_SCHED_HANDOVER=1)"])
            case("lavapipe first in the raw order -> raw 2", "win_lavapipe", [], [], HO, ["GGML_VK_VISIBLE_DEVICES=2", "--device Vulkan0"], ["GGML_VK_VISIBLE_DEVICES=1"])
            case("hand-over off -> the old plan, no variable", "win_igpu", [], [], {}, ["--device Vulkan1"], ["GGML_VK_VISIBLE_DEVICES", "llama.cpp sees only"])
            case("your --device after -- -> yours, no variable", "win_igpu", [], ["--device", "Vulkan0"], HO, [], ["GGML_VK_VISIBLE_DEVICES", "llama.cpp sees only"])
            case("your -ts after -- -> no variable", "win_igpu", [], ["-ts", "1,1"], HO, [], ["GGML_VK_VISIBLE_DEVICES", "llama.cpp sees only"])
            case("--cpu-only -> no variable", "win_igpu", ["--cpu-only"], [], HO, [], ["GGML_VK_VISIBLE_DEVICES", "llama.cpp sees only"])
            case("--multi-gpu -> no variable", "win_igpu", ["--multi-gpu"], [], HO, [], ["GGML_VK_VISIBLE_DEVICES", "llama.cpp sees only"])
            case("--exact -> no variable", "win_igpu", ["--exact"], [], HO, ["--device Vulkan1"], ["llama.cpp sees only"])
            case("your own GGML_VK_VISIBLE_DEVICES, hand-over off -> nothing said", "win_igpu", [], [], dict(GGML_VK_VISIBLE_DEVICES="1"),
                 [], ["is kept", "llama.cpp sees only"])
            case("your own GGML_VK_VISIBLE_DEVICES -> kept, said", "win_igpu", [], [], dict(HO, GGML_VK_VISIBLE_DEVICES="1"),
                 ["your GGML_VK_VISIBLE_DEVICES=1 is kept"], ["llama.cpp sees only"])
            MACHINES["win_dup"] = dict(MACHINES["win"], listing=igpu_first, raw_env=raw_env(raw_devs + [raw_devs[1]]))
            case("one GPU through two drivers -> no pin, the reason printed", "win_dup", [], [], HO, ["--device Vulkan1", "matches 2 of the 3 raw Vulkan devices"], ["llama.cpp sees only"])
    finally:
        for k in ("win_igpu", "win_lavapipe", "win_dup"):
            MACHINES.pop(k, None)
    return bad


def lib_env_test(model):
    """A4-01: NJAE_LIB (moe-cache.bat sets it to the api3 DLL) built for another backend API than llama-server uses gives way to the matching build."""
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("llama-server", "libggml-moe-cache.so", "api2.so", "api3.so"):
            open(os.path.join(tmp, f), "w").close()
        saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS, os.environ.get("MOE_CACHE_LIB"))
        mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
        mc.WINDOWS = False
        mc.default_llama_server = lambda refresh=False: os.path.join(tmp, "llama-server")

        class M(FakeMachine):
            def pick_lib(self, ls): return os.path.join(self.tmp, "api2.so")
            def ls_api(self, ls): return "2"
            def lib_api(self, lib): return "3" if lib.endswith("api3.so") else "2"

        def lib_used(env_lib):
            if env_lib:
                os.environ["MOE_CACHE_LIB"] = env_lib
            else:
                os.environ.pop("MOE_CACHE_LIB", None)
            a, extra, argv = mc.parse_server([model, "--llama-server", os.path.join(tmp, "llama-server"), "--ram", "12", "--no-pin", "--always-plugin", "--plan-json"])
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return mc.launch_plan(a, extra, argv, machine=M(tmp), quiet=True).lib
        try:
            for name, env_lib, want in (("env lib of another API gives way", os.path.join(tmp, "api3.so"), os.path.join(tmp, "api2.so")),
                                        ("env lib of the right API is kept", os.path.join(tmp, "libggml-moe-cache.so"), os.path.join(tmp, "libggml-moe-cache.so")),
                                        ("no env lib: the launcher's pick", None, os.path.join(tmp, "api2.so"))):
                got = lib_used(env_lib)
                ok = got == want
                print("  " + ("ok  " if ok else "FAIL") + f" MOE_CACHE_LIB: {name} ({os.path.basename(got or '')})")
                bad += not ok
        finally:
            mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved[:4]
            if saved[4] is None:
                os.environ.pop("MOE_CACHE_LIB", None)
            else:
                os.environ["MOE_CACHE_LIB"] = saved[4]
    return bad


def exit_preload_plan_test(model):
    """ENGINE-1863 round 3: the plan's LD_PRELOAD with the NVIDIA driver present (the exit library after the plugin) and absent (the plugin alone),
    from the Machine's fixed answer, not from this computer."""
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("llama-server", "libggml-moe-cache.so", "libmoe-cache-exit.so"):
            open(os.path.join(tmp, f), "w").close()
        saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS, os.environ.get("LD_PRELOAD"), os.environ.get("MOE_CACHE_FAST_EXIT"))
        mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
        mc.WINDOWS = False
        mc.default_llama_server = lambda refresh=False: os.path.join(tmp, "llama-server")
        os.environ.pop("LD_PRELOAD", None); os.environ.pop("MOE_CACHE_FAST_EXIT", None)
        plug, ex = os.path.join(tmp, "libggml-moe-cache.so"), os.path.join(tmp, "libmoe-cache-exit.so")

        def preload(driver, *flags):
            class M(FakeMachine):
                def nvidia_driver(self): return driver
            a, extra, argv = mc.parse_server([model, "--llama-server", os.path.join(tmp, "llama-server"), "--ram", "12", "--no-pin", "--always-plugin", "--plan-json", *flags])
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return dict(mc.launch_plan(a, extra, argv, machine=M(tmp), quiet=True).env).get("LD_PRELOAD")
        try:
            for name, driver, flags, want in (("NVIDIA driver present: the exit library after the plugin", True, (), plug + ":" + ex),
                                              ("NVIDIA driver absent: the plugin alone", False, (), plug),
                                              ("NVIDIA driver present, --exact: the plugin alone", True, ("--exact",), plug)):
                got = preload(driver, *flags)
                ok = got == want
                print("  " + ("ok  " if ok else "FAIL") + f" LD_PRELOAD, {name} ({got})")
                bad += not ok
        finally:
            mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved[:4]
            for k, v in (("LD_PRELOAD", saved[4]), ("MOE_CACHE_FAST_EXIT", saved[5])):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return bad


def api_mismatch_test(model):
    """LAUNCHER-1224: a plugin build for another ggml backend API than llama-server (and no build that matches) gives a plan made for stock llama-server (no plugin
    environment, engine stock, the advice printed); with --always-plugin / --fast / --hybrid the start stops with the advice. Matching APIs keep the plugin plan."""
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("llama-server", "libggml-moe-cache.so"):
            open(os.path.join(tmp, f), "w").close()
        saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS, os.environ.get("MOE_CACHE_LIB"))
        mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
        mc.WINDOWS = False
        mc.default_llama_server = lambda refresh=False: os.path.join(tmp, "llama-server")
        os.environ.pop("MOE_CACHE_LIB", None)

        def make(ls_api_, lib_api_):
            class M(FakeMachine):
                def ls_api(self, ls): return ls_api_
                def lib_api(self, lib): return lib_api_
            return M(tmp)

        def plan(machine, *more, named=True):
            a, extra, argv = mc.parse_server([model] + (["--llama-server", os.path.join(tmp, "llama-server")] if named else []) + ["--ram", "12", "--no-pin", "--plan-json", *more])
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    return mc.launch_plan(a, extra, argv, machine=machine, quiet=False), out.getvalue()
            except SystemExit as e:
                return None, str(e.code)
        try:
            p, txt = plan(make("3", "2"))
            env = dict(p.env) if p else {}
            checks = [(p is not None and p.engine == "stock" and not any(k.startswith("MOE_CACHE") or k == "LD_PRELOAD" for k in env) and "api2" in txt and "needs build api3" in txt,
                       "API 3 server, API 2 plugin: stock plan, no plugin environment, the advice printed")]
            p2, txt2 = plan(make("3", "2"), "--always-plugin")
            checks.append((p2 is None and "--always-plugin needs it" in txt2 and "ggml0.26" in txt2, "--always-plugin with the wrong build: stops with the advice"))
            p3, txt3 = plan(make("3", "2"), "--fast")
            checks.append((p3 is None and "--fast needs it" in txt3, "--fast with the wrong build: stops"))
            p4, _ = plan(make("3", "3"))
            checks.append((p4 is not None and p4.engine == "plugin", "matching APIs: the plugin plan is kept"))
            p5, _ = plan(make(None, "2"))
            checks.append((p5 is not None and p5.engine == "plugin", "server API unreadable: nothing assumed, plugin plan kept"))
            # LAUNCHER-1473 end to end (critic 55b96819 item 2): the reach line comes from the synthetic model's real GGUF header (conv_state_parts,
            # gguf_plan.kv_bytes; this synthetic model has no recurrent state, so no checkpoint clause) at 16 GB+ of memory (the 2048 MiB rule) and 208k context;
            # a None from the header path fails here
            p6, txt6 = plan(make("3", "3"), "--ram", "32", "--ctx", "208896")
            checks.append((p6 is not None and "--cache-ram" in p6.cmd and p6.cmd[p6.cmd.index("--cache-ram") + 1] == "2048"
                           and "prompt cache 2048 MiB holds a conversation of about" in txt6 and "longer ones are not kept" in txt6,   # the synthetic model has no recurrent state: no checkpoint clause
                           "208k context, 32 GB: 2048 MiB kept and the reach line printed from the header (LAUNCHER-1473)"))
            checks.append((mc.conv_state_parts(model, 208896, True) is not None, "the synthetic model's header gives a conversation state size (conv_state_parts)"))
            # LAUNCHER-1224 follow-up: another installed server that a plugin build fits is used before the stock fall-back (two fake servers)
            other = os.path.join(tmp, "kit", "llama", "llama-server"); os.makedirs(os.path.dirname(other)); open(other, "w").close()
            lib2 = os.path.join(tmp, "libggml-moe-cache-api2.so"); open(lib2, "w").close()
            class Two(FakeMachine):
                def ls_api(self, ls): return "2" if ls == other else "3"
                def lib_api(self, lib): return "2"
                def pick_lib(self, ls): return lib2 if ls == other else os.path.join(self.tmp, "libggml-moe-cache.so")
                def llama_candidates(self): return [other, os.path.join(self.tmp, "llama-server")]
            p6, txt6 = plan(Two(tmp), named=False)          # found by the launcher's own search (no --llama-server given)
            checks.append((p6 is not None and p6.engine == "plugin" and p6.cmd[0] == other and p6.lib == lib2 and "using " + other in txt6,
                           f"two servers: the one a plugin build fits is used, plugin plan, one line says so ({p6 and p6.cmd[0]}, {p6 and p6.engine})"))
            class TwoNone(Two):
                def llama_candidates(self): return [os.path.join(self.tmp, "llama-server")]
            p7, _ = plan(TwoNone(tmp), named=False)
            p6b, txt6b = plan(Two(tmp))                      # critic of 59abd70: --llama-server on the command line, the same path the search finds: kept
            checks.append((p6b is not None and p6b.engine == "stock" and p6b.cmd[0] != other and "--llama-server " + other in txt6b,
                           "--llama-server given on the command line (same path as the search's): never switched away from, the line names the other server"))
            asked = []
            class TwoWin(Two):
                windows = True
                def nvidia_reports(self): return False
                def win_dedicated_vram(self): return {}
                def win_driver_version(self, name): return "1.0"
                def list_devices(self, ls):
                    asked.append(ls)
                    return ("Available devices:\n  Vulkan0: New GPU (16304 MiB, 15000 MiB free)\n" if ls == other else "Available devices:\n  Vulkan0: Old GPU (8188 MiB, 2000 MiB free)\n")
            mc.WINDOWS = True
            try:
                p9, txt9 = plan(TwoWin(tmp), named=False)
            finally:
                mc.WINDOWS = False
            checks.append((p9 is not None and p9.cmd[0] == other and other in asked and "New GPU" in txt9 and
                           any("New GPU" in l and "GiB free" in l for l in txt9.splitlines()[txt9.splitlines().index(next(l for l in txt9.splitlines() if "using " + other in l)):]),
                           f"Windows: after the switch the device listing and the GPU pick are read from the new server ({[os.path.basename(os.path.dirname(x)) for x in asked]})"))
            checks.append((p7 is not None and p7.engine == "stock", "no other matching server: the stock plan, as before"))
            saved_def = mc.default_llama_server
            mc.default_llama_server = lambda refresh=False: os.path.join(tmp, "somewhere-else", "llama-server")      # the user named this server (not the launcher's find)
            try:
                p8, txt8 = plan(Two(tmp))
            finally:
                mc.default_llama_server = saved_def
            checks.append((p8 is not None and p8.engine == "stock" and p8.cmd[0] != other and "--llama-server " + other in txt8,
                           "a server the user named is kept: stock plan, the line names the matching server to use instead"))
            for ok, what in checks:
                print("  " + ("ok  " if ok else "FAIL") + " API mismatch: " + what)
                bad += not ok
        finally:
            mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved[:4]
            if saved[4] is not None:
                os.environ["MOE_CACHE_LIB"] = saved[4]
    return bad


def leave_room_test(model):
    """--leave-room (owner 2026-10-30): RAM = total minus max(8 GiB, 25 %), 2 GB of GPU memory kept free, -t = physical cores - 2, the low-priority marker;
    a --ram or -t the user gave is kept."""
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("llama-server", "libggml-moe-cache.so"):
            open(os.path.join(tmp, f), "w").close()
        saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS)
        mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key")
        mc.WINDOWS = False
        mc.default_llama_server = lambda refresh=False: os.path.join(tmp, "llama-server")

        class M(FakeMachine):
            def physical_cores(self): return 16

        def plan(*more):
            a, extra, argv = mc.parse_server([model, "--llama-server", os.path.join(tmp, "llama-server"), "--no-pin", "--always-plugin", "--plan-json", *more])
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return mc.launch_plan(a, extra, argv, machine=M(tmp, 16304, 15000, avail=30e9), quiet=True)
        try:
            base, lr, lr_ram, lr_t = plan(), plan("--leave-room"), plan("--leave-room", "--ram", "12"), plan("--leave-room", "--", "-t", "4")
            checks = [
                (base.a.ram is None and "MOE_CACHE_LEAVE_ROOM" not in dict(base.env) and "-t" not in base.cmd, "without it: no --ram, no -t, no marker"),
                (lr.a.ram == "25.7", f"RAM: 32 GiB minus 8 GiB = 25.7 GB ({lr.a.ram})"),
                (dict(lr.env).get("MOE_CACHE_LEAVE_ROOM") == "1", "low-priority marker in the environment"),
                (lr.cmd[lr.cmd.index("-t") + 1] == "14" if "-t" in lr.cmd else False, "-t 14 on 16 physical cores"),
                (int(lr.n_cpu_moe) >= int(base.n_cpu_moe), f"2 GB of GPU memory kept free: no more GPU expert layers than without ({base.n_cpu_moe} -> {lr.n_cpu_moe} on the CPU)"),
                (lr_ram.a.ram == "12", "--ram 12 given: kept"),
                (lr_t.cmd.count("-t") == 1 and lr_t.cmd[lr_t.cmd.index("-t") + 1] == "4", "-t 4 given: kept, no second -t"),
            ]
            for ok, what in checks:
                print("  " + ("ok  " if ok else "FAIL") + " --leave-room: " + what)
                bad += not ok
        finally:
            mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved
    return bad


def page_test(model):
    """The control page's plan (ui.plan_model) comes from the launcher's plan: same engine, same GPU layers, same micro-batch, same KV type as `server --plan-json`
    for the arguments the page's Start button passes, on both fake machines, for exact / fast / hybrid, stock / plugin, 8k..256k."""
    tmpd = _mkdtemp()
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmpd, "xdg"); os.environ["XDG_CONFIG_HOME"] = os.path.join(tmpd, "cfg")
    import moe_cache_ui as ui
    bad = 0
    settings = [dict(mode="exact", engine="auto", ctx=8192, ram="12"), dict(mode="exact", engine="auto", ctx=131072, ram="12"), dict(mode="exact", engine="auto", ctx=262144, ram="12"),
                dict(mode="fast", engine="auto", ctx=131072, ram="12"), dict(mode="hybrid", engine="auto", ctx=8192, ram="12"), dict(mode="exact", engine="stock", ctx=8192, ram="12"),
                dict(mode="exact", engine="plugin", ctx=65536, ram="32"), dict(mode="exact", engine="auto", ctx=8192, ram="32"), dict(mode="exact", engine="auto", ctx=65536, ram="12", agent=True)]
    for mname in MACHINES:
        for st in settings:
            args = ui.server_args(dict(model=model, ctx=st["ctx"], ram=st["ram"], mode=st["mode"], engine=st["engine"], agent=st.get("agent", False)))
            i = args.index("--")
            ui.PagePlanMachine._devices.clear()
            r = run_case(mname, args[1:i], args[i + 1:], model, tmpd, flag="--plan-json",
                         call=lambda: (lambda o: {"kind": o.get("kind"), "numbers": o.get("numbers")})(ui.plan_model(model, st["ram"], None, st["ctx"], st["mode"], st.get("agent", False), st["engine"], None, None)))
            try:
                plan = json.loads(r["stdout"])
                page = r["call"]
                kv = plan["kv_cache"]
                ok = ((page["kind"] == "stock") == (plan["engine"] == "stock") and page["numbers"]["n_cpu_moe"] == int(plan["n_cpu_moe"]) and
                      page["numbers"]["ub"] == int(plan["micro_batch"]) and page["numbers"]["kv_cache"] == kv)
            except Exception as e:
                ok, plan, page = False, {}, {"err": repr(e), "r": r}
            print("  " + ("ok  " if ok else "FAIL") + f" page = launcher: {mname} {st['mode']}/{st['engine']} ctx {st['ctx']}" + ("" if ok else f"   page {page}   launcher {plan.get('engine')} {plan.get('n_cpu_moe')} {plan.get('micro_batch')} {plan.get('kv_cache')}"))
            bad += not ok
    return bad


REAL_MODEL_FP = "13211155424:4a73923cb22ef80a"   # Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf (the laptop's dense_fits file); the header twin stands for this file


def fingerprint(model):
    import hashlib
    h = hashlib.sha256()
    with open(model, "rb") as f:
        h.update(f.read(1 << 20))
    return f"{os.path.getsize(model)}:{h.hexdigest()[:16]}"


def plan_file_problems(plan):
    """The plan file (plan["settings"], bin/moe_cache_planfile.py) must describe the command the launcher built: schema, one row per setting, source from the fixed list,
    a reason on every row, and the values of --n-cpu-moe, -ub, -c and the KV types equal to what is in argv. Returns the problems (empty = fine)."""
    st = plan.get("settings")
    if not isinstance(st, dict) or st.get("schema") != 1 or not st.get("settings"):
        return ["no plan file content"]
    bad, rows, argv = [], {r["setting"]: r for r in st["settings"]}, plan["argv"]
    for r in st["settings"]:
        if r["source"] not in ("probe", "measured", "constant", "user", "llama") or not str(r.get("why", "")).strip():
            bad.append(f"row {r.get('setting')}: source/reason missing")
    def after(*names):
        v = None
        for i, x in enumerate(argv):
            if x in names and i + 1 < len(argv):
                v = argv[i + 1]
        return v
    for key, names in (("n_cpu_moe", ("--n-cpu-moe", "-ncmoe")), ("ub", ("-ub", "--ubatch-size")), ("context", ("-c", "--ctx-size")), ("load_mode", ("--load-mode",))):
        if key not in rows or rows[key]["value"] != after(*names):
            bad.append(f"row {key}: {rows.get(key, {}).get('value')!r} but the command has {after(*names)!r}")
    return bad


def gpu_plan_test(model):
    """LAUNCHER-1954: --gpu-plan prints the planned GPU memory per part and --kv-pool refuses a plan whose KV cache is under the floor."""
    import gguf_plan as gp
    bad = 0
    def check(ok, what):
        nonlocal bad
        print(("  ok   " if ok else "  FAIL ") + what)
        bad += 0 if ok else 1
    GiB = 2**30
    with tempfile.TemporaryDirectory() as tmp:
        r0 = run_case("linux", ["--vram", "8"], [], model, tmp)
        check("GPU plan" not in r0["stdout"], "without --gpu-plan: no GPU plan lines")
        r1 = run_case("linux", ["--vram", "8", "--gpu-plan"], [], model, tmp)
        out = r1["stdout"]
        lines = [l for l in out.splitlines() if "GPU plan" in l]
        check(len(lines) == 2 and all(w in lines[0] for w in ("weights", "KV", "compute buffers", "others", "pinned")) and "not a measurement" in lines[1],
              f"--gpu-plan: one line of parts (weights, KV, compute buffers, others, pinned) and one total line that says it is a plan ({len(lines)} lines)")
        check(r1["rc"] == 0, "--gpu-plan: exit 0")
        # agy follow-up N2: llama-server reads LLAMA_ARG_CACHE_TYPE_K / _V from the INHERITED environment, so the real run's GPU plan must too
        os.environ["LLAMA_ARG_CACHE_TYPE_K"] = os.environ["LLAMA_ARG_CACHE_TYPE_V"] = "q4_0"
        try:
            rq4 = run_case("linux", ["--vram", "8", "--gpu-plan"], [], model, tmp)
        finally:
            del os.environ["LLAMA_ARG_CACHE_TYPE_K"], os.environ["LLAMA_ARG_CACHE_TYPE_V"]
        l4 = [l for l in rq4["stdout"].splitlines() if "GPU plan at" in l]
        check(l4 and " KV q4_0:" in l4[0], f"--gpu-plan reads LLAMA_ARG_CACHE_TYPE_K / _V from the inherited environment ({l4[:1]})")
        # LAUNCHER-2008 (N-F1): an empty launcher value does not hide a real inherited type; a non-empty launcher value still wins
        os.environ["LLAMA_ARG_CACHE_TYPE_K"], os.environ["LLAMA_ARG_CACHE_TYPE_V"] = "q4_0", "q8_0"
        try:
            check(mc.inherited_kv_env([("LLAMA_ARG_CACHE_TYPE_K", "")]) == [("LLAMA_ARG_CACHE_TYPE_K", "q4_0"), ("LLAMA_ARG_CACHE_TYPE_V", "q8_0")], "inherited KV types: an empty value in the launcher's env list does not hide the inherited one")
            check(mc.inherited_kv_env([("LLAMA_ARG_CACHE_TYPE_K", "f16")]) == [("LLAMA_ARG_CACHE_TYPE_V", "q8_0")], "inherited KV types: a non-empty launcher value still wins")
            os.environ["LLAMA_ARG_CACHE_TYPE_V"] = ""
            check(mc.inherited_kv_env([]) == [("LLAMA_ARG_CACHE_TYPE_K", "q4_0")], "inherited KV types: an empty inherited value counts as not set")
        finally:
            del os.environ["LLAMA_ARG_CACHE_TYPE_K"], os.environ["LLAMA_ARG_CACHE_TYPE_V"]
        # the parts from the command itself
        base = ["llama-server", "-m", model, "-c", "32768", "-ub", "512", "-np", "1", "-ctk", "f16", "-ctv", "f16", "--n-cpu-moe", "0"]
        p0 = gp.gpu_plan_parts(model, base, [], 8.0, None)
        check(p0 and p0["kv"] is not None and abs(p0["kv"] - gp.kv_bytes(model, 32768, n_seq=1, ub=512) / GiB) < 1e-6 and p0["kv"] > 0.1, f"KV: the same bytes as kv_bytes at -c 32768 -np 1 (got {p0 and p0['kv']})")
        pq = gp.gpu_plan_parts(model, base[:-4] + ["-ctk", "q8_0", "-ctv", "q8_0", "--n-cpu-moe", "0"], [], 8.0, None)
        check(pq and p0 and pq["kv"] < p0["kv"], "KV: q8_0 is smaller than f16")
        # agy 29960530: the plan sizes the K and V types as given (a pair, or one non-q8 type), not "q8_0 or f16"; f16/f16 and q8_0/q8_0 are the numbers they always were
        def _kvp(k, v, env=()):
            return gp.gpu_plan_parts(model, base[:-6] + (["-ctk", k] if k else []) + (["-ctv", v] if v else []) + ["--n-cpu-moe", "0"], list(env), 8.0, None)
        pf, pk8 = _kvp("f16", "f16"), _kvp("q8_0", "q8_0")
        check(abs(pf["kv_total"] - p0["kv_total"]) < 1e-12 and abs(pk8["kv_total"] - pq["kv_total"]) < 1e-12 and pk8["kv_total"] < pf["kv_total"], "KV: f16/f16 and q8_0/q8_0 are sized as before")
        for k, v in (("q8_0", "f16"), ("f16", "q8_0"), ("q8_0", "q4_0")):
            pm = _kvp(k, v)
            want = gp.kv_bytes(model, 32768, kv_q8=(k, v), n_seq=1, ub=512) / GiB
            check(abs(pm["kv_total"] - want) < 1e-9 and pm["kv_type"] == f"{k}/{v}", f"KV: -ctk {k} -ctv {v} is sized as that pair, and the plan line names it ({pm['kv_total']:.4f} GiB, label {pm['kv_type']})")
        check(abs(_kvp("q8_0", "f16")["kv_total"] - pk8["kv_total"]) > 1e-6 and _kvp("q8_0", "f16")["kv_total"] < pf["kv_total"], "KV: -ctk q8_0 -ctv f16 is neither the q8_0 nor the f16 size")
        pq4 = _kvp("q4_0", "q4_0")
        check(pq4["kv_total"] < pk8["kv_total"] - 1e-6, f"KV: q4_0 / q4_0 is smaller than q8_0 / q8_0 (it was sized as f16: {pq4['kv_total']:.4f} vs {pk8['kv_total']:.4f} GiB)")
        pe = _kvp(None, None, [("LLAMA_ARG_CACHE_TYPE_K", "q8_0"), ("LLAMA_ARG_CACHE_TYPE_V", "q8_0")])
        check(abs(pe["kv_total"] - pk8["kv_total"]) < 1e-12, "KV: the LLAMA_ARG_CACHE_TYPE_K / _V variables are read when no flag is given")
        for bad_pool in (float("nan"), float("inf"), -1.0):
            why = gp.kv_pool_problem(p0, bad_pool)
            check(why and "invalid KV floor" in why, f"--kv-pool {bad_pool}: refused as an invalid floor, not passed as a vacuous check")
        pn = gp.gpu_plan_parts(model, base[:-1] + ["40"], [], 8.0, None)
        lay = gp.model_layout(model)
        check(pn and abs((p0["weights"] - pn["weights"]) * GiB - sum(lay["expert_bytes_by_layer"].values())) < 1024, "weights: --n-cpu-moe 40 takes every expert layer off the GPU")
        pc = gp.gpu_plan_parts(model, base + ["-ngl", "0"], [], 8.0, None)
        check(pc and pc["cpu_only"] and pc["weights"] == 0.0 and pc["kv"] == 0.0 and pc["total"] == 0.0, "-ngl 0: nothing planned on the GPU")
        check(abs(pc["kv_total"] - p0["kv"]) < 1e-9 and gp.kv_pool_problem(pc, p0["kv"] - 0.1) is None and "keeps only %.2f GiB" % p0["kv"] in (gp.kv_pool_problem(pc, p0["kv"] + 0.1) or ""),
              "-ngl 0: the KV sits in host RAM but --kv-pool floors the TOTAL KV: under it passes, over it is refused with the real number")
        pd = gp.gpu_plan_parts(model, base + ["--device", "none"], [], 8.0, None)
        check(pd["cpu_only"] and gp.kv_pool_problem(pd, 0.01) is None, "--device none: a --kv-pool under the total KV passes")
        check("total KV" in gp.gpu_plan_lines(pc)[0] and "KV on the GPU 0.00 GiB" in gp.gpu_plan_lines(pc)[0], "--gpu-plan on a CPU-only command: the GPU KV and the total KV are both shown")
        pe = gp.gpu_plan_parts(model, base, [("MOE_CACHE_HOST_RESERVE_MIB", "2048")], 8.0, 0.5)
        check(pe["pinned"] == 2.0 and pe["others"] == 0.5 and abs(pe["total"] - (pe["weights"] + pe["kv"] + pe["compute"] + 0.5)) < 1e-9, "pinned is shown but is host memory, not in the total; others are in it")
        check(gp.gpu_plan_parts(os.path.join(tmp, "missing.gguf"), base, [], 8.0, None) is None and "could not be read" in gp.gpu_plan_lines(None)[0], "an unreadable model: no plan, and the line says so")
        # --kv-pool: a floor, never a silent shrink
        kv_gib = p0["kv"]
        check(gp.kv_pool_problem(p0, kv_gib - 0.1) is None and gp.kv_pool_problem(p0, kv_gib + 0.1) and "keeps only" in gp.kv_pool_problem(p0, kv_gib + 0.1), "kv_pool_problem: at or over the floor is fine, under it says what the plan keeps")
        check("cannot be sized" in (gp.kv_pool_problem({"kv": None}, 1.0) or ""), "kv_pool_problem: a KV cache that cannot be sized refuses (the floor cannot be checked)")
        r2 = run_case("linux", ["--vram", "8", "--kv-pool", "1000"], [], model, tmp)
        check(r2["rc"] == 1 and "--kv-pool 1000 GiB" in r2["stderr"] and "REFUSE" in r2["stderr"], f"--kv-pool 1000: --dry-run says the plan is refused and exits 1 (rc {r2['rc']})")
        r3 = run_case("linux", ["--vram", "8", "--kv-pool", "0.01"], [], model, tmp)
        check(r3["rc"] == 0 and "--kv-pool" not in r3["stderr"], "--kv-pool 0.01: the plan keeps it, nothing said, exit 0")
        r4 = run_case("linux", ["--vram", "8", "--kv-pool", "0"], [], model, tmp)
        check(r4["rc"] != 0 or "out of range" in r4["stderr"] or "--kv-pool" in r4["stderr"], "--kv-pool 0 is not a floor: refused by the option check")
    return bad


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    record = "--record" in sys.argv
    global GOLDEN
    synth_dir = None
    twin = "--twin35b" in sys.argv       # critic d76e9601 N5(5): the real-header golden file, compared in CI on the header twin (tests/twin35b.py: every tensor's name and size, no weights)
    if twin:
        synth_dir = _mkdtemp()
        from twin35b import make_twin
        model = os.path.join(synth_dir, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
        make_twin(model)
    elif args:
        model = args[0]
    else:                                      # no model: the synthetic one (CI, any machine); its golden file is tests/launch_plan_golden_synth.json
        synth_dir = _mkdtemp()
        model = os.path.join(synth_dir, "synthetic-moe.gguf")
        make_synthetic_model(model)
        GOLDEN = os.path.join(HERE, "tests", "launch_plan_golden_synth.json")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mname in MACHINES:
            for cname, opts, extra in CASES:
                results[f"{mname}/{cname}"] = run_case(mname, opts, extra, model, tmp)
    fp = fingerprint(model)
    inj_bad = injection_test(model) + vk_pin_test(model) + lib_env_test(model) + exit_preload_plan_test(model) + api_mismatch_test(model) + leave_room_test(model) + page_test(model) + gpu_plan_test(model)
    # --plan-json is the same plan as --dry-run: the lines the page shows (dry_run_lines) are the dry run's lines in the same order, nothing else is printed
    consistent_bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for mname in MACHINES:
            for cname, opts, extra in CASES:
                r = run_case(mname, opts, extra, model, tmp, flag="--plan-json")
                base = results[f"{mname}/{cname}"]
                if base["rc"] not in (None, 0):          # the dry run stops with an error (e.g. --mtp on a model without an MTP head): same error, same code
                    err_b = [l for l in base["stderr"].splitlines() if l.startswith("SystemExit:")]
                    err_r = [l for l in r["stderr"].splitlines() if l.startswith("SystemExit:")]
                    if r["rc"] != base["rc"] or err_r != err_b:
                        consistent_bad += 1
                        print("  FAIL", f"{mname}/{cname}", "--plan-json does not stop like --dry-run:", err_b[:1], err_r[:1])
                    continue
                want = [l for l in (base["stdout"] + base["stderr"]).splitlines() if l.strip()]
                if base["rc"] not in (0, None):      # a refusal (SystemExit) is the same refusal, with the same message, and no plan
                    msg = lambda x: [l for l in x["stderr"].splitlines() if l.startswith("SystemExit")]
                    if r["rc"] != base["rc"] or msg(r) != msg(base):
                        consistent_bad += 1
                        print("  FAIL", f"{mname}/{cname}", "--plan-json refuses differently from --dry-run")
                    continue
                try:
                    plan = json.loads(r["stdout"])
                    got = [l.replace(tmp, "<TMP>").replace(model, "<MODEL>").replace(HERE, "<HERE>") for l in plan["dry_run_lines"]]
                    ok = got == want and r["stderr"] == "" and plan["engine"] in ("stock", "plugin") and plan["argv"]
                    bad_rows = plan_file_problems(plan)
                    if bad_rows:
                        ok = False
                        got = bad_rows
                except Exception as e:
                    ok = False
                    got = [str(e)]
                if not ok:
                    consistent_bad += 1
                    print("  FAIL", f"{mname}/{cname}", "--plan-json differs from --dry-run")
                    for x, y in zip(want + [""] * len(got), got + [""] * len(want)):
                        if x != y:
                            print("      dry-run :", x[:200]); print("      plan-json:", y[:200]); break
    consistent_bad += inj_bad
    if consistent_bad:
        print(f"{consistent_bad} checks failed (--plan-json vs --dry-run, injected machine)")
    if record:
        if twin:                      # DEFAULTS-1761: the twin stands for the real file, so the golden file keeps the real file's fingerprint (8b81db63 wrote the twin's)
            fp = REAL_MODEL_FP
        json.dump({"model": fp, "cases": results}, open(GOLDEN, "w"), indent=1, sort_keys=True)
        print(f"recorded {len(results)} cases for model {fp}")
        return 1 if consistent_bad else 0
    gold = json.load(open(GOLDEN))
    bad = 0
    # every case must at least run (no traceback) on any model
    for k, r in results.items():
        if "Traceback" in r["stderr"]:
            print("  FAIL", k, "traceback"); bad += 1
    want_fp = REAL_MODEL_FP if twin else fp
    if gold["model"] != want_fp:      # DEFAULTS-1761 (rule 8): never a quiet smoke test; a model the golden file was not recorded for fails with the reason
        if twin:
            why = f"it was recorded for {gold['model']}, not for the file the twin stands for ({REAL_MODEL_FP}); re-record with that file or --twin35b --record"
        elif fp == REAL_MODEL_FP:
            why = f"it was recorded for {gold['model']}, but this is the recorded model ({fp}): re-record with this file and --record"
        else:
            why = (f"it is for model {gold['model']}, this one is {fp} (a different file): the plans were not compared, only the no-traceback "
                   f"and --plan-json checks ran ({len(results)} cases); use {REAL_MODEL_FP.split(':')[0]}-byte Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf, "
                   "--twin35b, or no model (the synthetic golden file)")
        print(f"  FAIL golden file {os.path.basename(GOLDEN)} not compared: {why}")
        return 1
    for k, r in sorted(results.items()):
        g = gold["cases"].get(k)
        if g is None and k.split("/", 1)[1] in NEW_CASES:           # recorded for the synthetic model only (the real-model golden file predates them)
            continue
        if g != r:
            bad += 1
            print("  FAIL", k)
            for key in ("rc", "stdout", "stderr", "calls"):
                if g and g[key] != r[key]:
                    a, b = (g[key] if isinstance(g[key], str) else "\n".join(g[key])).splitlines(), (r[key] if isinstance(r[key], str) else "\n".join(r[key])).splitlines()
                    for x, y in zip(a + [""] * len(b), b + [""] * len(a)):
                        if x != y:
                            print(f"      {key}: golden  {x[:240]}\n      {key}: now     {y[:240]}")
                            break
    print(f"{len(results) - bad} of {len(results)} cases identical to the golden file; --plan-json agrees with --dry-run in {len(results) - consistent_bad}")
    return 1 if (bad or consistent_bad) else 0


if __name__ == "__main__":
    try:
        rc = main()
    finally:
        import shutil
        for d in _OWN_TMP:                 # only our own folders: another run's launch-plan-xxxx stay in place
            shutil.rmtree(d, ignore_errors=True)
    sys.exit(rc)
