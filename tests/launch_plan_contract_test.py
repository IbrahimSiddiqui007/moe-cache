#!/usr/bin/env python3
"""LAUNCHER-1747 A.1: the launch-plan contract v1 (rust/moe-cache-cli/CONTRACT.md), checked on every golden run.
The cases x 2 fake machines of tests/launch_plan_test.py run with --plan-json on the synthetic header and on the Qwen3.6-35B-A3B-UD-IQ3_XXS header twin
(268 runs, through that test's own run_case, so this test follows its fakes when they move). Every plan must validate against
rust/moe-cache-cli/contract/launch_plan.v1.schema.json (a key added, removed or retyped fails until the schema is changed on purpose), every refusal must
leave no plan and one "SystemExit:" line, and the machine-facts files rust/moe-cache-cli/contract/facts/*.v1.json must equal what the fake machines answer
(the input half of the contract, read by the Rust side). CPU only, no download.
   python3 tests/launch_plan_contract_test.py                 check
   python3 tests/launch_plan_contract_test.py --write-facts   rewrite the facts files from the fake machines (a contract change: say so in CONTRACT.md)
   python3 tests/launch_plan_contract_test.py --write-env     record the environment names (a new or dropped name fails otherwise)
   python3 tests/launch_plan_contract_test.py --emit DIR      also write one bundle per run (argv, facts name, expected rc/stdout/stderr/calls/plan) for the Rust parity harness,
                                                              and DIR/_manifest.json with the run counts
   python3 tests/launch_plan_contract_test.py --emit-gguf DIR also write the GGUF reader fixtures and DIR/oracle.json (what planner/gguf_plan.py's reader gives
                                                              on each) for the Rust reader's parity test; the fixtures are checked on every run either way"""
import io, json, os, re, struct, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
CONTRACT = os.path.join(HERE, "rust", "moe-cache-cli", "contract")
SCHEMA = os.path.join(CONTRACT, "launch_plan.v1.schema.json")
EXPECTED_RUNS = 268     # the frozen run count of contract v1 (rust/moe-cache-cli/CONTRACT.md): changed only with a line in its change log
_argv, sys.argv = sys.argv, sys.argv[:1]          # launch_plan_test reads sys.argv at import time only in main(); keep ours apart anyway
import launch_plan_test as lp                     # noqa: E402
from twin35b import make_twin                     # noqa: E402
import gguf_build                                 # noqa: E402
sys.argv = _argv
mc = lp.mc
sys.path.insert(0, os.path.join(HERE, "planner"))
import gguf_plan                                  # noqa: E402
import plan as plan_py                            # noqa: E402  (planner/plan.py: its built-in reader is in the reader oracle)

_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is(v, t):
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t])


def validate(v, s, path="$"):
    """The JSON Schema subset the contract uses (type, enum, properties, required, additionalProperties: false, items). -> list of problems."""
    bad = []
    if "enum" in s and v not in s["enum"]:
        return [f"{path}: {v!r} not in {s['enum']}"]
    if "type" in s:
        ts = s["type"] if isinstance(s["type"], list) else [s["type"]]
        if not any(_is(v, t) for t in ts):
            return [f"{path}: {type(v).__name__} is not {'/'.join(ts)}"]
    if isinstance(v, dict) and "properties" in s:
        for k in s.get("required", []):
            if k not in v:
                bad.append(f"{path}: key {k!r} missing")
        for k, x in v.items():
            if k in s["properties"]:
                bad += validate(x, s["properties"][k], f"{path}.{k}")
            elif s.get("additionalProperties") is False:
                bad.append(f"{path}: key {k!r} is not in the contract")
    if isinstance(v, list) and "items" in s:
        for i, x in enumerate(v):
            bad += validate(x, s["items"], f"{path}[{i}]")
    return bad


def machine_facts(name, tmp):
    """C1a: what the fake machine `name` answers to every probe the plan path asks (the faked module functions, called after lp.fake_machine)."""
    m = lp.MACHINES[name]
    saved = {k: getattr(mc, k) for k in dir(mc) if callable(getattr(mc, k, None))}
    saved_os = (mc.WINDOWS, mc.CACHE_DIR, mc.KEY_FILE, mc.subprocess.run, os.access)
    try:
        lp.fake_machine(m, tmp)
        ls = "<TMP>/llama-server"
        help_out = mc.subprocess.run([ls, "--help"], capture_output=True, text=True).stdout
        facts = {
            "schema": 1, "machine": name, "windows": mc.WINDOWS,
            "mem_total_bytes": mc.mem_total(), "mem_available_bytes": mc._mem_for_server(None),
            "win_memory": list(mc.win_memory()), "win_commit": list(mc.win_commit()), "win_dedicated_vram": mc.win_dedicated_vram(),
            "win_gpu_process_text": mc.win_gpu_process_text(), "win_driver_version": mc.win_driver_version("any"),
            "win_cores": [[e, list(c)] for e, c in mc.win_cores()], "physical_cores": mc.physical_cores(),
            "list_devices": mc.list_devices(ls), "list_devices_env": list(mc.list_devices_env(ls, {})), "nvidia_reports": mc.nvidia_reports(),
            "ls_found_line": mc.ls_found_line(ls), "ls_looked": mc.ls_looked(), "ls_api": mc.ls_api(ls), "lib_api": mc.lib_api("lib"),
            "ldd": mc.ldd(ls), "vk_cache_cap": list(mc.vk_cache_cap(ls, "m")), "python_cmd": mc.python_cmd(),
            "stored_key": mc.stored_key(), "default_llama_server": mc.default_llama_server().replace(tmp, "<TMP>"),
            "free_vram_bytes": lp.gguf_plan.free_vram_bytes(), "gpu_total_free_bytes": list(lp.gguf_plan.gpu_total_free_bytes()),
            "planner_answer": mc.planner_answer("m", 8192), "llama_server_help": help_out,
            "cgroup_mem_limit": mc.cgroup_mem_limit(), "other_llama_servers": [], "win_llama_processes": mc.win_llama_processes(),
            "cpu_hybrid_sysfs": False,
            "files": {"llama_server": "", "plugin_lib": "NJAE_GPU_BLOCK_CAP_MIB (\"moe-cache-api=3\" for the @oldplugin cases)"},
        }
        return facts
    finally:
        for k, f in saved.items():
            setattr(mc, k, f)
        mc.WINDOWS, mc.CACHE_DIR, mc.KEY_FILE, mc.subprocess.run, os.access = saved_os


def field_identical(a, b):
    """C5: equal JSON values, key order free, an int equals a float of the same value, a bool never equals a number (stricter than Python's ==)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(field_identical(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(field_identical(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def env_names():
    """C1b: every environment name the launcher and planner read (NJAE_*, LLAMA_ARG_*). The parse rule of each is A.2's job (CONTRACT.md). Names only
    (critic b6568ea4 F6: a file list failed every branch that moved code); a name added or dropped fails the run (record it with --write-env, and the Rust port owes it); a changed parse rule alone is a NOTE."""
    import glob, re
    import ast
    out, uses = {}, {}
    for f in sorted(glob.glob(os.path.join(HERE, "bin", "*.py")) + glob.glob(os.path.join(HERE, "planner", "*.py"))):
        text = open(f, encoding="utf-8").read()
        for name in set(re.findall(r"\b(?:MOE_CACHE|LLAMA_ARG)_[A-Z0-9_]*[A-Z0-9]", text)):
            out.setdefault(name, []).append(os.path.relpath(f, HERE))
        tree = ast.parse(text)
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"(?:MOE_CACHE|LLAMA_ARG)_[A-Z0-9_]*[A-Z0-9]", n.value):
                uses.setdefault(n.value, set()).add(env_use(n, parents))
    names = sorted(out)
    return {"schema": 1, "names": names, "uses": {k: sorted(uses.get(k, ["named only in text"])) for k in names}}


def env_use(node, parents):
    """C1b parse rule of one place a name is used, as Python writes it (line moves do not change it): "written" (a key of an env dict, or env[NAME] = ...),
    "read: <the whole expression that reads and parses it>", or "listed: <the statement>" for a name in a tuple or list that a loop then reads."""
    import ast
    p = parents.get(node)
    if (isinstance(p, ast.Dict) and node in p.keys) or (isinstance(p, ast.Subscript) and isinstance(p.ctx, ast.Store)):
        return "written"
    if isinstance(p, ast.Call) and isinstance(parents.get(p), ast.Subscript) and isinstance(parents.get(p).ctx, ast.Store):
        return "written"
    if isinstance(p, (ast.Tuple, ast.List, ast.Set)):
        s = p
        while not isinstance(s, ast.stmt) and parents.get(s) is not None:
            s = parents[s]
        return "listed: " + ast.unparse(s).split("\n")[0][:240]
    e = node
    while isinstance(parents.get(e), (ast.Call, ast.Attribute, ast.BoolOp, ast.Compare, ast.UnaryOp, ast.Subscript, ast.IfExp, ast.BinOp)):
        e = parents[e]
    if e is node:
        s = node
        while not isinstance(s, ast.stmt) and parents.get(s) is not None:
            s = parents[s]
        return "named: " + ast.unparse(s).split("\n")[0][:240]
    return "read: " + ast.unparse(e)[:400]


class _Reads:
    """C1a's 'not covered' list: what the golden runs read that the fakes do not replace (files opened, folders listed, programs started, which() and
    os.cpu_count() calls, environment names), paths masked. Recorded during the runs only; contract/reads.v1.json holds it (--write-env)."""
    on = False
    subs = []
    seen = {"env": set(), "open": set(), "listdir": set(), "run": set(), "which": set(), "cpu_count": set()}

    @classmethod
    def mask(cls, p):
        import re
        p = os.fsdecode(p) if isinstance(p, bytes) else str(p)
        for a, b in cls.subs:
            if a:
                p = p.replace(a, b)
        return re.sub(r"tmp[a-z0-9_]{8}", "<R>", p)

    @classmethod
    def hook(cls, ev, args):
        if not cls.on:
            return
        if ev == "open" and isinstance(args[0], (str, bytes)):
            p = os.fsdecode(args[0])
            if not p.endswith((".py", ".pyc")) and not p.startswith((sys.prefix, sys.base_prefix)):
                cls.seen["open"].add(cls.mask(p))
        elif ev in ("os.listdir", "os.scandir") and args and args[0] is not None:
            cls.seen["listdir"].add(cls.mask(args[0]))
        elif ev == "subprocess.Popen":
            prog = args[0] or (args[1][0] if isinstance(args[1], (list, tuple)) and args[1] else args[1])
            cls.seen["run"].add(os.path.basename(cls.mask(prog)))
        elif ev == "os.system":
            cls.seen["run"].add("system: " + cls.mask(args[0])[:120])

    @classmethod
    def install(cls):
        import shutil
        sys.addaudithook(cls.hook)

        class Env(type(os.environ)):
            def __getitem__(self, k):
                if _Reads.on:
                    _Reads.seen["env"].add(k)
                return super().__getitem__(k)

            def copy(self):
                if _Reads.on:
                    _Reads.seen["env"].add("<the whole environment copied>")
                return super().copy()
        e = os.environ
        os.environ = Env(e._data, e.encodekey, e.decodekey, e.encodevalue, e.decodevalue)
        which, cpu = shutil.which, os.cpu_count

        def rec_which(cmd, *a, **k):
            if cls.on:
                cls.seen["which"].add(cls.mask(cmd))
            return which(cmd, *a, **k)

        def rec_cpu():
            if cls.on:
                cls.seen["cpu_count"].add("called")
            return cpu()
        shutil.which, os.cpu_count = rec_which, rec_cpu

    @classmethod
    def result(cls):
        return tidy_reads({"schema": 1, **{k: sorted(v) for k, v in cls.seen.items()}})


def tidy_reads(r):
    """What of a recorded read list is the launcher's and the same on every machine: environment names the code spells out (a copy of the whole
    environment reads every name the machine has: that shows as its one marker line), no compiled-module writes, autotune entries as <key16>."""
    import ast, glob, re
    lit = set()
    for f in glob.glob(os.path.join(HERE, "bin", "*.py")) + glob.glob(os.path.join(HERE, "planner", "*.py")):
        lit |= {n.value for n in ast.walk(ast.parse(open(f, encoding="utf-8").read())) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    out = dict(r)
    out["env"] = sorted(n for n in r["env"] if n.startswith("<") or n in lit)
    out["open"] = sorted({re.sub(r"\.[0-9]+\.tmp$", ".<pid>.tmp", re.sub(r"/[0-9a-f]{16}\.json$", "/<key16>.json", p)) for p in r["open"] if "__pycache__" not in p})
    return out


class _Tee:
    """F5b: one stream of what a terminal shows, in order: every write to the case's stdout and stderr buffers, tagged (the golden test keeps the two apart)."""
    log = None

    def __init__(self, tag):
        self.tag, self.buf = tag, io.StringIO()

    def write(self, t):
        if _Tee.log is not None and t:
            _Tee.log.append([self.tag, t])
        return self.buf.write(t)

    def __getattr__(self, k):
        return getattr(self.buf, k)


class _TeeIO:
    """stands in for the io module inside launch_plan_test: run_case's first StringIO is stdout, the second stderr"""
    def __init__(self):
        self.n = 0

    def StringIO(self, *a):
        self.n += 1
        return _Tee("out" if self.n % 2 else "err")

    def __getattr__(self, k):
        return getattr(io, k)


def facts_path(name):
    return os.path.join(CONTRACT, "facts", f"{name}.v1.json")


def mask_test(plans_by_key, schema):
    """F6 (critic b6568ea4 F4): the masks (<MODEL>, <TMP>, <HERE>) are complete: every synthetic case run again with a fresh model file in another folder
    gives the same masked plan; and they do not hide a real difference: the same cases with the model under another file name must differ somewhere."""
    bad = 0
    d = lp._mkdtemp()
    same_name = os.path.join(d, "a", "synthetic-moe.gguf")
    other_name = os.path.join(d, "b", "other-moe.gguf")
    for m in (same_name, other_name):
        os.makedirs(os.path.dirname(m))
        lp.make_synthetic_model(m)
    moved = renamed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for mname in lp.MACHINES:
            for cname, opts, extra in lp.CASES:
                ref = plans_by_key.get(f"synth/{mname}/{cname}")
                if ref is None:
                    continue
                a = lp.run_case(mname, opts, extra, same_name, tmp, flag="--plan-json")
                if not field_identical(json.loads(a["stdout"]), ref):
                    moved += 1
                    if moved == 1:
                        print("  FAIL masks: synth", mname, cname, "differs with the model in another folder (an unmasked path is in the output)")
                b = lp.run_case(mname, opts, extra, other_name, tmp, flag="--plan-json")
                renamed += not field_identical(json.loads(b["stdout"]), ref)
    if moved:
        bad += 1
    if renamed == 0:
        bad += 1
        print("  FAIL masks: a model under another file name gives the same masked plans in every case (the masks would hide a wrong file)")
    if field_identical({"x": True}, {"x": 1}) or not field_identical({"x": 24000000000}, {"x": 24e9}) or field_identical({"x": 2**53 + 1}, {"x": float(2**53)}):
        bad += 1
        print("  FAIL C5: bool/number or int/float rule broken")
    return bad


PROBE_MEMINFO = {
    "normal": "MemTotal:       32000000 kB\nMemFree:         1000000 kB\nMemAvailable:   20000000 kB\nSwapTotal: 0 kB\n",
    "cr_lines": "MemTotal: 16 kB\rMemAvailable: 8 kB\r",
    "tabs_sign_underscore": "MemTotal:\t+1_000 kB\nMemAvailable:\t 2_0 kB\n",
    "garbage_total": "MemTotal: abc kB\nMemAvailable: 5 kB\n",
    "bare_total": "MemTotal:\nMemAvailable: 5 kB\n",
    "garbage_avail": "MemTotal: 7 kB\nMemAvailable: x kB\n",
    "bare_avail": "MemTotal: 7 kB\nMemAvailable\n",
    "avail_prefix": "MemTotal: 7 kB\nMemAvailableX 9 kB\n",
    "total_prefix_only": "MemTotalX: 7 kB\nMemAvailable: 3 kB\n",
    "unicode_space": "MemTotal:  12 kB\nMemAvailable:\x1c4 kB\n",
    "empty": "",
    "long_token": "MemTotal: " + "a" * 300 + " kB\nMemAvailable: 1 kB\n",
    "mid_token": "MemTotal: " + "b" * 190 + " kB\n",
    "dup": "MemTotal: 1 kB\nMemTotal: 2 kB\nMemAvailable: 3 kB\nMemAvailable: 4 kB\n",
    "crlf": "MemTotal: 5 kB\r\nMemAvailable: 6 kB\r\n",
}
PROBE_CGROUP = {
    "none": {},
    "v2_leaf_max": {"proc/self/cgroup": "0::/user.slice/app.scope\n", "sys/fs/cgroup/user.slice/app.scope/memory.max": "max\n",
                    "sys/fs/cgroup/user.slice/memory.max": "8000000000\n", "sys/fs/cgroup/memory.max": "max\n"},
    "v2_high_lower": {"proc/self/cgroup": "0::/a\n", "sys/fs/cgroup/a/memory.max": "5000\n", "sys/fs/cgroup/a/memory.high": " 4000 \n"},
    "v2_root": {"proc/self/cgroup": "0::/\n", "sys/fs/cgroup/memory.max": "123\n"},
    "v2_empty_rel": {"proc/self/cgroup": "0::\n", "sys/fs/cgroup/memory.max": "77\n"},
    "v2_huge_and_text": {"proc/self/cgroup": "0::/b/c\n", "sys/fs/cgroup/b/c/memory.max": "1152921504606846976\n", "sys/fs/cgroup/b/memory.max": "12a\n",
                         "sys/fs/cgroup/b/memory.high": "1152921504606846975\n"},
    "v1": {"proc/self/cgroup": "12:cpu,cpuacct:/x\n4:memory:/docker/abc\n0::/\n", "sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes": "9223372036854771712\n",
           "sys/fs/cgroup/memory/docker/memory.limit_in_bytes": "2000\n", "sys/fs/cgroup/memory.max": "max\n"},
    "v1_multi_ctrl": {"proc/self/cgroup": "5:cpu,memory:/m\n", "sys/fs/cgroup/memory/m/memory.limit_in_bytes": "3000\n"},
    "short_lines": {"proc/self/cgroup": "\nfoo\n1:2\n0::/q//\n", "sys/fs/cgroup/q/memory.max": "900\n"},
    "trailing_slash_dirs": {"proc/self/cgroup": "0::/p/q/\n", "sys/fs/cgroup/p/q/memory.max": "10\n", "sys/fs/cgroup/p/memory.max": "20\n"},
    "with_meminfo": {"proc/self/cgroup": "0::/z\n", "sys/fs/cgroup/z/memory.max": "max\n", "proc/meminfo": "MemTotal: 9 kB\nMemAvailable: 4 kB\n"},
}
PROBE_CPU = {
    "smt": "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\n\nprocessor\t: 1\nphysical id\t: 0\ncore id\t\t: 0\n\nprocessor\t: 2\nphysical id\t: 0\ncore id\t\t: 1\n",
    "two_sockets": "physical id : 0\ncore id : 0\nphysical id : 1\ncore id : 0\nphysical id:1\ncore id:1\n",
    "no_physical": "core id : 3\ncore id : 4\ncore id : 3\n",
    "no_cores": "processor : 0\nmodel name : x\n",
    "spaces": "  core id  :  7 \n",
}
PROBE_HYBRID = {
    "none": {},
    "hybrid": {"sys/devices/cpu_atom/cpus": "4-7\n", "sys/devices/cpu_core/cpus": "0-3\n", **{f"sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list": s
               for c, s in [(0, "0-1"), (1, "0-1"), (2, "2,3"), (3, "2,3")]}},
    "six_p": {"sys/devices/cpu_atom/cpus": "12-15", "sys/devices/cpu_core/cpus": "0-11", **{f"sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list":
              f"{c - c % 2}-{c - c % 2 + 1}" for c in range(12)}},
    "gaps": {"sys/devices/cpu_atom/cpus": "8,,10-11\n", "sys/devices/cpu_core/cpus": " 0-1,4 \n", **{f"sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list": str(c)
             for c in (0, 1, 4)}},
    "bad_text": {"sys/devices/cpu_atom/cpus": "a-b", "sys/devices/cpu_core/cpus": "0-1"},
    "missing_siblings": {"sys/devices/cpu_core/cpus": "0-1", "sys/devices/system/cpu/cpu0/topology/thread_siblings_list": "0"},
}


def probe_cases():
    """[(name, {relative path: text}, args)] for the Linux probe parity test: /proc and /sys trees under a root folder."""
    out = []
    for k, v in PROBE_MEMINFO.items():
        out.append((f"meminfo_{k}", {"proc/meminfo": v}, {}))
    out.append(("meminfo_missing", {}, {}))
    for k, v in PROBE_CGROUP.items():
        out.append((f"cgroup_{k}", dict(v), {}))
    for k, v in PROBE_CPU.items():
        out.append((f"cpu_{k}", {"proc/cpuinfo": v}, {"cpu_count": 16}))
    out.append(("cpu_missing", {}, {"cpu_count": 7}))
    out.append(("cpu_missing_count_none", {}, {"cpu_count": None}))
    for k, v in PROBE_HYBRID.items():
        out.append((f"hybrid_{k}", dict(v), {}))
    return out


def probe_check(out_dir):
    """The Linux probes (memory, cgroup limit, physical cores, hybrid-CPU sysfs) over generated /proc and /sys trees: each tree in out_dir/probe/<case>/,
    and Python's answers in out_dir/probe/oracle.json for the Rust probes' parity test. open() and os.access() of /proc and /sys are sent to the tree."""
    import builtins, importlib.util
    base = os.path.join(out_dir, "probe")
    os.makedirs(base, exist_ok=True)
    mc = _launcher_copy("probe")
    m = mc.Machine.__new__(mc.Machine)
    res = []
    for name, files, args in probe_cases():
        root = os.path.join(base, name)
        for rel, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            with open(os.path.join(root, rel), "w", encoding="utf-8", newline="") as f:
                f.write(text)
        os.makedirs(root, exist_ok=True)
        redirect = lambda p: os.path.join(root, p.lstrip("/")) if isinstance(p, str) and p.startswith(("/proc/", "/sys/")) else p
        said = []
        real_open, real_access, real_cpu = builtins.open, os.access, os.cpu_count
        saved = (mc.say, set(mc._SAID_ONCE), mc.WINDOWS)
        mc.open = lambda p, *a, **k: real_open(redirect(p), *a, **k)
        os.access = lambda p, mode, *a, **k: real_access(redirect(p), mode, *a, **k)
        os.cpu_count = lambda: args.get("cpu_count")
        mc.say = lambda msg, err=True: said.append([msg, err])
        mc._SAID_ONCE.clear()
        mc.WINDOWS = False
        try:
            r = {"case": name, "args": args}
            for fn, call in [("mem_total", mc.mem_total), ("mem_for_server_none", lambda: mc._mem_for_server(None)),
                             ("mem_for_server_12", lambda: mc._mem_for_server("12")), ("mem_for_server_0.5", lambda: mc._mem_for_server(0.5)),
                             ("cgroup_mem_limit", mc.cgroup_mem_limit), ("physical_cores", mc.physical_cores), ("has_cpu_atom", m.has_cpu_atom),
                             ("has_cpu_core", m.has_cpu_core), ("cpu_atom_count", m.cpu_atom_count), ("perf_core_mask", m.perf_core_mask),
                             ("dense_core_mask", m.dense_core_mask)]:
                r[fn] = _probe_result(call)
            r["said"] = said
        finally:
            del mc.open
            os.access, os.cpu_count = real_access, real_cpu
            mc.say, mc.WINDOWS = saved[0], saved[2]
            mc._SAID_ONCE.clear()
            mc._SAID_ONCE.update(saved[1])
        res.append(r)
    with open(os.path.join(base, "oracle.json"), "w", encoding="utf-8") as f:
        json.dump({"probes": "bin/mcinc_sysinfo.py, bin/mcinc_net.py, bin/mcinc_planobj.py", "cases": res}, f, indent=0, ensure_ascii=True)
    print(f"  probe cases: {len(res)} /proc and /sys trees through the launcher's Linux probes; written to {base}")
    return 0 if res and any(r["mem_total"].get("ok") for r in res) else 1        # some tree must give a reading, or the cases test nothing


SMI_ALL = "memory.total,memory.free,memory.used,name,driver_version"
SMI_MTF, SMI_MTU = "memory.total,memory.free", "memory.total,memory.used"
GIB = 2**30


def _amd(vendor="0x1002\n", total=8 * GIB, used=GIB):
    return {"vendor": vendor, "mem_info_vram_total": f"{total}\n" if isinstance(total, int) else total, "mem_info_vram_used": f"{used}\n" if isinstance(used, int) else used}


GPU_CASES = {
    "none": ({}, {}),
    "smi_ok": ({SMI_ALL: {"out": "8188, 7742, 300, NVIDIA GeForce RTX 4060 Laptop GPU, 560.35.03\n"}}, {}),
    "smi_two_gpus": ({SMI_ALL: {"out": "24576, 20000, 4000, GPU A, 550.1\n12288, 12000, 100, GPU B, 550.1\n"}}, {}),
    "smi_name_commas": ({SMI_ALL: {"out": "24576, 20000, 4000, Weird, Name, Here , 550.1 \n"}}, {}),
    "smi_no_driver_comma": ({SMI_ALL: {"out": "1,2,3,NoDriver\n"}}, {}),
    "smi_three_fields": ({SMI_ALL: {"out": "1,2,3\n"}, SMI_MTF: {"out": "4, 2\n"}}, {}),
    "smi_rc_fail_fallback_free": ({SMI_ALL: {"out": "1000, 900, 100, G, 1\n", "rc": 1}, SMI_MTF: {"out": "1000, 900\n", "rc": 3}}, {}),
    "smi_na_fallback_used": ({SMI_ALL: {"out": "[N/A], [N/A], [N/A], G, 1\n"}, SMI_MTF: {"out": "[N/A], [N/A]\n"}, SMI_MTU: {"out": "1000, 100\n"}}, {}),
    "smi_float_forms": ({SMI_ALL: {"out": " 1_0e2 , inf, -nan, n, d\n+5., .5, 1E+2, x, y\n"}}, {}),
    "smi_bad_underscore": ({SMI_ALL: {"out": "1__0, 2, 3, n, d\n"}, SMI_MTF: {"out": "_1, 2\n"}, SMI_MTU: {"out": "7, 2_\n"}}, {}),
    "smi_empty_out": ({SMI_ALL: {"out": ""}}, {"card0": _amd()}),
    "smi_blank_lines": ({SMI_ALL: {"out": "\n\n 100, 50, 50, G, 1 \n\n"}}, {}),
    "smi_crlf": ({SMI_ALL: {"out": "100, 50, 50, G, 1\r\n200, 10, 190, H, 2\r\n"}}, {}),
    "smi_cr_only": ({SMI_ALL: {"out": "100, 50, 50, G, 1\r200, 10, 190, H, 2\r"}}, {}),
    "smi_inner_blank": ({SMI_ALL: {"out": "100, 50, 50, G, 1\n\n200, 10, 190, H, 2\n"}, SMI_MTF: {"out": "100, 50\n"}}, {}),
    "smi_fallback_short_row": ({SMI_MTF: {"out": "10\n"}, SMI_MTU: {"out": "10, 3, 9\n"}}, {}),
    "smi_fallback_blank": ({SMI_MTF: {"out": "\n"}, SMI_MTU: {"out": ""}}, {"card1": _amd(total=16 * GIB, used=2 * GIB)}),
    "smi_stderr_only": ({SMI_ALL: {"err": "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n", "rc": 9},
                         SMI_MTF: {"err": "x\n", "rc": 9}, SMI_MTU: {"err": "x\n", "rc": 9}}, {"card0": _amd()}),
    "smi_timeout": ({SMI_ALL: {"sleep": True}, SMI_MTF: {"out": "10, 5\n"}}, {}),
    "smi_bad_utf8": ({SMI_ALL: {"out": b"100, 50, 50, G\xff\xfeX, 1\n"}}, {}),
    "smi_and_amd": ({SMI_ALL: {"out": "100, 50, 50, G, 1\n"}}, {"card0": _amd()}),
    "amd_one": ({}, {"card0": _amd()}),
    "amd_small": ({}, {"card0": _amd(total=GIB - 1, used=0)}),
    "amd_exactly_1gib": ({}, {"card0": _amd(total=GIB, used=5)}),
    "amd_two": ({}, {"card0": _amd(total=4 * GIB), "card1": _amd(total=16 * GIB, used=3 * GIB)}),
    "amd_other_vendor": ({}, {"card0": _amd(vendor="0x10de\n"), "card1": _amd(vendor=" 0x1002 ", total=2 * GIB, used=0)}),
    "amd_bad_int": ({}, {"card0": _amd(total="abc\n"), "card1": _amd(total=4 * GIB, used=" 7 \n"), "card2": _amd(total=8 * GIB, used="")}),
    "amd_names": ({}, {"card0-eDP-1": _amd(total=4 * GIB), "cardX": _amd(total=32 * GIB), "renderD128": _amd(total=64 * GIB), "card12": _amd(total=6 * GIB)}),
    "amd_used_over_total": ({}, {"card0": _amd(total=2 * GIB, used=3 * GIB)}),
    "amd_no_device_dir": ({}, {"card1": None, "card2": _amd(total=3 * GIB)}),
    "amd_missing_used": ({}, {"card0": {"vendor": "0x1002", "mem_info_vram_total": str(8 * GIB)}, "card1": _amd(total=2 * GIB)}),
    "amd_underscore_sign": ({}, {"card0": _amd(total="+8_589_934_592\n", used="1_0\n")}),
    "amd_equal_totals": ({}, {"card0": _amd(total=8 * GIB, used=GIB), "card1": _amd(total=8 * GIB, used=2 * GIB), "card2": _amd(total=8 * GIB, used=0)}),
}

SMI_FAKE = """#!/bin/sh
PATH=/usr/bin:/bin
d=$(dirname "$0")
q=${1#--query-gpu=}
[ -f "$d/$q.sleep" ] && exec sleep 7
[ -f "$d/$q.out" ] && cat "$d/$q.out"
[ -f "$d/$q.err" ] && cat "$d/$q.err" >&2
exit $(cat "$d/$q.rc" 2>/dev/null || echo 0)
"""


def gpu_probe_check(out_dir):
    """The GPU memory probes (planner/gguf_plan.py smi_rows, nvidia_total_free_bytes, gpu_total_free_bytes, free_vram_bytes and the source label they leave)
    over generated cases: a fake nvidia-smi in out_dir/gpu/<case>/bin (it answers each --query-gpu from files beside it) and a /sys/class/drm tree; Python's
    answers in out_dir/gpu/oracle.json for the Rust probes' parity test."""
    import glob as glob_mod, importlib.util, builtins, stat
    base = os.path.join(out_dir, "gpu")
    os.makedirs(base, exist_ok=True)
    spec = importlib.util.spec_from_file_location("gguf_plan_probe_copy", os.path.join(HERE, "planner", "gguf_plan.py"))
    gp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)
    res = []
    for name, (smi, cards) in GPU_CASES.items():
        root = os.path.join(base, name)
        bindir = os.path.join(root, "bin")
        os.makedirs(bindir, exist_ok=True)
        if smi:
            exe = os.path.join(bindir, "nvidia-smi")
            with open(exe, "w", encoding="utf-8") as f:
                f.write(SMI_FAKE)
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            for q, ans in smi.items():
                for k, v in ans.items():
                    mode = "wb" if isinstance(v, bytes) else "w"
                    with open(os.path.join(bindir, f"{q}.{k}"), mode, **({} if mode == "wb" else {"encoding": "utf-8", "newline": ""})) as f:
                        f.write(v if k != "sleep" and k != "rc" else str(int(v)) if k == "rc" else "")
        drm = os.path.join(root, "sys", "class", "drm")
        os.makedirs(drm, exist_ok=True)
        for card, files in cards.items():
            cdir = os.path.join(drm, card)
            os.makedirs(cdir, exist_ok=True)
            if files is None:
                continue
            os.makedirs(os.path.join(cdir, "device"), exist_ok=True)
            for fn, text in files.items():
                with open(os.path.join(cdir, "device", fn), "w", encoding="utf-8", newline="") as f:
                    f.write(text)
        real_open = builtins.open
        redirect = lambda p: os.path.join(root, p.lstrip("/")) if isinstance(p, str) and p.startswith("/sys/") else p

        class Glob:
            @staticmethod
            def glob(pat):
                return ["/" + os.path.relpath(x, root) for x in glob_mod.glob(redirect(pat))]
        old_path = os.environ.get("PATH")
        os.environ["PATH"] = bindir
        gp.open, gp.glob = (lambda p, *a, **k: real_open(redirect(p), *a, **k)), Glob
        try:
            r = {"case": name}
            gp.smi_forget()
            r["smi_rows"] = _probe_result(gp.smi_rows)
            gp.smi_forget()
            r["nvidia_total_free_bytes"] = _probe_result(gp.nvidia_total_free_bytes)
            gp.smi_forget()
            r["gpu_total_free_bytes"] = _probe_result(gp.gpu_total_free_bytes)
            r["gpu_total_free_source"] = gp.LAST_FREE_SOURCE[0]
            gp.smi_forget()
            r["free_vram_bytes"] = _probe_result(gp.free_vram_bytes)
            r["free_vram_source"] = gp.LAST_FREE_SOURCE[0]
        finally:
            del gp.open
            gp.glob = glob_mod
            gp.smi_forget()
            if old_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = old_path
        res.append(r)
    with open(os.path.join(base, "oracle.json"), "w", encoding="utf-8") as f:
        json.dump({"probes": "planner/gguf_plan.py", "cases": res}, f, indent=0, ensure_ascii=True)
    print(f"  gpu cases: {len(res)} fake nvidia-smi answers and /sys/class/drm trees through the planner's GPU memory probes; written to {base}")
    return 0 if len(res) == len(GPU_CASES) > 0 and any(r["smi_rows"].get("ok") for r in res) else 1


LISTING_EXTRA = {
    "blank_then_dev": "Available devices:\n\n   \n  CUDA0: X (100 MiB, 50 MiB free)\n",
    "no_mem_line": "Available devices:\n  Vulkan0: Some GPU  \r\n",
    "no_mem_after_bad": "Available devices:\n  ROCm1: Card (4 MiB, 8 MiB free)\n  Vulkan2: Other\n",
    "metal": "Available devices:\n  Metal: Apple M3 Max (98304 MiB, 98000 MiB free)",
    "two_on_line": "  CUDA0: A (1 MiB, 1 MiB free) (2 MiB, 2 MiB free)\n",
    "lazy_name": "  CUDA0: A (B) (3 MiB, 2 MiB free)\n",
    "tie_free": "  CUDA0: A (8 MiB, 5 MiB free)\n  CUDA1: B (9 MiB, 5 MiB free)\n",
    "arc": "  SYCL0: Intel(R) Arc(TM) Graphics (8000 MiB, 7000 MiB free)\n  SYCL1: Intel(R) Arc(TM) A770 Graphics (16000 MiB, 1000 MiB free)\n",
    "no_indent": "CUDA0: A (1 MiB, 1 MiB free)\n",
    "tab_indent": "\tCUDA0: A (1 MiB, 1 MiB free)",
    "unknown_backend": "Available devices:\n  OpenCL0: A (1 MiB, 1 MiB free)\n",
    "cuda_no_digit": "  CUDA: A (5 MiB, 4 MiB free)\n",
    "empty": "",
    "header_only": "Available devices:\n",
    "big_numbers": "  CUDA0: A (9999999999999999999 MiB, 9 MiB free)\n",
    "leading_zeros": "  CUDA0: A (0008 MiB, 007 MiB free)\n",
    "radeon_890m": "  Vulkan0: AMD Radeon 890M Graphics (30000 MiB, 29000 MiB free)\n  Vulkan1: AMD Radeon RX 7600 (8176 MiB, 8000 MiB free)\n",
    "graphics_paren": "  Vulkan0: Foo Graphics (RADV X) (20 MiB, 19 MiB free)\n  Vulkan1: Bar (10 MiB, 9 MiB free)\n",
    "case_insensitive": "  Vulkan0: amd RADEON graphics (90 MiB, 90 MiB free)\n  Vulkan1: dGPU (10 MiB, 1 MiB free)\n",
    "crlf_rows": "Available devices:\r\n  CUDA0: A (10 MiB, 9 MiB free)\r\n  CUDA1: B (20 MiB, 19 MiB free)\r\n",
    "space_in_backend": "  CUDA 0: A (10 MiB, 9 MiB free)\n  HIP7: B (5 MiB, 5 MiB free)\n",
    "warning_row": "Available devices:\nwarning: no usable GPU found\n",
}
IGPU_NAMES = ["AMD Radeon(TM) Graphics", "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", "AMD Radeon RX 9070 XT (RADV GFX1201)", "AMD Radeon 780M", "Radeon  8060S",
              "Radeon 8050S", "Radeon 8070S", "Radeon\t890M Graphics", "Intel(R) UHD Graphics 770", "Iris Xe", "Intel(R) Graphics", "Intel(R) Arc(TM) Graphics",
              "Intel(R) Arc(TM) A770 Graphics", "Intel(R) Arc(TM) Pro A60", "Arc  B580 Graphics", "XArc A770 Graphics", "_Arc A770 Graphics", "1Arc A770 Graphics",
              "Arc(tm) b580 Graphics", "Arc A7 Graphics", "GRAPHICS (x)", "Graphics (x) y", "Graphics ()", "Graphics(x)", "foo graphics", "Graphics (a\nb)",
              "Graphics\n", "Graphics\n\n", "Graphics (x)\n", "NVIDIA GeForce RTX 4060", "radeon(tm) graphics", "Radeon(TM)Graphics", "Radeon 123m", "Radeon 12M",
              "Arc Pro  B50 Graphics", "Arc Pro B5 Graphics", "Graphics ) (", "x Graphics (y) (z)", "",
              "Graph\u0131cs", "Graph\u0130Cs", "Graphic\u017f", "Radeon 8060\u017f", "\u0131r\u0131s Xe", "Intel(R) Arc(TM) Pro A60 Graphic\u017f", "UHD Graph\u0131cs"]
DEDICATED = [("NVIDIA GeForce RTX 4060", {"NVIDIA GeForce RTX 4060": 8}), ("AMD Radeon(TM) RX 7600", {"AMD Radeon RX 7600": 8, "AMD Radeon RX 7600 XT": 16}),
             ("amd radeon rx 7600 (radv navi33)", {"AMD Radeon RX 7600": 8}), ("Short", {"Short": 1, "Shortish name": 2}), ("Shrt", {"Shrt x": 3}),
             ("Intel® Arc™ A770", {"Intel(R) Arc(TM) A770 Graphics": 16}), ("A  B   C  D E", {"a b c d e f": 4}), ("X", {}), ("Name (C) Corp", {"name corp": 5})]
# the desktop PC's real registry map (night run 2026-12-31, live readers compared): a stale "RTX 4060 Laptop GPU" entry that DXGI no longer lists,
# the integrated Radeon and the RX 9070 XT; each name llama.cpp may list there. Then dedicated_for's rules (LAUNCHER-2012): another card of the
# family (Ti, Super, XT, a size) is never used, a laptop form only when it gives one figure, parenthesised driver text and Graphics are no model words.
PC_REGISTRY = {"NVIDIA GeForce RTX 4060 Laptop GPU": 8585740288, "AMD Radeon(TM) Graphics": 536870912, "AMD Radeon RX 9070 XT": 17095983104}
DEDICATED += [(nm, PC_REGISTRY) for nm in ("AMD Radeon RX 9070 XT", "AMD Radeon RX 9070 XT (RADV GFX1201)", "AMD Radeon(TM) Graphics", "AMD Radeon Graphics",
                                          "AMD Radeon RX 9070", "NVIDIA GeForce RTX 4060", "NVIDIA GeForce RTX 4060 Laptop GPU", "Microsoft Basic Render Driver")]
DEDICATED += [("NVIDIA GeForce RTX 4060", {"NVIDIA GeForce RTX 4060 Ti": 17179869184}), ("NVIDIA GeForce RTX 4060", {"NVIDIA GeForce RTX 4060 Ti": 17179869184, "NVIDIA GeForce RTX 4060": 8589934592}),
              ("NVIDIA GeForce RTX 3060", {"NVIDIA GeForce RTX 3060 8GB": 8}), ("NVIDIA GeForce RTX 4060 Super", {"NVIDIA GeForce RTX 4060": 8}),
              ("NVIDIA GeForce RTX 4060", {"NVIDIA GeForce RTX 4060 Laptop GPU": 8, "NVIDIA GeForce RTX 4060 Max-Q": 6}),
              ("NVIDIA GeForce RTX 4060", {"NVIDIA GeForce RTX 4060 Laptop GPU": 8, "NVIDIA GeForce RTX 4060 Mobile": 8}),
              ("AMD Radeon RX 7900 (x) (y", {"AMD Radeon RX 7900": 20}), ("AMD Radeon RX 7900 ((a) b)", {"AMD Radeon RX 7900": 20}),
              ("AMD Radeon RX 7900 GRE", {"AMD Radeon RX 7900": 20}), ("AMD Radeon RX 7900", {"AMD Radeon RX 7900 XTX": 24, "AMD Radeon RX 7900 XT": 20}),
              ("amd radeon(r) rx 7900", {"AMD Radeon RX 7900": 20, "AMD Radeon(TM) RX 7900": 21}), ("Intel Arc A770 graphics extra", {"Intel Arc A770": 16}),
              ("AMD Radeon RX 7900 XT", {"AMD Radeon RX 7900 XTX": 24}), ("AMD Radeon RX 7900 XTX", {"AMD Radeon RX 7900 XT": 20}),
              ("AMD Radeon RX 6800", {"AMD Radeon RX 6800M": 12}), ("AMD Radeon RX 6800M", {"AMD Radeon RX 6800": 16}), ("NVIDIA GeForce RTX 4070", {"NVIDIA GeForce RTX 4070S": 12}), ("NVIDIA GeForce RTX 4070S", {"NVIDIA GeForce RTX 4070": 12}),
              ("AMD Radeon RX 7900D", {"AMD Radeon RX 7900 XT": 20, "AMD Radeon RX 7900": 21}),
              ("NVIDIA RTX 4000", {"NVIDIA RTX 4000 Ada": 20}), ("NVIDIA RTX 4000 Ada", {"NVIDIA RTX 4000": 8}), ("NVIDIA RTX 6000", {"NVIDIA RTX 6000 Ada Generation": 48}),
              ("NVIDIA RTX 6000 Ada Generation", {"NVIDIA RTX 6000": 24}), ("NVIDIA RTX PRO 4000 Blackwell", {"NVIDIA RTX PRO 4000": 24}),
              ("AMD Radeon RX 7600", {"AMD Radeon RX 7600 Series": 8}), ("AMD Radeon RX 7600 (gfx1102) Series", {"AMD Radeon RX 7600": 8}),
              ("Radeon RX 7800 XT", {"AMD Radeon RX 7800 XT": 16}), ("AMD Radeon RX 7800 XT", {"Radeon RX 7800 XT": 16}), ("GeForce RTX 4090", {"NVIDIA GeForce RTX 4090": 24}), ("NVIDIA GeForce RTX 4090", {"GeForce RTX 4090": 24}), ("RTX A4000", {"NVIDIA RTX A4000": 16}), ("NVIDIA RTX A4000", {"RTX A4000": 16}),
              ("Quadro RTX 4000", {"NVIDIA Quadro RTX 4000": 8}), ("AMD Radeon Graphics", {"Radeon Graphics": 1}),
              ("NVIDIA GeForce RTX 3080", {"NVIDIA GeForce RTX 3080 Laptop GPU": 16}), ("NVIDIA GeForce RTX 3080 Laptop GPU", {"NVIDIA GeForce RTX 3080": 10}),
              ("NVIDIA GeForce RTX 4060 Laptop GPU", {"NVIDIA GeForce RTX 4060 Laptop": 8, "GeForce RTX 4060 Laptop": 6}),
              ("NVIDIA GeForce RTX 4060 Laptop GPU", {"NVIDIA GeForce RTX 4060 Laptop GPU Max-Q": 8, "NVIDIA GeForce RTX 4060 Laptop GPU Mobile": 6}),
              ("NVIDIA GeForce RTX 4060 Laptop GPU", {"NVIDIA GeForce RTX 4060 Laptop": 8}), ("NVIDIA GeForce RTX 4060 Max-Q", {"NVIDIA GeForce RTX 4060 Laptop GPU": 8}),
              ("Intel Arc 140V", {"Intel Arc 140V GPU (16GB)": 16}), ("Intel Arc 140V GPU (16GB)", {"Intel Arc 140V": 16}), ("Qualcomm Adreno 750", {"Qualcomm Adreno(TM) 750 GPU": 4}), ("Qualcomm Adreno(TM) 750 GPU", {"Qualcomm Adreno 750": 4}), ("Qualcomm Snapdragon X1-85", {"Qualcomm Snapdragon X1-85 GPU": 4}), ("Qualcomm Snapdragon X1-85 GPU", {"Qualcomm Snapdragon X1-85": 4}), ("AMD Radeon RX 7900 XTX", {"AMD Radeon RX 7900 XTX GPU": 24}), ("AMD Radeon RX 7900 XTX GPU", {"AMD Radeon RX 7900 XTX": 24}),
              ("NVIDIA GeForce RTX 3080 Laptop GPU", {"NVIDIA GeForce RTX 3080 GPU": 10}), ("Adreno (TM) 750", {"Qualcomm(R) Adreno(TM) 750 GPU": 4}), ("Qualcomm(R) Adreno(TM) 750 GPU", {"Adreno (TM) 750": 4}),
              ("NVIDIA GeForce RTX 4060", {"Microsoft Basic Render Driver": 0}), ("AMD Radeon Graphics", {"Microsoft Basic Render Driver": 0}),
              ("Microsoft Basic Render Driver", {"NVIDIA GeForce RTX 4060": 8}), ("Basic Render Driver", {"Microsoft Basic Render Driver": 0}),
              ("NVIDIA GeForce RTX 4060", {"Microsoft Basic Render Driver": 0, "NVIDIA GeForce RTX 4060": 8}), ("Apple M2", {"Apple M2 GPU": 4}),
              ("RTX 4060", {"NVIDIA GeForce RTX 4060": 8, "GeForce RTX 4060": 6}), ("RTX 4060 Laptop GPU", {"NVIDIA GeForce RTX 4060 Laptop GPU": 8, "GeForce RTX 4060 Laptop GPU": 6}), ("NVIDIA GeForce RTX 4060 Laptop GPU (CUDA)", {"NVIDIA GeForce RTX 4060": 8}),
              ("AMD  Radeon RX 7900 (gfx1100) XT", {"AMD Radeon RX 7900": 20}), ("AMD Radeon RX 7900", {"x AMD Radeon RX 7900 y": 20, "AMD Radeon RX 7900 ZZ": 21})]
CRASH_TEXTS = {
    "plain": "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4060 (8188 MiB, 7600 MiB free)\n",
    "crlf_blank": "Available devices:  \r\n\r\n \t\r\n  CUDA0: X (1 MiB, 1 MiB free)\r\n",
    "warning_first": "Available devices:\nwarning: x\n  CUDA0: X (1 MiB, 1 MiB free)\n",
    "warning_indented": "Available devices:\n  warning: foo 5 MiB\n",
    "no_header": "  CUDA0: X (1 MiB, 1 MiB free)\n",
    "header_mid_line": "x Available devices:\n  CUDA0: X (1 MiB, 1 MiB free)\n",
    "no_mib": "Available devices:\n  CUDA0: X\n",
    "colon_late": "Available devices:\n  a:b: X 12 MiB\n",
    "colon_no_space": "Available devices:\n  CUDA0:X 12 MiB\n",
    "mib_glued": "Available devices:\n  CUDA0: 12MiB\n",
    "second_header": "Available devices:\n\nAvailable devices:\n  Vulkan0: Y (2 MiB, 1 MiB free)\n",
}
CRASH_RCS = [0, 1, -11, -6, -7, -4, -8, -2, -9, 132, 134, 135, 136, 139, 0xC0000005, -1073741819, 0xC000013A, -1073741510, 0x80000003, 2**31, -(1 << 21), -65, 255]
LS_FAKE = """#!/bin/sh
PATH=/usr/bin:/bin
d=$(dirname "$0")
[ "$1" = "--list-devices" ] || exit 2
[ -n "$ZES_ENABLE_SYSMAN" ] && echo "ZES_ENABLE_SYSMAN=$ZES_ENABLE_SYSMAN"
echo "cwd=$(basename "$(pwd)")"
[ -f "$d/out" ] && cat "$d/out"
[ -f "$d/err" ] && cat "$d/err" >&2
[ -f "$d/sig" ] && kill -s "$(cat "$d/sig")" $$
exit $(cat "$d/rc" 2>/dev/null || echo 0)
"""
LS_RUNS = {
    "ok": {"out": "Available devices:\n  CUDA0: G (8188 MiB, 7600 MiB free)\n"},
    "stderr_too": {"out": "Available devices:\n", "err": "  Vulkan0: V (100 MiB, 90 MiB free)\nggml_vulkan: warning\n"},
    "fail_rc": {"out": "Available devices:\n  CUDA0: G (8188 MiB, 7600 MiB free)\n", "rc": "3"},
    "segv_after_list": {"out": "Available devices:\n  CUDA0: G (8188 MiB, 7600 MiB free)\n", "sig": "SEGV"},
    "segv_no_list": {"out": "loading\n", "sig": "SEGV"},
    "abort_rc_134": {"out": "Available devices:\n  Vulkan0: G (8188 MiB, 7600 MiB free)\n", "rc": "134"},
    "crlf_out": {"out": "Available devices:\r\n  CUDA0: G (1 MiB, 1 MiB free)\r\n"},
    "bad_utf8": {"out": b"Available devices:\n  CUDA0: G\xff (1 MiB, 1 MiB free)\n"},
    "sycl_lib": {"out": "Available devices:\n  SYCL0: Arc (16000 MiB, 15000 MiB free)\n", "libggml-SYCL.so": ""},
    "missing": None,
}


def listing_probe_check(out_dir):
    """The --list-devices readers (bin/mcinc_sysinfo.py pick_gpu_full, pick_gpu, cpu_only_decision, dedicated_for, list_devices_crash_note, sycl_sysman_env,
    list_devices with its memo, bin/mcinc_draftwrap.py is_igpu_name) over the C1d corpus (rust/moe-cache-cli/contract/llama_texts/corpus.v1.json), extra
    listings, names and exit codes, and a fake llama-server; Python's answers in out_dir/listing/oracle.json for the Rust readers' parity test."""
    import importlib.util, stat
    base = os.path.join(out_dir, "listing")
    os.makedirs(base, exist_ok=True)
    m = _launcher_copy("listing")
    m.WINDOWS = False
    corpus = json.load(open(os.path.join(CONTRACT, "llama_texts", "corpus.v1.json"), encoding="utf-8"))
    texts = [(x["id"], x["text"]) for x in corpus["list_devices"]] + list(LISTING_EXTRA.items())
    out = {"listings": [], "igpu": [], "dedicated": [], "crash": [], "sycl": [], "runs": []}
    for k, text in texts:
        out["listings"].append({"id": k, "text": text, **{fn: _probe_result(c) for fn, c in [
            ("pick_gpu_full", lambda: m.pick_gpu_full(text)), ("pick_gpu", lambda: m.pick_gpu(text)),
            ("cpu_only", lambda: m.cpu_only_decision(False, [], text)), ("cpu_only_forced", lambda: m.cpu_only_decision(True, [], text)),
            ("cpu_only_device", lambda: m.cpu_only_decision(True, ["--device=none"], text)), ("cpu_only_dev", lambda: m.cpu_only_decision(False, ["-dev", "x"], text)),
            ("cpu_only_vram", lambda: m.cpu_only_decision(False, [], text, True))]}})
    for nm in IGPU_NAMES:
        out["igpu"].append({"name": nm, "is_igpu": _probe_result(lambda: m.is_igpu_name(nm))})
    for nm, ded in DEDICATED:
        out["dedicated"].append({"name": nm, "ded": ded, "value": _probe_result(lambda: m.dedicated_for(nm, ded))})
    for k, text in CRASH_TEXTS.items():
        for rc in CRASH_RCS:
            out["crash"].append({"text": k, "body": text, "rc": rc, "note": _probe_result(lambda: m.list_devices_crash_note("/opt/llama/llama-server", rc, text))})
    sy = os.path.join(base, "sycl")
    for files, listing, user in [((), None, False), (("libggml-sycl.so",), None, False), (("GGML-SYCL.DLL",), None, False), ((), "  SYCL0: x\n", False),
                                 ((), "SYCL0: x\n", False), ((), " SYCL12: x", False), (("libggml-sycl.so",), None, True), ((), "\n\tSYCL: y\n", False)]:
        d = os.path.join(sy, str(len(out["sycl"])))
        os.makedirs(d, exist_ok=True)
        for f in files:
            open(os.path.join(d, f), "w").close()
        old = os.environ.pop("ZES_ENABLE_SYSMAN", None)
        if user:
            os.environ["ZES_ENABLE_SYSMAN"] = "0"
        try:
            v = _probe_result(lambda: m.sycl_sysman_env(os.path.join(d, "llama-server"), listing))
        finally:
            os.environ.pop("ZES_ENABLE_SYSMAN", None)
            if old is not None:
                os.environ["ZES_ENABLE_SYSMAN"] = old
        out["sycl"].append({"dir": os.path.relpath(d, base), "listing": listing, "user_set": user, "env": v})
    old_zes = os.environ.pop("ZES_ENABLE_SYSMAN", None)
    try:
        for name, files in LS_RUNS.items():
            d = os.path.join(base, "runs", name)
            os.makedirs(d, exist_ok=True)
            ls = os.path.join(d, "llama-server")
            if files is not None:
                with open(ls, "w", encoding="utf-8") as f:
                    f.write(LS_FAKE)
                os.chmod(ls, os.stat(ls).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                for fn, v in files.items():
                    with open(os.path.join(d, fn), "wb" if isinstance(v, bytes) else "w", **({} if isinstance(v, bytes) else {"encoding": "utf-8", "newline": ""})) as f:
                        f.write(v)
            said = []
            m.say = lambda msg, err=True: said.append([msg, err])
            r = {"name": name, "ls": os.path.relpath(ls, base)}
            r["first"] = _probe_result(lambda: m.list_devices(ls))
            if files is not None:
                with open(os.path.join(d, "out"), "a", encoding="utf-8") as f:
                    f.write("changed\n")
            r["cached"] = _probe_result(lambda: m.list_devices(ls))
            r["fresh"] = _probe_result(lambda: m.list_devices(ls, ttl=0))
            r["rc"] = m._LIST_DEVICES_RC.get(ls)
            st = m._LIST_DEVICES_STDOUT.get(ls)
            r["stdout"] = st[1] if st else None
            r["said"] = said
            out["runs"].append(r)
            if files is not None and "out" in files:      # back as it was: the Rust test runs the same three calls on the same script
                with open(os.path.join(d, "out"), "wb" if isinstance(files["out"], bytes) else "w",
                          **({} if isinstance(files["out"], bytes) else {"encoding": "utf-8", "newline": ""})) as f:
                    f.write(files["out"])
            elif files is not None:
                os.remove(os.path.join(d, "out"))
    finally:
        if old_zes is not None:
            os.environ["ZES_ENABLE_SYSMAN"] = old_zes
    with open(os.path.join(base, "oracle.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=0, ensure_ascii=True)
    print(f"  listing cases: {len(texts)} listings ({len(corpus['list_devices'])} from the C1d corpus), {len(out['igpu'])} names, {len(out['crash'])} exit codes,"
          f" {len(out['runs'])} runs of a fake llama-server through the launcher's device readers; written to {base}")
    return 0 if texts and out["igpu"] and out["crash"] and any(r["first"].get("ok") for r in out["runs"]) else 1


def _probe_result(call):
    import struct
    try:
        v = call()
    except Exception as e:  # noqa: BLE001  (the class and the text are what the Rust side must copy)
        return {"err": type(e).__name__, "msg": str(e)}
    def enc(x):
        if isinstance(x, float):
            return {"f": "nan" if x != x else struct.pack(">d", x).hex()}
        if isinstance(x, (tuple, list)):
            return [enc(y) for y in x]
        if isinstance(x, dict):
            return {k: enc(y) for k, y in x.items()}
        return x
    return {"ok": enc(v)}


def oracle_loop(entries, d, models, oracle):
    """reader_check's pass over the fixtures: appends each fixture's oracle record, -> number of failures."""
    bad = 0
    for name, exists in entries:
        res = gguf_build.oracle(gguf_plan, d, name, plan_py)
        for fn, r in res.items():
            if "err" in r and r["err"] not in gguf_build.ALLOWED[fn]:
                bad += 1
                print("  FAIL reader", name, fn, "raised", r["err"], r["msg"][:120])
        want = gguf_build.EXPECT.get(name, "ok" if name in (os.path.basename(m) for m in models.values()) else None)
        got = "ok" if "ok" in res["read_tensors"] else res["read_tensors"]["err"]
        if want is not None and got != want:
            bad += 1
            print("  FAIL reader", name, "read_tensors gave", got, "not", want)
        oracle.append({"file": name, "exists": exists, "size": os.path.getsize(os.path.join(d, name)) if exists else None, **res})
    return bad


def reader_check(out_dir, models):
    """The GGUF reader fixtures (tests/gguf_build.py) through planner/gguf_plan.py's reader, on every run: each function may raise only its allowed classes,
    the named fixtures give their fixed outcome, and the synthetic and twin headers read clean. With out_dir (--emit-gguf) the fixtures and the oracle are kept
    there for the Rust reader's parity test. -> number of failures."""
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        d = out_dir or tmp
        os.makedirs(d, exist_ok=True)
        entries = []
        for name, data, sparse in gguf_build.fixtures():
            if data is not None:
                gguf_build.write(d, name, data, sparse)
            entries.append((name, data is not None))
        for mk, model in models.items():            # the two golden headers, made again in d so the oracle reads them from there
            name = os.path.basename(model)
            (lp.make_synthetic_model if mk == "synth" else make_twin)(os.path.join(d, name))
            entries.append((name, True))
        oracle = []
        off = os.environ.get("MOE_CACHE_GGUF_CACHE")
        os.environ["MOE_CACHE_GGUF_CACHE"] = "0"      # the oracle's readers never touch the user's disk cache (its own cases follow)
        try:
            bad += oracle_loop(entries, d, models, oracle)
        finally:
            os.environ.pop("MOE_CACHE_GGUF_CACHE")
            if off is not None:
                os.environ["MOE_CACHE_GGUF_CACHE"] = off
            gguf_plan._DISK_CACHE_LOADED, gguf_plan._DISK_CACHE_DATA = False, None
        bad += probe_check(d)
        bad += gpu_probe_check(d)
        bad += listing_probe_check(d)
        bad += win_check(d)
        paths = gguf_build.cache_path_cases(gguf_plan)
        disk = gguf_build.disk_cache_case(gguf_plan, d)
        if disk["real"] != [list(x) for x in gguf_plan._read_tensors(os.path.join(d, disk["gguf"]))]:
            bad += 1
            print("  FAIL reader: the cached read_tensors differs from the uncached one", disk["gguf"])
        if out_dir:
            with open(os.path.join(d, "oracle.json"), "w", encoding="utf-8") as f:
                json.dump({"reader": "planner/gguf_plan.py", "python": sys.version.split()[0], "fixtures": oracle, "cache_paths": paths, "disk_cache": disk},
                          f, indent=0, ensure_ascii=True)
        print(f"  reader fixtures: {len(entries)} files through gguf_plan's reader, {bad} problem(s)" + (f"; written to {out_dir}" if out_dir else ""))
    return bad


def read_back(d):
    """C7, the other way: after the Rust parity test, Python reads the cache file the Rust reader wrote in d/disk_cache: it must parse, be byte for byte
    what json.dump writes for it, and hold Python's planted entry and the Rust entry (the uncached table) for the second file. -> number of failures."""
    case = json.load(open(os.path.join(d, "oracle.json"), encoding="utf-8"))["disk_cache"]
    f = os.path.join(d, case["file"])
    text = open(f, encoding="utf-8").read()
    doc = json.loads(text)
    bad = 0
    if json.dumps(doc, separators=(",", ":")) != text:
        bad += 1
        print("  FAIL read back: the file Rust wrote is not what json.dump writes for it")
    gguf_plan.launcher_cache_dir = lambda: os.path.dirname(f)
    os.environ.pop("MOE_CACHE_GGUF_CACHE", None)
    os.environ.pop("MOE_CACHE_LOAD_RECORD", None)
    gguf_plan._DISK_CACHE_LOADED, gguf_plan._DISK_CACHE_DATA = False, None
    gguf_plan._TENSORS.clear()
    got = {k: [list(x) for x in gguf_plan.read_tensors(os.path.join(d, case[k]))] for k in ("gguf", "gguf2")}
    if got != {"gguf": case["planted"], "gguf2": case["real2"]}:
        bad += 1
        print("  FAIL read back: Python read", got, "from the cache file Rust wrote")
    print(f"  read back: Python read the cache file the Rust reader wrote ({len(doc.get('t', {}))} entries), {bad} problem(s)")
    return bad


def _core_record(rel=0, eff=0, mask=1, group=0, size=48, flags=0):
    import struct
    head = struct.pack("<II", rel, size) + bytes([flags, eff]) + bytes(20) + struct.pack("<H", 1)      # GroupMask at offset 32
    rec = head + struct.pack("<QH", mask, group) + bytes(6)
    return rec + bytes(max(0, size - len(rec))) if size >= len(rec) else rec[:size]


def core_cases():
    """[(name, buffer)] for the Windows core-record parser: hand-made edge cases and seeded random layouts (GetLogicalProcessorInformationEx records)."""
    import random
    out = [("empty", b""), ("one", _core_record()), ("short_tail", _core_record() + b"\x00" * 47), ("size_small_stops", _core_record(size=40) + _core_record()),
           ("other_relation_skipped", _core_record(rel=2, mask=0xff) + _core_record(mask=2)), ("group1", _core_record(mask=3, group=1) + _core_record(mask=4)),
           ("hybrid", b"".join(_core_record(eff=1, mask=3 << (2 * i)) for i in range(4)) + b"".join(_core_record(eff=0, mask=1 << (8 + i)) for i in range(8))),
           ("one_class", b"".join(_core_record(eff=2, mask=1 << i) for i in range(6))), ("bit63", _core_record(mask=1 << 63)), ("big_size", _core_record(size=80) + _core_record(mask=8)),
           ("zero_mask", _core_record(mask=0)), ("three_classes", _core_record(eff=0, mask=1) + _core_record(eff=1, mask=2) + _core_record(eff=2, mask=12))]
    rnd = random.Random(20261231)
    for k in range(60):
        recs = []
        for _ in range(rnd.randint(0, 24)):
            recs.append(_core_record(rel=rnd.choice([0, 0, 0, 1, 2, 3]), eff=rnd.randint(0, 3), mask=rnd.getrandbits(64) if rnd.random() < 0.2 else 1 << rnd.randint(0, 63),
                                     group=rnd.choice([0, 0, 0, 1]), size=rnd.choice([48, 48, 48, 56, 64, 47, 200]), flags=rnd.randint(0, 255)))
        buf = b"".join(recs)
        if rnd.random() < 0.2:
            buf = buf[:rnd.randint(0, len(buf))]
        out.append((f"random{k:02d}", buf))
    return out


def _win_gpu_cases():
    """The cases of the Windows GPU parsers (bin/moe_cache_hw.py luid_key, parse_gpu_engine, parse_adapter_memory, pick_adapter, merge_gpu; planner/win_counters.py
    as_text, whose numbers use Python's float repr): hand-made edge cases and seeded random ones."""
    import random
    rnd = random.Random(20261230)
    L1, L2 = "luid_0x00000000_0x0000A1B2", "luid_0x00000000_0x0000C3D4"
    luids = ["", "luid_0x0_0x1", "LUID_0x1_0x2", "luid_0xAbC_0x00000000ffffffff_phys_0", "luid_0x_0x1", "xluid_0x1_0x2luid_0x3_0x4", "luid_0x1_0xg",
             "luid_0x123456789abcdef0123456789_0x1", "pid_12_luid_0x1_0x2_phys_0_eng_3_engtype_Copy", "luid_0x1_0x2_", "luid_0x1__0x2", "luid_0x1_0X2", "luid_0x١_0x2"]
    eng = [[], [[f"pid_1_{L1}_phys_0_eng_0_engtype_3D", 12.5], [f"pid_2_{L1}_phys_0_eng_0_engtype_3D", 30.0], [f"pid_2_{L1}_phys_0_eng_1_engtype_Copy", 50.0]],
           [[f"pid_1_{L1}_phys_0_eng_0_engtype_3D", 80.0], [f"pid_2_{L1}_phys_0_eng_0_engtype_3D", 70.0], [f"pid_3_{L2}_phys_0_eng_2_engtype_Compute_0", 5.0]],
           [[None, 5.0], [f"pid_1_{L1}_eng_0_engtype_3D", None], [f"pid_1_{L1}_eng_x_engtype_3D", 9.0], [f"pid_1_eng_0_engtype_3D", 9.0], [f"{L1}_eng_0_engtype_", 4.0]],
           [[f"pid_1_{L1}_eng_0_engtype_3D", float("nan")], [f"pid_1_{L1}_eng_1_engtype_3D", 1.0]], [[f"pid_1_{L1}_eng_1_engtype_3D", 1.0], [f"pid_1_{L1}_eng_0_engtype_3D", float("nan")]],
           [[f"pid_1_{L1}_eng_0_engtype_VideoDecode", 0.0], [f"pid_1_{L1}_eng_00_engtype_VideoDecode", 3.0], [f"pid_1_{L1}_eng_0_engtype_videodecode", 2.0]],
           [[f"pid_1_{L1}_eng_0_engtype_3D", -4.0]], [[f"pid_1_{L1}_eng_0_engtype_3D", float("inf")]], [[f"pid_1_{L1}_eng_0_engtype_3D_x-y", 7.0], [f"pid_1_{L1}_eng_0_engtype_3D_x", 1.0]]]
    for k in range(20):
        eng.append([[f"pid_{rnd.randint(1, 4)}_luid_0x0_0x{rnd.choice(['A1', 'B2', 'C3'])}_phys_0_eng_{rnd.randint(0, 3)}_engtype_{rnd.choice(['3D', 'Copy', 'Compute_0'])}",
                     rnd.choice([0.0, rnd.uniform(0, 60), rnd.uniform(0, 1e-3), 100.0])] for _ in range(rnd.randint(0, 12))])
    mem = [[], [[f"{L1}_phys_0", 1024.0], [f"{L2}_phys_0", 2048.0], [f"{L1}_phys_1", 1.5]], [[None, 1.0], [f"{L1}_phys_0", None], ["nothing", 3.0]],
           [[f"{L1}_phys_0", 0.1], [f"{L1}_phys_0", 0.2], [f"{L1}_phys_0", 0.3]]]
    A = lambda name, ded, sh=0, bud=None, use=None, sw=False, lo=1: {"name": name, "luid": [0, lo], "dedicated": ded, "shared": sh, "budget": bud, "usage": use, "software": sw}
    picks = [[], [A("Basic", 0, 4 << 30, sw=True)], [A("Basic", 0, 9 << 30, sw=True), A("iGPU", 128 << 20, 8 << 30, lo=2)],
             [A("a", 8 << 30, 1, lo=1), A("b", 8 << 30, 2, lo=2), A("c", 8 << 30, 2, lo=3)], [A("x", None, None), A("y", 0, 0, lo=2)],
             [A("big", 16 << 30, 0, sw=True), A("small", 1 << 30, 0, lo=2)], [{"name": "partial", "luid": [0, 9]}, A("z", 1, 0, lo=3)]]
    merges = [(None, 1.0, 2.0, 3.0, 4, 1), (A("d", 8 << 30, 16 << 30, 7 << 30, 123), 40.0, 5e9, 1e8, 123, 2), (A("i", 128 << 20, 16 << 30, 8 << 30, 9), None, 1e6, 3e9, 9, 1),
              (A("i0", 0, 16 << 30, 8 << 30, 9), 5.0, None, None, 9, 1), (A("i1", 0, 16 << 30, None, None), None, None, None, None, 3),
              (A("n", 0, 0, 0, 0), None, 7.0, None, 5, 1), (A("e", (1 << 30) - 1, 0, 0), None, 2.0, None, None, 1), (A("f", 1 << 30, 0, 4 << 30), None, None, 6.0, 77, 1),
              ({"name": "partial", "luid": [0, 1]}, None, None, None, None, 1), (A("g", 0, 0, 2 << 30), 1.0, 3.0, 0.0, 1, 1), (A("h", 4 << 30, 0, 0, 0), None, None, None, 0, 1)]
    texts = [[], [["noparen", [["a", 1.0]]]], [["\\GPU X(*)\\Y", [[None, 1.0], ["i", None], ["i2", 3.0]]]],
             [["\\GPU Process Memory(*)\\Dedicated Usage", [["pid_1_luid_0x0_0x1_phys_0", 1e16], ["pid_2_luid_0x0_0x1_phys_0", 123456789.0], ["p3", 0.0001], ["p4", 1e-05], ["p5", -0.0]]],
              ["\\GPU Adapter Memory(*)\\Dedicated Usage", [["luid_0x0_0x1_phys_0", 1.5e300], ["x", float("nan")], ["y", float("inf")], ["z", -float("inf")]]]],
             [["a(b)c(d)e", [["I", 2.5]]], ["(x", [["I", 1e15]]], [")y", [["I", 0.1]]], ["p(q", [["I", 1 / 3]]]]]
    import struct
    step = lambda x, k: struct.unpack("<d", struct.pack("<q", struct.unpack("<q", struct.pack("<d", x))[0] + k))[0]       # the k-th float after x (positive x)
    edges = [step(e, k) for e in (1e-4, 1e16) for k in (-1, 0, 1)]
    floats = edges + [10 ** rnd.uniform(-4, 16) * rnd.choice([1, -1]) for _ in range(100)] + [0.0, -0.0, 1.0, 123.0, 1e16, 1e15, 9999999999999998.0, 1e17, 0.0001, 0.00001, 1e-05, 1.5e-07, 1.5e300, 5e-324, 1.7976931348623157e308, 2.5, 1 / 3, 0.1 + 0.2,
              float("inf"), -float("inf"), float("nan"), 12345.678, -987654321.0, 1e22, 1e21, 123456789012345680.0]
    import struct
    for _ in range(200):
        f = struct.unpack("<d", struct.pack("<Q", rnd.getrandbits(64)))[0]
        floats.append(f)
    return luids, eng, mem, picks, merges, texts, floats


def win_gpu_check(base, hw, wc):
    """The Windows GPU parsers through _win_gpu_cases, in base/gpu.json; -> number of problems with the cases themselves."""
    luids, eng, mem, picks, merges, texts, floats = _win_gpu_cases()
    import random
    br = random.Random(20261232)
    pr = _probe_result
    items = lambda d: [[k[0], k[1], v] for k, v in d.items()]
    out = {"luid": [[x, pr(lambda: hw.luid_key(x))] for x in luids],
           "engine": [[x, pr(lambda: items(hw.parse_gpu_engine([tuple(i) for i in x])))] for x in eng],
           "memory": [[x, pr(lambda: items(hw.parse_adapter_memory([tuple(i) for i in x])))] for x in mem],
           "pick": [[x, pr(lambda: hw.pick_adapter(x))] for x in picks],
           "merge": [[list(x), pr(lambda: hw.merge_gpu(*x))] for x in merges],
           "as_text": [[x, pr(lambda: wc.as_text([(p, [tuple(i) for i in its]) for p, its in x]))] for x in texts],
           "float_repr": [[struct_hex(f), repr(f)] for f in floats],
           "bytes_repr": [[b.hex(), repr(b)] for b in [b"", b"'", b'"', b"'\"", b"a\\b\t\n\r", bytes(range(256))] + [bytes(br.getrandbits(8) for _ in range(br.randint(0, 40))) for _ in range(40)]]}
    # input floats go as "h:<hex bits>": JSON has no nan or inf, and a decimal float read back may differ in its last bit
    def bits(x):
        if isinstance(x, float):
            return "h:" + struct_hex(x)
        if isinstance(x, (list, tuple)):
            return [bits(y) for y in x]
        if isinstance(x, dict):
            return {k: bits(y) for k, y in x.items()}
        return x
    out = {k: [[bits(c[0])] + list(c[1:]) for c in v] if k not in ("float_repr", "bytes_repr") else v for k, v in out.items()}
    with open(os.path.join(base, "gpu.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=0)
    n = sum(len(v) for v in out.values())
    print(f"  win gpu cases: {n} inputs through the Windows GPU parsers and Python's float repr; written to {base}")
    return 0 if n > 250 and any(r[1].get("ok") for r in out["engine"]) else 1


def struct_hex(f):
    import struct
    return struct.pack(">d", f).hex()


REG_TEST_KEY = "Software\\moe-cache-ci-regtest"      # a CI runner's own key for the registry value cases (written only on Windows, by win_gpu_live)


def win_gpu_live(base, m, hw, wc):
    """On Windows: the live DXGI adapters, the registry's adapter memory and driver versions, and the PDH GPU memory counters, in base/live_gpu.json."""
    ads = hw.dxgi_adapters()
    ded = m.win_dedicated_vram()
    names = sorted(set(list(ded) + [a["name"] for a in ads] + ["no such adapter"]))
    paths = [wc.ADAPTER_DEDICATED, wc.PROC_DEDICATED, "\\No Such Object(*)\\No Such Counter"]
    try:
        got = wc.pdh_read(paths)
        pdh = {p: sorted(str(i) for i, _ in items) for p, items in got}
    except Exception as e:  # noqa: BLE001
        pdh = {"error": type(e).__name__}
    # registry value kinds (the readers' str() and bytes() rules): written under HKEY_CURRENT_USER on the CI runner, read back the way winreg gives them
    import winreg
    reg = {}
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, REG_TEST_KEY)        # a key left by an earlier run: start from nothing (the workflow removes it after the tests)
    except OSError:
        pass
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, REG_TEST_KEY) as k:
        for n, kind, v in [("sz", winreg.REG_SZ, "  Name  "), ("esz", winreg.REG_EXPAND_SZ, "x%y%"), ("dw", winreg.REG_DWORD, 7), ("qw", winreg.REG_QWORD, 2 ** 40),
                           ("multi", winreg.REG_MULTI_SZ, ["a", "b c"]), ("multi0", winreg.REG_MULTI_SZ, []), ("bin", winreg.REG_BINARY, b"\x01\x02'"),
                           ("bin0", winreg.REG_BINARY, b""), ("none", winreg.REG_NONE, b""), ("none1", winreg.REG_NONE, b"\x05"),
                           ("be", winreg.REG_DWORD_BIG_ENDIAN, b"\x00\x00\x00\x07"), ("link", winreg.REG_LINK, b"a\x00"), ("res", winreg.REG_RESOURCE_LIST, b"\x01")]:
            winreg.SetValueEx(k, n, 0, kind, v)
            got = winreg.QueryValueEx(k, n)[0]
            try:
                mem = got if isinstance(got, int) else int.from_bytes(bytes(got), "little")
            except TypeError:
                mem = None
            reg[n] = [str(got).strip(), mem]
    live = {"dxgi": [dict(a, luid=list(a["luid"])) for a in ads], "dedicated": ded, "driver": {n: m.win_driver_version(n) for n in names}, "pdh": pdh, "registry": reg}
    with open(os.path.join(base, "live_gpu.json"), "w", encoding="utf-8") as f:
        json.dump(live, f, indent=0)
    print(f"  win gpu live: {len(ads)} DXGI adapters, {len(ded)} registry adapters, PDH {[(k, len(v)) for k, v in pdh.items()]}; written to {base}")


def win_check(out_dir):
    """The Windows CPU and memory probes. On every OS: bin/mcinc_sysinfo.py parse_core_records and hybrid_masks over core_cases(), in
    out_dir/win/cores.json. On Windows also the live readings (win_memory, win_commit, win_cores, physical_cores) in out_dir/win/live.json, for the Rust
    probes' test on the same runner."""
    import importlib.util
    base = os.path.join(out_dir, "win")
    os.makedirs(base, exist_ok=True)
    m = _launcher_copy("win")
    res = []
    for name, buf in core_cases():
        groups = set()
        cores = m.parse_core_records(buf, groups)
        hm = m.hybrid_masks(cores)
        res.append({"case": name, "buf": buf.hex(), "cores": cores, "groups": sorted(groups), "hybrid": [hm[0], hm[1]] if hm else None})
    with open(os.path.join(base, "cores.json"), "w", encoding="utf-8") as f:
        json.dump({"probes": "bin/mcinc_sysinfo.py parse_core_records, hybrid_masks", "cases": res}, f, indent=0)
    print(f"  win cases: {len(res)} core-record buffers through parse_core_records and hybrid_masks; written to {base}")
    def load(name, path):
        s = importlib.util.spec_from_file_location(name, os.path.join(HERE, *path))
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        return mod
    hw, wc = load("moe_cache_hw_copy", ["bin", "moe_cache_hw.py"]), load("win_counters_copy", ["planner", "win_counters.py"])
    bad = win_gpu_check(base, hw, wc)
    phys = []
    saved = (m.WINDOWS, m.win_cores, m.say, os.cpu_count)
    try:
        for cores, groups, cpu in [([], 1, 16), ([], 2, 128), ([], 1, None), ([], 3, 0), ([], 1, 1), ([[1, [0, 1]], [0, [2]]], 1, 4), ([[0, [0]]], 2, 8)]:
            said = []
            def fake(cores=cores):
                return [tuple(c) for c in cores]
            fake.groups = groups
            m.WINDOWS, m.win_cores, os.cpu_count = True, fake, (lambda cpu=cpu: cpu)
            m.say = lambda msg, err=True: said.append([msg, err])
            m._SAID_ONCE.clear()
            phys.append({"cores": cores, "groups": groups, "cpu_count": cpu, "out": _probe_result(m.physical_cores), "said": said})
    finally:
        m.WINDOWS, m.win_cores, m.say, os.cpu_count = saved
        m._SAID_ONCE.clear()
    with open(os.path.join(base, "physical.json"), "w", encoding="utf-8") as f:
        json.dump({"probe": "bin/mcinc_sysinfo.py physical_cores, Windows branch", "cases": phys}, f, indent=0)
    if m.WINDOWS:
        said = []
        m.say = lambda msg, err=True: said.append([msg, err])
        cores = m.win_cores()
        live = {"win_memory": list(m.win_memory()), "win_commit": list(m.win_commit()), "win_cores": cores, "groups": getattr(m.win_cores, "groups", None),
                "physical_cores": m.physical_cores(), "cpu_count": os.cpu_count(), "said": said}
        with open(os.path.join(base, "live.json"), "w", encoding="utf-8") as f:
            json.dump(live, f, indent=0)
        print(f"  win live: {len(cores)} cores, memory {live['win_memory']}, commit {live['win_commit']}; written to {base}")
        win_gpu_live(base, m, hw, wc)
    return bad


def _fuzz_inputs(rnd, n_main):
    """Random tune() arguments (planner/gguf_plan.py) and plan_info() arguments (planner/plan.py) for one case."""
    GIB_ = 1 << 30
    t = {"ctx": rnd.choice([2048, 3000, 8192, 32768, 65536, 100000, 131072, 262144, 300000, 1048576]), "free": rnd.choice([None, rnd.randint(0, 48) * GIB_ + rnd.randint(0, GIB_), rnd.uniform(0.5, 24) * GIB_]),
         "kv_q8": rnd.random() < 0.3, "want_cache": rnd.random() < 0.7, "reserve_gb": rnd.choice([0.0, 0.25, 0.5, 1.0, 2.5]),
         "ub": rnd.choice([None, None, 256, 512, 1024, 2048, 4096]), "long_prompt": rnd.random() < 0.2, "plugin": rnd.random() < 0.8,
         "free_source": rnd.choice([None, "nvidia-smi", "nvidia-smi-free", "amd-sysfs", "dxgi"]), "mtp": rnd.random() < 0.2, "keep_ub": rnd.random() < 0.1,
         "cut_block": rnd.random() < 0.8, "llama_build": rnd.choice([None, 12000, 13565]),
         "floor_ncmoe": rnd.choice([None, None, rnd.randint(0, n_main)]), "floor_ub_max": rnd.choice([None, None, 512, 2048])}
    if rnd.random() < 0.25:
        t["measured"] = {"non_expert_mib": rnd.uniform(300, 9000), "gap_mib": rnd.uniform(0, 900),
                         "buffers": {u: {"compute_mib": rnd.uniform(50, 3000), "context_mib": rnd.uniform(0, 2000)} for u in rnd.sample([256, 512, 1024, 2048, 4096], rnd.randint(1, 3))}}
        if rnd.random() < 0.5:
            t["measured"]["draft_mib"] = rnd.uniform(0, 800)
    # critic N1 (d1c port): the rest of the input space the Rust tune has fields for, drawn from a generator seeded by one draw of rnd (the draws above keep
    # their values in this case; every later case's draws move, rnd being one stream for all cases): KV type names and pairs, the stock row and the MTP head, the draft micro-batch, the build at the boundary, the "room" free figure,
    # int-typed and zero recorded figures, and the environment values tune reads (set around its call, never MOE_CACHE_PLAN_RULE on: Rust refuses that)
    w = type(rnd)(rnd.random())
    if w.random() < 0.3:
        t["kv_q8"] = w.choice(["q4_0", "f16", "bf16", "q5_1", "zz9", ("q8_0", "q4_0"), ("f16", "f16")])
    if w.random() < 0.15:
        t.update(plugin=False, stock_row_ok=True, ctx=w.choice([65536, 65536, t["ctx"]]), kv_q8=w.choice([False, "f16", t["kv_q8"]]))
    t["mtp_head_loaded"] = w.random() < 0.3
    t["mtp_draft_ub"] = w.choice([None, None, None, 256, 512, 2048, 4096])
    if w.random() < 0.3:
        t["llama_build"] = w.choice([12650, 12651, 12652])
    if w.random() < 0.15:
        t["free_source"] = w.choice(["room", "room", ""])
    if "measured" in t and w.random() < 0.5:
        mm = t["measured"]
        for k in ("non_expert_mib", "gap_mib", "draft_mib"):
            if k in mm and w.random() < 0.5:
                mm[k] = w.choice([0, w.randint(1, 9000)])
        for v in mm["buffers"].values():
            for k in ("compute_mib", "context_mib"):
                if w.random() < 0.4:
                    v[k] = w.choice([0, 0.0, w.randint(1, 3000)])
    t["env"] = {k: w.choice(vals) for k, vals in (("MOE_CACHE_PREFILL_NO_LAYER_LOSS", [None, None, "1", " On ", "no", "true"]),
                                                    ("MOE_CACHE_ROOM_GAP_MIB", [None, None, "600", " 250 ", "0", "x"]),
                                                    ("MOE_CACHE_FLOOR_BLOCK_SHARE", [None, None, "0.9", "0.1", "abc"]),
                                                    ("MOE_CACHE_PLAN_RULE", [None, None, "0", ""]),
                                                    ("MOE_CACHE_FLOOR_KEEPS_BLOCK", [None, None, "0", " Off ", "1"])) if w.random() < 0.3}    # LAUNCHER-2050
    # the record lookup's other keys, as measured_loads builds them (drawn after the draws above, so those keep their values): the ready-time overhead's
    # history, per -ub drafts and the draft's own compute, the floor's twin, the miss texts, and per buffer: its time, load count, the other engine's
    # figure (plus a margin, or times the engines' ratio), another build's or another KV type's load, a store from before the engines were kept apart
    if "measured" in t and w.random() < 0.6:
        mm = t["measured"]
        at = lambda: w.choice(["2027-01-01 10:00", "2026-12-31 23:59", "", None, "2027-01-01T10:00:00+00:00 é"])
        fig = lambda: w.choice([0, 0.0, w.randint(1, 3000), round(w.uniform(1, 3000), 1)])
        if "gap_mib" in mm and w.random() < 0.5:
            mm["gap_mib_how"] = w.choice([["ready", w.randint(1, 8)], ["exit", 1], None])
            mm["gap_mib_at"] = at()
        ubs = [128, 512, 1024, 2048, 4096]
        if w.random() < (0.8 if t["mtp"] else 0.3):
            mm["drafts"] = {u: w.choice([fig(), round(w.uniform(50, 900), 1)]) for u in w.sample(ubs, w.randint(0, 4))}
            if w.random() < 0.7:
                mm["drafts_shared_compute"] = {u: w.choice([fig(), round(w.uniform(20, 400), 1)]) for u in (list(mm["drafts"]) if w.random() < 0.8 else w.sample(ubs, 2))}
        if w.random() < 0.15:
            mm["twin"] = True
        miss_texts = ["no load at this context was recorded", "", "the GPU (no name) could not be identified é"]
        if w.random() < 0.3:
            mm["miss"] = w.choice(miss_texts)
        if w.random() < 0.3:
            mm["miss_by_ub"] = {u: w.choice(miss_texts) for u in w.sample(ubs, w.randint(0, 3))}
        if w.random() < 0.3:
            mm["miss_weights"] = w.choice(miss_texts)
        for v in (mm.get("buffers") or {}).values():
            if w.random() < 0.3:
                v["compute_mib_at"] = at()
            if w.random() < 0.3:
                v["buffer_loads"] = w.choice([1, 2, 5, 8, 12])
            kind = w.choice([None, None, "forecast", "gap", "engine", "build", "kv", "legacy"])
            other = w.choice(["stock", "plugin", "stock"])
            if kind == "forecast":
                v["buffer_forecast"] = {"engine": other, "raw_mib": fig(), "margin_mib": fig(), **({"twin": True} if w.random() < 0.3 else {})}
            if kind in ("gap", "engine", "forecast") and w.random() < 0.8:
                v["buffer_engine"] = other
            if kind == "gap":
                v["buffer_gap"] = {"ratio": round(w.uniform(0.5, 2.5), 3), "mib": fig(), "n": w.randint(1, 4), "ctx": w.choice([8192, 65536]), "ub": w.choice(ubs)}
            if kind == "build":
                v["from_build"] = {"build": w.choice(["a1b2c3d4e5f6a7b8", "abc", "éèêëāăą0123"]), "at": at(), "raw_mib": fig(), "margin_mib": fig(),
                                   "neutral_patches": w.choice([None, ["0108"], [], ["0108", "0201"]]),
                                   **({"fit_text": w.choice(["llama-fit-params gives the same figure on both builds (900 vs 905 MiB, within 1 %)",
                                                              "fit-figure rule not used: the donor's load has no fit figure stored", ""])} if w.random() < 0.6 else {})}
            if kind == "kv":
                v["from_kv"] = {"kv": w.choice(["q8_0/q8_0", "f16/f16", "q4_0/q8_0"]), "at": at(), "raw_mib": fig(), "margin_mib": fig()}
            if kind == "legacy":
                v["buffer_legacy"] = True
    # plan_info reads the machine (nvidia-smi, AMD sysfs, free RAM) for a figure it is not given: given here, or read from the stubbed machine below
    p = {"ctx": t["ctx"], "kv": rnd.choice(["f16", "f16", "q8_0", "q8_0", "q4_0", "bf16"]), "mtp": t["mtp"], "vram_gib": rnd.choice([0.0, rnd.uniform(0, 32)]),
         "ram_gib": rnd.uniform(4, 128), "profile": rnd.choice([None, None, None, "", "p.usage"])}   # bf16: plan.py refuses it (PlanError)
    # the machine plan_info reads for a figure it is not given (a quarter of the cases): stubbed readers, the same on every OS (fuzz_machine)
    if rnd.random() < 0.25:
        m = {"smi": rnd.choice(["rows", "rows", "cli", "rows_none", "none", "cli_two", "cli_garbage", "cli_empty"]), "smi_mib": rnd.choice([0, rnd.randint(1, 49152)]),
             "cards": sorted(rnd.sample(range(len(FUZZ_CARDS)), rnd.randint(0, 3))), "mem_kib": rnd.randint(0, 64 << 20),
             "mem": rnd.choice(["ok", "ok", "old_kernel", "no_line"])}      # no_line: /proc/meminfo with MemFree only (Windows: the memory query fails);
        # old_kernel: no MemAvailable, but MemFree, Buffers, Cached and Shmem (fuzz_machine; Windows: the query works)
        p["machine"] = m
        if rnd.random() < 0.8:
            p["vram_gib"] = None
        if rnd.random() < 0.6:
            p["ram_gib"] = None
    # gguf_plan.kv_bytes: every KV type form the planner holds (False / True / a name / a (K, V) pair; an unknown name sizes as f16)
    k = {"ctx": t["ctx"], "kv_q8": rnd.choice([False, True, "q4_0", "bf16", "f32", "q5_1", "q4_1", "iq4_nl", "zz9", ("q8_0", "q4_0"), ("f16", "q5_0")]),
         "n_seq": rnd.randint(1, 8), "ub": rnd.choice([None, 128, 512, 2048]), "swa_full": rnd.random() < 0.1}
    # the tables, block and layout helpers tune() calls (gguf_plan): their own random arguments; env: a value for the two settings read from the environment
    GIB_F = float(GIB_)
    b = {"ctx": rnd.choice([t["ctx"], 0, 4096, 16384, 32768, 40000, 65536, 131072, 200000, 262144, 524288]), "ub": rnd.choice([128, 256, 512, 768, 1024, 2048, 3000, 4096, 8192]),
         "shape": rnd.choice(["model", "model", "qwen35b", "qwen4", "near"]), "room": rnd.choice([0, -1.0, rnd.uniform(0, 32) * GIB_F, rnd.randint(0, 64) * GIB_]),
         "uncounted": rnd.choice([0, 0, rnd.randint(0, 2 * GIB_)]), "mtp": rnd.random() < 0.3, "head_loaded": rnd.random() < 0.5, "skip": rnd.random() < 0.5,
         "free": rnd.choice([rnd.randint(0, 48) * GIB_, rnd.uniform(0, 48) * GIB_F]), "compute_mib": rnd.choice([0, rnd.randint(1, 8000), rnd.uniform(0, 8000)]),
         "reserve_gb": rnd.choice([0.0, 0.25, 1.0, 2.5]), "block": rnd.choice([0, rnd.randint(0, 3 * GIB_), rnd.uniform(0, 3) * GIB_F]),
         "free_source": rnd.choice([None, "nvidia-smi", "nvidia-smi-free", "amd-sysfs", "dxgi"]),
         "env_share": rnd.choice([None, "", " ", "0.7", " 0.3 ", "2", "-1", "abc", "inf", "-inf", "nan", "1_0", "1e-1", "+.5", "0x1", "\x1f0.25\x1c", "\x0b0.5\x0c", " \x1d0.4"]),
         "env_gap": rnd.choice([None, "", " 600 ", "5000", "-3", "1e3", "inf", "nan", "x", "2_5", "4096.0", "\x1f600", "\x1c 700 \x1f", "\t800\r", "\x0b900"]),
         # float sums whose plain and compensated results differ (the KV sums are dyadic and cannot tell them apart): mixed magnitudes, 0.1, -0.0,
         # the smallest and largest floats, +inf (no nan, no -inf: a nan's bits are not compared)
         "floats": [rnd.choice([rnd.uniform(-1e3, 1e3), rnd.uniform(-1, 1) * float(f"1e{rnd.randint(-300, 300)}"), 0.1, -0.0, 5e-324, 1e308, -1e308, 1e16, 1.0,
                                float("inf")]) for _ in range(rnd.randint(0, 9))],
         "mbuf": (t.get("measured") or {}).get("buffers") or rnd.choice([{}, {512: {"compute_mib": rnd.uniform(50, 3000)}, 2048: {"compute_mib": 0}},
                                                                       {0: {"compute_mib": rnd.choice([rnd.uniform(50, 3000), rnd.randint(50, 3000)])}},
                                                                       {1024: {"compute_mib": rnd.randint(50, 3000)}, 4096: {"compute_mib": rnd.uniform(50, 3000)}}])}
    return t, p, k, b


# The record lookup (planner/load_record.py lookup): stores made by the real writers (keep_largest_buffers_by_engine, merge_overhead) plus hand-made and broken
# entries, from small pools so the keys of a query meet them, each store queried many times. Its own random stream (seed + 1): the planner cases above keep theirs.
LK_MACHINES, LK_BUILDS, LK_MODELS = ["gpuA", "gpuB"], ["b1", "b2", "b3"], ["m1", "m2"]
LK_CTX, LK_UBS, LK_KVS = [8192, 65536], [512, 2048], [False, True, "q4_0", ["q8_0", "q4_0"]]
LK_FA, LK_BASES = ["on", "off", "auto", None], ["b13565", "b13000", None, ""]
LK_H, LK_N = "h" + "0123456789abcdef", "n" + "eb8f96b720343d58"      # a content hash, and the reviewed digest of the neutral patch 0108 (load_record.NEUTRAL_PATCH_DIGESTS)
LK_PATCHES = [None, ["0001", "0002", LK_H], ["0001", "0002", LK_H, "0108", LK_N], ["0001", "0002", LK_H, "0108"], ["0001", "0002", "0108", LK_N, "h" + "f" * 16],
              ["0108"], [], "0001", ["0001", "0001", LK_H], [LK_H, LK_N], ["0001", 5, LK_H], ["0001", "0002", LK_H, "0201"], ["0001", "0002", LK_H, "nffff"]]


def _lk_at(r):
    return r.choice(["2027-01-01 10:00", "2027-01-01 10:00", "2026-12-31 23:59", "2027-01-02 08:30", "", None, 20270101, ["x"], "2027-01-01 10:00 é"])


def _lk_fig(r):
    return r.choice([r.randint(1, 3000), round(r.uniform(1, 3000), 1), round(r.uniform(1, 3000), 1), 0, -5, True, "900", None, float("nan"), float("inf"), 10**30, 5e-324])


def _lk_store(lr, r):
    """One store as the launcher writes it (and a few it never writes): -> (text, or None for no file, or bytes for a file that is not UTF-8; the loads
    written, as hints for queries that meet them)."""
    kv_names = [lr.kv_name(k) for k in LK_KVS]
    hints = []
    d = {"schema": r.choice([1, 1, 1, 1, 1.0, True, 2]) , **{k: {} for k in lr.KINDS}}
    for _ in range(r.randint(0, 10)):                  # buffers, by the real writer: a few loads of either engine into one entry
        key = [r.choice(LK_MACHINES), r.choice(LK_BUILDS), r.choice(LK_MODELS), r.choice(LK_CTX), r.choice(LK_UBS), r.choice(kv_names)]
        if r.random() < 0.05:
            key[3] = float(key[3])                     # a key part Python's == takes (65536.0 == 65536), its text does not
        k = json.dumps(key)
        if r.random() < 0.2:                           # an older store: no per-engine window
            ent = {"compute_mib": _lk_fig(r), "context_mib": _lk_fig(r), "at": _lk_at(r)}
            for f, vals in (("engine", ["stock", "plugin", None]), ("mtp", [True, False, 1, None]), ("fa", LK_FA), ("base", LK_BASES), ("loads", [1, 3, True, "2"])):
                if r.random() < 0.7:
                    ent[f] = r.choice(vals)
        else:
            ent = d["buffers"].get(k)
            for _ in range(r.randint(1, 3)):
                eng = r.choice(["stock", "plugin"])
                new = {"compute_mib": _lk_fig(r) if r.random() < 0.3 else round(r.uniform(50, 3000), 1), "context_mib": round(r.uniform(0, 2000), 1),
                       "at": _lk_at(r), "engine": eng, "mtp": r.choice([True, False, False]), "fa": r.choice(LK_FA), "base": r.choice(LK_BASES),
                       "patches": r.choice(LK_PATCHES)}
                try:
                    ent = lr.keep_largest_buffers_by_engine(ent, new, eng)
                except (TypeError, ValueError):
                    break                              # a broken entry the real save cannot merge into (it returns False): the entry stays as it is
                hints.append(dict(new, key=key))
        if r.random() < 0.6 and isinstance(ent, dict):
            ent["fit_mib"], ent["fit_recipe"] = r.choice([1000.0] * 6 + [1200.5, 0, None, "x", True, float("nan")]), r.choice(["r1", "r1", "r1", "r2", None])
        if r.random() < 0.4:                           # a fit figure stored into one engine's window
            by = ent.get("by_engine") if isinstance(ent, dict) else None
            sub = by.get(r.choice(["stock", "plugin"])) if isinstance(by, dict) else None
            if isinstance(sub, dict):
                sub["fit_mib"], sub["fit_recipe"] = r.choice([1000.0, 1000.0, 1200.5]), r.choice(["r1", "r1", "r2"])
        if r.random() < 0.06:                          # broken shapes: what a hand edit or another version might leave
            ent = r.choice([[1, 2], "x", 0, 7, {}, {"by_engine": [1]}, {"by_engine": {"stock": 5}}, {"by_engine": {"stock": {}, "plugin": "x"}},
                            {"by_engine": {"": {"compute_mib": 900}}, "compute_mib": 800}, {"compute_mib": 900, "fa": ["on"]}, {"by_engine": "stock"}])
        d["buffers"][k] = ent
    for _ in range(r.randint(0, 3)):                   # the model's weights, per MTP on / off
        k = lr._key(r.choice(LK_MACHINES), r.choice(LK_BUILDS), r.choice(LK_MODELS), r.random() < 0.3)
        d["weights"][k] = r.choice([{"non_expert_mib": _lk_fig(r), "at": _lk_at(r)}, {"non_expert_mib": round(r.uniform(300, 9000), 1), "at": _lk_at(r)}, {}, [1], "x", 3])
    for _ in range(r.randint(0, 3)):                   # the ready-time overhead, by the real writer, and broken windows
        k = lr._key(r.choice(LK_MACHINES), r.choice(LK_BUILDS), r.choice(["stock", "plugin"]), False, r.choice([None, "nvidia-smi", "amd-sysfs"]))
        o = None
        for _ in range(r.randint(1, 3)):
            o = lr.merge_overhead(o, round(r.uniform(0, 900), 1), _lk_at(r), r.choice(["ready", "exit"]))
        if r.random() < 0.15:
            o = r.choice([{"gap_mib": 300, "how": "ready", "recent": r.choice(["abc", 5, {"a": 1}, True, None, []])}, {"gap_mib": True, "how": "ready"},
                          {"gap_mib": "300"}, [1], "x", 2])
        d["overhead"][k] = o
    for _ in range(r.randint(0, 8)):                   # the MTP drafts, keyed as the buffers
        k = json.dumps(r.choice(hints)["key"] if hints and r.random() < 0.7 else
                       [r.choice(LK_MACHINES), r.choice(LK_BUILDS), r.choice(LK_MODELS), r.choice(LK_CTX), r.choice(LK_UBS), r.choice(kv_names)])
        dr = {"draft_mib": r.choice([round(r.uniform(50, 900), 1), round(r.uniform(50, 900), 1), 0, True, "x"]), "at": _lk_at(r),
              "draft_ub": r.choice([512, 2048, 4096, 512, 2048, "2048", " 512 ", "5_12", "1.5", 2048.7, True, None, 0, [512], {"u": 1}, float("inf"), float("nan")]),
              "parse": r.choice([3, 3, 3, 1, 2, None, "3", [3], 3.5, True, float("nan")])}
        if r.random() < 0.4:
            dr.update(draft_mib=round(r.uniform(50, 900), 1), draft_ub=4096, parse=3)      # a draft every plan here can use
        if r.random() < 0.5:
            dr["shared_compute_mib"] = r.choice([round(r.uniform(20, 400), 1), 100, True, "x", None])
        if r.random() < 0.05:
            dr = r.choice([[1], "x", 4])
        d["drafts"][k] = dr
    for kind in lr.KINDS:
        if r.random() < 0.02:
            d[kind] = r.choice([[], "x", None, 5])        # _read puts {} in its place
    if r.random() < 0.02:
        d.pop("schema")
    text = json.dumps(d, indent=r.choice([None, 1]), ensure_ascii=r.random() < 0.8)
    text = _lk_text(r, text, d)
    return text, hints


def _lk_text(r, text, d):
    """The store's text, sometimes broken: no file, a BOM, bytes that are not UTF-8, not JSON, a key written twice, NaN and 1e400."""
    c = r.random()
    if c < 0.03:
        return None                                    # no store file
    if c < 0.05:
        return r.choice([b"\xef\xbb\xbf" + text.encode(), text.encode()[:-1] + b"\xff}", b"\x80"])     # a BOM, bytes that are not UTF-8
    if c < 0.08:
        return r.choice([text[:-3], text + " x", "[1, 2]", "", "null", '{"schema": 1, "buffers": {} } }'])   # not JSON, not a dict
    if c < 0.12 and d["buffers"]:                      # a key written twice: Python keeps the first place and the last value
        k0 = next(iter(d["buffers"]))
        at = text.index('"buffers": {') + len('"buffers": {')
        return text[:at] + json.dumps(k0) + ': {"compute_mib": 1234.5, "at": "2030-01-01"}, ' + text[at:]
    if c < 0.14:
        return text.replace("0.0", "NaN", 1).replace("1.5", "1e400", 1)
    return text


def lookup_fuzz(d, seed, n, gp=None, models=(), run=None):
    """n random lookups over stores from _lk_store (written under d/lookup): -> {"stores": [...], "queries": [...]} for cases.json. Each query's answer (or its
    error class and text), its key order, and how many times the fit probe was called and in what order: the Rust port must call it at Python's point."""
    import importlib.util, random
    spec = importlib.util.spec_from_file_location("load_record_fuzz", os.path.join(HERE, "planner", "load_record.py"))
    lr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lr)
    r = random.Random(seed + 1)
    stores, queries = [], []
    hints = []
    for i in range(max(1, n // 20)):
        s, h = _lk_store(lr, r)
        hints.append(h)
        sd = os.path.join(d, "lookup", f"s{i}")
        os.makedirs(sd, exist_ok=True)
        if s is not None:
            with open(os.path.join(sd, lr.FILE_NAME), "wb") as f:
                f.write(s if isinstance(s, bytes) else s.encode("utf-8"))
        stores.append({"text": s} if isinstance(s, str) or s is None else {"hex": s.hex()})
    for _ in range(n):
        i = r.randrange(len(stores))
        a = {"machine": r.choice(LK_MACHINES + [""]) if r.random() < 0.03 else r.choice(LK_MACHINES), "build": r.choice(LK_BUILDS), "model": r.choice(LK_MODELS),
             "ctx": r.choice(LK_CTX), "ub": r.choice(LK_UBS + [None]), "kv": r.choice(LK_KVS), "engine": r.choice(["stock", "plugin"]), "mtp": r.random() < 0.3,
             "free_source": r.choice([None, "nvidia-smi", "amd-sysfs"]), "draft_ub": r.choice([None, None, 512, 2048, 4096]), "base": r.choice(LK_BASES + ["b13565"]),
             "fa": r.choice(LK_FA + ["on"]), "patches": r.choice(LK_PATCHES)}
        if hints[i] and r.random() < 0.8:              # a query that meets a load written into this store, or its neighbour: another build, KV type or engine
            h = r.choice(hints[i])
            kvs = {lr.kv_name(k): k for k in LK_KVS}
            a.update(machine=h["key"][0], build=h["key"][1], model=h["key"][2], ctx=int(h["key"][3]), ub=h["key"][4], kv=kvs[h["key"][5]], engine=h["engine"],
                     mtp=h["mtp"], fa=h["fa"] if r.random() < 0.9 else a["fa"], base=h["base"] if r.random() < 0.9 else a["base"])
            c = r.random()
            if c < 0.35:
                a["build"] = r.choice([b for b in LK_BUILDS if b != a["build"]])
                p = h["patches"]
                a["patches"] = r.choice([p, LK_PATCHES[1] if p == LK_PATCHES[2] else LK_PATCHES[2] if p == LK_PATCHES[1] else r.choice(LK_PATCHES), r.choice(LK_PATCHES)])
            elif c < 0.55:
                a["kv"] = r.choice([k for k in LK_KVS if lr.kv_name(k) != h["key"][5]])
            elif c < 0.7:
                a["engine"] = "plugin" if a["engine"] == "stock" else "stock"
            if r.random() < 0.4:
                a["mtp"] = True
        fit = r.choice([None, None, {"ret": [r.choice([1000.0, 1004.0, 1100.0, 900.0]), "r1"]}, {"raise": True}, {"ret": None}, {"ret": [r.choice([1000.0, 1004.0, 1100.0, 900.0, 1500.0, 700.0, 1000]), r.choice(["r1", "r1", "r2"])]},
                        {"ret": [r.choice([1000.0, 1004.0, 1100.0, 900.0]), "r1"]},
                        {"ret": [r.choice([0, -1.0, True, "x", float("nan")]), "r1"]}, {"ret": [None, None, "this start's probe budget (10 s) was spent"]}])
        env = r.choice([None, None, "0", "1"])
        calls = []
        def fit_now(fit=fit):
            calls.append(1)
            if "raise" in fit:
                raise RuntimeError("probe failed")
            return tuple(fit["ret"]) if fit["ret"] is not None else None
        if env is not None:
            os.environ["MOE_CACHE_OTHER_BUILD_FIT"] = env
        try:
            kv = tuple(a["kv"]) if isinstance(a["kv"], list) else a["kv"]
            out = {"ok": lr.lookup(os.path.join(d, "lookup", f"s{i}"), **dict(a, kv=kv), fit_now=fit_now if fit is not None else None)}
            out["keys"] = list(out["ok"])
        except Exception as e:  # noqa: BLE001  (the class and the text are what the Rust side must copy)
            out = {"err": type(e).__name__, "msg": str(e)}
        finally:
            os.environ.pop("MOE_CACHE_OTHER_BUILD_FIT", None)
        queries.append({"store": i, "args": gguf_build.enc(a), "fit": gguf_build.enc(fit), "env": env, "out": gguf_build.enc(json.loads(json.dumps(out))), "fit_calls": len(calls)})
    return {"stores": stores, "queries": queries, "loads": loads_fuzz(r, lr, d, stores, hints, n // 5, gp, models, run)}


def lk_enc(v):
    """gguf_build.enc, with a dict keyed by ints (measured_loads' per -ub dicts) kept apart: {"int_keys": [[k, v], ...]} in its order."""
    if isinstance(v, dict) and v and not all(isinstance(k, str) for k in v):
        return {"int_keys": [[k, lk_enc(x)] for k, x in v.items()]}
    if isinstance(v, dict):
        return {k: lk_enc(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [lk_enc(x) for x in v]
    return gguf_build.enc(v)


def _measured_loads_fn():
    """bin/mcinc_loads.py measured_loads on its own (the launcher runs the file into its globals): its source, compiled into a namespace the caller fills."""
    import ast
    src = open(os.path.join(HERE, "bin", "mcinc_loads.py"), encoding="utf-8").read()
    fn = next(x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "measured_loads")
    stages = ast.parse(open(os.path.join(HERE, "bin", "mcinc_stages2.py"), encoding="utf-8").read())
    loop_ubs = next(ast.literal_eval(x.value) for x in stages.body if isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") == "LOOP_UBS")
    ns = {"os": os, "LOOP_UBS": loop_ubs, "planner_path": lambda: None, "fit_device_for": lambda a: None, "fit_budget_for": lambda a: None}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "mcinc_loads.py", "exec"), ns)
    return ns


def loads_fuzz(r, lr, d, stores, hints, n, gp, models, run):
    """n random measured_loads calls over the lookup fuzz's stores (the caller's reads stubbed: the GPU identity, build and model ids, base tag, patch
    codes, the fit probe), and every fifth answer planned by tune (store -> measured_loads -> tune, the path a start takes). -> the cases."""
    import types
    ns = _measured_loads_fn()
    out = []
    for q in range(n):
        i = r.randrange(len(stores))
        a = {"gid": r.choice(LK_MACHINES), "build": r.choice(LK_BUILDS), "model_id": r.choice(LK_MODELS), "ctx": r.choice(LK_CTX), "kv": r.choice(LK_KVS),
             "plugin": r.random() < 0.5, "mtp": r.random() < 0.4, "ub_asked": r.choice([None, None, "2048", "300", "4096", "", "abc", "0012", "5_12"]),
             "free_source": r.choice([None, "nvidia-smi", "amd-sysfs"]), "draft_ub": r.choice([None, None, 512, 4096]), "fa": r.choice(LK_FA + ["on", "on"]),
             "base": r.choice(["b13565", "b13565", "b13000", ""]), "patches": r.choice(LK_PATCHES), "record_on": r.random() < 0.97, "vram_user": r.random() < 0.03,
             "floor_twin": r.random() < 0.4, "exact": r.random() < 0.05, "fit_probe": r.random() < 0.9}
        if hints[i] and r.random() < 0.8:
            h = r.choice(hints[i])
            kvs = {lr.kv_name(k): k for k in LK_KVS}
            a.update(gid=h["key"][0], build=h["key"][1] if r.random() < 0.5 else r.choice([b for b in LK_BUILDS if b != h["key"][1]]), model_id=h["key"][2], ctx=int(h["key"][3]),
                     kv=kvs[h["key"][5]] if r.random() < 0.8 else r.choice(LK_KVS), plugin=h["engine"] == "plugin", mtp=h["mtp"] if r.random() < 0.7 else True,
                     fa=h["fa"] if r.random() < 0.9 else a["fa"], base=h["base"] or "" if r.random() < 0.9 else a["base"])
        for k in ("gid", "build", "model_id"):
            if r.random() < 0.02:
                a[k] = ""
        fit = r.choice([None, {"raise": True}, {"ret": None}, {"ret": [r.choice([1000.0, 1004.0, 1100.0, 1500.0]), r.choice(["r1", "r2"])]}, {"ret": [1000.0, "r1"]},
                        {"ret": [None, None, "this start's probe budget (10 s) was spent"]}])
        env = r.choice([None, None, "0"])
        calls = []
        def probe_for(ls, model, ctx, kv, fa, device=None, pin=None, budget=None, fit=fit):
            if fit is None:
                return None                            # no llama-fit-params next to this build
            def probe(ub):
                calls.append(ub)
                if "raise" in fit:
                    raise RuntimeError("probe failed")
                return tuple(fit["ret"]) if fit["ret"] is not None else None
            return probe
        sd = os.path.join(d, "lookup", f"s{i}")
        mod = types.ModuleType("load_record")
        mod.__dict__.update(lr.__dict__)
        mod.build_id, mod.model_id = (lambda ls, b=a["build"]: b), (lambda m, x=a["model_id"]: x)
        ns.update(CACHE_DIR=sd, load_record_on=lambda on=a["record_on"]: on, fit_probe_for=probe_for, llama_base_tag=lambda ls, b=a["base"]: b,
                  llama_patch_codes=lambda ls, p=a["patches"]: p)
        machine = types.SimpleNamespace(gpu_identity=lambda g=a["gid"]: g)
        args = types.SimpleNamespace(vram=None, vram_user=a["vram_user"], exact=a["exact"], floor_twin=a["floor_twin"], plan_gpu_ident="")
        old = sys.modules.get("load_record")
        sys.modules["load_record"] = mod
        if env is not None:
            os.environ["MOE_CACHE_OTHER_BUILD_FIT"] = env
        try:
            kv = tuple(a["kv"]) if isinstance(a["kv"], list) else a["kv"]
            m = ns["measured_loads"](args, "llama-server", "model.gguf", a["ctx"], kv, machine, a["plugin"], a["mtp"], ub_asked=a["ub_asked"],
                                     free_source=a["free_source"], draft_ub=a["draft_ub"], fa=a["fa"], fit_probe=a["fit_probe"])
            res = {"ok": lk_enc(m), "keys": list(m)}
        except Exception as e:  # noqa: BLE001  (measured_loads catches everything: a raise here is a harness fault the Rust side must not copy)
            res = {"err": type(e).__name__, "msg": str(e)}
        finally:
            os.environ.pop("MOE_CACHE_OTHER_BUILD_FIT", None)
            if old is None:
                sys.modules.pop("load_record", None)
            else:
                sys.modules["load_record"] = old
        c = {"store": i, "args": gguf_build.enc(a), "fit": gguf_build.enc(fit), "env": env, "out": res, "fit_calls": calls}
        if q % 5 == 0 and "ok" in res and models:
            c["model"] = models[q % len(models)]
            c["tune"] = {"ctx": a["ctx"], "free": 8 << 30, "plugin": a["plugin"], "mtp": a["mtp"]}
            c["tune_out"] = run(lambda: gp.tune(os.path.join(d, c["model"]), reread=False, measured=m, kv_q8=kv, **c["tune"]))
        out.append(c)
    return out

def lookup_coverage(lk, n):
    """The lookup fuzz's floors (about 80 % of the counts the generator gives at seed 20261230 and 10000 cases; local 3.14 emit: 9506 answers, 6701 empty,
    4 error classes, 131 / 2194 / 1620 / 44 / 284 / 29 / 265 / 1617 / 270 / 15 / 141 / 10 / 389 / 424 / 214 / 315 / 118 / 141 in the order below):
    each branch of lookup stays reached. -> the shortfalls."""
    if n < 10000:
        return []
    qs = lk["queries"]
    ok = [q["out"]["ok"] for q in qs if "ok" in q["out"]]
    has = lambda k: sum(1 for o in ok if k in o)
    cf = [o["compute_from"] for o in ok if "compute_from" in o]
    floors = [("answers", len(ok), 7600), ("empty answers", sum(1 for o in ok if not o), 5300), ("error classes", len({q["out"]["err"] for q in qs if "err" in q["out"]}), 4),
              ("non_expert_mib", has("non_expert_mib"), 100), ("compute_mib", has("compute_mib"), 1750), ("context_mib", has("context_mib"), 1300),
              ("buffer_legacy", has("buffer_legacy"), 35), ("buffer_forecast", has("buffer_forecast"), 225), ("buffer_gap", has("buffer_gap"), 23),
              ("buffer_engine", has("buffer_engine"), 210), ("buffer_loads", has("buffer_loads"), 1300), ("compute_from", len(cf), 215),
              ("compute_from neutral", sum(1 for c in cf if c.get("neutral_patches")), 12), ("compute_from fit_text", sum(1 for c in cf if "fit_text" in c), 110),
              ("compute_from fit rule used", sum(1 for c in cf if "fit_text" in c and not c["fit_text"].startswith("fit-figure rule not used")), 8),
              ("compute_from_kv", has("compute_from_kv"), 310), ("gap_mib", has("gap_mib"), 340), ("gap_mib_how", has("gap_mib_how"), 170),
              ("draft_mib", has("draft_mib"), 250), ("draft_shared_compute_mib", has("draft_shared_compute_mib"), 94),
              ("fit probe calls", sum(q["fit_calls"] for q in qs), 110)]
    # measured_loads and the end-to-end tune
    ls = lk["loads"]
    lok = [c["out"]["ok"] for c in ls if "ok" in c["out"]]
    miss = lambda t: sum(1 for o in lok if t in str(o.get("miss", "")) + str(o.get("miss_by_ub", "")) + str(o.get("miss_weights", "")))
    inbuf = lambda t: sum(1 for o in lok if t in json.dumps(o.get("buffers", "")))
    floors += [("measured_loads calls", len(ls), 2000), ("measured_loads raising (must be 0)", -sum(1 for c in ls if "err" in c["out"]), 0),
               ("measured_loads with buffers", sum(1 for o in lok if "buffers" in o), 300), ("measured_loads with drafts", sum(1 for o in lok if "drafts" in o), 35),
               ("measured_loads with a draft's own compute", sum(1 for o in lok if "drafts_shared_compute" in o), 6),
               ("measured_loads with the floor's twin rewrite", inbuf('"twin": true'), 3), ("measured_loads with from_build", inbuf("from_build"), 62),
               ("measured_loads with from_kv", inbuf("from_kv"), 23),
               ("misses: no load yet", miss("no load of this model was recorded on this machine yet"), 420), ("misses: skipped load", miss("was skipped:"), 860),
               ("misses: another build's reason", miss("of the same llama.cpp base tag"), 80), ("misses: another GPU", miss("another GPU or driver"), 200),
               ("misses: micro-batch", miss("micro-batch -ub"), 830), ("misses: MTP of the weights", miss("also loads the MTP layer"), 85),
               ("misses: flash attention", miss("flash attention"), 92), ("misses: could not be read", miss("could not be read"), 58),
               ("misses: record off", miss("the load record is off"), 55), ("misses: --vram", miss("your --vram"), 50),
               ("misses: not identified", miss("could not be identified"), 87),
               ("measured_loads probe calls", sum(len(c["fit_calls"]) for c in ls), 30),
               ("end-to-end tune answers", sum(1 for c in ls if "ok" in (c.get("tune_out") or {})), 270)]
    short = [f"{what}: {got} (floor {need})" for what, got, need in floors if got < need]
    errs = {}
    for q in qs:
        if "err" in q["out"]:
            errs[q["out"]["err"]] = errs.get(q["out"]["err"], 0) + 1
    print("  fuzz: lookup coverage " + "; ".join(f"{what} {got}" for what, got, _ in floors) + f"; errors {dict(sorted(errs.items()))}" + (f"; FAIL: {short}" if short else ""))
    return short


def _launcher_copy(tag):
    """A copy of bin/moe_cache.py of its own (launch_plan_test replaces some probes of the imported one): the oracles that call launcher helpers use one each."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"moe_cache_{tag}_copy", os.path.join(HERE, "bin", "moe_cache.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# the words the net fuzz builds argument lists from (A.2e1a): short and long flags, value and non-value, the two forms of a long flag with its value, words that look
# like flags, underscores (llama.cpp reads --override_tensor as --override-tensor), a trailing newline (Python's `$` matches before it), non-ASCII and empty text
NET_WORDS = ["-c", "--ctx-size", "-ub", "--ubatch-size", "--host", "--port", "--alias", "--api-key", "--jinja", "--no-jinja", "-fa", "--flash-attn", "-ngl", "--n-gpu-layers",
             "--override_tensor", "--override-tensor", "-ot", "--cache_ram", "--lan", "-c=1", "--host=0.0.0.0", "--ctx_size=8192", "--api-key=k=v", "--x", "--x=",
             "--=a", "---a=b", "--9a=b", "--a b=c", "--host\n", "--host=a\nb", "--é=1", "-", "--", "", "8192", "0.0.0.0", "::1", "x=y", "--ctx-size\n=3", "--Host", "--host\n\n", "--host\r\n", "--host=\n"]
NET_NAMES = [("-c", "--ctx-size"), ("-ub", "--ubatch-size"), ("--host",), ("--port",), ("--alias",), ("--api-key",), ("--override-tensor", "-ot"), ("--x",), ("-c",), ("--Host",), ()]
NET_TEXTS = [   # {o} is the old setting prefix, filled in by net_fuzz (a literal one would be renamed by tools/njae_rename.py as printed text)
             "njae: set {o}{x}=1", "  njae: {o}{x} and {o}{y}", "\x1c\x85njae: {o}{x}", "　njae: a{o}{x} _{o}{x} 9{o}{x}",
             "other: {o}{x}", "njae:{o}{x}", "njae {o}{x}", "njae: LLAMA_{o}{x} {o}{x}Z {o}{x}_B", "njae: {o}", "", "njae: é {o}{x}", "\xa0\u2028njae: {o}{x}", "njae: {o}{o}{x} x{o}{o}{x}"]


# addresses for the LAN rules (bin/moe_cache_lan.py): whole ones, then random compositions (hextets, '::', an IPv4 tail, a scope id, brackets, whitespace, case)
NET_ADDRS = ["1111:2222:3333:4444:5555:6666:123.123.123.123", "11111:2222:3333:4444:5555:6666:123.123.123.123", "1:2:3:4:5:6::1.2.3.4", "1:2:3:4:5:6:7:1.2.3.4",
             "ffff:ffff:ffff:ffff:ffff:ffff:255.255.255.255", "::1.2.3.4%x", "127.0.0.1", "::1", "192.168.1.20", "10.0.0.5", "172.16.4.4", "172.32.0.1", "169.254.3.3", "100.101.102.103", "100.128.0.1", "203.0.113.5", "8.8.8.8",
             "0.0.0.0", "::", "fd00::1", "fe80::1", "febf::1", "fec0::1", "2001:4860:4860::8888", "localhost", "LOCALHOST", "", "1.2.3.04", "1.2.3", "1.2.3.4.5", "256.1.1.1",
             "01.2.3.4", "0.0.0.00", "::ffff:127.0.0.1", "::ffff:0.0.0.0", "::ffff:10.0.0.1", "::ffff:8.8.8.8", "::ffff:7f00:1", "fe80::1%eth0", "fe80::1%", "fe80::1%a%b",
             "1.2.3.4%x", "[::1]", "[[::1]]", "::1]", "1.2.3.4/32", "::1/128", "1::2::3", ":1:2:3:4:5:6:7", "1:2:3:4:5:6:7:", "1:2:3:4:5:6:7:8", "1:2:3:4:5:6:7:8:9", "::1:2:3:4:5:6:7",
             "1:2:3:4:5:6:7::", "1:2:3:4:5:6::7", "12345::1", "g::1", "::1.2.3.4", "1:2:3:4:5:6:1.2.3.4", "::1.2.3.4.5", "١٢٣.1.1.1", "１.1.1.1", "0x1.1.1.1", " 10.0.0.5",
             "10.0.0.5\n", "\u300010.0.0.5", "\x1c::1\x1f", "nonsense", "10.0.0.9", "10.0.0.10", "192.168.1.9", "192.168.1.10", "172.16.0.1", "100.64.0.0"]
NET_HEXTETS = ["0", "1", "ffff", "FFFF", "7f00", "0001", "00000", "g", "", "fe80", "fc00", "a"]


def net_addr(rnd):
    """One address text for the LAN rules: a listed one, or a random composition."""
    if rnd.random() < 0.5:
        a = rnd.choice(NET_ADDRS)
    else:
        k = rnd.randrange(1, 10)
        parts = [rnd.choice(NET_HEXTETS) for _ in range(k)]
        if rnd.random() < 0.3:
            parts[rnd.randrange(k)] = ""
        a = ":".join(parts)
        if rnd.random() < 0.25:
            a += ":" + ".".join(str(rnd.choice([0, 1, 10, 127, 192, 255, 256, 7])) for _ in range(rnd.choice([3, 4, 4, 4, 5])))
        if rnd.random() < 0.15:
            a += "%" + rnd.choice(["eth0", "1", "", "a%b"])
    if rnd.random() < 0.15:
        a = "[" + a + "]"
    if rnd.random() < 0.15:
        a = rnd.choice([" ", "\t", "\xa0", "\u2028", "\x1c", "\u3000"]) + a + rnd.choice(["", " ", "\n", "\x1f"])
    if rnd.random() < 0.1:
        a = a.upper()
    return a


def net_fuzz(seed, n):
    """A.2e1a: the launcher's argument helpers (bin/mcinc_net.py split_equals_flags, flag_positions, arg_after; the LLAMA_VALUE_FLAGS table) and say()'s name
    rewrite (bin/njae_env.py message_names; its PATCH_READ table) on n // 10 random argument lists and texts: the oracle of the Rust net module. Its own
    random stream (seed, "net"), so the planner cases stay as they were."""
    import random
    mc = _launcher_copy("net")
    rnd = random.Random(f"{seed}-net")
    flags = sorted(mc.LLAMA_VALUE_FLAGS)
    suffix = list(mc.njae_env.PATCH_READ) + ["DEBUG", "GGUF", "PLAN_RULE", "X", "WARMUPS", "DECODE_STATS_B"]
    out = []
    for _ in range(max(1, n // 10)):
        extra = [rnd.choice(NET_WORDS if rnd.random() < 0.8 else flags) for _ in range(rnd.randrange(0, 9))]
        heads = [x.split("=", 1)[0] for x in extra if x.startswith("-")]
        names = (rnd.choice(heads),) if heads and rnd.random() < 0.5 else rnd.choice(NET_NAMES + [(rnd.choice(flags),)])      # half of them ask for a flag the list holds
        split = mc.split_equals_flags(extra)
        text = rnd.choice(NET_TEXTS).format(o=mc.njae_env.OLD, x=rnd.choice(suffix), y=rnd.choice(suffix))
        out.append({"extra": extra, "names": list(names), "split": split, "pos": sorted(mc.flag_positions(split)), "pos_raw": sorted(mc.flag_positions(extra)),
                    "after": mc.arg_after(split, *names), "after_raw": mc.arg_after(extra, *names), "text": text, "said": mc.njae_env.message_names(text)})
    import moe_cache_lan as lan
    addrs = []
    for _ in range(max(1, n // 5)):
        a = net_addr(rnd)
        book = [net_addr(rnd) for _ in range(rnd.randrange(0, 4))]
        want = rnd.choice([None, "", a, net_addr(rnd)])
        addrs.append({"addr": a, "classify": lan.classify(a), "loopback_host": lan.is_loopback_host(a), "addrs": book, "want": want,
                      "pick": list(lan.pick_address(book, want)), "bind": lan.check_bind(a, book), "bind_public": lan.check_bind(a, book, True)})
    lans = []
    old_host = os.environ.get("LLAMA_ARG_HOST")
    try:
        for _ in range(max(1, n // 10)):
            opt = {"lan": rnd.random() < 0.5, "lan_address": rnd.choice([None, "", net_addr(rnd), "192.168.1.20", "10.0.0.5"]), "allow_public": rnd.random() < 0.3}
            extra = [rnd.choice(["--host", "--host=" + net_addr(rnd), "-c", "8192", "--alias", net_addr(rnd), "--port", "9"]) for _ in range(rnd.randrange(0, 4))]
            if rnd.random() < 0.4:
                extra += ["--host", net_addr(rnd)]
            host_env = rnd.choice([None, None, "", " ", net_addr(rnd), "0.0.0.0"])
            book = rnd.choice(["", "192.168.1.20", "192.168.1.20,203.0.113.5", " 10.0.0.5 ,, 172.16.4.4", "203.0.113.5", ",".join(net_addr(rnd) for _ in range(3))])
            os.environ["MOE_CACHE_LAN_ADDRS"] = book              # the launcher's own test hook (local_addresses reads it first)
            if host_env is None:
                os.environ.pop("LLAMA_ARG_HOST", None)
            else:
                os.environ["LLAMA_ARG_HOST"] = host_env
            ex = list(extra)
            a = type("A", (), opt)()
            try:
                got = {"ok": mc.lan_stage(a, ex), "extra": ex}
            except SystemExit as e:
                got = {"exit": str(e.code), "extra": ex}
            lans.append({"opt": opt, "extra": extra, "host_env": host_env, "lan_addrs": book, "out": got})
    finally:
        os.environ.pop("MOE_CACHE_LAN_ADDRS", None)
        if old_host is None:
            os.environ.pop("LLAMA_ARG_HOST", None)
        else:
            os.environ["LLAMA_ARG_HOST"] = old_host
    keys = []      # A.2e1b2: api_key_stage (bin/mcinc_loads.py) with the key store stubbed: the stored key, the key made on a real start, KEY_FILE
    key_words = ["--api-key", "--api-key=", "--api-key=k1", "--api-key=", "k2", "--", "--host", "-c", "8192", "--cors-origins", "http://x", "--api-keyx", "--port"]
    old_env = {v: os.environ.get(v) for v in ("LLAMA_ARG_HOST", "LLAMA_ARG_CORS_ORIGINS")}
    real_stored, real_file = mc.stored_key, mc.KEY_FILE
    try:
        mc.KEY_FILE = "/k/api.key"
        for _ in range(max(1, n // 10)):
            store = {"k": rnd.choice(["", "", "stored-key-0"])}

            def fake_stored(create=False, store=store):
                if create and not store["k"]:
                    store["k"] = "made-key-1"
                return store["k"]
            mc.stored_key = fake_stored
            opt = {"api_key": rnd.choice([None, None, "", "cli-key"]), "agent": rnd.random() < 0.3, "project": rnd.random() < 0.2, "lan": rnd.random() < 0.3,
                   "port": rnd.choice([8080, 9, 65535])}
            extra = [rnd.choice(key_words + [net_addr(rnd)]) for _ in range(rnd.randrange(0, 6))]
            host_env = rnd.choice([None, None, "", " 10.0.0.5 ", "127.0.0.1", net_addr(rnd)])
            cors_env = rnd.random() < 0.2
            dry = rnd.random() < 0.5
            lan_addr = rnd.choice(["192.168.1.20", "10.0.0.5"]) if opt["lan"] else None
            for v, val in (("LLAMA_ARG_HOST", host_env), ("LLAMA_ARG_CORS_ORIGINS", "localhost" if cors_env else None)):
                if val is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = val
            stored0 = store["k"]
            ex = list(extra)
            said = []
            mc._TL.notes, mc._TL.quiet = [said], 1
            try:
                k, env = mc.api_key_stage(type("A", (), opt)(), ex, lan_addr, dry=dry)
            finally:
                mc._TL.notes, mc._TL.quiet = (), 0
            keys.append({"opt": opt, "extra": extra, "host_env": host_env, "cors_env": cors_env, "dry": dry, "lan_addr": lan_addr, "stored": stored0,
                         "out": {"api_key": k, "key_env": [list(e) for e in env], "extra": ex, "made": store["k"] != stored0, "said": [list(x) for x in said]}})
    finally:
        mc.stored_key, mc.KEY_FILE = real_stored, real_file
        for v, val in old_env.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val
    return {"tables": {"llama_value_flags": flags, "patch_read": list(mc.njae_env.PATCH_READ)}, "cases": out, "addrs": addrs, "lan": lans, "keys": keys}


def net_coverage(net, n):
    """The net fuzz's floors (about 80 % of what seed 20261230 with 10000 cases gives): each branch of the helpers stays reached. -> the shortfalls."""
    if n < 10000:
        return []
    cs = net["cases"]
    floors = [("cases", len(cs), 1000), ("split changed the list", sum(c["split"] != c["extra"] for c in cs), 320),              # local 3.14 emit: 407
              ("a value flag hid a flag", sum(len(c["pos"]) < len(c["split"]) for c in cs), 580), ("arg_after answered", sum(c["after"] is not None for c in cs), 235),   # 723, 296
              ("arg_after split vs raw differ", sum(c["after"] != c["after_raw"] for c in cs), 45), ("text rewritten", sum(c["said"] != c["text"] for c in cs), 335)]    # 59, 419
    ad, ln = net["addrs"], net["lan"]
    for kind, need in (("loopback", 60), ("private", 240), ("public", 230), ("any", 35), ("bad", 1030)):      # local 3.14 emit: 78, 302, 288, 45, 1287
        floors.append((f"addresses classed {kind}", sum(c["classify"] == kind for c in ad), need))
    floors += [("picks answered", sum(c["pick"][0] is not None for c in ad), 150), ("binds refused", sum(c["bind"] is not None for c in ad), 1200),    # 185, 1511
               ("--lan plans", sum("ok" in c["out"] for c in ln), 280), ("--lan refusals", sum("exit" in c["out"] for c in ln), 520)]                  # 350, 650
    ks = net["keys"]
    floors += [("api keys set", sum(bool(c["out"]["api_key"]) for c in ks), 680), ("api keys made", sum(c["out"]["made"] for c in ks), 130),
               ("dry-run stand-in keys", sum(c["out"]["api_key"] == "(made at start)" for c in ks), 120), ("keys taken from the words", sum(c["out"]["extra"] != c["extra"] for c in ks), 360),
               ("CORS line added", sum(any(e[0] == "LLAMA_ARG_CORS_ORIGINS" for e in c["out"]["key_env"]) for c in ks), 540)]      # 859, 163, 150, 456, 673
    print("  fuzz: net coverage " + "; ".join(f"{what} {got}" for what, got, _ in floors))
    return [f"net {what}: {got} (floor {need})" for what, got, need in floors if got < need]


# Fake amdgpu sysfs cards for the machine fuzz: (vendor, mem_info_vram_total, mem_info_vram_used or None for a missing file)
FUZZ_CARDS = [("0x1002", 16 << 30, 1 << 30), ("0x1002", 512 << 20, 0), ("0x10de", 24 << 30, 0), ("0x1002", 8 << 30, (15 << 29)), ("0x1002", 3 << 30, None),
              ("0x1002", 16 << 30, 4 << 30)]


def fuzz_machine(d, m):
    """plan.py's machine readers stubbed with the case's machine m (nvidia-smi rows or its command line, amdgpu sysfs cards under d, free RAM), as a
    context: -> (enter, leave, the readers' answers as the Rust Machine takes them: smi_free bytes or None, amd_free bytes or None, mem_avail bytes)."""
    import builtins, glob as glob_, types
    mib = m["smi_mib"]
    rows = {"rows": [{"free": mib}], "rows_none": [{"free": None}]}.get(m["smi"])      # the cli forms and none: no shared rows, the command answers
    cards = [os.path.join(d, "sysfs", f"card{k}", "device") for k in m["cards"]]
    best = None
    for k in m["cards"]:
        v, tot, used = FUZZ_CARDS[k]
        if v == "0x1002" and used is not None and tot >= 2**30 and (best is None or tot > best[0]):
            best = (tot, tot - used)
    # nvidia-smi: two GPUs give the first one's figure; text that is not a number, or no output, gives None (plan.py's smi() catches the error)
    mode = m.get("mem", "ok")
    mem_ok = mode != "no_line"                       # Windows: GlobalMemoryStatusEx answers mem_kib unless no_line
    k = m["mem_kib"]
    # old_kernel's lines from mem_kib (no draw of its own): Shmem past Buffers + Cached on odd mem_kib (the estimate stops at MemFree), under it on even
    free, buf, cached, shmem = k // 4, k // 16, k // 2, (k * 7 // 10 if k % 2 else k // 8)
    linux = {"ok": k * 1024, "no_line": 1024, "old_kernel": max(free, free + buf + cached - shmem) * 1024}[mode]   # plan.py: MemAvailable; else MemFree + Buffers + Cached - Shmem, never under MemFree
    want = {"smi_free": float(mib) * 2**20 if m["smi"] in ("rows", "cli", "cli_two") else None, "amd_free": best[1] if best else None,
            "mem_avail": (k * 1024 if mem_ok else 8 * 2**30) if os.name == "nt" else linux, "mem_line": mode}   # Windows: a failed query assumes 8 GiB
    meminfo = {"ok": f"MemTotal:       99999999 kB\nMemAvailable:   {k} kB\n", "no_line": "MemTotal:       99999999 kB\nMemFree:        1 kB\n",
               "old_kernel": f"MemTotal:       99999999 kB\nMemFree:   {free} kB\nBuffers:   {buf} kB\nCached:   {cached} kB\nShmem:   {shmem} kB\n"}[mode]

    def check_output(cmd, **kw):
        out = {"cli": f"{mib}\n", "cli_two": f"{mib}\n77\n", "cli_garbage": "[N/A]\n", "cli_empty": ""}.get(m["smi"])
        if out is not None:
            return out.encode()
        raise FileNotFoundError(2, "No such file or directory", cmd[0])

    class Glob:
        def __getattr__(self, k):
            return getattr(glob_, k)

        def glob(self, pat, **kw):
            return list(cards) if pat.startswith("/sys/class/drm/") else glob_.glob(pat, **kw)

    def fake_open(f, *a, **kw):
        return io.StringIO(meminfo) if f == "/proc/meminfo" else builtins.open(f, *a, **kw)

    class Kernel32:                                   # Windows: GlobalMemoryStatusEx fills ullAvailPhys
        @staticmethod
        def GlobalMemoryStatusEx(ref):
            ref._obj.ullAvailPhys = m["mem_kib"] * 1024
            return 1 if mem_ok else 0
    saved = {}

    def enter(pl):
        saved.update(rows=gguf_plan.smi_rows, sub=pl.subprocess, glob=pl.glob)
        gguf_plan.smi_rows = lambda: rows
        pl.subprocess = types.SimpleNamespace(check_output=check_output, DEVNULL=-3)
        pl.glob = Glob()
        pl.open = fake_open
        if os.name == "nt":
            import ctypes
            saved["k32"] = ctypes.windll.kernel32
            ctypes.windll.kernel32 = Kernel32()

    def leave(pl):
        gguf_plan.smi_rows, pl.subprocess, pl.glob = saved["rows"], saved["sub"], saved["glob"]
        del pl.open
        if "k32" in saved:
            import ctypes
            ctypes.windll.kernel32 = saved["k32"]
    return enter, leave, want


def _fuzz_tables(gp, p, b, run):
    """The table, block and layout helpers of tune() on one case's arguments b (see _fuzz_inputs): {name: run(...)}. loaded_layout as a summary."""
    shape = {"model": None, "qwen35b": gp.QWEN35B_SHAPE, "qwen4": gp.QWEN4_35B_SHAPE, "near": ("qwen35moe", 40, 2048, 256, 9)}[b["shape"]]
    sh = lambda: gp.model_shape(p) if shape is None else shape
    ctx, ub = b["ctx"], b["ub"]

    def env(key, val, fn):
        old = os.environ.pop(key, None)
        if val is not None:
            os.environ[key] = val
        try:
            return fn()
        finally:
            os.environ.pop(key, None)
            if old is not None:
                os.environ[key] = old

    def loaded():
        lay = gp.loaded_layout(gp.model_layout(p), b["mtp"], b["head_loaded"])
        by = lay.get("expert_bytes_by_layer") or {}
        return {"n_layers": lay["n_layers"], "mtp_blocks": lay.get("mtp_blocks", 0), "by_layer": {str(k): v for k, v in by.items()}}      # the whole map
    return {"compute_buffer_mib": run(lambda: gp.compute_buffer_mib(ctx, ub)), "compute_buffer_guess_mib": run(lambda: gp.compute_buffer_guess_mib(ctx, ub)),
            "table_raise_mib": run(lambda: gp.table_raise_mib(ctx, ub, p)), "arch_table_factor": run(lambda: gp.arch_table_factor(p)),
            "shape_compute_mib": run(lambda: gp.shape_compute_mib(sh(), ctx, ub)), "scaled_compute_mib": run(lambda: gp.scaled_compute_mib(b["mbuf"], ub)),
            "qwen35b_dims_ok": run(lambda: gp.qwen35b_dims_ok(p)), "block_weight_share": run(lambda: gp.block_weight_share(ctx)),
            "long_prompt_block_bytes": run(lambda: gp.long_prompt_block_bytes(gp.model_layout(p), ub, ctx or None, b["uncounted"])),
            "room_bytes": run(lambda: gp.room_bytes(b["free"], b["compute_mib"], b["reserve_gb"], b["block"])),
            "gpu_layers_that_fit": run(lambda: gp.gpu_layers_that_fit(gp.model_layout(p), b["room"])),
            "gpu_fixed_weights_bytes": run(lambda: gp.gpu_fixed_weights_bytes(gp.model_layout(p), b["skip"])),
            "skip_mtp_head": run(lambda: gp.skip_mtp_head(gp.model_layout(p), b["mtp"], b["head_loaded"])), "loaded_layout": run(loaded),
            "smi_gap_gib": run(lambda: gp.smi_gap_gib(b["free_source"])),
            "floor_block_pays_share": run(lambda: env("MOE_CACHE_FLOOR_BLOCK_SHARE", b["env_share"], gp.floor_block_pays_share)),
            "room_gap_first_start_mib": run(lambda: env("MOE_CACHE_ROOM_GAP_MIB", b["env_gap"], gp.room_gap_first_start_mib)),
            "sum_floats": run(lambda: sum(b["floats"]))}      # Python's own sum() (compensated since 3.12), the one kv_bytes' sums use


def fuzz_tables(gp):
    """gguf_plan's measured tables and constants as JSON (dict keys as [key, value] pairs): the Rust side's copies are checked against them."""
    pairs = lambda d: [[k, pairs(v) if isinstance(v, dict) else v] for k, v in sorted(d.items())]
    return gguf_build.enc({"compute_mib": pairs(gp._COMPUTE_MIB), "compute_mib_not_picked": pairs(gp._COMPUTE_MIB_NOT_PICKED), "table_raise_mib": pairs(gp._TABLE_RAISE_MIB),
                           "arch_table_factor": pairs(gp._ARCH_TABLE_FACTOR), "shape_compute_2048": [[list(k), [list(x) for x in v]] for k, v in gp._SHAPE_COMPUTE_2048.items()],
                           "scalable_shapes": [list(s) for s in gp.SCALABLE_SHAPES], "qwen35b_dims": pairs(gp.QWEN35B_DIMS),
                           "numbers": {k: getattr(gp, k) for k in ("_SHAPE_FLOOR_MIB", "SCALE_MARGIN", "SCALE_DOWN_MARGIN", "SMI_GAP_GIB", "SMI_FREE_GAP_GIB", "FLOOR_BLOCK_PAYS_SHARE",
                                                                    "ROOM_GAP_FIRST_START_MIB", "BLOCK_FULL_CTX", "BLOCK_MIN_WEIGHT_SHARE",
                                                                    "SMALL_OUTPUTS_BUILD", "STOCK_ROW_MIN_FREE", "PLAN_RULE_DEFAULT_ON", "BLOCK_HEADROOM_MIN_MIB")},
                           "floor_block_wins": list(gp.FLOOR_BLOCK_WINS), "prompt_gain": pairs(gp._PROMPT_GAIN), "compute_table_label": gp.COMPUTE_TABLE_LABEL})


def fuzz_check(out_dir, seed, n):
    """n random planner cases on random MoE headers (gguf_build.fuzz_model), the oracle for the Rust planner port. Written to
    out_dir/fuzz: the headers (sparse), oracle.json (each header through the reader, as --emit-gguf's fixtures) and cases.json (tune() and plan_info() answers,
    floats as IEEE bits). Same seed, same files and answers. -> number of problems with the run itself (a crash of the harness, not a planner error)."""
    import importlib.util, random, time
    d = os.path.join(out_dir, "fuzz")
    os.makedirs(d, exist_ok=True)
    rnd = random.Random(seed)
    t0 = time.time()
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith(("NJAE_", "MOE_CACHE_", "MOE_PLAN_", "LLAMA_")) or k in ("HOME", "XDG_CACHE_HOME", "USERPROFILE", "LOCALAPPDATA")}
    home = os.path.join(d, "home")                    # the planner's paths under the user's home (profile and cache files) land here and are masked: no real home in the oracle
    os.makedirs(home, exist_ok=True)
    os.environ.update({"MOE_CACHE_GGUF_CACHE": "0", "MOE_PLAN_MINI": "1", "HOME": home, "XDG_CACHE_HOME": os.path.join(home, ".cache"), "USERPROFILE": home,
                       "LOCALAPPDATA": os.path.join(home, "AppData", "Local")})        # MOE_PLAN_MINI: plan.py's built-in reader, never the optional gguf package
    try:
        spec = importlib.util.spec_from_file_location("gguf_plan_fuzz", os.path.join(HERE, "planner", "gguf_plan.py"))
        gp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gp)
        spec = importlib.util.spec_from_file_location("plan_fuzz", os.path.join(HERE, "planner", "plan.py"))
        pl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pl)
        for k, (vendor, tot, used) in enumerate(FUZZ_CARDS):
            c = os.path.join(d, "sysfs", f"card{k}", "device")
            os.makedirs(c, exist_ok=True)
            for f, v in (("vendor", vendor), ("mem_info_vram_total", tot), ("mem_info_vram_used", used)):
                if v is not None:
                    with open(os.path.join(c, f), "w", encoding="utf-8") as fh:
                        fh.write(f"{v}\n")
        models, fixtures = [], []
        for i in range(max(1, n // 100)):
            names = gguf_build.fuzz_model(rnd, d, i)
            models.append(names[0])
            for name in names:
                fixtures.append({"file": name, "exists": True, "size": os.path.getsize(os.path.join(d, name)), **gguf_build.oracle(gp, d, name, pl)})
        # LAUNCHER-1984 F2: split-model names (a sibling quant, another index width, an index past or at zero, a missing part, a count that is not real, Arabic-Indic digits): the
        # reader oracle records shards() for each, so Python and Rust are compared on the rule itself (small files: the readers refuse them and say so, both sides)
        shard_names = ("shardcase-00001-of-00002.gguf", "shardcase-00002-of-00002.gguf", "shardcase-Q4-00001-of-00002.gguf", "shardcase-Q4-00002-of-00002.gguf",
                     "shardcase-0001-of-00002.gguf", "shardcase-00003-of-00002.gguf", "shardcase-00000-of-00002.gguf", "shardmiss-00002-of-00003.gguf",
                     "shardhuge-00001-of-99999.gguf", "shardhuge-00001-of-99999999999999999999999999999999999999999.gguf",
                     "shardu-\u0660\u0660\u0660\u0660\u0661-of-00002.gguf", "shardu-00001-of-00002.gguf", "shardu-00002-of-00002.gguf")
        for name in shard_names:             # every file first: a fixture's shards() lists its siblings
            with open(os.path.join(d, name), "wb") as fh:
                fh.write(b"GGUF")
        for name in shard_names:
            fixtures.append({"file": name, "exists": True, "size": 4, **gguf_build.oracle(gp, d, name, pl)})
        mask = lambda s: s.replace(json.dumps(d)[1:-1], "<DIR>").replace(d, "<DIR>")         # the JSON-escaped folder (Windows backslashes doubled) and the plain one
        cases = []
        for k in range(n):
            name = rnd.choice(models)
            p = os.path.join(d, name)
            try:                              # only the range of floor_ncmoe: a header the reader refuses (an odd one) still makes cases
                n_main = len([1 for x, _ in gp._read_tensors(p) if x.endswith("ffn_gate_inp.weight")]) or 1
            except (ValueError, OSError, struct.error):
                n_main = 1
            ti, pi, ki, bi = _fuzz_inputs(rnd, n_main)
            def run(fn):
                try:
                    return {"ok": gguf_build.enc(json.loads(mask(json.dumps(fn(), default=repr))))}      # the model path masked as <DIR>, as the reader oracle
                except Exception as e:  # noqa: BLE001  (the class and the text are what the Rust side must copy)
                    return {"err": type(e).__name__, "msg": mask(str(e))}
            mach = pi.pop("machine", None)
            def plan_out():
                if mach is None:
                    return run(lambda: pl.plan_info(p, **pi))
                enter, leave, want = fuzz_machine(d, mach)
                enter(pl)
                try:
                    return run(lambda: pl.plan_info(p, **pi))
                finally:
                    leave(pl)
            pinfo = gguf_build.enc(pi)
            if mach is not None:
                pinfo["machine"] = gguf_build.enc(fuzz_machine(d, mach)[2])
            tenv = ti.pop("env", {})
            def tune_out():
                os.environ.update({k: v for k, v in tenv.items() if v is not None})
                try:
                    return run(lambda: gp.tune(p, reread=False, **ti))
                finally:
                    for k in tenv:
                        os.environ.pop(k, None)
            cases.append({"model": name, "tune": gguf_build.enc(ti), "tune_env": tenv, "tune_out": tune_out(),     # reread=False: free=None never reads this machine's GPU
                          "plan_info": pinfo, "plan_info_out": plan_out(),
                          "tbl": gguf_build.enc(bi), "tbl_out": _fuzz_tables(gp, p, bi, run),
                          "kv": gguf_build.enc(ki), "kv_out": {"kv_bytes": run(lambda: gp.kv_bytes(p, **ki)),
                                                               "kv_or_flat": run(lambda: gp._kv_or_flat(p, ki["ctx"], ki["kv_q8"]))}})
        lk = lookup_fuzz(d, seed, n, gp, models, run)          # inside the cleaned environment: MOE_CACHE_OTHER_BUILD_FIT is set per query only
        net = net_fuzz(seed, n)                                # A.2e1a: inside the cleaned environment too
    finally:
        for k in ("MOE_CACHE_GGUF_CACHE", "MOE_PLAN_MINI", "HOME", "XDG_CACHE_HOME", "USERPROFILE", "LOCALAPPDATA"):
            os.environ.pop(k, None)
        os.environ.update(saved)
    secs = time.time() - t0
    with open(os.path.join(d, "oracle.json"), "w", encoding="utf-8") as f:
        json.dump({"reader": "planner/gguf_plan.py", "python": sys.version.split()[0], "fixtures": fixtures}, f, indent=0, ensure_ascii=True)
    with open(os.path.join(d, "cases.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "n": n, "os": os.name, "models": len(models), "planner": "planner/gguf_plan.py tune, planner/plan.py plan_info", "tables": fuzz_tables(gp), "cases": cases, "lookup": lk, "net": net},
                  f, indent=0, ensure_ascii=True)
    ok = sum("ok" in c["tune_out"] for c in cases)
    errs = sorted({c["tune_out"]["err"] for c in cases if "err" in c["tune_out"]} | {c["plan_info_out"]["err"] for c in cases if "err" in c["plan_info_out"]})
    print(f"  fuzz: seed {seed}, {n} cases on {len(models)} random headers ({len(fixtures)} files) in {secs:.1f} s; tune answered {ok}, errors seen {errs}; written to {d}")
    sha, want = fuzz_sha(d), FUZZ_SHA.get((seed, n, os.name))
    print(f"  fuzz: oracle sha256 {sha} (both files, the Python version left out, path separators as /); recorded {want or 'none for this seed and size'}")
    if want and sha != want and sys.version_info[:2] == (3, 15):     # the recorded hash is the shipped interpreter's; other Pythons are compared by --compare-fuzz
        print("  fuzz: FAIL: the oracle differs from the recorded one: another OS or Python answers otherwise, or the generator changed (then record the new hash)")
        return 1
    short = fuzz_coverage(cases, models, n, seed) + lookup_coverage(lk, n) + net_coverage(net, n)
    return 0 if len(cases) == n and ok > n // 2 and not short else 1


def fuzz_coverage(cases, models, n, seed=None):
    """The fuzz's own floor, so a generator change cannot make the comparison trivial: -> the shortfalls (printed). Each count floor is about 80 % of what the CI
    run gives (seed 20261230, 10000 cases, 100 headers): it holds there and fails when a branch stops being reached. A smaller run is not held to it."""
    if n < 10000:
        return []
    def err(o):
        return o.get("err") if isinstance(o, dict) else None
    kv = [c["kv_out"]["kv_bytes"] for c in cases]
    big = {m for m in models if int(m[4:7]) % 50 == 7}       # gguf_build.fuzz_model: header i % 50 == 7 claims 513 or 600 blocks (fuzz007, fuzz057)
    tbl = [v for c in cases for v in c["tbl_out"].values()]
    tok = [c["tune_out"]["ok"] for c in cases if "ok" in c["tune_out"]]
    floors = [("plan_info error classes", len({err(c["plan_info_out"]) for c in cases} - {None}), 2),                 # CI: PlanError, ValueError
              ("tune error classes", len({err(c["tune_out"]) for c in cases} - {None}), 1),                           # CI: ValueError (the reader's alignment refusal)
              ("table helper error classes", len({err(v) for v in tbl} - {None}), 2),                                 # CI: ValueError, ZeroDivisionError
              ("kv_bytes cases with a size", sum(1 for o in kv if o.get("ok") is not None), n * 50 // 100),          # CI: 6335
              ("kv_bytes cases with None", sum(1 for o in kv if "ok" in o and o["ok"] is None), n * 25 // 100),    # CI: 3241
              ("headers past 512 blocks with kv_bytes None", len({c["model"] for c, o in zip(cases, kv) if "ok" in o and o["ok"] is None and c["model"] in big}), 2),
              ("headers with the measured Qwen3.6-35B-A3B dims", len({c["model"] for c in cases if c["tbl_out"].get("qwen35b_dims_ok") == {"ok": True}}), 5),
              ("plan_info cases on a stubbed machine", sum(1 for c in cases if c["plan_info"].get("machine")), n * 19 // 100),  # CI: 2486
              ("plan_info cases on an old kernel's meminfo", sum(1 for c in cases if (c["plan_info"].get("machine") or {}).get("mem_line") == "old_kernel"), n * 5 // 100),  # expected ~620
              # the thin tune branches the wider inputs reach (local 3.14 emit = CI's posix oracle: 4 / 37 / 24 / 7)
              ("tune cases on the stock engine's shape row", sum(1 for t in tok if any("on the stock engine" in r["why"] for r in t["inputs"])), 3),
              ("tune cases with the room gap from the environment", sum(1 for t in tok if any(r["setting"] == "gpu_overhead_mib" and r["source"] == "user" for r in t["inputs"])), 25),
              ("tune cases under the no-layer-loss rule", sum(1 for t in tok if any("no-layer-loss rule" in x for x in t["why"])), 16),
              ("tune cases on the floor's forecast block", sum(1 for t in tok if any("errs high in our records" in x for x in t["why"])), 5),
              ("tune cases where the floor gives GPU expert layers back to the block", sum(1 for t in tok if any("fewer than plain llama.cpp's own plan" in x for x in t["why"])), 25),
              ("tune cases where the floor still turns the block off", sum(1 for t in tok if t.get("floor_block_off")), 18),
              # LAUNCHER-2050: the floor gives GPU expert layers back to the block (local 3.14 emit: 31 of 1331 floor answers), and the block still goes off (23)
              ("tune cases where the floor gives layers back to the block", sum(1 for t in tok if (t.get("floor_give_back") or 0) > 0), 25),
              ("tune cases where the floor still turns the block off", sum(1 for t in tok if t.get("floor_block_off")), 18),
              # the record lookup's own words (local 3.14 emit: 33 / 39 / 22 / 4 / 8 / 19 / 39 / 196 / 164 / 9 / 19 / 22 / 164)
              *((f"tune cases whose rows say {txt!r}", sum(1 for t in tok if any(txt in r["why"] for r in t["inputs"])), need) for txt, need in (
                  ("measured with KV type", 20), ("measured on build", 25), ("(none: the two builds differ only by patch", 14), ("; compute buffer only, the load itself", 2),
                  ("forecast: the plugin", 5), ("forecast: plain llama-server", 12), ("times the ratio measured", 25), ("the largest of the last", 130),
                  ("learned at ready time", 100), ("kept out of the GPU expert cache", 5), ("(KV and h_nextn", 12),
                  ("the floor's comparison plan: no margin, so the floor errs strict)", 14))),
              ("tune cases with a record_miss", sum(1 for t in tok if "record_miss" in t), 100),
              ("headers", len(models), 100)]
    short = [f"{what}: {got} (floor {need})" for what, got, need in floors if got < need]
    # LAUNCHER-2043: the KV sizes answer 'not modelled' for every header they cannot size, never an error (a size stored as text or a list raised TypeError)
    raised = sum(1 for o in kv if "err" in o)
    if raised:
        short.append(f"kv_bytes cases that raise: {raised} (must be 0)")
    print("  fuzz: coverage " + "; ".join(f"{what} {got}" for what, got, _ in floors) + f"; kv_bytes cases that raise {raised}" + (f"; FAIL: {short}" if short else ""))
    # the exact answer and error counts of tune (a pin beside the floors: a change in how many cases answer or raise, and of which class, shows here)
    counts = {"answered": sum("ok" in c["tune_out"] for c in cases)}
    for c in cases:
        if "err" in c["tune_out"]:
            counts[c["tune_out"]["err"]] = counts.get(c["tune_out"]["err"], 0) + 1
    want = FUZZ_TUNE_COUNTS.get((seed, n))
    print(f"  fuzz: tune counts {dict(sorted(counts.items()))}" + (f"; FAIL: the pinned counts are {want}" if want is not None and counts != want else ""))
    if want is not None and counts != want:
        short.append(f"tune counts {counts} (pinned {want})")
    return short


# tune's exact answer and error counts on the CI fuzz (the same on both OS: tune is given its free figure, so no memory query differs)
FUZZ_TUNE_COUNTS = {(20261230, 10000): {"answered": 9474, "ValueError": 526}}     # the ValueErrors: the GGUF reader's alignment refusal (0 or not a power of two)


# The CI fuzz's oracle hash (fuzz_sha) under Python 3.15, one per OS: a pin, so a planner answer that changes fails the emit (a generator or planner
# change records the new value, printed by the emit; Python 3.14 gave the Linux hash). Each value is that OS's own CI emit, so it pins Windows against
# its own earlier answers, not against Linux: Windows answers differently by design (a failed memory query assumes 8 GiB, Linux's no-MemAvailable estimate is 1 kB there; backslashes in its texts).
# Windows against Linux is --compare-fuzz on the rust-windows job's cases.json (artifact rust-fuzz-cases), which sets those two differences apart.
FUZZ_SHA = {(20261230, 10000, "posix"): "1c3aa3316d0177db33a53a5b415fe5fa58b01707d33ba2946250cd6f08ed8788",   # posix 1c3aa331: the quick-rust emit of quick run 53177525000 (tip eed6e13d)
            (20261230, 10000, "nt"): "ee8dea650a24c37bf4543284fa840111f71a0b17589e5f8dfadb299524e54091"}      # nt ee8dea65: the rust-windows emit of windows run 53177524200 (tip eed6e13d); both moved with the floor giving GPU expert layers back to the block (were 65ba870e / fc92c970)


def fuzz_sha(d):
    """sha256 of the fuzz's oracle.json and cases.json with the interpreter version and the net cases dropped and the path separators of the masked folder's paths
    written as / (only inside a "<DIR>..." path: a backslash anywhere else, as in a message, still counts)."""
    import hashlib
    h = hashlib.sha256()
    for f in ("oracle.json", "cases.json"):
        with open(os.path.join(d, f), encoding="utf-8") as fh:
            o = json.load(fh)
        o.pop("python", None)
        o.pop("net", None)        # A.2e1a: the net helpers' cases are compared with Rust in the same run and not pinned (they follow LLAMA_VALUE_FLAGS, which moves with the llama.cpp pin)
        h.update(_dir_slashes(json.dumps(o, sort_keys=True)).encode())
    return h.hexdigest()


def _dir_slashes(js):
    """In a JSON text: the path separators of every "<DIR>..." path written as / (a backslash anywhere else stays)."""
    return re.sub(r'<DIR>(?:\\\\|[^"\\])*', lambda m: m.group(0).replace("\\\\", "/"), js)


PLAN_RAM_KEYS = ("ram_available_GiB", "cache_GiB", "cache_holds_all_cpu_experts")     # the plan_info keys made from free RAM (plan.py _compute)


def _mem_masked(c):
    """A fuzz case with its machine's free-RAM figure and the plan keys made from it set to None (compare_fuzz across OSes)."""
    out = c.get("plan_info_out")
    if isinstance(out, dict) and isinstance(out.get("ok"), dict):
        out = {**out, "ok": {k: (None if k in PLAN_RAM_KEYS else v) for k, v in out["ok"].items()}}
    return {**c, "plan_info": {**c["plan_info"], "machine": {**c["plan_info"]["machine"], "mem_avail": None}}, "plan_info_out": out}


def compare_fuzz(a, b):
    """Two fuzz oracles (cases.json of --emit-fuzz with the same seed and N, made by different Pythons): every case whose answers differ, by output.
    -> the number of cases that differ in an answer, an error class, or the figures of an error text (main() fails the run on any). A difference only
    in an error's words (the same class and the same numbers in it, as 3.8's int() TypeError wording) is listed, every case, and not counted."""
    ca, cb = (json.load(open(os.path.join(x, "fuzz", "cases.json"), encoding="utf-8")) for x in (a, b))
    if (ca["seed"], ca["n"]) != (cb["seed"], cb["n"]):
        print(f"  fuzz compare: different runs (seed/n {ca['seed']}/{ca['n']} against {cb['seed']}/{cb['n']})")
        return len(ca["cases"]) or 1
    def texts_out(o):                                 # the same answer with every error text reduced to the numbers in it: the class and the figures stay
        if isinstance(o, dict):
            return {k: (re.findall(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", v) if k == "msg" and "err" in o and isinstance(v, str) else texts_out(v)) for k, v in o.items()}
        return [texts_out(v) for v in o] if isinstance(o, list) else o
    cross = ca.get("os") != cb.get("os")             # Windows against Linux: the <DIR> separators and the failed memory query are by design
    if cross:
        ca, cb = ({**c, "cases": json.loads(_dir_slashes(json.dumps(c["cases"])))} for c in (ca, cb))
    diff, text, own, osd = {}, {}, [], []
    for i, (x, y) in enumerate(zip(ca["cases"], cb["cases"])):
        ms = [((c.get("plan_info") or {}).get("machine") or {}) for c in (x, y)]
        if cross and ms[0].get("mem_line") in ("no_line", "old_kernel") and ms[0].get("mem_avail") != ms[1].get("mem_avail"):
            osd.append(i)        # fuzz_machine mem no_line / old_kernel: Linux reads /proc/meminfo's older lines, Windows its own query (8 GiB when it fails):
            x, y = (_mem_masked(c) for c in (x, y))   # only the free-RAM figure and the three plan keys made from it are set apart; every other answer counts
        for k in sorted(set(x) | set(y)):
            xv, yv = x.get(k), y.get(k)
            if k == "tbl_out" and isinstance(xv, dict) and isinstance(yv, dict) and xv.get("sum_floats") != yv.get("sum_floats"):
                own.append(i)                         # Python's own sum(): compensated from 3.12 on, a plain sum before (by design, not the planner)
                xv, yv = {**xv, "sum_floats": None}, {**yv, "sum_floats": None}
            if xv != yv:
                (diff if texts_out(xv) != texts_out(yv) else text).setdefault(k, []).append(i)
    n = len({i for v in diff.values() for i in v})
    nt = len({i for v in text.values() for i in v} - {i for v in diff.values() for i in v})
    print(f"  fuzz compare {a} against {b}: {n} of {len(ca['cases'])} cases differ in an answer, an error class or an error's figures"
          + "".join(f"; {k}: cases {v}" for k, v in diff.items()))
    print(f"  fuzz compare: {nt} more cases differ only in an error's words (listed, not counted)" + "".join(f"; {k}: {len(v)} cases {v}" for k, v in text.items()))
    if cross:
        print(f"  fuzz compare: oracles of two OSes ({ca.get('os')} against {cb.get('os')}): <DIR> separators as /; {len(osd)} cases on a machine with no"
              f" memory line or with an old kernel's lines differ by design in the free-RAM figure and its three plan keys (listed, not counted; every other answer counted): {osd}")
    print(f"  fuzz compare: {len(own)} cases differ in sum() of floats itself (Python's own sum, compensated only from 3.12 on; listed, not counted): {own}")
    for k, v in text.items():                         # every distinct wording pair, once
        pairs = sorted({(json.dumps(ca["cases"][i][k])[:200], json.dumps(cb["cases"][i][k])[:200]) for i in v})
        for o, q in pairs:
            print(f"    {k}: {o}  against  {q}")
    return n


def main():
    if "--compare-fuzz" in sys.argv:
        i = sys.argv.index("--compare-fuzz")
        return 1 if compare_fuzz(sys.argv[i + 1], sys.argv[i + 2]) else 0
    if "--emit-fuzz" in sys.argv:
        i = sys.argv.index("--emit-fuzz")
        return fuzz_check(sys.argv[i + 1], int(sys.argv[i + 2]), int(sys.argv[i + 3]))
    if "--emit-win" in sys.argv:
        return win_check(sys.argv[sys.argv.index("--emit-win") + 1])
    if "--read-back-gguf" in sys.argv:
        return 1 if read_back(sys.argv[sys.argv.index("--read-back-gguf") + 1]) else 0
    write_facts = "--write-facts" in sys.argv
    write_env = "--write-env" in sys.argv
    emit = sys.argv[sys.argv.index("--emit") + 1] if "--emit" in sys.argv else None
    emit_gguf = sys.argv[sys.argv.index("--emit-gguf") + 1] if "--emit-gguf" in sys.argv else None
    schema = json.load(open(SCHEMA))
    lp.io = _TeeIO()              # record the interleaved stream of every case (F5b); run_case's own buffers keep working
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name in lp.MACHINES:
            got = json.loads(json.dumps(machine_facts(name, tmp)))
            if write_facts:
                with open(facts_path(name), "w") as f:
                    json.dump(got, f, indent=1, sort_keys=True)
                    f.write("\n")
                print("wrote", os.path.relpath(facts_path(name), HERE))
            elif not os.path.exists(facts_path(name)) or json.load(open(facts_path(name))) != got:
                bad += 1
                print("  FAIL facts", name, "differ from", os.path.relpath(facts_path(name), HERE), "(--write-facts after a deliberate change)")
    env_file = os.path.join(CONTRACT, "env_names.v1.json")
    got_env = env_names()
    if write_env:
        with open(env_file, "w") as f:
            json.dump(got_env, f, indent=1)
            f.write("\n")
        print("wrote", os.path.relpath(env_file, HERE))
    elif not os.path.exists(env_file) or json.load(open(env_file)) != got_env:
        old_env = json.load(open(env_file)) if os.path.exists(env_file) else {"names": [], "uses": {}}
        old = set(old_env["names"])
        moved = sorted(set(got_env["names"]) ^ old)
        bad += 1 if moved else 0                  # a name added or dropped fails: the Rust port must know every name; a changed parse rule alone is a NOTE
        print(f"  {'FAIL' if moved else 'NOTE'} env names drifted from contract v1 (the Rust port owes them; --write-env records them): added", sorted(set(got_env["names"]) - old),
              "dropped", sorted(old - set(got_env["names"])), "uses changed:", sorted(k for k, v in got_env["uses"].items() if old_env.get("uses", {}).get(k) != v))
    _Reads.install()
    d = lp._mkdtemp()
    models = {"synth": os.path.join(d, "synthetic-moe.gguf"), "twin35b": os.path.join(d, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")}
    lp.make_synthetic_model(models["synth"])
    make_twin(models["twin35b"])
    n = plans = refusals = tied = 0
    plans_by_key = {}
    goldens = {"synth": json.load(open(os.path.join(HERE, "tests", "launch_plan_golden_synth.json")))["cases"],
               "twin35b": json.load(open(os.path.join(HERE, "tests", "launch_plan_golden.json")))["cases"]}
    if emit:
        os.makedirs(emit, exist_ok=True)
    for mk, model in models.items():
        with tempfile.TemporaryDirectory() as tmp:
            for mname in lp.MACHINES:
                for cname, opts, extra in lp.CASES:
                    n += 1
                    key = f"{mk}/{mname}/{cname}"
                    # the dry run first, as in the golden test (the child-call list depends on the in-process memo and the case order: CONTRACT.md C4)
                    _Tee.log = []
                    _Reads.subs, _Reads.on = [(model, "<MODEL>"), (tmp, "<TMP>"), (d, "<D>"), (HERE, "<HERE>"), (os.path.expanduser("~"), "<HOME>"),
                                              (tempfile.gettempdir(), "<TEMP>")], True
                    dr = lp.run_case(mname, opts, extra, model, tmp)
                    dstream, _Tee.log = _Tee.log, None
                    gold = goldens[mk].get(f"{mname}/{cname}")
                    if gold is not None and gold != {k: dr[k] for k in ("rc", "stdout", "stderr", "calls")}:
                        bad += 1
                        print("  FAIL", key, "the --dry-run record differs from the golden file")
                    tied += gold is not None
                    _Tee.log = []
                    r = lp.run_case(mname, opts, extra, model, tmp, flag="--plan-json")
                    _Reads.on = False
                    stream, _Tee.log = _Tee.log, None
                    masked = lambda t: t.replace(model, "<MODEL>").replace(tmp, "<TMP>").replace(HERE, "<HERE>")
                    if "".join(t for tag, t in stream if tag == "out") and masked("".join(t for tag, t in stream if tag == "out")) != r["stdout"]:
                        bad += 1
                        print("  FAIL", key, "the interleaved stream does not hold the same stdout as the record")
                    plan = None
                    if r["rc"] in (0, None):
                        try:
                            plan = json.loads(r["stdout"])
                        except ValueError as e:
                            bad += 1
                            print("  FAIL", key, "--plan-json printed no JSON:", e)
                            continue
                        want = [l for l in (dr["stdout"] + dr["stderr"]).splitlines() if l.strip()]
                        if [masked(l) for l in plan.get("dry_run_lines", [])] != want:
                            bad += 1
                            print("  FAIL", key, "dry_run_lines differ from the --dry-run lines")
                        plans_by_key[key] = plan
                        problems = validate(plan, schema)
                        if problems:
                            bad += 1
                            print("  FAIL", key, "; ".join(problems[:4]))
                        plans += 1
                        if plans == 1:          # the checker itself must refuse a changed plan (a validator that passes everything would make this test hollow)
                            for mut in ({**plan, "new_key": 1}, {k: v for k, v in plan.items() if k != "argv"}, {**plan, "ctx": "8192"}, {**plan, "engine": "fast"}):
                                if not validate(mut, schema):
                                    bad += 1
                                    print("  FAIL the schema check accepts a changed plan:", sorted(set(mut) ^ set(plan)) or "retyped value")
                    else:
                        refusals += 1
                        sx = [l for l in r["stderr"].splitlines() if l.startswith("SystemExit:")]
                        if r["stdout"].strip() or len(sx) != 1:
                            bad += 1
                            print("  FAIL", key, f"refusal (rc {r['rc']}) must print no plan and one SystemExit line, got {len(sx)}")
                    if emit:
                        b = {"contract": 1, "case": key, "model": mk, "machine": mname, "facts": f"facts/{mname}.v1.json",
                             "argv": [m for m in opts if m != "@oldplugin"] + (["--"] + extra if extra else []), "old_plugin": "@oldplugin" in opts,
                             "python": sys.version.split()[0],
                             "expected": {**{k: r[k] for k in ("rc", "stdout", "stderr", "calls")}, "plan": plan,
                                          "stream": [[tag, masked(t)] for tag, t in stream]},
                             "dry_run": {**{k: dr[k] for k in ("rc", "stdout", "stderr", "calls")}, "stream": [[tag, masked(t)] for tag, t in dstream],
                                         "golden": gold is not None}}
                        with open(os.path.join(emit, key.replace("/", "__") + ".json"), "w") as f:
                            json.dump(b, f, indent=1)
    for f in sorted(os.listdir(os.path.join(CONTRACT, "samples"))):
        k = f[:-len(".plan.json")].replace("__", "/")
        if plans_by_key.get(k) is None or not field_identical(json.load(open(os.path.join(CONTRACT, "samples", f))), plans_by_key[k]):
            bad += 1
            print("  FAIL sample", f, "is not the current plan of", k, "(copy it again from an --emit bundle)")
    reads_file, reads = os.path.join(CONTRACT, "reads.v1.json"), _Reads.result()
    if write_env:
        with open(reads_file, "w") as f:
            json.dump(reads, f, indent=1)
            f.write("\n")
        print("wrote", os.path.relpath(reads_file, HERE))
    elif not os.path.exists(reads_file) or json.load(open(reads_file)) != reads:
        old = json.load(open(reads_file)) if os.path.exists(reads_file) else {}
        print("  NOTE the golden runs' reads drifted from contract v1 (the Rust port owes them; --write-env records them):",
              {k: {"added": sorted(set(v) - set(old.get(k, []))), "dropped": sorted(set(old.get(k, [])) - set(v))} for k, v in reads.items() if k != "schema"})
        print("  READS " + json.dumps(reads))
    if n != EXPECTED_RUNS:
        bad += 1
        print(f"  FAIL {n} runs, contract v1 is frozen at {EXPECTED_RUNS} (a change of the run set re-freezes it on purpose: EXPECTED_RUNS and a CONTRACT.md change-log line)")
    bad += mask_test(plans_by_key, schema)
    bad += reader_check(emit_gguf, models)
    if emit:
        with open(os.path.join(emit, "_manifest.json"), "w") as f:            # the Rust side reads the counts here, not from a number in its source
            json.dump({"contract": 1, "runs": n, "plans": plans, "refusals": refusals}, f, indent=1)
    print(f"{n - bad} of {n} runs keep contract v1 ({plans} plans, {refusals} refusals, {tied} dry runs equal to the golden files); facts files {'written' if write_facts else 'checked'}")
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        rc = main()
    finally:
        import shutil
        for d in lp._OWN_TMP:
            shutil.rmtree(d, ignore_errors=True)
    sys.exit(rc)
