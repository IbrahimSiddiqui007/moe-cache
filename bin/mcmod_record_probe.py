# mcmod_record_probe: part of bin/moe_cache_record.py (value helpers, parsers, Linux and Windows probes, env tracking; CLEANUP-1709 P1), run into its globals
RECORD_SCHEMA = 1
HERE = os.path.dirname(os.path.abspath(__file__))
IS_WIN = os.name == "nt"
SCHEMA_PATH = os.path.join(HERE, "..", "docs", "reference", "bench-record.schema.json")
MiB = 1024 * 1024


def _win_memstatus():
    """CLEANUP-1087: the one GlobalMemoryStatusEx call of this file: the filled MEMORYSTATUSEX struct, or None on failure. Windows only; callers catch exceptions."""
    import ctypes
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32), ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64), ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    return m if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None


def nr(v):
    """The value, or "not recorded" for None / empty."""
    return NR if v is None or v == "" or v == [] or v == {} else v


def rnd(x, n=1):
    return NR if x is None else round(x, n)


def round_half_up(x, n=1):
    """CLEANUP-795: THE rounding rule for a printed mean: half up on the 6-digit value, the same as bin/moe_cache_claims.py fmt(), so the record and the generated
    board print the same last digit (a mean of 68.675 was 68.67 here with Python's round and 68.68 on the board)."""
    if x != x or x in (float("inf"), float("-inf")):
        return x
    return float(decimal.Decimal(repr(round(x, 6))).quantize(decimal.Decimal(1).scaleb(-n), rounding=decimal.ROUND_HALF_UP))


# ---------------------------------------------------------------- OS access (tests replace RUN and READ)

def _run(cmd, timeout=20, both=False):
    """stdout of a command ('' when it is missing, fails or is too slow); both=True adds stderr (llama-server prints --version there)."""
    try:
        if not shutil.which(cmd[0]):
            return ""
        flags = 0x08000000 if IS_WIN else 0              # CREATE_NO_WINDOW
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, creationflags=flags) if IS_WIN \
            else subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "") if both else r.stdout) if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def _read(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _glob(pat):
    return sorted(glob.glob(pat))


RUN, READ, GLOB = _run, _read, _glob


def ps_json(script):
    """A PowerShell one-liner whose output is ConvertTo-Json -> Python value (None when PowerShell is missing or it fails)."""
    out = RUN(["powershell", "-NoProfile", "-NonInteractive", "-Command", script + " | ConvertTo-Json -Compress"], timeout=30)
    try:
        return json.loads(out) if out.strip() else None
    except ValueError:
        return None


def as_list(x):
    return x if isinstance(x, list) else ([] if x is None else [x])


# ---------------------------------------------------------------- parsers (pure functions; tests feed them fake text)

def parse_cpuinfo(text):
    """(model name, physical cores, logical CPUs) from /proc/cpuinfo."""
    name, cores, logical = None, set(), 0
    phys = None
    for line in text.splitlines():
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k == "model name" and name is None:
            name = v
        elif k == "processor":
            logical += 1
        elif k == "physical id":
            phys = v
        elif k == "core id":
            cores.add((phys, v))
    return name, (len(cores) or None), (logical or None)


def parse_meminfo(text):
    """{'total', 'available'} in bytes from /proc/meminfo."""
    d = {}
    for line in text.splitlines():
        m = re.match(r"(MemTotal|MemAvailable):\s+(\d+) kB", line)
        if m:
            d[m.group(1)] = int(m.group(2)) * 1024
    return {"total": d.get("MemTotal"), "available": d.get("MemAvailable")}


def parse_dmidecode(text):
    """(type, speed MT/s, module count, module size GiB) from `dmidecode -t memory`; only populated slots count."""
    types, speeds, sizes = [], [], []
    for block in text.split("Memory Device"):
        m = re.search(r"Size:\s+(\d+)\s*(MB|GB)", block)
        if not m:
            continue
        sizes.append(int(m.group(1)) / (1024 if m.group(2) == "MB" else 1))
        t = re.search(r"\n\s*Type:\s+(DDR\d\w*|LPDDR\d\w*)", block)
        if t:
            types.append(t.group(1))
        s = re.search(r"Configured (?:Memory|Clock) Speed:\s+(\d+)", block) or re.search(r"\n\s*Speed:\s+(\d+)\s*(?:MT/s|MHz)", block)
        if s:
            speeds.append(int(s.group(1)))
    return (types[0] if types else None, min(speeds) if speeds else None, len(sizes), (sizes[0] if sizes else None))


WIN_MEM_TYPE = {20: "DDR", 21: "DDR2", 24: "DDR3", 26: "DDR4", 30: "LPDDR4", 34: "DDR5", 35: "LPDDR5"}


def parse_nvidia_smi(text):
    """[{'name', 'vram_mib', 'driver'}] from `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`."""
    out = []
    for line in text.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[1].replace(".", "").isdigit():
            out.append({"name": p[0], "vram_mib": float(p[1]), "driver": p[2]})
    return out


def parse_list_devices(text):
    """[{'dev', 'name', 'total_mib', 'free_mib'}] from `llama-server --list-devices` ("  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15890 MiB free)")."""
    out = []
    listing = text.split("Available devices", 1)[1] if "Available devices" in text else ""
    for line in listing.splitlines():
        m = re.match(r"\s*(\w+?\d*):\s+(.*?)\s+\((\d+) MiB(?:, (\d+) MiB free)?\)", line)
        if m and not m.group(1).upper().startswith("CPU"):
            out.append({"dev": m.group(1), "name": m.group(2), "total_mib": float(m.group(3)), "free_mib": float(m.group(4)) if m.group(4) else None})
    return out


def pick_device(devs, device=None):
    """The listed devices with the one the server ran on (`--device Vulkan1`) first; unchanged when no device is named or it is not listed. Without this the
    record named the first listed device, which on a machine with an integrated GPU is the integrated one (Vulkan0), not the card the run used."""
    if device:
        want = [d for d in devs if d["dev"].lower() == str(device).split(",")[0].strip().lower()]
        if want:
            return want + [d for d in devs if d not in want]
    return devs


def device_from_command(cmd):
    """The value of --device in a llama-server command line (None when absent)."""
    m = re.search(r"(?:^|\s)(?:--device|-dev)(?:\s+|=)(\S+)", cmd or "")
    return m.group(1) if m else None


def parse_vulkaninfo(text):
    """driverInfo (Mesa / AMD driver version) of the first GPU from `vulkaninfo --summary`."""
    m = re.search(r"driverInfo\s*=\s*(.+)", text)
    return m.group(1).strip() if m else None


def parse_typeperf(text):
    """{instance: bytes} from `typeperf "<counter>(*)\\..." -sc 1`: the header line names the counter instances, the next CSV line holds the values."""
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    hdr = next((r for r in rows if r and r[0].startswith("(PDH-CSV")), None)
    val = next((r for r in rows if hdr and r is not hdr and len(r) == len(hdr) and re.match(r"\d\d/\d\d/\d{4}", r[0])), None)
    if not hdr or not val:
        return {}
    out = {}
    for name, v in zip(hdr[1:], val[1:]):
        m = re.search(r"\(([^)]*)\)\\", name)
        try:
            out[m.group(1) if m else name] = float(v)
        except ValueError:
            pass
    return out


def parse_llama_log(lines):
    """Facts from llama-server's own log: n_layer, offloaded layers, buffers per device (MiB), threads, flash attention.
    {'n_layer', 'offloaded', 'offload_total', 'buffers': {device: {'model','KV','compute',...}}, 'vram_from_log_mib'}."""
    d = {"n_layer": None, "offloaded": None, "offload_total": None, "buffers": {}, "threads": None, "plugin_layers": None, "plugin_cpu_expert_layers": None,
         "plugin_iq3_xxs_kernel": None, "plugin_iq3_pick_ns": None}
    for l in lines:
        # ENGINE-1739 (critic N3): the plugin's IQ3_XXS kernel pick, so the two arms of a pair can be checked for the same kernel
        m = re.search(r"\biq3_xxs_kernel=(\S+?)(?:\(|\s|$)", l)
        if m and d["plugin_iq3_xxs_kernel"] is None:
            d["plugin_iq3_xxs_kernel"] = m.group(1)
        m = re.search(r"picked at start: llama\.cpp's own (\d+) ns, the plugin's \S+ (\d+) ns", l)
        if m and d["plugin_iq3_pick_ns"] is None:
            d["plugin_iq3_pick_ns"] = {"llama": int(m.group(1)), "plugin": int(m.group(2))}
        m = re.search(r"\bn_threads\s*=\s*(\d+)", l)            # 'llama threadpool init, n_threads = 16' (b12000+ prints this at the default verbosity)
        if m and d["threads"] is None:
            d["threads"] = int(m.group(1))
        m = re.search(r"\((\d+) layers x \d+ experts\)", l)       # the plugin's 'profile ... loaded (48 layers x 512 experts)' (stdout/stderr of the server)
        if m and d["plugin_layers"] is None:
            d["plugin_layers"] = int(m.group(1))
        m = re.search(r"experts of (\d+) layers stay on the CPU", l)
        if m and d["plugin_cpu_expert_layers"] is None:
            d["plugin_cpu_expert_layers"] = int(m.group(1))
        m = re.search(r"\bn_layer\s*=\s*(\d+)", l)
        if m and d["n_layer"] is None:
            d["n_layer"] = int(m.group(1))
        m = re.search(r"offloaded (\d+)/(\d+) layers", l)
        if m:
            d["offloaded"], d["offload_total"] = int(m.group(1)), int(m.group(2))
        m = re.search(r"(\S+?)\s+(model|KV|compute|output|RS|Compute) buffer size\s*=\s*([\d.]+) MiB", l)
        if m:
            dev = m.group(1).strip(":")
            d["buffers"].setdefault(dev, {})[m.group(2).lower() if m.group(2) != "KV" else "KV"] = float(m.group(3))
    gpu = [v for k, v in d["buffers"].items() if not re.match(r"(CPU|HOST)", k, re.I)]
    d["vram_from_log_mib"] = round(sum(sum(b.values()) for b in gpu), 1) if gpu else None
    return d


def parse_cmdline(line):
    """The settings a llama-server command line carries: ctx, ub, b, n_cpu_moe, ngl, kv types, threads, flash attention."""
    def flag(*names):
        for n in names:
            m = re.search(r"(?:^|\s)" + re.escape(n) + r"[\s=]+(\S+)", line)
            if m:
                return m.group(1)
        return None
    num = lambda s: int(s) if s is not None and s.isdigit() else s
    mm = re.search(r'(?:^|\s)(?:-m|--model)[\s=]+("([^"]+)"|\S+)', line)
    return {"model": (mm.group(2) or mm.group(1)) if mm else None, "ctx": num(flag("-c", "--ctx-size")), "ub": num(flag("-ub", "--ubatch-size")), "b": num(flag("-b", "--batch-size")),
            "n_cpu_moe": 0 if re.search(r"(?:^|\s)(--cpu-moe|-cmoe)(\s|$)", line) and flag("--n-cpu-moe") is None else num(flag("--n-cpu-moe", "-ncmoe")),
            "all_experts_on_cpu": bool(re.search(r"(?:^|\s)(--cpu-moe|-cmoe)(\s|$)", line)),
            "ngl": num(flag("-ngl", "--n-gpu-layers")), "kv_k": flag("-ctk", "--cache-type-k"), "kv_v": flag("-ctv", "--cache-type-v"),
            "threads": num(flag("-t", "--threads")), "flash_attn": flag("-fa", "--flash-attn"), "mtp": bool(re.search(r"--spec|--mtp|draft", line)),
            "ot_cpu_layers": ot_cpu_layers(line)}


def ot_cpu_layers(line):
    """TOOLS-1642 item 14.2: the layers whose experts a command line puts on the CPU with -ot / --override-tensor patterns (the launcher's own form is
    -ot blk\\.(0|1|2)\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU, with --n-cpu-moe 0 beside it); a sorted list, None when no such pattern is there."""
    layers, seen = set(), False
    for m in re.finditer(r"(?:^|\s)(?:-ot|--override-tensor)[\s=]+(\"[^\"]*\"|'[^']*'|\S+)", line):
        for part in m.group(1).strip("\"'").split(","):        # llama.cpp takes several patterns comma separated
            if not re.search(r"_exps.*=\s*CPU\s*$", part.strip(), re.I):
                continue
            g = re.search(r"blk\\*\.\(([0-9|]+)\)", part) or re.search(r"blk\\*\.([0-9]+)\\*\.", part)
            if g:
                seen = True
                layers.update(int(x) for x in g.group(1).split("|") if x)
    return sorted(layers) if seen else None


def env_in_line(line):
    """{NAME: value} for the NJAE_* / GGML_* / LLAMA_* assignments in a command line printed as 'env A=1 B=2 llama-server ...' or, on Windows,
    '$env:A="1"; $env:B="2"; & llama-server.exe ...' (the value without its quotes and the ;)."""
    out = {}
    for m in re.finditer(r"\b((?:MOE_CACHE|GGML|LLAMA)_[A-Z0-9_]+)=(?:\"([^\"]*)\"|'([^']*)'|([^\s;\"']+))", line):      # TOOLS-1642 item 3: PowerShell's $env:A="auto"; (quotes and the ; are not the value)
        out[m.group(1)] = next(g for g in m.groups()[1:] if g is not None)
    return out


def parse_powercfg(text):
    m = re.search(r"\(([^)]+)\)\s*$", text.strip().splitlines()[0]) if text.strip() else None
    return m.group(1) if m else None


def parse_filetime(x):
    return x / 1e7                                   # 100 ns -> s


# ---------------------------------------------------------------- probes: one per OS, same small interface

class LinuxProbe:
    os_name = "linux"

    def __init__(self):
        try:
            self.hz = os.sysconf("SC_CLK_TCK")
        except (AttributeError, ValueError, OSError):
            self.hz = 100
        self.ncpu = os.cpu_count() or 1

    # processes
    def tree(self, pid):
        """pid and all its descendants, from /proc/*/stat."""
        kids = {}
        for p in GLOB("/proc/[0-9]*/stat"):
            f = self.parse_stat(READ(p))
            if f:
                kids.setdefault(f["ppid"], []).append(f["pid"])
        out, todo = [], [pid]
        while todo:
            x = todo.pop()
            out.append(x)
            todo += kids.get(x, [])
        return out

    @staticmethod
    def parse_stat(text):
        """{'pid','ppid','cpu_ticks'} from /proc/PID/stat (the command name may hold spaces and parentheses: split after the last ')')."""
        if ")" not in text:
            return None
        head, _, rest = text.rpartition(")")
        f = rest.split()
        try:
            return {"pid": int(head.split()[0]), "ppid": int(f[1]), "cpu_ticks": int(f[11]) + int(f[12])}
        except (ValueError, IndexError):
            return None

    @staticmethod
    def parse_status(text):
        """{'rss','anon','hwm'} bytes from /proc/PID/status."""
        d = {}
        for line in text.splitlines():
            m = re.match(r"(VmRSS|RssAnon|VmHWM):\s+(\d+) kB", line)
            if m:
                d[m.group(1)] = int(m.group(2)) * 1024
        return {"rss": d.get("VmRSS"), "anon": d.get("RssAnon"), "hwm": d.get("VmHWM")}

    def proc(self, pids):
        """Summed over the tree: {'rss','private','cpu_s','hwm'} (bytes, bytes, s, bytes)."""
        rss = anon = hwm = 0
        cpu = 0.0
        seen = False
        for p in pids:
            st = self.parse_status(READ(f"/proc/{p}/status"))
            f = self.parse_stat(READ(f"/proc/{p}/stat"))
            if st["rss"] is not None:
                seen = True
                rss += st["rss"]; anon += st["anon"] or 0; hwm += st["hwm"] or 0
            if f:
                cpu += f["cpu_ticks"] / self.hz
        return {"rss": rss, "private": anon, "cpu_s": cpu, "hwm": hwm} if seen else None

    def sys_cpu(self):
        """(busy seconds, total seconds) of all CPUs since boot, /proc/stat."""
        line = next((l for l in READ("/proc/stat").splitlines() if l.startswith("cpu ")), "")
        v = [int(x) for x in line.split()[1:] if x.isdigit()]
        if len(v) < 5:
            return None
        total = sum(v[:8]); idle = v[3] + v[4]
        return (total - idle) / self.hz, total / self.hz

    def mem(self):
        return parse_meminfo(READ("/proc/meminfo"))

    def commit_free(self):
        """CommitLimit - Committed_AS in bytes (/proc/meminfo); the kernel's own number, advisory when overcommit is on."""
        d = {m.group(1): int(m.group(2)) * 1024 for m in re.finditer(r"(CommitLimit|Committed_AS):\s+(\d+) kB", READ("/proc/meminfo"))}
        return d["CommitLimit"] - d["Committed_AS"] if len(d) == 2 else None

    def uptime_s(self):
        t = READ("/proc/uptime").split()
        return float(t[0]) if t else None

    # GPU memory: (system-wide used MiB, this process tree's MiB or None, source)
    def vram(self, pids):
        smi = RUN(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=10)
        used = [float(x) for x in smi.split() if x.replace(".", "").isdigit()]
        if used:
            apps = RUN(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], timeout=10)
            mine = 0.0; found = False
            for line in apps.strip().splitlines():
                p = [x.strip() for x in line.split(",")]
                if len(p) == 2 and p[0].isdigit() and int(p[0]) in pids and p[1].replace(".", "").isdigit():
                    mine += float(p[1]); found = True
            return max(used), (mine if found else None), "nvidia-smi"
        best = None
        for d in GLOB("/sys/class/drm/card[0-9]*/device"):
            if READ(d + "/vendor").strip() != "0x1002":
                continue
            u = READ(d + "/mem_info_vram_used").strip()
            if u.isdigit():
                best = max(best or 0, int(u) / MiB)
        return (best, None, "amdgpu sysfs mem_info_vram_used") if best is not None else (None, None, None)

    # hardware facts
    def hardware(self, model_path):
        name, cores, logical = parse_cpuinfo(READ("/proc/cpuinfo"))
        h = {"cpu_model": nr(name), "cpu_cores": nr(cores), "cpu_threads": nr(logical)}
        mt, ms, mod, msz = parse_dmidecode(RUN(["dmidecode", "-t", "memory"], timeout=10))
        h.update(ram_gib=rnd((self.mem()["total"] or 0) / 2 ** 30 or None, 1), ram_type=nr(mt), ram_speed_mts=nr(ms))
        h.update(storage=self.storage(model_path), power_plan=self.power_plan(), os=f"{platform.system()} {platform.release()}",
                 os_build=platform.version())
        return h

    def storage(self, path):
        """{'model','interface','drive'}: the disk holding the model file, from findmnt + lsblk."""
        src = RUN(["findmnt", "-no", "SOURCE", "--target", path or "/"], timeout=10).strip()
        src = re.sub(r"\[.*\]$", "", src)                      # btrfs: /dev/nvme0n1p3[/@]
        if not src.startswith("/dev/"):
            return {"model": NR, "interface": NR, "drive": nr(src or None)}
        parent = RUN(["lsblk", "-ndo", "PKNAME", src], timeout=10).strip().splitlines()
        dev = "/dev/" + parent[0].strip() if parent and parent[0].strip() else src
        out = RUN(["lsblk", "-dno", "MODEL,TRAN,ROTA", dev], timeout=10).strip()
        m = re.match(r"(.*?)\s+(\w+)\s+([01])$", out) or re.match(r"(.*?)\s+([01])$", out)
        model = m.group(1).strip() if m else None
        tran = m.group(2) if m and m.lastindex == 3 else None
        rota = m.group(m.lastindex) if m else None
        if tran is None and dev.startswith("/dev/nvme"):
            tran = "nvme"
        return {"model": nr(model), "interface": nr(tran or ("hdd (rotational)" if rota == "1" else None)), "drive": src}

    def power_plan(self):
        p = RUN(["powerprofilesctl", "get"], timeout=5).strip()
        g = READ("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").strip()
        return nr(", ".join(x for x in (p and "profile " + p, g and "governor " + g) if x))

    def gpu(self, listing, device=None):
        smi = parse_nvidia_smi(RUN(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"], timeout=10))
        if smi:
            return {"gpu_model": smi[0]["name"], "vram_mib": smi[0]["vram_mib"], "gpu_driver": smi[0]["driver"]}
        dev = pick_device(parse_list_devices(listing or ""), device)
        drv = parse_vulkaninfo(RUN(["vulkaninfo", "--summary"], timeout=20))
        if dev:
            return {"gpu_model": dev[0]["name"], "vram_mib": dev[0]["total_mib"], "gpu_driver": nr(drv)}
        return {"gpu_model": NR, "vram_mib": NR, "gpu_driver": NR}

    def temperatures(self):
        t = {}
        for d in GLOB("/sys/class/hwmon/hwmon*"):
            n = READ(d + "/name").strip()
            v = READ(d + "/temp1_input").strip()
            if n in ("k10temp", "coretemp") and v.isdigit():
                t["cpu_c"] = int(v) / 1000
        g = RUN(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], timeout=10).split()
        if g and g[0].isdigit():
            t["gpu_c"] = float(g[0])
        return t


class WindowsProbe:
    """Windows 10/11. Memory and CPU counters through ctypes (kernel32 / psapi: no PowerShell per sample); VRAM through typeperf (the GPU performance counters);
    machine facts through PowerShell Get-CimInstance. The ctypes parts need Windows, so the tests drive the parsers and the typeperf path with fake text."""
    os_name = "windows"

    def __init__(self):
        self.ncpu = os.cpu_count() or 1
        self._vram_adapter_fail = False

    # processes (ctypes; every failure -> None)
    def tree(self, pid):
        try:
            import ctypes
            from ctypes import wintypes
            class PE(ctypes.Structure):
                _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                            ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                            ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                            ("szExeFile", ctypes.c_wchar * 260)]
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            snap = k.CreateToolhelp32Snapshot(2, 0)
            kids, e = {}, PE()
            e.dwSize = ctypes.sizeof(PE)
            ok = k.Process32FirstW(wintypes.HANDLE(snap), ctypes.byref(e))
            while ok:
                kids.setdefault(e.th32ParentProcessID, []).append(e.th32ProcessID)
                ok = k.Process32NextW(wintypes.HANDLE(snap), ctypes.byref(e))
            k.CloseHandle(wintypes.HANDLE(snap))
            out, todo = [], [pid]
            while todo:
                x = todo.pop(); out.append(x); todo += kids.get(x, [])
            return out
        except Exception:
            return [pid]

    def proc(self, pids):
        """Summed over the tree: working set and private bytes (psapi GetProcessMemoryInfo), CPU seconds (GetProcessTimes)."""
        try:
            import ctypes
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                            ("PrivateUsage", ctypes.c_size_t)]
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            ps = ctypes.WinDLL("psapi", use_last_error=True)
            k.OpenProcess.restype = wintypes.HANDLE
            rss = priv = hwm = 0
            cpu = 0.0
            seen = False
            for p in pids:
                h = k.OpenProcess(0x1000 | 0x0010, False, p)             # QUERY_LIMITED_INFORMATION | VM_READ
                if not h:
                    continue
                c = PMC(); c.cb = ctypes.sizeof(PMC)
                if ps.GetProcessMemoryInfo(wintypes.HANDLE(h), ctypes.byref(c), c.cb):
                    seen = True
                    rss += c.WorkingSetSize; priv += c.PrivateUsage; hwm += c.PeakWorkingSetSize
                ft = [wintypes.FILETIME() for _ in range(4)]
                if k.GetProcessTimes(wintypes.HANDLE(h), *[ctypes.byref(x) for x in ft]):
                    cpu += parse_filetime(((ft[2].dwHighDateTime << 32) | ft[2].dwLowDateTime) + ((ft[3].dwHighDateTime << 32) | ft[3].dwLowDateTime))
                k.CloseHandle(wintypes.HANDLE(h))
            return {"rss": rss, "private": priv, "cpu_s": cpu, "hwm": hwm} if seen else None
        except Exception:
            return None

    def sys_cpu(self):
        try:
            import ctypes
            from ctypes import wintypes
            idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return None
            q = lambda f: parse_filetime((f.dwHighDateTime << 32) | f.dwLowDateTime)
            total = q(kern) + q(user)                                      # kernel time includes idle time
            return (total - q(idle)) / self.ncpu, total / self.ncpu         # per-CPU seconds, like /proc/stat's jiffies divided by the CPU count
        except Exception:
            return None

    def mem(self):
        try:
            m = _win_memstatus()
            if m:
                return {"total": m.ullTotalPhys, "available": m.ullAvailPhys}
        except Exception:
            pass
        return {"total": None, "available": None}

    def commit_free(self):
        """Free commit in bytes: ullAvailPageFile of GlobalMemoryStatusEx (commit limit minus commit charge)."""
        try:
            m = _win_memstatus()
            return int(m.ullAvailPageFile) if m else None
        except Exception:
            return None

    def uptime_s(self):
        try:
            import ctypes
            return ctypes.windll.kernel32.GetTickCount64() / 1000.0
        except Exception:
            return None

    def vram(self, pids):
        """(adapter dedicated GPU memory in use MiB: the largest adapter, this process tree's MiB or None, source). typeperf takes about a second per call.
        \\GPU Process Memory(pid_N_*)\\Dedicated Usage is the llama-server's own share; \\GPU Adapter Memory(*)\\Dedicated Usage is the whole card."""
        adapters = parse_typeperf(RUN(["typeperf", r"\GPU Adapter Memory(*)\Dedicated Usage", "-sc", "1"], timeout=20))
        used = max(adapters.values()) / MiB if adapters else None
        # count the process tree on that adapter only: an iGPU next to the card is another luid, and summing both read 2360 MiB for a
        # tree on a card that held 2172 in all (PC, 2026-11-03)
        big = max(adapters, key=adapters.get) if adapters else ""
        luid = (re.search(r"(luid_0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)", big) or [None, None])[1] if big else None
        procs = parse_typeperf(RUN(["typeperf", r"\GPU Process Memory(*)\Dedicated Usage", "-sc", "1"], timeout=20))
        mine = None
        if procs:
            mine = sum(v for k, v in procs.items() if (m := re.match(r"pid_(\d+)_", k)) and int(m.group(1)) in pids
                       and (luid is None or luid.lower() in k.lower())) / MiB
        if used is None and mine is None:
            return None, None, None
        if mine is not None and used is not None and mine > used:
            # Windows counts an allocation shared between processes (desktop surfaces) in each of them: all processes together read 3749 MiB
            # on a card holding 2131 (PC 2026-11-03). llama-server's own buffers are not shared, so this only happens for trees of desktop apps
            return used, used, "typeperf GPU Process Memory (capped at the card's use: shared allocations counted twice)"
        return used, mine, "typeperf GPU Process Memory" if mine is not None else "typeperf GPU Adapter Memory"

    # hardware facts
    def hardware(self, model_path):
        cpu = as_list(ps_json("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors"))
        mem = as_list(ps_json("Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType"))
        c0 = cpu[0] if cpu else {}
        m0 = mem[0] if mem else {}
        total = self.mem()["total"] or (sum(m.get("Capacity", 0) for m in mem) or None)
        speed = m0.get("ConfiguredClockSpeed") or m0.get("Speed")
        h = {"cpu_model": nr((c0.get("Name") or "").strip()), "cpu_cores": nr(c0.get("NumberOfCores")), "cpu_threads": nr(c0.get("NumberOfLogicalProcessors")),
             "ram_gib": rnd(total / 2 ** 30 if total else None, 1), "ram_type": nr(WIN_MEM_TYPE.get(m0.get("SMBIOSMemoryType"))), "ram_speed_mts": nr(speed)}
        h.update(storage=self.storage(model_path), power_plan=nr(parse_powercfg(RUN(["powercfg", "/getactivescheme"], timeout=10))),
                 os=f"{platform.system()} {platform.release()}", os_build=platform.version())
        return h

    def storage(self, path):
        m = re.match(r"([A-Za-z]):", path or "")
        letter = m.group(1) if m else ""
        if not letter:
            return {"model": NR, "interface": NR, "drive": NR}
        d = ps_json(f"Get-Partition -DriveLetter {letter} | Get-Disk | Select-Object FriendlyName,BusType") or {}
        d = as_list(d)[0] if d else {}
        return {"model": nr(d.get("FriendlyName")), "interface": nr(d.get("BusType")), "drive": letter.upper() + ":"}

    def gpu(self, listing, device=None):
        dev = pick_device(parse_list_devices(listing or ""), device)
        vc = as_list(ps_json("Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion"))
        name = dev[0]["name"] if dev else NR
        drv = next((v.get("DriverVersion") for v in vc if dev and (v.get("Name") or "") and (v["Name"] in name or name in v["Name"])), None) \
            or (vc[0].get("DriverVersion") if vc and not dev else None)
        return {"gpu_model": name, "vram_mib": dev[0]["total_mib"] if dev else NR, "gpu_driver": nr(drv)}

    def temperatures(self):
        return {}                                   # no standard Windows source without a vendor tool or administrator rights


def probe():
    return WindowsProbe() if IS_WIN else LinuxProbe()


# ---------------------------------------------------------------- the environment block (BENCH-1150)
# A published number is real-use: it was measured on a working desktop. The block says what else was running: RAM (total, in use, moe-cache, the rest, the
# five biggest programs), VRAM per process with the spill, free commit. Sampled at the start, at the peak (highest RAM in use) and at the end of a run.
# Source: gputaskman --json (Windows PC: C:\tools\gputaskman\...; laptop: gtm) and our own counters where it is missing; the block names which it used.
# GB in this block are GiB (2^30), the way the launcher prints them.

GIB = 2 ** 30
ENV_EVERY_S = 30.0      # one gputaskman call every 30 s (chain's own sampler did the same); a speed run is never disturbed more often
ENV_TOP = 5


def gb(x):
    return round(x / GIB, 2) if isinstance(x, (int, float)) and not isinstance(x, bool) else NR


def find_gtm():
    """Path of gputaskman: NJAE_GTM, then `gputaskman` / `gtm` on PATH, then the Windows install folder; None when there is none."""
    p = os.environ.get("MOE_CACHE_GTM")
    if p:
        return shutil.which(p) or (p if os.path.exists(p) else None)
    for n in ("gputaskman", "gtm"):
        w = shutil.which(n)
        if w:
            return w
    if IS_WIN:
        hits = GLOB(r"C:\tools\gputaskman\*\gputaskman.exe")
        return hits[-1] if hits else None
    return None


def read_gtm(exe, timeout=25):
    """One `gputaskman --json` snapshot as a dict, or None (missing, failed, not JSON)."""
    if not exe:
        return None
    try:
        d = json.loads(RUN([exe, "--json"], timeout=timeout) or "null")
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def prog_name(n):
    n = str(n or "?")
    return n[:-4] if n.lower().endswith(".exe") else n


def top_by_name(rows, skip_pids=(), n=ENV_TOP):
    """[(name, bytes)] of the n biggest programs; one program's processes (a browser's helpers) are added up. rows: dicts with pid, name, bytes."""
    tot = {}
    for r in rows:
        if r.get("pid") in skip_pids or not isinstance(r.get("bytes"), (int, float)):
            continue
        k = prog_name(r.get("name"))
        tot[k] = tot.get(k, 0) + r["bytes"]
    return sorted(tot.items(), key=lambda kv: -kv[1])[:n]


def linux_top_ram():
    """Fallback for the program list without gputaskman: every /proc/PID/status (VmRSS) and /proc/PID/comm."""
    rows = []
    for p in GLOB("/proc/[0-9]*/status"):
        pid = int(p.split("/")[2])
        st = LinuxProbe.parse_status(READ(p))
        if st["rss"]:
            rows.append({"pid": pid, "name": READ(f"/proc/{pid}/comm").strip() or "?", "bytes": st["rss"]})
    return rows


def own_shared_gb(g, pids, counters=None):
    """TOOLS-2041 (critic 45ee6d86 1b): our server's OWN shared GPU memory: gputaskman's per-process shared_bytes for our pids (whatever its shared_is_spill flag says),
    else the Windows GPU counters' shared_mib for our pids (gtm_sampler.ps1 gpu_counters.llama_process_mib). NR when neither has a figure for our pids."""
    vals = [p.get("shared_bytes") for p in (g or {}).get("processes") or [] if p.get("pid") in pids and isinstance(p.get("shared_bytes"), (int, float))]
    if vals:
        return gb(sum(vals))
    cm = [x.get("shared_mib") for x in counters or [] if x.get("pid") in pids and isinstance(x.get("shared_mib"), (int, float))]
    return round(sum(cm) / 1024, 2) if cm else NR


def env_snapshot(pr, pids, g=None, t_s=None):
    """The block's fields at this moment. pr: probe, pids: the server's process tree (njae), g: a gputaskman dict or None."""
    pids = set(pids)
    sysd = (g or {}).get("system") or {}
    ram = sysd.get("ram") or {}
    total, avail = ram.get("total"), ram.get("available")
    if total is None or avail is None:
        m = pr.mem()
        total, avail = m.get("total"), m.get("available")
    used = total - avail if total is not None and avail is not None else None
    own = pr.proc(list(pids))
    mine = own["rss"] if own else None                    # working set (Windows) / VmRSS (Linux): private plus the mapped model pages it holds
    rows = [{"pid": r.get("pid"), "name": r.get("name"), "bytes": r.get("rss")} for r in sysd.get("top_ram") or []]
    top_src = "gputaskman"
    if not rows and not g and getattr(pr, "os_name", "") == "linux":
        rows, top_src = linux_top_ram(), "/proc"
    top = top_by_name(rows, pids)
    snap = {"t_s": None if t_s is None else round(t_s, 1), "ram_total_gb": gb(total), "ram_used_total_gb": gb(used), "ram_moe_cache_gb": gb(mine),
            "ram_rest_of_system_gb": gb(max(used - mine, 0)) if used is not None and mine is not None else NR,
            "top_programs": [[n, gb(b)] for n, b in top] if top else NR}
    # VRAM: per process from gputaskman; without it the counters give this server and the card, the rest is "other programs"
    vt, per = NR, NR
    procs = (g or {}).get("processes")
    if procs:
        vt = gb((g or {}).get("vram_total"))
        spill = bool((g or {}).get("shared_is_spill"))
        rows_v = []
        for p in procs:
            b = p.get("vram_bytes") if p.get("vram_bytes") is not None else p.get("vram_inferred_bytes")
            if isinstance(b, (int, float)):
                rows_v.append((p.get("pid"), prog_name(p.get("name")), b, p.get("shared_bytes") if spill and isinstance(p.get("shared_bytes"), (int, float)) else None))
        add = lambda x, y: x if y is None else (y if x is None else x + y)          # None = unknown: stays unknown until some process gives a figure
        mv = sum(b for pid, _, b, _ in rows_v if pid in pids)
        ms = None
        for pid, _, _, sp in rows_v:
            if pid in pids:
                ms = add(ms, sp)
        agg = {}
        for pid, name, b, sp in rows_v:
            if pid in pids:
                continue
            a = agg.setdefault(name, [0, None])
            a[0] += b; a[1] = add(a[1], sp)
        oth = sorted(agg.items(), key=lambda kv: -kv[1][0])[:ENV_TOP]
        per = [["moe-cache", gb(mv), gb(ms)]] + [[n, gb(v[0]), gb(v[1])] for n, v in oth]
    else:
        try:
            sysv, procv, _src = pr.vram(pids)
        except Exception:
            sysv = procv = None
        if procv is not None:
            per = [["moe-cache", round(procv / 1024, 2), NR]] + ([["other programs", round(max(sysv - procv, 0) / 1024, 2), NR]] if sysv is not None else [])
    cf = getattr(pr, "commit_free", None)
    cfree = cf() if cf else None
    snap.update({"vram_total_gb": vt, "vram_per_process": per, "commit_free_gb": gb(cfree), "gpu_shared_gb": gb((g or {}).get("shared_used")), "server_running": bool(pids),
                 "gpu_shared_own_gb": own_shared_gb(g, pids)})
    snap["source"] = "gputaskman --json" if g else "own counters (no gputaskman)" + (" + /proc for the programs" if top_src == "/proc" else "")
    return snap


class EnvTrack:
    """Keeps the first, the peak (highest RAM in use) and the last snapshot of a run; add() takes the dicts env_snapshot returns."""

    def __init__(self):
        self.start = self.peak = self.end = None
        self.n = 0
        self.shared_idle = self.shared_peak = self.own_peak = None      # TOOLS-2041: idle = card shared before our launch (set_idle); peaks while our server runs

    def add(self, snap):
        self.n += 1
        if snap.get("server_running"):            # TOOLS-2041 (rule 8): peaks only while our server runs
            sh, own = snap.get("gpu_shared_gb"), snap.get("gpu_shared_own_gb")
            if isinstance(sh, (int, float)):
                self.shared_peak = sh if self.shared_peak is None else max(self.shared_peak, sh)
            if isinstance(own, (int, float)):
                self.own_peak = own if self.own_peak is None else max(self.own_peak, own)

        self.start = self.start or snap
        self.end = snap
        key = lambda x: x["ram_used_total_gb"] if isinstance(x.get("ram_used_total_gb"), (int, float)) else -1
        if self.peak is None or key(snap) > key(self.peak):
            self.peak = snap

    def set_idle(self, shared_gb):
        """TOOLS-2041 (critic 45ee6d86 1a): the card's shared GPU memory from a sample taken BEFORE our launch time (the caller compares the sample's time with the launch)."""
        if isinstance(shared_gb, (int, float)):
            self.shared_idle = shared_gb

    def block(self):
        """The structured block: the peak snapshot's fields on top, `sampled_at` holds all three."""
        if not self.n:
            return NR
        out = {k: v for k, v in self.peak.items() if k != "t_s"}
        out["basis"] = "the snapshot with the highest RAM in use during the run"
        out["sampled_at"] = {"start": self.start, "peak": self.peak, "end": self.end}
        out["samples"] = self.n
        # TOOLS-2041 (rule 8, PC 01-01 n0102margin2020: 0.59 GiB shared was read as a spill, 0.46 of it the desktop's idle share): a spill is only the share ABOVE the idle figure
        out["gpu_shared_idle_gb"] = NR if self.shared_idle is None else self.shared_idle
        out["gpu_shared_peak_gb"] = NR if self.shared_peak is None else self.shared_peak
        out["gpu_shared_own_peak_gb"] = NR if self.own_peak is None else self.own_peak
        # TOOLS-2041 (critic 6aa63c76 b): neither figure is called a spill. The record has no pinned / host-visible buffer sizes (gtm_sampler.ps1:42 subtracts them
        # from the server log; this reader does not see that log), so our own figure still holds those deliberate buffers and says so.
        if self.own_peak is not None:
            out["gpu_shared_over_gb"], out["gpu_shared_over_scope"] = self.own_peak, "own"
            out["gpu_shared_over_basis"] = ("our server's own shared GPU memory at its peak (per process: gputaskman or the Windows GPU counters, our kits\\ server only); "
                                            "includes its pinned / host-visible buffers, which the driver places there on purpose: not a spill figure")
        elif self.shared_peak is not None and self.shared_idle is not None:
            out["gpu_shared_over_gb"], out["gpu_shared_over_scope"] = round(max(self.shared_peak - self.shared_idle, 0.0), 2), "card"
            out["gpu_shared_over_basis"] = "card-wide shared GPU memory at the peak minus the idle figure before our launch (other programs and pinned buffers included)"
        else:
            out["gpu_shared_over_gb"], out["gpu_shared_over_scope"] = NR, NR
            out["gpu_shared_over_basis"] = ("not recorded: no per-process shared figure for our server and no idle shared figure before our launch "
                                            "(a shared figure alone is not a spill)")
        return out


def snapshot_from_gtm_line(d):
    """One line of chain's gtm_sampler.ps1 (.gtm.jsonl) -> the block's fields. A chain item holds several runs: filter the lines by the run's start and end
    time first (env_from_lines)."""
    g = d.get("gputaskman") if isinstance(d.get("gputaskman"), dict) else None
    llama = d.get("llama") or []
    pids = {x.get("pid") for x in llama}
    gc = (d.get("gpu_counters") or {}).get("llama_process_mib") if isinstance(d.get("gpu_counters"), dict) else None
    # TOOLS-2041 (critic 45ee6d86 3, 6aa63c76 a/c): gtm_sampler.ps1:22 lists in gpu_counters.llama_process_mib only llama-server.exe under a kits\ folder (ours); its
    # `llama` list (gtm_sampler.ps1:48) is every llama-server / llama-bench / llama-perplexity on the PC by name. The "own" figure comes ONLY from the kits\ list: with it
    # empty or missing, no own figure is taken and the block falls back to the card-wide figure (labelled, other programs included). The by-name list still says whether a
    # server was up (server_running), which only gates the card-wide peak. Not applied here: the spill stop's listening-port filter (gtm_sampler.ps1:25, LAUNCHER-1685),
    # which drops a kits\ llama-server that owns no listening port (one still starting, or one another tool ran from a kits\ folder); such a server still counts as ours.
    # critic 004a60b9 a: the server's RAM and VRAM rows use the kits\ pids too when the list is there; without it they sum every llama-server by name and say so.
    ours = {x.get("pid") for x in gc or [] if isinstance(x, dict)}
    byname = not ours
    if ours:
        pids = ours
        llama = [x for x in llama if x.get("pid") in ours]
    mine = sum(x.get("ws_gb") or 0 for x in llama)
    total, used = d.get("total_ram_gb"), d.get("used_ram_gb")
    if g and (g.get("system") or {}).get("ram"):
        r = g["system"]["ram"]
        if r.get("total") and r.get("available") is not None:
            total, used = r["total"] / GIB, (r["total"] - r["available"]) / GIB
    rows = [{"pid": x.get("pid"), "name": x.get("name"), "bytes": (x.get("ws_gb") or 0) * GIB} for x in d.get("top_ram") or []]
    if g and (g.get("system") or {}).get("top_ram"):
        rows = [{"pid": x.get("pid"), "name": x.get("name"), "bytes": x.get("rss")} for x in g["system"]["top_ram"]]
    top = top_by_name(rows, pids)
    snap = {"t_s": None, "ram_total_gb": round(total, 2) if isinstance(total, (int, float)) else NR, "ram_used_total_gb": round(used, 2) if isinstance(used, (int, float)) else NR,
            "ram_moe_cache_gb": round(mine, 2) if llama else NR,
            "ram_rest_of_system_gb": round(max(used - mine, 0), 2) if isinstance(used, (int, float)) and llama else NR,
            "top_programs": [[n, gb(b)] for n, b in top] if top else NR, "vram_total_gb": NR, "vram_per_process": NR, "commit_free_gb": NR,
            "source": "gputaskman --json via our PC test runner's gtm_sampler.ps1" if g else "our PC test runner's gtm_sampler.ps1 (no gputaskman data in this line)"}
    snap.update({"t": str(d.get("t") or ""), "gpu_shared_gb": gb((g or {}).get("shared_used")), "server_running": bool(ours or llama),
                 "server_pids_basis": "all llama-server processes" if byname and pids else "our kits\\ servers",
                 "gpu_shared_own_gb": own_shared_gb(g, ours, gc) if ours else NR})      # TOOLS-2041: the card's shared GPU memory and whether our server was up
    if g and g.get("processes") is not None:
        s = env_snapshot(_NoProbe(), pids, g)
        snap.update({"vram_total_gb": s["vram_total_gb"], "vram_per_process": s["vram_per_process"]})
    return snap


class _NoProbe:
    os_name = "none"

    def mem(self): return {"total": None, "available": None}

    def proc(self, pids): return None

    def vram(self, pids): return None, None, None
