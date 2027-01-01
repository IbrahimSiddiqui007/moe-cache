#!/usr/bin/env python3
"""Placement planner. Reads the GGUF header, looks at free VRAM and RAM, and prints the llama-server settings:
how many layers keep their experts on the GPU (--n-cpu-moe), how big the expert cache is, and the warm start settings.
usage: plan.py MODEL.gguf [--ctx 32768] [--kv f16|q8_0] [--mtp] [--vram-gib X] [--ram-gib X] [--profile FILE] [--check NCMOE] [--json]
Constants are calibrated on one machine (the 8 GB-GPU laptop; no separate calibration document exists, CLEANUP-1087): CUDA context + compute buffers ~0.65 GiB, safety margin 1.0 GiB (llama.cpp auto-fit uses 1 GiB), process RAM overhead 3.0 GiB."""
import argparse, glob, json, os, re, subprocess, sys, collections
try:
    import gguf
except ImportError:                      # the built-in reader below does not need the package
    gguf = None
GIB = 2**30


class _Field:
    def __init__(self, v): self.v = v
    def contents(self): return self.v


class _Tensor:
    def __init__(self, name, n_bytes): self.name, self.n_bytes = name, n_bytes


class MiniGGUF:
    """Reads only the header of a GGUF file (metadata and tensor table). It needs no table of quantisation types: a tensor's size is the
    distance to the next tensor's offset, so models that use types newer than the installed python 'gguf' package still plan correctly."""
    SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path):
        import struct
        try:
            self._read(path)
        except (struct.error, ValueError) as e:
            if isinstance(e, ValueError) and "past the end of the file" not in str(e):
                raise
            raise ValueError(f"{path}: truncated header (the file ends inside the GGUF header)") from None

    def _read(self, path):
        import struct, os
        self.fields, self.tensors = {}, []
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF": raise ValueError(f"{path}: not a GGUF file")
            def rd(fmt): n = struct.calcsize(fmt); return struct.unpack(fmt, f.read(n))[0]
            fsize = os.fstat(f.fileno()).st_size
            def skip(n):          # hostile length fields must not allocate (or list) a model-sized buffer: seek over what is not needed
                if n < 0 or n > fsize - f.tell(): raise ValueError(f"{path}: GGUF header length past the end of the file")
                f.seek(n, 1)
            def rstr():
                n = rd("<Q")
                if n > fsize - f.tell(): raise ValueError(f"{path}: GGUF header string of {n} bytes runs past the end of the file")     # truncated (Codex fd421d2c)
                if n > (1 << 24): raise ValueError(f"{path}: GGUF header string of {n} bytes")
                return f.read(n).decode("utf-8", "replace")
            def rval(t):
                if t in self.SCALAR: return rd(self.SCALAR[t])
                if t == 8: return rstr()
                if t == 9:
                    et, n = rd("<I"), rd("<Q")
                    if et in self.SCALAR:
                        fmt = self.SCALAR[et]; sz = struct.calcsize(fmt)
                        if et == 7 or n > (1 << 20):
                            skip(n * sz); return []      # only small numeric arrays (per-layer values) are used
                        if n * sz > fsize - f.tell(): raise ValueError(f"{path}: GGUF header array past the end of the file")
                        return list(struct.unpack("<" + str(n) + fmt[1:], f.read(n * sz)))
                    if et == 8:           # string arrays (the tokenizer) are not used: skip them by walking the lengths in 1 MiB blocks (one read per block, not one seek + one 8-byte read per entry — the LAUNCHER-1186 fix, ported from gguf_plan)
                        pos = f.tell()
                        if n * 8 > fsize - pos:
                            raise ValueError(f"{path}: GGUF header array past the end of the file")
                        buf, base = b"", pos
                        for _ in range(n):
                            if pos + 8 - base > len(buf):
                                f.seek(pos)
                                buf, base = f.read(1 << 20), pos
                                if len(buf) < 8:
                                    raise ValueError(f"{path}: GGUF header array past the end of the file")
                            pos += 8 + struct.unpack_from("<Q", buf, pos - base)[0]
                            if pos > fsize:
                                raise ValueError(f"{path}: GGUF header length past the end of the file")
                        f.seek(pos)
                        return []
                    raise ValueError(f"{path}: GGUF array of type {et}")   # arrays of arrays: no writer makes them; they would recurse
                raise ValueError(f"unknown GGUF value type {t}")
            version, n_tensors, n_kv = rd("<I"), rd("<Q"), rd("<Q")
            if version < 2: raise ValueError("GGUF version 1 is not supported")
            def counted(n, what, least):      # LAUNCHER-1966 (review N2): a count the rest of the file cannot hold is named, not read until the file ends
                if n * least > fsize - f.tell():
                    raise ValueError(f"{path}: truncated header (the file ends inside the GGUF header): it says {n} {what}, more than its {fsize} bytes can hold")
            counted(n_kv, "key/value pairs", 13)          # at least an 8-byte key length, a 4-byte type and a 1-byte value each
            for _ in range(n_kv):
                key = rstr(); t = rd("<I"); self.fields[key] = _Field(rval(t))
            info = []
            counted(n_tensors, "tensors", 24)             # at least an 8-byte name length, the dimension count, the type and the offset each
            for _ in range(n_tensors):
                name = rstr(); nd = rd("<I")
                if nd > 8: raise ValueError(f"{path}: tensor {name!r} has {nd} dimensions")
                skip(8 * nd); rd("<I"); info.append((name, rd("<Q")))
            align = header_int(path, "general.alignment", self.fields["general.alignment"].v, ValueError) if "general.alignment" in self.fields else 32   # a reader error stays a ValueError
            if not (1 <= align <= 1 << 16 and align & (align - 1) == 0): raise ValueError(f"{path}: GGUF alignment {align}")
            data_off = (f.tell() + align - 1) // align * align
            size = os.path.getsize(path) - data_off
        order = sorted(range(len(info)), key=lambda i: info[i][1])
        sizes = {}
        for k, i in enumerate(order):
            end = info[order[k + 1]][1] if k + 1 < len(order) else size
            sizes[i] = max(0, end - info[i][1])
        self.tensors = [_Tensor(info[i][0], sizes[i]) for i in range(len(info))]


def header_int(where, key, v, exc):
    """LAUNCHER-1966: a header number as an int, or `exc` naming the key: a missing key, a value that is not a number, and a float that is not a whole
    number (40.7 was cut to 40 without a word; 40.0 is 40) are refused. The value is shown as repr(), cut at 200 characters."""
    if v is None: raise exc(f"{where}: the header has no {key}: cannot plan this model")
    try:
        if isinstance(v, float) and not v.is_integer(): raise ValueError
        if isinstance(v, bool): raise ValueError            # LAUNCHER-2043: a flag is not a header number (True was read as 1)
        return int(v)
    except (TypeError, ValueError, OverflowError):
        r = repr(v)
        raise exc(f"{where}: the header's {key} is {r[:200] + '...' if len(r) > 200 else r}, not a whole number: cannot plan this model") from None


def open_gguf(path):
    if gguf is not None and not os.environ.get("MOE_PLAN_MINI"):
        try:
            return gguf.GGUFReader(path)
        except Exception:
            pass                          # unknown quantisation type or similar: use the built-in reader
    return MiniGGUF(path)


def detect_shell(environ=None, windows=None):
    """CLEANUP-017: the shell whose syntax the printed environment lines should use: fish when FISH_VERSION is set or $SHELL ends in fish, PowerShell on Windows without a
    POSIX $SHELL (Git Bash / MSYS set one), else bash."""
    environ = os.environ if environ is None else environ
    windows = (os.name == "nt") if windows is None else windows
    sh = os.path.basename(environ.get("SHELL", "")).lower().replace(".exe", "")
    if environ.get("FISH_VERSION") or sh == "fish":
        return "fish"
    if windows and not sh:
        return "powershell"
    return "bash"


def env_lines(env, shell):
    """One line per variable in the syntax of `shell`: export K='V' (bash), set -x K 'V' (fish), $env:K = 'V' (PowerShell); single-quoted so a space or $ in a path is safe."""
    def sq(v, doubled):
        v = str(v)
        return "'" + (v.replace("'", "''") if doubled else v.replace("\\", "\\\\").replace("'", "\\'")) + "'"
    if shell == "fish":
        return [f"set -x {k} {sq(v, False)}" for k, v in env.items()]
    if shell == "powershell":
        return [f"$env:{k} = {sq(v, True)}" for k, v in env.items()]
    return [f"export {k}=" + ("'" + str(v).replace("'", "'\\''") + "'" if re.search(r"[^A-Za-z0-9_@%+=:,./-]", str(v)) else str(v)) for k, v in env.items()]


# LAUNCHER-2043: header sizes that are one number in every layout the KV readers model (head_count and head_count_kv may be per-layer lists)
SCALAR_KV_KEYS = ("embedding_length", "attention.key_length", "attention.value_length", "full_attention_interval", "nextn_predict_layers",
                  "attention.indexer.key_length", "ssm.inner_size", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.conv_kernel")


def _is_list(f):
    try: v = f.contents()
    except Exception: v = f.parts[-1][0]
    return isinstance(v, (list, tuple)) or hasattr(v, "__len__") and not isinstance(v, (str, bytes))


def _compute(a):
    """The placement plan for the namespace `a` (model, ctx, kv, mtp, vram_gib, ram_gib, profile, check). Returns (info dict, the figures the human report prints).
    Raises PlanError with a message for a model it cannot plan."""

    r = open_gguf(a.model)
    def val(key, default=None):
        f = r.fields.get(key)
        if f is None: return default
        try: v = f.contents()
        except Exception: v = f.parts[-1][0]
        if isinstance(v, (list, tuple)) or hasattr(v, "__len__") and not isinstance(v, str): v = max(v) if len(v) else default
        return v
    arch = str(val("general.architecture"))
    def whole(key, v): return header_int(a.model, key, v, PlanError)
    if not val(f"{arch}.expert_count"):        # a dense model has no expert_count key at all (the old int(None) raised TypeError before the check below)
        raise PlanError("no expert tensors (blk.N.ffn_{gate,up,down,gate_up}_exps) found: this does not look like a MoE GGUF")
    n_blocks = whole(f"{arch}.block_count", val(f"{arch}.block_count")); n_exp = whole(f"{arch}.expert_count", val(f"{arch}.expert_count"))
    n_used_v = val(f"{arch}.expert_used_count")
    if n_used_v is None:        # a MoE header without expert_used_count raised int(None) instead of a message
        raise PlanError(f"{a.model}: the header has no {arch}.expert_used_count: cannot plan the experts")
    n_used = whole(f"{arch}.expert_used_count", n_used_v)
    nextn = whole(f"{arch}.nextn_predict_layers", val(f"{arch}.nextn_predict_layers", 0) or 0); n_main = n_blocks - nextn
    if not 0 <= nextn <= n_blocks:      # review N1: more draft layers than blocks read as "not a MoE GGUF"
        raise PlanError(f"{a.model}: the header's {arch}.nextn_predict_layers is {nextn}, outside 0..{arch}.block_count ({n_blocks}): cannot plan this model")
    kv_heads_key = f"{arch}.attention.head_count_kv" if val(f"{arch}.attention.head_count_kv", 0) else f"{arch}.attention.head_count"   # the key the value came from
    kv_heads_v = val(kv_heads_key)
    if kv_heads_v is None:      # a malformed header with neither attention key raised a raw TypeError from int(None); say what is wrong instead
        raise PlanError(f"{a.model}: the header has no {arch}.attention.head_count[_kv]: cannot size the KV cache")
    kv_heads = whole(kv_heads_key, kv_heads_v)
    heads = whole(f"{arch}.attention.head_count", val(f"{arch}.attention.head_count")); embd = whole(f"{arch}.embedding_length", val(f"{arch}.embedding_length"))
    if heads <= 0: raise PlanError(f"{a.model}: the header says {arch}.attention.head_count = {heads}; cannot size the KV cache")
    key_len = whole(f"{arch}.attention.key_length", val(f"{arch}.attention.key_length", embd // heads)); val_len = whole(f"{arch}.attention.value_length", val(f"{arch}.attention.value_length", key_len))
    interval = whole(f"{arch}.full_attention_interval", val(f"{arch}.full_attention_interval", 0) or 0); ssm = val(f"{arch}.ssm.inner_size") is not None
    for _k in ("attention.indexer.key_length", "ssm.inner_size", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.conv_kernel"):
        if val(f"{arch}.{_k}") is not None:       # LAUNCHER-2043: every other size the KV readers use is refused by name too (they answer 'not modelled')
            whole(f"{arch}.{_k}", val(f"{arch}.{_k}"))
    n_attn = n_main // interval if interval else n_main

    def model_parts():
        """gguf_plan.shards (LAUNCHER-2023, Codex review b501df42 #7): the one bounded list of the parts, checked to be files; it refuses a count past
        MAX_SHARDS before building any name (this function built every expected name, then a missing-name list, before the count was capped)."""
        import gguf_plan as _gp
        try:
            return _gp.shards(a.model)
        except _gp.SplitModelError as e:
            raise PlanError(str(e)) from None

    def all_tensors(parts):
        out = []
        for part in parts:
            out += list(r.tensors if part == a.model else open_gguf(part).tensors)
        return out

    parts = model_parts()      # LAUNCHER-1984: a split model with a part missing is not planned over the parts that are there
    tensors = all_tensors(parts)
    # LAUNCHER-1968: a count larger than the file can hold is refused (a 21-digit block_count made the layer walk below run for ever): every block has
    # tensors, and every expert, head and embedding value stores at least one weight, so at least one bit of the files
    bits = 8 * sum(os.path.getsize(part) for part in parts)
    for key, n, cap, what in [(f"{arch}.block_count", n_blocks, len(tensors), f"the model's {len(tensors)} tensors"),
                              (f"{arch}.expert_count", n_exp, bits, f"its {bits // 8} bytes can hold"),
                              (kv_heads_key, kv_heads, bits, f"its {bits // 8} bytes can hold"), (f"{arch}.attention.head_count", heads, bits, f"its {bits // 8} bytes can hold"),
                              (f"{arch}.embedding_length", embd, bits, f"its {bits // 8} bytes can hold")]:
        if n > cap:
            s = str(n)
            raise PlanError(f"{a.model}: the header's {key} is {s[:200] + '...' if len(s) > 200 else s}, more than {what}: cannot plan this model")
    # LAUNCHER-2043: the KV sizes (gguf_plan.kv_bytes and the window, looped, MLA and draft sizes) take only numbers; checked after the size caps above, so a
    # huge count stored as text still gets that message. whole() reads a number stored as text ("16") and val() a list as its largest value: say so by name here
    for _k in SCALAR_KV_KEYS + ("attention.head_count", "attention.head_count_kv"):
        _f = r.fields.get(f"{arch}.{_k}")
        if _f is None: continue
        if _is_list(_f) and _k in SCALAR_KV_KEYS:
            raise PlanError(f"{a.model}: the header's {arch}.{_k} is a list, not a whole number: cannot size the KV cache")
        _v = val(f"{arch}.{_k}")
        if isinstance(_v, str):
            _r = repr(_v)
            raise PlanError(f"{a.model}: the header's {arch}.{_k} is {_r[:200] + '...' if len(_r) > 200 else _r}, a number stored as text: cannot size the KV cache")

    exp_layer = collections.defaultdict(int); core = 0; mtp_core = 0; table = 0
    for t in tensors:
        m = re.match(r"blk\.(\d+)\.", t.name); layer = int(m[1]) if m else -1
        if re.search(r"ffn_(gate_up|gate|up|down)_exps", t.name): exp_layer[layer] += int(t.n_bytes)   # gate_up = fused gate+up tensor (e.g. qwen4exp)
        elif "per_layer_token_embd" in t.name: table += int(t.n_bytes)   # n-gram lookup table (qwen4exp): read from the file when needed, never on the GPU
        elif layer >= n_main: mtp_core += int(t.n_bytes)
        else: core += int(t.n_bytes)
    main_layers = sorted(l for l in exp_layer if 0 <= l < n_main)      # the layers found, in order (a walk of range(n_main) took as long as the header's count)
    if not main_layers: raise PlanError("no expert tensors (blk.N.ffn_{gate,up,down,gate_up}_exps) found: this does not look like a MoE GGUF")
    per_layer = sum(exp_layer[l] for l in main_layers) / len(main_layers)
    mtp_experts = sum(v for l, v in exp_layer.items() if l >= n_main)
    KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
    if a.kv not in KV_BYTES: raise PlanError(f"--kv must be one of {', '.join(KV_BYTES)}")
    kv_elem = KV_BYTES[a.kv]
    kv_bytes = n_attn * a.ctx * kv_heads * (key_len + val_len) * kv_elem
    rs_bytes = 0.2 * GIB if ssm else 0
    fixed = 0.65 * GIB; margin = 1.0 * GIB
    # LAUNCHER-813: the draft context at this context and micro-batch (gguf_plan.mtp_draft_estimate_mib: header KV + h_nextn + compute, never under the old 0.85 GiB)
    mtp_vram = 0
    if a.mtp:
        try:
            import gguf_plan as _gp
            mtp_vram = _gp.mtp_draft_estimate_mib(a.model, a.ctx, int(getattr(a, "ub", None) or 512))[0] * 2**20      # this command passes no -ub: the server default 512
        except Exception:
            mtp_vram = 0.85 * GIB
    gpu_fixed = core + kv_bytes + rs_bytes + fixed + mtp_vram + (mtp_experts + mtp_core if a.mtp else 0)
    def predicted_vram(n_gpu_layers): return gpu_fixed + n_gpu_layers * per_layer

    def smi(q):
        if q == "memory.free":      # LAUNCHER-1752: the shared nvidia-smi reading of this plan (first GPU, MiB), so a plan starts nvidia-smi once
            try:
                import gguf_plan as _gp
                rows = _gp.smi_rows()
                if rows and rows[0]["free"] is not None: return float(rows[0]["free"]) * 2**20
            except Exception: pass
        try: return float(subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL, timeout=5).decode().split()[0]) * 2**20
        except Exception: return None
    def amd_free():
        """free VRAM of the AMD GPU with the most VRAM (amdgpu sysfs); None when there is none. An integrated GPU's BIOS carve-out counts (dedicated, the OS
        cannot use it; e.g. 3 GiB on the Vega 8 of the T7 mini PC); GTT (borrowed system RAM) never does; under 1 GiB of VRAM is skipped."""
        best = None
        for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
            try:
                if open(d + "/vendor", encoding="utf-8").read().strip() != "0x1002": continue
                tot = int(open(d + "/mem_info_vram_total", encoding="utf-8").read()); used = int(open(d + "/mem_info_vram_used", encoding="utf-8").read())
            except Exception: continue
            if tot >= 2**30 and (best is None or tot > best[0]): best = (tot, tot - used)
        return best[1] if best else None
    gpu_name = "NVIDIA"
    free_vram = a.vram_gib * GIB if a.vram_gib is not None else smi("memory.free")
    if free_vram is None and a.vram_gib is None:
        free_vram = amd_free(); gpu_name = "AMD"
    if a.check is not None:
        n_gpu = n_main - a.check
        print(f"{arch}: ncmoe {a.check} ({n_gpu} layers of experts on GPU) predicted VRAM {predicted_vram(n_gpu)/GIB:.2f} GiB (core {core/GIB:.2f}, KV {kv_bytes/GIB:.2f}, state {rs_bytes/GIB:.2f}, fixed {fixed/GIB:.2f}, experts {n_gpu*per_layer/GIB:.2f})"); return None, None      # --check: only that line (plan.py MODEL --check N is the old way to ask what N CPU layers would cost)
    if free_vram is None:
        n_gpu = 0; note = "no NVIDIA or AMD GPU with its own memory found: all experts stay on the CPU (pass --vram-gib to override)"
    else:
        room = free_vram - margin - gpu_fixed
        n_gpu = max(0, min(n_main, int(room // per_layer))); note = "" if room > 0 else "GPU too small even for the core weights: use fewer layers on GPU (-ngl) or a smaller context"
    ncmoe = n_main - n_gpu
    def mem_avail():
        if os.name == "nt":      # Windows has no /proc (found on the MSI Claw): GlobalMemoryStatusEx
            import ctypes
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [(n, ctypes.c_uint64) for n in
                            ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
            m = MS(); m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys
            print("njae: the memory query failed: assuming 8 GiB of free RAM (pass --ram-gib to set it)", file=sys.stderr)
            return 8 * GIB
        # Linux: MemAvailable; a kernel before 3.14 (or a sandbox) has none: its own older estimate MemFree + Buffers + Cached less Shmem (tmpfs and shared
        # memory sit in Cached but cannot be dropped; never under MemFree), said so; an unreadable
        # or empty file: 8 GiB assumed, said so (as Windows' failed query). Never None: the cache sum below would crash on it.
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                kib = {l.split(":")[0]: int(l.split()[1]) for l in f if ":" in l and len(l.split()) >= 2 and l.split()[1].isdigit()}
        except (OSError, ValueError):
            kib = {}
        if "MemAvailable" in kib:
            return kib["MemAvailable"] * 1024
        if "MemFree" in kib:
            est = max(kib["MemFree"], kib["MemFree"] + kib.get("Buffers", 0) + kib.get("Cached", 0) - kib.get("Shmem", 0)) * 1024
            print(f"njae: /proc/meminfo has no MemAvailable: free RAM taken as MemFree + Buffers + Cached - Shmem = {est / GIB:.1f} GiB (pass --ram-gib to set it)", file=sys.stderr)
            return est
        print("njae: /proc/meminfo unreadable or without a free-memory line: assuming 8 GiB of free RAM (pass --ram-gib to set it)", file=sys.stderr)
        return 8 * GIB
    ram = a.ram_gib * GIB if a.ram_gib is not None else mem_avail()
    cpu_experts = ncmoe * per_layer + (mtp_experts if a.mtp else 0)
    cache = max(1.0 * GIB, min(cpu_experts * 1.02, ram - 3.0 * GIB))
    fits = cache >= cpu_experts
    frac = 0.9 if fits else 0.7
    cmd = ["llama-server", "-m", a.model, "-ngl", "99", "--n-cpu-moe", str(ncmoe), "-c", str(a.ctx), "-ctk", a.kv, "-ctv", a.kv, "-fa", "on", "--load-mode", "mmap", "--no-warmup"]
    if a.mtp: cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    usage = a.profile or os.path.expanduser("~/.cache/moe-cache/" + os.path.basename(a.model) + ".usage")
    # the plugin sizes itself from the memory limit (MOE_CACHE_SIZE_GIB=auto); it learns from use and warm-starts the next run
    env = {"MOE_CACHE_SIZE_GIB": "auto", "MOE_CACHE_GGUF": a.model, "MOE_CACHE_PROFILE": usage, "MOE_CACHE_STATS": "1"}
    if a.ram_gib is not None: env["MOE_CACHE_RAM_GIB"] = str(a.ram_gib)
    info = dict(arch=arch, layers=n_main, experts=n_exp, used=n_used, expert_MB=per_layer / n_exp / 1e6, gpu_expert_layers=n_gpu, n_cpu_moe=ncmoe,
                predicted_vram_GiB=predicted_vram(n_gpu) / GIB, free_vram_GiB=(free_vram or 0) / GIB, cpu_experts_GiB=cpu_experts / GIB, ram_available_GiB=ram / GIB,
                cache_GiB=cache / GIB, cache_holds_all_cpu_experts=fits, note=note, env=env, command=cmd)
    shown = dict(arch=arch, n_main=n_main, n_exp=n_exp, n_used=n_used, per_layer=per_layer, core=core, kv_bytes=kv_bytes, table=table, free_vram=free_vram, n_gpu=n_gpu,
                 predicted_vram=predicted_vram, ram=ram, cache=cache, cpu_experts=cpu_experts, fits=fits, note=note, env=env, cmd=cmd)
    return info, shown


class PlanError(Exception):
    """A model the planner cannot plan (not a MoE GGUF, a header it cannot size the KV cache from, a bad --kv): the message is for the user."""


def plan_info(model, ctx=32768, kv="f16", mtp=False, vram_gib=None, ram_gib=None, profile=None):
    """ENGINE-029: the planner's answer as the dict `plan.py --json` prints, computed in this process (the launcher no longer starts a second Python for it).
    Raises PlanError (or the reader's own ValueError / OSError) for a model it cannot read."""
    ns = argparse.Namespace(model=model, ctx=ctx, kv=kv, mtp=mtp, vram_gib=vram_gib, ram_gib=ram_gib, profile=profile, check=None, json=True, shell="auto")
    info, _ = _compute(ns)
    return json.loads(json.dumps(info))          # plain JSON types, exactly what the --json output carries


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--ctx", type=int, default=32768); ap.add_argument("--kv", default="f16")
    ap.add_argument("--mtp", action="store_true"); ap.add_argument("--vram-gib", type=float); ap.add_argument("--ram-gib", type=float)
    ap.add_argument("--profile"); ap.add_argument("--check", type=int); ap.add_argument("--json", action="store_true")
    ap.add_argument("--shell", choices=["auto", "bash", "fish", "powershell"], default="auto", help="syntax of the environment lines printed (auto: fish when you run fish, PowerShell on Windows, else bash)")
    a = ap.parse_args(argv)

    try:
        info, v = _compute(a)
    except PlanError as e:
        sys.exit(str(e))
    if info is None:
        return
    arch, n_main, n_exp, n_used, per_layer, core, kv_bytes, table = v["arch"], v["n_main"], v["n_exp"], v["n_used"], v["per_layer"], v["core"], v["kv_bytes"], v["table"]
    free_vram, n_gpu, predicted_vram, ram, cache, cpu_experts, fits, note, env, cmd = (v[k] for k in ("free_vram", "n_gpu", "predicted_vram", "ram", "cache", "cpu_experts", "fits", "note", "env", "cmd"))
    if a.json: print(json.dumps(info, indent=1))
    else:
        print(f"{arch}: {n_main} layers x {n_exp} experts (top-{n_used}), {per_layer/n_exp/1e6:.2f} MB/expert, experts {n_main*per_layer/GIB:.1f} GiB, core {core/GIB:.2f} GiB, KV@{a.ctx} {kv_bytes/GIB:.2f} GiB" + (f", n-gram table {table/GIB:.1f} GiB (stays in the file)" if table else ""))
        print(f"GPU: free {free_vram/GIB:.2f} GiB -> {n_gpu} layers of experts on the GPU (predicted use {predicted_vram(n_gpu)/GIB:.2f} GiB)" if free_vram else "GPU: none")
        print(f"RAM: available {ram/GIB:.1f} GiB -> expert cache {cache/GIB:.1f} GiB ({'holds every CPU expert' if fits else 'partial: ' + format(cache/cpu_experts*100, '.0f') + '% of CPU experts'})")
        if note: print("NOTE:", note)
        print("\n" + "\n".join(env_lines(env, detect_shell() if a.shell == "auto" else a.shell)) + "\n(plus LD_PRELOAD / GGML_BACKEND_PATH for the plugin: easier with bin/moe-cache-server)\n" + " ".join(cmd))


if __name__ == "__main__":
    main()
