"""Every load is a measurement (planner map fix 1, LAUNCHER-1177): llama-server's own buffer lines from the last real load, parsed from its log and
stored per machine + llama.cpp build + model (+ context, micro-batch and KV type for the buffers that depend on them). The GPU plan (gguf_plan.tune)
uses them instead of our tables; with no load recorded it falls back to the tables and says so (source "constant" in the plan file).

What llama-server prints (checked on the laptop logs of 2026-11-13 / 2026-11-15, a llama.cpp build of 2026-11):
  - at the default verbosity (3): NO buffer lines; only when a load fails, the size it could not allocate
    ("allocating 788.02 MiB on device 0: cudaMalloc failed" inside graph_reserve = the compute buffer);
  - at verbosity 4 (-lv 4, or LLAMA_ARG_LOG_VERBOSITY=4): "CUDA0 model buffer size = 5116.81 MiB", "CUDA0 KV buffer size", "CUDA0 RS buffer size",
    "CUDA0 compute buffer size", and a memory breakdown table at load (llama's own projection, with the device's total and free memory) and at exit
    ("| - CUDA0 (RTX 4060 Laptop GPU) | 7857 = 983 + (6668 = 5116 + 891 + 660) + 205 |": total = free + (self = model + context + compute) + unaccounted).
The launcher raises the verbosity to 4 through the environment for its own loads (the command stays the same) and hides the extra lines from the
terminal (bin/moe_cache.py: extra_log_line); NJAE_LOAD_RECORD=0 turns all of this off.

Stored (one JSON file, <cache dir>/loads.json, newest 400 entries per kind):
  weights  [machine, build, model, mtp]                  -> non_expert_mib: the model's GPU weights minus the expert layers placed there (does not depend on the context; with MTP on llama.cpp also loads the NextN layer, so the MTP loads have their own entry)
  buffers  [machine, build, model, ctx, ub, kv]          -> compute_mib (also from a failed load's size), context_mib (KV + recurrent state)
  overhead [machine, build, engine, mtp, free_source]    -> gap_mib: what the free figure the plan used overstates the memory llama.cpp can fill
                                                            (driver total vs CUDA total, CUDA context, growth after load); the key carries where the free figure came
                                                            from, because the gap of nvidia-smi's figure is not the gap of llama-server's or the room figure (follow-up 3)
  drafts   [machine, build, model, ctx, ub, kv]          -> draft_mib: the MTP draft context's own buffers (KV + recurrent state + compute + any weights), told apart from
                                                            the target's by the line "creating MTP draft context" llama-server prints between the two (follow-up 1)
  cachefail [machine, build, model, ctx, kv, engine]     -> fail_mib: the smallest llama.cpp GPU expert cache the launcher chose that failed to load for lack of GPU memory
                                                            (LAUNCHER-1200), with the free figure then; the next start shrinks the cache below it or skips it
  edges    [machine, build, model, ctx, ub, kv, engine, mtp] -> fail_ncmoe: the highest --n-cpu-moe whose load failed for lack of GPU memory (any lower value fails too),
                                                            with the free figure then; the auto-tune walk does not load a value it knows fails (follow-up 7)
The GPU identity (machine) carries the driver version, so a new driver measures anew (follow-up 6).
"""
import contextlib
import hashlib
import json
import os
import re
import sys
import threading
import time

KEEP = 400
GROWTH_CAP_MIB = 512        # growth after load counted at most (laptop 35B: 79 MiB of CUDA work buffers); more is other programs growing over a long run, not this server
EDGE_MAX_AGE_DAYS = 30
FILE_NAME = "loads.json"
SCHEMA = 1
KINDS = ("weights", "buffers", "overhead", "drafts", "edges", "cachefail", "served")
_LOCK = threading.Lock()


def _flock(fd, lock):
    """Take (lock) or release the cross-process advisory lock on an fd: fcntl.flock on POSIX, msvcrt.locking on the first byte on Windows. Raises OSError."""
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK if lock else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, (fcntl.LOCK_EX | fcntl.LOCK_NB) if lock else fcntl.LOCK_UN)


@contextlib.contextmanager
def _store_lock(cache_dir):
    """The writers' read-modify-write guard: the thread lock, plus a cross-process advisory lock on <cache_dir>/loads.json.lock (two launcher processes would
    otherwise lose each other's entries). Never raises and never blocks for ever: a lock file that cannot be opened, or 10 s of waiting, goes on without the
    file lock (the thread lock still serialises the process)."""
    with _LOCK:
        f, locked = None, False
        try:
            os.makedirs(cache_dir, exist_ok=True)
            f = open(os.path.join(cache_dir, FILE_NAME + ".lock"), "a+", encoding="utf-8")
            deadline = time.monotonic() + 10.0
            while True:
                try:
                    _flock(f.fileno(), True)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.05)
        except OSError:
            pass                                    # no lock file: proceed without it (the thread lock still holds)
        try:
            yield
        finally:
            if f is not None:
                try:
                    if locked:
                        _flock(f.fileno(), False)
                except OSError:
                    pass
                f.close()


_NUM = r"([0-9]+(?:\.[0-9]+)?)"
_DEV = r"((?:CUDA|ROCm|Vulkan|SYCL|Metal|MUSA|CANN|OpenCL)[0-9]*)"
MODEL_RE = re.compile(r"load_tensors:\s+" + _DEV + r" model buffer size\s*=\s*" + _NUM + r" MiB")
KV_RE = re.compile(r"llama_kv_cache:\s+" + _DEV + r" KV buffer size\s*=\s*" + _NUM + r" MiB")
RS_RE = re.compile(r"llama_memory_recurrent:\s+" + _DEV + r" RS buffer size\s*=\s*" + _NUM + r" MiB")
COMPUTE_RE = re.compile(r"sched_reserve:\s+" + _DEV + r" compute buffer size\s*=\s*" + _NUM + r" MiB")
# | - CUDA0 (RTX 4060 Laptop GPU) |  7857 = 983 + (6668 =  5116 +     891 +     660) +         205 |
BREAKDOWN_RE = re.compile(r"memory_breakdown_print: \|\s+- " + _DEV + r"[^|]*\|\s*([0-9]+)\s*=\s*([0-9]+)\s*\+\s*\(\s*([0-9]+)\s*=\s*([0-9]+)\s*\+\s*([0-9]+)\s*\+\s*([0-9]+)\s*\)\s*\+\s*(-?[0-9]+)\s*\|")
MTP_DRAFT_RE = re.compile(r"creating MTP draft context")
# LAUNCHER-1433 (drafting-1 2026-12-09): the draft context's own lines end where llama-server sets up the slots and the speculative driver; the target's
# compute buffer is reserved again at the first request, which the old parse (draft section never ended, compute = max per device) counted as the draft's:
# 891.7 MiB = 64 + 16 + the target's 811.7, for a draft of 370.5 MiB at a 512 draft micro-batch (our laptop, Qwen4-35B-A3B Q4_K_M, 32k)
DRAFT_PARSE = 3          # drafts entries parsed with the draft section ended at the speculative-implementation line (LAUNCHER-1433, 2026-12-09); 3: a compute buffer the draft shares with the target is not counted (LAUNCHER-1635)
# LAUNCHER-1635 (12-22, laptop RTX 4060, Qwen4-35B-A3B UD-IQ3_XXS, 8k, llama.cpp b13565): newer llama.cpp lets the MTP draft context use the target's compute buffers
# (src/llama-context.cpp sched_shared_parent) and logs this line; the draft then prints the target's compute size (427.06 MiB) though it adds none: the parse that counted
# it recorded 511.2 MiB for a draft of 84 (KV 16 + 4, h_nextn 64.12; the memory breakdown counted the compute once). Our GPU expert cache's borrow turns the sharing off
DRAFT_SHARE_RE = re.compile(r"sharing the compute buffers of the parent context")
# after the end line the draft's compute is reserved once more (same size) and lands in the target's compute, which keeps the per-device max: harmless while
# the target's -ub is at least the draft's (the launcher's 512 draft vs -ub 512-2048)
DRAFT_END_RE = re.compile(r"adding speculative implementation|load_model: initializing")
HNEXTN_RE = re.compile(r"(\S+) h_nextn buffer size =\s*([\d.]+) MiB")       # the MTP path's hidden-state rows on the device: the draft's memory
# LAUNCHER-1716: llama.cpp's pinned host buffers ("Vulkan_Host compute buffer size", "CUDA_Host  output buffer size", ...): memory of the GPU device's host buffer
# type, which Windows counts as the process's "Shared GPU memory". A spill check that reads that counter subtracts them (host_pinned_line).
HOST_BUF_RE = re.compile(r"\b(\w+?)_Host\s+(model|output|compute) buffer size\s*=\s*" + _NUM + r" MiB")


# LAUNCHER-1716 N1 (critic 28d12a42): said at ready when the log has no pinned host buffer line, so a reader never takes a missing line for 0 (TOOLS-1721)
HOST_NONE_LINE = "njae: pinned host buffers (llama.cpp): 0.00 MiB (none in this log's buffer lines)"
HOST_UNKNOWN_LINE = ("njae: pinned host buffers (llama.cpp): not known: llama-server printed no buffer sizes (a log level or log flags of yours, or another build); "
                     "the GPU's shared memory may include pinned host memory")


def host_pinned_ready_line(lines, any_buffer):
    """-> the line said at ready: the sum (host_pinned_line), else 0 when the log printed other buffer sizes (none pinned), else not known."""
    return host_pinned_line(lines) or (HOST_NONE_LINE if any_buffer else HOST_UNKNOWN_LINE)


def host_pinned_line(lines):
    """LAUNCHER-1716: one line with the sum of llama.cpp's pinned host buffers in lines (str or bytes), by kind, or None when the log has none
    (a log below verbosity 4 prints no buffer sizes). Text fixed for chainkit's spill tool (TOOLS-1721): "njae: pinned host buffers (llama.cpp): <total> MiB (...)"."""
    by, devs = {}, []
    for ln in lines:
        if isinstance(ln, bytes):
            ln = ln.decode("utf-8", "replace")
        m = HOST_BUF_RE.search(ln)
        if m:
            by[m.group(2)] = by.get(m.group(2), 0.0) + float(m.group(3))
            if m.group(1) not in devs:
                devs.append(m.group(1))
    if not by:
        return None
    parts = " + ".join(f"{k} {by[k]:.2f}" for k in ("compute", "output", "model") if k in by)
    return f"njae: pinned host buffers (llama.cpp): {sum(by.values()):.2f} MiB ({'/'.join(d + '_Host' for d in devs)} {parts})"
OOM_ALLOC_RE = re.compile(r"allocating " + _NUM + r" MiB on device ([0-9]+): \w+ failed")
# Vulkan / HIP / CUDA-style out-of-memory lines that do not match OOM_ALLOC_RE (Vulkan and HIP errors, and CUDA's plain "out of memory")
VK_OOM_RE = re.compile(r"ggml_vulkan: (?:Device memory allocation of size [0-9]+ failed|vk::Device::allocateMemory: ErrorOutOfDeviceMemory)"
                       r"|unable to allocate Vulkan[0-9]* buffer|failed to allocate Vulkan[0-9]* compute buffer|hipMalloc failed|CUDA error: out of memory", re.I)
COMPUTE_FAIL_RE = re.compile(r"failed to allocate compute|graph_reserve: failed to allocate")
NCTX_RE = re.compile(r"llama_context: n_ctx\s*=\s*([0-9]+)")
NUB_RE = re.compile(r"llama_context: n_ubatch\s*=\s*([0-9]+)")
KVTYPE_RE = re.compile(r"llama_kv_cache: size =.*K \((\w+)\).*V \((\w+)\)")
LOG_LINE_RE = re.compile(r"^\s*[0-9.]+ ([DIWE]) (\S+)")
ERROR_LINE_RE = re.compile(r"error|fail|abort|assert|out of memory|exception|terminate|segmentation", re.I)
# LAUNCHER-1810 (rule 8): a program's own warning printed without the log prefix ("ggml_vulkan: WARNING: ...", "WARNING: ...", a patch's raw line): it starts
# with a name and a colon, or with warn after nothing, "[", "(", "***" or "!!!" ("[WARN] ...", "*** WARNING: ...", "(warning) ...", "DeprecationWarning: ..."),
# and says warn / deprecated / cannot / could not / not found / unsupported / not supported. Such a line always shows, even right after a hidden
# verbosity-4 line. The start rule keeps the chat-template dump (free text after "example_format:", lines starting with "<" or "{") hidden.
RAW_WARN_RE = re.compile(r"^\s*(?:[A-Za-z_][\w.\-]*:|warn|\[\s*warn|\*{2,}\s*warn|!{2,}\s*warn|\(\s*warn)", re.I)
RAW_WARN_WORDS_RE = re.compile(r"warn(?:ing)?\b|\bdeprecat|\bcannot\b|\bcould not\b|\bnot found\b|\bunsupported\b|\bnot supported\b", re.I)


# tagged info lines that llama-server prints only at verbosity 4 ((tag, function) as the log shows them; laptop logs of 2026-11-13 / 2026-11-15, verbosity 3 vs 4)
LV4_ONLY = {("cmn", "common_conte"), ("cmn", "common_fit_a"), ("cmn", "common_init_"), ("slot", "create_check"), ("slot", "init_sampler"), ("slot", "load_model"),
            ("slot", "operator()"), ("slot", "process_sing"), ("slot", "prompt_clear"), ("spec", "common_specu"), ("srv", "get_availabl"), ("srv", "init"),
            ("srv", "init_listene"), ("srv", "load"), ("srv", "prompt_save"), ("srv", "server_prepa"), ("srv", "server_strea"), ("srv", "update"), ("srv", "update_slots")}
LV4_ONLY_TEXT = ("- skipping, slot is empty", "- checking sim", "sampler chain:", "sampler params:", "common_param: device_info", "common_param:   - ",
                 "common_param: system_info", "load_model: local path")
TAGGED_RE = re.compile(r"^\s*[0-9.]+ ([DIWE]) (\S+)\s+(\S+)")


def extra_log_line(line):
    """True for a line llama-server prints only at verbosity 4: an info or debug line of the library itself ("I load_tensors: ..."), or one of the tagged
    server lines in LV4_ONLY. The tagged lines verbosity 3 shows ("I srv  load_model: ...", "I slot print_timing ...") stay. Warnings and errors are never extra."""
    m = LOG_LINE_RE.match(line)
    if not m:
        return False
    if m.group(1) == "D" or (m.group(1) == "I" and m.group(2).endswith(":")):
        return True
    t = TAGGED_RE.match(line)
    return bool(t) and t.group(1) == "I" and ((t.group(2), t.group(3).rstrip(":")) in LV4_ONLY or any(x in line for x in LV4_ONLY_TEXT))


class LineFilter:
    """Which lines to show when the launcher raised the verbosity: extra_log_line, and lines without the log prefix that continue a hidden line (the chat
    template dump after "srv init: ... example_format:"). Plugin lines ("njae: ...") and continuations of shown lines always show, and so do errors and
    raw warnings without the prefix (ERROR_LINE_RE, RAW_WARN_RE; LAUNCHER-1810)."""
    def __init__(self):
        self.last_hidden = False

    def show(self, line):
        if ERROR_LINE_RE.search(line):
            return True                      # an error, abort or failed allocation always shows (ggml_abort and Vulkan errors print without the prefix)
        if LOG_LINE_RE.match(line):
            self.last_hidden = extra_log_line(line)
            return not self.last_hidden
        if line.lstrip().startswith(("moe-cache", "njae")):
            return True
        if line.lstrip().startswith(("ggml-cpu: IQ AVX-512", "ggml-cpu: GGML_IQ_AVX512")):
            return True                      # ENGINE-1569 (R22): llama.cpp's own line for patch 0108 (on / off / not available) has no log prefix and can follow a hidden line
        if RAW_WARN_RE.match(line) and RAW_WARN_WORDS_RE.search(line):
            return True                      # LAUNCHER-1810: a raw warning (no log prefix) always shows; the hidden block it follows stays hidden
        return not self.last_hidden


def parse_log(lines):
    """The GPU figures of one load (MiB) from llama-server's log lines. Returns a dict with any of:
    device, model_mib, kv_mib, rs_mib, compute_mib, context_mib, total_mib, free_start_mib, free_end_mib, unaccounted_mib, failed_compute_mib, n_ctx, n_ubatch, kv_type,
    oom (a GPU allocation failed), mtp_draft (the load made an MTP draft context), draft_mib (that context's buffers, on the same device);
    {} when nothing was found. With more than one GPU only the one holding the most model weights counts. With MTP the target's figures are the lines before
    "creating MTP draft context" and the draft's the lines after it; the memory tables hold both, so they are not used for the target's buffers."""
    models, kv, rs, comp, bds = {}, {}, {}, {}, []
    d_models, d_kv, d_rs, d_comp = {}, {}, {}, {}
    out = {}
    pending_oom = None
    draft = False
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        if MTP_DRAFT_RE.search(line):
            draft = True
            out["mtp_draft"] = True
            continue
        if draft and DRAFT_SHARE_RE.search(line):
            out["draft_compute_shared"] = True               # LAUNCHER-1635: the draft's compute lines below are the target's buffers
            continue
        if draft and DRAFT_END_RE.search(line):
            draft = False                                    # the target's lines again
            out["draft_ended"] = True
            continue
        m = HNEXTN_RE.search(line)
        if m:
            out["mtp_draft"] = True                          # the MTP path's rows: only an MTP load prints them
            d_kv[m.group(1)] = d_kv.get(m.group(1), 0.0) + float(m.group(2))
            continue
        mm, mk, mr, mc = (d_models, d_kv, d_rs, d_comp) if draft else (models, kv, rs, comp)
        m = MODEL_RE.search(line)
        if m:
            mm[m.group(1)] = mm.get(m.group(1), 0.0) + float(m.group(2))
            continue
        m = KV_RE.search(line)
        if m:
            mk[m.group(1)] = mk.get(m.group(1), 0.0) + float(m.group(2))
            continue
        m = RS_RE.search(line)
        if m:
            mr[m.group(1)] = mr.get(m.group(1), 0.0) + float(m.group(2))
            continue
        m = COMPUTE_RE.search(line)
        if m:
            mc[m.group(1)] = max(mc.get(m.group(1), 0.0), float(m.group(2)))
            continue
        m = BREAKDOWN_RE.search(line)
        if m:
            bds.append({"device": m.group(1), "total": int(m.group(2)), "free": int(m.group(3)), "self": int(m.group(4)), "model": int(m.group(5)),
                        "context": int(m.group(6)), "compute": int(m.group(7)), "unaccounted": int(m.group(8))})
            continue
        m = OOM_ALLOC_RE.search(line)
        if m:
            pending_oom = float(m.group(1))
            out["oom"] = True
            continue
        if VK_OOM_RE.search(line):
            out["oom"] = True               # Vulkan / HIP / plain-CUDA out-of-memory: no size to keep, the line may hold other info
        if pending_oom is not None and COMPUTE_FAIL_RE.search(line):
            out["failed_compute_mib"] = pending_oom          # the failed allocation was the compute buffer (a model buffer fails in load_tensors)
            pending_oom = None
            continue
        if draft:
            m = NUB_RE.search(line)
            if m:
                out["draft_n_ubatch"] = int(m.group(1))      # LAUNCHER-1480: the draft's own micro-batch (its size is stored for it, never for the target's)
            continue                                         # the draft context's own n_ctx / n_ubatch / KV type are not the target's
        for rx, key in ((NCTX_RE, "n_ctx"), (NUB_RE, "n_ubatch")):
            m = rx.search(line)
            if m:
                out[key] = int(m.group(1))
        m = KVTYPE_RE.search(line)
        if m:
            out["kv_type"] = f"{m.group(1)}/{m.group(2)}"
    devs = set(models) | {b["device"] for b in bds} | set(comp)
    if not devs:
        return out
    dev = max(devs, key=lambda d: (models.get(d, 0.0), max([b["model"] for b in bds if b["device"] == d] or [0])))
    out["device"] = dev
    if dev in models:
        out["model_mib"] = round(models[dev], 2)
    if dev in kv:
        out["kv_mib"] = round(kv[dev], 2)
    if dev in rs:
        out["rs_mib"] = round(rs[dev], 2)
    if dev in comp:
        out["compute_mib"] = round(comp[dev], 2)
    if dev in kv or dev in rs:
        out["context_mib"] = round(kv.get(dev, 0.0) + rs.get(dev, 0.0), 2)
    shared = out.get("draft_compute_shared", False)
    dsum = sum(x.get(dev, 0.0) for x in ((d_models, d_kv, d_rs) if shared else (d_models, d_kv, d_rs, d_comp)))
    if shared and dev in d_comp:
        out["draft_shared_compute_mib"] = round(d_comp[dev], 2)      # what the draft needs on its own when the sharing is off (a plan with the GPU expert cache)
    # critic 47a21bb3: a draft section that never reached its end line (another build or model logging in another order, or a load that failed first)
    # may hold the target's later lines (the old 891.7 MiB bug): no draft figure then; entries() also keeps no buffers for such an MTP log
    if dsum > 0 and out.get("draft_ended"):
        out["draft_mib"] = round(dsum, 2)
    mine = [b for b in bds if b["device"] == dev]
    if mine:
        first, last = mine[0], mine[-1]
        out["total_mib"] = last["total"]
        out["free_start_mib"] = first["free"]            # printed while loading: the device's free memory before the weights (this process's context is already made)
        if len(mine) > 1:                                # the second table is printed at exit: what was really held
            out["free_end_mib"] = last["free"]
            out["unaccounted_mib"] = last["unaccounted"]
        if not out.get("mtp_draft"):                     # with a draft context the tables add the draft's buffers to the target's
            out.setdefault("model_mib", float(last["model"]))
            out.setdefault("context_mib", float(last["context"]))
            out.setdefault("compute_mib", float(last["compute"]))
    return out


def build_id(llama_server):
    """Which llama.cpp build: the llama-server program and the llama / ggml libraries next to it (names and contents, content_id), hashed; "" when the
    program cannot be found. A rebuilt or updated llama.cpp gets a new id, so its loads are measured anew; the same files copied again (a kit unpacked anew, an
    update that reinstalls the same build) keep the id (LAUNCHER-1251: the id was built from modification times, so every copy measured and tuned again)."""
    import shutil
    try:
        p = llama_server if os.path.isfile(llama_server or "") else shutil.which(llama_server or "")
        if not p:
            return ""
        p = os.path.realpath(p)
        d = os.path.dirname(p)
        parts = [os.path.basename(p), content_id(p)]
        for n in sorted(os.listdir(d)):
            low = n.lower()
            if (low.startswith(("libllama", "libggml", "llama", "ggml")) and (".so" in low or low.endswith((".dll", ".dylib")))):
                parts += [n, content_id(os.path.join(d, n))]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
    except OSError:
        return ""


def model_id(path):
    """The model file (name, size and a content sample, content_id); "" when unreadable. A copied model keeps its id (LAUNCHER-1251)."""
    try:
        return f"{os.path.basename(path)}:{os.path.getsize(path)}:{content_id(path)}"
    except (OSError, TypeError):
        return ""


FULL_HASH_MAX = 256 * 2**20     # files up to this size are hashed whole (llama-server, most ggml libraries: well under 0.2 s); bigger ones (models, a CUDA library) are sampled
SAMPLE = 4 * 2**20              # sampled: the first and last 4 MiB and 1 MiB from each eighth (a GGUF's first MiBs hold all its metadata and the tensor table)
_CONTENT_MEMO = {}


def content_id(path):
    """A content fingerprint of a file: sha256 (16 hex) of the whole file up to FULL_HASH_MAX, else of its size and samples. Unlike the modification time it survives
    a copy, an unzip or a reinstall of the same bytes. Memoised in the process by (path, size, mtime) so one launch hashes each file once."""
    st = os.stat(path)
    memo_key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    got = _CONTENT_MEMO.get(memo_key)
    if got:
        return got
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if st.st_size <= FULL_HASH_MAX:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        else:
            h.update(str(st.st_size).encode())
            offs = [0] + [st.st_size * i // 8 for i in range(1, 8)] + [max(0, st.st_size - SAMPLE)]
            for i, off in enumerate(offs):
                f.seek(off)
                h.update(f.read(SAMPLE if i in (0, len(offs) - 1) else 1 << 20))
    got = h.hexdigest()[:16]
    _CONTENT_MEMO[memo_key] = got
    return got


def store_path(cache_dir):
    return os.path.join(cache_dir, FILE_NAME)


def _read(cache_dir):
    try:
        with open(store_path(cache_dir), encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and d.get("schema") == SCHEMA:
            for k in KINDS:
                if not isinstance(d.get(k), dict):
                    d[k] = {}
            return d
    except (OSError, ValueError):
        pass
    return {"schema": SCHEMA, **{k: {} for k in KINDS}}


def _key(*parts):
    return json.dumps(list(parts))


def kv_name(kv):
    """One text for a KV type as the planner holds it: False / True (q8_0) / "q4_0" / a (K, V) pair."""
    if isinstance(kv, (tuple, list)):
        return f"{kv[0]}/{kv[1]}"
    if kv is True:
        return "q8_0/q8_0"
    if not kv:
        return "f16/f16"
    return f"{kv}/{kv}"


OTHER_BUILD_MARGIN_FRAC, OTHER_BUILD_MARGIN_MIB = 0.10, 256.0      # LAUNCHER-1521: a compute buffer taken from another build of the same llama.cpp base tag gets max(10 %, 256 MiB) on top


# LAUNCHER-1592 (R22, PC 2026-12-20, Qwen4-35B-A3B UD-Q4_K_M 64k): the kit that added patch 0108 (CPU-only IQ AVX-512 kernels, no Vulkan code) planned its FIRST start from the previous
# kit's recorded compute buffer + 10 % (2775.78 + 277.6 = 3053 MiB) and its second start from its own load (2775.78 MiB measured on both builds), so the two starts planned 32 and 31 CPU
# layers. A patch in this set cannot change a GPU compute buffer, so a build that differs from the recorded one only by these gets no margin. Only evidence-backed entries belong here.
COMPUTE_NEUTRAL_PATCHES = frozenset({"0108"})
# Codex ac112b91 (4): the reviewed content of each neutral patch (first 16 hex of the sha256 of the patch file at review time, 2026-12-20). A kit whose 0108 has other content (or no digest) gets no exemption.
NEUTRAL_PATCH_DIGESTS = {"0108": "eb8f96b720343d58"}


def patch_list_ok(x):
    """A recorded or read patch list: a non-empty list / tuple / set of UNIQUE four-digit strings; anything else (an int, a string, duplicates, a malformed cache entry) is "unknown"."""
    if not isinstance(x, (list, tuple, set, frozenset)) or not x:
        return False
    if not all(isinstance(c, str) and ((len(c) == 4 and c.isdigit()) or re.fullmatch(r"[hn][0-9a-f]{16}", c)) for c in x):
        return False
    return len(set(x)) == len(x) and any(len(c) == 4 and c.isdigit() for c in x)      # critic-fable-1 L2: a list of only hash tokens is not a patch list


def neutral_patch_diff(patches, other_patches):
    """The patch numbers that differ between two builds when BOTH lists are known and valid, and the difference is not empty and made only of COMPUTE_NEUTRAL_PATCHES; else None.
    Identical lists give None (two different binaries with the same patch numbers can still differ in GPU code or build settings: Codex f77b6761 H1)."""
    if not (patch_list_ok(patches) and patch_list_ok(other_patches)):
        return None
    # critic-opus-20 M1: patch NUMBERS do not bind patch CONTENT (patch files are edited in place). Each list carries "h<16 hex>", the hash of the content of every patch except the neutral ones
    # (read from the kit's PATCHES-moe-cache.txt second line, checked against the build's own manifest): no equal hash on both sides = no exemption.
    hs = [c for c in patches if c.startswith("h")], [c for c in other_patches if c.startswith("h")]
    if len(hs[0]) != 1 or hs[0] != hs[1]:
        return None
    diff = {c for c in set(patches) ^ set(other_patches) if not c.startswith("n")}
    if not diff or not diff <= COMPUTE_NEUTRAL_PATCHES:
        return None
    for c in diff:           # the side that has the neutral patch must carry the digest of the reviewed content ("n<16 hex>" from the kit note's third line)
        side = patches if c in patches else other_patches
        if "n" + NEUTRAL_PATCH_DIGESTS.get(c, "") not in side:
            return None
    return sorted(diff)


def other_build_margin(mib, patches=None, other_patches=None):
    """max(10 %, 256 MiB), or 0 when neutral_patch_diff() says the two builds differ only by compute-neutral patches (an unknown, invalid or identical list keeps the margin)."""
    if neutral_patch_diff(patches, other_patches):
        return 0.0
    return max(mib * OTHER_BUILD_MARGIN_FRAC, OTHER_BUILD_MARGIN_MIB)


FIT_BAND = (0.8, 1.25)       # LAUNCHER-1592 B': a fit-figure ratio outside this band is not trusted (today's margin stays)
FIT_EQUAL = 0.01             # equal within 1 %: the donor's real load is used as it is
FIT_FLOOR = 0.99             # never below the donor's real figure x 0.99


def fit_rule(raw, fit_then, fit_now, recipe_then=None, recipe_now=None):
    """LAUNCHER-1592 B' (owner box E-176): what to do with another build's real compute buffer `raw` when both builds' llama-fit-params figures are known.
    fit_then = this recipe's figure stored beside the donor's load, fit_now = the same recipe run with THIS build's tool just now. A bias-cancelling ratio: the tool's figure is
    never used as a size. Returns (margin_mib_or_None, text): None = no verdict, keep today's margin (max of 10 % and 256 MiB) and say why."""
    for v, nm in ((fit_then, "the donor's load has no fit figure stored"), (fit_now, "this build's llama-fit-params gave no figure")):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
            return None, nm
    if recipe_then != recipe_now:
        return None, "the stored fit figure was taken with another probe recipe"
    r = float(fit_now) / float(fit_then)
    if abs(r - 1.0) <= FIT_EQUAL:
        return 0.0, f"llama-fit-params gives the same figure on both builds ({fit_then:.0f} vs {fit_now:.0f} MiB, within 1 %)"
    if FIT_BAND[0] <= r <= FIT_BAND[1]:
        planned = raw * max(r, FIT_FLOOR)
        return planned - raw, f"llama-fit-params differs by {100 * (r - 1):+.1f} % between the builds ({fit_then:.0f} vs {fit_now:.0f} MiB): the donor's load is scaled by that ratio"
    return None, f"llama-fit-params differs by {100 * (r - 1):+.0f} % between the builds ({fit_then:.0f} vs {fit_now:.0f} MiB), outside {FIT_BAND[0]}-{FIT_BAND[1]}: not trusted"


def other_build_fit_on():
    """NJAE_OTHER_BUILD_FIT=0 turns the fit-figure rule off (today's margin stays); on by default (owner box E-176)."""
    return os.environ.get("MOE_CACHE_OTHER_BUILD_FIT", "1") != "0"


def kv_other_margin(raw_mib):
    """LAUNCHER-1676: the margin on a compute buffer measured with another KV type: max(10 %, 128 MiB), a rule of ours (one equal pair on our PC, f16 and q4_0 632 MiB)."""
    return max(0.10 * float(raw_mib), 128.0)


# LAUNCHER-1784 (main 12-26 option B): the margin on another engine's compute buffer when no gap between the two engines is measured here, per direction, over the
# largest gap seen in the PC's own store (RX 9070 XT, driver 32.0.32015.7029, 64k, f16; a read-only copy of 12-26 06:52, kept outside this repository):
#   plain llama-server minus the plugin: Qwen3.6-35B-A3B (21.7 GB file) -ub 2048 954.1 - 550.1 = +404 MiB (+73 %); Qwen4-35B-A3B UD-Q4_K_M -ub 2048 642.3 - 499.1 = +143 (+29 %)
#   the plugin minus plain llama-server: Inkling 2 Mini UD-Q2_K_XL -ub 512 369.3 - 364.8 = +4.5 MiB (+1.2 %); in the two Qwen pairs the plugin is 22-42 % below
# Rules of ours, a little over the largest gap (n=1 load per engine each): a stock-type plan from the plugin's figure +max(80 %, 450 MiB); a plugin plan from plain
# llama-server's figure +max(10 %, 64 MiB). Both err high; this engine's first own load replaces the forecast.
ENGINE_BORROW = {"stock": (0.80, 450.0), "plugin": (0.10, 64.0)}


def engine_borrow_margin(raw_mib, engine="stock"):
    """LAUNCHER-1784: the margin for a plan of `engine` that has only the other engine's compute figure (see ENGINE_BORROW)."""
    share, floor_mib = ENGINE_BORROW.get(engine, ENGINE_BORROW["stock"])
    return max(share * float(raw_mib), floor_mib)


def engine_gap(d, machine, build, model, engine, other):
    """LAUNCHER-1784: the compute-buffer RATIO `engine` / `other`, measured where BOTH engines have a load of their own on this machine, llama.cpp build and model
    (any context, micro-batch or KV type): {"ratio": the largest (the most room), "mib": that pair's gap, "n": how many such entries, "ctx", "ub": where it was measured};
    None when no entry has both. A ratio, not a gap in MiB, because the buffers grow with -ub and context: a gap measured at -ub 512 added at -ub 4096 is too small
    (critic 7bd1c042 F3). The largest, so the borrowed figure times it never plans less room than any measured pair showed."""
    best, n = None, 0
    for k, e in (d.get("buffers") or {}).items():
        try:
            v = json.loads(k)
        except ValueError:
            continue
        if not (isinstance(v, list) and len(v) == 6 and v[0] == machine and v[1] == build and v[2] == model and isinstance(e, dict)):
            continue
        by = e.get("by_engine") or {}
        a_, o_ = (by.get(engine) or {}).get("compute_mib"), (by.get(other) or {}).get("compute_mib")
        if isinstance(a_, (int, float)) and isinstance(o_, (int, float)) and a_ > 0 and o_ > 0:
            n += 1
            r = float(a_) / float(o_)
            if best is None or r > best["ratio"]:
                best = {"ratio": r, "mib": float(a_) - float(o_), "ctx": v[3], "ub": v[4]}
    if best:
        best["n"] = n
    return best


def lookup(cache_dir, machine, build, model, ctx, ub, kv, engine, mtp, free_source=None, draft_ub=None, base=None, fa=None, patches=None, fit_now=None):
    """The measured parts for this plan: {"non_expert_mib", "compute_mib", "context_mib", "gap_mib", "draft_mib"} (any may be missing), each with its record time
    under "<name>_at". {} when nothing was recorded, or the machine, build or model is unknown. free_source: where the plan's free GPU figure comes from; the gap is
    only taken from loads planned against the same kind of figure. draft_mib is looked up when mtp is on.
    LAUNCHER-1521: base = the llama.cpp base tag of this build ("b12969", from the kit's PATCHES file; "" / None when unknown). With no compute buffer recorded for THIS build,
    the newest one recorded for the same machine, model, context, micro-batch and KV type on ANOTHER build of the same base tag is used, plus other_build_margin (our patches can
    change the size): out["compute_from"] = {"build", "at", "raw_mib", "margin_mib"}. Never across base tags, and never without a tag on both sides. The other load must also match
    the engine (plugin / stock), MTP on / off and the flash-attention setting `fa` ("on" / "off" / "auto": critic 96f8753e F1-F3; none of them is in the buffers key, so the entry
    carries them); an entry that does not say (older store) or a plan with no `fa` is not used. Machine, model, context, micro-batch and KV type are in the key."""
    if not (machine and build and model):
        return {}
    d = _read(cache_dir)
    out = {}
    w = d["weights"].get(_key(machine, build, model, bool(mtp)))
    if w and isinstance(w.get("non_expert_mib"), (int, float)):
        out["non_expert_mib"], out["non_expert_mib_at"] = float(w["non_expert_mib"]), w.get("at")
    bkey = _key(machine, build, model, int(ctx), int(ub or 0), kv_name(kv))
    b = d["buffers"].get(bkey)
    other_engine = None
    if b and not b.get("by_engine"):
        out["buffer_legacy"] = True        # LAUNCHER-1784: a store from before the engines were kept apart: whose load it was is not known, so it is never scaled to another -ub
    if b and isinstance((b.get("by_engine") or {}).get(engine), dict):
        b = b["by_engine"][engine]                     # LAUNCHER-1688: this engine's own loads
    elif b and b.get("by_engine"):
        other_engine = next((e for e in b["by_engine"] if e != engine), None)       # critic 3ccf717f R5: the plan row says so
        # LAUNCHER-1784 (rule 8, main 12-26): another engine's compute buffer is never this one's. PC 12-26 (RX 9070 XT, Qwen4-35B-A3B UD-Q4_K_M 64k -ub 2048, kit 2a9c3965):
        # the plugin's loads measured 499 MiB, plain llama-server's own 642 MiB; a --stock plan from the plugin's figure kept one layer too few on the CPU and spilled
        # 1237 MiB to shared GPU memory (917 MiB at the next start, on its own figure). With no load of its own the plan takes the table figure, or the other
        # engine's figure times the ratio measured between the two engines on this machine, model and build (engine_gap), said in the plan row
        ob = (b["by_engine"].get(other_engine) or {}) if other_engine else {}
        gap = engine_gap(d, machine, build, model, engine, other_engine) if other_engine else None
        if isinstance(ob.get("compute_mib"), (int, float)) and ob["compute_mib"] > 0:
            if gap is None:
                # main 12-26 (option B): the other engine's figure plus a margin, a forecast; this engine's first real load replaces it
                raw = float(ob["compute_mib"])
                mg = engine_borrow_margin(raw, engine)
                b = dict(ob, compute_mib=raw + mg)
                out["buffer_forecast"] = {"engine": other_engine, "raw_mib": raw, "margin_mib": mg}
            else:
                b = dict(ob, compute_mib=max(float(ob["compute_mib"]) * gap["ratio"], 1.0))
                out["buffer_gap"] = gap
    if b and fa and b.get("fa") and b["fa"] != fa:
        b = None            # LAUNCHER-1521 L1: flash attention is not in the key, but a load that says it ran with another setting is not this plan's (an entry that says nothing, an older store, is used as before)
    for k in ("compute_mib", "context_mib"):
        if b and isinstance(b.get(k), (int, float)) and b[k] > 0:
            out[k], out[k + "_at"] = float(b[k]), b.get(k + "_at") or b.get("at")
    if b and isinstance(b.get("loads"), int):
        out["buffer_loads"] = b["loads"]           # LAUNCHER-1688: how many loads the largest was taken over
    if other_engine and "compute_mib" in out:
        out["buffer_engine"] = other_engine

    if base and fa and "compute_mib" not in out:
        best = None
        for k2, e2 in d["buffers"].items():
            try:
                v = json.loads(k2)
            except ValueError:
                continue
            if (isinstance(v, list) and len(v) == 6 and v[0] == machine and v[1] != build and v[2] == model and v[3] == int(ctx) and v[4] == int(ub or 0)
                    and v[5] == kv_name(kv) and isinstance(e2, dict) and isinstance(e2 := _engine_view(e2, engine), dict) and e2.get("base") == base
                    and e2.get("engine") == engine and e2.get("mtp") is bool(mtp) and e2.get("fa") == fa
                    and isinstance(e2.get("compute_mib"), (int, float)) and e2["compute_mib"] > 0):
                if best is None or str(e2.get("at") or "") > str(best[1].get("at") or ""):
                    best = (v[1], e2)
        if best:
            raw = float(best[1]["compute_mib"])
            nd = neutral_patch_diff(patches, best[1].get("patches"))
            mg = other_build_margin(raw, patches, best[1].get("patches"))
            fit_text = None
            if not nd and mg and fit_now is not None and other_build_fit_on():
                # LAUNCHER-1592 B': this build's own fit probe against the one stored beside the donor's load (a callable: the tool runs only when a donor needs it)
                try:
                    fn = fit_now()
                except Exception:
                    fn = None
                fm, fit_text = fit_rule(raw, best[1].get("fit_mib"), fn[0] if fn else None, best[1].get("fit_recipe"), fn[1] if fn else None)
                if fn and len(fn) > 2 and fn[0] is None:
                    fit_text = fn[2]
                if fm is not None:
                    mg = fm
                else:
                    fit_text = "fit-figure rule not used: " + fit_text
            out["compute_mib"], out["compute_mib_at"] = raw + mg, best[1].get("at")
            out["compute_from"] = {"build": best[0], "at": best[1].get("at"), "raw_mib": raw, "margin_mib": mg, "neutral_patches": nd, **({"fit_text": fit_text} if fit_text else {})}
    if fa and "compute_mib" not in out:
        # LAUNCHER-2033 (rule 8): each entry is read through this engine's own window (_engine_view, as the other-build scan above): the entry's top level
        # is the engine loaded LAST, so reading it skipped this engine's own load at another KV type whenever the other engine had loaded last.
        # LAUNCHER-1676 (q4kv pair, PC 12-24): no compute buffer for THIS KV type, so the newest one of another KV type at the same machine, build, model, context,
        # micro-batch, engine, MTP and flash attention, plus kv_other_margin. Our PC, Qwen3.6-35B-A3B UD-IQ3_XXS 64k -ub 2048 stock, b13565: f16 632 MiB, q4_0 632 MiB
        # (n=1 each). Without it the first q4_0 start used our 1750 MiB table and kept 5 expert layers on the CPU where 0 fitted. The KV cache itself stays sized per type.
        best = None
        for k2, e2 in d["buffers"].items():
            try:
                v = json.loads(k2)
            except ValueError:
                continue
            if (isinstance(v, list) and len(v) == 6 and v[0] == machine and v[1] == build and v[2] == model and v[3] == int(ctx) and v[4] == int(ub or 0)
                    and v[5] != kv_name(kv) and isinstance(e2, dict) and isinstance(e2 := _engine_view(e2, engine), dict) and e2.get("engine") == engine
                    and e2.get("mtp") is bool(mtp) and e2.get("fa") == fa
                    and isinstance(e2.get("compute_mib"), (int, float)) and e2["compute_mib"] > 0):
                if best is None or str(e2.get("at") or "") > str(best[1].get("at") or ""):
                    best = (v[5], e2)
        if best:
            raw = float(best[1]["compute_mib"])
            mg = kv_other_margin(raw)
            out["compute_mib"], out["compute_mib_at"] = raw + mg, best[1].get("at")
            out["compute_from_kv"] = {"kv": best[0], "at": best[1].get("at"), "raw_mib": raw, "margin_mib": mg}
    o = d["overhead"].get(_key(machine, build, engine, False, free_source))
    if not (o and isinstance(o.get("gap_mib"), (int, float))) and str(engine or "stock") != "stock":
        o = d["overhead"].get(_key(machine, build, "stock", False, free_source))      # LAUNCHER-1690: ready-time figures are learned on plain llama-server's loads only        # the gap is learned from loads without MTP (the exit tables of an MTP load hold two contexts)
    if o and isinstance(o.get("gap_mib"), (int, float)):
        out["gap_mib"], out["gap_mib_at"] = float(o["gap_mib"]), o.get("at")
        if o.get("how") == "ready":
            out["gap_mib_how"] = ("ready", len(o.get("recent") or []))        # LAUNCHER-1690: the plan row names it
    if mtp:
        dr = d["drafts"].get(bkey)
        # LAUNCHER-1433/1480: the draft is recorded with its own micro-batch (draft_ub, from its log line). A draft recorded at a smaller micro-batch than this plan gives it
        # would undercount (its compute buffer follows the micro-batch); a larger one overcounts, which only costs layers until the next load re-records it. Older entries: no draft_ub, ignored
        want = int(draft_ub or ub or 0)
        if dr and isinstance(dr.get("draft_mib"), (int, float)) and dr["draft_mib"] > 0 and dr.get("draft_ub") and int(dr["draft_ub"]) >= want \
                and (dr.get("parse") or 1) >= DRAFT_PARSE:      # a draft recorded before DRAFT_PARSE counted the target's second compute reserve as the draft's (891.7 MiB at both micro-batches on our laptop): skipped
            out["draft_mib"], out["draft_mib_at"] = float(dr["draft_mib"]), dr.get("at")
            if isinstance(dr.get("shared_compute_mib"), (int, float)):
                out["draft_shared_compute_mib"] = float(dr["shared_compute_mib"])      # LAUNCHER-1635: the draft's own compute when the sharing is off (GPU expert cache)
    return out


def _short(x, n=40):
    x = str(x)
    return x if len(x) <= n else x[:n - 3] + "..."


NO_LOAD_YET = "no load of this model was recorded on this machine yet (the first real start records it)"


def _build_reason(kind, e, base, engine, fa, mtp):
    """LAUNCHER-1521: why a stored load of ANOTHER build was not used. Weights have no other-build fallback: the generic text. For the buffers: this build has no base tag; the load
    has none (older store); another base tag; or the same tag with another engine, MTP setting or flash attention (the real reason, not "another build")."""
    generic = "another llama.cpp build (llama-server and its libraries changed; each build's buffers are measured again)"
    if kind != "buffers" or not isinstance(e, dict):
        return generic
    eb = e.get("base")
    if not base:
        return generic + "; this build has no llama.cpp base tag (no PATCHES-moe-cache.txt next to it), so no other build's load is used"
    if not eb:
        return generic + "; that load has no llama.cpp base tag, so another build of the same tag cannot use it"
    if eb != base:
        return f"{generic}; that load is of llama.cpp {eb}, this build is {base}: only the same base tag is used"
    why = []
    if e.get("engine") is None or e.get("fa") is None or e.get("mtp") is None:
        why.append("it does not say its engine, MTP setting and flash attention (older store)")
    else:
        if engine is not None and e["engine"] != engine:
            why.append(f"engine {e['engine']} (this plan: {engine})")
        if bool(e["mtp"]) != bool(mtp):
            why.append(f"MTP {'on' if e['mtp'] else 'off'} (this plan: MTP {'on' if mtp else 'off'})")
        if fa is not None and e["fa"] != fa:
            why.append(f"flash attention {e['fa']} (this plan: {fa})")
        if fa is None:
            why.append("this plan has no flash-attention figure")
    return (("a load of another build of the same llama.cpp base tag (%s) was not used: " % base) + "; ".join(why)) if why else ""


def explain_miss(cache_dir, machine, build, model, ctx, ubs, kv, mtp, base=None, engine=None, fa=None):
    """LAUNCHER-1480 (R22: no silent fallback): why the plan found no recorded load to use. Returns {"buffers": text, "weights": text} for the parts that found
    nothing (a key is missing when that part was found, or nothing explains it). The text names the stored load of this model that came closest and each field
    that kept it out: another GPU or driver, another llama.cpp build (buffers are measured again for each build), another context, micro-batch or KV type,
    or MTP on / off for the weights (with MTP on llama.cpp also loads the MTP layer). With no load of this model at all: says so."""
    out = {}
    if not (machine and build and model):
        return out
    d = _read(cache_dir)
    ubs = sorted({int(u) for u in ubs or ()})
    want_b = (machine, build, model, int(ctx), None, kv_name(kv))

    def parse(k):
        try:
            v = json.loads(k)
            return v if isinstance(v, list) else None
        except ValueError:
            return None

    def describe(kind, names, want, ok_field, ubs=ubs):
        best = None
        for i, (k, e) in enumerate(d[kind].items()):
            v = parse(k)
            if not v or len(v) != len(want) or v[2] != model or not ok_field(e):
                continue
            diffs = []
            for j, name in enumerate(names):
                if name == "model":
                    continue
                if name == "ub":
                    if int(v[j] or 0) not in ubs:
                        diffs.append(f"micro-batch -ub {v[j]} (this plan: -ub {', '.join(map(str, ubs))}; the compute buffer grows with it)")
                elif v[j] != want[j]:
                    if name == "machine":
                        diffs.append(f"another GPU or driver ({_short(v[j])}; now {_short(want[j])}): a new driver is measured again")
                    elif name == "build":
                        d_ = _build_reason(kind, e, base, engine, fa, mtp)
                        if d_:
                            diffs.append(d_)
                    elif name == "ctx":
                        diffs.append(f"context {v[j]} (this plan: {want[j]})")
                    elif name == "kv":
                        diffs.append(f"KV type {v[j]} (this plan: {want[j]})")
                    elif name == "mtp":
                        diffs.append(("MTP on" if v[j] else "MTP off") + f" (this plan: MTP {'on' if want[j] else 'off'}; with MTP on llama.cpp also loads the MTP layer, so the weights differ)")
            if not diffs and kind == "buffers" and fa and isinstance(e, dict) and e.get("fa") and e["fa"] != fa:
                diffs.append(f"flash attention {e['fa']} (this plan: {fa})")          # same key, recorded with another -fa
            score = (len(diffs), -i)
            if diffs and (best is None or score < best[0]):
                best = (score, diffs, e.get("at"))
        if best is None:
            return None
        return f"a stored load of this model ({best[2] or 'time not recorded'}) was skipped: " + "; ".join(best[1])

    has = lambda e, k: isinstance(e, dict) and isinstance(e.get(k), (int, float)) and e[k] > 0
    if not any((parse(k) or [None, None, None])[2] == model for kind in ("buffers", "weights") for k in d[kind]):
        none = NO_LOAD_YET
        return {"buffers": none, "weights": none, "buffers_by_ub": {u: none for u in ubs}}
    bnames, bok = ("machine", "build", "model", "ctx", "ub", "kv"), (lambda e: has(e, "compute_mib") or has(e, "context_mib"))
    b = describe("buffers", bnames, want_b, bok)
    out["buffers"] = b or "no load of this model at this context, micro-batch and KV type was recorded on this GPU and llama.cpp build"
    # Codex d061ace4 M: per micro-batch, so a plan whose own -ub found nothing says why even when another -ub has a record (the 2048 / 4096 case)
    out["buffers_by_ub"] = {u: describe("buffers", bnames, want_b, bok, ubs=[u])
                            or f"no load of this model at -ub {u}, this context and KV type was recorded on this GPU and llama.cpp build" for u in ubs}
    w = describe("weights", ("machine", "build", "model", "mtp"), (machine, build, model, bool(mtp)), lambda e: has(e, "non_expert_mib"))
    out["weights"] = w or "no load of this model was recorded on this GPU and llama.cpp build"
    return out


def lookup_edge(cache_dir, machine, build, model, ctx, ub, kv, engine, mtp, free_now_mib=None, drift_mib=256, draft_ub=None):
    """The highest --n-cpu-moe whose load failed for lack of GPU memory with this plan (a lower value needs more GPU memory and fails too), or None. An edge
    recorded with less free GPU memory than there is now (more than drift_mib less) is not trusted: the memory it ran out of may be there now."""
    if not (machine and build and model):
        return None
    d = _read(cache_dir)
    ekey = _key(machine, build, model, int(ctx), int(ub or 0), kv_name(kv), engine, bool(mtp))
    e, sv = d["edges"].get(ekey), _served_fail(d["served"].get(ekey), draft_ub, int(ub or 0))
    if not e or not isinstance(e.get("fail_ncmoe"), int):
        return sv
    if free_now_mib is not None and e.get("free_mib") is not None and free_now_mib > e["free_mib"] + drift_mib:
        return sv                                    # the load edge is not trusted; a served failure still counts (it is not about the free memory at start)
    try:
        if time.time() - time.mktime(time.strptime(e.get("at", ""), "%Y-%m-%d %H:%M")) > EDGE_MAX_AGE_DAYS * 86400:
            return sv                                # a failure from long ago (other programs, a driver update that kept the key): measured again
    except (ValueError, OverflowError):
        return sv
    return max(e["fail_ncmoe"], sv) if sv is not None else e["fail_ncmoe"]


def _served_fail(sv, draft_ub=None, ub=0):
    """LAUNCHER-1433: the --n-cpu-moe of an MTP server that came up and then ran out of GPU memory while serving (save_served_oom), or None (none, or too old).
    Kept apart from the load edges: a later load that comes up at the same value (edge_ok) does not clear it, because that server failed after it came up."""
    if not sv or not isinstance(sv.get("fail_ncmoe"), int):
        return None
    rec_dub = sv.get("draft_ub") or ub                # an entry without one: the draft then took the target's -ub
    if draft_ub and rec_dub and int(rec_dub) > int(draft_ub):
        return None                                   # failed with a larger draft micro-batch than this plan's (more draft memory): says nothing about this plan
    try:
        if time.time() - time.mktime(time.strptime(sv.get("at", ""), "%Y-%m-%d %H:%M")) > EDGE_MAX_AGE_DAYS * 86400:
            return None
    except (ValueError, OverflowError):
        return None
    return sv["fail_ncmoe"]


def save_served_oom(cache_dir, machine, build, model, ctx, ub, kv, engine, mtp, n_cpu_moe, draft_ub=None):
    """LAUNCHER-1433: an MTP server at --n-cpu-moe n_cpu_moe ran out of GPU memory while serving (after "model loaded"): the next plan with this key takes at least
    one more CPU layer (lookup_edge). Keeps the highest such value. Returns True when written; never raises."""
    if not (machine and build and model) or n_cpu_moe is None:
        return False
    try:
        with _store_lock(cache_dir):
            d = _read(cache_dir)
            ekey = _key(machine, build, model, int(ctx), int(ub or 0), kv_name(kv), engine, bool(mtp))
            old = d["served"].get(ekey) or {}
            same_draft = (old.get("draft_ub") or None) == (int(draft_ub) if draft_ub else None)
            n = max(int(n_cpu_moe), old["fail_ncmoe"]) if (same_draft and isinstance(old.get("fail_ncmoe"), int)) else int(n_cpu_moe)
            d["served"].pop(ekey, None)
            d["served"][ekey] = {"fail_ncmoe": n, "at": time.strftime("%Y-%m-%d %H:%M")}
            if draft_ub:
                d["served"][ekey]["draft_ub"] = int(draft_ub)
            for k in list(d["served"])[:-KEEP]:
                del d["served"][k]
            _write(cache_dir, d)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _write(cache_dir, d):
    os.makedirs(cache_dir, exist_ok=True)
    p = store_path(cache_dir)
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, p)


def save_cache_fail(cache_dir, machine, build, model, ctx, kv, engine, fail_mib, free_mib=None):
    """LAUNCHER-1200: a load with the launcher's own GPU expert cache of fail_mib MiB ran out of GPU memory; free_mib = the free GPU memory measured AFTER the failure
    (the failed server's memory given back). Keeps the smallest failing size and counts the failures in a row ("fails"); a size that loaded before ("ok_mib") is kept
    while it is under the failing one. Never raises."""
    if not (machine and build and model) or not fail_mib:
        return False
    try:
        with _store_lock(cache_dir):
            d = _read(cache_dir)
            key = _key(machine, build, model, int(ctx), kv_name(kv), engine)
            old = d["cachefail"].get(key) or {}
            fails, ok = (int(old["fails"]) if isinstance(old.get("fails"), int) else (1 if old else 0)) + 1, old.get("ok_mib")
            if isinstance(old.get("fail_mib"), int) and old["fail_mib"] < int(fail_mib):
                fail_mib = old["fail_mib"]
            if not (isinstance(ok, int) and ok < int(fail_mib)):
                ok = None
            d["cachefail"].pop(key, None)
            d["cachefail"][key] = {"fail_mib": int(fail_mib), "free_mib": free_mib, "fails": fails, "ok_mib": ok, "at": time.strftime("%Y-%m-%d %H:%M")}
            for older in list(d["cachefail"])[:-KEEP]:
                del d["cachefail"][older]
            _write(cache_dir, d)
        return True
    except (OSError, TypeError, ValueError):
        return False


def save_cache_ok(cache_dir, machine, build, model, ctx, kv, engine, ok_mib):
    """LAUNCHER-1200: a load with the launcher's own cache of ok_mib MiB worked. Only matters where a failure is recorded: at or over the failing size the record is
    cleared (the memory came back), under it ok_mib is kept so the next start goes to it directly. Never raises."""
    if not (machine and build and model) or not ok_mib:
        return False
    try:
        with _store_lock(cache_dir):
            d = _read(cache_dir)
            key = _key(machine, build, model, int(ctx), kv_name(kv), engine)
            old = d["cachefail"].get(key)
            if not old or not isinstance(old.get("fail_mib"), int):
                return False
            if int(ok_mib) >= old["fail_mib"]:
                del d["cachefail"][key]
            else:
                old["ok_mib"], old["fails"] = int(ok_mib), 0
            _write(cache_dir, d)
        return True
    except (OSError, TypeError, ValueError):
        return False


def lookup_cache_fail(cache_dir, machine, build, model, ctx, kv, engine, free_now_mib=None, drift_mib=256):
    """{"fail_mib", "fails", "ok_mib"} of the failure recorded for this cache, or None. Not trusted when the free GPU memory now or at the failure is unknown, when there is
    more free memory now (more than drift_mib) than after the failure, or after EDGE_MAX_AGE_DAYS."""
    if not (machine and build and model):
        return None
    e = _read(cache_dir)["cachefail"].get(_key(machine, build, model, int(ctx), kv_name(kv), engine))
    if not e or not isinstance(e.get("fail_mib"), int):
        return None
    if free_now_mib is None or e.get("free_mib") is None or free_now_mib > e["free_mib"] + drift_mib:
        return None
    try:
        if time.time() - time.mktime(time.strptime(e.get("at", ""), "%Y-%m-%d %H:%M")) > EDGE_MAX_AGE_DAYS * 86400:
            return None
    except (ValueError, OverflowError):
        return None
    return {"fail_mib": e["fail_mib"], "fails": int(e["fails"]) if isinstance(e.get("fails"), int) else 1, "ok_mib": e.get("ok_mib") if isinstance(e.get("ok_mib"), int) else None}


def entries(rec, ctx, ub, kv, engine, mtp, gpu_expert_mib, free_plan_mib, free_source, n_cpu_moe=None, free_now_mib=None):
    """The store entries one parsed load gives: {"weights": {...}, "buffers": {...}, "overhead": {...}, "drafts": {...}, "edges": {...}, "edge_ok": n} (each may be missing).
    gpu_expert_mib: the expert bytes this load placed on the GPU (from the model header and the --n-cpu-moe it ran with); free_plan_mib: the free GPU figure the
    plan used and free_source where it came from (the gap is only learned against the same kind of figure). mtp: the load ran with MTP: its draft context is
    told apart in the log (no marker, nothing is recorded: the target's and the draft's buffers could not be separated), the draft is stored on its own and no gap
    is learned. n_cpu_moe: with a GPU allocation that failed, this value is stored as a failed edge (free_now_mib: the free figure then)."""
    now = time.strftime("%Y-%m-%d %H:%M")
    out = {}
    if mtp and not rec.get("mtp_draft"):
        # LAUNCHER-1480 (R22: no silent skip): said by the launcher at load time, so a plan that later finds nothing is explained
        if rec.get("compute_mib") or rec.get("context_mib") or rec.get("model_mib"):
            out["why_not"] = ("MTP was on but the log has no 'creating MTP draft context' line, so the target's and the draft's buffers cannot be told apart: "
                              "nothing of this load was stored")
        return out
    # LAUNCHER-1480 (Codex d061ace4 M): every entry of this load (buffers, draft, failed edge and its clearing) is keyed by what llama-server REALLY ran: the micro-batch
    # (llama.cpp caps -ub at -b and the context: `-ub 4096` without -b runs 2048) and the KV types from its own lines; ub / kv are what the command was expected to run
    notes = []
    run_ub = rec.get("n_ubatch")
    if run_ub is not None and run_ub != int(ub or 0):
        out["at_ub"] = int(run_ub)
        if int(ub or 0):
            notes.append(f"llama-server ran at micro-batch {run_ub}, not the -ub {int(ub or 0)} expected for this command (llama.cpp caps -ub at -b and the context size): "
                         f"this load is stored for -ub {run_ub}")
    kvt = rec.get("kv_type")
    if kvt and kv is not None and kvt != kv_name(kv):
        out["at_kv"] = kvt
        notes.append(f"llama-server ran the KV cache as {kvt}, not the {kv_name(kv)} of the command: this load is stored for {kvt}")
    if rec.get("oom") and n_cpu_moe is not None:
        out["edges"] = {"fail_ncmoe": int(n_cpu_moe), "free_mib": round(free_now_mib) if free_now_mib else None, "at": now}
    elif n_cpu_moe is not None and rec.get("model_mib") and (rec.get("compute_mib") or rec.get("context_mib")):
        out["edge_ok"] = int(n_cpu_moe)                    # a load that came up: an older failed edge at or above this value is out of date
    if rec.get("model_mib") and gpu_expert_mib is not None and rec["model_mib"] - gpu_expert_mib > 0:
        out["weights"] = {"non_expert_mib": round(rec["model_mib"] - gpu_expert_mib, 1), "at": now}
    comp = rec.get("compute_mib") or rec.get("failed_compute_mib")
    if (comp or rec.get("context_mib")) and mtp and not rec.get("draft_mib"):
        notes.append("MTP was on but the log gave no figure for the draft context, so its lines may be mixed into the target's: the buffer sizes were not stored")
    if (comp or rec.get("context_mib")) and not (mtp and not rec.get("draft_mib")):      # an MTP log without a draft figure may have the draft's lines mixed into the target's
        if rec.get("n_ctx") not in (None, int(ctx)):
            notes.append(f"llama-server ran at context {rec['n_ctx']}, not the planned {int(ctx)}: the buffer sizes were not stored (they belong to another context)")
        else:
            if run_ub is None and int(ub or 0):
                notes.append(f"the log has no n_ubatch line: the buffer sizes are stored for -ub {int(ub)}, the micro-batch llama.cpp runs for this command by its own rule "
                             "(the smallest of -ub, -b and the context size)")
            b = {"at": now}
            if comp:
                b["compute_mib"] = round(float(comp), 1)
            if rec.get("context_mib"):
                b["context_mib"] = round(float(rec["context_mib"]), 1)
            out["buffers"] = b
            if mtp and rec.get("draft_mib"):
                # LAUNCHER-813 / 1480: the draft's size is stored with the draft's OWN micro-batch from its log lines; lookup uses it only at that -ub. Without that line
                # it is not stored (a draft at its own --spec-draft-n-ubatch would be filed under the wrong size)
                dub = rec.get("draft_n_ubatch")
                if dub:
                    out["drafts"] = {"draft_mib": round(float(rec["draft_mib"]), 1), "draft_ub": int(dub), "at": now, "parse": DRAFT_PARSE}
                    if rec.get("draft_shared_compute_mib"):
                        out["drafts"]["shared_compute_mib"] = round(float(rec["draft_shared_compute_mib"]), 1)      # LAUNCHER-1635: not in draft_mib (the target's buffer)
                else:
                    notes.append("the log has no n_ubatch line for the MTP draft context: the draft's size was not stored")
    if notes:
        out["why_not"] = "; ".join(notes)
    if not mtp and free_plan_mib and rec.get("free_start_mib") is not None and rec.get("total_mib"):
        # what the plan's free figure overstates: the plan's figure minus what the device really had free when this process started loading, plus what was
        # held at exit beyond the context made at start and llama's own buffers (CUDA work buffers, the plugin's block)
        held_at_start = rec["total_mib"] - rec["free_start_mib"]
        growth = min(GROWTH_CAP_MIB, max(0.0, float(rec["unaccounted_mib"]) - held_at_start)) if rec.get("unaccounted_mib") is not None else None
        if growth is not None:
            gap = float(free_plan_mib) - rec["free_start_mib"] + growth
            if 0 <= gap < 4096:                                # a figure outside this is a misread (another program freed or took memory meanwhile)
                out["overhead"] = {"gap_mib": round(gap, 1), "free_source": free_source, "at": now}
    return out


BUFFER_WINDOW = 8          # LAUNCHER-1688: the largest of the last 8 loads (critic compact-1 rev2 C2: one big load must not pin an over-reserve for good)


def _own_window(entry, engine):
    """LAUNCHER-2033: `engine`'s own part of a buffers entry: its by_engine window, or the entry itself only when the entry's top level is that engine's
    (an older store with no windows); None when neither is."""
    if not isinstance(entry, dict):
        return None
    sub = (entry.get("by_engine") or {}).get(str(engine or "stock"))
    if isinstance(sub, dict):
        return sub
    return entry if str(entry.get("engine") or "stock") == str(engine or "stock") else None


def _engine_view(entry, engine):
    """LAUNCHER-1688: a buffers entry as one engine sees it: that engine's own window over the entry's fields; the fit figure stored later beside the entry
    (LAUNCHER-1592 B', written into the entry itself) is kept when the window has none. An entry with no per-engine window (an older store) is returned as it is."""
    sub = (entry.get("by_engine") or {}).get(engine) if isinstance(entry, dict) else None
    if not isinstance(sub, dict):
        return entry
    out = {k: v for k, v in entry.items() if k != "by_engine"}
    for k in ("fit_mib", "fit_recipe"):
        if str(entry.get("engine") or "stock") != str(engine or "stock"):
            out.pop(k, None)       # LAUNCHER-2033: a fit figure on the top level is the last-loaded engine's (probed with its flash-attention setting), never another engine's
    out.update(sub)
    return out


def keep_largest_buffers_by_engine(old, new, engine):
    """LAUNCHER-1688: the window is kept per engine ("by_engine": {"plugin": {...}, "stock": {...}}): the plugin's loads and plain llama-server's measure different
    compute buffers and no longer overwrite each other. The entry's own fields are the engine just loaded (what older versions and explain_miss read)."""
    o = old if isinstance(old, dict) else {}
    by = dict(o.get("by_engine") or {})
    eng = str(engine or "stock")
    prev = by.get(eng)
    if prev is None and o and not o.get("by_engine") and str(o.get("engine") or eng) == eng:
        prev = o                      # an entry stored by v0.3.10.4 or older: its figure counts as one load of the engine that stored it (outside review: not of whichever engine loads next)
    cur = keep_largest_buffers(prev, new)
    by[eng] = {k: v for k, v in cur.items() if k != "by_engine"}
    out = dict(by[eng])
    out["by_engine"] = by
    return out


def keep_largest_buffers(old, new):
    """LAUNCHER-1688: a buffers entry keeps the LARGEST compute and context buffer of its last BUFFER_WINDOW loads, not the last one. llama-server's compute buffer
    depends on the engine and the CPU layers the load ran with, so with "the last load" each start planned from the previous start's placement and the next
    placement moved again (v0.3.10.4 on the PC: plugin 7, then stock 3, from one command; v0.3.10.3: 8, 4, 3 CPU layers). The largest of recent loads never
    under-reserves and stops moving; a big load ages out after BUFFER_WINDOW more loads. Each field keeps the time its figure was measured ("<field>_at"),
    the recent figures ("<field>_recent": [[value, at], ...]) and the entry counts its loads ("loads")."""
    out = dict(new)
    at = new.get("at")
    o = old if isinstance(old, dict) else {}
    for k in ("compute_mib", "context_mib"):
        rec = [x for x in (o.get(k + "_recent") or []) if isinstance(x, list) and len(x) == 2 and isinstance(x[0], (int, float))]
        if not rec and isinstance(o.get(k), (int, float)) and o[k] > 0:
            rec = [[o[k], o.get(k + "_at") or o.get("at")]]              # an entry stored by v0.3.10.4 or older: its figure counts as one load
        nv = new.get(k)
        if isinstance(nv, (int, float)) and nv > 0:
            rec.append([nv, at])
        rec = rec[-BUFFER_WINDOW:]
        if rec:
            best = max(rec, key=lambda x: x[0])
            out[k], out[k + "_at"], out[k + "_recent"] = best[0], best[1], rec
    out["loads"] = (int(o["loads"]) if isinstance(o.get("loads"), int) else 1 if o else 0) + 1
    return out


READY_GAP_CAP_MIB = 1024         # LAUNCHER-1690: a ready-time overhead above this is a misread (another program took memory during the load), not stored (critic O2: the PC's figures are 300-600 MiB)


def ready_gap(rec, free_before_mib, free_after_mib):
    """LAUNCHER-1690: what this load held on the GPU beyond its own buffers, read at ready time: the free memory just before the load minus the free memory
    once the server is ready, minus the buffers its log printed (model, KV / recurrent state, compute, the MTP draft's). Both free figures come from the same
    reading (the launcher's own, machine.free_vram_bytes), so a fixed offset of that source cancels out. None when a figure is missing or the result is
    negative or over READY_GAP_CAP_MIB (another program took or freed memory meanwhile). Needs no exit table, works for both engines and with MTP."""
    try:
        used = sum(float(rec.get(k) or 0.0) for k in ("model_mib", "context_mib", "compute_mib", "draft_mib"))
        if free_before_mib is None or free_after_mib is None or not rec.get("model_mib") or used <= 0:
            return None
        gap = float(free_before_mib) - float(free_after_mib) - used
    except (TypeError, ValueError):
        return None
    return round(gap, 1) if 0 <= gap <= READY_GAP_CAP_MIB else None


def plan_overhead(recent):
    """LAUNCHER-1690 (critic O2): the window figure the plan counts: the largest, unless it stands alone (more than twice the median of a window of 3 or more and
    above the second largest by that much too): one noisy read (another program growing during a load) then does not set the reserve for 8 loads; the second
    largest is used. -> the [value, at, how] item."""
    srt = sorted(recent, key=lambda x: x[0])
    if len(srt) >= 3:
        med = srt[len(srt) // 2][0]
        if srt[-1][0] > 2 * med and srt[-1][0] > 2 * srt[-2][0]:
            return srt[-2]
    return srt[-1]


def ready_gap_why(rec, free_before_mib, free_after_mib):
    """Why ready_gap gave None, in words for the start line (outside review: the line named the cap for every reason)."""
    if free_before_mib is None or free_after_mib is None:
        return "the free GPU memory could not be read " + ("before" if free_before_mib is None else "after") + " the load"
    if not (rec or {}).get("model_mib"):
        return "llama-server printed no model buffer size"
    used = sum(float(rec.get(k) or 0.0) for k in ("model_mib", "context_mib", "compute_mib", "draft_mib"))
    gap = float(free_before_mib) - float(free_after_mib) - used
    if gap < 0:
        return f"the free memory fell by less than the printed buffers ({-gap:.0f} MiB less: another program freed GPU memory during the load)"
    return (f"{gap:.0f} MiB is outside 0..{READY_GAP_CAP_MIB} MiB (another program took GPU memory during the load)")


def process_gap(rec, dedicated_mib):
    """LAUNCHER-1690, Windows: what llama-server itself holds in dedicated GPU memory (the '\\GPU Process Memory' counter of its own process, read after it is
    ready) minus the buffers its log printed. Only this process is in that figure, so other programs' growth cannot enter it. None when a figure is missing or
    the result is outside 0..READY_GAP_CAP_MIB."""
    try:
        if dedicated_mib is None or not (rec or {}).get("model_mib"):
            return None
        used = sum(float(rec.get(k) or 0.0) for k in ("model_mib", "context_mib", "compute_mib", "draft_mib"))
        gap = float(dedicated_mib) - used
    except (TypeError, ValueError):
        return None
    return round(gap, 1) if 0 <= gap <= READY_GAP_CAP_MIB else None


def merge_overhead(old, gap_mib, at, how):
    """LAUNCHER-1690: an overhead entry keeps a window of its last BUFFER_WINDOW figures ([value, at, how]: "ready" for a ready-time reading, "exit" for an
    exit table) and plans with the largest. An exit-table figure no longer overwrites what ready-time loads learned (critic note bf170fcd, rule 8)."""
    o = old if isinstance(old, dict) else {}
    recent = [list(x[:3]) + ([] if len(x) > 2 else ["ready" if o.get("how") == "ready" else "exit"])
              for x in (o.get("recent") or []) if isinstance(x, list) and len(x) >= 2 and isinstance(x[0], (int, float))]
    if not recent and isinstance(o.get("gap_mib"), (int, float)):
        recent = [[o["gap_mib"], o.get("at"), o.get("how") or "exit"]]        # an entry stored before the window counts as one
    recent = (recent + [[float(gap_mib), at, how]])[-BUFFER_WINDOW:]
    best = plan_overhead(recent)
    out = {k: v for k, v in o.items() if k not in ("gap_mib", "at", "how", "recent")}
    out.update({"gap_mib": best[0], "at": best[1], "how": best[2], "recent": recent})
    return out


def save_ready_gap(cache_dir, machine, build, engine, free_source, gap_mib, at=None):
    """LAUNCHER-1690: store a ready-time overhead as the largest of this machine's, build's and engine's last BUFFER_WINDOW (8) for this free-figure source.
    Stored under the MTP-off key the plan reads (the draft's buffers are in the figures subtracted). Returns the figure the plan will use, or None. Never raises."""
    if not (machine and build) or gap_mib is None:
        return None
    try:
        with _store_lock(cache_dir):
            d = _read(cache_dir)
            key = _key(machine, build, engine, False, free_source)
            ent = merge_overhead(d["overhead"].get(key), gap_mib, at or time.strftime("%Y-%m-%d %H:%M"), "ready")
            ent["free_source"] = free_source
            best = [ent["gap_mib"]]
            d["overhead"].pop(key, None)
            d["overhead"][key] = ent
            for o in list(d["overhead"])[:-KEEP]:
                del d["overhead"][o]
            _write(cache_dir, d)
        return best[0]
    except (OSError, TypeError, ValueError):
        return None


def _repair_stored(kind, e, engine):
    """LAUNCHER-2049 (rule 8): a stored buffers or overhead entry made fit for the merge save() does with a new load: -> (the entry to merge into, or None
    when it is replaced; the words for what was dropped, empty when nothing was). Only what the merge reads is checked (critic-2 9d093b3a F1): the
    by_engine shape, THIS engine's own window (its compute / context *_recent windows), the entry's top level only when it has no by_engine (an older
    store), and the overhead's recent window. A broken part is dropped and the rest kept; another engine's window is never read, so it is kept as it is.
    Before, such a part made save() fail with nothing printed, and that load was never recorded again."""
    if e is None:
        return None, []
    if not isinstance(e, dict):
        return None, [f"it is of type {type(e).__name__}, not a dict: dropped"]
    notes = []
    def fix_recent(w, where):
        for k in (("recent",) if kind == "overhead" else ("compute_mib_recent", "context_mib_recent")):
            if w.get(k) and not isinstance(w[k], list):
                notes.append(f"{where}{k} (of type {type(w[k]).__name__}) dropped")
                w.pop(k)
    if kind == "overhead":
        fix_recent(e, "its ")
        return e, notes
    eng = str(engine or "stock")
    by = e.get("by_engine")
    if by and not isinstance(by, dict):
        notes.append(f"its by_engine (of type {type(by).__name__}) dropped, its own fields kept as an older store's")
        e.pop("by_engine")
        by = None
    if by:
        own = by.get(eng)
        if own is not None and not isinstance(own, dict):
            notes.append(f"its {eng!r} window (of type {type(own).__name__}) dropped, {'the other windows' if len(by) > 1 else 'nothing else'} kept")
            by.pop(eng)
        elif isinstance(own, dict):
            fix_recent(own, f"its {eng!r} window's ")
    else:
        fix_recent(e, "its ")
    return e, notes


def _warn(line):
    print(line, file=sys.stderr, flush=True)


def save(cache_dir, machine, build, model, ctx, ub, kv, engine, mtp, ent, free_source=None, base=None, fa=None, patches=None, fit=None):
    """Write the entries (atomic, private); returns True when something was written. Never raises."""
    if not (machine and build and model) or not ent:
        return False
    try:
        with _store_lock(cache_dir):
            d = _read(cache_dir)
            run_ub, run_kv = int(ent.get("at_ub") or ub or 0), ent.get("at_kv") or kv_name(kv)      # LAUNCHER-1480: what really ran, for every keyed entry
            bkey = _key(machine, build, model, int(ctx), run_ub, run_kv)
            ekey = _key(machine, build, model, int(ctx), run_ub, run_kv, engine, bool(mtp))
            if base and isinstance(ent.get("buffers"), dict):
                ent["buffers"].update(base=base, engine=engine, mtp=bool(mtp), fa=fa, **({"patches": sorted(patches)} if patches is not None else {}))
                if fit and fit[0]:      # LAUNCHER-1592 B': this build's llama-fit-params figure for the same plan, in its own fields: never read as a buffer, a donor figure or a size
                    ent["buffers"]["fit_mib"], ent["buffers"]["fit_recipe"] = round(float(fit[0]), 1), fit[1]      # LAUNCHER-1521: what this load was measured on, none of it in the key (lookup's other-build fallback matches it)
            for kind, key in (("weights", _key(machine, build, model, bool(mtp))), ("buffers", bkey), ("overhead", _key(machine, build, engine, bool(mtp), free_source)),
                              ("drafts", bkey), ("edges", ekey)):
                if kind in ent:
                    if kind in ("buffers", "overhead"):         # merged with the stored entry; weights, drafts and edges entries are replaced, never merged
                        fixed, notes = _repair_stored(kind, d[kind].get(key), engine)
                        if notes:
                            _warn(f"njae: load record: the stored {kind} entry {key}: " + "; ".join(notes) + "; this load is recorded")
                            if fixed is None:
                                d[kind].pop(key, None)
                            else:
                                d[kind][key] = fixed
                    if kind == "buffers" and isinstance(ent[kind], dict) and "fit_mib" not in ent[kind]:
                        prev = _own_window(d[kind].get(key), engine)      # LAUNCHER-2033 N1: this engine's own figure, never the other engine's on the top level
                        if isinstance(prev, dict) and prev.get("fit_mib") and prev.get("fit_recipe") and prev.get("base") == ent[kind].get("base") and prev.get("fa") == ent[kind].get("fa"):
                            ent[kind]["fit_mib"], ent[kind]["fit_recipe"] = prev["fit_mib"], prev["fit_recipe"]      # critic-opus-25 R3: same build and plan: an auto-tune save keeps this build's figure
                    if kind == "buffers" and isinstance(ent[kind], dict):
                        ent[kind] = keep_largest_buffers_by_engine(d[kind].get(key), ent[kind], engine)      # LAUNCHER-1688
                    if kind == "overhead" and isinstance(ent[kind], dict) and isinstance(ent[kind].get("gap_mib"), (int, float)):
                        _o = merge_overhead(d[kind].get(key), ent[kind]["gap_mib"], ent[kind].get("at"), "exit")      # LAUNCHER-1690: joins the window, never overwrites it
                        _o["free_source"] = ent[kind].get("free_source")
                        ent[kind] = _o
                    d[kind].pop(key, None)
                    d[kind][key] = ent[kind]
                    for old in list(d[kind])[:-KEEP]:
                        del d[kind][old]
            if "edge_ok" in ent:                                   # a load at this value came up: a failure recorded at this value or a higher one is out of date
                e = d["edges"].get(ekey)
                if isinstance(e, dict) and isinstance(e.get("fail_ncmoe"), int) and e["fail_ncmoe"] >= ent["edge_ok"]:
                    del d["edges"][ekey]
            _write(cache_dir, d)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _buffers_entry(d, machine, build, model, ctx, run_ub, run_kv):
    return d["buffers"].get(_key(machine, build, model, int(ctx), int(run_ub or 0), run_kv if isinstance(run_kv, str) else kv_name(run_kv)))


def stored_fit(cache_dir, machine, build, model, ctx, run_ub, run_kv, fa, recipe, engine):
    """(figure, recipe) already stored beside this build's load of this plan with this probe recipe, else None (critic-opus-25 H1). Read through `engine`'s own
    window (LAUNCHER-2033: the entry's top level is the engine loaded last, its flash-attention setting and fit figure not this engine's)."""
    try:
        e = _buffers_entry(_read(cache_dir), machine, build, model, ctx, run_ub, run_kv)
        e = _engine_view(e, engine) if isinstance(e, dict) else e
        if isinstance(e, dict) and recipe and e.get("fit_recipe") == recipe and e.get("fa") == fa and isinstance(e.get("fit_mib"), (int, float)) and e["fit_mib"] > 0:
            return float(e["fit_mib"]), e["fit_recipe"]
    except Exception:
        pass
    return None


def store_fit(cache_dir, machine, build, model, ctx, run_ub, run_kv, fit, engine):
    """Add the fit figure to the buffers entry a load already wrote (it changes nothing else); True when written. LAUNCHER-2033: into `engine`'s own window
    (and the top level only while the top level is that engine's), so another engine never reads it as its own."""
    try:
        with _store_lock(cache_dir):
            d = _read(cache_dir)
            e = _buffers_entry(d, machine, build, model, ctx, run_ub, run_kv)
            if not isinstance(e, dict):
                return False
            fig = {"fit_mib": round(float(fit[0]), 1), "fit_recipe": fit[1]}
            sub = (e.get("by_engine") or {}).get(str(engine or "stock"))
            if isinstance(sub, dict):
                sub.update(fig)
            if not isinstance(sub, dict) or str(e.get("engine") or "stock") == str(engine or "stock"):
                e.update(fig)
            _write(cache_dir, d)
        return True
    except (OSError, TypeError, ValueError):
        return False


class Recorder:
    """Collects one llama-server's log lines (feed) and stores what they measured (finish). ctx: the plan's dict with cache_dir, machine, build, model, ctx, ub,
    kv, engine, mtp, gpu_expert_mib, free_plan_mib, free_source. Writes at most twice: when the server is ready (load figures) and at exit (the exit table)."""
    def __init__(self, ctx):
        self.ctx, self.lines, self.saved, self.loaded = ctx, [], 0, False
        self.note = None                       # LAUNCHER-1480: why this load's buffer sizes were not stored as planned (the launcher says it once), or None

    def served_oom(self):
        """LAUNCHER-1433: this MTP server ran out of GPU memory while serving: store it for the next plan (save_served_oom). True when written."""
        c = self.ctx
        if not c.get("mtp"):
            return False
        return save_served_oom(c.get("cache_dir"), c.get("machine"), c.get("build"), c.get("model"), c.get("ctx"), c.get("ub"), c.get("kv"), c.get("engine"),
                               True, c.get("n_cpu_moe"), draft_ub=c.get("draft_ub"))

    def feed(self, line):
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        oom_line = bool(VK_OOM_RE.search(line))
        if "model loaded" in line:
            self.loaded = True                 # from here on an allocation failure is the running server's (the plugin's long-prompt block), not a failed load
        if self.loaded and (oom_line or "MiB on device" in line or "failed to allocate" in line):
            return
        if (oom_line or "buffer size" in line or "memory_breakdown" in line or "creating MTP draft context" in line or "llama_context: n_" in line or "llama_kv_cache: size" in line
                or "adding speculative implementation" in line or "load_model: initializing" in line or "sharing the compute buffers of the parent context" in line
                or "MiB on device" in line or "failed to allocate" in line):
            self.lines.append(line)

    def _probe_later(self, run_ub, run_kv):
        """critic-opus-25 H1: this build's fit figure for the plan just loaded, run beside the server (never on the stderr reader), stored into the entry the load wrote, its time said once."""
        c = self.ctx
        t0 = time.monotonic()
        try:
            fit = c["fit_probe"](run_ub)
        except Exception:
            fit = None
        secs = time.monotonic() - t0
        ok = bool(fit and fit[0]) and store_fit(c["cache_dir"], c["machine"], c["build"], c["model"], c["ctx"], run_ub, run_kv, fit, engine=c.get("engine"))
        try:
            if c.get("say"):
                c["say"](f"njae: fit-params probe for the next kit's first start: {'stored' if ok else 'no figure'} ({secs:.1f} s, run beside the server)")
        except Exception:
            pass

    def finish(self):
        c = self.ctx
        rec = parse_log(self.lines)
        if not rec:
            return {}
        self.last_rec = rec                    # LAUNCHER-1690: the buffers this load printed, for the ready-time overhead
        ent = entries(rec, c["ctx"], c.get("ub"), c.get("kv"), c.get("engine"), c.get("mtp"), c.get("gpu_expert_mib"), c.get("free_plan_mib"), c.get("free_source"),
                      n_cpu_moe=c.get("n_cpu_moe"), free_now_mib=c.get("free_now_mib"))
        self.note = ent.get("why_not") or self.note
        if self.saved:                         # LAUNCHER-1688/1690 (outside review): finish runs at "model loaded" and again at exit; one run enters the buffer window once,
            ent.pop("buffers", None)           # and its exit-table overhead only when no ready-time figure was stored for it
        if c.get("ready_gap_saved"):
            ent.pop("overhead", None)
        fit = None
        want_probe = False
        if isinstance(ent.get("buffers"), dict) and ent["buffers"].get("compute_mib") and c.get("fit_probe") and other_build_fit_on():
            # critic-opus-25 H1: the probe runs once per build, plan and recipe, and never on the reader thread: a figure this build already stored for this plan is carried over
            have = stored_fit(c["cache_dir"], c["machine"], c["build"], c["model"], c["ctx"], ent.get("at_ub") or c.get("ub"), ent.get("at_kv") or c.get("kv"), c.get("fa"), c.get("fit_recipe"), engine=c.get("engine"))
            if have:
                fit = have
            else:
                want_probe = not getattr(self, "_fit_started", False)
        if save(c["cache_dir"], c["machine"], c["build"], c["model"], c["ctx"], c.get("ub"), c.get("kv"), c.get("engine"), c.get("mtp"), ent, free_source=c.get("free_source"), base=c.get("base"), fa=c.get("fa"), patches=c.get("patches"), fit=fit):
            self.saved += 1
        if want_probe:
            self._fit_started = True
            self._fit_thread = threading.Thread(target=self._probe_later, args=(ent.get("at_ub") or c.get("ub"), ent.get("at_kv") or c.get("kv")), daemon=True)
            self._fit_thread.start()
        if self.loaded and c.get("cache_mib"):
            save_cache_ok(c["cache_dir"], c["machine"], c["build"], c["model"], c["ctx"], c.get("kv"), c.get("engine"), c["cache_mib"])     # LAUNCHER-1200
        return ent
