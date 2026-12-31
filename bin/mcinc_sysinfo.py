# mcinc_sysinfo: part of bin/moe_cache.py (small helpers, disk, commit bar, GPU and CPU discovery, RAM limits; CLEANUP-1697 P4), run into its globals
# ---- small helpers ----

def model_parts(model):
    m = re.search(r"-\d{5}-of-(\d{5})\.gguf$", model)
    if m:
        # the folder and file name are the user's text: '[', '*' and '?' in them match themselves, only the shard number is a wildcard
        return sorted(glob.glob(glob.escape(model[:m.start()]) + "-[0-9][0-9][0-9][0-9][0-9]-of-" + m.group(1) + ".gguf"))
    return [model]


HDD_LOAD_GBS = (0.08, 0.2)   # assumed sequential read of a hard disk, GB/s: general figure, NOT measured on our machines (LAUNCHER-1758); only a hard disk (disk_kind) uses it


def loading_line(model, kind=None, fsclass=None):
    """CACHE-181: one line before llama-server starts: how much is read and a rough time. The range is from a slow SATA SSD (0.5 GB/s) to a fast NVMe
    drive (3 GB/s); a file already in the OS page cache loads faster, so it is an upper bound for a cold load, not a promise.
    LAUNCHER-1758: `kind` is disk_kind() ('SSD', 'HDD' or None); a hard disk gets its own, slower range (the SSD range gives the figures of a fast drive; a hard disk is slower, the real time was not measured).
    LAUNCHER-1761: `fsclass` is drive_fs_class(model)[0]: a share gets no SSD range (the time is the network's); an unknown kind says the range assumes an SSD (not for memory)."""
    try:
        gb = sum(os.path.getsize(f) for f in model_parts(model)) / 1e9
    except OSError:
        return "njae: loading the model (size unknown); a first load of a big model can take minutes, the server prints when it is ready"
    if fsclass == "share":
        return f"njae: loading {gb:.1f} GB from a network share or another file system that is not a local drive; the time depends on the network and its server (no estimate), the server prints when it is ready"
    if kind == "HDD":
        lo, hi = max(1, round(gb / HDD_LOAD_GBS[1])), max(2, round(gb / HDD_LOAD_GBS[0]))
        return (f"njae: loading {gb:.1f} GB from what the system reports as a hard disk, about {lo}-{hi} s on a cold start (assumed {HDD_LOAD_GBS[0]}-{HDD_LOAD_GBS[1]} GB/s, not measured; "
                f"less when the file is already cached); the server prints when it is ready")
    lo, hi = max(1, round(gb / 3.0)), max(2, round(gb / 0.5))
    unk = "" if kind == "SSD" or fsclass == "memory" else "; the type of this drive is not known, the range assumes an SSD"
    return (f"njae: loading {gb:.1f} GB, about {lo}-{hi} s on a cold start (assumed 0.5-3 GB/s, not measured: fast NVMe to SATA SSD{unk}; "
            f"less when the file is already cached); the server prints when it is ready")


NOT_A_DRIVE_FS = {t: "a network share" for t in ("nfs", "nfs4", "cifs", "smb3", "smbfs", "sshfs", "fuse.sshfs", "ceph", "glusterfs", "fuse.glusterfs", "afs", "lustre", "beegfs",
                                                  "gpfs", "davfs", "fuse.davfs", "fuse.rclone", "fuse.s3fs", "fuse.gcsfuse", "fuse.juicefs", "juicefs", "fuse.gvfsd-fuse", "fuse.blobfuse2", "fuse.curlftpfs", "fuse.smbnetfs", "fuse.mount-s3")}
NOT_A_DRIVE_FS["autofs"] = "an automount point (not mounted yet) or a share"
NOT_A_DRIVE_FS.update({"9p": "a network or VM share", "virtiofs": "a VM share", "vboxsf": "a VM share", "vmhgfs": "a VM share", "fuse.vmhgfs-fuse": "a VM share",
                       "drvfs": "a Windows folder shared into WSL", "tmpfs": "memory", "ramfs": "memory"})
MAX_DRIVE_GBS = 16.0         # ASSUMED bar, not measured: random 1 MiB reads above this are taken as memory (a PCIe 5 NVMe reads about 14 GB/s sequential; a tmpfs read 20.7 GB/s on the laptop,
                             # one 2 s run, forecast). A file system that serves O_DIRECT from RAM at a lower speed (btrfs / ZFS: NOT CHECKED here) is not caught


def _unescape_mount(t):
    """/proc/mounts writes a space, tab, newline and backslash in a mount point as \\040, \\011, \\012 and \\134."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), t)


def fstype_of(path, mounts_text):
    """The file system type of the longest mount point holding `path`, from /proc/mounts text (the LAST line wins when two mounts sit on one point: an automount
    line comes before the real mount); None when unknown (LAUNCHER-1758)."""
    real, best = os.path.realpath(path), ("", None)
    for line in mounts_text.splitlines():
        f = line.split()
        if len(f) < 3:
            continue
        mnt = _unescape_mount(f[1])
        if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best[0]):
            best = (mnt, f[2])
    return best[1]


def drive_fs_class(path, mounts_text=None, remote=None):
    """LAUNCHER-1761: "share" (a network or VM share, an automount), "memory" (tmpfs, ramfs, a RAM disk) or None, from the mount type (Linux) or `remote` (Windows, _win_remote).
    A class, not text: callers branch on it. Returns (class, phrase)."""
    why = None
    if remote:
        why = remote if isinstance(remote, str) else "a network share"
    elif not WINDOWS:
        try:
            if mounts_text is None:
                mounts_text = open("/proc/mounts", encoding="utf-8", errors="replace").read()
            why = NOT_A_DRIVE_FS.get(fstype_of(path, mounts_text) or "")
        except OSError:
            pass
    if not why:
        return None, None
    return ("memory" if "memory" in why else "share"), why


def drive_fs_problem(path, gbs=None, mounts_text=None, remote=None):
    """LAUNCHER-1758 (review CACHE-1746 R10): a sentence when the figure of drive_read_speed cannot describe a drive, else None. Three cases: the file system is
    a network share or memory (drive_fs_class), or the figure is above MAX_DRIVE_GBS (an assumed bar). Call it without `gbs` first: a share needs no 4 s read."""
    cls, why = drive_fs_class(path, mounts_text, remote)
    if cls == "memory":
        return "this file is in memory, so a read test would show memory, not a drive"
    if cls:
        return f"this file is on {why}, so a read test would show that, not a drive; experts that miss the cache are read over that connection, which is usually slower than a local drive"
    if gbs is not None and gbs > MAX_DRIVE_GBS:
        return f"it read {gbs:.0f} GB/s, more than a single drive is assumed to (above {MAX_DRIVE_GBS:.0f}): the file system probably answered from memory (or this is a striped array of several drives)"
    return None


def _win_remote(path):
    """On Windows: a phrase when `path` is on a network drive (GetDriveTypeW 4) or a RAM disk (6), else None; None elsewhere or when it cannot be asked.
    The real path is used, so a link to a share is seen too."""
    if not WINDOWS:
        return None
    try:
        import ctypes
        root = os.path.splitdrive(os.path.realpath(path))[0] + "\\"
        t = ctypes.windll.kernel32.GetDriveTypeW(root)
        return "a network share" if t == 4 else "a RAM disk (memory)" if t == 6 else None
    except Exception:
        return None


def cached_disk_kind(path):
    """LAUNCHER-1758: disk_kind (SSD / HDD / None) of the drive holding `path`. Linux reads sysfs (fast). Windows starts PowerShell (about a second), so a found kind
    is kept per drive letter in CACHE_DIR/drive-kind.json for 30 days (an unknown answer too). Never raises."""
    try:
        from moe_cache_pick import disk_kind
        if not WINDOWS:
            return disk_kind(path)
        letter = os.path.splitdrive(os.path.abspath(path))[0].rstrip(":").upper()
        f = os.path.join(CACHE_DIR, "drive-kind.json")
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:                 # OSError, bad JSON, or a file nested so deep that json raises RecursionError (critic c5a14244 L2): a miss, rewritten below
            d = {}
        e = d.get(letter) if isinstance(d, dict) else None
        try:
            fresh = isinstance(e, dict) and 0 <= time.time() - float(e.get("t", 0)) < 30 * 86400      # a time in the future is a miss too
        except (TypeError, ValueError, OverflowError):      # OverflowError: an integer too large for a float in a corrupt file (critic 2febfc85 L6); it is rewritten below
            fresh = False
        if fresh and e.get("kind") in ("SSD", "HDD", "unknown"):
            return e["kind"] if e["kind"] != "unknown" else None       # an unknown answer is kept too: PowerShell is not started on every launch (critic e9bde103 N1)
        k = disk_kind(path)
        if letter:
            try:
                tmp = None
                d = d if isinstance(d, dict) else {}
                d[letter] = {"kind": k or "unknown", "t": time.time()}
                os.makedirs(CACHE_DIR, exist_ok=True)
                tmp = f"{f}.{os.getpid()}.tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(d, fh)
                os.replace(tmp, f)
            except OSError:
                try:
                    if tmp:
                        os.remove(tmp)
                except OSError:
                    pass                                             # a failed write keeps the answer
        return k
    except Exception:
        return None


def plugin_off_line(line):
    """True for the plugin's lines that say it is not caching (setup failed, NJAE_DISABLE, wrong backend API); its other "refused" lines
    (a working-set minimum or memory Windows did not grant) are warnings of a plugin that keeps running."""
    return b"plugin disabled" in line or b"not loaded, the model loads the normal way" in line

SLOW_DRIVE_GBS = 1.0      # random 1 MiB reads. PC NVMe drives: 3.1 (C:) and 4.5 GB/s (D:); the plugin's own read rate followed the probe (0.74 vs 0.70
                          # C:/D:) but 122B decode differed by 2 % at 98 % hits (RESULTS 61): only SATA / HDD / USB speeds are worth a warning


def drive_read_speed(path, seconds=4.0, block=1 << 20, threads=4):
    """Random reads of `block` bytes from `path` that bypass the file cache (FILE_FLAG_NO_BUFFERING / O_DIRECT), `threads` at a time for
    `seconds` (idea N8: two same-size runs on the PC differed only by drive). -> GB/s, or None when unbuffered reads are not possible here."""
    import random
    size = os.path.getsize(path) // block * block
    if size < 64 * block:
        return None
    stop = time.time() + seconds
    done = [0] * threads
    def opener():
        if WINDOWS:
            import ctypes
            k = ctypes.windll.kernel32
            k.CreateFileW.restype = ctypes.c_void_p
            k.VirtualAlloc.restype = ctypes.c_void_p
            h = k.CreateFileW(path, 0x80000000, 7, None, 3, 0x20000000, None)        # GENERIC_READ, share all, OPEN_EXISTING, NO_BUFFERING
            if h in (None, ctypes.c_void_p(-1).value):
                return None
            buf = k.VirtualAlloc(None, block, 0x3000, 4)                              # page-aligned, as unbuffered reads need
            got = ctypes.c_uint32()
            def read(off):
                if not k.SetFilePointerEx(ctypes.c_void_p(h), ctypes.c_int64(off), None, 0):
                    return 0
                return got.value if k.ReadFile(ctypes.c_void_p(h), ctypes.c_void_p(buf), block, ctypes.byref(got), None) else 0
            def close():
                k.CloseHandle(ctypes.c_void_p(h)); k.VirtualFree(ctypes.c_void_p(buf), 0, 0x8000)
            return read, close
        import mmap
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
        except OSError:
            return None
        buf = mmap.mmap(-1, block)                                                       # page-aligned, as O_DIRECT needs
        def read(off):
            try:
                return os.preadv(fd, [buf], off)
            except OSError:
                return 0
        return read, lambda: (os.close(fd), buf.close())
    def worker(i, rw):
        read, close = rw
        rnd = random.Random(i)
        try:
            while time.time() < stop:
                n = read(rnd.randrange(size // block) * block)
                if n <= 0:
                    break
                done[i] += n
        finally:
            close()
    rws = [opener() for _ in range(threads)]
    if not all(rws):
        for rw in rws:
            if rw:
                rw[1]()
        return None
    t0 = time.time()
    ts = [threading.Thread(target=worker, args=(i, rw)) for i, rw in enumerate(rws)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return sum(done) / (time.time() - t0) / 1e9 if sum(done) else None


def _win_memstatus():
    """CLEANUP-1087: the one GlobalMemoryStatusEx call of this file: the filled MEMORYSTATUSEX struct, or None when the call fails. Windows only (callers check WINDOWS)."""
    import ctypes
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32), ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64), ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    return m if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None


def win_memory():
    """(total, available) bytes on Windows (GlobalMemoryStatusEx); (None, None) elsewhere or on failure."""
    if not WINDOWS:
        return None, None
    try:
        m = _win_memstatus()
        if m:
            return float(m.ullTotalPhys), float(m.ullAvailPhys)
    except Exception:
        pass
    return None, None


def win_commit():
    """(commit limit, commit still free) bytes on Windows: RAM + page file that programs may still be promised (GlobalMemoryStatusEx ullTotalPageFile /
    ullAvailPageFile); (None, None) elsewhere. When it runs out, allocations fail although RAM looks free: llama-server's prompt cache then failed
    ("bad allocation") and llama.cpp crashed (PC, RESULTS 73). Vulkan's GPU allocations count here; the plugin's file-view expert cache does not."""
    if not WINDOWS:
        return None, None
    try:
        m = _win_memstatus()
        if m:
            return float(m.ullTotalPageFile), float(m.ullAvailPageFile)
    except Exception:
        pass
    return None, None


def commit_limit_crosscheck(py_limit, typeperf_text, tol=0.03):
    """TOOLS-1642 item 14.6: (agree, one line) comparing the commit limit the launcher reads (GlobalMemoryStatusEx ullTotalPageFile) with Windows' own counter
    `typeperf "\\Memory\\Commit Limit" -sc 1` (text). The outside 8 GB laptop's launcher said 40.9 GB while its machine profile said 46.7-49.4 GB; which one is right was not
    settled. (None, text) when the counter could not be read. Pure: the Windows calls are the caller's."""
    import moe_cache_record as rr
    vals = [v for v in rr.parse_typeperf(typeperf_text or "").values() if v > 0]
    if not vals or not py_limit:
        return None, "commit limit cross-check: Windows' own counter could not be read (typeperf \"\\Memory\\Commit Limit\")"
    tp = vals[0]
    ok = abs(tp - py_limit) <= tol * max(tp, py_limit)
    return ok, (f"commit limit: launcher reads {py_limit / 1e9:.1f} GB (GlobalMemoryStatusEx), Windows' counter says {tp / 1e9:.1f} GB" + ("" if ok else
                ": they differ by more than 3 %; please report both numbers with the page file sizes (Win32_PageFileUsage)"))


def commit_bar(commit_limit, gpu_mib=None):
    """TOOLS-1642 item 6: (bar, keep) in bytes for `check`'s commit line: the free commit this machine wants before a start = the GPU's own memory (Vulkan charges GPU allocations to
    commit; the detected card, not a 16 GB card of ours) + what the launcher's commit stage keeps free after a load (planner/commit_guard.py: max(6 GB, 12.5 % of the limit)).
    Before: one fixed bar and one fixed card size in the words, on every machine (an 8 GB laptop was told about a card twice its size). No GPU found: the keep alone."""
    keep = max(6e9, 0.125 * float(commit_limit or 0))
    return keep + (float(gpu_mib) * 2**20 if gpu_mib else 0.0), keep


def commit_bar_words(bar, keep, gpu_mib=None):
    """The reason for a commit_bar() in plain words (the detected GPU size when it is known)."""
    if gpu_mib:
        return (f"this machine's {gpu_mib / 1024:.0f} GB GPU memory plus the {keep / 1e9:.0f} GB the launcher keeps free = {bar / 1e9:.1f} GB wanted free "
                "(llama-server's own buffers are in the kept part)")
    return f"{bar / 1e9:.0f} GB is kept free by the launcher (no GPU found, so no GPU memory is counted)"


def commit_plan(commit_free, vram_gib, cram_mib, margin_gib=2.0, min_state_mib=None):
    """How much prompt cache (MiB) fits in Windows' free commit next to the GPU allocations (Vulkan charges them to commit) and a margin:
    (cache-ram MiB to use, short: True when even with no prompt cache the commit is too tight). Pure, so it is tested without Windows.
    LAUNCHER-1473: with min_state_mib (the saved state of a small conversation, MIN_CACHED_TOKENS; conv_state_parts) a size that fits but cannot hold
    even that is 0: such a cache keeps nothing and drops every conversation silently."""
    need_base = (float(vram_gib or 0) + margin_gib) * 2**30
    room_mib = int(max(0.0, commit_free - need_base) / 2**20)
    return cache_floor_mib(min(int(cram_mib), room_mib), min_state_mib), commit_free < need_base


MIN_CACHED_TOKENS = 4096       # LAUNCHER-1473: a prompt cache that cannot hold a conversation of this many tokens is set to 0 (main38's pick, 12-10: "say 4k tokens")


def cache_floor_mib(cram_mib, min_state_mib):
    """LAUNCHER-1473: a prompt cache that cannot hold even a small conversation (min_state_mib; None = unknown: kept) is 0. llama-server (server-slot-sched.cpp
    alloc: 'prompt state size ... exceeds cache size limit ..., skipping') does not save a state bigger than the cache, but still clears the idle slot it
    came from (server-context.cpp cache_idle_slots), so that conversation is gone with no error. Laptop 2026-12-10: a 31k-token Qwen3.6-35B-A3B q8_0 state
    is 516 MiB; --cache-ram 512 dropped it three times in one run (raw record kept outside this repository). A cache that holds small
    conversations but not long ones is kept (the owner kept today's sizes, 12-10); cache_reach_line says how long a conversation it holds."""
    cram_mib = int(cram_mib)
    if min_state_mib and 0 < cram_mib < min_state_mib:
        return 0
    return cram_mib


def conv_state_parts(model, ctx, kv):
    """(fixed MiB, MiB per token) of one conversation's saved state: recurrent state + KV cache for one slot, as gguf_plan.kv_bytes sizes it (n_seq=1).
    A lower bound: the server's entry also carries the context checkpoints (516 MiB measured against 389 estimated at 31k tokens, Qwen3.6-35B-A3B q8_0).
    None when the header cannot be read or the layout is not modelled."""
    try:
        planner_path()
        import gguf_plan
        fixed = gguf_plan.kv_bytes(model, 0, kv_q8=kv, n_seq=1)
        full = gguf_plan.kv_bytes(model, int(ctx), kv_q8=kv, n_seq=1)
    except Exception:
        return None
    if fixed is None or not full or int(ctx) <= 0 or full <= fixed:
        return None
    return fixed / 2**20, (full - fixed) / 2**20 / int(ctx)


CKPT_MIN_STEP = 8192          # llama-server's checkpoint_min_step (common.h): user turns closer than this to the last checkpoint get none
CKPT_DEFAULT = 32             # llama-server's n_ctx_checkpoints default (common.h); the launcher passes 8 in agent mode


def conv_state_mib_ckpt(parts, tokens, n_ckpt):
    """A saved conversation's size (MiB) with its context checkpoints: KV + recurrent state, plus n_ckpt copies of the recurrent state (a checkpoint of a
    hybrid model is that state; server-context.cpp create_checkpoint). Laptop 2026-12-10, Qwen3.6-35B-A3B q8_0, one 31,477-token prompt: 62.8 + 326.6 +
    2 x 62.8 = 515 MiB estimated, 516 MiB measured (the server's 'prompt state size 515.765 MiB'; raw record kept outside this repository)."""
    return parts[0] + parts[1] * tokens + parts[0] * n_ckpt


CKPT_PER_PROMPT = 3          # checkpoints of one chat prompt (work/llama-0098/tools/server/server-context.cpp): two near its end, and one at the start of the last user
                             # message (4599-4604, 4639). The near-end ones: the prompt's last batches break 4 + n_ubatch and 4 tokens before its end (4610-4625), and a
                             # checkpoint is taken at the start of a batch, before that batch is decoded (4684-4688; allowed there by near_prompt_end, 4636 / 4662), so
                             # they hold the state 4 + n_ubatch and 4 tokens before the end (the source's own comment, 4609-4612), not the state at the end.
                             # A raw /completion prompt has no chat session, so no user spans (server-task.h 310-318), and keeps 2 (laptop 12-10: 515 MiB estimated
                             # with 2, 516 measured on /completion); the reach line counts 3 and says "chat prompt" (a raw prompt reaches one checkpoint further).


def ckpt_min_step(extra=()):
    """llama-server's checkpoint interval for this start: --checkpoint-min-step N after -- (at least 1), else its default CKPT_MIN_STEP (agent-ttft Codex 65e992aa:
    a lower interval keeps more checkpoints than a budget at the default counts)."""
    v = arg_after(list(extra), "--checkpoint-min-step")
    return max(1, int(v)) if v is not None and re.fullmatch(r"-?[0-9]+", str(v)) else CKPT_MIN_STEP


def cache_reach_tokens(cram_mib, parts, max_ckpt, chat, step=CKPT_MIN_STEP):
    """The longest conversation (tokens) a prompt cache of cram_mib holds. One long prompt keeps CKPT_PER_PROMPT checkpoints; a long chat also keeps one
    per earlier user turn that starts more than CKPT_MIN_STEP tokens after the last checkpoint (server-context.cpp 4599-4604: the batch breaks there, and
    4679-4683 creates one), so at most one per CKPT_MIN_STEP tokens; never more than max_ckpt (2750: the oldest is dropped)."""
    def size(t):
        n = min(max_ckpt, CKPT_PER_PROMPT + (t // step if chat else 0))
        return conv_state_mib_ckpt(parts, t, n)
    lo, hi = 0, 1 << 22
    while lo < hi:                  # the largest t with size(t) <= cram (size grows with t)
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if size(mid) <= cram_mib else (lo, mid - 1)
    return lo


def idle_keep_on(a, ls):
    """PREFILL-093: True when the server keeps an idle conversation too big for --cache-ram in its KV cache (patch 0111 in the kit's llama.cpp, not --exact,
    LLAMA_IDLE_KEEP_UNCACHED not 0: llama.cpp reads a value starting with 0 as off)."""
    m = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
    v = os.environ.get("LLAMA_IDLE_KEEP_UNCACHED")
    return bool(m and "0111" in m.group(1).split(",") and not getattr(a, "exact", False) and not (v is not None and v.startswith("0")))


def cache_reach_line(cram, parts, ctx, extra=(), keep_idle=False):
    """LAUNCHER-1473: one start line saying about how long a conversation the prompt cache holds, when that is shorter than the context; None otherwise.
    Two estimates: one long chat prompt (CKPT_PER_PROMPT = 3 checkpoints; a raw /completion prompt keeps 2, so it reaches a little further) and a long
    chat of many turns (those 3 plus one per 8k+ tokens, up to --ctx-checkpoints)."""
    if not parts or cram is None or not re.fullmatch(r"[0-9]+", str(cram)) or int(cram) <= 0:
        return None
    cp = arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    max_ckpt = int(cp) if cp is not None and re.fullmatch(r"[0-9]+", str(cp)) else CKPT_DEFAULT
    step = ckpt_min_step(extra)
    one = min(cache_reach_tokens(int(cram), parts, max_ckpt, chat=False, step=step), int(ctx))
    chat = min(cache_reach_tokens(int(cram), parts, max_ckpt, chat=True, step=step), int(ctx))
    if chat >= int(ctx):
        return None
    if one < 1000:
        return (f"njae: prompt cache {cram} MiB cannot hold a conversation of this model (a short one already needs about "
                f"{conv_state_mib_ckpt(parts, 1000, min(max_ckpt, CKPT_PER_PROMPT)):.0f} MiB): conversations are not kept. -- --cache-ram MiB changes it")
    k = lambda t: "the whole context" if t >= int(ctx) else f"about {t // 1000}k tokens"
    both = f"{k(one)} for one long chat prompt, {k(chat)} for a long chat of many turns" if chat < one - 999 else k(one)
    ck = (f"; each saved conversation also carries its checkpoints, about {parts[0]:.0f} MiB each, up to {max_ckpt}" if parts[0] >= 1 and max_ckpt > 0 else "")
    later = ("(llama-server skips them; with patch 0111 one stays in the KV cache while its slot is idle and the cells are not needed, else it is processed "
             "again when it comes back)") if keep_idle else "(llama-server skips them, and they are processed again when they come back)"
    return (f"njae: prompt cache {cram} MiB holds a conversation of {both} (estimates from the model's header{ck}); longer ones are not kept "
            f"{later}. -- --cache-ram MiB changes it")


def win_dedicated_vram():
    """{adapter name: dedicated VRAM bytes} from the Windows registry (display adapter class); {} elsewhere or on failure."""
    out = {}
    if not WINDOWS:
        return out
    try:
        import winreg
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as k:
            for i in range(winreg.QueryInfoKey(k)[0]):
                sub = winreg.EnumKey(k, i)
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(k, sub) as d:
                        name = str(winreg.QueryValueEx(d, "DriverDesc")[0]).strip()
                        mem = winreg.QueryValueEx(d, "HardwareInformation.qwMemorySize")[0]
                        out[name] = mem if isinstance(mem, int) else int.from_bytes(bytes(mem), "little")
                except OSError:
                    pass
    except Exception:
        pass
    return out


def win_driver_version(name):
    """DriverVersion (e.g. "32.0.23034.4") of the display adapter called `name` in the Windows registry; "" elsewhere, when not found or on failure."""
    if not WINDOWS:
        return ""
    try:
        import winreg
        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as k:
            for i in range(winreg.QueryInfoKey(k)[0]):
                sub = winreg.EnumKey(k, i)
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(k, sub) as d:
                        if str(winreg.QueryValueEx(d, "DriverDesc")[0]).strip() == name:
                            return str(winreg.QueryValueEx(d, "DriverVersion")[0]).strip()
                except OSError:
                    pass
    except Exception:
        pass
    return ""


DED_SAME = {"graphics", "series", "gpu", "amd", "nvidia", "intel", "qualcomm", "apple", "microsoft", "geforce"}   # the only left-over words that keep the same adapter (with parenthesised driver
# text): Graphics and Series, and a vendor or brand word one of the names leaves out (Radeon RX 7800 XT against AMD Radeon RX 7800 XT)
DED_LAPTOP = {"laptop", "mobile", "max-q"}           # the laptop form of the same chip: the same adapter only when it is the one figure


def dedicated_for(name, ded):
    """DOCS-058 item 19: dedicated VRAM of the adapter `name` that llama.cpp lists, from win_dedicated_vram()'s {registry name: bytes}. Exact name first,
    then the same name after dropping (R), (TM), (C) and extra blanks. Otherwise the registry name and the listed name may differ by a suffix (the
    Vulkan name carries the driver, the registry adds "Graphics"): a name whose words are a run of the other's words (at least 8 letters) is the same adapter when the words
    left over, outside parentheses, are only "Graphics", "Series" or a vendor word (AMD, NVIDIA, Intel, Qualcomm, Apple, Microsoft, GeForce); the largest such match wins. Left-over laptop words (Laptop GPU, Mobile, Max-Q) count only
    when both names are laptop parts and those matches give one figure: a laptop entry never answers for a desktop listing, nor a desktop entry
    for a laptop listing (LAUNCHER-2015: a stale RTX 3080 Laptop GPU entry's 16 GiB read for a desktop RTX 3080 with 10, and a desktop 3080's
    10 GiB for an 8 GiB laptop one). Any other left-over word (Ti, XT, Ada, Generation, Blackwell, a size), or a name inside the other by letters
    only (4070 in 4070S), is another card (LAUNCHER-2012, 2014: a desktop RTX 4060 read a stale RTX 4060 Ti entry's 16 GiB, an RTX 4000 an RTX 4000
    Ada's 20 GiB): not used, and one line says the memory is unknown. -1 = not found."""
    def norm(t):
        t = re.sub(r"\((?:r|tm|c)\)|[\u00ae\u2122\u00a9]", "", t, flags=re.I)
        return re.sub(r"\s+", " ", t).strip().lower()
    if name in ded:
        return ded[name]
    n = norm(name)
    exact = [v for k, v in ded.items() if norm(k) == n]
    if exact:
        return max(exact)
    def within(short, long):          # the words of one name as a run of the other's words (critic-2: "rx 7900 xt" is not inside "rx 7900 xtx")
        s, w = short.split(), long.split()
        for i in range(len(w) - len(s) + 1):
            if w[i:i + len(s)] == s:
                return w[:i] + w[i + len(s):]
        return None
    same, laptop, other = [], [], []
    for k, v in ded.items():
        nk = norm(k)
        if len(nk) < 8 or len(n) < 8:
            continue
        rest = within(n, nk)
        short = n if rest is not None else nk   # the name with fewer words: a left-over laptop word counts only when this one is a laptop part too
        if rest is None:
            rest = within(nk, n)
        if rest is None:
            if n in nk or nk in n:    # inside by letters only: a model letter glued on (4070S, 7900 XTX against XT) is another card
                other.append(k)
            continue
        words = re.sub(r"\([^)]*\)", " ", " ".join(rest)).split()
        if all(w in DED_SAME for w in words):
            same.append(v)
        elif all(w in DED_SAME or w in DED_LAPTOP for w in words) and any(w in DED_LAPTOP for w in short.split()):
            laptop.append(v)
        else:                         # any other word (Ti, XT, Ada, Generation, Blackwell, a size) names another card
            other.append(k)
    if same:
        return max(same)
    if len(set(laptop)) == 1:
        return laptop[0]
    if other or laptop:
        say_once(("dedicated_for", name), f"njae: the registry has no entry for the GPU '{name}', only {'other cards' if other else 'laptop entries with different sizes'}"
                 f" ({', '.join(sorted(other) if other else [f'{x / 2**30:.1f} GiB' for x in sorted(set(laptop))])}): its dedicated memory is unknown,"
                 " so the plan uses the free memory llama.cpp reports for it")
    return -1


def dedicated_vram_of(name, ded):
    """Dedicated VRAM in bytes of the adapter `name` (as llama.cpp lists it) from win_dedicated_vram()'s {registry name: bytes}, matched like pick_gpu_full does (dedicated_for: the
    two names may differ in trademark signs, case or a driver suffix); None when the adapter is not in the registry list (LAUNCHER-991 review: the integrated-GPU checks looked the
    name up exactly, so 'AMD Radeon Graphics (RADV ...)' was not found and an iGPU's shared RAM was planned as VRAM)."""
    d = dedicated_for(name, ded or {})
    return None if d == -1 else d


def pick_gpu(listing, want=None):
    g = pick_gpu_full(listing, want)
    return g[:3] if g else None


USER_DEVICE = [None]      # LAUNCHER-1935: the ONE device the user typed (--device / -dev / LLAMA_ARG_DEVICE), set by gpu_stage for this plan; the re-reads after a failed load use it too


def typed_device(extra):
    """LAUNCHER-1935: the one device the user chose for llama-server (--device X, -dev X, --device=X, or LLAMA_ARG_DEVICE), else None.
    A list (A,B), 'none' or 'auto' is not one card: None (as before: the largest discrete card is measured, and the dense margin skips)."""
    extra = [str(x) for x in (extra or [])]
    v = None
    for i, x in enumerate(extra):
        if x in ("--device", "-dev") and i + 1 < len(extra):
            v = extra[i + 1]
        elif x.startswith(("--device=", "-dev=")):
            v = x.split("=", 1)[1]
    if v is None:
        v = os.environ.get("LLAMA_ARG_DEVICE")
    v = (v or "").strip()
    if not v or "," in v or v.lower() in ("none", "auto"):
        return None
    return v


def pick_gpu_full(listing, want=None):
    """(device, name, free MiB, total MiB) of the GPU llama.cpp will use, from `llama-server --list-devices` output; None without a GPU.
    llama.cpp skips an integrated GPU when a discrete one exists, but --list-devices lists both (on a Ryzen 7000 desktop the built-in Radeon
    comes first and reports shared RAM as its memory). Windows: the adapter with the most dedicated VRAM in the registry wins; else the most free memory."""
    devs = [d for d in re.findall(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL|Metal)\d*): (.+?) \((\d+) MiB, (\d+) MiB free\)", listing, re.M) if int(d[3]) <= int(d[2])]      # LAUNCHER-1519: free above total is no figure
    if not devs:
        m = re.search(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL|Metal)\d*): (.+)$", listing, re.M)     # a device line without memory figures
        return (m.group(1), m.group(2).strip(), 0, 0) if m else None
    want = USER_DEVICE[0] if want is None else want      # '' = no typed card (callers outside a plan: the doctor, the control page; critic-2 N1/N2 on d82f1344)
    if want:      # LAUNCHER-1935: the card the user typed, when the list has it, is the card the server uses: its room is measured, not the largest card's (not listed: as before)
        mine = [x for x in devs if x[0].lower() == str(want).strip().lower() and not is_igpu_name(x[1].strip())]      # an integrated card lists shared system RAM as its memory: not a room (as before, and LAUNCHER-1679 warns)
        if mine:
            return mine[0][0], mine[0][1].strip(), int(mine[0][3]), int(mine[0][2])
    ded = win_dedicated_vram()
    d = max(devs, key=lambda x: (not is_igpu_name(x[1].strip()), dedicated_for(x[1].strip(), ded), int(x[3])))      # LAUNCHER-983: a card that is not integrated (by name) first, then dedicated memory, then free memory
    return d[0], d[1].strip(), int(d[3]), int(d[2])


def cpu_only_decision(forced, extra, listing, vram_given=False):
    """LINUX-011: -> (cpu_only, why). CPU-only means llama-server is told `--device none` and `-ngl 0`: with -ngl 0 alone llama.cpp can still put the KV
    cache on a GPU backend it loaded (an upstream report: CUDA out-of-memory at 256k on a machine used CPU-only). True when --cpu-only was given, or when
    `llama-server --list-devices` answered (it printed "Available devices") and lists no GPU. The user's own --device / -dev after -- and a given --vram
    win; an empty or failed listing never switches anything (we do not know there is no GPU)."""
    if any(x in ("--device", "-dev") or x.startswith("--device=") for x in extra):
        return False, None
    if forced:
        return True, "--cpu-only"
    if vram_given or not listing or "Available devices" not in listing:
        return False, None
    if pick_gpu(listing) is None:
        return True, "llama-server lists no GPU device"
    return False, None


def nvidia_reports():
    """True when nvidia-smi exists and reports at least one GPU's free memory."""
    try:
        planner_path()
        import gguf_plan
        rows = gguf_plan.smi_rows()          # LAUNCHER-1752: the shared reading the planner uses next
        if rows:
            return rows[0]["free"] is not None
    except Exception:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        return out.returncode == 0 and out.stdout.strip()[:1].isdigit()
    except Exception:
        return False

def vk_tensor_limits():
    """[(device name, largest tensor in bytes)] per Vulkan GPU — the probe itself lives in moe_cache_vkprobe.py: the crash-isolation
    child imports that ~80-line module instead of this whole launcher (it used to re-import 7,000 lines for one function, ~0.3-0.5 s per launch)."""
    import moe_cache_vkprobe
    return moe_cache_vkprobe.vk_tensor_limits()


def vk_cache_cap(ls, model, listing=None):
    """(largest --moe-cache-mib that loads, device tensor limit in bytes) when llama-server runs the GPU expert cache on a Vulkan device, else
    (None, None). llama.cpp keeps each expert tensor's cache slots in one bank tensor and Vulkan refuses a tensor over the device's limit, which
    aborts the load (T5: 8909 MiB aborted on an RX 9070 XT, 5900 loaded). The limit is read from the device, in a child process (a Vulkan driver
    that crashes cannot take the launcher with it); same rule on Linux and Windows. The smallest limit of the Vulkan GPUs llama-server lists counts
    (llama.cpp may share the cache among them)."""
    vkdevs = [n.strip() for n in re.findall(r"^\s+Vulkan\d+: (.+?) \(\d+ MiB", listing or list_devices(ls), re.M)]
    if not vkdevs:
        return None, None
    try:
        r = subprocess.run([python_cmd(), "-c", "import json, sys; sys.path.insert(0, sys.argv[1]); import moe_cache_vkprobe as m; print(json.dumps(m.vk_tensor_limits()))",
                            os.path.join(HERE, "bin")], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
                           creationflags=0x08000000 if WINDOWS else 0)          # CREATE_NO_WINDOW: no console flash under pythonw
        lim = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        lim = []
    match = [b for n, b in lim if n.strip() in vkdevs] or [b for n, b in lim]     # the listed devices by name, else all
    if not match:
        return None, None
    planner_path()
    from gguf_plan import gpu_cache_cap_mib
    return gpu_cache_cap_mib(model, min(match)), min(match)


def env_has(env, name):
    return any(k == name for k, _ in env)


def sycl_sysman_env(ls, listing=None):
    """ENGINE-048: [("ZES_ENABLE_SYSMAN", "1")] when llama-server uses a SYCL device (its --list-devices output has a SYCL line, or the ggml-sycl library
    sits next to it): level-zero then answers the free-memory query and stops warning on every call. Empty when the user set the variable themselves."""
    if "ZES_ENABLE_SYSMAN" in os.environ:
        return []
    if listing and re.search(r"^\s+SYCL\d*:", listing, re.M):
        return [("ZES_ENABLE_SYSMAN", "1")]
    try:
        names = os.listdir(os.path.dirname(os.path.abspath(ls)))
    except OSError:
        return []
    return [("ZES_ENABLE_SYSMAN", "1")] if any(n.lower() in ("libggml-sycl.so", "ggml-sycl.dll") for n in names) else []


def hip_missing_hint(ls, listing, windows=None, find=None, names=None):
    """LINUX-018: a sentence when the ggml-hip backend sits next to llama-server (ggml-hip.dll / libggml-hip.so) but --list-devices shows no HIP / ROCm
    device and the HIP runtime libraries it needs are not found: hipblas / rocblas (Windows: *.dll on PATH or next to llama-server; Linux: libhipblas.so /
    librocblas.so in the library path, /opt/rocm/lib or next to llama-server). None when there is no ggml-hip, a HIP device is listed, or nothing is missing.
    find(name) -> bool and names (the files next to llama-server) are for tests."""
    windows = WINDOWS if windows is None else windows
    if re.search(r"^\s+(HIP|ROCm)\d*:", listing or "", re.M):
        return None
    d = os.path.dirname(os.path.abspath(ls))
    if names is None:
        try:
            names = os.listdir(d)
        except OSError:
            return None
    low = {n.lower() for n in names}
    if not low & {"ggml-hip.dll", "libggml-hip.so"}:
        return None
    if find is None:
        def find(n):
            if n.lower() in low or shutil.which(n):
                return True
            if windows:
                return bool(os.environ.get("HIP_PATH")) and os.path.isfile(os.path.join(os.environ["HIP_PATH"], "bin", n))
            import glob
            return any(glob.glob(os.path.join(p, n + "*")) for p in ("/opt/rocm/lib", "/opt/rocm/lib64", "/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu",
                                                                     *[x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if x]))
    want = ["hipblas.dll", "rocblas.dll"] if windows else ["libhipblas.so", "librocblas.so"]
    missing = [n for n in want if not find(n)]
    if not missing:
        return ("the HIP backend (" + ("ggml-hip.dll" if windows else "libggml-hip.so") + ") is next to llama-server but lists no AMD device: the GPU driver or ROCm "
                "does not see a supported card (rocminfo / hipInfo shows what ROCm sees)")
    return (f"the HIP backend ({'ggml-hip.dll' if windows else 'libggml-hip.so'}) is next to llama-server but no AMD device is listed, and {', '.join(missing)} "
            + ("is not on PATH (add the ROCm / HIP SDK bin folder, e.g. C:\\Program Files\\AMD\\ROCm\\<version>\\bin, or copy the DLLs next to llama-server.exe)"
               if windows else "was not found (install the ROCm runtime: hipblas and rocblas; or add /opt/rocm/lib to LD_LIBRARY_PATH)")
            + ": llama.cpp then loads the backend without a device")


_LIST_DEVICES_STDOUT = {}   # ls -> (whole text, stdout alone) of the last probe (device rows are printed there; stderr has driver warnings)
_LIST_DEVICES_CACHE = {}    # ls -> (time, output) — every plan stage asked for the device list again, each one a full `--list-devices` spawn (1-10 s per launch on a Vulkan box)


def list_devices_env(ls, env):
    """LAUNCHER-1501: (exit code, text) of `--list-devices` with extra environment (not memoized: each env gives a different list)."""
    out = subprocess.run([probe_prog(ls), "--list-devices"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, cwd=tool_dir(ls),
                         env=dict(os.environ, **dict(sycl_sysman_env(ls)), **env))
    return out.returncode, out.stdout + out.stderr


def list_devices(ls, ttl=60.0):
    """ the `--list-devices` text of this llama-server, memoized for `ttl` seconds: one spawn per launch instead of one per stage.
    A failed or empty run is not cached: a server still unpacking may answer nothing once and fine the next time."""
    hit = _LIST_DEVICES_CACHE.get(ls)
    now = time.time()
    if ttl <= 0 and "gguf_plan" in sys.modules:      # LAUNCHER-1752: a caller that wants fresh GPU numbers gets a fresh nvidia-smi reading too
        sys.modules["gguf_plan"].smi_forget()
    if hit and now - hit[0] < ttl:
        return hit[1]
    try:
        out = subprocess.run([probe_prog(ls), "--list-devices"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, cwd=tool_dir(ls),
                             env=dict(os.environ, **dict(sycl_sysman_env(ls))))
        text = out.stdout + out.stderr
        _LIST_DEVICES_STDOUT[ls] = (text, out.stdout)
    except subprocess.TimeoutExpired:
        if ls not in _LIST_DEVICES_TIMEOUT_SHOWN:          # said once per program, never an empty list in silence (the Rust twin says the same line)
            _LIST_DEVICES_TIMEOUT_SHOWN.add(ls)
            say(f"njae: {os.path.basename(ls)} --list-devices did not answer in 60 s; the GPU list is unknown", err=True)
        return ""
    except OSError as e:
        why = f"OS error {e.errno}" if e.errno else str(e)          # no number from the system: the exception's text (Rust prints the error kind)
        line = f"njae: {probe_prog(ls)} --list-devices could not be started ({why}); the GPU list is unknown"
        if (ls, "start") not in _LIST_DEVICES_TIMEOUT_SHOWN:          # found but not startable: the path and the OS error, once (the Rust twin says the same line)
            _LIST_DEVICES_TIMEOUT_SHOWN.add((ls, "start"))
            say(line, err=True)
        return ""
    except Exception:
        return ""
    rc_ = getattr(out, "returncode", 0)
    _LIST_DEVICES_RC[ls] = rc_              # LAUNCHER-1519: the fallback below accepts a list only from a probe that exited with 0
    if text and rc_ != 0 and list_devices_crash_note(ls, rc_, text) is None:
        return ""                    # LAUNCHER-1519 (critic 5d329e56): a failed or partial probe is unknown, not an inventory (a complete list followed by a crash at exit is kept: the note below)
    if text:
        _LIST_DEVICES_CACHE[ls] = (now, text)
        note = list_devices_crash_note(ls, getattr(out, "returncode", 0), text)
        if note and ls not in _LIST_DEVICES_CRASH_SHOWN:
            _LIST_DEVICES_CRASH_SHOWN.add(ls)
            say(note, err=True)
    return text


_LIST_DEVICES_CRASH_SHOWN = set()
_LIST_DEVICES_TIMEOUT_SHOWN = set()
_LIST_DEVICES_RC = {}          # llama-server path -> exit code of its last --list-devices probe


def list_devices_crash_note(ls, rc, text):
    """LAUNCHER-1471 (R22): `llama-server --list-devices` printed its device list and then died at exit on a signal (seen on NVIDIA with the Vulkan build: SIGSEGV in the driver's
    libnvidia-glvkspirv thread, three core dumps in one day; the plugin is not loaded by this probe). The list is complete and is used; the crash happens after it. One line says so,
    so a crash notice from the desktop (apport, coredumpctl, Windows error report) is not taken for a failed start. None when the probe ended normally or printed no device."""
    if not isinstance(rc, int):
        return None
    u = rc & 0xFFFFFFFF
    if u == 0xC000013A:
        return None                  # STATUS_CONTROL_C_EXIT: a Ctrl-C (say_exit treats it as quiet), not a crash
    # POSIX: killed by a signal (negative) or the shell's 128+signal (134 abort, 139 segfault). Windows: an NTSTATUS error code (0xC...), except STATUS_CONTROL_C_EXIT (a Ctrl-C, not a crash)
    crashed = rc in (-11, -6, -7, -4, -8, 132, 134, 135, 136, 139) or (u >= 0xC0000000 and (rc > 0 or rc < -(1 << 20)))      # SIGSEGV, SIGABRT, SIGBUS, SIGILL, SIGFPE as -N or as the shell codes 128+N (132 134 135 136 139): not -2 (Ctrl-C) or -9 (kill)
    # the server's own header, then a device row (arg.cpp: "Available devices:" and "  NAME: DESC (N MiB, M MiB free)"): a `warning:` or `error:` line is not a device
    if not crashed or not re.search(r"^Available devices:[ \t]*\r?\n(?:[ \t]*\r?\n)*[ \t]+\S+: .*\d+ MiB", text, re.M):
        return None
    code = f"signal {-rc}" if -64 < rc < 0 else f"exit code 0x{u:08X}" if u >= 0x80000000 else f"exit code {rc}"
    return (f"njae: note: `{os.path.basename(ls)} --list-devices` listed the devices and then crashed while exiting ({code}). The list is complete and is used for the plan's device choice (the Linux GPU-memory fallback is stricter and ignores a list from a probe that did not exit with 0); the crash is after it, in the "
            f"graphics driver or llama.cpp's shutdown (known with the NVIDIA Vulkan driver), not in this start. A crash report from your system for that probe is this one")

def parse_core_records(buf, groups=None):
    """Cores from a GetLogicalProcessorInformationEx(RelationProcessorCore) buffer: [(efficiency_class, [logical CPUs])], processor group 0 only
    (masks, llama.cpp's -C included, address group 0; the groups seen are added to the set `groups` when one is given).
    Record layout: DWORD Relationship, DWORD Size, then PROCESSOR_RELATIONSHIP: BYTE Flags, BYTE EfficiencyClass, BYTE Reserved[20],
    WORD GroupCount, GROUP_AFFINITY GroupMask[] at offset 32 (KAFFINITY Mask, WORD Group, WORD Reserved[3])."""
    import struct
    cores, off = [], 0
    while off + 48 <= len(buf):
        rel, size = struct.unpack_from("<II", buf, off)
        if size < 48:
            break
        if rel == 0:
            eff = buf[off + 9]
            mask, group = struct.unpack_from("<QH", buf, off + 32)
            if groups is not None:
                groups.add(group)
            if group == 0:
                cores.append((eff, [i for i in range(64) if mask >> i & 1]))
        off += size
    return cores


def hybrid_masks(cores):
    """(performance-core mask with one thread per core, efficiency CPUs) when the cores have more than one efficiency class, else None.
    Windows gives the performance cores the HIGHER efficiency class."""
    classes = {e for e, _ in cores}
    if len(classes) < 2:
        return None
    top = max(classes)
    pmask = sum(1 << cpus[0] for e, cpus in cores if e == top and cpus)
    ecpus = sorted(c for e, cpus in cores if e != top for c in cpus)
    return pmask, ecpus


WIN_GROUPS_NOTE = "more than 64 logical CPUs (several Windows processor groups): no core pinning (masks reach group 0 only)"


def win_cores():
    """[(efficiency_class, [logical CPUs])] on Windows, [] elsewhere or on failure (Claw finding 5: Windows had no core pinning).
    [] too with more than 64 logical CPUs (several processor groups): a mask reaches group 0 only, so pinning would leave the other groups idle."""
    if not WINDOWS:
        return []
    try:
        import ctypes
        k = ctypes.windll.kernel32
        n = ctypes.c_uint32(0)
        k.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        if not k.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
            return []
        groups = set()
        cores = parse_core_records(buf.raw[:n.value], groups)
        win_cores.groups = len(groups)
        return [] if len(groups) > 1 else cores
    except Exception:
        return []


def physical_cores():
    """Physical CPU cores: Windows from the core records (win_cores), Linux from the distinct (package, core id) pairs in /proc/cpuinfo;
    half the logical CPUs when neither answers (SMT is the common case)."""
    if WINDOWS:
        c = win_cores()
        if c:
            return len(c)
    else:
        try:
            seen, pkg = set(), "0"
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                k, _, v = line.partition(":")
                k = k.strip()
                if k == "physical id":
                    pkg = v.strip()
                elif k == "core id":
                    seen.add((pkg, v.strip()))
            if seen:
                return len(seen)
        except OSError:
            pass
    n = max(1, (os.cpu_count() or 2) // 2)
    if WINDOWS and getattr(win_cores, "groups", 1) > 1:       # read fine, but not usable: say that, not "could not be read" (LAUNCHER-1158 critic)
        say_once("physical_cores", f"njae: {WIN_GROUPS_NOTE}; the thread count assumes {n} physical cores (half of the {os.cpu_count() or 2} logical CPUs), -t N in the server arguments sets it")
        return n
    say_once("physical_cores", f"njae: the CPU's core count could not be read: assuming {n} physical cores (half of the {os.cpu_count() or 2} logical CPUs; hyper-threading is the common case), so the thread count may be off (-t N in the server arguments sets it)")
    return n


# --leave-room (owner 2026-10-30: a big-model test made the desktop PC stutter while the owner used it; a friend using the PC while a model runs hits
# the same): more RAM, GPU memory and CPU left to the user's own programs, the server at a lower priority. Same rule on Linux and Windows.
LEAVE_ROOM_KEEP_GIB, LEAVE_ROOM_KEEP_FRAC = 8, 0.25     # RAM kept free: max(8 GiB, 25 %) instead of the normal cap's max(4 GiB, 12.5 %): 24 GiB of 32
LEAVE_ROOM_VRAM_GB = 2.0                                # GPU memory kept free for the desktop and browser, at least (normal: about 0.5 GB)
LEAVE_ROOM_FREE_CORES = 2                               # physical cores the server's threads leave free


def leave_room_ram_gb(machine):
    """--leave-room's --ram (decimal GB, as text) when none was given: total RAM minus max(8 GiB, 25 %), and never above what may be used now. None if unknown."""
    total = machine.mem_total()
    if not total:
        return None
    keep = max(LEAVE_ROOM_KEEP_GIB * 2**30, total * LEAVE_ROOM_KEEP_FRAC)
    budget = min(total - keep if total > keep else total / 2, machine.mem_for_server(None) or float("inf"))
    return f"{math.floor(budget / 1e8) / 10:.1f}"


def mem_total():
    if WINDOWS:
        return win_memory()[0]
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def ram_gib(ram_gb):
    """--ram is GB (1e9 bytes, as the Windows job limit and mem_for_server use it); the plugin's NJAE_RAM_GIB and the planner's --ram-gib are GiB.
    PC 2026-10-27: passing --ram 20 unchanged planned 21.5 GB under a 20 GB job limit, the commit failed (error 1455) and the server died."""
    return f"{float(ram_gb) * 1e9 / 2**30:.3f}"


C_SPACE = " \t\n\v\f\r"      # C isspace(): what the plugin trims


def c_atoi(v):
    """C atoi(), as the plugin reads a count: leading blanks, a sign, the digits there are; no digits = 0."""
    m = re.match(r"[ \t\n\v\f\r]*([+-]?[0-9]+)", str(v))
    return int(m.group(1)) if m else 0


def plugin_flag_value(v, default):
    """src/mc_env.h flag_value as the plugin reads a NJAE_* boolean (TRAPS-D): blank = default; off / false / no = off; on / true / yes = on; a whole number is on when above 0;
    anything else = on."""
    s = (v or "").strip(C_SPACE).lower()
    if not s:
        return default
    if s in ("off", "false", "no"):
        return False
    if s in ("on", "true", "yes"):
        return True
    try:
        return int(s, 10) > 0
    except ValueError:
        return True


def view_switch_on(v):
    """NJAE_WIN_VIEW / NJAE_LINUX_VIEW as the plugin reads them (src/mc_env.h view_value): on unless the value says off (0 / off / false / no, any case)."""
    return plugin_flag_value(v, True)


def pack_wanted(v):
    """NJAE_PACK as the plugin reads it (src/mc_env.h pack_value): unset, blank or off (0 / off / false / no, a number <= 0) = no pack."""
    return bool((v or "").strip(C_SPACE)) and plugin_flag_value(v, True)


def prompt_offload_wanted(v):
    """NJAE_PROMPT_OFFLOAD as the plugin reads it (src/mc_prompt_offload.h threshold, mcenv::is_off_word): unset, blank, 0 / off / false / no (any case) = off."""
    return (v or "").strip(C_SPACE).lower() not in ("", "0", "off", "false", "no")


def env_ram_gib(env=None):
    """The user's NJAE_RAM_GIB when the plugin can read it (a number of GiB, 0 to 1048576; src/mc_common.inl parse_gib), else None with one warning:
    a typo must not switch the launcher's RAM sizing off while the plugin ignores the value too (TOOLS-1419)."""
    v = (os.environ if env is None else env).get("MOE_CACHE_RAM_GIB")
    if v is None or v == "":
        return None
    try:
        leading_number(v, 1048576)
        return v
    except ValueError:
        say_once("ram_gib_typo", f"njae: NJAE_RAM_GIB={v!r} is not a number of GiB: ignored (as the plugin ignores it)")
        return None


def leading_number(v, hi=1e9):
    """LAUNCHER-005 (A3-22, redone 2026-11-16): the number a NJAE_MAX_RAM_GB text means, the way the plugin's mcargs::parse_number reads it: ALL of the text
    (white space around it allowed), a finite decimal, 0..1e9. "20GB", hex, inf, nan, "1_0" are typos here and there (the default cap is used). Raises ValueError."""
    t = str(v).strip(" \t\n\v\f\r")
    if not re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", t) or not 0 <= float(t) <= hi:
        raise ValueError(v)
    return t


def write_text_atomic(path, text):
    """LAUNCHER-005 (A3-26): the whole text appears under `path` or nothing does (a crash must not leave a truncated note that note_of() then misreads)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def mem_cap():
    """Hard cap on the whole server's memory, bytes (owner 2026-10-29): physical RAM minus max(4 GiB, 12.5 %) = 28 GiB on a 32 GiB machine, so
    Windows does not run out of memory and Linux does not OOM; NJAE_MAX_RAM_GB (decimal GB; --max-ram sets it) overrides, 0 = no cap.
    The plugin applies the same rule (src/mc_common.inl ram_cap). None when off or unknown."""
    v = getattr(_TL, "max_ram", None)
    if v is None:
        v = os.environ.get("MOE_CACHE_MAX_RAM_GB")
    if v is not None:
        try:
            f = float(leading_number(v))
            if math.isfinite(f) and f >= 0:            # not nan, not inf (review finding 21: inf silently switched the cap off)
                return f * 1e9 if f > 0 else None
        except ValueError:
            pass
        if not getattr(mem_cap, "warned", False):    # a typo kept the default cap, as the plugin does (audit 2026-10-29 L6: it dropped the cap)
            mem_cap.warned = True
            say(f"njae: NJAE_MAX_RAM_GB={v!r} is not a number of GB: the default cap is used", err=True)
    total = mem_total()
    if not total:
        return None
    keep = max(4 * 2**30, total / 8)
    return total - keep if total > keep else total / 2
