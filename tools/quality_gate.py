#!/usr/bin/env python3
"""Quality gate for the approximate mode (docs/reference/quality-gate.md): KL divergence and top-1 agreement against stock, plus the 202-task set.

Replaces token identity for the approximate levels. Standard library only (Linux and Windows).
  quality_gate.py --llama-server BIN --perplexity BIN --model GGUF --lib PLUGIN --level kv|fast|fewer|exact [--smoke]
  quality_gate.py ... --no-plugin --level exact --args "--moe-cache-mib 1024" --report-only     (a llama.cpp option alone against stock, R2-7)
                  [--n-cpu-moe N] [--ngl 99] [--ctx 4096] [--chunks 3] [--text FILE] [--tasks-file FILE] [--no-tasks] [--no-kl] [--out DIR]
                  [--env K=V ...] [--args "..."] [--common-args=ARGS] [--ram-env K=V ...]     (extra plugin environment / llama.cpp arguments for the candidate only, on top of the level)
Exit status: 0 = pass, 1 = a limit missed, 2 = the plugin was not active or a run failed.
"""
import argparse, array, atexit, hashlib, json, math, os, re, shutil, signal, struct, subprocess, sys, tempfile, time, urllib.request, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KV = ["-ctk", "q8_0", "-ctv", "q8_0"]
# level -> (candidate plugin env, candidate llama.cpp args, max mean KLD, min same-top %, tasks tolerance)   (docs/reference/quality-gate.md)
LEVELS = {
    "exact": ({}, [], 1e-5, 100.0, 0),
    "kv": ({}, KV, 0.015, 95.0, 2),
    "fast": ({"MOE_CACHE_ROUTE": "skip"}, KV, 0.040, 90.0, 4),
    "fewer": ({"MOE_CACHE_ROUTE": "skip", "MOE_CACHE_FEWER": "2"}, KV, 0.060, 88.0, 5),
}
SMOKE = {"exact": (1e-5, 100.0, 0), "kv": (0.25, 70.0, 10), "fast": (0.25, 70.0, 10), "fewer": (0.25, 70.0, 10)}
LOOP_EXTRA = 2


MEMORY_ENV = ("MOE_CACHE_RAM_GIB", "MOE_CACHE_MAX_RAM_GB")     # the plugin's memory settings: a given value is used by every plugin run of the gate


def machine_limit_gb(floor_gib=4.0):
    """LAUNCHER-1249: the launcher's whole-server memory limit for this machine (decimal GB), so the plugin's own cap (physical RAM minus 12.5 %) can never be above it:
    the smaller of its hard cap and (RAM available now minus the reserve for the user's programs), as the launcher's start computes it. None when the launcher
    module cannot be read or the figures are unknown (the RAM-based limit is never under max(4 GiB, floor_gib), the cache size the run announces: same floor as the launcher's start) (the plugin then keeps its default cap). Same code on Linux and Windows."""
    try:
        sys.path.insert(0, os.path.join(ROOT, "bin"))
        try:
            import moe_cache as mc
        finally:
            sys.path.pop(0)
        total, avail, cap = mc.mem_total(), mc._mem_for_server(None), mc.mem_cap()
        lim = max(avail - mc.ram_keep_bytes(total), max(4.0, float(floor_gib or 0)) * 2**30) if avail and total else None
        lims = [x for x in (cap, lim) if x and x > 0]
        return min(lims) / 1e9 if lims else None
    except Exception:
        return None


def plugin_env(server, lib):
    """Environment that makes this llama-server load the plugin (bin/_moe_cache_env.sh in Python)."""
    if os.name == "nt":
        return {"GGML_BACKEND_PATH": lib}
    try:
        ldd = subprocess.run(["ldd", shutil.which(server) or server], capture_output=True, text=True).stdout
    except OSError:
        ldd = ""
    return {"LD_PRELOAD": lib, "MOE_CACHE_PRELOAD": "1"} if "libggml-cpu" in ldd else {"GGML_BACKEND_PATH": lib}


def ppl_cmd(a, base_file, test, extra, ub=None):
    """The llama-perplexity command of one KL run. --window sets the length of each scored window (default 512, the gate's own protocol: -b 8 -ub 8). A longer window
    (QUALITY-014: the KV cache error adds up with context, a 512-token window cannot show it) uses a 512-token batch, because -b 8 would make a 32k window take hours.
    --batch N sets -b (and -ub) for every window length, so a comparison across windows changes only the window (the critic of kvwin_2026-11-20 found 512-token windows
    on -b 8 and longer ones on -b 512). ub: the micro-batch of the floor arm (half of -b)."""
    win = int(getattr(a, "window", 512) or 512)
    b = str(getattr(a, "batch", 0) or (8 if win == 512 else 512))
    return [a.perplexity, "-m", a.model, "-f", a.text, "-c", str(win), "--chunks", str(a.chunks), "-b", b, "-ub", str(ub or b), "-ngl", str(a.ngl), "-fa", "on",
            "--n-cpu-moe", str(a.n_cpu_moe), "--kl-divergence-base", base_file] + ppl_load_args(a) + a.common_args.split() + extra + (["--kl-divergence"] if test else [])


def ppl_load_args(a):
    """KV27B-2: windows of 16384+ load the model with --load-mode none (no mapped file pages): the mapped pages of the 12.5 GB model were counted as used RAM beside the logits and tripped the
    commit guard (n1212k16: mapped 8.2 GB, raw used 30.9 GB). --ppl-load-mode auto (default) = none from 16384, else llama.cpp's own; mmap / none / '' to set it. Your own --common-args --load-mode wins."""
    if "--load-mode" in a.common_args.split() or "-lm" in a.common_args.split():
        return []
    mode = getattr(a, "ppl_load_mode", "auto")
    if mode == "auto":
        mode = "none" if int(getattr(a, "window", 512) or 512) >= 16384 else ""
    return ["--load-mode", mode] if mode else []


def floor_ub(a):
    """Micro-batch of the floor arm: half of -b (the critic's floor: f16 KV, only -ub changed). None when -b is too small to halve."""
    win = int(getattr(a, "window", 512) or 512)
    b = int(getattr(a, "batch", 0) or (8 if win == 512 else 512))
    return b // 2 if b >= 2 else None


def judge(kld, top, floor_kld, floor_top, kld_max, top_min, absolute_only=False):
    """The verdict of one KL cell: the mode's excess over the floor when a floor arm ran (QUALITY-014: a KL that an f16 KV cache with only the micro-batch changed also reaches
    measures the model and text, not the KV type), else the absolute rule. -> (list of failures, absolute-rule failures for the continuity line)."""
    absolute = ([f"mean KLD {kld} > {kld_max}"] if kld > kld_max else []) + ([f"same top token {top} % < {top_min} %"] if top < top_min else [])
    if floor_kld is None or floor_top is None or absolute_only:
        # TOOLS-1756 (critic compact-1 N3 on 25c0b56c, main 12-25): level exact is judged by the absolute rule only. "KL over the floor" forgives a
        # candidate error up to the floor, and a stock floor (only -ub changed) is ~0.004 on Inkling 2 Mini, about 400x the exact limit of 1e-5
        return absolute, absolute
    f = []
    if kld - floor_kld > kld_max:
        f.append(f"mean KLD {kld} - floor {floor_kld} = {kld - floor_kld:.4f} > {kld_max}")
    if floor_top - top > 100.0 - top_min:
        f.append(f"same top token {top} % is {floor_top - top:.2f} points under the floor {floor_top} % (limit {100.0 - top_min})")
    return f, absolute


# Settings that change what the engine computes; an inherited one must not reach the base or floor arm (TOOLS-1543 critic 46a103a7 finding 2):
# a gate meant to test turning one on would otherwise pass with it on in both arms. Every key that starts with one of these is one (critic 3bb9331f: the
# old fixed list missed GGML_SCHED_HANDOVER_DOORBELL).
COMPUTE_SWITCH_PREFIXES = ("GGML_SCHED_HANDOVER",)
# Keys of a child's final environment that can change what it loads or computes: the fingerprint of a cached base records their final values (critic 3bb9331f
# finding 1: an inherited GGML_BACKEND_PATH or LLAMA_ARG_* changed the arm without changing the fingerprint). MOE_CACHE_GGUF is the model path: the files cover it.
FP_ENV_PREFIXES = ("GGML_", "LLAMA_", "MOE_CACHE_", "LD_", "CUDA_", "HIP_", "HSA_", "ROCR_", "VK_", "MESA_", "RADV_", "AMD_", "OMP_", "GOMP_", "KMP_", "OPENBLAS_", "MKL_")
# Credentials never go into a fingerprint manifest, gate.json or a printed line (critic 7d636f2a high 2): a manifest sits in a shared cache dir. By key name (as
# bin/moe_cache_record.py does for LLAMA_API_KEY) and by the value of a command-line flag that carries one.
SECRET_NAMES = {"API_KEY", "APIKEY", "TOKEN", "SECRET", "SECRET_KEY", "PRIVATE_KEY", "ACCESS_KEY", "AUTH_KEY", "PASSWORD", "PASSWD", "CREDENTIALS", "LLAMA_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                "HUGGINGFACE_HUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"}
SECRET_SUFFIXES = ("_API_KEY", "_APIKEY", "_TOKEN", "_SECRET", "_SECRET_KEY", "_PRIVATE_KEY", "_ACCESS_KEY", "_AUTH_KEY", "_PASSWORD", "_PASSWD", "_CREDENTIALS")
# (critic bf6c89db: a bare SECRET_KEY was printed; a bare _KEY ending is not used, it would take settings such as a sort key for a credential)
# the engine's own settings whose names look like a credential's but change what is computed: kept in a fingerprint by name (critic c355c01f: no blanket
# MOE_CACHE_ / GGML_ exemption, a credential under those prefixes, e.g. MOE_CACHE_API_KEY, is still one). Checked against every name the code reads.
COMPUTE_NOT_SECRET = {"MOE_CACHE_GPU_MIN_TOKENS", "MOE_CACHE_SCAN_TOKENS"}
SECRET_FLAGS = ("--api-key", "--api-key-file", "--hf-token", "-hft", "--ssl-key-file")
# The yardstick's fixed settings of a task run: part of the task fingerprint (critic 7d636f2a high 4: a changed scoring protocol must not reuse old answers)
YARDSTICK_ARGS = ["--tasks-only", "--task-n-predict", "64"]
FP_SAMPLES = 64                                   # 1 MiB blocks read from a file over FP_FULL_HASH_MAX (first, last and evenly spaced)
FP_FULL_HASH_MAX = 2 << 30                        # files up to 2 GiB are hashed whole


def is_secret(k):
    """A credential by its exact name (SECRET_NAMES) or name ending (SECRET_SUFFIXES), case blind; the engine settings in COMPUTE_NOT_SECRET never are (critic b16e4ae9:
    the old substring rule took NJAE_GPU_MIN_TOKENS for a token and dropped it from the fingerprint)."""
    u = k.upper()
    if u in COMPUTE_NOT_SECRET:
        return False
    return u in SECRET_NAMES or u.endswith(SECRET_SUFFIXES)


def redact_cmd(cmd):
    """The command with the value of every credential flag replaced by <redacted> (both `--api-key X` and `--api-key=X`)."""
    out, hide = [], False
    for x in cmd:
        if hide:
            out.append("<redacted>"); hide = False
        elif x in SECRET_FLAGS:
            out.append(x); hide = True
        elif any(x.startswith(f + "=") for f in SECRET_FLAGS):
            out.append(x.split("=", 1)[0] + "=<redacted>")
        else:
            out.append(x)
    return out


def redact_env(env):
    return {k: ("<redacted>" if is_secret(k) else v) for k, v in env.items()}


def resolve_exe(p):
    """The file a command name runs: the path itself when it is a file, else the PATH lookup (critic 7d636f2a high 4: a binary given by name was left
    out of the fingerprint because os.path.isfile() checked the bare name)."""
    if not p:
        return p
    if os.sep not in p and not (os.altsep and os.altsep in p):
        return shutil.which(p) or p          # POSIX runs a bare name from PATH only (subprocess does not look in the working directory)
    return p


def pin(src, like=None):
    """A private name for the content now at src (a hard link; a copy where links are refused), removed at exit: what is checked is what is read, even when
    another gate run publishes a new file under src meanwhile (critic 7d636f2a med 1)."""
    dst = f"{like or src}.pin.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    atexit.register(lambda: os.path.exists(dst) and os.remove(dst))
    return dst


def is_compute_switch(k):
    return k.startswith(COMPUTE_SWITCH_PREFIXES)


def child_env(env, drop=()):
    """The environment a child of this arm gets: the parent's without the dropped keys, then the arm's own settings."""
    e = {k: v for k, v in os.environ.items() if k not in drop}
    e.update(env)
    return e


def stock_sanitize(environ, lib):
    """For an arm that must run stock llama.cpp (the stock base, --no-plugin): (keys to drop, settings to add) so that no inherited loader or plugin setting
    brings the plugin in (critic 3bb9331f finding 1): every NJAE_* key, GGML_BACKEND_PATH, and the plugin's own LD_PRELOAD entries (other entries stay)."""
    drop = {k for k in environ if k.startswith("MOE_CACHE_") or k == "GGML_BACKEND_PATH"}
    add = {}
    pre = environ.get("LD_PRELOAD")
    if pre:
        own = os.path.basename(lib) if lib else ""
        keep = [x for x in re.split(r"[:\s]+", pre) if x and not (os.path.basename(x) == own or "moe-cache" in os.path.basename(x) or "moe_cache" in os.path.basename(x))]
        if not keep:
            drop.add("LD_PRELOAD")
        elif ":".join(keep) != pre:
            add["LD_PRELOAD"] = ":".join(keep)
    return drop, add


def model_parts(model):
    """Every shard of a split GGUF (-00001-of-0000N), else the one file."""
    m = re.search(r"-00001-of-(\d{5})\.gguf$", model or "")
    if not m:
        return [model]
    return [model[:m.start()] + "-%05d-of-%s.gguf" % (i, m.group(1)) for i in range(1, int(m.group(1)) + 1)]


def file_id(p):
    """Content id of an input file: sha256 of the whole file up to FP_FULL_HASH_MAX; a bigger file (a model) = size, mtime (ns), inode and the sha256 of
    FP_SAMPLES 1 MiB blocks spread over the file (first, last and evenly spaced; critic 3bb9331f finding 3: the old first + last MiB missed a change in the middle)."""
    if not p or not os.path.isfile(p):
        return None
    st = os.stat(p); h = hashlib.sha256()
    with open(p, "rb") as f:
        if st.st_size <= FP_FULL_HASH_MAX:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
            return {"sha256": h.hexdigest(), "size": st.st_size}
        step = (st.st_size - (1 << 20)) / (FP_SAMPLES - 1)
        for i in range(FP_SAMPLES):
            f.seek(int(i * step)); h.update(f.read(1 << 20))
        return {"sha256_samples": h.hexdigest(), "samples": FP_SAMPLES, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "inode": st.st_ino}


def fingerprint(kind, a, env, cmd, extra_files=(), exes=()):
    """What a cached base depends on: its kind, the full command without the output path, the child's FINAL environment (every key that can change what it loads
    or computes, FP_ENV_PREFIXES) and the content of every model shard, the text, task list, binaries and plugin library, keyed by full path. A cached file is
    reused only when its stored fingerprint equals this one (critic 46a103a7 finding 1, critic 3bb9331f findings 1 and 3)."""
    text = getattr(a, "text", None)
    # only the programs are looked up in PATH; a data file (model, text, tasks, library) is the file at its path (critic c355c01f: a bare data name that matched a
    # PATH program fingerprinted the program)
    paths = [p for p in model_parts(a.model) + [a.lib] + list(extra_files) if p] + [resolve_exe(p) for p in exes if p]
    # the KL text is keyed by its content, not its path: the default text is written into each run's own --out, so its path differs every run (critic 7d636f2a
    # med 2: the default KL cache was never reused across runs)
    files = {("<text>" if text and os.path.abspath(p) == os.path.abspath(text) else os.path.abspath(p)): file_id(p) for p in paths if os.path.isfile(p)}
    shards = model_parts(a.model)
    missing = [x for x in shards if not os.path.isfile(x)]
    cmd = ["<text>" if text and x == text else x for x in redact_cmd(cmd)]
    return {"kind": kind, "cmd": cmd, "env": {k: env[k] for k in sorted(env) if k.startswith(FP_ENV_PREFIXES) and k != "MOE_CACHE_GGUF" and not is_secret(k)},
            "files": files, "missing_shards": [os.path.abspath(x) for x in missing] if len(shards) > 1 else []}


def data_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def tmp_name(path):
    """A temp name no other gate run uses (critic 3bb9331f finding 2: concurrent runs shared one .tmp name)."""
    return f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"


def cached_ok(path, fp):
    """The cached file at path, if it is not empty, its manifest's fingerprint matches fp and its content is the content the manifest names (sha256);
    else the reason it is not reused (critic 3bb9331f finding 2: a data file from one run could be paired with another run's fingerprint)."""
    if not os.path.isfile(path):
        return False, "none cached"
    if os.path.getsize(path) == 0:
        return False, "the cached file is empty"
    try:
        man = json.load(open(path + ".fp.json", encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False, "no fingerprint (written by an older gate or not validated)"
    if not isinstance(man, dict) or "fp" not in man or "data_sha256" not in man:
        return False, "no fingerprint (written by an older gate or not validated)"
    old = man["fp"]
    if old != fp:
        diff = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k))
        return False, "fingerprint differs in " + ", ".join(diff)
    if man.get("data_size") != os.path.getsize(path) or data_sha256(path) != man["data_sha256"]:
        return False, "the cached file is not the one its fingerprint was written for (content differs)"
    return True, "fingerprint matches"


def cached_pin(path, fp):
    """Like cached_ok, but the content is checked on a pinned private copy (pin), which the caller then reads: (pinned path or None, reason)."""
    ok, why = cached_ok(path, fp)
    if not ok:
        return None, why
    try:
        man = json.load(open(path + ".fp.json", encoding="utf-8-sig"))
        own = pin(path)
    except (OSError, ValueError):
        return None, "the cached file changed while it was checked (another gate run published one)"
    if man.get("fp") != fp or man.get("data_size") != os.path.getsize(own) or data_sha256(own) != man.get("data_sha256"):
        os.remove(own)
        return None, "the cached file changed while it was checked (another gate run published one)"
    return own, why


def publish(tmp, path, fp):
    """Publish a validated file: the manifest goes first out of the way, then the data, then one manifest (fingerprint + sha256 and size of the data) under a
    unique temp name, renamed into place. A crash in between leaves no manifest; a concurrent run's data under this manifest fails the content check."""
    try:
        os.remove(path + ".fp.json")
    except FileNotFoundError:
        pass
    man = {"fp": fp, "data_sha256": data_sha256(tmp), "data_size": os.path.getsize(tmp)}
    os.replace(tmp, path)
    mt = tmp_name(path + ".fp.json")
    with open(mt, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    os.replace(mt, path + ".fp.json")


def kld_host_gib(vocab, window):
    """KV27B-2: host RAM (GiB) one llama-perplexity --kl-divergence chunk needs for its logits, from tools/perplexity/perplexity.cpp (b12969 kl_divergence): the logits of the scored second half
    (n_ctx - n_ctx/2 rows x n_vocab float32 = 2 bytes per vocab entry per window token) plus log_probs_uint16 ((n_ctx - 1 - n_ctx/2) rows x ~n_vocab uint16 = 1 byte per entry per window token)
    = about 3 bytes x vocab x window. Qwen3.8-27B (vocab 248320): 8k 6.1 GiB, 16k 12.1 GiB, 32k 24.2 GiB. This is what stopped the 12-12 runs (n1212k16 / n1212k32: commit guard, raw available RAM under 0.5 GB)."""
    return 3.0 * float(vocab) * float(window) / 2**30


def vocab_of(model):
    """Entries of the model's tokenizer (GGUF header, planner/gguf_plan.py head_shape); None when unreadable."""
    try:
        sys.path.insert(0, os.path.join(ROOT, "planner"))
        try:
            import gguf_plan as gp
        finally:
            sys.path.pop(0)
        return gp.head_shape(model).get("vocab")
    except Exception:
        return None


def ram_check(a, avail_gib=None, overhead_gib=2.5):
    """KV27B-2: stop BEFORE the first llama-perplexity run when the window's logits cannot fit in the RAM available now (the PC commit guard would otherwise stop a half-done run and the
    item is lost). -> (ok, line). avail_gib: for tests; else the launcher's own reading (moe_cache._mem_for_server). Unknown figures: ok, said."""
    v = vocab_of(a.model)
    if not v:
        return True, "RAM check: the model's vocabulary size could not be read: not checked"
    need = kld_host_gib(v, a.window) + overhead_gib
    if avail_gib is None:
        try:
            sys.path.insert(0, os.path.join(ROOT, "bin"))
            try:
                import moe_cache as mc
            finally:
                sys.path.pop(0)
            avail_gib = (mc._mem_for_server(None) or 0) / 2**30 or None
        except Exception:
            avail_gib = None
    if avail_gib is None:
        return True, f"RAM check: window {a.window} needs about {need:.1f} GiB of host RAM (logits of vocab {v}); available RAM unknown: not checked"
    ok = need <= avail_gib
    return ok, f"RAM check: window {a.window} needs about {need:.1f} GiB of host RAM ({kld_host_gib(v, a.window):.1f} GiB logits + {overhead_gib} GiB, vocab {v}); {avail_gib:.1f} GiB available now: " + ("fits" if ok else "DOES NOT FIT: use a smaller --window (or close programs)")


def run_ppl(a, base_file, test, env, extra, log, ub=None, drop=()):
    cmd = ppl_cmd(a, base_file, test, extra, ub)
    e = child_env(env, drop)
    print("  $", " ".join(redact_cmd(cmd)), flush=True)
    t = time.time()
    p = subprocess.run(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    open(log, "w", encoding="utf-8").write(p.stdout)
    print(f"  done in {time.time() - t:.0f} s, exit {p.returncode}", flush=True)
    if p.returncode != 0 and exit_crash_after_results(p.returncode, p.stdout, "--kl-divergence" in cmd):
        EXIT_CRASHES.append(os.path.basename(log))
        arm = exit_crash_arm(log)
        EXIT_CRASH_ARMS[arm] = EXIT_CRASH_ARMS.get(arm, 0) + 1
        print(f"  note: llama-perplexity crashed at exit (exit {p.returncode}) after it had printed all of its results; the results are used "
              f"({arm} arm: {EXIT_CRASH_ARMS[arm]} of at most {EXIT_CRASH_MAX} such crashes). Seen on our Linux test laptop with the NVIDIA driver 620.85: AddressSanitizer "
              "found a driver thread reading memory that was freed during exit (one report; stock llama.cpp crashes the same way); a crash here cannot by itself be told "
              "from a memory bug of the run", flush=True)
        if EXIT_CRASH_ARMS[arm] > EXIT_CRASH_MAX:
            print(f"FAIL: the {arm} arm crashed at exit {EXIT_CRASH_ARMS[arm]} times (ceiling {EXIT_CRASH_MAX}, --exit-crash-max): too many to treat as the driver's exit crash; log", log)
            sys.exit(2)
    elif p.returncode != 0:
        print("FAIL: llama-perplexity failed; log", log); print("\n".join(p.stdout.splitlines()[-25:])); sys.exit(2)
    return p.stdout


EXIT_CRASHES = []   # logs of runs that crashed only at exit, after their results (written into gate.json)
EXIT_CRASH_ARMS = {}  # critic 94a80126 F3: such crashes per arm (base, candidate, floor)
EXIT_CRASH_MAX = 1    # per arm, set by --exit-crash-max: more crashes than this in one arm stop the gate (each arm's llama-perplexity normally runs once)


def exit_crash_arm(log):
    n = os.path.basename(log)
    return "candidate" if "candidate" in n else "floor" if "floor" in n else "base" if ("stock" in n or "base" in n) else n


def exit_crash_verdict(arms):
    """critic 94a80126 F3: a candidate that crashed at exit while no other arm of the same gate did is not explained by the driver's exit crash (which hits every arm
    alike): the gate says so instead of a plain pass."""
    if not arms:
        return "none"
    if arms.get("candidate") and not any(v for k, v in arms.items() if k != "candidate"):
        return "candidate only: the base and floor arms did not crash at exit, so a driver race cannot be told from a memory bug of the candidate; re-run the gate"
    return "seen in a non-candidate arm too (consistent with the driver's exit crash)"


def exit_crash_after_results(rc, text, kl):
    """True when llama-perplexity died of SIGSEGV or SIGABRT (as a signal, or 128 + signal from a shell) after printing its last result line:
    the KL statistics end with 'Same top p', a base run ends with 'Final estimate'. Any other failure stays a failure."""
    if rc not in (-11, -6, 139, 134):
        return False
    return re.search(r"^Same top p\s*:", text, re.M) is not None if kl else re.search(r"Final estimate: PPL", text) is not None


def num(text, pat):
    m = re.search(pat + r"\s*:\s*(-?[0-9.]+)(?:\s*±\s*([0-9.]+))?", text)
    return (float(m.group(1)), float(m.group(2)) if m.group(2) else None) if m else (None, None)


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def top1_misses(npos, top):
    """The most top-1 misses that a printed 'Same top p' of top % (3 decimals, so the true value is within 0.0005) over npos positions can hide
    (critic-2 N2 on 688f51cd: a plain round() could count one miss too few at about 98k positions)."""
    return math.floor(npos * (100.0 - top + 0.0005) / 100.0 + 1e-9)


def base_ties(path, chunks=None):
    """ENGINE-1939: the positions of a llama-perplexity base file (--kl-divergence-base) whose stored top log-prob is shared by two or more tokens.
    The file keeps each position as two floats (scale, min log-prob) and n_vocab uint16 steps of scale (tools/perplexity/perplexity.cpp log_softmax at
    b13565); the KL run takes the FIRST token of the largest step as the base top token, so at a tie the candidate's own top token can be the other one
    with no error in the candidate (seen on AMD EPYC 7763: stock against stock reads 99.608 %). -> (tied positions, positions read) or None if unreadable.
    chunks: the KL run's --chunks (it reads min(file chunks, --chunks))."""
    try:
        with open(path, "rb") as f:
            if f.read(8) != b"_logits_":
                return None
            n_ctx, n_vocab, file_chunks = struct.unpack("<Iii", f.read(12))
            if n_ctx < 2 or n_vocab < 1 or file_chunks < 1:
                return None
            n_chunk = min(file_chunks, chunks) if chunks is not None and chunks >= 0 else file_chunks
            f.seek(20 + 4 * n_ctx * file_chunks)          # past the evaluation tokens (int32, n_ctx per chunk)
            nv = 2 * ((n_vocab + 1) // 2) + 4
            per = n_ctx - 1 - n_ctx // 2
            ties = n = 0
            for _ in range(n_chunk * per):
                raw = f.read(2 * nv)
                if len(raw) != 2 * nv:
                    return None
                scale, mn = struct.unpack("<ff", raw[:8])
                v = array.array("H"); v.frombytes(raw[8:8 + 2 * n_vocab])
                if sys.byteorder != "little":
                    v.byteswap()
                m = max(v); n += 1
                if v.count(m) > 1:
                    ties += 1
                elif scale < 4e-6 and n_vocab > 1:
                    # two different steps can still give the same float (scale * step + min, float32, with or without a fused multiply-add)
                    s = max(x for x in v if x != m)
                    if _f32(_f32(scale * m) + mn) == _f32(_f32(scale * s) + mn) or _f32(scale * m + mn) == _f32(scale * s + mn):
                        ties += 1
            return ties, n
    except (OSError, struct.error, ValueError):
        return None


def task_cache_ram(args, env=None):
    """TOOLS-2042 (PC 01-01 qg_fast_before_r2): the tasks send cache_prompt false, yet llama-server still saves every request's prompt into its prompt cache
    (default 8 GiB); beside a memory-mapped model that filled a 32 GB PC and the commit guard stopped the yardstick. --cache-ram 0 unless the caller passes its own.
    Not in the task fingerprint: the prompt cache does not change the answers here (nothing is reused with cache_prompt false).
    The caller's own size wins (critic-2 on 4ef4697b N1/N2): --cache-ram / --cache_ram / -cram in the command, with or without =, or LLAMA_ARG_CACHE_RAM in env."""
    own = any(x.split("=", 1)[0].replace("_", "-") in ("--cache-ram", "-cram") for x in args)
    return [] if own or (env or {}).get("LLAMA_ARG_CACHE_RAM") not in (None, "") else ["--cache-ram", "0"]


NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)       # Windows only (0 elsewhere)


def stop_server(srv, grace=30):
    """TOOLS-2065: a clean stop first, so llama-server runs its exit path (llama.cpp's hand-over "at exit" summary, the plugin's exit lines): on Windows
    Ctrl+Break to its own process group (llama-server b13565 server.cpp:407 shuts down on CTRL_BREAK_EVENT; terminate() there is TerminateProcess, which
    skips all of it), elsewhere SIGTERM. Killed only when it has not exited after grace seconds. Returns how it stopped, for the log."""
    rc = srv.poll()
    if rc is not None:
        return f"had already exited (exit code {rc})"
    how = "Ctrl+Break" if os.name == "nt" else "SIGTERM"
    try:
        if os.name == "nt":
            os.kill(srv.pid, signal.CTRL_BREAK_EVENT)
        else:
            srv.terminate()
    except OSError as e:
        how = f"TerminateProcess (Ctrl+Break failed: {e})"
        srv.terminate()
    try:
        rc = srv.wait(grace)
        return f"stopped by {how}, exit code {rc}"
    except subprocess.TimeoutExpired:
        srv.kill()
        srv.wait()
        return f"killed: no exit {grace} s after {how} (its exit lines are missing from the log)"


def serve_and_run_tasks(a, env, extra, tag, port, drop=()):
    out = tmp_name(os.path.join(a.out, f"tasks_{tag}.json")) + ".json"
    cmd = [a.llama_server, "-m", a.model, "-ngl", str(a.ngl), "--n-cpu-moe", str(a.n_cpu_moe), "-c", str(a.ctx), "-np", "1", "-fa", "on",
           "--no-warmup", "--port", str(port), "--seed", "42"] + a.common_args.split() + extra
    logf = open(os.path.join(a.out, f"server_{tag}.log"), "w", encoding="utf-8")
    e = child_env(dict({"MOE_CACHE_STATS": "1"}, **env), drop)
    cmd += task_cache_ram(cmd, e)          # after the env is built: a LLAMA_ARG_CACHE_RAM there is the caller's own size
    srv = subprocess.Popen(cmd, env=e, stdout=logf, stderr=subprocess.STDOUT, creationflags=NEW_GROUP)     # TOOLS-2065: its own group, so stop_server can send it Ctrl+Break
    try:
        for _ in range(300):
            if srv.poll() is not None:
                print("FAIL: server exited early; log", logf.name); sys.exit(2)
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3).status == 200:
                    break
            except Exception:
                time.sleep(2)
        else:
            print("FAIL: server did not start"); sys.exit(2)
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "quality_yardstick.py"), "run", "--url", f"http://127.0.0.1:{port}", "--out", out,
                            "--label", tag, "--tasks", a.tasks_file] + YARDSTICK_ARGS + (["--no-think"] if a.no_think else []),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        print("  " + (r.stdout.strip().splitlines() or [""])[-1])
        if r.returncode != 0:
            print("FAIL: yardstick run failed:", r.stdout[-500:]); sys.exit(2)
    finally:
        print("  server " + stop_server(srv))
        logf.close()
    log = open(logf.name, errors="replace", encoding="utf-8").read()
    # the usual name in --out gets a copy, swapped in by rename (never written in place: a reader may hold a pin of the old one); the base's name in the cache dir
    # is published by the caller
    canon = os.path.join(a.out, f"tasks_{tag}.json")
    if os.path.isfile(out) and not (tag != "candidate" and a.cache_dir and os.path.abspath(a.cache_dir) == os.path.abspath(a.out)):
        ctmp = tmp_name(canon); shutil.copy(out, ctmp); os.replace(ctmp, canon)
    atexit.register(lambda: os.path.exists(out) and os.remove(out))      # the private copy goes at exit (critic c355c01f low: they piled up); a pin keeps its own link
    return out, log


PLUGIN_SEEN = r"(?:moe-cache|njae): (cache mode|pass-through mode)"
WANT_MODE = "cache mode"     # TOOLS-1738: the mode every plugin arm must print ("pass-through mode" under --passthrough)


def plugin_mode(text):
    """The plugin's mode line in a run's log: "cache mode", "pass-through mode", or None (the plugin did not start)."""
    m = re.search(PLUGIN_SEEN, text or "")
    return m.group(1) if m else None


def arm_check(what, text, want_plugin):
    """Every arm is checked for what really ran (critic 7d636f2a high 1): a plugin arm must show the plugin, a stock arm (--no-plugin) must not.
    TOOLS-1738: a plugin arm must also be in the mode asked for (cache mode, or pass-through under --passthrough), so a size the plugin
    refused or ignored never passes as the other mode."""
    mode = plugin_mode(text)
    seen = mode is not None
    if want_plugin and not seen:
        print(f"FAIL: the plugin was not active in the {what}"); sys.exit(2)
    if want_plugin and mode != WANT_MODE:
        print(f"FAIL: the plugin ran in {mode} in the {what}, not in {WANT_MODE}"); sys.exit(2)
    if not want_plugin and seen:
        print(f"FAIL: the plugin was active in the {what}, which must run stock llama.cpp (--no-plugin)"); sys.exit(2)


def main():
    sys.path.insert(0, os.path.join(ROOT, "bin"))
    try:
        import njae_env
    finally:
        sys.path.pop(0)
    njae_env.apply_aliases()          # a tool run on its own: NJAE_X is read as MOE_CACHE_X, as in the launcher (RELEASE-2063 C-bugs)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-server", required=True); ap.add_argument("--perplexity", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default="", help="the plugin library (libggml-moe-cache.so / ggml-moe-cache.dll); not needed with --no-plugin")
    ap.add_argument("--base-lib", "--plugin-base", dest="plugin_base", action="store_true",
                    help="the base (KL logits and task answers) also runs the plugin (--lib, same memory settings) WITHOUT the level, --env and --args: "
                         "isolates a candidate setting on the plugin path, and fits a model bigger than RAM, where a stock base would page the whole file. "
                         "Its own cache files (base_plugin.kld, tasks_plugin_base.json)")
    ap.add_argument("--passthrough", action="store_true",
                    help="every plugin run in pass-through mode (NJAE_SIZE_GIB unset, also when the shell exported it): the plugin loads "
                         "and claims its ops but keeps no expert cache; each plugin arm must print the pass-through line")
    ap.add_argument("--no-plugin", action="store_true", help="candidate = stock llama.cpp with --args (e.g. upstream --moe-cache-mib 1024), no plugin: measures a llama.cpp option against stock")
    ap.add_argument("--level", required=True, choices=sorted(LEVELS)); ap.add_argument("--smoke", action="store_true", help="CI smoke limits (small model)")
    ap.add_argument("--n-cpu-moe", default="999"); ap.add_argument("--ngl", default="99"); ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=0, help="-b (and -ub) of every KL run; 0 = the old rule (8 at window 512, else 512). Give the same value to compare windows")
    ap.add_argument("--ppl-load-mode", default="auto", help="--load-mode of the llama-perplexity runs: auto (none from window 16384, else llama.cpp's default), or mmap / none / mlock")
    ap.add_argument("--no-ram-check", action="store_true", help="skip the host-RAM check of the window's logits before the first run")
    ap.add_argument("--no-floor", action="store_true", help="skip the floor arm (f16 KV, -ub halved): the verdict is then the old absolute rule")
    ap.add_argument("--window", type=int, default=512, help="tokens per scored KL window (default 512, the gate protocol; 32768 / 65536 to judge a KV cache at the context where it runs; the text needs chunks x window tokens)")
    ap.add_argument("--exit-crash-max", type=int, default=1, help="crashes at exit after the results that one arm may have before the gate stops (default 1)")
    ap.add_argument("--chunks", type=int, default=3); ap.add_argument("--text", help="text for the KL run (default: README + docs of this repo)")
    ap.add_argument("--tasks-file", default=os.path.join(HERE, "quality_tasks.json")); ap.add_argument("--no-tasks", action="store_true"); ap.add_argument("--no-kl", action="store_true")
    ap.add_argument("--no-think", action="store_true"); ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--no-kv", action="store_true", help="drop the q8_0 KV arguments of the level (CPU-only llama.cpp aborts with q8_0 KV at the CI pin, stock too)")
    ap.add_argument("--report-only", action="store_true", help="print the numbers, never fail on the limits (CI smoke)")
    ap.add_argument("--stock-only", action="store_true", help="only compute and cache the stock side (needs --cache-dir), then exit 0")
    ap.add_argument("--cache-dir", default="", help="keeps the stock base logits (base.kld) and the stock task run (tasks_stock.json) for the next level; one dir per model/settings")
    ap.add_argument("--out", default=""); ap.add_argument("--env", action="append", default=[]); ap.add_argument("--args", default="")
    ap.add_argument("--common-args", default="", help="llama.cpp arguments for stock AND candidate (e.g. --no-repack)")
    ap.add_argument("--ram-env", action="append", default=[], help="K=V for BOTH plugin runs (e.g. NJAE_SIZE_GIB=0.2)")
    a = ap.parse_args()
    global EXIT_CRASH_MAX
    EXIT_CRASH_MAX = max(0, int(a.exit_crash_max))
    if a.stock_only and not a.cache_dir:
        sys.exit("--stock-only needs --cache-dir")
    if not a.lib and not a.no_plugin:
        sys.exit("--lib is needed unless --no-plugin")
    if a.no_kl and a.no_tasks:
        sys.exit("--no-kl with --no-tasks checks nothing: a gate with no evidence cannot pass; keep the KL run or the tasks")
    if a.plugin_base and a.no_plugin:
        sys.exit("--base-lib runs the plugin in the base; --no-plugin has no plugin: choose one")
    if a.passthrough and a.no_plugin:
        sys.exit("--passthrough is a plugin mode; --no-plugin has no plugin: choose one")
    global WANT_MODE
    WANT_MODE = "pass-through mode" if a.passthrough else "cache mode"
    a.out = a.out or tempfile.mkdtemp(prefix="qgate_")
    os.makedirs(a.out, exist_ok=True)
    if a.cache_dir:
        os.makedirs(a.cache_dir, exist_ok=True)
    lenv, largs, kld_max, top_min, tol = LEVELS[a.level]
    if a.smoke:
        kld_max, top_min, tol = SMOKE[a.level]
    _legacy = lambda kv: "MOE_CACHE_" + kv[len("NJAE_"):] if kv.startswith("NJAE_") else kv     # RELEASE-1853: NJAE_X=v is the same setting as MOE_CACHE_X=v
    a.env = [_legacy(kv) for kv in a.env]; a.ram_env = [_legacy(kv) for kv in a.ram_env]
    cand_env = dict(lenv); cand_env.update(kv.split("=", 1) for kv in a.env)
    mem_env = {k: cand_env[k] for k in MEMORY_ENV if k in cand_env}    # LAUNCHER-1249: --env RAM settings belong to EVERY plugin run (floor arm too), not the candidate alone
    cand_args = ([] if a.no_kv else list(largs)) + a.args.split()
    both_env = dict(kv.split("=", 1) for kv in a.ram_env)
    if a.passthrough and ("MOE_CACHE_SIZE_GIB" in cand_env or "MOE_CACHE_SIZE_GIB" in both_env):
        sys.exit("--passthrough runs the plugin with NJAE_SIZE_GIB unset; drop NJAE_SIZE_GIB from --env / --ram-env (or drop --passthrough)")
    # shared settings are resolved once (critic 46a103a7 finding 2): a key given by --env and --ram-env with different values is refused, and the
    # candidate's own env never overrides a shared one
    clash = sorted(k for k in set(cand_env) & set(both_env) if cand_env[k] != both_env[k])
    if clash:
        sys.exit("these settings are given twice with different values (--env and --ram-env): " + ", ".join(f"{k}={redact_env(cand_env)[k]} vs {redact_env(both_env)[k]}" for k in clash) +
                 "; give a setting for both arms once, with --ram-env")
    shared_sw = sorted(k for k in both_env if is_compute_switch(k))
    if shared_sw:     # critic 3bb9331f finding 4: --ram-env reaches the base too, so a compute switch there would be on in both arms
        sys.exit("--ram-env is for settings of BOTH arms; " + ", ".join(shared_sw) + " changes what the engine computes: give it with --env (the candidate only)")
    cand_own = {k: v for k, v in cand_env.items() if k not in MEMORY_ENV and k not in both_env}
    # the base and floor arms run without the candidate's own keys and the compute switches, also when the parent shell exported them
    base_drop = sorted(k for k in os.environ if k in cand_own or is_compute_switch(k))
    if base_drop:
        print("base and floor arms: inherited " + ", ".join(f"{k}={'<redacted>' if is_secret(k) else os.environ[k]}" for k in base_drop) + " removed (the candidate's settings and compute switches stay out of the base)")
    # a stock arm (the stock base; the --no-plugin candidate) never inherits a plugin loader or plugin setting (critic 3bb9331f finding 1)
    st_drop, st_add = stock_sanitize(os.environ, a.lib)
    if st_drop or st_add:
        print("stock arms: inherited " + ", ".join(sorted(st_drop | set(st_add))) + " removed (a stock run must not load the plugin)")
    if a.no_plugin:          # R2-7: a llama.cpp option alone against stock; nothing of moe-cache is loaded
        plug = {}
    else:
        load = plugin_env(a.llama_server, a.lib)
        plug = dict(load, MOE_CACHE_GGUF=a.model, MOE_CACHE_STATS="1")
        if not a.passthrough:
            plug["MOE_CACHE_SIZE_GIB"] = both_env.pop("MOE_CACHE_SIZE_GIB", "auto")
        plug.update(mem_env)
        plug.update(both_env)
        if "MOE_CACHE_MAX_RAM_GB" not in plug and "MOE_CACHE_MAX_RAM_GB" not in os.environ:
            try:
                ann = float(plug.get("MOE_CACHE_RAM_GIB") or os.environ.get("MOE_CACHE_RAM_GIB") or 0)       # the cache size this run announces
            except ValueError:
                ann = 0.0
            lim = machine_limit_gb(ann)
            if lim is not None:
                plug["MOE_CACHE_MAX_RAM_GB"] = f"{lim:.3f}"
                print(f"memory: whole-server cap {lim:.1f} GB for the plugin runs (the launcher's limit; NJAE_MAX_RAM_GB or --ram-env changes it)")
    print(f"quality gate, level {a.level}{' (smoke limits)' if a.smoke else ''}: KLD <= {kld_max}, top-1 >= {top_min} %, tasks >= {'base' if a.plugin_base else 'stock'} - {tol}; out {a.out}")
    print(f"candidate: env {redact_env(cand_own)} (shared by every plugin run: {redact_env(plug) if not a.no_plugin else {}}), args {redact_cmd(cand_args)}")
    base_env = dict(plug) if a.plugin_base else dict(st_add)
    if not a.plugin_base:
        base_drop = sorted(set(base_drop) | st_drop)
    cand_drop = sorted(st_drop) if a.no_plugin else []
    if a.passthrough:        # TOOLS-1738: an exported MOE_CACHE_SIZE_GIB would turn the cache on in a plugin arm: every plugin arm drops it
        pt_drop = ["MOE_CACHE_SIZE_GIB"] if "MOE_CACHE_SIZE_GIB" in os.environ else []
        if pt_drop:
            print("plugin arms: inherited NJAE_SIZE_GIB removed (--passthrough)")
        cand_drop = sorted(set(cand_drop) | set(pt_drop))
        if a.plugin_base:
            base_drop = sorted(set(base_drop) | set(pt_drop))
    cand_add = dict(st_add) if a.no_plugin else {}
    # TOOLS-1738 (main 12-25, rule 8): the floor arm is the BASE arm with only -ub halved (stock, clean env; the plugin base under --base-lib). It measures how far
    # the reference itself moves when nothing but the micro-batch changes. It used to run the candidate's plugin env, so a plugin error that is the same at
    # both micro-batches was in the floor too and cancelled out of "KL over the floor" (a bad plugin could pass); the Inkling L26/L28 runs showed the two floors differ
    floor_env, floor_drop = base_env, base_drop
    left = sorted(k for k in child_env(base_env, base_drop) if is_compute_switch(k))
    if left:          # the policy is checked on the final environment, not on the lists that built it
        sys.exit("internal: compute switches would reach the base arm: " + ", ".join(left))
    bname = "plugin base (the plugin, without the candidate's settings)" if a.plugin_base else "stock"
    blabel = "base" if a.plugin_base else "stock"          # the reference arm's short name in every line and JSON key (critic 46a103a7 finding 4)
    print(f"base: {bname}")
    res, fails = {"base": "plugin" if a.plugin_base else "stock", "base_env_removed": base_drop, "level": a.level, "smoke": a.smoke, "model": os.path.basename(a.model), "env": redact_env(cand_env), "args": redact_cmd(cand_args), "no_plugin": a.no_plugin, "passthrough": a.passthrough, "window": a.window, "chunks": a.chunks}, []
    res["max_ram_gb"] = (plug.get("MOE_CACHE_MAX_RAM_GB") or os.environ.get("MOE_CACHE_MAX_RAM_GB") or "plugin default") if not a.no_plugin else None     # LAUNCHER-1249: the whole-server cap the plugin runs had (None: no plugin run)
    if not a.no_kl:
        if not a.text:
            a.text = os.path.join(a.out, "text.txt")
            with open(a.text, "w", encoding="utf-8") as f:
                for p in [os.path.join(ROOT, "README.md")] + sorted(os.path.join(ROOT, "docs", d, x) for d in ("", "guides", "reference", "results") for x in os.listdir(os.path.join(ROOT, "docs", d)) if x.endswith(".md")):
                    f.write(open(p, encoding="utf-8", errors="replace").read())
        base = os.path.join(a.cache_dir or a.out, "base_plugin.kld" if a.plugin_base else "base.kld")
        if not a.no_ram_check:
            ok, line = ram_check(a); print(line)
            if not ok:
                print("FAIL: " + line); sys.exit(2)
        # reused only when its fingerprint (command, env, model, text, binary, plugin) matches and it is not empty; written to a temp file, checked
        # (the plugin active in a plugin base), then published with its fingerprint (critic 46a103a7 finding 1; n1214qgq4 12-13 reused a plugin-off base)
        kl_fp = fingerprint("kl-base-" + blabel, a, child_env(base_env, base_drop), [x for x in ppl_cmd(a, "<base>", False, []) if x != a.model], [a.text], exes=[a.perplexity])
        base_use, why = cached_pin(base, kl_fp)
        if base_use:
            print(f"1. KL: {bname} base logits reused from {base} ({why})")
        else:
            print(f"1. KL: {bname} (f16 KV) writes the base logits ({why})")
            tmp = tmp_name(base)
            btxt = run_ppl(a, tmp, False, base_env, [], os.path.join(a.out, "kl_plugin_base.log" if a.plugin_base else "kl_stock.log"), drop=base_drop)
            if a.plugin_base and plugin_mode(btxt) != WANT_MODE:
                if os.path.isfile(tmp):
                    os.replace(tmp, base + ".VOID")
                print(f"FAIL: the plugin was not active in the base run (--base-lib; wanted {WANT_MODE}, seen: {plugin_mode(btxt)}); its logits were moved to {base}.VOID so no later run reuses them"); sys.exit(2)
            if not a.plugin_base and re.search(r"(?:moe-cache|njae): (cache mode|pass-through mode)", btxt or ""):
                if os.path.isfile(tmp):
                    os.replace(tmp, base + ".VOID")
                print(f"FAIL: the plugin was active in the STOCK base run; its logits were moved to {base}.VOID so no later run reuses them"); sys.exit(2)
            if not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
                print("FAIL: the base run wrote no logits"); sys.exit(2)
            base_use = pin(tmp, like=base)
            publish(tmp, base, kl_fp)
        if a.stock_only:
            print(f"{blabel} KL base ready"); a.no_kl = True
    if not a.no_kl:
        print("2. KL: candidate")
        txt = run_ppl(a, base_use, True, dict(plug, **cand_add, **cand_own), cand_args, os.path.join(a.out, "kl_candidate.log"), drop=cand_drop)
        arm_check("candidate run", txt, not a.no_plugin)
        kld, kerr = num(txt, r"Mean +KLD"); top, terr = num(txt, r"Same top p"); mx, _ = num(txt, r"Maximum KLD")
        ppl_q, _ = num(txt, r"Mean PPL\(Q\)\s"); ppl_b, _ = num(txt, r"Mean PPL\(base\)"); ppl_r, _ = num(txt, r"Mean PPL\(Q\)/PPL\(base\)")
        batch = str(getattr(a, "batch", 0) or (8 if a.window == 512 else 512))
        res.update(kld=kld, kld_err=kerr, top1=top, top1_err=terr, max_kld=mx, ppl_q=ppl_q, ppl_base=ppl_b, ppl_ratio=ppl_r, batch=batch)
        print(f"   mean KLD {kld} +- {kerr}, same top token {top} % +- {terr}, max KLD {mx}, PPL {ppl_q} vs base {ppl_b} (ratio {ppl_r}), -b {batch}")
        if kld is None or top is None:
            print("FAIL: could not read the KL result"); sys.exit(2)
        fkld = ftop = None
        fub = floor_ub(a)
        if not a.no_floor and fub:
            print(f"2b. KL: floor arm ({bname} again, f16 KV, -ub {fub} instead of {batch}, same base logits)")
            ftxt = run_ppl(a, base_use, True, floor_env, [], os.path.join(a.out, "kl_floor.log"), ub=fub, drop=floor_drop)
            arm_check("floor run", ftxt, a.plugin_base)
            fkld, _ = num(ftxt, r"Mean +KLD"); ftop, _ = num(ftxt, r"Same top p"); fppl, _ = num(ftxt, r"Mean PPL\(Q\)/PPL\(base\)")
            if fkld is None or ftop is None:
                print("FAIL: could not read the floor result"); sys.exit(2)
            res.update(floor_kld=fkld, floor_top1=ftop, floor_ppl_ratio=fppl, floor_ub=fub, floor_arm=blabel, kld_over_floor=round(kld - fkld, 6), top1_under_floor=round(ftop - top, 3))
            print(f"   floor: mean KLD {fkld}, same top token {ftop} %, PPL ratio {fppl}; the mode is {kld - fkld:+.4f} KLD and {top - ftop:+.2f} points of top token against it")
        exact_abs = a.level == "exact"
        top_j = top
        if top_min >= 100.0 and top < top_min:
            # ENGINE-1939: a top-1 miss at a position where the base file itself holds a tie is the file's rounding, not the candidate. Allowed: at most as many
            # misses as tied positions (an upper bound: which positions missed is not printed by llama-perplexity); the KLD limit is unchanged.
            bt = base_ties(base_use, a.chunks)
            if bt is None:
                print("   base file ties: not read (top-1 judged as printed)"); res["base_ties"] = None
            else:
                ties, npos = bt
                flips = top1_misses(npos, top)
                res.update(base_ties=ties, base_positions=npos, top1_misses=flips)
                ok = flips <= ties
                print(f"   base file ties: {ties} of {npos} positions hold two tokens on the same stored top step; top-1 misses {flips} "
                      + (f"<= {ties}: counted as the base file's rounding, not a candidate error" if ok else f"> {ties}: judged as printed"))
                if ok:
                    top_j = top_min
        fl, absolute = judge(kld, top_j, fkld, ftop, kld_max, top_min, absolute_only=exact_abs)
        res["rule"] = "absolute" if (exact_abs or fkld is None) else "floor"
        if fkld is not None and exact_abs:
            print(f"   level exact is judged by the absolute rule (KLD <= {kld_max}, top-1 >= {top_min} %); the floor is shown for scale only")
        elif fkld is not None:
            print("   old absolute rule (kept for continuity): " + ("would fail: " + "; ".join(absolute) if absolute else "would pass"))
        fails.extend(fl)
    if not a.no_tasks:
        tname = "tasks_plugin_base.json" if a.plugin_base else "tasks_stock.json"
        s_out = os.path.join(a.cache_dir, tname) if a.cache_dir else ""
        t_cmd = (["-ngl", str(a.ngl), "--n-cpu-moe", str(a.n_cpu_moe), "-c", str(a.ctx), "--seed", "42", "no_think=" + str(a.no_think)] + a.common_args.split()
                 + ["yardstick:"] + YARDSTICK_ARGS)
        t_fp = fingerprint("tasks-" + blabel, a, child_env(dict({"MOE_CACHE_STATS": "1"}, **base_env), base_drop), t_cmd,
                           [a.tasks_file, os.path.join(HERE, "quality_yardstick.py")], exes=[a.llama_server])
        pinned, why = cached_pin(s_out, t_fp) if s_out else (None, "no cache dir")
        if pinned:
            print(f"3. tasks: {bname} run reused from {s_out} ({why})")
            s_out = pinned
        else:
            print(f"3. tasks: {bname} server ({why})")
            s_out, blog = serve_and_run_tasks(a, base_env, [], "plugin_base" if a.plugin_base else "stock", a.port, drop=base_drop)
            if a.plugin_base and plugin_mode(blog) != WANT_MODE:
                os.replace(s_out, s_out + ".VOID")
                print(f"FAIL: the plugin was not active in the base server (--base-lib; wanted {WANT_MODE}, seen: {plugin_mode(blog)}); its answers were moved to .VOID"); sys.exit(2)
            if not a.plugin_base and re.search(r"(?:moe-cache|njae): (cache mode|pass-through mode)", blog or ""):
                os.replace(s_out, s_out + ".VOID")
                print("FAIL: the plugin was active in the STOCK base server; its answers were moved to .VOID"); sys.exit(2)
            if a.cache_dir:
                dst = os.path.join(a.cache_dir, tname)
                own = pin(s_out)           # this run reads its own answers, whatever another run publishes under dst
                dtmp = tmp_name(dst)
                shutil.copy(own, dtmp)
                publish(dtmp, dst, t_fp)
                s_out = own
        if a.stock_only:
            print(f"{blabel} task run ready"); sys.exit(0)
        print("4. tasks: candidate server")
        c_out, slog = serve_and_run_tasks(a, dict(plug, **cand_add, **cand_own), cand_args, "candidate", a.port, drop=cand_drop)
        arm_check("candidate server", slog, not a.no_plugin)
        sys.path.insert(0, HERE)
        import quality_yardstick as qy
        rs, rc = qy.summary(json.load(open(s_out, encoding="utf-8-sig"))), qy.summary(json.load(open(c_out, encoding="utf-8-sig")))
        res.update({f"tasks_{blabel}": rs["task_ok"], "tasks_candidate": rc["task_ok"], "tasks_n": rs["task_n"], f"loops_{blabel}": rs["loops"], "loops_candidate": rc["loops"]})
        print(f"   tasks right: {blabel} {rs['task_ok']}/{rs['task_n']}, candidate {rc['task_ok']}/{rc['task_n']}; looping answers: {blabel} {rs['loops']}, candidate {rc['loops']}")
        if rc["task_ok"] < rs["task_ok"] - tol: fails.append(f"tasks {rc['task_ok']} < {blabel} {rs['task_ok']} - {tol}")
        if rc["loops"] > rs["loops"] + LOOP_EXTRA: fails.append(f"loops {rc['loops']} > {blabel} {rs['loops']} + {LOOP_EXTRA}")
    if a.stock_only:
        sys.exit(0)
    res["pass"] = not fails
    res["exit_crashes_after_results"] = EXIT_CRASHES
    res["exit_crashes_by_arm"] = EXIT_CRASH_ARMS
    res["exit_crash_verdict"] = exit_crash_verdict(EXIT_CRASH_ARMS)
    if res["exit_crash_verdict"].startswith("candidate only"):
        print(f"WARNING: exit crash {res['exit_crash_verdict']}", flush=True)
    json.dump(res, open(os.path.join(a.out, "gate.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(res))
    if fails and a.report_only:
        print("REPORT ONLY, would fail (" + a.level + "): " + "; ".join(fails)); return
    if fails:
        print("GATE FAIL (" + a.level + "): " + "; ".join(fails)); sys.exit(1)
    print("GATE PASS (" + a.level + ")")


if __name__ == "__main__":
    main()
