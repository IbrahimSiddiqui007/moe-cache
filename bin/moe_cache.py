#!/usr/bin/env python3
"""moe-cache launcher (Linux and Windows; Python 3.8+, standard library only).

  moe_cache.py launch  [--yes] [--model M] [--agent [NAME]]               guided start in plain words: check this PC, pick a model, start the server, connect an agent
  moe_cache.py server  MODEL.gguf [options] [-- extra llama-server args]   run llama-server with the expert-cache plugin
  moe_cache.py pick    [--use agents|chat|docs] [--apply]                  recommend a model for this machine (RAM, VRAM, disk, CPU) and use; --apply uses it
  moe_cache.py models  [--use agents|chat|docs] [--ctx N] [--all] [--json]  the model catalogue for this PC: fits / tight / no, size, downloaded or not
  moe_cache.py doctor  [MODEL.gguf] [--llama-server PATH] [--ram GB]       the same as check (preflight: GPU, driver, RAM, disk, llama-server; what to fix)
  moe_cache.py check   [MODEL.gguf] [--llama-server PATH] [--ram GB]       check that this machine, llama-server and the model are ready
  moe_cache.py update --check                                            is a newer moe-cache or llama.cpp out? (downloads nothing)
  moe_cache.py update --apply [--tag vX.Y.Z] [--allow-downgrade] [--yes] [--require-attestation] [--dry-run]   install the newer release (sha256 always, the build attestation when gh can, insisted on with --require-attestation; Linux keeps the old version)
  moe_cache.py bench-report MODEL.gguf [--ram GB] [--flush-from DIR]     stock vs moe-cache on this machine; a report to paste into a GitHub issue (docs/guides/share-your-numbers.md)
  moe_cache.py bench-record collect|monitor|assemble|validate|card|ingest|ingest-issue|claim|board|lint|replay     the benchmark record (docs/reference/benchmark-template.md): VRAM, RAM, CPU, settings, versions
  moe_cache.py learn   MODEL.gguf [options]                                build a warm-start profile from a set of prompts
  moe_cache.py project save|restore|list [NAME] [--url URL] [--api-key KEY] save / restore a running server's prompt state
  moe_cache.py connect hermes|opencode|claude|codex|pi|openclaw|aider|qwen [--url URL] [--write]   point Hermes Agent, OpenCode, Claude Code, Codex CLI, Pi, OpenClaw, Aider or Qwen Code at a running server (start it with --agent); --check proves the setup works (models, chat, tool call, window; --json)
  moe_cache.py on-demand [MODEL.gguf] [options] [--install-autostart]      agent endpoint that starts the model on the first request, stops it when idle
  moe_cache.py diffusion MODEL.gguf -p PROMPT [--canvas 256 --steps 64]  run llama-diffusion-cli (LLaDA-MoE, RND1) with the plugin, experts on the CPU side
  moe_cache.py ingest  SAFETENSORS_DIR [--quant T]                             convert + quantize a Hugging Face safetensors folder into the cache (server, learn, pack accept the folder too; --ingest-quant T; check, doctor use an ingested one)
  moe_cache.py pack    MODEL.gguf [--out PATH] [--verify]                 write MODEL.moepack: one block per expert, so a missing expert is one large read
  moe_cache.py key     [--path]                                            print the API key that agent mode and --project servers use
  moe_cache.py room    [--reset]                                           show (or forget) what was learned about this GPU's real memory room (MOE_CACHE_LEARN_ROOM=0 turns it off)
  moe_cache.py ui      [--ui-port 8070] [--no-browser]                     local control page (also: moe-cache-server --ui); bin/moe_cache_ui.py
  moe_cache.py --version                                                   print the moe-cache version

`moe_cache.py server --help` (and so on) lists the options. The bash scripts bin/moe-cache-server, -check, -learn and -project call this file.
"""
import importlib, math, os, re, signal, sys, time
if __name__ == "__main__":          # LAUNCHER-1158 (critic): run as a script, `import moe_cache` in the helper modules would load a SECOND copy with its own quiet state and said-once set
    sys.modules.setdefault("moe_cache", sys.modules["__main__"])


import _thread  # noqa: E402  (built in; the HTTP opener lock)


class _LazyMod:
    """Defer importing heavy stdlib modules (urllib.request/ssl/email, argparse, glob, subprocess, json, functools,
    shutil, tempfile, socket, threading, shlex) until first attribute access, cutting cold `import moe_cache` startup
    time by >3x while keeping monkeypatching intact."""
    __slots__ = ("_name", "_mod")
    def __init__(self, name):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_mod", None)
    def _load(self):
        m = object.__getattribute__(self, "_mod")
        if m is None:
            m = importlib.import_module(object.__getattribute__(self, "_name"))
            object.__setattr__(self, "_mod", m)
        return m
    def __getattr__(self, attr):
        return getattr(self._load(), attr)
    def __setattr__(self, attr, val):
        setattr(self._load(), attr, val)


class _LazyUrllib:
    __slots__ = ("request", "error", "parse")
    def __init__(self):
        self.request = _LazyMod("urllib.request")
        self.error = _LazyMod("urllib.error")
        self.parse = _LazyMod("urllib.parse")


argparse = _LazyMod("argparse")
functools = _LazyMod("functools")
glob = _LazyMod("glob")
json = _LazyMod("json")
shlex = _LazyMod("shlex")
shutil = _LazyMod("shutil")
socket = _LazyMod("socket")
subprocess = _LazyMod("subprocess")
tempfile = _LazyMod("tempfile")
threading = _LazyMod("threading")
urllib = _LazyUrllib()


def preload_lazy():
    """Load every lazily imported module and build the HTTP openers now, in the main thread, before the launcher starts its background threads (track 3 crash fix,
    quick CI 51181301488): an opener's HTTPS handler makes an SSL context and reads the CA certificates; built first inside the restore / warm-keeper / snippets
    threads, that OpenSSL work could still be running when the process exits, and OpenSSL's exit cleanup then crashed it (SIGSEGV, seen on Python 3.12).
    Costs only the time the lazy imports saved, once, when a server is about to start anyway. The split-out modules the threads reach (moe_cache_connect from the
    snippets thread, moe_cache_subcmds through cpu_name / gpu_driver) are imported here too, so no thread is the first to import them (critic note 12-23)."""
    for m in (argparse, functools, glob, json, shlex, shutil, socket, subprocess, tempfile, threading):
        m._load()
    _connect_mod()
    _subcmds_mod()
    _draft_mod()
    _http_opener(True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))) if os.path.dirname(os.path.abspath(__file__)) not in sys.path else None   # tests load this file by path
from moe_cache_codecache import _code_of  # noqa: E402  (CLEANUP-1697: include files bin/mcinc_<area>.py run into these globals)
_INC_DIR = os.path.dirname(os.path.realpath(__file__))   # realpath: a launcher started through a file symlink finds its includes (critic F1 on 015ca60f)
from moe_cache_wintool import win_tool  # noqa: E402  (bin/: Windows helpers by full System32 path, AUD-034)
from moe_cache_llama_flags import LLAMA_VALUE_FLAGS  # noqa: E402  (bin/: llama-server flags that take a value, LAUNCHER-1464 follow-up)
from moe_cache_probe_util import (  # noqa: E402  (bin/: probe/compat/diagnostic helpers)
    DESKTOP_VRAM_WARN_MIB,
    PROBE_CACHE_KEEP,
    PROBE_CACHE_NAME,
    PROBE_HELP_MIN_LEN,
    VK_DEVICE_RE,
    FailedHelp,
    _selected_vk_devs,
    desktop_vram_warning,
    help_cacheable,
    llama_vocab_binaries,
    note_backend_line,
    nvidia_driver_version,
    nvidia_exit_crash_line,
    server_ggml_dir,
    server_missing_model_features,
)

VERSION = "0.3.10.3"                    # tools/set_version.sh fills this in with the release's version
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOWS = os.name == "nt"


def build_commit(here=None):
    """LAUNCHER-1281: the git commit this copy was built from, 'abc1234' (+ '-dirty' for a checkout with local changes), or None when unknown.
    A release / kit has no .git: tools/make_release.sh and make_windows_kit.sh write the commit into <kit>/BUILD_COMMIT; a checkout asks git. Log text only."""
    here = here or HERE
    try:
        t = open(os.path.join(here, "BUILD_COMMIT"), encoding="utf-8").read().strip()
        m = re.fullmatch(r"([0-9a-f]{7,40})(-dirty)?", t)
        if m:
            return m.group(1)[:12] + (m.group(2) or "")
    except OSError:
        pass
    if not os.path.exists(os.path.join(here, ".git")):
        return None
    try:
        g = lambda *a: subprocess.run(["git", "-C", here, *a], capture_output=True, text=True, timeout=10)
        c = g("rev-parse", "--short=9", "HEAD")
        if c.returncode != 0 or not re.fullmatch(r"[0-9a-f]{7,40}", c.stdout.strip()):
            return None
        return c.stdout.strip() + ("-dirty" if g("status", "--porcelain", "--untracked-files=no").stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


_VERSION_LABEL = None


def version_label():
    """'0.3.8 (commit abc123456)' or just '0.3.8' when the commit is unknown."""
    global _VERSION_LABEL
    if _VERSION_LABEL is None:          # once per process: the control page asks every second, and a git call per poll is slow on Windows (critic 2026-11-23)
        c = build_commit()
        _VERSION_LABEL = f"{VERSION} (commit {c})" if c else VERSION
    return _VERSION_LABEL


def own_cache_base(here=None, windows=None):
    """LAUNCHER-1222 item 5: the folder an install in its own -Root / --prefix keeps its launcher cache in (settings, api.key, chats, pids, probe cache), or None.
    install.ps1 writes "own_cache": true into <root>\\install.json (kit = <root>\\kit), install.sh writes own_cache=1 into <prefix>/.installed (this copy = <prefix>/versions/moe-cache-v*).
    It is read here, not in a shim, so every way to start the launcher agrees: the command, the Startup link, the Start-menu / .bat paths and a plain `python moe_cache.py`.
    An install without the flag (every install made before this) returns None: it keeps using the user cache, nothing moves."""
    here = os.path.realpath(here or HERE)
    win = WINDOWS if windows is None else windows
    try:
        if win:
            root = os.path.dirname(here)
            rec = os.path.join(root, "install.json")
            if os.path.basename(here).lower() == "kit" and os.path.isfile(rec):
                with open(rec, encoding="utf-8-sig") as f:
                    if json.load(f).get("own_cache") is True:
                        return os.path.join(root, "cache")
            return None
        parent = os.path.dirname(here)
        if os.path.basename(parent) == "versions":
            prefix = os.path.dirname(parent)
            rec = os.path.join(prefix, ".installed")
            if os.path.isfile(rec):
                with open(rec, encoding="utf-8") as f:
                    vals = dict(l.rstrip("\n").split("=", 1) for l in f if "=" in l)
                if vals.get("own_cache") == "1":
                    return os.path.join(prefix, "cache")
    except (OSError, ValueError, AttributeError):
        pass
    return None


# the cache folder: XDG_CACHE_HOME when the user set it, else this install's own cache (own_cache_base), else ~/.cache
CACHE_DIR = os.path.join(os.environ.get("XDG_CACHE_HOME") or own_cache_base() or os.path.join(os.path.expanduser("~"), ".cache"), "moe-cache")
DEFAULT_CACHE_DIR = CACHE_DIR
NAME_RE = re.compile(r"[A-Za-z0-9_-]+")


# LAUNCHER-003: what launch_plan() sets while it builds a plan belongs to the building thread (control-page threads plan at the same time):
#   _TL.notes  recorders (lists) that want every say() line: (text, is_error) in order
#   _TL.quiet  >0: record but do not print (a caller that wants the plan as data, e.g. --plan-json)
#   _TL.max_ram  --max-ram of the plan being built (mem_cap() reads it before the MOE_CACHE_MAX_RAM_GB variable)
_TL = threading.local()
_UMASK_LOCK = threading.Lock()      # umask is per process: plans that change and restore it take turns, so one cannot restore the other's value


def say(msg, err=False):
    for rec in getattr(_TL, "notes", ()):
        rec.append((str(msg), bool(err)))
    if not getattr(_TL, "quiet", 0):
        print(msg, file=sys.stderr if err else sys.stdout, flush=True)


_SAID_ONCE = set()


def say_once(key, msg, err=True):
    """LAUNCHER-1158: one plain line per run for a fallback (an auto value replaced by a guess), however often the code asks."""
    if key not in _SAID_ONCE:
        _SAID_ONCE.add(key)
        say(msg, err=err)


def which(prog):
    return shutil.which(prog) or prog


def api_advice(want):
    """What a user does when the plugin build is for the other ggml backend API than llama-server (want = llama-server's API)."""
    want = int(want)
    if WINDOWS:
        return (f"use ggml-moe-cache-api{want}.dll from the kit: set MOE_CACHE_LIB to its full path (setx MOE_CACHE_LIB \"...\\ggml-moe-cache-api{want}.dll\" "
                "for good)")
    return (f"download moe-cache-vX.Y.Z{'-ggml0.26' if want == 3 else ''}-linux-x86_64.tar.gz (API {want}) from the Releases page, or build from source: "
            f"{'GGML_API=%d ' % want if want >= 3 else ''}./build.sh")


RELEASES_URL = "https://github.com/ggml-org/llama.cpp/releases"
_LS = {}        # the last search: {"path", "source", "build", "api", "looked": [places], "others": [paths]} (see find_llama_server)


exec(_code_of(os.path.join(_INC_DIR, "mcinc_lsbuild.py"), "mcinc_lsbuild"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_sysinfo.py"), "mcinc_sysinfo"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_net.py"), "mcinc_net"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_rules.py"), "mcinc_rules"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_child.py"), "mcinc_child"), globals())
exec(_code_of(os.path.join(_INC_DIR, "mcinc_loadrec.py"), "mcinc_loadrec"), globals())
exec(_code_of(os.path.join(_INC_DIR, "mcinc_planobj.py"), "mcinc_planobj"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_server.py"), "mcinc_server"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_loopfloor.py"), "mcinc_loopfloor"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_loads.py"), "mcinc_loads"), globals())


# ---- draft-model helpers: bin/moe_cache_draft.py (CLEANUP-812 part 1); the moved functions this file calls keep a thin wrapper here ----

def config_ini_spec_options(env):
    return _draft_mod().config_ini_spec_options(env)


def config_ini_spec_types(env):
    return _draft_mod().config_ini_spec_types(env)


def draft_compute_shared(ls, extra=(), n_devices=1, env=None):
    return _draft_mod().draft_compute_shared(ls, extra, n_devices, env)


def draft_repo_missing_line(hfd, md):
    return _draft_mod().draft_repo_missing_line(hfd, md)


def hf_draft_cached(spec, env, md=None, types=()):
    return _draft_mod().hf_draft_cached(spec, env, md, types)


def mtp_head_loaded_lazy(ls, machine):
    return _draft_mod().mtp_head_loaded_lazy(ls, machine)


def mtp_head_unchecked(args, env=None):
    return _draft_mod().mtp_head_unchecked(args, env)


def mtp_in_args(args, env=None):
    return _draft_mod().mtp_in_args(args, env)


def mtp_layer_skipped(ls, extra, machine):
    return _draft_mod().mtp_layer_skipped(ls, extra, machine)


def resolve_draft_model(args, env):
    return _draft_mod().resolve_draft_model(args, env)


def spec_type_values(args, env):
    return _draft_mod().spec_type_values(args, env)


def hf_cache_base(env):
    """The HF cache folder the pinned llama-server reads (common/hf-cache.cpp): LLAMA_CACHE, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub, then
    <home>/.cache/huggingface/hub where home is USERPROFILE on Windows and HOME elsewhere (a Git Bash HOME is not what the Windows server reads; critic fda6e34e L4)."""
    for var, sub in (("LLAMA_CACHE", ()), ("HF_HUB_CACHE", ()), ("HUGGINGFACE_HUB_CACHE", ()), ("HF_HOME", ("hub",)), ("XDG_CACHE_HOME", ("huggingface", "hub"))):
        if env.get(var):
            return os.path.join(env[var], *sub)
    home = env.get("USERPROFILE" if os.name == "nt" else "HOME") or os.path.expanduser("~")
    return os.path.join(home, ".cache", "huggingface", "hub") if home else None


def hf_snapshot_dir(root):
    """LAUNCHER-1497 L1: the snapshot folder the server reads from a cache: the commit named by refs/main (hf-cache.cpp), else every snapshot ('*', the first copy of a
    path wins). The online repo list the server prefers when it can reach the hub may differ: this is what the cache holds."""
    try:
        ref = open(os.path.join(os.path.dirname(root), "refs", "main"), encoding="utf-8").read().strip()
        if ref and os.path.isdir(os.path.join(root, ref)):
            return os.path.join(root, ref)
    except OSError:
        pass
    return os.path.join(root, "*")


def hf_repo_in_cache(repo, env):
    """True when the HF cache holds any GGUF of `user/model` (a repo that is downloaded, whether or not hf_pick_draft_file picks one of its files)."""
    import glob
    base = hf_cache_base(env) if "/" in repo else None
    if not base:
        return False
    root = os.path.join(base, "models--" + repo.partition(":")[0].replace("/", "--"), "snapshots")
    return bool(glob.glob(os.path.join(hf_snapshot_dir(root), "**", "*.gguf"), recursive=True))


def dense_spill_rule_applies(a, ctx, machine, user_argv):
    """LAUNCHER-1486: True when dense_spill_stage will run -np 1 -ub 256 on this plan (the same conditions as that stage, before it looks at the fit): the ladder then sizes the plan that runs."""
    sw = os.environ.get("MOE_CACHE_DENSE_SPILL_RULE", "")
    if sw == "0" or a.exact or int(ctx or 0) < (DENSE_SPILL_MIN_CTX if sw == "1" else DENSE_SPILL_DEFAULT_CTX):
        return False
    if sw != "1" and not machine.windows:
        return False
    return not (a.ub != "auto" or any(x in ("-np", "--parallel", "-ub", "--ubatch-size") or x.startswith(("--parallel=", "--ubatch-size=")) for x in user_argv))


def swa_full_in(args):
    """--swa-full among the llama-server arguments (or LLAMA_ARG_SWA_FULL set): every sliding-window layer then keeps the whole context (critic 7d636f2a med 5)."""
    return "--swa-full" in (args or []) or os.environ.get("LLAMA_ARG_SWA_FULL", "").strip().lower() in ("1", "true", "on", "yes", "enabled")


def np_in(args):
    """The slots llama-server will run: -np / --parallel among its arguments, else LLAMA_ARG_N_PARALLEL, else 4 (its default; -1 = auto = 4) (main 12-19 N2)."""
    v = arg_after(args or [], "-np", "--parallel") or os.environ.get("LLAMA_ARG_N_PARALLEL") or ""
    try:
        n = int(str(v).strip())
    except ValueError:
        return 4
    return n if n > 0 else 4


def head_cpu_on(a):
    """LAUNCHER-1067 (opt-in, built not measured): --head-cpu or MOE_CACHE_HEAD_CPU=1 keeps a dense model's output head (output.weight, or a tied model's token_embd copy) in
    host RAM when the plan does not fit the GPU, before any FFN layer goes there. --no-head-cpu and --exact turn it off; MoE models never (an expert layer of the same
    size costs far less per token on the CPU)."""
    if getattr(a, "exact", False) or getattr(a, "no_head_cpu", False):
        return False
    return bool(getattr(a, "head_cpu", False)) or os.environ.get("MOE_CACHE_HEAD_CPU", "").strip().lower() in ("1", "true", "yes", "on")


def dense_gpu_fit_pair(a, model, ctx, machine, with_q4=False, skip_mtp=False, rule=False, swa_full=False, n_seq=4):
    """LAUNCHER-982: (f16 fit, q8_0 fit) of a model without experts at `ctx` from planner/gguf_plan.py dense_gpu_fit(); None when the layout or the GPU memory is unknown.
    with_q4 (LAUNCHER-1063): the whole ladder (f16, q8_0, K q8_0 / V q4_0, q4_0 fit).
    Constants: with llama-server's own free-memory figure (--vram, or --list-devices on Windows AMD / Intel) compute buffer + context 0.20 GiB and no margin, calibrated on the PC
    (Qwen3.8-27B Q3_K_XL on the 16 GB RX 9070 XT, 14.65 GiB free, 2026-11-08: f16 KV at 32k and q8_0 KV at 64k run all on the GPU at 26.5 / 26.6 tok/s, f16 at 64k spills to 18.9);
    with nvidia-smi / sysfs the CUDA-measured 0.30 GiB + 0.25 GiB margin and the 0.4 GiB reporting gap."""
    free, gap = dense_fit_free(a, machine)
    if not free:
        return None
    try:
        from gguf_plan import dense_gpu_fit
        if a.vram:
            fixed, m = 0.20, (a.gpu_margin if a.gpu_margin is not None else 0.0)
        else:
            fixed, m = None, (a.gpu_margin if a.gpu_margin is not None else 0.25)
        pub = getattr(a, "plan_ub", None) or (int(a.ub) if str(getattr(a, "ub", "")).isdigit() else 512)       # the -ub this dense plan will run with (the user's, else llama.cpp's 512)
        rungs = (("f16", "f16"), ("q8_0", "q8_0"), KV_K8V4, ("q4_0", "q4_0"))
        kvs = (False, True, KV_K8V4, "q4_0")
        spec_kw = {"spec_gib_per_slot": a.ngram_gib_per_slot} if getattr(a, "ngram_gib_per_slot", 0.0) else {}          # DECODE-1612: passed only when the flag is on (older callers and stubs keep their signature)
        fit_kw = dict(spec_kw, head_cpu=True) if head_cpu_on(a) else spec_kw          # LAUNCHER-1067: dense_gpu_fit only (measured_need has no such argument; critic 9bea912e F2)
        ms = [measured_need(model, ctx, rung, pub, swa_full, n_seq, **spec_kw) for rung in rungs]      # LAUNCHER-1131: what an earlier load of this exact plan needed
        if fit_kw is not spec_kw:
            ms = [None] * len(rungs)          # critic 9bea912e N4: a stored load does not say where its head was, so --head-cpu sizes from the tables


        def sized(i):
            # LAUNCHER-1487 (critic N1): ONE decision for the plan that runs. The default plan (-np 4, -ub 512 or the user's) is sized first, exactly as dense_spill_stage sizes it; only
            # when that does not fit and the rule would run (rule=True), the -np 1 -ub 256 plan is sized (its own measured record, keyed on -ub 256) and the fit says one_slot.
            f4 = dense_gpu_fit(model, ctx, free, kvs[i], m, gap, fixed, skip_mtp, ms[i], ub=pub, swa_full=swa_full, n_seq=n_seq, **fit_kw)
            if not rule or not f4 or f4["fits"]:
                return f4
            # Opus critic of 8d355ee9 (HIGH): the KV ladder is sized with the memory-saving -ub 256 plan, as before -ub 1024 existed (the KV pick is unchanged). The 128k rule takes -ub 1024
            # only in dense_spill_stage, and only when the plan spills even at -ub 256 (dense_spill_pick_ub): a plan that fits at 256 must not be moved to 1024 (it would spill 0.41 GiB).
            rub = DENSE_SPILL_UB
            f1 = dense_gpu_fit(model, ctx, free, kvs[i], m, gap, fixed, skip_mtp, (None if fit_kw is not spec_kw else measured_need(model, ctx, rungs[i], rub, swa_full, 1, **spec_kw)), True, dense_spill_ub_saves(rub),
                               ub=rub, swa_full=swa_full, **fit_kw)
            if f1:
                f1["one_slot_measured"] = bool(f1.get("measured"))
                f1["rule_ub"] = rub
            return f1 or f4
        f16, q8 = sized(0), sized(1)
        kq8vq4 = sized(2) if with_q4 else True
        q4 = sized(3) if with_q4 else True
    except Exception:
        return None
    if not (f16 and q8 and kq8vq4 and q4):
        return None
    return (f16, q8, kq8vq4, q4) if with_q4 else (f16, q8)


def kv_quantized(cmd):
    """True when the command stores the KV cache in a quantized type (-ctk / -ctv: q8_0, q4_0 or a mix; LAUNCHER-1063 review: callers compared -ctk with "q8_0" only)."""
    kv = kv_plan_type(cmd, False)
    q = lambda t: t is True or (isinstance(t, str) and t in KV_QUANT)
    return any(q(t) for t in kv) if isinstance(kv, (tuple, list)) else q(kv)       # bf16 / f32 are not quantized (DeepSeek 7ad814bb note 2)


KV_4BIT_COST = ("floor-corrected on Qwen3-30B-A3B MoE, a different model, laptop, one run each: K q8_0 / V q4_0 +0.003 to +0.006 KL, q4_0 / q4_0 +0.022 to +0.040 KL (limit 0.015), same top token up to 5.8 points under f16; "
               "the dense 27B is not measured with a floor")
KV_K8V4 = ("q8_0", "q4_0")          # LAUNCHER-1063: K q8_0 / V q4_0 (laptop, 27B, against f16: top-1 94.6 % between q8/q8 96.5 % and q4/q4 92.9 %: K matters more than V)


KV_QUANT = ("q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl")      # the quantized KV types of llama.cpp (kv_quantized)
KV_ENV = ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V")      # llama-server reads these when -ctk / -ctv are not on its command line
KV_ENV_DRAFT = ("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V")      # ... and these when -ctkd / -ctvd are not (llama.cpp common/arg.cpp, pin and master)
KV_FLAGS = (("-ctk", "--cache-type-k"), ("-ctv", "--cache-type-v"))
KV_FLAGS_DRAFT = (("-ctkd", "--cache-type-k-draft", "--spec-draft-type-k"), ("-ctvd", "--cache-type-v-draft", "--spec-draft-type-v"))


def kv_given(cmd, draft=False):
    """(K, V) the KV cache types llama-server gets from this command (-ctk / -ctv) or, for a type the command does not give, from its environment
    (LLAMA_ARG_CACHE_TYPE_K / _V, read per argument as llama-server does); an empty variable counts as not set; None for a type set nowhere (f16).
    The one place every decision and key reads the KV types from (DeepSeek c203654e: the flags alone missed your environment types).
    draft=True: the draft model's types (-ctkd / -ctvd, else LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K / _V; DeepSeek e4692071 note 8)."""
    fk, fv = KV_FLAGS_DRAFT if draft else KV_FLAGS
    k, v = arg_after(cmd, *fk), arg_after(cmd, *fv)
    ek, ev = (os.environ.get(n) or None for n in (KV_ENV_DRAFT if draft else KV_ENV))
    return (k if k is not None else ek), (v if v is not None else ev)


def kv_user_set(extra):
    """True when you chose the KV types yourself (-ctk / -ctv after --, or LLAMA_ARG_CACHE_TYPE_K / _V): your types win over --fast=kv, so the launcher suggests no
    other KV type then (DeepSeek e76491fe note 2: one rule for the MoE and the dense path; your own explicit f16 is a choice too)."""
    return any(x is not None for x in kv_given(extra))


def kv_plan_type(extra, kv_q8=False):
    """The KV type the memory planner sizes: your -ctk / -ctv (after --), else LLAMA_ARG_CACHE_TYPE_K / _V from the environment llama-server inherits (your types too:
    the launcher then adds no -ctk / -ctv of its own, DeepSeek 7ad814bb), else the launcher's own q8_0 flag, else f16. -> False (f16 both), True (q8_0 both), a type name
    (q4_0, q5_1, bf16, f32 ...), or a (K, V) pair (gguf_plan.kv_type_of). A type the planner does not know is sized as f16, with one line (note 3)."""
    k, v = kv_given(extra)                   # your flags, else LLAMA_ARG_CACHE_TYPE_K / _V (yours too: the launcher then adds no -ctk / -ctv of its own)
    if k is None and v is None:
        return bool(kv_q8)
    planner_path()
    from gguf_plan import kv_type_of
    kv, unknown = kv_type_of(k, v)
    for t in unknown:
        say_once(f"kv-unknown-{t}", f"moe-cache: KV cache type {t} is not in the planner's table: its memory is sized as f16 (errs high; the plan may keep fewer layers on the GPU than fit)")
    return kv


KV_LADDER = (("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0"))      # the entries of dense_gpu_fit_pair(..., with_q4=True), largest first


def kv_fit_index(kv_k, kv_v=None, model=None):
    """Which entry of the dense_gpu_fit_pair(..., with_q4=True) ladder (KV_LADDER: f16, q8_0/q8_0, K q8_0 / V q4_0, q4_0/q4_0) sizes these KV types: the entry itself, else
    the smallest entry that is NOT smaller (bytes per K + V value, gguf_plan.KV_ELEM_BY_NAME; an unknown type counts as f16), so a fit is never judged on a smaller cache.
    None when every entry is smaller (f32): the fit is unknown then. A type not given is llama.cpp's f16, for V as for K (DeepSeek e4692071 note 2: -ctk q4_0 alone counted
    as q4_0 / q4_0 and was sized too small). model: the bytes are the model's own KV cache (gguf_plan.kv_bytes: its K and V widths, which differ on MLA and some
    other layouts; Codex aa551d2b note 2), else bytes per K + V value."""
    kv = (kv_k or "f16", kv_v or "f16")
    if kv in KV_LADDER:
        return KV_LADDER.index(kv)
    planner_path()
    import gguf_plan as gp_
    size = {p: sum(gp_.KV_ELEM_BY_NAME.get(t, 2.0) for t in p) for p in KV_LADDER + (kv,)}
    if model:
        try:
            real = {p: gp_.kv_bytes(model, 65536, gp_.kv_type_of(*p)[0]) for p in size}
            if all(real.values()):          # a layout kv_bytes does not model (None): bytes per value, as before
                size = real
        except Exception:
            pass
    b = size.__getitem__
    fits = [i for i, e in enumerate(KV_LADDER) if b(e) >= b(kv)]
    return max(fits, key=lambda i: -b(KV_LADDER[i])) if fits else None


def kv_fit_entry(pair, kv_k, kv_v=None, model=None):
    """The ladder entry of dense_gpu_fit_pair for these KV types (kv_fit_index, with the model's K / V widths; a shorter ladder takes its last entry, which is larger); None when unknown."""
    i = kv_fit_index(kv_k, kv_v, model)
    return pair[min(i, len(pair) - 1)] if pair and i is not None else None


LAUNCHER_CACHE = [False]       # set by gpu_cache_stage when the LAUNCHER (--gpu-cache auto / MIB) added --moe-cache-mib; a user's own `-- --moe-cache-mib` leaves it False


LAZY_AUTO_MIN = 4 * 2**30       # llama.cpp b13565 lazy_read::add: in --lazy-mode auto a TENSOR_READ_LAZY tensor above 4 GiB is read on demand (never prefetched, never MAP_POPULATE)


def lazy_table_bytes(model):
    """LAUNCHER-1010: bytes of the per-layer token-embedding tables (per_layer_token_embd: Flash-Next's 28.8 GB n-gram table, Gemma 4's PLE) that llama.cpp reads
    lazily in its default --lazy-mode auto (each tensor above LAZY_AUTO_MIN); 0 when there is none or the header cannot be read."""
    try:
        planner_path()
        import gguf_plan as gp_
        return sum(sz for p in gp_.shards(model) for name, sz in gp_.read_tensors(p) if "per_layer_token_embd" in name and sz > LAZY_AUTO_MIN)
    except Exception:
        return 0


def lazy_table_plan(table, load_mode, by_rule, igpu, lazy_user):
    """LAUNCHER-1010 (pure): what keeps a big sparse table (table bytes) out of RAM at start. llama.cpp b13565 maps it lazily and leaves it out of the whole-file
    prefetch (patch 0097 or not: madvise WILLNEED / PrefetchVirtualMemory cover only the other ranges, MAP_POPULATE is skipped, the table gets MADV_RANDOM),
    UNLESS lazy reads are off: --lazy-mode off, or a load without mmap (none, mlock; or auto, which drops mmap) on a machine whose GPU has no mmap support (an
    integrated GPU: Vulkan and CUDA report it), when the whole table is read into RAM. Returns (the --load-mode to use instead or None, the start line or None)."""
    if not table:
        return None, None
    gb = f"{table / 1e9:.1f} GB"
    if str(lazy_user or "").lower() == "off":
        return None, (f"moe-cache: note: --lazy-mode off: the model's {gb} per-layer embedding table is read into RAM at start (llama.cpp's default, auto, reads "
                      "its rows from the file when a token needs them)")
    no_mmap = str(load_mode or "auto").lower() in ("none", "mlock", "auto")
    if no_mmap and igpu:
        if by_rule:
            return "mmap", (f"moe-cache: --load-mode mmap kept: without mmap, llama.cpp turns its lazy reads off on an integrated GPU and would read the model's {gb} "
                            "per-layer embedding table into RAM at start")
        return None, (f"moe-cache: note: --load-mode {load_mode or 'auto'} on an integrated GPU: llama.cpp turns its lazy reads off, so the model's {gb} per-layer "
                      "embedding table is read into RAM at start; --load-mode mmap keeps it in the file")
    return None, f"moe-cache: the model's {gb} per-layer embedding table stays in the file: llama.cpp reads its rows when a token needs them (lazy, not prefetched at start)"


def lazy_table_stage(cmd, extra, model, machine, ls, by_rule):
    """LAUNCHER-1010, after the load-mode rules: one line for a model with a big lazy table, and the launcher's own --load-mode none undone where it would read the
    whole table into RAM. Nothing for any other model (no extra probe, no line)."""
    table = lazy_table_bytes(model)
    if not table:
        return
    user_lm = arg_after(extra, "--load-mode", "-lm")
    mode = user_lm or (cmd[cmd.index("--load-mode") + 1] if "--load-mode" in cmd else None)
    igpu = False
    if str(mode or "auto").lower() in ("none", "mlock", "auto"):
        try:
            listing = machine.list_devices(ls) or ""
            devs = re.findall(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL)\d*): (.+?) \(", listing, re.M)
            dev = arg_after(extra, "--device", "-dev")
            used = [d for d in devs if not dev or d[0] in str(dev).split(",")]
            igpu = bool(used) and any(is_igpu_name(d[1].strip()) for d in used) and str(dev or "").lower() != "none"
        except Exception:
            igpu = False
    new, line = lazy_table_plan(table, mode, by_rule and not user_lm, igpu, arg_after(extra, "--lazy-mode", "-lzm"))
    if new and "--load-mode" in cmd:
        cmd[cmd.index("--load-mode") + 1] = new
        LOAD_NONE_BY_RULE[0] = False
    if line:
        say(line)


def load_mode_cache_none(a, cmd, extra, machine, model, cram, gpu_cache=True):
    """CACHE-1187 / LAUNCHER-1188: when the launcher itself turns on llama.cpp's GPU expert cache (--gpu-cache auto / MIB, stock engine) for a MoE model that fits the RAM the
    server may use, the load is `--load-mode none` instead of mmap. Measured once (laptop 4060, 35B IQ3_XXS, b12207, single request at 8k and 60k, stock cache 3000 with and without it,
    2 runs with it, 1 without): prompt +14-20 %, decode +8-11 %; llama.cpp itself warns that mmap is slow with CPU-side experts. `none` copies the whole file into private RAM, so only when the
    file plus the prompt cache (`cram` MiB) plus the reserve fit the server's RAM; the reserve is the one load_mode_low_ram uses (the larger of 4 GiB and what the machine keeps free).
    Not for --exact / --stock, -ot, a load flag of your own, or a cache flag you passed yourself after --. Returns the plain note, or None."""
    if a.exact or a.stock or ("-ot" in cmd or "--override-tensor" in cmd) or any(x in ("--load-mode", "-lm", "--mmap", "--no-mmap", "--mlock") or x.startswith(("--load-mode=", "-lm=")) for x in extra):
        return None
    try:
        size = model_file_bytes(model, strict=True)
        avail = machine.mem_for_server(a.ram)
        total, cap = machine.mem_total(), machine.mem_cap()
    except (OSError, TypeError):
        return None
    if not size or not avail:
        return None
    margin = max(LOAD_MODE_RAM_MARGIN_GIB, (total - cap) / 2**30 if total and cap and total > cap else 0.0)
    need = size / 2**30 + cram_gib(cram, 0.0) + margin
    if need > avail / 2**30:
        return None
    if not gpu_cache:      # LAUNCHER-1691: the stock-path default (our test PC, b13565, Qwen3.6-35B-A3B UD-IQ3_XXS at 64k, 4 expert layers on the CPU, n=2, forecast)
        return (f"load: --load-mode none (default on the stock path with CPU-side experts): the {size / 2**30:.1f} GiB model fits the {avail / 2**30:.1f} GiB of RAM this server may use "
                f"(with the prompt cache and a {margin:.1f} GiB reserve). On our test PC (two runs per arm, drafting off, a forecast) it held 3.3 GiB in RAM instead of 13.8, the server was "
                "ready in 14 s instead of 32, decode was within the run-to-run spread, and its private memory peak was 1.3 GiB higher (16.4 instead of 15.1); "
                "--load-mode mmap after -- or --exact keeps mmap")
    return (f"GPU expert cache: the {size / 2**30:.1f} GiB model fits the {avail / 2**30:.1f} GiB of RAM this server may use (with the prompt cache and a {margin:.1f} GiB reserve): "
            "--load-mode none (llama.cpp warns that mmap is slow with CPU-side experts; --exact or --load-mode after -- keeps mmap)")


def load_mode_fit_none(a, cmd, extra, machine, ctx, pair, kv_name, kv_v=None):
    """LAUNCHER-1068: Windows, a dense model that fits fully on the GPU (the LAUNCHER-982 estimate, not --fit spilling, no -ot) loads with `--load-mode none`: the default mmap load
    spiked used RAM by ~12 GB for Qwen3.8-27B on the PC (2026-11-10), `--load-mode none` added 2-6 GB and was ready in under a minute. Returns the plain note, or None (mmap stays):
    Linux, --exact / --stock, a layout that spills to RAM (mmap keeps those weights file-backed), an unknown fit, or a load flag of your own (--load-mode / -lm / --mmap / --no-mmap / --mlock)."""
    if not machine.windows or a.exact or a.stock or not pair or ("-ot" in cmd or "--override-tensor" in cmd) or arg_after(cmd, "-ngl", "--n-gpu-layers") == "0":
        return None
    if any(x in ("--load-mode", "-lm", "--mmap", "--no-mmap", "--mlock") or x.startswith(("--load-mode=", "-lm=")) for x in extra):
        return None
    r = kv_fit_entry(pair, kv_name, kv_v, a.model)          # LAUNCHER-1063: each ladder type is sized as itself, any other as the nearest entry that is not smaller (unknown: mmap stays)
    if not r or not r["fits"]:
        return None
    return "the model fits fully on the GPU: --load-mode none (no memory-mapped copy of the file in RAM while loading; seen on one PC run, no published record yet; --exact or --load-mode after -- keeps llama.cpp's default)"


LOAD_MODE_RAM_MARGIN_GIB = 4.0
LOAD_MODE_SMALL_SPILL_GIB = 3.0      # the part of a dense model that stays in RAM (planner) up to which the GPU takes "almost all" of it


def mmap_working_set_short(size_gib, avail_gib, cram_gib, margin_gib):
    """True when a memory-mapped load leaves less than the reserve: the whole file (every page it reads, also the part that stays in RAM) enters the working set, plus the prompt cache
    (`--cache-ram`), against the RAM available to the server. Pure; GiB in, bool out."""
    return avail_gib - size_gib - cram_gib < margin_gib


LLAMA_PROMPT_CACHE_GIB = 8.0      # llama-server's own --cache-ram default (and what -1, "no limit", is counted as: a floor, the real use can be larger)


def cram_gib(v, absent=LLAMA_PROMPT_CACHE_GIB):
    """GiB of host RAM a --cache-ram value lets llama-server's prompt cache take (one parser for load_mode_low_ram and load_mode_cache_none): "0" is off (0), "-1" is no limit (counted as
    llama's own default of 8 GiB: unknown / large), digits are MiB, a missing flag is `absent` (llama's default of 8 GiB unless the caller knows better; anything else unreadable counts as `absent`)."""
    if v is None:
        return absent
    v = str(v).strip()
    if v == "-1":
        return LLAMA_PROMPT_CACHE_GIB
    if v.isdigit():
        return int(v) / 1024
    return absent


def prompt_cache_gib(extra):
    """GiB of host RAM llama-server's prompt cache may take, read from the --cache-ram in the command (command_stage has put the launcher's own value there by then: 2048 MiB, 0 below 16 GB
    of memory, MOE_CACHE_PROMPT_CACHE_MIB, cut to the free commit): 0 = off, -1 = unknown / large (8 GiB), no flag = llama's own default (8 GiB)."""
    return cram_gib(arg_after(extra, "--cache-ram", "-cram"))


MMAP_SPIKE_ENV = "MOE_CACHE_MMAP_SPIKE"


def mmap_spike_on():
    """The whole-file working-set rule of load_mode_low_ram is OFF unless MOE_CACHE_MMAP_SPIKE=1 (owner R1: a default change; not measured at a 5-9 GiB spill, where `none` puts the spill
    into pinned Vulkan host memory)."""
    return os.environ.get(MMAP_SPIKE_ENV, "") == "1"


def model_file_bytes(model, strict=False):
    """Bytes of the whole model: every shard of a split GGUF, else the file. strict (audit 2026-12-06, critic): a split model with a missing shard, or a shard that cannot be read,
    raises OSError instead of falling back to the first file's size (a rule that decides by the size must not decide on an undercount)."""
    try:
        planner_path()
        from gguf_plan import shards
        paths = shards(model)
        m = re.search(r"-(\d+)-of-(\d+)\.gguf$", model)
        if strict and m:
            n = int(m.group(2))
            if n > 10000:
                raise OSError(f"split GGUF: {n} shards is not a real count")
            want = {os.path.normpath(model[:m.start()] + f"-{i:05d}-of-{m.group(2)}.gguf") for i in range(1, n + 1)}        # exactly shards 1..N by name: a stray `-copy-of-` file or a gap does not count
            have = {os.path.normpath(x): x for x in paths}               # glob keeps the user's spelling (`bin//m-...`): compare normalised, but stat the real path (`link/../` is not `./`)
            if not want <= set(have):
                raise OSError(f"split GGUF: shards {sorted(os.path.basename(x) for x in want - set(have))} not found next to {os.path.basename(model)}")
        if strict and m:
            paths = [have[w] for w in sorted(want)]          # the canonical shards only: a stray backup beside a complete set is not counted
        if strict and not (paths and all(os.path.isfile(p) for p in paths)):
            raise OSError("not every shard is a file")       # LAUNCHER-1431: a folder with a shard's name has a size too
        return sum(os.path.getsize(p) for p in paths)
    except Exception:
        if strict:
            raise OSError(f"cannot size every shard of {os.path.basename(model)}")
        return os.path.getsize(model)


def load_mode_low_ram(a, cmd, extra, machine, model, spill_gib=None):
    """LAUNCHER-1133 follow-up (critic 2026-11-12: bounded, margin from the cap): a dense model that does NOT fit fully on the GPU keeps mmap (the weights that stay in RAM are file-backed and
    can be evicted), unless the mmap load itself would eat the RAM the server may use: chain's real load of f5af74c (27B UD-Q3_K_XL, 64k, q4_0, mmap) read ~9-12 GB of mapped file pages into
    the working set and tripped the 26 GB guard; 29520bb used `--load-mode none` for the same model. Then `--load-mode none` (the GPU takes the weights as they are read), but ONLY when
      - the file is at least as big as the RAM the server may use minus the reserve (mmap would fill it), and
      - the part that stays in RAM (spill_gib, the planner's over-GiB of the chosen KV rung) plus the reserve still fits in that RAM (none copies it into private memory: commit and used RAM
        go up by that part; a 40 GiB file with 14 GiB available stays mmap).
    The reserve is the larger of 4 GiB and what the machine keeps free (physical RAM minus mem_cap(): max(4 GiB, 12.5 %)). Same exceptions as load_mode_fit_none (Linux, --exact / --stock, -ot,
    CPU-only, a load flag of your own). Unknown spill -> mmap stays. Returns the plain note, or None."""
    if not machine.windows or a.exact or a.stock or ("-ot" in cmd or "--override-tensor" in cmd) or arg_after(cmd, "-ngl", "--n-gpu-layers") == "0" or spill_gib is None:
        return None
    if any(x in ("--load-mode", "-lm", "--mmap", "--no-mmap", "--mlock") or x.startswith(("--load-mode=", "-lm=")) for x in extra):
        return None
    try:
        size = model_file_bytes(model)
        avail = machine.mem_for_server(a.ram)
        total, cap = machine.mem_total(), machine.mem_cap()
    except (OSError, TypeError):
        return None
    if not size or not avail:
        return None
    margin = max(LOAD_MODE_RAM_MARGIN_GIB, (total - cap) / 2**30 if total and cap and total > cap else 0.0)
    # chain's real load of 28b80a9 (27B, 64k, q4_0, plan "0.7 GiB over", 19 GB available, apps open): mmap staged ~11.5 GB through RAM, available fell 16.0 -> 4.4 GB in 3 s and the RAM guard
    # stopped it; `--load-mode none` on the same plan peaks at 3.8 GB. When the GPU takes almost all of the model (the planner's spill is small), mmap only adds that staging spike.
    if spill_gib <= min(LOAD_MODE_SMALL_SPILL_GIB, 0.25 * size / 2**30):
        return (f"the GPU takes almost all of the {size / 2**30:.1f} GiB model (about {spill_gib:.1f} GiB stays in RAM): --load-mode none (a memory-mapped load would stage the file "
                "through RAM first, measured once as ~11.5 GB at once for the 27B; the part that stays in RAM is the planner's estimate; --exact or --load-mode after -- keeps llama.cpp's default)")
    # critic L3: the mmap load stages what goes to the GPU (file minus the part that stays in RAM) through RAM at once; mmap stays only when that, the reserve and a second reserve for the
    # desktop's own growth fit in the RAM available to the server; and `none` copies the part that stays in RAM, which has to fit too (a 40 GiB file with 14 GiB available stays mmap).
    stage = size / 2**30 - spill_gib
    if spill_gib + margin > avail / 2**30:
        return None                                                    # `none` would copy the part that stays in RAM, and that does not fit either
    cram = prompt_cache_gib(extra)
    # critic fix 8: the whole-file rule reads the RAM available now (not clipped at mem_cap(), which already holds the reserve) and the size of every shard
    avail_now = machine.mem_for_server(a.ram) if a.ram else (getattr(machine, "mem_available", lambda: None)() or avail)
    ws_short = mmap_spike_on() and mmap_working_set_short(size / 2**30, avail_now / 2**30, cram, margin)
    if avail / 2**30 >= stage + 2 * margin and not ws_short:
        return None
    if ws_short and avail / 2**30 >= stage + 2 * margin:
        return (f"the memory-mapped load would put the whole {size / 2**30:.1f} GiB file into the working set (file-backed pages, also the part that stays in RAM) and, with the "
                f"{cram:.1f} GiB prompt cache, leave under the {margin:.1f} GiB the machine keeps free ({avail_now / 2**30:.1f} GiB available now): --load-mode none (switched on by "
                f"{MMAP_SPIKE_ENV}=1; not measured at this size; --exact or --load-mode after -- keeps llama.cpp's default)")
    return (f"the model file is {size / 2**30:.1f} GiB, {avail / 2**30:.1f} GiB of RAM is available to the server and a memory-mapped load would stage about {stage:.1f} GiB of it through RAM "
            f"(plus {margin:.1f} GiB the machine keeps free, twice); about {spill_gib:.1f} GiB stays in RAM: --load-mode none (the weights are read into memory as the GPU takes them; "
            "--exact or --load-mode after -- keeps llama.cpp's default)")


def gpu_fit_words(r, kv_name):
    """The numbers behind a fit estimate, plain: model + KV + compute (+ margin) = need of free."""
    return (f"model {r['model_gib']:.1f} + {kv_name} KV {r['kv_gib']:.1f} + compute {r['fixed_gib']:.1f}" + (f" + margin {r['margin_gib']:.2f}" if r['margin_gib'] else "")
            + f" = {r['need_gib']:.1f} GiB of {r['free_gib']:.1f} GiB free" + (" (sized with -np 1 -ub " + str(r.get("rule_ub") or DENSE_SPILL_UB) + ", what the 128k rule runs" + ("; the earlier load's slot count is not adjusted" if r.get("one_slot_measured") else "") + ")" if r.get("one_slot") else ""))


LOAD_NONE_BY_RULE = [False]   # set by command_stage when the launcher itself chose --load-mode none (fits-fully, small spill, low RAM): the commit check must not turn it back into mmap
EXPECT_CPU_WORK = [False]     # set by command_stage: the plan itself puts work on the CPU (the log scan then stays quiet)
# DENSE-PLACE (R22, minmax-research-1 12-15): set by command_stage for a dense model placed by llama.cpp's --fit. Such a plan has no load recorder (it places no experts), so
# llama-server stayed at verbosity 3, where it prints neither 'offloaded N/M layers' nor its buffer sizes (PC record rel27b_20261206: none in 135 lines): the
# LAUNCHER-983 'only N of M layers are on the GPU' warning could never fire and the layer split --fit chose was never shown or recorded (TEST-1245).
DENSE_PLACEMENT_WATCH = [False]
CPU_ATTN_RE = re.compile(r"layer\s+(\d+) is assigned to device (\S+) but Flash Attention over K/V rows is assigned to device CPU")
OFFLOADED_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")


def cpu_placement_note(line, cpu_run=False):
    """LAUNCHER-983: (key, warning) for a llama-server log line that says work was placed on the CPU although a GPU is used, else None. cpu_run: the launcher itself asked for the
    CPU (--cpu-only / --device none / -ngl 0), so 'offloaded 0/N' is expected."""
    text = line.decode(errors="replace") if isinstance(line, bytes) else line
    m = CPU_ATTN_RE.search(text)
    if m:
        # LAUNCHER-1222 (3): llama.cpp prints this line for two causes it does not tell apart ("usually due to missing support"): the GPU backend cannot run this model's
        # attention with these settings (it then turns flash attention off; Granite 1B on the PC's Vulkan decoded 530 tok/s after it), or the KV cache did not fit
        return ("attn", f"moe-cache: WARNING: llama-server runs the attention over the KV cache of layer {m.group(1)} (weights on {m.group(2)}) on the CPU. Either the GPU backend "
                        "does not support this model's attention with these settings (llama.cpp then turns flash attention off; often harmless, e.g. on a small model), or the KV "
                        "cache did not fit in GPU memory next to the model, and then decode is much slower (seen on our test PC, Qwen3.8-27B at 64k). "
                        "If the decode speed looks fine, nothing to do; if it is slow, a smaller --ctx or an 8-bit KV cache keeps it on the GPU")
    m = OFFLOADED_RE.search(text)
    if m and not cpu_run and int(m.group(1)) < int(m.group(2)):
        return ("offload", f"moe-cache: WARNING: only {m.group(1)} of {m.group(2)} layers are on the GPU: the rest run on the CPU and decode will be slower. "
                           "Free GPU memory, use a smaller --ctx or an 8-bit KV cache")
    return None


IGPU_NAME_RE = re.compile(r"(Radeon(?:\(TM\))? Graphics|Radeon\s+\d{3}M|Radeon\s+80[56]0S|UHD Graphics|Iris|Intel\(R\) Graphics|Graphics(?: \(.*\))?$)", re.I)
ARC_NAME_RE = re.compile(r"\bArc(?:\(TM\))?\s+(?:Pro\s+)?[AB]\d{2,3}", re.I)       # a discrete card: Arc A770, Arc B580, Arc Pro A60; `Intel(R) Arc(TM) Graphics` (Core Ultra) stays integrated


def fa_value(extra):
    """Your own flash-attention setting after `--` (the last one wins, as in llama.cpp): the lower-cased value of -fa / --flash-attn[=V], "off" for --no-flash-attn, None when you gave none
    (the launcher's own command then has `-fa on`)."""
    v = None
    ex = [str(x) for x in (extra or [])]
    for i, x in enumerate(ex):
        k, eq, val = x.partition("=")
        if k == "--no-flash-attn":
            v = "off"
        elif k in ("-fa", "--flash-attn"):
            v = (val if eq else (ex[i + 1] if i + 1 < len(ex) else "")).strip().lower()
    return v


def fa_key(args, default):
    """LAUNCHER-1521: flash attention as the load record names it: "on" / "off" / the other value given (auto). default: what no -fa in args means (the launcher's own command
    has -fa on: "on" for a plan's `extra`; llama.cpp's own default for a finished command: "auto")."""
    v = fa_value(args)
    if v is None:
        return default
    if v == "" or v.startswith("-"):
        return "on"          # LAUNCHER-1521 L2: a bare -fa (nothing after it, or the next flag) is an ERROR in llama.cpp b12969 (arg.cpp:1746-1760; warned at start); "on" is only the record's label
    return "on" if v in ("on", "1", "true", "enabled") else "off" if v in ("off", "0", "false", "disabled") else v


def fa_on_in(extra):
    """The stock rows were measured with flash attention on: yes when you gave no -fa (the launcher's own is `-fa on`) or the last one is on; off or auto is not."""
    v = fa_value(extra)
    return v is None or v in ("on", "1", "true", "enabled")


GPU_PIN_FLAGS = ("--rpc", "--device", "-dev", "-ts", "--tensor-split", "-sm", "--split-mode", "--main-gpu", "-mg")
GPU_PIN_ENV = ("LLAMA_ARG_RPC", "LLAMA_ARG_DEVICE", "LLAMA_ARG_TENSOR_SPLIT", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_MAIN_GPU")


def gpu_pinned(extra):
    """LAUNCHER-1519 (critic 5d329e56): the user chose the GPU(s) the server uses, with a flag or with llama.cpp's own environment variable (LLAMA_ARG_DEVICE=none included)."""
    if any(x in GPU_PIN_FLAGS or x.startswith(("--device=", "--tensor-split=", "--split-mode=", "--main-gpu=")) for x in (extra or [])):
        return True
    return any(os.environ.get(k) not in (None, "") for k in GPU_PIN_ENV)


def is_igpu_name(name):
    """Audit 2026-12-06 row 6: integrated by name. Mesa/RADV names a Ryzen iGPU `AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)` (no `(TM)`, a codename after it: a card is
    `AMD Radeon RX 9070 XT (RADV GFX1201)`), and a discrete Intel Arc is `Intel(R) Arc(TM) A770 Graphics`, which the trailing `Graphics` would flag: an Arc with a model letter+number is a card (the Core Ultra iGPU is plain `Intel(R) Arc(TM) Graphics`)."""
    return not ARC_NAME_RE.search(name) and bool(IGPU_NAME_RE.search(name))


def auto_gpu_device(extra, listing, cpu_only=False, multi_gpu=False):
    """LAUNCHER-983 (owner's choice 2026-11-09): the --device value that leaves integrated GPUs out when the listing has at least one integrated GPU (by name: 'Radeon(TM) Graphics',
    'UHD Graphics', 'Iris') AND at least one card that is not: (ids joined by commas, names, all listed ids). The plan, the control page and now the server use the same cards; two real
    cards still split as llama.cpp does by default. None when there is nothing to leave out, an integrated GPU is the only kind (used as before), the user chose (--device / -dev / -ts /
    -sm / --main-gpu), or the CPU / the multi-GPU prototype is wanted."""
    if cpu_only or multi_gpu or not listing:
        return None
    if gpu_pinned(extra):
        return None
    devs = re.findall(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL)\d*): (.+?) \((\d+) MiB, (\d+) MiB free\)", listing, re.M)
    igpu = [d for d in devs if is_igpu_name(d[1].strip())]
    real = [d for d in devs if not is_igpu_name(d[1].strip())]
    if not igpu or not real:
        return None
    return ",".join(d[0] for d in real), ", ".join(d[1].strip() for d in real), [d[0] for d in devs]


VK_DEV_RE = r"^\s+(Vulkan\d+): (.+?) \((\d+) MiB, (\d+) MiB free\)"


def user_device_igpu_note(extra, listing):
    """LAUNCHER-1679 (n1224kvonly, PC 12-24): your own --device names an integrated GPU while a discrete card is listed. -> the line, or None. A pin copied from an earlier
    command of ours can do this: with the hand-over on, llama.cpp sees only the picked card (GGML_VK_VISIBLE_DEVICES), which is then Vulkan0; without that filter Vulkan0 is
    the first raw device, on that PC the integrated GPU. The server then ran on the iGPU (its memory is system RAM: 13 GB private, the RAM guard stopped every run), while
    the plan was sized for the discrete card. Your choice stays (it is yours); the line says which card it is."""
    if not listing:
        return None
    want = None
    ex = list(extra or [])
    for i, x in enumerate(ex):
        if x in ("--device", "-dev") and i + 1 < len(ex):
            want = ex[i + 1]
        elif x.startswith("--device="):
            want = x.split("=", 1)[1]
    if not want:
        return None
    devs = re.findall(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL)\d*): (.+?) \((\d+) MiB, (\d+) MiB free\)", listing, re.M)
    names = {d[0]: d[1].strip() for d in devs}
    real = [d for d in devs if not is_igpu_name(d[1].strip())]
    chosen = [w.strip() for w in want.split(",") if w.strip()]
    ig = [w for w in chosen if w in names and is_igpu_name(names[w])]
    if not ig or not real:
        return None
    return (f"moe-cache: WARNING: your --device {want} names {', '.join(f'{w} ({names[w]})' for w in ig)}, an integrated GPU: it shares system RAM and is far slower; "
            f"the discrete card here is {', '.join(f'{d[0]} ({d[1].strip()})' for d in real)}. The memory plan is sized for the discrete card. A device number copied "
            "from an earlier command of ours can point elsewhere: with the hand-over on, our command shows llama.cpp the picked card alone, which is then Vulkan0. "
            f"Leave --device out to let the launcher pick, or name {real[0][0]}")


def _handover_on(v):
    """patch 0099 reads GGML_SCHED_HANDOVER with atoi: optional leading white space, an optional sign, then the decimal digits; the rest of the text is ignored ("2debug" is 2, "0_2" is 0,
    "x" is 0). 1 = on, 2 and more = on with debug lines (the PC pairs ran 2). LAUNCHER-1501 pinned only the exact text "1"; Codex e2e23c66: same prefix rule as the patch."""
    m = re.match(r"[ \t\n\v\f\r]*([+-]?[0-9]+)", str(v or ""))      # C isspace / isdigit: ASCII only (Codex 1b6a5302: Python's \d took a full-width "２" that atoi reads as 0)
    return bool(m) and int(m.group(1)) >= 1


VK_RAW_MAX_AGE_S = 7 * 86400


def _vk_raw_key(ls, listed):
    try:
        st = os.stat(ls)
        return json.dumps([os.path.basename(ls), st.st_size, st.st_mtime_ns, sorted(listed.items())])
    except OSError:
        return None


def vk_raw_disk_get(ls, listed):
    """L5 / F12 (critic-opus-25): the raw Vulkan device order of this server file with this listing, stored by an earlier launch (a verified-complete probe only), or None."""
    k = _vk_raw_key(ls, listed)
    if not k:
        return None
    try:
        with open(os.path.join(CACHE_DIR, "vk-raw-order.json"), encoding="utf-8") as f:
            d = json.load(f)
        e = d.get(k)
        if isinstance(e, dict) and time.time() - float(e.get("at", 0)) < VK_RAW_MAX_AGE_S and isinstance(e.get("raw"), list) and e["raw"]:
            return [(str(n), int(m)) for n, m in e["raw"]]
    except (OSError, ValueError, TypeError):
        pass
    return None


def vk_raw_hit_ok(ls, ids, listed, raw, machine):
    """T1 (critic-opus-25 round 5): a stored raw order is used only after ONE listing with the stored pick: llama-server must list exactly the picked cards (names and MiB, in
    the picked order). Anything else (an error, another card, a missing one) = not trusted, the order is probed in full (the Codex 12-15 fix: a changed raw order behind an identical filtered listing)."""
    try:
        idx = []
        for x in ids:
            hits = [i for i, d in enumerate(raw) if d == listed[x]]
            if len(hits) != 1:
                return False
            idx.append(hits[0])
        rc, text = machine.list_devices_env(ls, {"GGML_VK_VISIBLE_DEVICES": ",".join(str(i) for i in idx)})
        found = [(d[1].strip(), int(d[2])) for d in re.findall(VK_DEV_RE, text or "", re.M)]
        return rc == 0 and found == [listed[x] for x in ids]
    except Exception:
        return False


def vk_raw_disk_put(ls, listed, raw):
    k = _vk_raw_key(ls, listed)
    if not k:
        return
    try:
        p = os.path.join(CACHE_DIR, "vk-raw-order.json")
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}

        def _fresh(v):
            try:
                return isinstance(v, dict) and time.time() - float(v.get("at", 0)) < VK_RAW_MAX_AGE_S
            except (TypeError, ValueError):
                return False                       # T3: one bad "at" value is dropped, it does not block the save
        d = {x: v for x, v in d.items() if _fresh(v)}
        d[k] = {"at": time.time(), "raw": [list(r) for r in raw]}
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = p + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, p)
    except (OSError, TypeError, ValueError):
        pass


def vk_visible_pin(ag, listing, ls, machine, environ=None, exact=False, max_raw=16, force=False):
    """LAUNCHER-1501 (CACHE-1421 P2, PC 12-13): auto_gpu_device leaves the integrated GPU out with --device, but llama.cpp still sees every Vulkan device, and the
    hand-over (patch 0099, GGML_SCHED_HANDOVER=1) then refuses every graph at its check 12 (PC n1213ho7: RX 9070 XT + iGPU, never engaged; with only the 9070
    visible it engaged, n1213ho5). So, ONLY while the hand-over is on (the measured scope, R19; stock and plugin speed without it were not measured with the pin)
    and not under --exact, the picked Vulkan card(s) become the only ones llama.cpp sees.
    GGML_VK_VISIBLE_DEVICES takes Vulkan's RAW device order (vkEnumeratePhysicalDevices), while the VulkanN of --list-devices skips CPU / software devices
    (lavapipe) and merges a GPU seen through two drivers (critic of 0194c389, ggml-vulkan.cpp env path vs default path). The raw order is read by listing the
    devices with GGML_VK_VISIBLE_DEVICES=0..M (M grows until llama.cpp refuses the index), and each picked card is matched by name AND total MiB to exactly one
    raw device. Returns (value, --device value, None) or (None, None, why) or None when nothing applies (hand-over off, --exact, your own variable, no Vulkan pick)."""
    env = os.environ if environ is None else environ
    if not ag or exact or not (force or _handover_on(env.get("GGML_SCHED_HANDOVER"))) or (env.get("GGML_VK_VISIBLE_DEVICES") or "").strip():
        return None       # force: the launcher's own hand-over default (phase A, a probe only: nothing is set here; handover_stage applies it once the final command is known)
    ids = [x.strip() for x in ag[0].split(",")]
    if not all(re.fullmatch(r"Vulkan\d+", x) for x in ids):
        return None
    listed = {d[0]: (d[1].strip(), int(d[2])) for d in re.findall(VK_DEV_RE, listing or "", re.M)}
    if not all(x in listed for x in ids):
        return None, None, "the picked card is not in the device listing"
    # low B (critic round 2): the raw order is probed once per launch (memoized 60 s like the device listing, keyed by server and listing). The probe
    # ends with one refused index: that is how the end of the raw list is found, since a device after the listed ones (a second driver's copy of the
    # same GPU) would otherwise be missed and the pin could pick the wrong copy.
    # T1 (round 5): a stored order from an earlier launch (disk, 7 days) is only used after one listing with its stored pick lists exactly the picked cards (vk_raw_hit_ok), else it is probed in full.
    # Codex critic 12-15 (24d0b2bf) fix 1: the memo lives on the machine object (one launch, not the process: a changed raw order behind an identical filtered listing is
    # re-probed by the next launch) and only a VERIFIED-COMPLETE enumeration is kept: the refused index must be refused again on a second probe, so a transient failure,
    # an exception or the max_raw limit never caches a partial list that could hide a duplicate device.
    memo = getattr(machine, "_vk_raw_cache", None)
    if memo is None:
        memo = {}
        try:
            machine._vk_raw_cache = memo
        except Exception:
            pass
    key = (ls, tuple(sorted(listed.items())))
    raw = memo.get(key)
    if raw is None:
        raw = vk_raw_disk_get(ls, listed)          # L5 / F12 (critic-opus-25): a verified order of an earlier launch (same server file, same listing), at most VK_RAW_MAX_AGE_S old
        if raw and not vk_raw_hit_ok(ls, ids, listed, raw, machine):
            raw = None                             # T1: the stored order does not list the picked cards any more (a driver or device change): probed in full below
        if raw:
            memo[key] = raw
    if raw is None:
        t_probe = time.monotonic()
        verified = False
        for m in range(len(listed) - 1, max_raw):
            ids_m = {"GGML_VK_VISIBLE_DEVICES": ",".join(str(i) for i in range(m + 1))}
            devs = None
            for _try in (1, 2):        # a refusal is the end of the list only when it repeats: one transient failure is not
                try:
                    rc, text = machine.list_devices_env(ls, ids_m)
                except Exception as e:
                    say(f"moe-cache: Vulkan raw device order probe ended by an error after {time.monotonic() - t_probe:.1f} s ({type(e).__name__}: {e})", err=True)      # T4
                    return None, None, f"the device listing failed ({type(e).__name__}: {e})"
                found = re.findall(VK_DEV_RE, text or "", re.M)
                if rc == 0 and len(found) == m + 1:
                    devs = found
                    break
            if devs is None:
                verified = bool(raw)
                break
            raw = [(d[1].strip(), int(d[2])) for d in devs]
        if raw and verified:
            memo[key] = raw
            vk_raw_disk_put(ls, listed, raw)
        say(f"moe-cache: Vulkan raw device order probed in {time.monotonic() - t_probe:.1f} s" + (" (stored for the next starts)" if raw and verified else " (not verified complete: not stored)"), err=True)
    if not raw:
        return None, None, "llama-server could not list the Vulkan devices by their raw index"
    pick = []
    for x in ids:
        hits = [i for i, d in enumerate(raw) if d == listed[x]]
        if len(hits) != 1:
            return None, None, (f"{listed[x][0]} ({listed[x][1]} MiB) matches {len(hits)} of the {len(raw)} raw Vulkan devices"
                                + (" (one GPU through two drivers?)" if hits else ""))
        pick.append(hits[0])
    return ",".join(str(i) for i in pick), ",".join(f"Vulkan{i}" for i in range(len(pick))), None

# LAUNCHER-1675 (n1224engpick, PC 12-24): the largest plugin / plain llama.cpp ratio of CPU expert layers measured as a plugin win where the model nearly fits the GPU
# (7 vs 4, Qwen3.6-35B-A3B UD-IQ3_XXS 64k: decode 98.9 vs 44.6 tok/s, prompt 2146 vs 1033). A plan with more CPU layers than that is not measured, so the old rule keeps plain llama-server.
ENGPICK_MAX_RATIO = 7 / 4


def nearly_fits_engine(ncmoe, ncmoe_p, a):
    """LAUNCHER-1675: which engine a model that nearly fits the GPU gets. ncmoe: plain llama.cpp's CPU expert layers; ncmoe_p: the plugin's own plan's.
    -> "fits" (the plugin keeps no more than PLUGIN_EXECUTOR_BEST_GAIN x: the usual plugin rule), "floor" (the never-slower floor holds the plugin at llama.cpp's placement),
    "plugin-own" (the floor could not hold it: the plugin's own plan runs, up to ENGPICK_MAX_RATIO, measured), "stock" (the old rule: --no-floor, --exact, no floor
    check, or a plugin plan beyond the measured ratio)."""
    if ncmoe <= 0 or ncmoe_p <= ncmoe * PLUGIN_EXECUTOR_BEST_GAIN:
        return "fits"
    if getattr(a, "no_floor", False) or getattr(a, "exact", False) or not getattr(a, "floor_active", False):
        return "stock"
    if not getattr(a, "floor_old_nearly", False):
        return "floor"
    counts = getattr(a, "floor_counts", None)        # the floor's own figures: the stock twin's and our first plan's (this check's quick estimate can differ from both)
    if not counts or counts[0] is None or counts[1] is None or counts[0] <= 0:
        return "stock"                                # no twin to compare with: not measured, the old rule
    return "plugin-own" if counts[1] <= counts[0] * ENGPICK_MAX_RATIO + 1e-9 else "stock"


def plugin_for_partial_offload(a, ls, model, ctx, machine, gpu=None, mm_bytes=0, extra=None):
    """v0.3.8, laptop evidence (RTX 4060 8 GB, Qwen3.6-35B-A3B IQ3_XXS, 30 expert layers on the CPU, 32k chat, A B B A): a model that fits in RAM but not in VRAM decodes
    faster through the plugin's executor than through stock llama-server: +10 to +29 % in all six paired band comparisons (mean +15 %; 8k probe +26 %), prompt speed about 10 %
    lower (-22 % in the short-answer chat); NOT reproduced on the release code (audit 2026-11-12: decode -4 %, prompt -19 %): the user-facing text no longer claims the gain (LAUNCHER-1129). Returns the line to say when the plugin should run although the model fits in RAM, else None. --stock turns it off.
    Stock is kept when: --stock, --cpu-only, MOE_CACHE_STOCK_WHEN_FITS=1, no plugin build that loads here (a missing MOE_CACHE_LIB counts), a dense or unreadable model,
    or every expert fits the GPU (n_cpu_moe 0).
    NO-GPU MACHINES (owner decision 2026-11-08): deliberately NOT excluded. With no GPU (or --vram 0) the planner puts every expert layer on the CPU, so n_cpu_moe > 0 and
    the plugin runs; only an explicit --cpu-only / --stock / MOE_CACHE_STOCK_WHEN_FITS=1 gives stock. The laptop evidence above has a GPU; the no-GPU case rides on the same
    default until a measurement says otherwise. Do not add a GPU requirement here without a new owner decision (tests/planner_test.py pins this)."""
    if a.stock or a.cpu_only or os.environ.get("MOE_CACHE_STOCK_WHEN_FITS") == "1":
        return None
    try:
        # the same library plugin_lib_stage will pick: MOE_CACHE_LIB first (a missing file there means stock, not "ask for the plugin"), else the build that matches the server
        want = machine.ls_api(ls)
        lib = os.environ.get("MOE_CACHE_LIB") or machine.pick_lib(ls)
        have = machine.lib_api(lib)
        if want and have and want != have:
            lib = machine.pick_lib(ls)                    # plugin_lib_stage lets the matching build replace an env value built for another API
            have = machine.lib_api(lib)
        if not machine.lib_exists(lib) or (want and have and want != have):
            return None                                   # no matching plugin build here: stock stays (this only ever adds the plugin when it can load)
        ram_gib = float(f"{(avail_reserve_gib(a, machine, model=model) or (machine.mem_for_server(a.ram) / 2**30,))[0]:.3f}") if (a.ram or machine.mem_cap()) else None
        planner_path()
        from gguf_plan import tune
        # the same GPU room and reserve as the plan itself (gpu_room_inputs: the room figure on Windows AMD / Intel, the desk reserve for the desktop, --gpu-margin, --leave-room): the
        # engine is chosen after the GPU facts are known and with the memory the plan will really have (follow-ups 5 and 9)
        inp = gpu_room_inputs(a, machine, gpu, mm_bytes)
        lay_n = machine.planner_answer(model, ctx, ram_gib, float(a.vram) if a.vram else None)["layers"]       # raises for a dense model: stock stays
        # LAUNCHER-1676 (q4kv pair, PC 12-24): your own -ctk / -ctv size this check as they size the plan; with f16 here it said "stock keeps 4" while the plan ran 0 at q4_0
        kvp = kv_plan_type(extra or [], False)
        t = tune(model, ctx, free=inp["free"], kv_q8=kvp, want_cache=False, plugin=False, fit_params=plan_fit_params(ls), **inp["kw"],
                 measured=measured_loads(a, ls, model, ctx, kvp, machine, False, False, None, inp["kw"]["free_source"], fa=fa_key(extra or [], "on"), fit_probe=False))      # as stock runs it: does every expert fit the GPU?
        ncmoe = min(int(t["n_cpu_moe"]), int(lay_n))
        if ncmoe > 0:
            # LAUNCHER-1236: the plugin keeps room free for its long-prompt GPU block, which moves expert layers to the CPU. Same inputs, plugin on, f16 KV, usual micro-batch:
            # LAUNCHER-1303 critic (pick-3): the same block-room cut the plan will use: none under --exact, MOE_CACHE_GPU_CHUNKS=0 or a plugin build without the block cap
            # (this check runs before block_cap_lib_stage, so it reads the library itself)
            has_cap = getattr(machine, "lib_has_block_cap", None)
            cut = block_cut_on(a) and (has_cap(lib) if has_cap else True)
            # LAUNCHER-1382: no llama_build here on purpose: which ENGINE runs stays decided as before (the shape's smaller buffer is not measured as an engine choice); the plan may then
            # place more layers on the GPU than this check assumed
            tp = tune(model, ctx, free=inp["free"], kv_q8=kvp, want_cache=False, plugin=True, fit_params=plan_fit_params(ls), cut_block=cut, **inp["kw"],
                      measured=measured_loads(a, ls, model, ctx, kvp, machine, True, False, None, inp["kw"]["free_source"], fa=fa_key(extra or [], "on"), fit_probe=False))
            ncmoe_p = min(int(tp["n_cpu_moe"]), int(lay_n))
    except Exception as e:
        say(f"moe-cache: not using the expert executor: the stock check failed ({type(e).__name__}: {e})", err=True)      # "stock stays" was silent — a tuner bug looked like a normal dense-model answer
        return None                                       # dense, unreadable or no planner answer: stock stays
    if ncmoe <= 0:
        return None                                       # every expert fits the GPU: nothing for the executor to do
    if nearly_fits_engine(ncmoe, ncmoe_p, a) == "floor":
        # critic d76e9601 B2: only when the floor really checks this plan (a.floor_active, set by _floor_plan); when its re-plan cannot reach llama.cpp's placement,
        # _floor_plan plans again with a.floor_old_nearly and the old rule below (plain llama-server) runs it
        a.floor_waived_nearly = (ncmoe_p, ncmoe)
        # LAUNCHER-1646 (owner 2026-12-23: "we never end up being like, oh, it'll default to llama.cpp"): the plugin is not given up for plain llama-server here any more. The
        # never-slower floor (_floor_plan) holds the plan to llama.cpp's own placement, so the plugin keeps the GPU layers stock keeps and its long-prompt block takes only the
        # room left. Plugin at stock's placement, PC RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS 64k 6-turn, A B B A, n=1 per arm (item 331, 2026-11-21, forecast): prompt +1.7 %,
        # decode +3.5 % over plain llama-server on the same plan. Built, not measured as this default.
        if _floor_keeps_block_on() and cut and os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip() != "0":
            # LAUNCHER-1728 fix 1: the floor now lets the plugin keep the CPU layers its long-prompt block's room costs (n1224engpick above measured that plan 2x faster than plain
            # llama-server in this nearly-fits case); the floor line says which placement the plan reached
            return (f"moe-cache: the model nearly fits the GPU: by a first check the plugin's own plan would keep {ncmoe_p} expert layers on the CPU against plain llama.cpp's {ncmoe} (room for its long-prompt block); "
                    "the plugin runs, held by the never-slower floor to llama.cpp's placement plus at most the layers its long-prompt block's room costs (the floor line says which it reached; "
                    "one PC run each, forecast: at llama.cpp's placement decode +3.5 %, prompt +1.7 %; with the block's room 2x plain llama-server's prompt and decode on Qwen3.6-35B-A3B UD-IQ3_XXS at 64k, a kit from before the floor, our PC; no run of this build yet). "
                    "--stock runs plain llama-server; MOE_CACHE_FLOOR_KEEPS_BLOCK=0 holds it to llama.cpp's placement; --no-floor gives the old rule (plain llama-server here)")
        return (f"moe-cache: the model nearly fits the GPU: by a first check the plugin's own plan would keep {ncmoe_p} expert layers on the CPU against plain llama.cpp's {ncmoe} (room for its long-prompt block); "
                "the plugin runs with llama.cpp's placement instead (see the floor line), so it keeps every GPU layer plain llama.cpp keeps (one PC run with the same placement: decode +3.5 %, "
                "prompt +1.7 %, a forecast). --stock runs plain llama-server; --no-floor gives the old rule (plain llama-server here)")
    if nearly_fits_engine(ncmoe, ncmoe_p, a) == "plugin-own":
        # LAUNCHER-1675: the floor could not hold llama.cpp's placement for the plugin; the old rule below gave the model to plain llama-server, which judged decode only
        # (more CPU layers vs the executor) and ignored the plugin's -ub and long-prompt GPU block. Measured on the PC the plugin's own plan won by 2x (n1224engpick, PC RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS 64k 6-turn, drafting off, A B B A, 2026-12-24: plugin 7 CPU layers vs plain llama-server 4, decode 98.9 vs 44.6 tok/s, prompt 2146 vs 1033 tok/s (means of 2 runs per arm); one model, forecast for others)
        return (f"moe-cache: the model nearly fits the GPU: the plugin's own plan keeps {a.floor_counts[1]} expert layers on the CPU against plain llama.cpp's {a.floor_counts[0]} "
                "(room for its long-prompt block), and it runs: with its expert executor and long-prompt block it was faster there on our PC "
                "(n1224engpick, PC RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS 64k 6-turn, drafting off, A B B A, 2026-12-24: plugin 7 CPU layers vs plain llama-server 4, decode 98.9 vs 44.6 tok/s, prompt 2146 vs 1033 tok/s (means of 2 runs per arm); one model, forecast for others). --stock runs plain llama-server; --no-floor gives the old rule")
    if ncmoe_p > ncmoe * PLUGIN_EXECUTOR_BEST_GAIN:
        # LAUNCHER-1675: --no-floor, --exact, and a plugin plan beyond the measured ratio (ENGPICK_MAX_RATIO) still reach this old rule
        # LAUNCHER-1236 (PC, RX 9070 XT 16 GB, 35B-A3B IQ3_XXS, 64k 6-turn, b12207, n=1 = forecast): stock --n-cpu-moe 3 / -ub 2048 / f16 decoded 98.2 and read prompts at 2603 tok/s;
        # the plugin plan (6 layers on the CPU, then the long-prompt mode) 92.5 / 1859. The executor would have to run the CPU layers ncmoe_p / ncmoe times faster than stock to
        # break even on decode; the best it was ever measured is +29 % (v0.3.8 laptop band, not reproduced on the release code), so a plan that moves more layers than that runs stock
        say(f"moe-cache: the model nearly fits the GPU: stock llama-server keeps {ncmoe} expert layers on the CPU, the plugin would keep {ncmoe_p} (room for its long-prompt block), "
            f"more than its expert executor can make up (a launcher threshold, not a speed claim): plain llama-server runs it (--always-plugin keeps the plugin)"
            + (f"; the plugin's own plan won on our PC only up to {ENGPICK_MAX_RATIO:g}x the CPU layers (7 vs 4), this one is "
               + (f"{a.floor_counts[1]} vs {a.floor_counts[0]}" if getattr(a, "floor_counts", None) and None not in a.floor_counts else "not compared with llama.cpp's plan") + ": not measured"
               if getattr(a, "floor_old_nearly", False) else ""))
        return None
    return ("moe-cache: the model fits in memory but some layers keep their experts on the CPU: the plugin's expert executor runs those layers (on our test laptop with one model it was faster "
            "than stock llama-server, but a later re-run on the release code did not reproduce that, so on your machine it can be slower). --stock runs plain llama-server instead (MOE_CACHE_STOCK_WHEN_FITS=1 does the same)")


def plugin_lib_choice(ls, machine):
    """The plugin library for this llama-server, for the launch and for `check` alike: (library, replaced). MOE_CACHE_LIB, else the build the launcher picks;
    a MOE_CACHE_LIB built for another ggml backend API than the server uses gives way to the matching build (audit A4-01: moe-cache.bat sets it to the first
    DLL it finds, which an older llama-server refuses to load), and then replaced = (the MOE_CACHE_LIB value, its API, the server's API), else None."""
    lib = os.environ.get("MOE_CACHE_LIB")
    if not lib:
        return machine.pick_lib(ls), None
    want, have = machine.ls_api(ls), machine.lib_api(lib)
    if want and have and want != have:
        alt = machine.pick_lib(ls)
        if alt != lib and machine.lib_exists(alt) and machine.lib_api(alt) == want:
            return alt, (lib, have, want)
    return lib, None


def api_fallback(ls, machine, argv=()):
    """LAUNCHER-1224, for the launch and for `check` alike: None when no ggml backend API mismatch stops the plugin on this llama-server, else
    (the server's API, the build's API, the build, matching_pair or None, switch): switch = the launch moves to the pair's llama-server."""
    m = plugin_api_mismatch(ls, machine)
    if not m:
        return None
    # first choice: another installed llama-server that a plugin build here fits (the kit's own bundled / patched one first); plain llama.cpp without the cache is the last resort
    pair = matching_pair(ls, machine)
    return m + (pair, bool(pair) and not ls_chosen_by_user(ls, argv))


def plugin_api_mismatch(ls, machine):
    """LAUNCHER-1224: (llama-server's ggml backend API, the plugin build's API, the build) when the build plugin_lib_stage would use is for another API and no build for the
    server's API is found, else None (also when either API cannot be read: nothing is assumed)."""
    lib = plugin_lib_choice(ls, machine)[0]
    want, have = machine.ls_api(ls), machine.lib_api(lib)
    if not (want and have and want != have):
        return None
    return want, have, lib


def matching_pair(ls, machine):
    """LAUNCHER-1224 follow-up (owner: "why not our patched llama.cpp?"): (llama-server, plugin build) of another installed server whose ggml API a plugin build here matches,
    the kit's own first; None when there is none. MOE_CACHE_LIB counts when its API fits that server."""
    env_lib = os.environ.get("MOE_CACHE_LIB")
    for c in machine.llama_candidates():
        if os.path.abspath(c) == os.path.abspath(ls):
            continue
        want = machine.ls_api(c)
        if not want:
            continue
        for lib in ([env_lib] if env_lib else []) + [machine.pick_lib(c)]:
            if lib and machine.lib_exists(lib) and machine.lib_api(lib) == want:
                return c, lib
    return None


def ls_chosen_by_user(ls, argv=()):
    """True when this llama-server was named by the user (--llama-server, LLAMA_SERVER, the control page's saved path), not found by the launcher's own search.
    A --llama-server on the launcher's command line always counts, even when it is the same path the search finds (critic of 59abd70)."""
    if any(x == "--llama-server" or str(x).startswith("--llama-server=") for x in argv or ()):
        return True
    try:
        found = default_llama_server()
        src = str(_LS.get("source") or "")
    except Exception:
        return True
    return os.path.abspath(ls) != os.path.abspath(found) or src.startswith(("LLAMA_SERVER", "the control page"))


def api_mismatch_stage(a, ls, machine, argv=()):
    """LAUNCHER-1224, before the plugin build stage: the plugin refuses to load into a llama-server of another ggml backend API, and the plan used to stay plugin-shaped
    (expert layers on the CPU for the cache, plugin settings) while plain llama.cpp ran it. Now the plan is made for stock llama-server, with one line that says why and how to
    get the matching build; when the user asked for something only the plugin does (--fast, --hybrid, --always-plugin) the start stops with that advice instead.
    Returns True when the plan must take the stock path (a.api_stock holds the line stock_env_stage prints)."""
    fb = api_fallback(ls, machine, argv)
    if not fb:
        return False
    want, have, lib, pair, switch = fb
    if switch:
        say(f"moe-cache: {ls} needs plugin build api{want}, which is not here; using {pair[0]} (needs build api{machine.ls_api(pair[0])}) with {pair[1]} instead, so the expert "
            f"cache runs (--llama-server PATH chooses another)", err=True)
        a.llama_server = pair[0]
        return False
    hint = (f" (or use {pair[0]}, which the plugin build {pair[1]} fits: --llama-server {pair[0]})" if pair else "")
    if a.fast or a.hybrid or a.always_plugin:
        opt = "--hybrid" if a.hybrid else "--always-plugin" if a.always_plugin else "--fast"
        raise SystemExit(f"moe-cache: {lib} is plugin build api{have} but {ls} needs build api{want}: the plugin cannot load, and {opt} needs it. " + api_advice(want) + hint)
    a.api_stock = (f"moe-cache: WARNING: the plugin build {lib} is api{have} but {ls} needs build api{want}: the plugin cannot load, so this plan is made for "
                   "stock llama-server (no expert cache). To use the plugin: " + api_advice(want) + hint)
    return True


def plugin_lib_stage(ls, dry, stock, win, machine):
    """ENGINE-029, stage "plugin build": which plugin library goes with this llama-server (MOE_CACHE_LIB gives way to the matching build when its backend API differs), and the refusals: llama-server missing, plugin not built, API mismatch. Returns the library path."""
    lib, replaced = plugin_lib_choice(ls, machine)
    if replaced:
        say(f"moe-cache: MOE_CACHE_LIB {replaced[0]} is plugin build api{replaced[1]}, {ls} needs build api{replaced[2]}: using {lib} instead", err=True)
    if not dry and not (os.path.isfile(ls) or shutil.which(ls)):
        # before the plugin check: without llama-server the build that fits is unknown, and "plugin not built: run ./build.sh" sent kit and
        # tarball users the wrong way (audit 2026-10-29 K2)
        raise SystemExit(f"moe-cache: llama-server not found: {ls}. Pass --llama-server PATH or set LLAMA_SERVER"
                         + (r' (once for good: setx LLAMA_SERVER "D:\path\to\llama-server.exe", then a new window; or unpack llama.cpp to C:\llama; the control page asks for the path and remembers it)' if win else " (Linux: the -ggml0.26 download has llama.cpp inside, or run ./install.sh; with your own llama.cpp the file is build/bin/llama-server)")
                         + f". Looked: {machine.ls_looked()}. The official release: {RELEASES_URL}. (moe_cache.py check tells what is missing)")
    if (line := machine.ls_found_line(ls)):
        say(line)
    if not stock:     # a model that fits runs stock llama-server: no plugin build needed (Bolt on the PC failed here overnight 2026-10-29, T5)
        want, have = machine.ls_api(ls), machine.lib_api(lib)
        if want and have and want != have:
            say(f"moe-cache: WARNING: {lib} is plugin build api{have} but {ls} needs build api{want}: the plugin will refuse to load; "
                + api_advice(want), err=True)
        if not machine.lib_exists(lib):
            if os.environ.get("MOE_CACHE_LIB"):
                raise SystemExit(f"MOE_CACHE_LIB points to a file that does not exist: {lib}")
            raise SystemExit(f"plugin not built: run ./build.sh first (looked for {lib})")
        say(plugin_file_line(ls, lib, want, have))
    return lib


def plugin_file_line(ls, lib, want, have):
    """LAUNCHER-1462: one start line naming the plugin file that is hooked, its build tag (api2 / api3 / api4, the number in the kit's file names) and the build
    tag this llama-server needs (a reporter's logs could not tell which build ran). Build tags, not upstream's backend API number: the api4 build runs on
    backend API 3, and the plugin's own start line prints both.
    An unreadable side is said, with what follows from it: the launcher could not check the match."""
    src = "set by MOE_CACHE_LIB" if os.environ.get("MOE_CACHE_LIB") == lib else "picked by the launcher"
    line = f"moe-cache: plugin file: {lib} ({src}; build api{have or ' not readable'}); {ls} needs build api{want or ' not readable'}"
    if not want or not have:
        line += (": the launcher could not check that the two match (the plugin checks the ggml it is loaded into and prints its own line; "
                 "MOE_CACHE_LIB picks another build)")
    return line


def profile_stage(a, model, pname, dry):
    """ENGINE-029, stage "usage profile": the path of the profile this model learns into (idea I18: with none yet, the shipped one for the model family is copied there, a learned profile made the first request 2.1-2.4x faster, RESULTS 16). Returns the path."""
    profile = model_profile(model, pname, dry=dry)
    if not os.path.isfile(profile) and not a.no_starter and not dry:
        # idea I18: no profile yet: start from the shipped one for this model family (a learned profile made the first request 2.1-2.4x faster, RESULTS 16)
        try:
            planner_path()
            from gguf_plan import model_key
            key = model_key(model)
            starter = os.path.join(HERE, "profiles", key + ".usage") if key else None
            agent_starter = os.path.join(HERE, "profiles", key + ".agent.usage") if key else None
            if getattr(a, "agent", False) and agent_starter and os.path.isfile(agent_starter):
                starter, which = agent_starter, "the shipped agent one"       # merged per-agent sessions (CACHE-146)
            else:
                which = "the shipped one"
            if starter and os.path.isfile(starter):
                os.makedirs(CACHE_DIR, exist_ok=True)
                shutil.copyfile(starter, profile)
                say(f"moe-cache: no usage profile yet: starting from {which} for {key} (it learns from your prompts from now on)")
        except Exception as e:
            say(f"moe-cache: could not use a starter profile ({e})", err=True)
    return profile


RAM_KEEP_MIN, RAM_KEEP_FRAC = 4 * 2**30, 0.125      # RAM kept free for the OS and the user's programs: max(4 GiB, 12.5 %), the same line as the whole-server cap (mem_cap)
RAM_STREAM_GIB = 2.0         # extra RAM kept free when the model file is bigger than the cache can hold, so every request streams it through memory-mapped pages. ASSUMED, not measured: the
#                              PC re-run with apps open (chain 2026-11-17) is what shows whether it is enough; MOE_CACHE_STREAM_GIB changes it


def ram_keep_bytes(total):
    """Bytes kept free for the OS and the user's programs on a machine with `total` bytes of RAM."""
    return max(RAM_KEEP_MIN, total * RAM_KEEP_FRAC)


def ram_cap_decision(avail, total, *, windows, ram_flag=None, env_ram=None, stock=False, cgroup_limit=None, model_bytes=None, stream_gib=RAM_STREAM_GIB):
    """The one decision of how much RAM the plugin may plan with, from the RAM available at start (bytes). Returns None when it does not apply (stock, the user's --ram or
    MOE_CACHE_RAM_GIB, a cgroup limit on Linux (the plugin reads that itself), no figure) or a dict: gib (what MOE_CACHE_RAM_GIB gets), avail, keep, stream (GiB kept for
    the streamed file, 0 when the model fits), source (where `avail` came from), why (one line for the plan). Windows: GlobalMemoryStatusEx ullAvailPhys; Linux: MemAvailable
    (page cache and other reclaimable memory count as available there). Pure: no probes, no environment."""
    if stock or ram_flag or env_ram or not avail or not total or (not windows and cgroup_limit):
        return None
    keep = ram_keep_bytes(total)
    stream = 0.0
    if model_bytes and model_bytes > avail - keep:           # the file does not fit next to the reserve: reads go through mapped pages that stay in the working set
        stream = float(stream_gib)
    gib = max((avail - keep) / 2**30 - stream, 4.0)
    if gib * 2**30 >= avail:
        return None
    source = "Windows GlobalMemoryStatusEx" if windows else "Linux MemAvailable"
    why = (f"{avail / 2**30:.1f} GiB available now ({source}), {keep / 2**30:.1f} GiB kept free for your programs (max(4 GiB, 12.5 % of the RAM))"
           + (f" and {stream:.1f} GiB for the model file read through memory-mapped pages (the file is bigger than the cache; assumed, not measured)" if stream else ""))
    return {"gib": gib, "avail": avail, "keep": keep, "stream": stream, "source": source, "why": why}


def live_keep_decision(total, *, stock=False, exact=False, env_keep=None, off=None, windows=False):
    """RAM-LIVE: GiB of the system's available RAM the plugin keeps free WHILE it runs (it gives experts back under it and takes them back slowly above it); None when it is
    off: stock (no plugin), --exact (as before), the user's own MOE_CACHE_AVAIL_KEEP_GIB (it passes through untouched), MOE_CACHE_LIVE_FOLLOW=0, no RAM figure.
    0.3.9 (owner 2026-11-24, RELEASE-1287): on Windows it is OFF by default (as in v0.3.8) and only MOE_CACHE_LIVE_FOLLOW=1 (or on / yes) turns it on; Linux is unchanged. Pure."""
    if stock or exact or env_keep or not total or off in ("0", "off", "no"):
        return None
    if windows and off not in ("1", "on", "yes"):
        return None
    return ram_keep_bytes(total) / 2**30


WEIGHTS_PLUGIN_MIN_GIB = 4.0       # LAUNCHER-1165: the RAM the plugin's expert cache takes at the least (ram_cap_decision never plans it under 4 GiB)
WEIGHTS_CTX_STEPS = (32768, 16384, 8192)     # the shorter contexts weights_ram_check may name (it never applies one: "never a shorter context", R19 + the user's --ctx wins)


def ot_cpu_managed_text(cmd, model, own=False):
    """ENGINE-1639 (rule 8): what the plugin manages when the placement is an -ot rule and --n-cpu-moe is 0: the expert tensors the rules place on the CPU and their size,
    counted PER TENSOR NAME the way llama.cpp's loader matches the rules (planner/gguf_plan.py cpu_override_bytes, the same helper the RAM-for-weights figure uses), so a rule
    that names only some tensor types (ffn_down_exps) is not counted as whole layers. When the rules or the file cannot be read, the text says that instead of a figure."""
    src = "the launcher's own -ot rule" if own else "your -ot rule"      # critic N1: the line is also printed for the launcher's own rule (LAUNCHER-1312), so it says whose rule it is
    r = None
    try:
        planner_path()
        from gguf_plan import cpu_override_bytes
        r = cpu_override_bytes(model, cmd, only_experts=True)
    except Exception:
        r = None
    if not r:
        return f"the experts placed on the CPU side by -ot are managed by the cache ({src}; the rule or the file could not be read, so no size is given)"
    if not r["tensors"]:
        return f"the experts placed on the CPU side by -ot are managed by the cache: {src} places none of this model's expert tensors there"
    layers = sorted(r["by_layer"])
    return f"the experts placed on the CPU side by -ot are managed by the cache ({src}: {len(r['tensors'])} expert tensor(s) of {len(layers)} layer(s), {r['bytes'] / 2**30:.2f} GiB)"


def weights_ram_check(need, avail, total, *, ctx, ctx_user=False, stock_path=True, cpu_expert_bytes=0.0, kv_at=None, table_bytes=0.0):
    """LAUNCHER-1165: will the model's weights that stay in RAM (need, bytes: the plan's CPU-side part) fit beside the programs already open? avail = the RAM available at
    start (Windows ullAvailPhys, Linux MemAvailable), total = physical RAM; the room is avail minus what the machine keeps free (ram_keep_bytes: max(4 GiB, 12.5 %)).
    Returns None when it fits (or a figure is missing), else a dict: need, room, avail, lines (plain text for the plan and the control page's log), ctx_hint (a shorter
    context that would fit by the estimate, or None). A shorter context only helps on the stock path with a GPU: the KV memory it frees takes expert layers off the CPU
    (kv_at(c) = KV bytes at c tokens; the freed bytes are counted 1:1 against the CPU-side experts: an estimate, the tuner places whole layers). Nothing is applied here:
    the launcher never shortens a context by itself, and --load-mode none would make the same bytes private memory, so it is not offered. table_bytes: tables read from
    the file as needed (Flash-Next's n-gram table, 28.8 GB in the 75.8 GB IQ3_XXS): NOT counted in need (how much of it stays in RAM is not measured; counting all of it warned on
    every 32 and 64 GB PC, self-critic), only named in a note when it is bigger than what is left. Pure: no probes."""
    if not need or not avail or not total:
        return None
    keep = ram_keep_bytes(total)
    room = max(avail - keep, 0.0)
    g = lambda b: f"{b / 1e9:.1f}"
    table_note = (f"moe-cache: note: this model also reads a {g(table_bytes)} GB table from the file as it runs; the pages it reads stay in RAM while there is room and can take "
                  f"what is left beside your apps (how much is not measured, so it is not in the launcher's RAM estimate)") if table_bytes and table_bytes > max(room - need, 0.0) else None
    if need <= room:
        return {"need": need, "room": room, "avail": avail, "keep": keep, "lines": [table_note], "ctx_hint": None, "warn": False} if table_note else None
    hint = None
    if stock_path and kv_at and cpu_expert_bytes > 0 and not ctx_user:
        try:
            kv_now = kv_at(ctx)
            for c in WEIGHTS_CTX_STEPS:
                if c >= ctx:
                    continue
                kv_c = kv_at(c)
                if kv_now is None or kv_c is None:
                    break
                if need - min(max(kv_now - kv_c, 0.0), cpu_expert_bytes) <= room:
                    hint = c
                    break
        except Exception:
            hint = None
    lines = [f"moe-cache: warning: this model needs about {g(need)} GB of RAM beside your open apps; {g(room)} GB is free. Close apps or use a smaller context/model."]
    detail = (f"moe-cache: RAM for the weights: {g(need)} GB of the model stays in RAM with this plan "
              + ("(the experts not on the GPU and the input embedding; memory-mapped pages, counted as all read in over a conversation)" if stock_path else
                 f"(the least the plugin's RAM plan ever takes, {WEIGHTS_PLUGIN_MIN_GIB:.0f} GiB, plus {RAM_STREAM_GIB:.0f} GiB for a model file bigger than the room, read through "
                 "memory-mapped pages: both assumed, not measured)")
              + f"; {avail / 1e9:.1f} GB available now minus {keep / 1e9:.1f} GB kept free for your programs = {g(room)} GB (an estimate from the file, not measured)")
    lines.append(detail)
    if hint:
        lines.append(f"moe-cache: a context of {hint} instead of {ctx} would fit by this estimate (the freed GPU memory takes expert layers off the RAM): --ctx {hint}. "
                     "The launcher does not shorten the context by itself.")
    elif ctx_user and stock_path and cpu_expert_bytes > 0:
        lines.append(f"moe-cache: your --ctx {ctx} is kept; a shorter context leaves more of the model on the GPU and less in RAM")
    if table_note:
        lines.append(table_note)
    return {"need": need, "room": room, "avail": avail, "keep": keep, "lines": lines, "ctx_hint": hint, "warn": True}


def dense_weights_ram_warn(over_gib, machine, ctx, ctx_user=False):
    """TOOLS-1642 item 11: a dense model had no RAM check on the stock path (weights_ram_stage is for MoE models): the outside 8 GB laptop ran the 27B dense with 1.0 GiB available at the
    lowest and 4.3 GB free commit, and nothing was said. over_gib = the part of the model the planner leaves in RAM (kv_fit_entry's over_gib). Warns through weights_ram_check (the same
    figures and words as for a MoE plan: what stays in RAM against what is free beside the open apps); changes nothing in the command (a stock run's weights are file-backed pages,
    so there is no cap to set). Returns the check's dict or None."""
    try:
        if not over_gib or over_gib <= 0:
            return None
        avail = getattr(machine, "mem_available", lambda: machine.mem_for_server(None))()
        d = weights_ram_check(float(over_gib) * 2**30, avail, machine.mem_total(), ctx=int(ctx), ctx_user=ctx_user, stock_path=True)
    except Exception:
        return None
    if d:
        for line in d["lines"]:
            say(line, err=True)
    return d


def weights_ram_stage(a, model, ctx, cmd, machine, stock_path):
    """LAUNCHER-1165, plan stage: the weights_ram_check() figures from this plan and machine (Windows and Linux alike) and its lines said (to the terminal and the control
    page's log). Read-only: it changes nothing in the command. MoE models only (a dense model's RAM spill is load_mode_low_ram's job). The CPU-side part: stock path, the
    expert layers under --n-cpu-moe and the -ot expert overrides (gguf_plan.cpu_override_bytes, per tensor name; all of them and every other weight with -ngl 0) + token_embd when the model has its own output layer; plugin path, the plugin's RAM floor
    + the streamed-file term of ram_cap_decision (its own budget already follows the available RAM, LAUNCHER-1145). Tables read from the file (Flash-Next's n-gram table) are only
    named in a note. Linux inside a cgroup limit: the system's MemAvailable is used, not the limit (not handled). Returns the check's dict or None."""
    try:
        planner_path()
        from gguf_plan import model_layout, kv_bytes, cpu_override_bytes
        lay = model_layout(model)
        if not lay.get("n_layers") or not lay.get("expert_bytes_per_layer"):
            return None
        experts = float(sum((lay.get("expert_bytes_by_layer") or {}).values()) or lay["n_layers"] * lay["expert_bytes_per_layer"])
        ngl = arg_after(cmd, "-ngl", "--n-gpu-layers", "--gpu-layers")
        if str(ngl) == "0" or "--cpu-moe" in cmd or "-cmoe" in cmd:
            cpu_exp = experts
        else:
            ov = cpu_override_bytes(model, cmd)        # per tensor name, as llama.cpp places them (-ot and --n-cpu-moe in command order; ENGINE-1639 review finding 4)
            if ov is None:
                say("moe-cache: could not read this plan's -ot / --n-cpu-moe placement: the RAM the weights need is not estimated", err=True)
                return None
            cpu_exp = ov["bytes"]
        table = float(lay.get("table_bytes", 0) or 0)
        side = float(lay.get("cpu_only_bytes", 0) or 0)
        if str(ngl) == "0":
            side = float(lay.get("total_bytes", 0)) - experts - table
        avail = getattr(machine, "mem_available", lambda: machine.mem_for_server(None))()
        total = machine.mem_total()
        if stock_path:
            need = side + cpu_exp
        else:              # the plugin sizes its own RAM from the available RAM (LAUNCHER-1145): only its floor (cache + the rest of the server) and the streamed-file term can fail to fit
            room0 = (avail or 0) - ram_keep_bytes(total or 0)
            need = WEIGHTS_PLUGIN_MIN_GIB * 2**30 + (RAM_STREAM_GIB * 2**30 if float(lay.get("total_bytes", 0)) > room0 else 0.0)
        kvq = kv_plan_type(cmd, False)          # the exact KV type (q4_0 sized as q4_0, not as q8_0; DeepSeek e76491fe note 3)
        d = weights_ram_check(need, avail, total, ctx=int(ctx), ctx_user=bool(getattr(a, "ctx", None)) and not getattr(a, "ctx_from_pick", False), stock_path=stock_path, cpu_expert_bytes=cpu_exp,
                              kv_at=(lambda c: kv_bytes(model, c, kv_q8=kvq)) if str(ngl) != "0" else None, table_bytes=table)
    except Exception as e:
        say(f"moe-cache: could not estimate the RAM the weights need ({type(e).__name__}: {e})", err=True)
        return None
    if d:
        for line in d["lines"]:
            say(line, err=True)
    return d


def avail_reserve_gib(a, machine, stock=False, model=None):
    """GiB the plugin's cache may plan with: ram_cap_decision() with this machine's figures: (gib, avail, keep, decision) or None when it does not apply. Windows and Linux; --exact
    behaves as before (Windows keeps the reserve, Linux has none). Chain's Flash-Next probe 2026-11-13 and the 2026-11-17 daily-use run: without it the cache left 1.3 GB, then 0, available beside the open programs."""
    windows = bool(getattr(machine, "windows", False))      # (a test double without the field is not Windows)
    if not windows and getattr(a, "exact", False):
        return None
    try:
        avail, total = getattr(machine, "mem_available", lambda: machine.mem_for_server(None))(), machine.mem_total()
        limit = None if windows else getattr(machine, "cgroup_limit", lambda: None)()
    except Exception:
        return None
    size = None
    if model:
        try:
            size = sum(os.path.getsize(p) for p in model_parts(model))
        except OSError:
            size = None
    try:
        sg = float(os.environ.get("MOE_CACHE_STREAM_GIB", RAM_STREAM_GIB))
    except ValueError:
        sg = RAM_STREAM_GIB
    if getattr(a, "exact", False):
        size = None                       # --exact: exactly the figure of before the stream term
    d = ram_cap_decision(avail, total, windows=windows, ram_flag=a.ram, env_ram=env_ram_gib(), stock=stock, cgroup_limit=limit, model_bytes=size, stream_gib=sg)
    return (d["gib"], d["avail"], d["keep"], d) if d else None


LIMIT_FLOOR_GIB = 4.0       # LAUNCHER-1249: the whole-server limit is never under this (nor under the announced cache size)


def avail_limit_gb(decision, cap):
    """LAUNCHER-1249 (default ON, owner 2026-11-25): the whole-server memory limit (decimal GB) a ram_cap_decision() implies: available RAM at the start minus the reserve kept for the
    user's programs, never under max(4 GiB, the cache size the plan announced via MOE_CACHE_RAM_GIB = decision["gib"]). None when that limit is not below the plugin's own default cap
    `cap` (bytes, or None = no cap): then nothing is passed and the plugin keeps its cap. When it IS below, a start on a busy machine gets this lower limit (a change from before the
    release: the plugin used to cap at physical RAM minus 12.5 %). Pure."""
    if not decision:
        return None
    lim = decision["avail"] - decision["keep"]
    floor = max(LIMIT_FLOOR_GIB, float(decision.get("gib") or 0.0)) * 2**30
    lim = max(lim, floor)
    if cap and lim >= cap:
        return None
    return lim / 1e9


def live_follow_off_path(machine, stock=False):
    """LAUNCHER-1277: True when the plugin will NOT follow the system's RAM while running because it keeps its experts as file mappings: Linux's default path (MOE_CACHE_LINUX_VIEW
    not 0; the plugin's mclive::follows(file_view, is_windows) is the same rule). The plugin's own start-up line is the final word (a pack or a failed mapping uses private memory)."""
    return (not stock and not bool(getattr(machine, "windows", False)) and sys.platform.startswith("linux") and view_switch_on(os.environ.get("MOE_CACHE_LINUX_VIEW"))
            and not pack_wanted(os.environ.get("MOE_CACHE_PACK")))


def _prefetch_switch_on(v):
    """MOE_CACHE_PREFETCH_EXPERTS as the plugin reads it (src/mc_env.h flag_value, default on here): unset or blank = on; 0 / off / no / false = off; 1 / on / yes / true = on;
    a whole number is on when it is above 0 (so 00 and -1 are off); any other text = on."""
    s = (v or "").strip(C_SPACE).lower()
    if not s:
        return True
    if s in ("off", "false", "no"):
        return False
    if s in ("on", "true", "yes"):
        return True
    return int(s, 10) > 0 if re.fullmatch(r"[+-]?[0-9]+", s) else True      # strtoll over all of it: "0_0" is a word, not the number 0


VK_PIPELINE_CACHE_SUB = "vk-pipeline-cache"


def vk_pipeline_cache_dir(windows=None, env=None):
    """PATCH-1648 (engine-b2 12-23, critic_e97c669356db M1): the folder is the user's own. Linux: <CACHE_DIR>/vk-pipeline-cache (XDG_CACHE_HOME, the install's own cache, or
    ~/.cache). Windows: %LOCALAPPDATA%\\moe-cache\\vk-pipeline-cache (per user; patch 0110 uses the folder as given there), CACHE_DIR when LOCALAPPDATA is not set."""
    windows = (os.name == "nt") if windows is None else windows
    env = os.environ if env is None else env
    if windows and (env.get("LOCALAPPDATA") or "").strip():
        return os.path.join(env["LOCALAPPDATA"], "moe-cache", VK_PIPELINE_CACHE_SUB)
    return os.path.join(CACHE_DIR, VK_PIPELINE_CACHE_SUB)


def vk_pipeline_cache_private_dir(d, windows=None, make=True):
    """PATCH-1648 (main 12-23, 0110 review): the pipeline cache folder is the user's own and private. It is made here (mode 0700 on Linux, under the user's cache folder,
    never a shared temp folder; patch 0110 would otherwise make it with the umask). On Linux a folder that is a link, not a folder, not owned by this user, or open to group
    or others is not used (an existing one of ours is narrowed to 0700 first). On Windows the folder inherits the profile's access rules (per user). Then a test file is
    written and removed (critic f6b8e5f1 F2: a full disk or read-only folder is said at start, not only by llama.cpp's later warning). make=False (--dry-run,
    --plan-json; critic F5): nothing is made or written, only a folder that is already there is checked. None = ready, else why not."""
    windows = (os.name == "nt") if windows is None else windows
    try:
        if not os.path.lexists(d):
            if not make:
                return None
            os.makedirs(d, mode=0o700, exist_ok=True)
        if windows:
            if not os.path.isdir(d):
                return f"{d} is not a folder"
        else:
            st = os.lstat(d)
            import stat as _stat
            if not _stat.S_ISDIR(st.st_mode):
                return f"{d} is not a folder"
            if st.st_uid != os.getuid():
                return f"{d} belongs to another user"
            if st.st_mode & 0o077:
                if not make:
                    return None             # a real start narrows it to 0700
                os.chmod(d, 0o700)
                if os.lstat(d).st_mode & 0o077:
                    return f"{d} is open to other users and could not be made private"
        if make:
            fd, tmp = tempfile.mkstemp(prefix=".write-test-", dir=d)
            try:
                os.write(fd, b"x")
            finally:
                os.close(fd)
                os.remove(tmp)
        return None
    except OSError as e:
        return f"{d} cannot be used: {e.strerror or e}"


VK_CACHE_NAME_RE = re.compile(r"^ggml-vk-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{8})-([0-9a-f]{32})\.cache$")
VK_CACHE_OLD_DAYS = 30                      # a file for an older driver of the same card goes after this many days without a save (a value of ours)
VK_WRITE_TEST_OLD_S = 3600                  # a .write-test-* file of a start killed between write and remove (PATCH-1674 G2)


def vk_pipeline_cache_sweep(d, now=None):
    """PATCH-1670 (critic f6b8e5f1 F8): patch 0110 writes one file per card and driver, ggml-vk-<vendor>-<device>-<driver>-<uuid>.cache, about 5-7 MB each, and never
    removes the file of an older driver. Per card (vendor and device) the newest file stays; any other file of that card whose last save (mtime) is over 30 days old is
    removed. mtime is the last SAVE, not the last use: 0110 saves only after a graph that compiled new pipelines, so a file loaded at every
    start keeps an old mtime (critic 0210a4df F1). One driver per card is never affected (its file is the newest); a card used with two drivers (dual boot, two
    Vulkan ICDs) can lose the older driver's file about monthly, which costs one slow first request on that driver (a patch-side touch on load would fix it). Files of another card, newer files, files that are not 0110's and links are left alone.
    Also removes our own .write-test-* files over 1 h old (a start killed between write and remove, PATCH-1674 G2). Returns the names removed; never raises."""
    now = time.time() if now is None else now
    gone, cards = [], {}
    try:
        names = os.listdir(d)
    except OSError:
        return gone
    for n in names:
        p = os.path.join(d, n)
        try:
            st = os.lstat(p)
        except OSError:
            continue
        import stat as _stat
        if not _stat.S_ISREG(st.st_mode):
            continue
        if n.startswith(".write-test-"):
            if now - st.st_mtime > VK_WRITE_TEST_OLD_S:
                try:
                    os.remove(p)
                    gone.append(n)
                except OSError:
                    pass
            continue
        m = VK_CACHE_NAME_RE.match(n)
        if m:
            cards.setdefault((m.group(1), m.group(2)), []).append((st.st_mtime, n, p))
    for files in cards.values():
        files.sort(reverse=True)
        for mt, n, p in files[1:]:
            if now - mt > VK_CACHE_OLD_DAYS * 86400:
                try:
                    os.remove(p)
                    gone.append(n)
                except OSError:
                    pass
    return gone


def vk_pipeline_user_dir_note(d, windows=None):
    """PATCH-1648 (critic f6b8e5f1 F3): patch 0110 turns the cache off for a folder that is not the user's own or is writable by group or others (Linux, macOS). Say so at
    start for the user's own GGML_VK_PIPELINE_CACHE_DIR, so the reason is not only in the server log. '' = nothing to add."""
    windows = (os.name == "nt") if windows is None else windows
    if windows:
        return ""
    try:
        st = os.stat(d)
    except OSError:
        return ""                           # 0110 makes a missing folder itself (mode 0700)
    if st.st_uid != os.getuid():
        return f"; llama.cpp will not use it: {d} belongs to another user"
    if st.st_mode & 0o022:
        return f"; llama.cpp will not use it: {d} is writable by group or others (chmod 700 {d} to use it)"
    return ""


def vk_pipeline_cache_stage(a, ls, env, cmd=None, machine=None, dry=False):
    """PATCH-1648 (main 12-23, the owner-approved fix; DECODE-1385 patch 0110): the pinned llama.cpp compiles every Vulkan compute pipeline again on each start, inside the
    first request (laptop RTX 4060, Qwen3.6-35B-A3B UD-IQ3_XXS, plain llama-server, forecast: first request 401-437 tok/s prompt and 16-17 s TTFT without a cache vs 888-890 and
    7.9-8.0 s with a warm one; later requests the same). Patch 0110 keeps the driver's compiled pipelines in GGML_VK_PIPELINE_CACHE_DIR. Exact: the driver builds the same
    pipelines, only the compile time changes. Set only where the kit's note lists 0110 (an official or older build would ignore it, but the start line would then be untrue);
    your own GGML_VK_PIPELINE_CACHE_DIR wins (empty = off); --no-vk-pipeline-cache and --exact leave it off; a command with --device none (CPU-only) has no Vulkan device and
    gets no folder (critic f6b8e5f1 F1). Runs after the command stage, so the CPU-only choice is known. One start line in every case where 0110 is in the kit."""
    _pm = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
    if not (_pm and "0110" in _pm.group(1).split(",")):
        return None
    windows = bool(machine.windows) if machine is not None else None
    user = os.environ.get("GGML_VK_PIPELINE_CACHE_DIR")
    if user is not None:
        if user.strip():
            say(f"moe-cache: Vulkan pipeline cache: your GGML_VK_PIPELINE_CACHE_DIR={user!r} is kept (llama.cpp warns if it cannot use it; the file it loads is shown from -lv 4){vk_pipeline_user_dir_note(user, windows)}")
        else:
            say("moe-cache: Vulkan pipeline cache: off (your GGML_VK_PIPELINE_CACHE_DIR is empty)")
        return None
    dev = str(arg_after(cmd or [], "--device", "-dev") or "").strip().lower()
    if dev == "none":
        say("moe-cache: Vulkan pipeline cache: not used (--device none: no GPU device)")
        return None
    if getattr(a, "vk_devices", None) is False:
        say("moe-cache: Vulkan pipeline cache: not used (this llama-server lists no Vulkan device)")      # PATCH-1674 G4: a kit with 0110 but no Vulkan backend
        return None
    if getattr(a, "exact", False) or getattr(a, "no_vk_pipeline_cache", False):
        say("moe-cache: Vulkan pipeline cache: off (" + ("--exact" if getattr(a, "exact", False) else "--no-vk-pipeline-cache") + "): llama.cpp compiles its GPU pipelines again in the first request of each start")
        return None
    d = vk_pipeline_cache_dir(windows=windows)
    why = vk_pipeline_cache_private_dir(d, windows=windows, make=not dry)
    if why:
        say(f"moe-cache: Vulkan pipeline cache: off ({why}); llama.cpp compiles its GPU pipelines again in the first request of each start")
        return None
    if not dry:
        gone = [n for n in vk_pipeline_cache_sweep(d) if n.endswith(".cache")]        # a left .write-test-* file goes without a line
        if gone:
            say(f"moe-cache: Vulkan pipeline cache: removed {len(gone)} old file(s) ({', '.join(gone[:4])}{', ...' if len(gone) > 4 else ''}): "
                "a newer file for the same card exists (a driver update makes a new file), and llama.cpp had not saved to this one for 30 days")
    env.append(("GGML_VK_PIPELINE_CACHE_DIR", d))
    say(f"moe-cache: Vulkan pipeline cache: on (default): GPU pipelines compiled once are kept in {d} (GGML_VK_PIPELINE_CACHE_DIR"
        + ("; a dry run makes no folder" if dry else "") + "), so later starts answer the first request sooner "
        "(the first start after an install or a driver update still compiles them); --no-vk-pipeline-cache turns it off")
    return d


def memory_env_stage(a, ls, lib, model, profile, stock, gcache, machine):
    """ENGINE-029, stage "plugin environment": how the plugin is loaded (preload or backend path), the cache and memory settings of the plugin in environment form (RAM, cap, peers) and the memory cap the plan prints. --gpu-cache falls back to static layers when the plugin can only be loaded as a file. Returns (load settings, load method, gpu cache setting, environment, memory cap or None)."""
    load, method = ([], "none (stock)") if stock else plugin_load_env(ls, lib, a.load_method, model, stock, machine=machine, say_line=False)
    if gcache != "off" and not stock and method == "path":
        # the plugin can feed llama.cpp's GPU cache only when preloaded; loaded as a file it would let the GPU read experts that are not in RAM (T7)
        say("moe-cache: --gpu-cache needs a llama-server that links its backends directly (LD_PRELOAD loading); this one loads them as files "
            "(GGML_BACKEND_PATH): using static GPU expert layers instead", err=True)
        gcache = "off"
    env = load + [("MOE_CACHE_SIZE_GIB", "auto"), ("MOE_CACHE_GGUF", model), ("MOE_CACHE_PROFILE", profile)]
    if getattr(a, "vk_visible", None):
        env.append(("GGML_VK_VISIBLE_DEVICES", a.vk_visible))      # LAUNCHER-1501: the card auto_gpu_device picked, alone (stock and plugin alike)
    limit_env = [None]            # LAUNCHER-1249: the limit passed as MOE_CACHE_MAX_RAM_GB by this plan (decimal GB), shown by the cap line below
    if a.ram:
        env.append(("MOE_CACHE_RAM_GIB", ram_gib(a.ram)))
    elif (ar := avail_reserve_gib(a, machine, stock, model)):
        gib, avail, keep, dec = ar
        env.append(("MOE_CACHE_RAM_GIB", f"{gib:.3f}"))
        # the plugin's budget = this - margin (1 GiB + the prompt-cache reserve, up to 2 GiB) - the rest of the process (3.5 GiB guess until measured), at least 0.5 GiB; fixed at the start
        # (with the variable set the plugin does not read the available RAM again after the upload)
        expect = gib - 3.0 - 3.5
        say(f"moe-cache: RAM: {dec['why']}: the cache plans with "
            f"{gib:.1f} GiB, about {max(expect, 0.5):.1f} GiB of expert cache after the margin and the rest of the server; fixed at the start (--ram GB sets it by hand). "
            "Source: the 3.0 GiB margin and the 3.5 GiB for the rest of the server are guesses from our test PC, not measured on this machine")
        if expect < 2.0:
            say("moe-cache: warning: very little RAM is available for the expert cache (under 2 GiB): the server will be slow; close programs, or pass --ram GB to give it more", err=True)
        # LAUNCHER-1249: the whole-server limit this plan computed (available RAM at the start minus the reserve) goes to the plugin too, so its own cap (physical RAM minus
        # 12.5 %, above this limit on a busy machine) can never exceed the launcher's. The user's own --max-ram / MOE_CACHE_MAX_RAM_GB wins (the lines below).
        lim_gb = avail_limit_gb(dec, machine.mem_cap())
        if lim_gb is not None and not a.max_ram and not os.environ.get("MOE_CACHE_MAX_RAM_GB"):
            env.append(("MOE_CACHE_MAX_RAM_GB", f"{lim_gb:.3f}"))
            limit_env[0] = lim_gb
    try:
        lk = live_keep_decision(machine.mem_total(), stock=stock, exact=getattr(a, "exact", False), env_keep=os.environ.get("MOE_CACHE_AVAIL_KEEP_GIB"),
                                off=os.environ.get("MOE_CACHE_LIVE_FOLLOW"), windows=bool(getattr(machine, "windows", False)))
    except Exception:
        lk = None
    if (not lk and getattr(machine, "windows", False) and not stock and not getattr(a, "exact", False) and not os.environ.get("MOE_CACHE_AVAIL_KEEP_GIB")
            and os.environ.get("MOE_CACHE_LIVE_FOLLOW") not in ("0", "off", "no")):       # R19: the plan says where the pick comes from
        say("moe-cache: live RAM follow: off (default on Windows; the cache keeps the size it was planned with); MOE_CACHE_LIVE_FOLLOW=1 turns it on")
    if lk:
        env.append(("MOE_CACHE_AVAIL_KEEP_GIB", f"{lk:.3f}"))
        if live_follow_off_path(machine, stock):
            say("moe-cache: live RAM follow: off on Linux's default path (the cached experts are read-only file mappings: page cache the kernel manages itself); "
                "MOE_CACHE_LINUX_VIEW=0 uses private memory, where the cache follows the system's available RAM; the plugin's own line says which applies")
        else:
            say(f"moe-cache: live RAM follow: while the server runs the cache gives experts back when the system's available RAM falls under {lk:.1f} GiB and takes them back slowly above it "
                "(about 1 GiB over the line, 256 MiB a second); it can only give back the cache's own memory; MOE_CACHE_LIVE_FOLLOW=0 turns it off" + ("" if not getattr(machine, "windows", False) else " (switched on here by MOE_CACHE_LIVE_FOLLOW=1)"))
    # MEM-1387 (owner 2026-12-05, PC A/B mem1387_20261205: load peak 30.9/27.9 -> 19.6/19.4 GB, prompt and decode equal, answers identical 4/4): on Windows the kit's
    # llama.cpp (patch 0097) maps the model without the whole-file PrefetchVirtualMemory. Your own LLAMA_NO_MMAP_PREFETCH (0 = off) wins; --exact leaves it unset; Linux unchanged.
    if getattr(machine, "windows", False) and not getattr(a, "exact", False) and "LLAMA_NO_MMAP_PREFETCH" not in os.environ:
        env.append(("LLAMA_NO_MMAP_PREFETCH", "1"))      # harmless on an official llama.cpp (it ignores it); the plan line only where the server carries patch 0097
        _pm = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
        if _pm and "0097" in _pm.group(1).split(","):
            say("moe-cache: model load: no whole-file prefetch (LLAMA_NO_MMAP_PREFETCH=1, default on Windows: lower RAM peak while loading; LLAMA_NO_MMAP_PREFETCH=0 or --exact keeps llama.cpp's)")
    # ENGINE-1569 (owner 2026-12-19: "Turn AVX512 by default"): the kit's llama.cpp (patch 0108) runs its AVX-512 IQ dot kernels by default in AVX-512 builds
    # (bit-identical to the AVX2 ones: speed only) and prints its own on/off line. R19: --exact turns them off explicitly, unless you set GGML_IQ_AVX512 yourself.
    if getattr(a, "exact", False):
        _iq_user = os.environ.get("GGML_IQ_AVX512")
        if _iq_user is None:
            env.append(("GGML_IQ_AVX512", "0"))          # harmless on an official llama.cpp (it ignores it); the plan line only where the server carries patch 0108
        _pm = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
        if _pm and "0108" in _pm.group(1).split(","):
            if _iq_user is None:
                say("moe-cache: --exact: llama.cpp's AVX-512 IQ kernels off (GGML_IQ_AVX512=0; they are on by default, bit-identical to the AVX2 ones)")
            else:
                say(f"moe-cache: --exact: your GGML_IQ_AVX512={_iq_user!r} is kept (--exact would set 0); llama.cpp prints whether its AVX-512 IQ kernels are on")
    # DECODE-1424 (patch 0112, off unless GGML_VK_MMVQ_IQ=1): the Vulkan integer-dot mat-vec for IQ2/IQ3 weights quantizes the activations to q8_1, so its
    # answers are not plain llama.cpp's. --exact turns it off even when you set it yourself (critic 274f85dd F5, main's ruling 2026-12-24) and says so.
    if getattr(a, "exact", False) and (os.environ.get("GGML_VK_MMVQ_IQ") or "").strip() == "1":
        env.append(("GGML_VK_MMVQ_IQ", "0"))
        say("moe-cache: --exact: your GGML_VK_MMVQ_IQ=1 is set to 0 (patch 0112's integer mat-vec quantizes the activations, so its answers are not plain llama.cpp's)")
    # PREFILL-093 (patch 0111, on in the kit's llama.cpp): with a unified KV cache, an idle conversation too big for --cache-ram keeps its cells when another request
    # starts, instead of being cleared and read again in full. Rule 6: one start line, its own off switch (LLAMA_IDLE_KEEP_UNCACHED=0), and --exact sets it to 0 (stock)
    # unless you set it yourself. Only where the server carries patch 0111; an official llama.cpp ignores the variable.
    _pm = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
    if _pm and "0111" in _pm.group(1).split(","):
        _ik_user = os.environ.get("LLAMA_IDLE_KEEP_UNCACHED")
        if _ik_user is not None:
            say(f"moe-cache: idle slots: your LLAMA_IDLE_KEEP_UNCACHED={_ik_user!r} is kept (0 = llama.cpp's own: an idle conversation too big for --cache-ram is cleared when another request starts)")
        elif getattr(a, "exact", False):
            env.append(("LLAMA_IDLE_KEEP_UNCACHED", "0"))
            say("moe-cache: --exact: idle slots as in llama.cpp (LLAMA_IDLE_KEEP_UNCACHED=0): an idle conversation too big for --cache-ram is cleared when another request starts")
        else:
            say("moe-cache: idle slots: a conversation too big for --cache-ram stays in the KV cache while another request runs, and is cleared only when the cells are needed "
                "(patch 0111, default on; LLAMA_IDLE_KEEP_UNCACHED=0 or --exact clears it as llama.cpp does)")
    # LAUNCHER-1396 (owner 2026-12-06, "Preload in background"): patch 0097 leaves the model file cold, so the plugin's warm start read about 12.6 GiB from disk inside turn 1
    # (35B at 128k, Windows: prompt -12 %). The plugin now asks the system to read exactly the warm start's file ranges in the background while llama.cpp loads
    # (MOE_CACHE_PREFETCH_EXPERTS; default on Windows, off on Linux, where llama.cpp keeps its own read-ahead; needs a plugin newer than v0.3.9.2, an older one ignores it).
    # R19: --exact turns it off explicitly (not left to the plugin's default), unless you set the variable yourself; the plan line says where the pick comes from.
    if not stock:
        _pf_user = os.environ.get("MOE_CACHE_PREFETCH_EXPERTS")
        if getattr(a, "exact", False):
            if _pf_user is None:
                env.append(("MOE_CACHE_PREFETCH_EXPERTS", "0"))
        elif getattr(machine, "windows", False) and _prefetch_switch_on(_pf_user) and profile and os.path.exists(profile):
            # owner 2026-12-06 "only when the file fits RAM": the plugin decides (the smallest of its RAM cap, physical RAM minus its margin and the limit the cache is sized under),
            # so the launcher does not predict it: the two could disagree (critic 2026-12-06, --max-ram 0, caps above physical RAM)
            say(f"moe-cache: expert read-ahead: the cache's warm-start experts (from the usage profile {profile}) are asked for from the system in the background while the model loads (a hint) when the model file fits "
                "the RAM limit; the plugin prints its decision (built, not measured at this version); MOE_CACHE_PREFETCH_EXPERTS=0 turns it off; --exact passes 0 unless you set "
                "MOE_CACHE_PREFETCH_EXPERTS yourself (your value wins)")
    cap = machine.mem_cap()
    if a.max_ram:
        env.append(("MOE_CACHE_MAX_RAM_GB", a.max_ram))
    elif limit_env[0] is not None:
        cap = limit_env[0] * 1e9
    if a.peers and not stock:
        # N2/MM2 (PROTOTYPE): the plugin writes its memory use into this folder once a second and reads the other servers' files; a quiet server gives memory to a busy
        # one. --ram stays this server's own share. A stock llama-server (no plugin) is not in the folder: --share-ram counts it at start.
        peers_dir = os.path.join(CACHE_DIR, "peers")
        env.append(("MOE_CACHE_PEERS", peers_dir))
        if cap:
            env.append(("MOE_CACHE_PEER_CAP_GIB", f"{cap / 2**30:.2f}"))
        say(f"moe-cache: --peers is a PROTOTYPE: this server shares {(cap or 0) / 2**30:.1f} GiB with every moe-cache server that names {peers_dir}; not run with two real servers yet (docs/reference/platforms.md)")
    if cap:
        say(f"moe-cache: memory cap {cap / 2**30:.1f} GiB ({cap / 1e9:.1f} GB) for the whole server (" + ("--max-ram" if a.max_ram else "MOE_CACHE_MAX_RAM_GB" if os.environ.get("MOE_CACHE_MAX_RAM_GB")
            else "RAM available now minus the reserve for your programs, at least max(4 GiB, the cache size), passed to the plugin" if limit_env[0] is not None
            else "physical RAM minus max(4 GiB, 12.5 %)") + "; --max-ram GB changes it)")
        if a.ram and float(a.ram) * 1e9 > cap:
            say(f"moe-cache: --ram {a.ram} GB is above the memory cap: the cap ({cap / 1e9:.1f} GB) wins", err=True)
    return load, method, gcache, env, cap


def approx_stage(a, model):
    """QUALITY-970, stage "approximate tier": --approx safe|careful|aggressive turns on a group of the switches below (bin/moe_cache_approx.py): a.fast, the 8-bit KV cache
    (a.approx_kv) and the model's own MTP drafting (a.approx_spec). Off unless asked. Your own --fast wins; --exact and --stock refuse. Sets a.approx_info (the control page and --plan-json show it)."""
    a.approx_kv = a.approx_spec = False
    a.approx_info = None
    if getattr(a, "preset", None):          # LAUNCHER-1770: --preset max takes, per class, the strongest mode with a passing gate record for this model
        import moe_cache_preset as mp
        ps = mp.preset_settings(a.preset, os.path.basename(model), dense=is_dense_model(model), no_mtp=getattr(a, "mtp", None) is False)
        for line in ps["lines"]:
            say(line)
        if a.preset == "max":
            a.approx, a.approx_off = ps["approx"], list(ps["approx_off"])
    try:          # critic M1 (R22): a file named like a catalogue model that is not byte-equal to it is said at every start (server, launch --model PATH, the page's plan)
        import moe_cache_pick as pk0
        k0 = next((k_ for k_, m_ in pk0.MODELS.items() if re.search(m_["pattern"], os.path.basename(model))), None)
        n0 = pk0.local_note(k0, model) if k0 and os.path.isfile(model) else ""
        if n0:
            say(f"moe-cache: {os.path.basename(model)} is named like {pk0.MODELS[k0]['name']}: {n0}")
    except Exception:
        pass
    if a.exact and (a.fast or a.mtp) and not a.long_prompt:          # (--long-prompt --exact is refused with its own message in kv_stage)
        raise SystemExit(f"--exact does not go with {'--fast' if a.fast else '--mtp'}: --exact turns every mode off that changes tokens and gives the answers of plain llama.cpp")
    if not a.fast and not a.approx and not a.exact and not a.stock:         # LAUNCHER-984: an expert-skipping row marked "won" in TOKEN_MODES is on by default (none is today)
        import moe_cache_approx as ax0
        lvl = ax0.default_expert_level()
        if lvl:
            a.fast = lvl
            say(f"moe-cache: --fast={lvl} is on by default (measured as a win, TOKEN_MODES in bin/moe_cache_approx.py); --exact turns it off")
    if not a.approx:
        if a.approx_off or a.approx_unverified:
            raise SystemExit("--approx-off / --approx-unverified need --approx safe|careful|aggressive")
        return
    import moe_cache_approx as ax
    if a.approx != "exact" and is_dense_model(model):         # critic M1 (R22): a dense model has no experts to skip; the gates were measured on MoE models only
        say(f"moe-cache: --approx {a.approx} is NOT applied: this model is dense (no expert tensors); the tiers' 8-bit KV cache, expert skipping and drafting "
            "were gate-checked on MoE models only, so a dense file runs with the default settings (pass -- -ctk q8_0 -ctv q8_0 to choose a KV type yourself)")
        a.approx = ""
        a.approx_off = a.approx_unverified = None
        return
    if a.approx != "exact" and (a.exact or a.stock):
        raise SystemExit(f"--approx {a.approx} does not go with --{'exact' if a.exact else 'stock'}: the tier changes the answers, that option asks for the same answers as stock")
    try:
        r = ax.resolve(a.approx, os.path.basename(model), off=a.approx_off, unverified=a.approx_unverified, user_fast=a.fast, dense=is_dense_model(model))
    except ax.ApproxError as e:
        raise SystemExit(str(e))
    if r["fast"] and not a.fast:
        a.fast = r["fast"]
        a.fast_from_approx = a.approx            # critic #6 low: the lines that name the flag say --approx, not --fast, when --approx set it
    a.approx_kv, a.approx_spec = r["kv"], r["spec"]
    if r["kv"] and not a.fast and not getattr(a, "long_prompt", False) and not a.no_long_prompt:
        a.long_prompt = a.lp_from_approx = True              # (lp_from_approx: set by --approx, not typed by the user: the 35B rules below treat it like the default) safe keeps the long-prompt mode where it applies (-ub 4096 with the same 8-bit KV cache); kv_stage turns the KV cache on anyway where it does not
    for l in r["lines"]:
        say(l)
    a.approx_info = {"tier": r["tier"], "gate": r["gate"], "modes": r["modes"], "canary": None}


def dense_kv_unknown_note(model, ctx):
    """DENSE-SWA (R22: no silent skip): the start line for a dense model whose KV cache layout the planner does not model (kv_bytes() is None: MLA, a sliding-window
    architecture not read at the llama.cpp source, chunked windows), so the f16 -> q8_0 KV step cannot be checked; None when the layout is known (the fit was skipped for
    another reason, e.g. no GPU memory figure, which gpu_stage reports) or the header cannot be read."""
    try:
        planner_path()
        import gguf_plan as gp_
        if gp_.kv_bytes(model, int(ctx)) is not None:
            return None
        arch = gp_.read_meta(gp_.shards(model)[0]).get("general.architecture", "?")
    except Exception:
        return None
    return (f"moe-cache: context {int(ctx) // 1024}k: the launcher cannot size the KV cache of this model's layout ({arch}: not modelled), so it does not check that the f16 KV "
            "cache fits the GPU next to the model and keeps f16; llama.cpp's --fit places the layers and may move some to the CPU (slower decode). "
            "If decode is slow, -- -ctk q8_0 -ctv q8_0 halves the KV cache (answers can differ slightly)")


def mtp_dense_stage(a, extra, ctx, ls, machine, mtp_list, dense):
    """LAUNCHER-1641: a dense model's MTP default per machine (mtp_decide turns it on like a MoE model's; this stage keeps it or takes it off). The GPU fit of the plan with MTP (its head
    layer plus the draft context, mtp_draft_estimate_mib) and without (the head is skipped where llama-server skips it) at the KV type the dense ladder picks (f16 when it fits, else
    q8_0), then mtp_forecast. Only the launcher's own default: your --mtp, --no-mtp, --exact and your own --spec-type never reach it. Returns mtp_list (empty when MTP was taken
    off; extra is changed in place). Unknown fit (no GPU figure, an unreadable layout): MTP stays on, said."""
    if not dense or not mtp_list or not getattr(mtp_list, "added", False) or getattr(a, "mtp", None) is True:
        return mtp_list
    try:
        planner_path()
        from gguf_plan import mtp_draft_estimate_mib
        rule = dense_spill_rule_applies(a, ctx, machine, extra)
        off_extra = mtp_strip(extra, list(mtp_list))
        on = dense_gpu_fit_pair(a, a.model, ctx, machine, skip_mtp=False, rule=rule, swa_full=swa_full_in(extra), n_seq=np_in(extra))
        off = dense_gpu_fit_pair(a, a.model, ctx, machine, skip_mtp=mtp_layer_skipped(ls, off_extra, machine), rule=rule, swa_full=swa_full_in(extra), n_seq=np_in(extra))
        if not on or not off:
            say("moe-cache: MTP on (dense): the GPU fit of this model is not known here, so the per-machine forecast cannot weigh it; --no-mtp turns it off")
            return mtp_list
        dub = arg_after(extra, "--spec-draft-n-ubatch")
        draft_gib = mtp_draft_estimate_mib(a.model, ctx, int(dub) if str(dub or "").isdigit() else int(getattr(a, "plan_ub", None) or 512), floor=False,
                                           shared=draft_compute_shared(ls, extra))[0] / 1024     # the estimate, not the fit floor; shared as the fit counts it (LAUNCHER-1635, critic 0fec64fd M5 low)
        pick = lambda pr: pr[0] if pr[0]["fits"] else pr[1]             # the dense ladder's pick (kv_stage): f16 when it fits, else q8_0
        r_off, r_on = pick(off), pick(on)
        over_on = max(r_on["need_gib"] + draft_gib - r_on["free_gib"], 0.0)
        fc = mtp_forecast(ctx, dense=True, ram_gib_off=r_off["over_gib"], ram_gib_on=over_on, weights_gib=r_off["model_gib"] + r_off["kv_gib"])
        rule = mtp_rule_dense(r_off["over_gib"], r_off["model_gib"])
    except Exception as e:          # R22: said, not silent; MTP stays as mtp_decide left it
        say(f"moe-cache: MTP on (dense): the per-machine forecast could not be made ({type(e).__name__}: {e}); --no-mtp turns it off", err=True)
        return mtp_list
    if rule is not None:                     # v2c': the rule decides; the forecast is kept for the plan table
        fc = dict(fc, on=rule["on"], rule=rule)
        say(mtp_rule_line(rule))
    else:
        say(f"moe-cache: MTP: not decided by the per-machine rule: under {MTP_RULE_DENSE_RAM * 100:.0f} % of the model runs from system RAM without MTP; "
            "the forecast from our PC's and an outside tester's constants is used")
        say(mtp_forecast_line(fc, ctx, True))
    a.mtp_forecast = fc
    if fc["on"]:
        return mtp_list
    extra[:] = mtp_strip(extra, list(mtp_list))
    return MtpArgs()


def learned_ffn_ram(a, model, cmd=None, extra=()):
    """LAUNCHER-1839 part 3 (rule 8, main 12-27): (blocks, GiB) of the FFN weights the learned dense count puts in RAM, or (0, 0.0). From the -ot in cmd when given
    (the command already holds it), else from the learned count the room stage found (a.dense_ffn_k) when command_stage will apply it (no --no-ffn-ram, no -ot / -ngl of
    yours). The GPU estimates of the dense plan do not count this, so the lines that report a spill subtract it."""
    try:
        planner_path()
        from gguf_plan import ffn_layers
        ffn, blocks, n_next = ffn_layers(model)
        main = sorted(b for b in ffn if b < blocks - n_next)
        off = []
        if cmd is not None:
            ot = arg_after(cmd, "-ot", "--override-tensor") or ""
            m = re.match(r"blk\\\.\(([0-9|]+)\)\\\.ffn_", ot)
            off = [int(x) for x in m.group(1).split("|")] if m else []
        else:
            k = getattr(a, "dense_ffn_k", None)
            applies = not getattr(a, "cpu_only", False) and (getattr(a, "auto_fit", False) or not getattr(a, "no_auto_fit", False))      # command_stage's own gate (critic 3b9e22a9 N1)
            if k and applies and not getattr(a, "no_ffn_ram", False) and not any(x in ("-ot", "--override-tensor", "-ngl", "--n-gpu-layers", "--gpu-layers") or str(x).startswith(("--override-tensor=", "--n-gpu-layers=", "--gpu-layers=")) for x in extra):
                off = main[-int(k):]
        return len(off), sum(ffn.get(b, 0) for b in off) / 2**30
    except Exception:
        return 0, 0.0


def kv_stage(a, extra, ctx, ls, listing, machine, stock=False, dense=False):
    """ENGINE-029, stage "KV cache". LAUNCHER-1354 (owner 2026-12-03): the KV cache stays f16 (full precision) by default at every context; users report that Qwen3.8-Flash-Next
    "lobotomizes" with even an 8-bit KV cache in real use. It becomes q8_0 only when f16 cannot fit the card at all (the kv-fit row of TOKEN_MODES: a dense model here, in
    this stage; a MoE model in kv_fit_stage, after the tuner), or by your own --fast / --fast=kv / --approx safe / --kv-4bit / -ctk -ctv. This is the owner's exception to R19
    ("passes the same-meaning gate = on by default"): q8_0 KV passed that gate at 4k-8k but nothing was measured at 64k+, and real use disagreed.
    Sets a.fast = "kv" only for the dense fallback and adds -ctk/-ctv to extra when it does. a.min_tokens_64 keeps the plugin's 64-token GPU threshold exactly where the old
    defaults set it (128k+ and the long-prompt mode) now that a.fast no longer carries it (review F3). Returns whether the KV cache is q8_0."""
    import moe_cache_approx as ax          # LAUNCHER-984: the defaults below follow the status rows of TOKEN_MODES ("won" / "kept" = on by default)
    own_kv = kv_user_set(extra)         # -ctk / -ctv after --, or LLAMA_ARG_CACHE_TYPE_K / _V: your KV types (DeepSeek 7ad814bb: the environment counts the same)
    a.kv_user = own_kv                  # kept before the launcher adds -ctk / -ctv of its own below (kv_retry asks it; extra then holds the launcher's flags too)
    has_gpu = lambda: bool(a.vram or machine.pick_gpu(listing if listing is not None else machine.list_devices(ls)))        # a GPU: listed, or --vram given (asked only where a default needs it)
    a.min_tokens_64 = False
    a.kv_nofit = None
    # --no-long-prompt also switches the 128k+ plugin threshold off (as before: it used to switch the old q8_0 default off, and with it MOE_CACHE_GPU_MIN_TOKENS=64)
    if not a.fast and not a.exact and not a.stock and not getattr(a, "no_long_prompt", False) and ctx >= 131072 and not own_kv and has_gpu():
        a.min_tokens_64 = True
    if (dense and ax.default_on("kv-fit") and not a.fast and not a.exact and not a.stock and not getattr(a, "approx_kv", False)
            and not own_kv):
        # LAUNCHER-1354: gated on the kv-fit row (not kv8), and it now runs at every context (the 128k default used to skip it). LAUNCHER-982 (PC 2026-11-08: Qwen3.8-27B UD-Q3_K_XL at --agent --ctx 65536 ran 18.9 tok/s against 35 at 24k: the f16 KV cache did not fit beside the model, llama.cpp's --fit
        # moved the attention over the KV cache to the CPU): estimate model + KV + compute against the free GPU memory; f16 if it fits, else the 8-bit cache when that fits (or at least
        # spills less); --exact keeps f16 and the 'all on GPU' line says what it costs
        skip = mtp_layer_skipped(ls, extra, machine)
        rule = dense_spill_rule_applies(a, ctx, machine, extra)           # LAUNCHER-1486: size the plan that runs (-np 1 -ub 256 under the 128k Windows rule)
        triple = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=skip, rule=rule, swa_full=swa_full_in(extra), n_seq=np_in(extra))
        if triple and triple[0].get("mtp_skipped_gib", 0) > 0.05:
            say(f"moe-cache: MTP is off, so llama-server does not load the model's MTP layer: its {triple[0]['mtp_skipped_gib']:.2f} GiB is not counted against the GPU")
        pair = triple[:2] if triple else None
        if triple is None:
            note = dense_kv_unknown_note(a.model, ctx)
            if note:
                say(note)
        if pair and not pair[0]["fits"]:
            kv_fit_only = os.environ.get("MOE_CACHE_DENSE_KV_FIT_ONLY", "").strip().lower() in ("1", "true", "yes", "on")
            kv_saved = pair[0]["kv_gib"] - pair[1]["kv_gib"]
            if kv_fit_only and not pair[1]["fits"] and not getattr(a, "kv_4bit", False) and kv_saved < 1.5:
                say(f"moe-cache: context {ctx // 1024}k: keeping f16 KV cache (MOE_CACHE_DENSE_KV_FIT_ONLY=1: q8_0 saves only {kv_saved:.2f} GiB and still spills {pair[1]['over_gib']:.1f} GiB, so quantised KV would only slow prompt reading)")
            else:
                a.fast, a.dense_kv = "kv", True
                a.dense_kv_spills = not pair[1]["fits"]          # LAUNCHER-1646: q8_0 that still spills is not "the context only fits that way"
                if not pair[1]["fits"]:
                    # LAUNCHER-1063: f16 -> q8_0/q8_0 -> (only with --kv-4bit: K q8_0 / V q4_0 -> q4_0 / q4_0) -> layers to RAM; each step only when the one before would spill; never a shorter context;
                    # --exact and your own -ctk/-ctv are gated above. The two 4-bit steps were on by default from 2026-11-10; owner 2026-11-20: off (quality cost, floor-corrected on Qwen3-30B-A3B), reachable by --kv-4bit.
                    mixed, q4 = triple[2], triple[3]
                    over8 = pair[1]["over_gib"]
                    k8v4_on = ax.default_on("kv-k8v4") or getattr(a, "kv_4bit", False)
                    q4_on = ax.default_on("kv-q4") or getattr(a, "kv_4bit", False)
                    n_ram, g_ram = learned_ffn_ram(a, a.model, extra=extra)
                    if not (k8v4_on and mixed["fits"]) and not q4_on and n_ram and over8 <= g_ram:
                        say(f"moe-cache: context {ctx // 1024}k: q8_0 KV cache; the GPU estimate is {over8:.1f} GiB over without the learned placement below, whose FFN weights of the last {n_ram} layers "
                            f"in RAM (about {g_ram:.1f} GiB) cover it ({gpu_fit_words(pair[1], 'q8_0')}); approximate: answers differ from the f16 cache's; --exact keeps f16.")
                        a.dense_kv_types = None
                    elif not (k8v4_on and mixed["fits"]) and not q4_on:
                        if n_ram:
                            over8 = over8 - g_ram          # rule 8: the learned FFN-in-RAM layers come off the GPU estimate in what this line says
                        say(f"moe-cache: context {ctx // 1024}k: q8_0 KV cache; it still spills {over8:.1f} GiB ({gpu_fit_words(pair[1], 'q8_0')}), so part of the model runs from system RAM; approximate: answers differ from the f16 cache's; --exact keeps f16. "
                            f"--kv-4bit would store the KV cache as K q8_0 / V q4_0 ({pair[1]['kv_gib'] - mixed['kv_gib']:.1f} GiB less KV cache, " + ("fits" if mixed["fits"] else f"still {mixed['over_gib']:.1f} GiB over") + ") or q4_0 / q4_0 "
                            f"({pair[1]['kv_gib'] - q4['kv_gib']:.1f} GiB less, " + ("fits" if q4["fits"] else f"still {q4['over_gib']:.1f} GiB over") + f"), at a quality cost: {KV_4BIT_COST} (off by default)")
                        a.dense_kv_types = None
                    elif k8v4_on and mixed["fits"]:
                        a.dense_kv_types, step, got = KV_K8V4, "K q8_0 / V q4_0", mixed
                        quality = "approximate (--kv-4bit): " + KV_4BIT_COST
                    else:
                        a.dense_kv_types, step, got = ("q4_0", "q4_0"), "q4_0 / q4_0", q4
                        quality = "approximate (--kv-4bit): " + KV_4BIT_COST + (f"; K q8_0 / V q4_0 would still spill by {mixed['over_gib']:.1f} GiB" if not mixed["fits"] else "")
                    if a.dense_kv_types:
                        saves = pair[1]["kv_gib"] - got["kv_gib"]
                        say(f"moe-cache: context {ctx // 1024}k: KV {step}: q8_0 / q8_0 would spill by {over8:.1f} GiB ({gpu_fit_words(pair[1], 'q8_0')}); this step saves {saves:.1f} GiB of KV cache and " + (
                            f"does not spill ({gpu_fit_words(got, step)}). " if got["fits"] else
                            f"is still {got['over_gib']:.1f} GiB over ({gpu_fit_words(got, step)}), so part of the model runs from system RAM. ") +
                            quality + "; --exact keeps f16, your own -ctk/-ctv after -- win")
                elif pair[1]["fits"]:
                    say(f"moe-cache: context {ctx // 1024}k: the f16 KV cache does not fit the GPU next to the model ({gpu_fit_words(pair[0], 'f16')}): q8_0 KV cache, which does "
                        "(half the GPU memory for the same context); approximate: answers differ from the f16 cache's and plain llama.cpp's "
                        "(the strict quality gate failed on Qwen3.8-Flash-Next); --exact keeps f16 and lets llama.cpp move work to the CPU")
    a.lp_kv = False
    # the long-prompt mode is the default (owner 2026-11-08) for a GPU plan of a big model at agent-sized contexts; --long-prompt asks for it at any context. Not with --no-long-prompt, --exact, --stock,
    # a model that runs on plain llama.cpp or a dense model, and below LONG_PROMPT_MIN_CTX (the prompts of a short chat are shorter than one chunk). LAUNCHER-1354 (owner 2026-12-03, "big batch,
    # unmeasured"): it stays on by default, but with the f16 KV cache: -ub 4096 only. Its quality is NOT MEASURED; its speed was measured once (2026-12-04 PC A B B A, Flash-Next IQ3_XXS 64k). The older PC record of f16 + -ub 4096 against f16 + -ub 2048
    # (2026-11-07 stage 2, Flash-Next IQ3_XXS 64k, ledger TEST-752, not checked at the raw log; the figures live in the ledger only, not in user text) is a forecast; the +77 % of claim v038-longprompt-default was -ub 4096 WITH
    # q8_0 and 45 layers, a different plan. The default mode does not apply from 128k unless --fast / --fast=kv was given (as before); an explicit --long-prompt now also tries -ub 4096 from 128k (before, the 128k q8_0 default set a.fast and it did nothing).
    a.lp_explicit = bool(getattr(a, "long_prompt", False)) and not getattr(a, "no_long_prompt", False)
    a.lp_user = a.lp_explicit and not getattr(a, "lp_from_approx", False)           # Opus critic #4 H1: only a --long-prompt the user typed keeps -ub 4096 on the 35B whatever the RAM and KV type
    if a.lp_explicit and (a.exact or a.stock):           # checked before anything else, so --ub / --fast / -ctk cannot hide the conflict
        raise SystemExit("--long-prompt does not go with --exact or --stock (it changes the micro-batch to 4096, which is not what plain llama.cpp runs)")
    a.long_prompt = a.lp_explicit or (ax.default_on("long-prompt") and not getattr(a, "no_long_prompt", False) and not a.exact and not a.stock and not stock and not dense and ctx >= LONG_PROMPT_MIN_CTX
                                         and not getattr(a, "partial_offload", False) and not getattr(a, "forced_plugin_fits", False))
    # LAUNCHER-1477 (owner decision 2026-12-19, after a plan review): Qwen3.6-35B-A3B (the QWEN35B shape) on the plugin with a partial offload, a Vulkan
    # GPU, 64k to 128k, f16 KV, MTP off: -ub 4096. PC RX 9070 XT, Q4_K_M, --agent --ram 24, A B B A n=2/arm (forecast): 64k prompt +21.3 %, decode -1.3 %, whole-conversation time -7.6 %;
    # 128k prompt +12.0 %, decode -1.9 %, time -8.3 %. Not 32k (never measured), not 256k (RAM: used RAM 28 GB), not CUDA (not measured), not with MTP on (the draft is measured to -ub 2048).
    # The measured arm was a typed --ub 4096 with no other change, so the plugin's 64-token threshold (min_tokens_64) is NOT added below 128k. Quality is NOT measured (B answered shorter).
    a.lp_shape35 = False
    if (not a.long_prompt and ax.default_on("long-prompt") and not getattr(a, "no_long_prompt", False) and not a.exact and not a.stock and not stock and not dense
            and getattr(a, "partial_offload", False) and LP35_MIN_CTX <= ctx <= LP35_MAX_CTX and has_gpu() and vulkan_listing(listing)
            and not mtp_will_run(a, ls, a.model, extra, dense) and not any(x == "--spec-type" for x in extra) and a.ub == "auto" and not any(x in ("-ub", "--ubatch-size") for x in extra)
            # Opus critic of 8d355ee9 (MED): measured with the f16 KV cache only; -ub 4096 + q8_0 KV read prompts 42 % slower (item 351, 1244b). A --fast mode, --approx, or your own KV
            # type keeps the usual micro-batch. Windows is checked explicitly (the rule was measured on Windows + AMD Vulkan, R19); the RAM side is the 64k-128k context bound (256k went over the 24 GB budget).
            and not a.fast and not getattr(a, "approx_kv", False) and not own_kv and machine.windows
            and gguf_plan_qwen35b(a.model)):
        _ram_ok, _ram_line = lp35_ram_ok(a, machine, ctx)
        if _ram_ok:
            a.long_prompt = a.lp_shape35 = True
            say("moe-cache: " + _ram_line)
        else:
            say(f"moe-cache: -ub 4096 for Qwen3.6-35B-A3B at {ctx // 1024}k not taken: {_ram_line}; -ub 2048 stays (--ub 4096 asks for it)")
    # LAUNCHER-1477 M2 (Opus critic #3): the general long-prompt default (a model bigger than the memory it may use) also gave -ub 4096 to this model at --ram 16 / 18: the same RAM check
    # applies there (the figures are this model's, measured on our test PC); --long-prompt asks for it anyway.
    if (a.long_prompt and not a.lp_user and not a.lp_shape35 and not a.exact and not a.stock and gguf_plan_qwen35b(a.model)):
        _ram_ok, _ram_line = lp35_ram_ok(a, machine, ctx)
        # LAUNCHER-1597: say it only where the mode would really have been applied below (a GPU, under 128k or --fast, no -ub of yours): the real-model golden showed the line in 20 cases where -ub was 2048 anyway
        _lp_applies = bool(has_gpu() and (ctx < 131072 or a.fast) and a.ub == "auto" and not any(x in ("-ub", "--ubatch-size") for x in extra))
        if not _ram_ok:
            a.long_prompt = False
            if _lp_applies:
                say(f"moe-cache: long-prompt mode (-ub 4096) not added for Qwen3.6-35B-A3B at {ctx // 1024}k: {_ram_line}; -ub 2048 stays (--long-prompt asks for it)")
        elif _lp_applies and not ((a.fast or getattr(a, "approx_kv", False)) and not own_kv):          # L1 (critic #5): with --fast / --approx the q8_0 rule below drops the mode: one decision, one line, not "enough" then "not added"
            say("moe-cache: " + _ram_line)
    # LAUNCHER-1244b (R19): say where the OFF pick comes from. A model that fits in RAM (stock path, or the plugin for a partial offload) does not get the long-prompt default:
    # PC 2026-11-21, Qwen3.6-35B IQ3_XXS 64k, 6-turn, A B B A, one run each = forecast (item 351, LAUNCHER-1236 row): -ub 4096 + q8_0 KV prompt 1523/1534 vs 2650/2645 tok/s (-42 %), decode -4.5 %.
    # The mode is ON by default only for a model bigger than the memory it may use (Flash-Next 64k, item 361: prompt +50.7 %, decode +5.3 %, forecast, one A B B A, with q8_0 KV).
    if (not a.long_prompt and ax.default_on("long-prompt") and not getattr(a, "no_long_prompt", False) and not a.exact and not a.stock and not dense and ctx >= LONG_PROMPT_MIN_CTX
            and (stock or getattr(a, "partial_offload", False) or getattr(a, "forced_plugin_fits", False))):
        say("moe-cache: long-prompt mode: off by default for a model that fits in RAM (35B at 64k on our test PC: -ub 4096 + q8_0 KV read prompts slower, one A B B A, forecast; "
            "it stays on for a model bigger than RAM; with the f16 KV cache it is measured only for Qwen3.6-35B-A3B on a Vulkan GPU, 64k to 128k, where it is the default); --long-prompt asks for it")
    # LAUNCHER-985: a token mode given by the user (--fast, --fast=2, --fast=fewer, --fast=kv, --approx) only adds its own settings (plugin environment, the q8_0 KV cache it implies) on top of the
    # normal plan: the long-prompt mode (-ub 4096) still applies. lp_with_fast marks that --fast was there first, so its KV cache is never undone and the mode is not switched off.
    a.lp_with_fast = bool(a.fast)
    # LAUNCHER-1477 L2 (Opus critic #2): on the Qwen3.6-35B shape, --fast / --fast=kv / --approx give the q8_0 KV cache, and -ub 4096 with q8_0 read prompts 42 % slower (item 351): the
    # long-prompt default does not add -ub 4096 there (--long-prompt itself still asks for it).
    a.lp_q8_35 = bool(not a.lp_user and (a.fast or getattr(a, "approx_kv", False)) and not own_kv and getattr(a, "long_prompt", False) and gguf_plan_qwen35b(a.model))
    if a.lp_q8_35:
        a.long_prompt = False
        say("moe-cache: long-prompt mode (-ub 4096) not added: --fast / --approx use the q8_0 KV cache and -ub 4096 with q8_0 read prompts 42 % slower on Qwen3.6-35B-A3B (our test PC, a 35B that fits in RAM, 64k, one A B B A, forecast)"
            + ("" if getattr(a, "partial_offload", False) or getattr(a, "model_fits_ram", False) else "; this model does not fit the memory this server may use, which is outside what was measured, so the figure is the closest one, not a measurement of this setup")
            + "; -ub 2048 stays")
    if (getattr(a, "long_prompt", False) and (a.lp_explicit or ctx < 131072 or a.lp_with_fast or a.lp_shape35) and (not a.fast or a.lp_with_fast) and a.ub == "auto" and not any(x in ("-ub", "--ubatch-size") for x in extra)):
        if not own_kv and has_gpu():
            a.lp_kv = True                  # -ub 4096 is tried first by the tuner with the f16 KV cache; LAUNCHER-1354: a.fast is NOT set, the KV type stays f16
            if not a.lp_shape35:
                a.min_tokens_64 = True      # the plugin's 64-token threshold, as the old default set it with a.fast (undone in long_prompt_stage when -ub 4096 does not fit); not for the 35B shape rule: it was measured without it
    if getattr(a, "approx_kv", False) and not a.fast and not own_kv and has_gpu():
        a.fast = "kv"                       # --approx safe: the 8-bit KV cache at any context (where the long-prompt mode did not already switch it on)
    kv_q8 = bool(a.fast) and not own_kv          # your types (flags or environment) win over --fast / --fast=kv
    if kv_q8:
        tk, tv = getattr(a, "dense_kv_types", None) or ("q8_0", "q8_0")
        extra += ["-ctk", tk, "-ctv", tv]
    return kv_q8


def mtp_strip(cmd, added):
    """DEFAULTS-1613: `cmd` without the MTP arguments the launcher added (`added`: mtp_args' (flag, value) pairs); each pair is taken out once. Your own speculation flags
    are never in `added` (mtp_args adds nothing when you set them)."""
    out = [str(x) for x in cmd]
    pairs = [(str(added[i]), str(added[i + 1])) for i in range(0, len(added) - 1, 2)]
    for f, v in pairs:
        for i in range(len(out) - 1):
            if out[i] == f and out[i + 1] == v:
                del out[i:i + 2]
                break
    return out


def mtp_fit_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked, mtp_list):
    """DEFAULTS-1613 (owner 2026-12-21: drafting ON for users): MTP on by default is taken off again, said, when the plan cannot fit the card AT ALL with the MTP draft
    (hard_room_mib < 0: weights besides the experts + KV cache + the smallest compute buffer + the draft + the reserve are more than the free GPU memory with every expert
    on the CPU). The draft goes before the KV cache is cut to q8_0 (kv_fit_stage) and before any layer: it is the one part of the plan that is a speed extra. Your own --mtp is
    kept (said by the plan's no-fit lines as before). LAUNCHER-1641: when the plan does fit, the per-machine forecast (mtp_forecast_moe) compares it with the plan this start would
    run without MTP and takes MTP off when a conversation on fixed work would take longer with it. Returns (tuned, desk_kw, ub_asked, mtp_list); mtp_list is empty when MTP was taken
    off (extra is changed in place)."""
    if mtp_list and getattr(a, "mtp", None) is True and tuned and isinstance(tuned.get("hard_room_mib"), (int, float)) and tuned["hard_room_mib"] < 0:
        # DEFAULTS-1613 (R22, laptop 12-21: Flash-Next Q2_0 at 64k with --mtp and its 2.7 GB head file: llama-server failed to load the draft after a 4.5 min load, nothing said before): your --mtp
        # is kept, but the start says it is not expected to fit
        side = mtp_sidecar_planned(True, model, extra, getattr(a, "exact", False))
        say(f"moe-cache: warning: with your --mtp the plan is {-int(tuned['hard_room_mib'])} MiB short of the GPU memory even with every expert on the CPU"
            + (f" (the separate head file {os.path.basename(side[0])} is {side[2] / 2**30:.1f} GiB of it)" if side else "")
            + ": llama-server is likely to fail loading the draft; --no-mtp, a smaller --ctx or a GPU with more memory fits it", err=True)
        return tuned, desk_kw, ub_asked, mtp_list
    if not mtp_list or not getattr(mtp_list, "added", False) or getattr(a, "mtp", None) is True or not tuned:
        return tuned, desk_kw, ub_asked, mtp_list
    hr = tuned.get("hard_room_mib")
    if (hr is None or hr >= 0) and is_dense_model(model):
        return tuned, desk_kw, ub_asked, mtp_list        # a dense model's forecast ran before the KV ladder (mtp_dense_stage)
    kept = mtp_strip(extra, list(mtp_list))
    if hr is None or hr >= 0:
        # LAUNCHER-1641: the plan fits with the draft. The per-machine forecast compares it with the plan this start would run WITHOUT MTP (planned here, silently: its
        # expert layers and micro-batch), and weighs MTP's gain against the layers the draft costs and a smaller micro-batch (slower prompts)
        snap, said = dict(a.__dict__), set(_SAID_ONCE)
        old_q, old_n = getattr(_TL, "quiet", 0), _TL.__dict__.setdefault("notes", [])
        _TL.quiet, _TL.notes = old_q + 1, []
        try:
            a.lp_retune = True
            t_off, desk_off, ub_off = tune_launch(a, list(kept), ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes)
        except Exception:
            t_off = desk_off = ub_off = None
        finally:
            _TL.quiet, _TL.notes = old_q, old_n
        fc = mtp_forecast_moe(ctx, tuned, t_off)
        rule = mtp_rule_moe(tuned, t_off, moe_expert_layers(model))
        if rule is not None:                 # v2c': the rule decides; the forecast is kept only as a.mtp_forecast for the plan table
            fc = dict(fc, on=rule["on"], rule=rule)
        if fc["on"] or not t_off:
            a.__dict__.clear()
            a.__dict__.update(snap)              # the MTP plan's own state (mtp_layout, walk floor, batch plan) back
            _SAID_ONCE.clear()
            _SAID_ONCE.update(said)
        a.mtp_forecast = fc
        if rule is not None:
            say(mtp_rule_line(rule))
        else:
            say("moe-cache: MTP: not decided by the per-machine rule: " + (fc["parts"] if not t_off or tuned.get("gpu_cache_mib") or t_off.get("gpu_cache_mib")
                else "the model's expert layer count is not known") + "; the forecast from our PC's constants is used")
            say(mtp_forecast_line(fc, ctx, False))
        if fc["on"] or not t_off:
            return tuned, desk_kw, ub_asked, mtp_list
        a.mtp_fit_off = (rule["why"] if rule is not None else
                         f"the per-machine forecast says a conversation takes {(1 / fc['ratio'] - 1) * 100:.0f} % more time with it ({fc['parts']})")
        extra[:] = kept
        rule is None and say(f"moe-cache: MTP off: {a.mtp_fit_off}, so this start runs without it (--mtp keeps it on)", err=True)
        return t_off, desk_off, ub_off, MtpArgs()
    draft = next((r.get("value") for r in (tuned.get("inputs") or []) if r.get("setting") == "mtp_draft_mib"), None)
    a.mtp_fit_off = (f"the plan does not fit the GPU with the MTP draft ({-int(hr)} MiB short with every expert on the CPU"
                     + (f"; the draft takes {int(draft)} MiB" if isinstance(draft, (int, float)) else "") + ")")
    extra[:] = kept
    a.lp_retune = True
    t2, desk2, ub2 = tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes)
    say(f"moe-cache: MTP off: {a.mtp_fit_off}, so this start runs without it (--mtp keeps it on and plans with less room)", err=True)
    return (t2 or tuned), (desk2 if t2 else desk_kw), (ub2 if t2 else ub_asked), MtpArgs()


def kv_fit_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked, dense=False):
    """LAUNCHER-1354 (owner 2026-12-03, D1), the MoE half of the kv-fit row: the tuner planned with the f16 KV cache (the only default). Only when that plan cannot fit the card AT ALL
    (hard_room_mib < 0: the weights besides the experts, the f16 KV cache, the smallest compute buffer and the reserve are more than the free GPU memory, with every expert on the CPU)
    is the 8-bit KV cache chosen if it does fit, and the plan is made again with it (one retune, the same inputs: gpu_room_inputs, measured loads, MTP, plugin block; the same tune() call, only
    the KV type differs). Losing a few GPU expert layers to f16 is a speed cost, not a reason. The reason goes into the plan table. A dense model has its own ladder in kv_stage.
    Returns kv_q8, tuned, desk_kw, ub_asked."""
    import moe_cache_approx as ax
    if (kv_q8 or dense or a.exact or a.stock or getattr(a, "multi_gpu", False) or not tuned or not ax.default_on("kv-fit")      # --multi-gpu (prototype): the cards' own plan decides, one card's no-fit says nothing
            or kv_user_set(extra)):          # your KV types, flags or environment (DeepSeek 7ad814bb)
        return kv_q8, tuned, desk_kw, ub_asked
    hr = tuned.get("hard_room_mib")
    if hr is None or hr >= 0:
        return kv_q8, tuned, desk_kw, ub_asked
    extra += ["-ctk", "q8_0", "-ctv", "q8_0"]
    a.lp_retune = True                                       # the "other programs hold" line was said by the first plan
    t2, desk2, ub2 = tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, True, mm_bytes)
    hr2 = (t2 or {}).get("hard_room_mib")
    if t2 is None or hr2 is None or hr2 < 0:
        # owner 2026-12-03 22:5x, "Full precision": the 8-bit cache is taken only when it actually fits (hr2 >= 0). When both spill, f16 stays (first plan again; tune_launch also sets the plan's facts)
        del extra[-4:]
        t1, desk1, ub1 = tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, False, mm_bytes)
        return kv_q8, (t1 or tuned), (desk1 if t1 else desk_kw), (ub1 if t1 else ub_asked)
    # f16 does not fit at all and q8_0 does fit: q8_0 (a MoE model; the dense ladder has its own rule, D2)
    a.kv_nofit = {"f16_short_mib": -int(hr), "q8_short_mib": 0}
    say(f"moe-cache: context {ctx // 1024}k: the f16 KV cache does not fit the GPU at all ({-int(hr)} MiB short with every expert on the CPU, at the free GPU memory the plan used): q8_0 KV cache, which fits"
        + " (approximate: answers can differ; users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next; --exact keeps f16)")
    return True, t2, desk2, ub2


def long_prompt_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked):
    """The long-prompt mode (--long-prompt; the default for a GPU plan of a big model at 32k to 128k context, owner 2026-11-08): -ub 4096 (the tuner tried it first). LAUNCHER-1354 (owner
    2026-12-03, "big batch, unmeasured"): with the f16 KV cache, not q8_0, and its quality is NOT MEASURED (speed: one PC A B B A, 2026-12-04). It applies only when the memory plan of this card leaves room for -ub 4096;
    when it does not, the tuner has already planned the usual -ub (the KV type is f16 either way, so nothing is planned again) and only the mode's flags are undone. Returns kv_q8, tuned, desk_kw, ub_asked."""
    if not getattr(a, "long_prompt", False):
        return kv_q8, tuned, desk_kw, ub_asked
    loud = getattr(a, "lp_explicit", False)                  # the default mode stays quiet when it does not apply; the flag says why
    user_ub = a.ub != "auto" or any(x in ("-ub", "--ubatch-size") for x in extra)
    if user_ub:
        # LAUNCHER-1462 (reporter's side bug 2): the old line ("your own --ub wins, so the long-prompt mode changes nothing") read as if long prompts lost the plugin's
        # GPU path too. The mode is only the 4096-token chunk; the plugin's long-prompt GPU block works at any -ub and is not touched. Said for the default mode too.
        uba = a.ub if a.ub != "auto" else (arg_after(extra, "-ub", "--ubatch-size") or "?")
        if not loud and not (ctx < 131072 or getattr(a, "lp_with_fast", False)):
            return kv_q8, tuned, desk_kw, ub_asked             # the default mode would not have applied here (128k+ without --fast): nothing to say
        # critic 6b4a4fd3 LOW 3: the GPU block needs batches of MOE_CACHE_GPU_MIN_TOKENS+ tokens (32; 64 from 128k context), so a -ub below that does turn it off
        env_min = os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "")
        gmin = int(env_min) if re.fullmatch(r"[0-9]+", env_min) else 0 if getattr(a, "scale_guard", False) else (64 if getattr(a, "min_tokens_64", False) else 32)
        if re.fullmatch(r"[0-9]+", str(uba)) and gmin and int(uba) < gmin:
            block = (f"your -ub {uba} is also below the {gmin} tokens the plugin's long-prompt GPU block needs per batch, so prompt batches stay on the CPU too")
        else:
            block = (f"the plugin's long-prompt GPU block (prompt batches of {gmin}+ tokens on the GPU, where the plugin runs) still runs at -ub {uba}" if gmin else
                     "the plugin's long-prompt GPU block is off by MOE_CACHE_GPU_MIN_TOKENS=0")
        say(f"moe-cache: long-prompt mode: OFF because you set the micro-batch yourself (-ub {uba}): the mode is only -ub 4096, so prompts are read in chunks of {uba} tokens; "
            f"{block}; leave out --ub to get the mode" + ("" if loud else " (it is on by default for this plan)"))
        return kv_q8, tuned, desk_kw, ub_asked
    if not getattr(a, "lp_kv", False):
        loud and say("moe-cache: --long-prompt: no GPU found, or your own -ctk/-ctv is set (or a --fast mode runs): the long-prompt mode changes nothing")
        return kv_q8, tuned, desk_kw, ub_asked
    kvn = "q8_0" if kv_q8 else "f16"                          # the KV type the plan really has (no-fit step or --fast may have made it q8_0)
    if tuned and tuned.get("ub") == 4096 and getattr(a, "lp_shape35", False):
        say(f"moe-cache: -ub 4096 (default for Qwen3.6-35B-A3B on a Vulkan GPU at {ctx // 1024}k, {kvn} KV cache" + ("" if not kv_q8 else " (NOT what was measured: the PC test used f16; q8_0 + -ub 4096 read prompts 42 % slower on another run, --ub 2048 to undo)") + f"; PC 2026-12-19, forecast n=2 per arm: prompt +12 to +21 %, decode -1 to -2 %, whole conversation about 8 % shorter; "
            "answers can differ slightly from -ub 2048's; quality not measured; --no-long-prompt or --exact gives -ub 2048)")
        return kv_q8, tuned, desk_kw, ub_asked
    if tuned and tuned.get("ub") == 4096:
        say("moe-cache: long-prompt mode" + ("" if loud else " (the default; --no-long-prompt or --exact turns it off)") + f": a prompt chunk of 4096 tokens with the {kvn} KV cache (long prompts are read in "
            + ("bigger chunks; with the f16 KV cache the speed was checked on one model at 64k only and the quality is NOT MEASURED; answers may be slower; " if not kv_q8 else "bigger chunks; this batch was measured with q8_0 on an older release (v0.3.8, llama.cpp b12064), not on this build and not with the f16 KV cache: answers may be slower there; ")
            + "answers can differ slightly from plain llama.cpp's, since a bigger batch changes the rounding; "
            + "--no-long-prompt gives -ub 2048)")
        return kv_q8, tuned, desk_kw, ub_asked
    if getattr(a, "approx_kv", False) or getattr(a, "lp_with_fast", False):         # --approx safe / --fast asked for the 8-bit KV cache itself: it stays, the micro-batch is the usual one
        a.lp_kv = False
        loud and say("moe-cache: --long-prompt: -ub 4096 does not fit the memory plan of this card; your --fast / --approx keeps its 8-bit KV cache with the usual micro-batch")
        return kv_q8, tuned, desk_kw, ub_asked
    # -ub 4096 does not fit this card's memory plan: the tuner already planned the usual micro-batch with the same f16 KV cache; undo the mode's own flags
    a.lp_kv = False
    if getattr(a, "lp_shape35", False):
        say(f"moe-cache: -ub 4096 (the default for Qwen3.6-35B-A3B at {ctx // 1024}k) does not fit the memory plan of this card: the plan keeps -ub {(tuned or {}).get('ub') or 2048}")
    if ctx < 131072:
        a.min_tokens_64 = False                              # the 64-token threshold came with the mode (at 128k+ it comes with the context rule in kv_stage)
    loud and say("moe-cache: --long-prompt: -ub 4096 does not fit the memory plan of this card (or the plan is not a GPU plan), so nothing changes: the normal micro-batch and the " + kvn + " KV cache stay")
    return kv_q8, tuned, desk_kw, ub_asked


def fast_env_stage(a, env, stock, model, machine):
    """ENGINE-029, stage "approximate modes": the plugin settings and the one plain line for --fast, --fast=2, --fast=fewer and --fast=kv; without --fast, the hint where it would pay (the model is much bigger than the memory it may use). env grows in place."""
    if a.fast == "kv" and getattr(a, "dense_kv", False):
        pass                                                    # the dense KV choice said it in kv_stage
    elif a.fast == "kv":
        say("moe-cache: --fast=kv: q8_0 KV cache only (every expert is computed; KL about 0.005-0.012 against stock, output no longer identical; users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next)")
    elif a.fast and getattr(a, "exec_guard", False):
        say("moe-cache: --fast: no expert is skipped for this model: skipping runs in the plugin's CPU executor, which is off here (its experts carry per-expert "
            "scales); the output stays as without --fast")
    elif a.fast:
        env.append(("MOE_CACHE_ROUTE", "skip"))
        if a.fast == "2":
            env.append(("MOE_CACHE_ROUTE_DROP", "4"))
            say("moe-cache: --fast=2: up to 4 low-ranked experts per token that are not in RAM are skipped (for memory much smaller than the model; "
                "changes some tokens)")
        elif a.fast == "fewer":
            env.append(("MOE_CACHE_FEWER", "2"))
            say("moe-cache: --fast=fewer: --fast, and on the CPU-held layers the 2 lowest-ranked experts of every token are never computed (top-10 -> 8 on Flash-Next); "
                "output no longer identical to stock, quality limits in docs/reference/quality-gate.md (level fewer)")
        else:
            say("moe-cache: --fast: low-ranked experts that are not in RAM are skipped (output no longer identical to stock; faster only in a laptop test with memory far below the model, no win on the PC)")
    elif not stock:
        # suggest --fast only where it pays: the model is much bigger than the memory it may use
        try:
            size = sum(os.path.getsize(p) for p in model_parts(model))
            lim = float(a.ram) * 1e9 if a.ram else machine.mem_total()
            if lim and size > 2 * lim:
                say(f"moe-cache: the model is {size / lim:.1f}x the memory it may use: --fast skips rarely needed experts (changes some tokens; faster only in a laptop test with memory far below the model, no win on the PC; off by default)")
        except Exception:
            pass


def dense_runs_on_cpu(a, model, machine):
    """True when a dense model has layers or FFN weights on the CPU next to a GPU: a GPU is there and the model file is bigger than the free GPU memory (--vram wins) minus the
    memory --fit leaves free. model None / unreadable size: unknown, treated as "runs partly on the CPU" (the rule's behaviour before 2026-11-08)."""
    free = float(a.vram) * 2**30 if getattr(a, "vram", None) else machine.free_vram_bytes()
    if not free:
        return False
    try:
        size = sum(os.path.getsize(p) for p in model_parts(model))
    except (OSError, TypeError):
        return True
    return size + DENSE_FIT_TARGET_MIB * 2**20 > free


def cpu_pin_stage(a, env, extra, stock, win, machine, dense=False, model=None):
    """ENGINE-029, stage "CPU cores": efficiency cores for the expert executor and pinning llama-server to the performance cores on hybrid CPUs (Windows core groups, Linux sysfs). env grows in place. Returns the pinning arguments for llama-server."""
    if not stock and not a.no_ecores and not os.environ.get("MOE_CACHE_EXEC_ECORES") and machine.has_cpu_atom():
        ne = min(machine.cpu_atom_count(), 4)
        if ne > 0:
            env.append(("MOE_CACHE_EXEC_ECORES", str(ne)))
            say(f"moe-cache: expert executor will also use {ne} efficiency cores (--no-ecores to disable)")
    pinargs = []
    hm = hybrid_masks(machine.win_cores()) if win else None
    if machine.win_core_groups() > 1 and not a.no_pin:
        say("moe-cache: " + WIN_GROUPS_NOTE)
    if hm and not any(x in ("-C", "--cpu-mask", "-Cr", "--cpu-range") for x in extra):
        pmask, ecpus = hm
        if not a.no_pin:
            pinargs = ["-C", hex(pmask), "--cpu-strict", "1"]
            env.append(("MOE_CACHE_CPU_MASK", hex(pmask)))
            say(f"moe-cache: hybrid CPU: pinning llama-server threads to the performance cores (-C {hex(pmask)}); --no-pin to disable")
        ne = min(len(ecpus), 4)
        if ne and not stock and not a.no_ecores and not os.environ.get("MOE_CACHE_EXEC_ECORES"):
            env += [("MOE_CACHE_EXEC_ECORES", str(ne)), ("MOE_CACHE_ECORE_MASK", hex(sum(1 << c for c in ecpus)))]
            say(f"moe-cache: expert executor will also use {ne} efficiency cores (--no-ecores to disable)")
    if not a.no_pin and machine.has_cpu_core() and not any(x in ("-C", "--cpu-mask", "-Cr", "--cpu-range") for x in extra):
        mask = machine.perf_core_mask()
        # Dense thread rule (laptop, Qwen3-14B with the FFN in RAM: +30-70 % decode): 8 decode threads on 4 P-cores with two cores left for the GPU driver. It only pays when part of the model
        # really runs on the CPU, i.e. the file does not fit the free GPU memory (then the dense route keeps FFN weights in RAM or --fit splits layers). A dense model that fits the GPU
        # runs entirely there: the decode thread is only a driver loop, so it keeps one thread per performance core. No GPU: the two cores are not needed for a driver either.
        # This branch is LINUX ONLY (/sys/devices/cpu_core, Intel hybrid CPUs): on Windows the hybrid branch above pins the performance cores / core groups and the dense decode
        # threads are llama.cpp's default; the +30-70 % was measured on Linux only and has no Windows measurement yet.
        dm = machine.dense_core_mask() if (dense and not a.cpu_only and dense_runs_on_cpu(a, model, machine)) else None
        if dm and not any(x in ("-t", "--threads") or x.startswith("--threads=") for x in extra):
            pinargs = ["-C", dm[0], "--cpu-strict", "1", "-t", str(dm[1])]
            if mask and not any(x in ("-tb", "--threads-batch", "-Cb", "--cpu-mask-batch") for x in extra):
                pinargs += ["-Cb", mask, "--cpu-strict-batch", "1", "-tb", str(bin(int(mask, 16)).count("1"))]       # prompt batches: one thread per performance core (8k chat, 14B: prompt 107 -> 143 tok/s, decode 9.6 -> 10.1; 12 batch threads no better)
            say(f"moe-cache: hybrid CPU, dense model: {dm[1]} decode threads on both hardware threads of all performance cores but two (-C {dm[0]}), the GPU driver keeps the other two; "
                "one thread per hardware thread helps decode when part of the model runs on the CPU (laptop test); prompt batches keep one thread per performance core; --no-pin to disable")
        elif mask:
            pinargs = ["-C", mask, "--cpu-strict", "1"]
            say(f"moe-cache: hybrid CPU: pinning llama-server threads to the performance cores (-C {mask}); --no-pin to disable")
    return pinargs


LLAMA_DEFAULT_BATCH = 2048      # llama-server's own -b when none is given (common/common.h n_batch)


def _num(v):
    return int(v) if str(v or "").isdigit() and int(v) > 0 else None


def user_batch_of(extra):
    """(your own batch size, where it came from): -b / --batch-size / --batch-size=N after --, else LLAMA_ARG_BATCH; (None, None) when you gave none."""
    b = _num(arg_after(extra, "-b", "--batch-size"))
    if b:
        return b, "-b"
    e = _num(os.environ.get("LLAMA_ARG_BATCH"))
    return (e, "LLAMA_ARG_BATCH") if e else (None, None)


def ran_ub(ub, b, ctx):
    """The micro-batch llama.cpp really runs (llama-context.cpp, b12969): n_batch = min(n_ctx, -b) for a causal model (every model the launcher plans), then
    n_ubatch = min(n_batch, -ub). ub / b: what the command gives (None: llama.cpp's defaults 512 / 2048); ctx 0 or None: not capped by the context."""
    n_b = b or LLAMA_DEFAULT_BATCH
    if ctx:
        n_b = min(int(ctx), n_b)
    return min(n_b, ub or 512)


def ub_of_cmd(cmd, ctx=None):
    """LAUNCHER-1480: the micro-batch a llama-server command really runs (ran_ub of its -ub, its -b or LLAMA_ARG_BATCH, and its -c or ctx), or None without a -ub."""
    ub = _num(arg_after(cmd, "-ub", "--ubatch-size"))
    if not ub:
        return None
    b = _num(arg_after(cmd, "-b", "--batch-size")) or _num(os.environ.get("LLAMA_ARG_BATCH"))
    return ran_ub(ub, b, _num(arg_after(cmd, "-c", "--ctx-size")) or ctx)


def batch_plan(a, extra, ctx):
    """LAUNCHER-1480 (Codex d061ace4 B1/M): the micro-batch you asked for and the one llama.cpp will run, decided BEFORE the plan sizes it and looks up records.
    Your -ub is --ub N or -ub / --ubatch-size(=N) after --; your batch size is -b / --batch-size(=N) after -- or LLAMA_ARG_BATCH, and it is never replaced. Without a
    batch size of yours the launcher adds -b equal to a -ub above llama.cpp's default 2048 (only then: below it the default already allows it). llama.cpp also caps
    the batch at the context size. Returns {"asked", "user_b", "b_src", "add_b", "eff", "cap"}: asked/eff None when no -ub was asked (the planner picks one); cap
    names what lowered it ("-b", "LLAMA_ARG_BATCH", "the context size") or None."""
    asked = _num(a.ub) if getattr(a, "ub", "auto") != "auto" else _num(arg_after(extra, "-ub", "--ubatch-size"))
    user_b, b_src = user_batch_of(extra)
    add_b = bool(asked and not user_b and asked > LLAMA_DEFAULT_BATCH)
    b = user_b or (asked if add_b else None)
    eff = ran_ub(asked, b, ctx) if asked else None
    cap = None
    if asked and eff < asked:
        cap = b_src if user_b and eff == user_b and (not ctx or user_b <= int(ctx)) else "the context size"
    return {"asked": asked, "user_b": user_b, "b_src": b_src, "add_b": add_b, "eff": eff, "cap": cap}


def user_batch_stage(extra, a=None, ctx=None):
    """LAUNCHER-1480: llama.cpp caps the micro-batch at the batch size (llama-context.cpp: n_ubatch = min(n_batch, n_ubatch)), so your own `-ub 4096` after -- with no
    -b ran at -ub 2048 without a word, while the plan sized and the load record keyed it as 4096 (the PC's MTP load of 2026-12-11 stored no buffers). For a -ub after --
    (any form) above 2048 and no batch size of yours (flag or LLAMA_ARG_BATCH) the launcher adds -b equal to it and says so; your own batch size is kept, and when it
    (or the context size) caps the -ub the line says which micro-batch llama.cpp will run, the one the plan sizes. --ub N is the launcher's own path (layers_stage).
    Edits extra in place; returns the line said, or None."""
    a = a or argparse.Namespace(ub="auto")
    ub = _num(arg_after(extra, "-ub", "--ubatch-size"))
    if not ub or getattr(a, "ub", "auto") != "auto":
        return None
    bp = batch_plan(a, extra, ctx)
    line = None
    if bp["add_b"]:
        extra += ["-b", str(ub)]
        line = (f"moe-cache: your -ub {ub} is above llama.cpp's default batch size ({LLAMA_DEFAULT_BATCH}), which caps the micro-batch: -b {ub} added so llama.cpp "
                f"can run -ub {ub}" + (f" (it also caps the batch at the context size: it runs -ub {bp['eff']})" if bp["eff"] < ub else "") + "; give your own -b to change it")
    elif bp["cap"]:
        line = (f"moe-cache: WARNING: your -ub {ub} is capped by {bp['cap']}" + (f" ({bp['user_b']})" if bp["cap"] != "the context size" else f" ({ctx})")
                + f": llama.cpp runs -ub {bp['eff']}, and the plan is sized for -ub {bp['eff']}" + (f"; set -b {ub} to run -ub {ub}" if bp["cap"] != "the context size" else ""))
    if line:
        say(line)
    return line


def layers_stage(a, extra, model, ctx, ncmoe, ncmoe_user, gcache, kv_q8, tuned, desk_kw, machine, ls=None, mm_bytes=0):
    """ENGINE-029, stage "micro-batch and static layers": -ub from the tuner (or the user), and without a GPU cache the number of static expert layers from the same decision (the planner alone assumes a small compute buffer, RESULTS 61); the hint for --fast=kv; the MTP warning for an --n-cpu-moe that puts more layers on the GPU than planned. Returns (ub as text, n_cpu_moe as text, whether the tuner had no GPU memory figure)."""
    ub = a.ub
    if ub == "auto":
        ub = "" if arg_after(extra, "-ub", "--ubatch-size") is not None else (str(tuned["ub"]) if tuned else "")      # any form of your -ub (Codex d061ace4 M)
    user_batch_stage(extra, a, ctx)
    if ub and ub != "auto":
        if not ub.isdigit():
            say("moe-cache: --ub must be auto or a number")
        else:
            user_b, b_src = user_batch_of(extra)
            # LAUNCHER-1480 (Codex d061ace4 M): your own batch size (-b after --, LLAMA_ARG_BATCH) is never replaced by the launcher's
            extra += ["-ub", ub] + ([] if user_b else ["-b", str(max(int(ub), 2048))])
            eff = ran_ub(int(ub), user_b or max(int(ub), 2048), ctx)
            say(f"moe-cache: micro-batch -ub {ub} (prompt processing; --ub N to change)" + (f"; llama.cpp runs -ub {eff} (capped by your {b_src} {user_b}" if user_b and eff == user_b and eff < int(ub)
                else f"; llama.cpp runs -ub {eff} (capped by the context size" if eff < int(ub) else "") + (")" if eff < int(ub) else ""))
    # without a GPU cache, take the static expert layers from the same decision as the micro-batch (the planner alone assumes a small compute
    # buffer and fills the card, so the long-prompt GPU block found no room next to -ub 2048: Flash-Next prefill 18 instead of 50+ tok/s)
    no_vram = bool(tuned) and any("no GPU memory information" in w for w in tuned.get("why", []))   # e.g. an integrated GPU: all experts stay on the CPU (tune says 999)
    if gcache == "off" and ncmoe_user is None and tuned is None and ncmoe != "999":
        say("moe-cache: the GPU plan could not be made (model header or GPU memory unreadable): all experts stay on the CPU")
        ncmoe = "999"
    if gcache == "off" and ncmoe_user is None and tuned:
        # the one placement function (planner map fix 1): its answer always wins; the old shortcut kept planner/plan.py's 0 ("every expert fits") without checking
        ncmoe = str(tuned["n_cpu_moe"])
        if not kv_q8 and not a.fast and not kv_user_set(extra):
            # the hint is about an f16 KV cache the launcher chose: your own -ctk / -ctv (or LLAMA_ARG_CACHE_TYPE_K / _V) win over --fast=kv; one rule with the dense path (kv_user_set)
            try:
                from gguf_plan import fast_kv_hint, plan_free_bytes
                # LAUNCHER-1182 (b)+(c): the same free figure as the plan (plan_vram_bytes, the measured room when it is the smaller one, the projector's share off), through the one shared calculation
                h = fast_kv_hint(model, ctx, free=plan_free_bytes(plan_vram_bytes(a, machine), getattr(a, "room_gib", None) if a.vram else None, (mm_bytes + MMPROJ_VRAM_HEADROOM) if mm_bytes else 0)[0], ub=int(ub) if (ub or "").isdigit() else None, fit_params=plan_fit_params(ls),
                                 **({"reserve_gb": a.gpu_margin * 2**30 / 1e9} if a.gpu_margin is not None else ({"reserve_gb": desk_kw} if desk_kw else {})))
                if h:
                    say("moe-cache: " + h)
            except Exception:
                pass
    # MTP's draft context needs GPU memory next to the layers; with more expert layers on the GPU than planned, llama.cpp over-commits the card
    # (it logs "failed to fit params to free device memory") and on Windows the spill then starves host memory: GGML_ASSERT(ctx->mem_buffer != NULL)
    # while creating the draft context (GLM on the PC, 41 and 43 CPU layers with MTP; the planned 45 loads, RESULTS 62). Same warning on Linux.
    if (ncmoe_user or "").isdigit() and not getattr(a, "floor_offset", None) and tuned and not no_vram and gcache == "off" and mtp_in_args(extra) and int(ncmoe_user) < int(tuned["n_cpu_moe"]) < 999:
        say(f"moe-cache: WARNING: --n-cpu-moe {ncmoe_user} puts more expert layers on the GPU than planned ({tuned['n_cpu_moe']}) while MTP is on: "
            "MTP's draft context needs GPU memory too, and llama-server may abort at load (seen on GLM: GGML_ASSERT(ctx->mem_buffer != NULL)). "
            f"Use --n-cpu-moe {tuned['n_cpu_moe']} or more, or --no-mtp", err=True)
    return ub, ncmoe, no_vram


LOOP_OP_OFFLOAD_BUILD = 12642     # first llama.cpp release with PR 32807 (commit 5bacb7c = b12642, checked with the GitHub compare API 2026-11-23): before it, op-offload on a
                                  # looped model gives NaN / '!!!!' (INKLING-1250, upstream 32807 thread)
LOOP_UBS = (512, 256, 128)        # micro-batches tried for a looped model, largest first; 128 is the floor (the old fixed rule)
LOOP_RULE_UB = 128                # the looped-model rule's -ub without MOE_CACHE_LOOP_FIT (inkling_loop_stage), which the planner plans at (LAUNCHER-1303)
# PATCH-1336 (2026-12-03): llama.cpp's compact attention bias (#32740 op, #33053 Inkling graph, #33063 CUDA/HIP FA, #32898 Vulkan FA; the last one first in b12809) replaces the dense
# n_kv x n_tokens x n_head F32 bias, so a looped model no longer needs the small -ub. OPT-IN (MOE_CACHE_LOOP_UB=compact) until the PC pair passes and the owner makes it the default (R1).
LOOP_COMPACT_BIAS_BUILD = 12931   # the LOWEST build this was run on (the pin, laptop kill test); b12809..b12930 have the code but were never run here (R21 finding 4)
LOOP_COMPACT_MAX_UB = 1024        # the largest -ub measured with the compact bias (laptop RTX 4060 Vulkan, Inkling Q2_K_XL, 32k/64k, PATCH-1336 kill test; forecast). R19: never above it
LOOP_MAX_TENSOR_GIB = 2.0         # one bias tensor (ctx x ub x n_head x 4 B) must stay under this: Vulkan drivers often cap one allocation at 2-4 GiB (assumed, not read from the device)
# R19 source label (TOOLS-1309 c): this is an assumed constant (the low end of the 2-4 GiB range drivers are known to use, nothing measured on any device; maxMemoryAllocationSize is not queried),
# not a run-time input. Wherever the plan prints the cap it says so (LOOP_MAX_TENSOR_SRC)
LOOP_MAX_TENSOR_SRC = "our constant, assumed: low end of the 2-4 GiB Vulkan single-allocation range, not read from the device"

LOOP_KNOWN_ARCHS = ("inkling2_loop",)   # where the bias formula, the NaN rule and PR 32704 were seen; any other looped arch gets them as "assumed from Inkling 2" (printed)
_LS_BUILD = {}
_LS_BUILD_TEXT = {}     # the build line of each server (once per plan, see ls_build_cached)


def ls_build_cached(ls):
    """ls_build, asked once per llama-server path (it runs `--version`, up to 20 s)."""
    if ls not in _LS_BUILD:
        _LS_BUILD[ls] = ls_build(ls)
        note = ls_build_note(ls) if ls in _LS_BUILD_SRC else ""
        if note:            # critic b0985538 L4: said once for the server this start uses, so every rule that reads the number (looped -ub, LOOP_FIT, hybrid CUDA) has its source
            b = _LS_BUILD[ls]
            _LS_BUILD_TEXT[ls] = f"moe-cache: llama-server build {'b' + str(b) if b else 'unknown'}{note}"
            if not getattr(_TL, "plan_root", None):
                say(_LS_BUILD_TEXT[ls])                  # asked outside a plan: said once, as before
    root = getattr(_TL, "plan_root", None)
    if root and ls in _LS_BUILD_TEXT and ls not in root[2]:
        # inside a plan: once per plan, into the outermost plan's own lines, printed if that plan prints; a first ask in a quiet sub-plan (the floor's twin, its
        # re-plans) no longer loses it, and a second plan in one process (--plan-json after --dry-run in the tests) has it too (LAUNCHER-1728 1a)
        root[2].add(ls)
        root[0].append((_LS_BUILD_TEXT[ls], False))
        if not root[1]:
            print(_LS_BUILD_TEXT[ls], flush=True)
    return _LS_BUILD[ls]


def loop_meta(model):
    """(arch, n_layers, loop_start, loop_end, loop_count, n_head) of a looped model: any architecture whose GGUF header carries <arch>.loop.start / .loop.end / .loop.count
    with count > 1 and a range inside the layers (Inkling 2 Mini today: inkling2_loop, 6..18 x 3). None for every other model or an unreadable header. Nothing is keyed
    on a model or architecture name (owner 2026-11-23: more looped models are coming)."""
    try:
        from gguf_plan import read_meta
        m = read_meta(model_parts(model)[0])
        arch = m.get("general.architecture") or ""
        if not arch or arch + ".loop.count" not in m:
            return None
        n_l, ls_, le_, cnt = int(m[arch + ".block_count"]), int(m[arch + ".loop.start"]), int(m[arch + ".loop.end"]), int(m[arch + ".loop.count"])
        if cnt <= 1 or not 0 <= ls_ < le_ <= n_l:
            return None
        h = m.get(arch + ".attention.head_count")
        n_head = max(int(x) for x in h) if isinstance(h, (list, tuple)) and h else int(h or 0)
        return arch, n_l, ls_, le_, cnt, n_head
    except Exception:
        return None


def loop_first_order(n_l, ls_, le_):
    """Layer order for putting weights in RAM on a looped model: the once-used layers first (from the back), then the loop layers (from the back), so the layers that run
    loop.count times per token stay on the GPU longest. Used for a dense looped model's FFN weights (dense_ffn_override); MoE experts keep inkling_loop_stage's own order
    (once-used from the front), unchanged since it was measured (1.40x, laptop)."""
    once = [i for i in range(n_l - 1, -1, -1) if not ls_ <= i < le_]
    return once + list(range(le_ - 1, ls_ - 1, -1))


RECURRENT_KEYS = (".ssm.inner_size", ".full_attention_interval", ".shortconv.l_cache", ".wkv.head_size")


def model_type(model):
    """The model's type, read ONCE from the GGUF header (engine-review-2 2026-11-23, R19): dense or MoE (expert tensors in the layout), looped (loop_meta), recurrent or
    conv state (one of RECURRENT_KEYS present), an MTP head (blk.N.nextn.* with experts). -> dict(dense, n_layers, loop, recurrent_key, mtp_blocks, line) or None when the header
    cannot be read. `line` is the one plan line, with its source."""
    try:
        planner_path()
        from gguf_plan import model_layout, read_meta
        lay = model_layout(model)
        m = read_meta(model_parts(model)[0])
    except Exception:
        return None
    dense = not lay["n_layers"] or not lay["expert_bytes_per_layer"]
    arch = m.get("general.architecture") or "?"
    lm = loop_meta(model)
    rec = next((arch + k for k in RECURRENT_KEYS if arch + k in m), None)
    n_l = int(m.get(arch + ".block_count") or lay["n_layers"] or 0)
    mtp_n = lay.get("mtp_head_blocks", 0)
    if not mtp_n:
        try:            # LAUNCHER-1641 / TOOLS-1642 item 7: a dense model's head has no experts, so count blk.N.nextn.* blocks too
            from gguf_plan import mtp_layers
            mtp_n = mtp_layers(model)[0] or lay.get("mtp_blocks", 0)
        except Exception:
            mtp_n = lay.get("mtp_blocks", 0)
    parts = [f"{'dense' if dense else 'MoE'} ({n_l} layers{'' if dense else ', ' + str(lay['n_layers']) + ' with experts'})",
             f"looped: layers {lm[2]}-{lm[3] - 1} x{lm[4]}" if lm else "looped: no",
             f"recurrent/conv state: yes ({rec})" if rec else "recurrent/conv state: no",
             (f"MTP head: {mtp_n} block(s)" if mtp_n else "MTP head: none")]
    return {"dense": dense, "n_layers": n_l, "loop": lm, "recurrent_key": rec, "mtp_blocks": lay.get("mtp_blocks", 0), "mtp_head_blocks": mtp_n,
            "line": f"moe-cache: model type: arch {arch}, " + ", ".join(parts) + " (source: the GGUF header: tensor layout and " + (f"{arch}.loop.*" if lm else "metadata") + " keys)"}


def loop_compute_mib(ctx, ub, n_head, staged_bytes):
    """Our estimate (errs high) of the GPU compute buffer of a looped model at this context and micro-batch, without llama.cpp's compact bias (PR 32740 is not in b12669 and older; on b12931+ MOE_CACHE_LOOP_UB=compact plans with gguf_plan.loop_compact_mib instead):
    the relative-position bias is a dense n_kv x n_tokens x n_head F32 tensor and two of them are alive at once (2 x 32768 x 512 x 24 x 4 B = 3 GiB vs 2.8 GiB measured at
    32k -ub 512, INKLING-1243, laptop), plus the normal-model buffer at -ub 512 from our table, plus what op-offload stages (staged_bytes)."""
    from gguf_plan import loop_base_mib
    return 2 * ctx * ub * max(n_head, 1) * 4 / 1048576 + loop_base_mib(ctx, ub) + staged_bytes / 1048576


LOOP_COMPACT_DEFAULT_ON = True    # DEFAULTS-1613 (owner 2026-12-21: every built speed feature on for users): MOE_CACHE_LOOP_UB=compact is the default wherever its own check passes (was opt-in until the PC pair);
                                  # MOE_CACHE_LOOP_UB=dense, --exact or --cpu-only turn it off. Where the stock-engine compact default (loop_default_on) applies, that rule plans first


def loop_compact_switch():
    """-> (on, asked): MOE_CACHE_LOOP_UB=compact asks for it; unset = LOOP_COMPACT_DEFAULT_ON; any other value (dense) = off."""
    v = os.environ.get("MOE_CACHE_LOOP_UB", "").strip().lower()
    return (v == "compact" or (not v and LOOP_COMPACT_DEFAULT_ON)), v == "compact"


def loop_compact_ub(a, ls, extra=None, lm=None):
    """PATCH-1336: (on, why) for the compact-bias micro-batch rule. On with MOE_CACHE_LOOP_UB=compact or, since DEFAULTS-1613, by default (MOE_CACHE_LOOP_UB=dense = off), flash attention not off, a llama-server build >= LOOP_COMPACT_BIAS_BUILD (`--version`,
    read at run time) and a Vulkan device listing (`--list-devices`). R19 scope: only Vulkan was measured (laptop kill test); CUDA also has the indexed bias in that build
    but was never run with it, so a CUDA-only listing keeps the dense-bias rule (critic 945089f8 finding 3). why = the plan line's source, None when the switch is not set. Cached on `a` (the planner and the stage ask it)."""
    if getattr(a, "_loop_compact", None) is not None:
        return a._loop_compact
    r = (False, None)
    want, asked = loop_compact_switch()
    if want and not (getattr(a, "exact", False) or getattr(a, "cpu_only", False)):
        build = ls_build_cached(ls) if ls else None
        if not build or build < LOOP_COMPACT_BIAS_BUILD:
            r = (False, (f"llama-server build {build}" if build else "llama-server build unknown") + f" is older than b{LOOP_COMPACT_BIAS_BUILD}, the first build the compact bias was run on: the dense-bias rule stays")
            if not build and not asked and getattr(a, "vulkan_listing", False) and lm and lm[0] in LOOP_KNOWN_ARCHS:     # LAUNCHER-1646: never a silent fallback
                say("moe-cache: looped model: the compact-bias micro-batch needs llama.cpp b" + str(LOOP_COMPACT_BIAS_BUILD) + "+, and this llama-server's build is unknown"
                    + ls_build_note(ls) + f"; the older dense-bias rule (-ub {LOOP_RULE_UB}, slower prompts) stays")
        elif not getattr(a, "vulkan_listing", False):
            r = (False, "the device list shows no Vulkan device; the compact bias was measured only on Vulkan (CUDA: not measured): the dense-bias rule stays")
        elif not asked and (flash_attn_off(extra or []) or getattr(a, "fa_off", False)):
            r = (False, None)          # the compact bias exists only inside flash attention
        elif not asked and not (lm and lm[0] in LOOP_KNOWN_ARCHS):
            r = (False, None)          # llama.cpp builds the compact bias in the Inkling 2 graph (#33053); another looped architecture may still build the dense one
        elif not asked and (loop_fit_on() or not loop_compact_sizing_on() or getattr(a, "loop_ub_over", False)
                            or (str(getattr(a, "ub", "auto")).isdigit() and int(a.ub) > LOOP_COMPACT_MAX_UB)):       # loop_ub_over: your -ub after -- (extra here may hold the launcher's own -ub)
            r = (False, None)          # their own rules (MOE_CACHE_LOOP_FIT, MOE_CACHE_LOOP_COMPACT_SIZING=0), or your -ub above the largest measured (no compact figure there)
        else:
            r = (True, ("MOE_CACHE_LOOP_UB=compact" if asked else "the compact-bias micro-batch (on by default, MOE_CACHE_LOOP_UB=dense turns it off; measured on one laptop only, forecast)")
                       + f" and llama-server b{build}{ls_build_note(ls)} has the compact attention bias (llama.cpp #32740/#33053, in flash attention on "
                       f"Vulkan), so no dense bias buffer: the planner's -ub, at most {LOOP_COMPACT_MAX_UB} (the largest measured, laptop forecast)")
        if not asked and not r[0]:
            r = (False, None)          # the default that does not apply here says nothing (CUDA, an older build): the old rule stays, as before
    a._loop_compact = r
    return r


def loop_autotune_locks(a):
    """The dims the auto-tuner leaves alone for a looped model (printed in its 'left alone' line). loop-speed-1 critic: -ub and placement of the compact-bias default and
    MOE_CACHE_LOOP_FIT come from the bias estimate (the probe's short prompt never sees the bias); with the -ub 256 step that keeps -ub at 256, where the plan was checked.
    INKLING-1250 (critic d14a8412 M4): the plugin path's compact sizing plans the compute buffer at -ub 128 only, so a -ub 256 probe (r3b's 'ub256' candidate) would need
    about twice that buffer, which the plan did not keep: -ub is locked there too."""
    out = {}
    if getattr(a, "loop_locked", False):
        out["ub"] = "set by the looped-model rule (relative-position bias)" + (f"; the -ub {a.loop_ub_step} step" if getattr(a, "loop_ub_step", None) else "")
        out["ncmoe"] = "set by the looped-model rule (placement)"
    elif getattr(a, "loop_rule_compact", False):
        out["ub"] = f"set by the looped-model rule: the plan sized the compact-bias compute buffer at -ub {LOOP_RULE_UB} only (MOE_CACHE_LOOP_COMPACT_SIZING=0 for the old sizing)"
    return out


def loop_compact_sizing_on():
    """INKLING-1250 (main38 12-11): the compact-bias sizing of the plugin path's old looped rule (loop_rule_compact); MOE_CACHE_LOOP_COMPACT_SIZING=0/false/no/off turns it off."""
    return os.environ.get("MOE_CACHE_LOOP_COMPACT_SIZING", "").strip().lower() not in ("0", "false", "no", "off")


def loop_rule_compact_why(a, extra, ls, lm, over_ok=False):
    """(on, why_off): on = loop_rule_compact. why_off names the switch that kept the old dense-bias sizing when the hardware scope holds (a known looped arch on a Vulkan
    llama-server >= LOOP_COMPACT_BIAS_BUILD), else None (out of scope: nothing to say). INKLING-1250 critic d14a8412 (R22): the skip is printed, not silent."""
    if not lm or lm[0] not in LOOP_KNOWN_ARCHS or not getattr(a, "vulkan_listing", False):
        return False, None
    build = ls_build_cached(ls) if ls else None
    if not (build and build >= LOOP_COMPACT_BIAS_BUILD):
        return False, None
    mine = str(getattr(a, "ub", "auto"))
    for cond, why in ((getattr(a, "exact", False), "--exact"), (getattr(a, "cpu_only", False), "--cpu-only"), (loop_fit_on(), "MOE_CACHE_LOOP_FIT=1"),
                      (os.environ.get("MOE_CACHE_LOOP_UB", "").strip(), "MOE_CACHE_LOOP_UB is set"), (flash_attn_off(extra), "flash attention is off (the compact bias exists only inside it)"),
                      (not loop_compact_sizing_on(), "MOE_CACHE_LOOP_COMPACT_SIZING=0"),
                      ((not over_ok) and (getattr(a, "loop_ub_over", False) or (mine.isdigit() and int(mine) > LOOP_COMPACT_MAX_UB)), f"your -ub is above {LOOP_COMPACT_MAX_UB} (no compact figure there)")):
        if cond:
            return False, why
    return True, None


def loop_rule_compact(a, extra, ls, lm):
    """INKLING-1250 (12-11, review F9): the old looped-model rule (-ub LOOP_RULE_UB, the plugin engine) on a llama-server that builds the compact relative-position bias: a
    Vulkan listing, build >= LOOP_COMPACT_BIAS_BUILD, flash attention not off, a known looped architecture. Not with --exact, --cpu-only, MOE_CACHE_LOOP_FIT, MOE_CACHE_LOOP_UB
    or MOE_CACHE_LOOP_COMPACT_SIZING=0 (their own rules), and not for a -ub of yours above LOOP_COMPACT_MAX_UB (no compact figure there)."""
    return loop_rule_compact_why(a, extra, ls, lm)[0]


LOOP_DEFAULT_UB = 512             # INKLING-1250 (2026-12-05): the micro-batch of the compact-bias default. PC RX 9070 XT, Inkling 2 Mini UD-IQ4_XS 64k, b12969, screen: -ub 1024 +
                                  # op-offload prompt 3.3x, decode -3.25 % (one more CPU layer), forecast; 512 keeps the compute buffer under the old plan's


def flash_attn_off(extra):
    """Your own flags after `--` that switch flash attention off (the compact bias exists only inside llama.cpp's flash attention)."""
    return fa_value(extra) in ("off", "0", "false", "disabled")


def loop_default_on(a, extra, model, ls, stock):
    """INKLING-1250 (2026-12-05): the default for a looped model of a known architecture on the stock engine, a Vulkan llama-server of build >= LOOP_COMPACT_BIAS_BUILD with flash
    attention on: llama.cpp builds the compact relative-position bias there, so the plan is made for it (-ub LOOP_DEFAULT_UB), op-offload is on with room for its copies, and the
    auto-tuner leaves -ub and the placement alone. R19: only the measured scope. Off: --exact, --cpu-only, MOE_CACHE_LOOP_UB (dense = the old rule, compact = the earlier
    opt-in), MOE_CACHE_LOOP_FIT, your own -ub above LOOP_COMPACT_MAX_UB (the plan reserves no room for op-offload's copies there), any other backend, engine, architecture or build."""
    if getattr(a, "exact", False) or getattr(a, "cpu_only", False) or not stock or loop_fit_on() or os.environ.get("MOE_CACHE_LOOP_UB", "").strip() or flash_attn_off(extra):
        return False
    mine = str(getattr(a, "ub", "auto"))
    if getattr(a, "loop_ub_over", False) or (mine.isdigit() and int(mine) > LOOP_COMPACT_MAX_UB):
        return False
    if not getattr(a, "vulkan_listing", False):
        return False
    mt = getattr(a, "model_type", None)
    lm = mt.get("loop") if isinstance(mt, dict) else loop_meta(model)
    if not lm or lm[0] not in LOOP_KNOWN_ARCHS or (isinstance(mt, dict) and mt.get("dense")):
        return False
    build = ls_build_cached(ls) if ls else None
    return bool(build and build >= LOOP_COMPACT_BIAS_BUILD)


LOOP_SWITCH_MAX_CTX = 65536   # INKLING-1250: up to the context measured at PC 64k: no loop layer on the CPU
LOOP_SWITCH_WIDE_CTX = 131072     # INKLING-1250, 128k scope (PC A B B A 2026-12-06): above 64k and up to here only the measured layout (loop_wide_layout)
LOOP_WIDE_ARCHS = ("inkling2_loop",)   # the only architecture the wide tier was run on: no "assumed" ones here (R19)


def loop_wide_ctx(ctx):
    """A context above the 64k tier and inside the 128k one."""
    return str(ctx or "").isdigit() and LOOP_SWITCH_MAX_CTX < int(ctx) <= LOOP_SWITCH_WIDE_CTX


def loop_wide_layout(n_layers, loop_start, loop_end):
    """INKLING-1250 (128k): the CPU expert layers of the measured run (PC, Inkling 2 Mini at 131072: 0-7,18-23): every once-used layer and the first two loop layers."""
    return sorted([i for i in range(n_layers) if not loop_start <= i < loop_end] + [loop_start, loop_start + 1])


def loop_stage_headroom(tuned, free_mib, source, expert_bytes, cpu_layers, loop_range, fit=False):
    """INKLING-1250 (128k): may op-offload run on this layout although the plan kept no room for its copies? Run-time figures only (R19): the planner's free GPU figure minus
    the plan's GPU total (weights, KV, compute buffer, overhead from the plan's own inputs, plus the experts of every layer not on the CPU) must be at least the largest
    CPU-held layer's experts (the copy, sized as the planner sizes it) plus the memory the plan keeps free for other programs: what the measured run had. The launcher's other
    staging estimate (inkling_loop_stage) counts every CPU-held loop layer's experts together; in the measured layout the bar above is larger than that sum too (668 + 477 =
    1145 MiB against 547 + 547 = 1094 MiB on Inkling 2 Mini), and the line says which way it is. Evidence for the copy's size (owner-approved decision, main38 12-06): measured on our test PC (A B B A records): the GPU held 13251 MiB (adapter peak 14380 minus 1129 idle) against the plan's 12708 MiB, i.e. about 543 MiB beyond the plan, copies and any estimate error together, under the 668 MiB this bar reserves; the 1094 MiB figure counts both loop layers, errs high and was never measured. Returns
    (ok, the sum in words); a missing figure is a no."""
    rows = {r.get("setting"): r.get("value") for r in (tuned or {}).get("inputs", [])}
    keys = ("gpu_weights_mib", "gpu_kv_mib", "gpu_compute_mib", "gpu_overhead_mib", "gpu_reserve_mib")
    if not free_mib or not expert_bytes or not cpu_layers or any(i not in expert_bytes for i in cpu_layers) or any(not isinstance(rows.get(k), (int, float)) for k in keys):
        return False, "the planner's free GPU figure or the plan's GPU sizes are not known"
    draft = rows.get("mtp_draft_mib") if isinstance(rows.get("mtp_draft_mib"), (int, float)) else 0      # not on today's looped model; counted if a plan ever has it
    total = sum(rows[k] for k in keys[:4]) + draft + sum(b for i, b in expert_bytes.items() if i not in cpu_layers) / 2**20
    copy, keep = max(expert_bytes[i] for i in cpu_layers) / 2**20, rows["gpu_reserve_mib"]
    both = sum(expert_bytes[i] for i in cpu_layers if loop_range[0] <= i < loop_range[1]) / 2**20
    left = free_mib - total
    if fit:
        # INKLING-1250 critic m-4 (12-11): with the compute buffer sized by the PC fit of its recorded loads (gguf_plan.loop_compact_fit_mib) the plan of the measured run is
        # 12087 MiB, not 12708: the GPU then held about 1164 MiB beyond the plan (13251), more than the largest layer's 668. The 543 MiB above was measured against a compute
        # buffer counted 2.2-4.7x too high. What the run held beyond the plan matches op-offload copying the experts of BOTH CPU-held loop layers (1094 MiB, PR 32807 copies every
        # expert of a host weight shared by several nodes), so the bar counts both, plus the plan's reserve for other programs.
        need = max(copy, both) + keep
        text = (f"free GPU figure {free_mib:.0f} MiB ({source or 'source not recorded'}) minus the plan's GPU total {total:.0f} MiB (planner: weights, KV, compute buffer by our "
                f"PC's fit of its recorded loads, overhead, experts on the GPU" + (f", a {draft:.0f} MiB MTP draft" if draft else "") + f") leaves {left:.0f} MiB; needed: "
                f"{max(copy, both):.0f} MiB (the experts of both CPU-held loop layers, which op-offload copies, file header) + {keep:.0f} MiB (the plan's reserve for other "
                f"programs) = {need:.0f} MiB; on our test PC the GPU held about 1164 MiB more than this plan's sizing during the measured run (13251 against 12087 MiB, 13.57 GiB room)")
        return left >= need, text
    text = (f"free GPU figure {free_mib:.0f} MiB ({source or 'source not recorded'}) minus the plan's GPU total {total:.0f} MiB (planner: weights, KV, compute buffer, "
            f"overhead, experts on the GPU" + (f", a {draft:.0f} MiB MTP draft" if draft else "") + f") leaves {left:.0f} MiB; needed: {copy:.0f} MiB (the largest CPU-held "
            f"layer's experts, file header) + {keep:.0f} MiB (the plan's reserve for other programs) = {copy + keep:.0f} MiB")
    text += (f", {'which also covers' if copy + keep >= both else 'which is less than'} the experts of both CPU-held loop layers together ({both:.0f} MiB, an estimate that errs high, never measured); "
             "on our test PC the GPU held about 543 MiB more than the plan during the measured run (copies and estimate error together; 13251 against 12708 MiB), under the " + f"{copy:.0f} MiB reserved here")
    return left >= copy + keep, text


def loop_keeps_stock(a, extra, model, ls, listing, machine, ctx=None):
    """INKLING-1250 (PC 2026-12-05, RX 9070 XT 16 GB, Inkling 2 Mini UD-IQ4_XS, 64k 6-turn, patched kit 4953f51f, warm start then A B B A, n=2 = forecast): a looped model that fits
    in RAM went to the plugin's executor (plugin_for_partial_offload), where the compact-bias default (loop_default_on) never applies: -ub 256, 13 CPU layers, no op-offload,
    386.5 / 31.62 tok/s. Plain llama-server with the default: -ub 512, op-offload, 10 CPU layers, 763.9 / 36.20 (prompt +97.7 %, decode +14.5 %). So a looped model whose
    default applies on the stock engine stays on the stock engine. Only reached when the model fits in RAM (the caller's stock decision); --always-plugin, --exact,
    MOE_CACHE_LOOP_UB and every other case outside loop_default_on keep the old engine choice."""
    if not getattr(a, "loop_armed", False):
        return False                               # only inside _loop_switch_plan's checked pass (fail closed: a direct call or an unchecked path keeps the old choice)
    if getattr(a, "long_prompt", False) or prompt_offload_wanted(os.environ.get("MOE_CACHE_PROMPT_OFFLOAD")):
        a.loop_switch_why = "your --long-prompt / MOE_CACHE_PROMPT_OFFLOAD asks for the plugin's prompt paths"
        return False                               # your --long-prompt / prompt offload asks for the plugin's prompt paths: the old engine choice
    own = ("--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe", "-ot", "--override-tensor")
    if str(getattr(a, "gpu_cache", "") or "") not in ("", "auto") or getattr(a, "n_cpu_moe", None) or any(x in own or x.startswith(tuple(o + "=" for o in own)) for x in extra):
        a.loop_switch_why = "your --gpu-cache, --n-cpu-moe or -ot: not the measured placement"
        return False                               # critic c6755b25 N3/N4: your --gpu-cache, --n-cpu-moe or -ot: not the measured placement, the old engine choice
    if not loop_meta(model) or getattr(a, "multi_gpu", False) or getattr(a, "loop_no_switch", False):
        a.loop_switch_why = "--multi-gpu (one GPU was measured)" if getattr(a, "multi_gpu", False) else "not a looped model here"
        return False                               # --multi-gpu: not the measured scope (one GPU); loop_no_switch: _loop_switch_plan found the stock plan outside it
    if not str(ctx or "").isdigit() or int(ctx) > LOOP_SWITCH_WIDE_CTX:
        a.loop_switch_why = f"context {ctx} is above the measured {LOOP_SWITCH_WIDE_CTX}"
        return False                               # above 64k the checked pass decides: only the measured 128k placement keeps the switch
    ub_asked = a.ub if str(getattr(a, "ub", "auto")) != "auto" else arg_after(extra, "-ub", "--ubatch-size")
    a.loop_ub_over = str(ub_asked or "").isdigit() and int(ub_asked) > LOOP_COMPACT_MAX_UB      # the same rule tune_launch applies later (critic c6bcca23: stale here before)
    try:
        dl = listing if listing is not None else machine.list_devices(ls)
    except Exception:
        a.loop_switch_why = "the llama-server device list could not be read"
        return False
    a.vulkan_listing = vulkan_listing(dl)          # set again after the memory stage from the same listing
    if not loop_default_on(a, extra, model, ls, True):
        a.loop_switch_why = ("the compact-bias default does not apply (needs a Vulkan llama-server of b" + str(LOOP_COMPACT_BIAS_BUILD) + "+ with flash attention on, a known looped "
                             "architecture, and no --exact, --cpu-only, MOE_CACHE_LOOP_UB, MOE_CACHE_LOOP_FIT or -ub of yours above " + str(LOOP_COMPACT_MAX_UB) + ")")
        return False
    a.loop_switched = True                     # the line is printed by _loop_switch_plan after the plan, with the real -ub, only when the switch is kept
    return True


def loop_stage_bytes(model):
    """The bytes op-offload copies to the GPU while only once-used layers are on the CPU: the largest once-used layer's experts (file header). 0 when unreadable."""
    lm = loop_meta(model)
    if not lm:
        return 0
    try:
        from gguf_plan import model_layout
        by = model_layout(model_parts(model)[0]).get("expert_bytes_by_layer") or {}
    except Exception:
        return 0
    return max((b for i, b in by.items() if not lm[2] <= i < lm[3]), default=0)


def loop_fit_on():
    """MOE_CACHE_LOOP_FIT=1/true/yes/on: the opt-in looped-model fit (op-offload by build, -ub sized to the budget, decisions at nothing-on-the-CPU and dense placements)."""
    return os.environ.get("MOE_CACHE_LOOP_FIT", "").strip().lower() in ("1", "true", "yes", "on")


def _cap_skip(ctx_n, pick, n_head, st, ub, fits):
    """TOOLS-1309 (critic): the plan line names the assumed per-tensor cap when it is what kept a larger -ub out."""
    big = [u for u in LOOP_UBS if pick < u <= int(ub) and not loop_tensor_ok(ctx_n, u, n_head) and fits(u, st, cap=False)]
    return (f"; -ub {big[0]} was skipped: its bias tensor passes the {LOOP_MAX_TENSOR_GIB:g} GiB per-tensor cap ({LOOP_MAX_TENSOR_SRC})") if big else ""


def loop_tensor_ok(ctx, ub, n_head):
    """One bias tensor under LOOP_MAX_TENSOR_GIB."""
    return ctx * ub * max(n_head, 1) * 4 <= LOOP_MAX_TENSOR_GIB * 2**30


def inkling_loop_stage(a, extra, model, ub, ncmoe, ncmoe_user, stock, ctx=None, tuned=None, ls=None, dense=False):
    """INKLING-SUPPORT-1 (2026-11-21), LOOP-SPEED-1 (2026-11-23): looped models (any arch with <arch>.loop.count > 1 in the GGUF; Inkling 2 Mini today) run their middle
    layers loop.start..loop.end-1 loop.count times with the SAME weights. Three launch choices differ from a normal model:
      1. placement (MoE with experts on the CPU): --n-cpu-moe fills from layer 0, but a loop layer's experts are read loop.count times per token. The CPU side takes the
         once-used layers first (0..start-1, end..n-1), then loop layers from the front: same GPU bytes, bench decode 27.9 vs 20.0 tok/s (laptop RTX 4060, Q2_K_XL, 1.40x,
         5 valid runs vs 7, forecast). A dense looped model gets the same order for its FFN weights in dense_ffn_override (built, not measured: no such model yet).
      2. op-offload (prompt batches of CPU-held weights computed on the GPU): the old rule stands by default (--no-op-offload when anything is on the CPU). With
         MOE_CACHE_LOOP_FIT=1 (opt-in until the PC run): ON when llama-server contains PR 32807 (build >= 12642; the bundled b12969 does), OFF for an older or unknown build, where it gives NaN. Without it the CPU computes the prompt for every CPU-held expert layer: laptop 64k
         prefill 77.7 tok/s off (-ub 128) vs 328 on (-ub 256, 1 loop layer on the CPU; Q2_K_XL, n=1, forecast, a build with the compact bias). NOT YET MEASURED ON THE PC
         (item P1, loop-speed-1). MOE_CACHE_INKLING_OP_OFFLOAD=1 / =0 forces it on / off. Not decided when nothing is on the CPU (--n-cpu-moe 0).
      3. micro-batch, at ANY placement (all on the GPU too): the relative-position bias is dense on Vulkan (PC buffer lines); on CUDA it was not seen dense in one laptop run
         (n=1, 4k, -ub 2048, -fa on, pinprep b12642), not checked on the bundled build. Dense it is an n_kv x n_tokens x n_head F32 tensor (loop_compute_mib; 2 x 65536 x 2048 x
         24 x 4 B = 24 GiB at 64k -ub 2048). The largest of -ub 512 / 256 / 128 whose estimate, with what op-offload stages, fits in the compute buffer the planner reserved
         for its own micro-batch (tuned["compute_mib"]); 128 when nothing fits or there is no plan. If even -ub 128 does not fit with op-offload's staging, op-offload stays off.
    Not touched: --exact, --cpu-only, the 999 cache placeholder (except a forced MOE_CACHE_INKLING_OP_OFFLOAD=0), a placement or batch you chose yourself (--n-cpu-moe, -ot, --ub, -ub,
    --no-op-offload after --); your own -ot at --n-cpu-moe 0 still gets --no-op-offload and the -ub rule. Returns (ub, ncmoe)."""
    if a.exact or a.cpu_only:
        return ub, ncmoe
    # OPT-IN until the PC run P1 (loop-speed-1 critic, R19): MOE_CACHE_LOOP_FIT=1 turns on op-offload by build and the -ub fit; without it the old rule holds
    # (--no-op-offload, -ub 128, loop-aware -ot when experts are on the CPU). Nothing on the CPU (ncmoe 0), a dense looped model and the 999 cache placeholder are NOT decided
    # without MOE_CACHE_LOOP_FIT=1: with no env set the plan is exactly 9114606's (owner 2026-11-23, main24).
    fit_on = loop_fit_on()
    mt = getattr(a, "model_type", None)
    lm = mt.get("loop") if isinstance(mt, dict) else loop_meta(model)
    if not lm:
        return ub, ncmoe
    a.loop_min_batch = None                       # reset: this stage may run again for the same `a`
    if (ncmoe or "") == "999":
        if os.environ.get("MOE_CACHE_INKLING_OP_OFFLOAD", "").strip().lower() in ("0", "false", "no", "off") and not any(x in ("--no-op-offload", "-nopo") for x in extra):
            extra.append("--no-op-offload")       # a forced off is honoured here too (documented: 0 = always add it)
        return ub, ncmoe                          # loop-speed-2 critic: 999 is the placeholder the GPU-cache stage (gpu_cache_stage) still resolves (after this stage unless MOE_CACHE_LOOP_FIT=1); deciding here changed unmeasured picks (CUDA cache path: -ub 2048 + op-offload on -> 128 + off). Old behaviour kept until measured.
    dflt = not dense and loop_default_on(a, extra, model, ls, stock)      # INKLING-1250: compact bias, -ub LOOP_DEFAULT_UB, op-offload on
    if dflt:
        a.loop_locked = True                      # -ub and placement come from the plan's buffer sizes; the tuner's short probe changed nothing here and cost 139 s (PC 12-05)
    if not fit_on and (dense or not (ncmoe or "").isdigit() or ncmoe == "0"):
        return ub, ncmoe                          # owner 2026-11-23 (main24): with no env set the plan is exactly 9114606's; nothing on the CPU / dense is decided only with MOE_CACHE_LOOP_FIT=1 (the PC window decides it)
    arch, n_l, ls_, le_, cnt, n_head = lm
    a.loop_locked = fit_on or dflt                # autotune lock: MOE_CACHE_LOOP_FIT=1 or the compact-bias default
    assumed = "" if arch in LOOP_KNOWN_ARCHS else f" (assumed from Inkling 2: {arch} was never run here)"
    say("moe-cache: note: this model needs a llama.cpp that contains PR 32704 (commit 690b87d; the bundled build b12969 has it); a llama-server from before it answers '!!!!', then use one built with it (LLAMA_SERVER=...)" + assumed)
    own_ot = any(x in ("-ot", "--override-tensor", "--cpu-moe", "-cmoe") or x.startswith("--override-tensor=") for x in extra)
    own_nc = ncmoe_user is not None or a.n_cpu_moe is not None or any(x in ("--n-cpu-moe", "-ncmoe") for x in extra)
    nc = ncmoe if (ncmoe or "").isdigit() else ""
    n = int(nc) if nc else -1
    say(f"moe-cache: arch {arch}: layers {ls_}-{le_ - 1} of {n_l} run {cnt} times with the same weights (read from the GGUF: {arch}.loop.start/end/count)")
    cpu = None                                    # the CPU-held expert layers, when we know them ([] = none)
    try:
        from gguf_plan import model_layout
        by = model_layout(model_parts(model)[0]).get("expert_bytes_by_layer") or {}
    except Exception:
        by = {}
    user_nopo = any(x in ("--no-op-offload", "-nopo") for x in extra)
    force = os.environ.get("MOE_CACHE_INKLING_OP_OFFLOAD", "").strip()
    # INKLING-1250 (128k): may the measured layout be used? Above 64k, our own placement, -ub LOOP_DEFAULT_UB, a plan that kept no staging room, op-offload not decided by you
    ubs = [str(extra[i + 1]) for i, x in enumerate(extra[:-1]) if x in ("-ub", "--ubatch-size")]
    asked = str(getattr(a, "ub", "auto"))
    eff = asked if asked.isdigit() else str(min(int(ub), LOOP_DEFAULT_UB)) if str(ub or "").isdigit() else ""
    a.loop_wide_ok, wide_sums = False, None
    a.loop_wide_sums = a.loop_wide_n_fail = None
    a.loop_wide_room_fail = False
    allowed = int(getattr(a, "loop_ub_step", None) or LOOP_DEFAULT_UB)     # INKLING-1250: the -ub 256 step, set only by _loop_switch_plan
    wide = bool(dflt and loop_wide_ctx(ctx) and arch in LOOP_WIDE_ARCHS and not (own_ot or own_nc or user_nopo or force)
                and eff == str(allowed) and all(u.isdigit() and int(u) >= allowed for u in ubs)
                and isinstance(tuned, dict) and tuned.get("loop_stage_dropped"))
    if dense:
        cpu = []                                  # dense: the FFN placement is dense_ffn_override's (loop-aware); op-offload of RAM-held FFN weights: build rule below
    elif n == 0:
        cpu = [] if not own_ot else None
    elif n >= 999 or (n > n_l and n > 0):
        cpu = list(range(n_l))                    # a GPU-cache plan (999): every expert on the CPU side
    elif not (own_ot or own_nc) and 0 < n <= n_l:
        order = [i for i in range(n_l) if not ls_ <= i < le_] + list(range(ls_, le_))
        cpu = sorted(order[:n])
        src = f"the planner's {n} CPU layers, re-ordered"
        if wide:
            measured = loop_wide_layout(n_l, ls_, le_)
            # the planner puts every once-used layer on the CPU (and none, one or both of the first loop layers): the measured layout keeps up to two more on the CPU than
            # needed. Before 12-11 only "one or two loop layers" counted; with the compute buffer sized by the PC fit (critic m-4) a room 0.15 GiB above the PC's own
            # (13.62 GiB) put 12 there and the launch fell to the plugin, which the same PC measured far slower (prompt about 3.6x, decode +38 % for this layout).
            # the lower bound below len(measured) - 1 was seen only with the PC fit of the compute buffer: without that fit the old range (one or two loop layers) holds (R19)
            _lo = min(len(measured) - 1, n_l - (le_ - ls_)) if getattr(a, "loop_compact_fit", False) else len(measured) - 1
            if _lo <= n <= len(measured):
                a.loop_wide_ok, wide_sums = loop_stage_headroom(tuned, getattr(a, "plan_free_mib", None), getattr(a, "plan_free_source", None), by, measured, (ls_, le_),
                                                                fit=bool(getattr(a, "loop_compact_fit", False)))
                a.loop_wide_sums = wide_sums
                a.loop_wide_room_fail = not a.loop_wide_ok and isinstance(getattr(a, "plan_free_mib", None), (int, float))
                if a.loop_wide_ok:
                    cpu = measured
                    src += "; the layout measured on our test PC" + (f": {len(measured) - n} layer{'s' if len(measured) - n > 1 else ''} more on the CPU than needed here" if n < len(measured) else "")
            else:
                a.loop_wide_n_fail = (f"the planner put {n} expert layers on the CPU at -ub {eff}, the measured layout has {len(measured)} (two loop layers): "
                                      + ("too little GPU room" if n > len(measured) else "more GPU room than the measured case (not measured)"))
                a.loop_wide_room_fail = n > len(measured)
        rx = "blk\\.(" + "|".join(str(i) for i in cpu) + ")\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"
        extra += ["-ot", rx]
        say(f"moe-cache: expert placement by use count (source: {src}): experts of layers {','.join(str(i) for i in cpu)} on the CPU, "
            f"the loop layers' experts stay on the GPU as long as they fit (a loop layer is read {cnt}x per token; --n-cpu-moe N or -ot after -- overrides)")
        ncmoe = "0"
    elif not own_ot and 0 < n <= n_l:
        cpu = list(range(n))                      # llama.cpp's own --n-cpu-moe N: layers 0..N-1
    # what op-offload keeps on the GPU while it runs: every expert of the CPU-held LOOP layers (PR 32807 copies all experts of a host weight shared by several nodes); with
    # none, one once-used layer's experts (the largest). Unknown placement (your own -ot): all loop layers counted, which errs high. A guess: the laptop's compute-buffer
    # lines (inkling-speed-1 run_c/run_e) showed far less than this, so it can only make the micro-batch smaller than needed, never bigger.
    loop_cpu = [i for i in (cpu if cpu is not None else range(ls_, le_)) if ls_ <= i < le_]
    staged = sum(by.get(i, 0) for i in loop_cpu) or max([by.get(i, 0) for i in (cpu or []) if not ls_ <= i < le_] or [0])
    budget = tuned.get("compute_mib") if isinstance(tuned, dict) else None
    # LAUNCHER-1303: the planner's compute budget already holds the bias at its own -ub (counted by default since 2026-11-25) and loop_compute_mib uses the same
    # base (loop_base_mib), so a candidate -ub is checked against the whole budget (before: the bias was taken off it, which with a planner -ub of 128 left no room for any)
    ctx_n = int(ctx) if str(ctx or "").isdigit() else 0
    # n_head unknown (0) = nothing to size the bias from = no fit (loop-speed-2 critic); cap=False checks the budget only (the per-tensor cap says nothing about op-offload's staging)
    fits = (lambda u, st, cap=True: n_head > 0 and bool(budget and ctx_n) and (dense or bool(by)) and loop_compute_mib(ctx_n, u, n_head, st) <= budget and (not cap or loop_tensor_ok(ctx_n, u, n_head)))
    on_cpu = fit_on if dense else (cpu is None or bool(cpu))    # anything op-offload could act on; a dense looped model (never run) keeps llama.cpp's default unless MOE_CACHE_LOOP_FIT=1
    opo = False
    if user_nopo:
        why = "your --no-op-offload"
    elif force:
        opo, why = force.lower() not in ("0", "false", "no", "off"), f"MOE_CACHE_INKLING_OP_OFFLOAD={force}"
    elif not on_cpu:
        why = None                                # nothing on the CPU: op-offload has nothing to do, llama.cpp's default stands
    elif a.loop_wide_ok:
        opo, why = True, (f"compact-bias default above {LOOP_SWITCH_MAX_CTX} context in the measured layout: op-offload copies CPU-held experts to the GPU and the plan "
                          f"keeps no room for the copies; {wide_sums}; the measured run on our test PC (RX 9070 XT 16 GB, {LOOP_SWITCH_WIDE_CTX} context) fitted; "
                          "128k context quality not measured")
    elif wide_sums:
        why = f"no room for op-offload's copies in the layout measured above {LOOP_SWITCH_MAX_CTX} context: {wide_sums}"
    elif dflt:
        # critic-opus-8 M2: the plan keeps the largest expert TENSOR of the CPU-held layers x margin (gguf_plan.loop_stage_mib_for), not the largest once-used layer (668 MiB)
        _sm = None
        try:
            from gguf_plan import loop_stage_mib_for
            _sm = loop_stage_mib_for(model_parts(model)[0], 0, layers=[i for i in (cpu or []) if not ls_ <= i < le_])
        except Exception:
            _sm = None
        room = int(_sm * 1048576) if _sm else loop_stage_bytes(model)
        if isinstance(tuned, dict) and tuned.get("loop_stage_used_mib") is not None and tuned["loop_stage_used_mib"] > 0:
            room = int(tuned["loop_stage_used_mib"] * 1048576)          # critic-opus-10 L5: what the plan kept free, not a figure recomputed from a CPU set a later stage may have changed
        if _sm and not loop_cpu:
            staged = int(_sm * 1048576)      # nothing but once-used layers on the CPU: the copy is the largest tensor of the FINAL CPU set; room (above) stays the plan's figure, so a later stage that moved layers is caught below (critic-opus-13 low)
        if not by or not room:
            why = "the model's expert sizes could not be read, so op-offload's copies cannot be sized"
        elif isinstance(tuned, dict) and tuned.get("loop_stage_dropped"):
            why = "the plan kept no room for op-offload's copies (a loop layer would be on the CPU)"
        elif staged > room:
            why = (f"loop layers are on the CPU: op-offload would copy {staged / 2**20:.0f} MiB of experts, more than the {room / 2**20:.0f} MiB the plan kept free" if loop_cpu
                   else f"the final CPU set's largest expert tensor ({staged / 2**20:.0f} MiB with its margin) is more than the {room / 2**20:.0f} MiB the plan kept free for op-offload's copies (a later stage changed the CPU layers)")
        else:
            opo, why = True, (f"compact-bias default: llama.cpp b{ls_build_cached(ls)} copies the prompt batches of the CPU-held layers to the GPU; {room / 2**20:.0f} MiB kept free "
                              "for the copy; answers differ from the CPU's: quality checks on our test PC and one laptop are not exact, see MOE_CACHE_LOOP_UB in docs/reference/configuration.md")
    elif not fit_on:
        why = "looped-model rule: the staging copy of the shared loop-layer experts can take 4-8 GB and op-offload gave NaN before PR 32807; MOE_CACHE_LOOP_FIT=1 tries it on llama.cpp b12642+ (PC test pending)"
    else:
        build = ls_build_cached(ls) if ls else None
        if not build or build < LOOP_OP_OFFLOAD_BUILD:
            why = (f"llama-server build {build}" if build else "llama-server build unknown") + f" is older than b{LOOP_OP_OFFLOAD_BUILD} (PR 32807): op-offload gives NaN there"
        elif dense:
            opo, why = True, f"llama-server b{build} contains PR 32807 (dense looped model: staging not estimated, built, not measured)"
        elif not budget:
            why = "no planner budget to check op-offload's staging against"
        elif not fits(128, staged, cap=False):
            why = f"op-offload would stage {staged / 2**20:.0f} MiB of experts and the compute buffer the planner kept ({budget or '?'} MiB) has no room for it at -ub 128"
        else:
            opo, why = True, f"llama-server b{build} contains PR 32807{assumed}"
    a.loop_opo = bool(opo) and not user_nopo
    a.loop_opo_why = why
    a.loop_cpu_loop = len(loop_cpu) if cpu is not None else None      # INKLING-1250: read by _loop_switch_plan
    if why and not opo and not user_nopo:
        extra.append("--no-op-offload")
    if why and not user_nopo:
        say(f"moe-cache: op-offload {'on' if opo else 'off (--no-op-offload)'} for the looped model (source: {why}; "
            f"{'llama.cpp moves prompt batches of the CPU-held weights to the GPU' if opo else 'llama.cpp computes the prompt of CPU-held layers on the CPU, except where the plugin long-prompt block takes them'}; "
            "MOE_CACHE_INKLING_OP_OFFLOAD=1/0 forces it)")
    compact, compact_why = loop_compact_ub(a, ls, extra, loop_meta(model))
    if compact_why and not compact:
        say(f"moe-cache: MOE_CACHE_LOOP_UB=compact not used ({compact_why})")
    if dflt and a.ub == "auto" and ub and str(ub).isdigit():
        pick = min(int(ub), LOOP_DEFAULT_UB)
        for i, x in enumerate(extra):
            if x == "-ub" and i + 1 < len(extra):
                extra[i + 1] = str(pick)
        step_txt = (f"; the -ub {pick} step: -ub {LOOP_DEFAULT_UB} left no room for op-offload's copies in the layout measured at 128k (see the looped-model line), measured at 128k only (two runs on our test PC, not paired, a forecast; here context {ctx}); "
                    "MOE_CACHE_LOOP_UB_STEP=0 turns the step off") if getattr(a, "loop_ub_step", None) and pick < LOOP_DEFAULT_UB else ""
        say(f"moe-cache: micro-batch -ub {pick} for the looped model (source: compact-bias default, llama.cpp b{ls_build_cached(ls)} on Vulkan builds no dense relative-position "
            f"bias; at most {LOOP_DEFAULT_UB}{step_txt}; --ub N to change, MOE_CACHE_LOOP_UB=dense for the old -ub {LOOP_RULE_UB} rule)")
        ub = str(pick)
    elif compact and a.ub == "auto" and ub and str(ub).isdigit():
        pick = min(int(ub), LOOP_COMPACT_MAX_UB)
        for i, x in enumerate(extra):
            if x == "-ub" and i + 1 < len(extra):
                extra[i + 1] = str(pick)
        say(f"moe-cache: micro-batch -ub {pick} for the looped model (source: {compact_why}; --ub N to change)")
        ub = str(pick)
    elif getattr(a, "loop_rule_compact", False) and not fit_on and a.ub == "auto" and ub and str(ub).isdigit():
        # ENGINE-1639: the plugin-engine -ub option that was here is removed: `elif compact` above already takes -ub 1024 on a compact-bias build (DEFAULTS-1613), so it could not be reached
        pick = LOOP_RULE_UB
        for i, x in enumerate(extra):
            if x == "-ub" and i + 1 < len(extra):
                extra[i + 1] = str(pick)
        say(f"moe-cache: micro-batch -ub {pick} for the looped model (source: "
            + (f"looped-model rule of v0.3.9 on this engine, kept (-ub 256 / 512 on this engine not measured at context {ctx}); "
               f"llama.cpp b{ls_build_cached(ls)} on Vulkan with flash attention builds the compact relative-position bias, so the plan sizes its compute buffer at -ub {pick} "
               "without a dense bias buffer (built, not measured on our test PC); --ub N to change, MOE_CACHE_LOOP_COMPACT_SIZING=0 for the old sizing") + ")")
        ub = str(pick)
    elif a.ub == "auto" and ub and str(ub).isdigit() and int(ub) > 128:
        st = staged if (opo and not dense) else 0
        if fit_on:
            pick = next((u for u in LOOP_UBS if u <= int(ub) and fits(u, st)), 128)
        else:
            pick = LOOP_RULE_UB
        for i, x in enumerate(extra):
            if x == "-ub" and i + 1 < len(extra):
                extra[i + 1] = str(pick)
        if not fit_on:
            src = "looped-model rule: the relative-position bias is n_kv x n_tokens x n_head F32; MOE_CACHE_LOOP_FIT=1 sizes it to the planner's budget (PC test pending)"
            if not loop_compact_sizing_on():
                src += "; MOE_CACHE_LOOP_COMPACT_SIZING=0: the plan counts the dense bias (the old sizing), not the compact one"
        elif fits(pick, st):
            src = (f"our estimate {loop_compute_mib(ctx_n, pick, n_head, st):.0f} MiB (dense relative-position bias n_kv x n_tokens x {n_head} heads F32 x2"
                   f"{f' + {st / 2**20:.0f} MiB op-offload staging' if st else ''}) fits the {budget} MiB compute buffer the planner kept for -ub {ub}"
                   + _cap_skip(ctx_n, pick, n_head, st, ub, fits))
        elif not budget or not ctx_n or n_head <= 0:
            src = "the floor: no planner budget or head count to size it from"
        elif not loop_tensor_ok(ctx_n, pick, n_head) and fits(pick, st, cap=False):
            src = f"the floor: one bias tensor would pass the {LOOP_MAX_TENSOR_GIB:g} GiB per-tensor cap ({LOOP_MAX_TENSOR_SRC})"
        else:
            src = f"the floor: even -ub 128 is estimated over the {budget} MiB the planner kept"
        say(f"moe-cache: micro-batch -ub {pick} for the looped model (source: {src}; --ub N to change)")
        ub = str(pick)
    # op-offload only fires for batches >= GGML_OP_OFFLOAD_MIN_BATCH; stock_env_stage sets 512 on the stock engine, which would never be reached at -ub 128/256 (critic)
    if opo and str(ub).isdigit():
        a.loop_min_batch = int(ub)
    return ub, ncmoe


def gpu_chunks_off(env=()):
    """MOE_CACHE_GPU_CHUNKS=0 (yours, in the environment or the launch env): the plugin never splits its long-prompt block, so a block room cut below one layer never fits."""
    v = os.environ.get("MOE_CACHE_GPU_CHUNKS")
    for k, x in env or ():
        if k == "MOE_CACHE_GPU_CHUNKS":
            v = x
    return v is not None and c_atoi(v) == 0                  # the plugin reads it with atoi (src/mc_env.h gpu_chunks_value): any text without a number is 0 = never split


def block_cut_on(a, env=()):
    """LAUNCHER-1303/1236: whether the planner may cut the long-prompt block's room below 32k (gguf_plan.tune cut_block). Off with --exact (R19: no new default)
    and with MOE_CACHE_GPU_CHUNKS=0 (no split, so a cut block never fits), and (LAUNCHER-1303 c) when the plugin library the plan will load does not read the cap
    (a.plan_lib_nocap, set by block_cap_lib_stage): an older build would keep the full block in room the plan gave to layers."""
    return not getattr(a, "exact", False) and not gpu_chunks_off(env) and not getattr(a, "plan_lib_nocap", False)


def block_cap_lib_stage(a, lib, stock, machine, ctx=None, extra=()):
    """LAUNCHER-1303 (c): after plugin_lib_stage. A plugin library that has no block cap (older build, MOE_CACHE_LIB at an old file, unreadable or missing) cannot be told
    the smaller room, so the plan keeps the full room (no cut) and says so once, but only where a cut would have applied (ctx below 32k, no --n-cpu-moe of yours, no --hybrid;
    LAUNCHER-1303 critic pick-3: the line was printed at 64k too). Sets a.plan_lib_nocap."""
    a.plan_lib_nocap = False
    if stock or getattr(a, "exact", False) or gpu_chunks_off() or not lib:
        return
    try:
        ok = machine.lib_has_block_cap(lib)
    except AttributeError:
        ok = True                 # a machine object without the check (older test doubles): nothing is assumed
    if not ok:
        a.plan_lib_nocap = True
        if ctx is not None and ctx >= 32768 or getattr(a, "hybrid", False) or getattr(a, "n_cpu_moe", None) is not None or arg_after(list(extra), "--n-cpu-moe", "-ncmoe") is not None:
            return                # no cut would happen here anyway: nothing to announce
        why = "has no block cap (an older build)" if os.path.isfile(lib) else "was not found or cannot be read"
        say(f"moe-cache: block-room cut off: plugin {lib} {why}; the plan keeps the full long-prompt block room")


def block_cap_stage(env, tuned, stock, ncmoe_user, ncmoe=None, exact=False, extra=(), user_extra=()):
    """LAUNCHER-1303/1236: at a context under 32k the planner keeps less than one expert layer of room for the plugin's long-prompt GPU block (planner/gguf_plan.py
    block_weight_share) and gives the rest to static expert layers. The plugin is told that room (MOE_CACHE_GPU_BLOCK_CAP_MIB) so a block never grows into it: it splits instead
    (the driver's free figure can overstate the real room, Windows AMD / Intel). Only for the planner's own placement (not stock, no --n-cpu-moe of yours, no GPU cache) and
    never over a value you set. Same on Linux and Windows. Not with --exact or MOE_CACHE_GPU_CHUNKS=0 (the planner keeps the full room then), and only when the --n-cpu-moe
    that runs (ncmoe, after the GPU-cache, hybrid and looped-model stages) is the plan's own: the planner sets block_cap_mib only when the cut frees a layer. Returns env."""
    cap = int((tuned or {}).get("block_cap_mib") or 0)
    if stock or exact or not cap or ncmoe_user is not None or (tuned or {}).get("gpu_cache_mib") or os.environ.get("MOE_CACHE_GPU_BLOCK_CAP_MIB") or env_has(env, "MOE_CACHE_GPU_BLOCK_CAP_MIB"):
        return env
    if gpu_chunks_off(env) or not planner_layers_run(ncmoe, tuned, extra, user_extra):
        return env
    return env + [("MOE_CACHE_GPU_BLOCK_CAP_MIB", str(cap))]


def planner_layers_run(ncmoe, tuned, extra=(), user_extra=()):
    """critic b29399c1 R1, b55c0972 S1: True when the CPU expert layers that really run are the planner's count (tuned n_cpu_moe). Only the launcher's own placement counts:
    with no launcher-made -ot, --n-cpu-moe alone (as before R1); a looped model's stage places the layers by its own -ot with --n-cpu-moe 0, so then its -ot layers plus
    --n-cpu-moe. An -ot of yours (any shape, expert ones too) is left out: the planner's cap stays, the safe side. ncmoe None = no stage changed it."""
    if ncmoe is None:
        return True
    ots = lambda xs: [str(xs[i + 1]) for i, x in enumerate(list(xs)[:-1]) if str(x) in ("-ot", "--override-tensor")]
    mine = ots(extra)
    for o in ots(user_extra or ()):
        if o in mine:
            mine.remove(o)
    cmd = ["--n-cpu-moe", str(ncmoe)]
    for o in mine:
        cmd += ["-ot", o]
    n = floor_facts(type("P", (), {"cmd": cmd})())[0]
    return n is not None and str(n) == str((tuned or {}).get("n_cpu_moe"))


def floor_block_off_stage(a, env, tuned, stock, ncmoe=None, extra=(), user_extra=()):
    """LAUNCHER-1646 (critic d76e9601 B1): the floor kept llama.cpp's GPU layers and the room left for the long-prompt block is under the plugin's block headroom
    (planner/gguf_plan.py BLOCK_HEADROOM_MIN_MIB, src/mc_headroom.h mchead::MIN): such a block never runs on the GPU, so it is switched off (MOE_CACHE_GPU_MIN_TOKENS=0)
    and the floor line says so (a.floor_block_off). Never over a MOE_CACHE_GPU_MIN_TOKENS of yours, and only for the --n-cpu-moe the planner chose. Returns env."""
    a.floor_block_off = False
    if stock or not (tuned or {}).get("floor_block_off") or not planner_layers_run(ncmoe, tuned, extra, user_extra):
        return env
    if any(k == "MOE_CACHE_GPU_MIN_TOKENS" and v == "0" for k, v in env) or os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip() == "0":
        a.floor_block_off = True                      # already off (your --no-op-offload or your 0): the floor line says so
        return env
    if os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip():       # a blank one is unset for the plugin too (src/mc_env.h)
        # critic b29399c1 R2 (main 12-23): your MOE_CACHE_GPU_MIN_TOKENS keeps the block on; it is capped to the room left (unless your own cap stands), and the start says the risk
        slack = int((tuned or {}).get("floor_block_mib") or 0)
        user_cap = (os.environ.get("MOE_CACHE_GPU_BLOCK_CAP_MIB") or "").strip()
        if user_cap or env_has(env, "MOE_CACHE_GPU_BLOCK_CAP_MIB"):
            capped = f"your MOE_CACHE_GPU_BLOCK_CAP_MIB={user_cap} stands" if user_cap else f"it is capped at {dict(env).get('MOE_CACHE_GPU_BLOCK_CAP_MIB')} MiB"
        else:
            capped = f"it is capped at {max(64, slack)} MiB"
            env = env + [("MOE_CACHE_GPU_BLOCK_CAP_MIB", str(max(64, slack)))]
        say(f"moe-cache: WARNING: your MOE_CACHE_GPU_MIN_TOKENS={os.environ['MOE_CACHE_GPU_MIN_TOKENS'].strip()} keeps the long-prompt GPU block on, but after llama.cpp's GPU layers only "
            f"{slack} MiB is left for it, under the plugin's {BLOCK_HEADROOM_MIN_MIB_LAUNCHER} MiB block headroom: its blocks will mostly run on the CPU, and on cards whose free figure "
            f"overstates the room (Windows AMD / Intel) a block can spill. {capped[0].upper() + capped[1:]}; unset it to let the floor switch the block off", err=True)
        return env
    a.floor_block_off = True
    return [(k, v) for k, v in env if k != "MOE_CACHE_GPU_MIN_TOKENS"] + [("MOE_CACHE_GPU_MIN_TOKENS", "0")]


BLOCK_HEADROOM_MIN_MIB_LAUNCHER = 128    # = planner/gguf_plan.py BLOCK_HEADROOM_MIN_MIB = src/mc_headroom.h mchead::MIN (tests/floor_test.py checks all three)
PLUGIN_GPU_MIN_TOKENS = 32      # the plugin's own default for MOE_CACHE_GPU_MIN_TOKENS (src/mc_state_gpu.h, gpu_min_tokens); tests/inkling_loop_test.py checks they agree


def plugin_no_op_offload_stage(a, env, user_extra, stock, extra=()):
    """Plugin long-prompt block ignored llama.cpp's --no-op-offload (docs/reference/techniques.md, LOOP-SPEED-2): the plugin runs the expert block of every batch of MOE_CACHE_GPU_MIN_TOKENS+ tokens
    on the GPU itself. A --no-op-offload (or -nopo) YOU gave after `--` now also switches that block off (MOE_CACHE_GPU_MIN_TOKENS=0 = never, src/mc_state_gpu.h), so the flag means
    the same with and without the plugin. Our own --no-op-offload (the looped-model rule) does not: that launch keeps its measured speed. Not with --hybrid (the block is its mechanism),
    not for stock runs, and a MOE_CACHE_GPU_MIN_TOKENS you set wins.
    LAUNCHER-1464 (critic, finding 1): the plugin now reads --no-op-offload and GGML_OP_OFFLOAD_MIN_BATCH from the server's own command line and environment (src/mc_env.h,
    gpu_min_tokens_rule), so it cannot tell a flag the launcher added for its own reasons from yours. The launcher's own --no-op-offload (the looped-model rule, in `extra`
    but not in user_extra) and its own GGML_OP_OFFLOAD_MIN_BATCH (the prompt-offload prototype) therefore come with MOE_CACHE_GPU_MIN_TOKENS at the plugin's default, which
    wins in the plugin: those launches keep the block where it was measured. Returns env."""
    if stock or os.environ.get("MOE_CACHE_GPU_MIN_TOKENS"):
        return env
    user_nopo = any(x in ("--no-op-offload", "-nopo") for x in user_extra)
    if not user_nopo or a.hybrid:
        ours_nopo = not user_nopo and any(x in ("--no-op-offload", "-nopo") for x in extra)
        ours_min_batch = env_has(env, "GGML_OP_OFFLOAD_MIN_BATCH") and not os.environ.get("GGML_OP_OFFLOAD_MIN_BATCH")
        if (ours_nopo or ours_min_batch) and not env_has(env, "MOE_CACHE_GPU_MIN_TOKENS"):
            return env + [("MOE_CACHE_GPU_MIN_TOKENS", str(PLUGIN_GPU_MIN_TOKENS))]
        return env
    if not getattr(a, "scale_guard", False):          # ENGINE-1652 S8: the guard's own line says the block is off; no second line inviting to switch it back on
        say("moe-cache: your --no-op-offload also turns off the plugin's long-prompt GPU block (MOE_CACHE_GPU_MIN_TOKENS=0; before, the plugin ignored the flag); "
            "set MOE_CACHE_GPU_MIN_TOKENS yourself to keep the block")
    return [(k, v) for k, v in env if k != "MOE_CACHE_GPU_MIN_TOKENS"] + [("MOE_CACHE_GPU_MIN_TOKENS", "0")]


def expert_scale_tensors(model):
    """ENGINE-1652: how many expert tensors of this GGUF carry a per-expert (or per-channel) scale: a `*_exps.scale` (scale_as, src[3]) or `*_exps.input_scale`
    (scale_b, src[4]) tensor with more than one value (NVFP4 experts: [n_expert] F32, Inkling 2 Mini layers 0-19). Read from the tensor table's shapes (D2: the
    byte gap to the next tensor is padded to the file's alignment, so a one-value scale would look bigger), not keyed on a model or type name. A one-value scale
    is the same for every expert and does not count. 0 for any other model; None when the header cannot be read (the caller says so)."""
    try:
        planner_path()
        from gguf_plan import read_tensor_shapes
        n = 0
        for part in model_parts(model):
            for name, dims in read_tensor_shapes(part):
                if "_exps." in name and name.endswith((".scale", ".input_scale")):
                    prod = 1
                    for d in dims:
                        prod *= int(d)
                    n += prod > 1
        return n
    except Exception:
        return None


def min_tokens_env():
    """ENGINE-1652 N2: MOE_CACHE_GPU_MIN_TOKENS as the plugin reads it: trimmed (blank or spaces = unset, src/mc_env.h is_set), a leading + or - and digits
    (strtol). -> (set, value): (False, None) unset; (True, int) a number; (True, None) set to text the plugin does not read as a number."""
    v = (os.environ.get("MOE_CACHE_GPU_MIN_TOKENS") or "").strip()
    if not v:
        return False, None
    m = re.match(r"^[+-]?[0-9]+", v)
    return True, (int(m.group(0)) if m else None)


def guard_models(model, extra=(), a=None):
    """ENGINE-1652 (critic D5a): the files whose experts the plugin may run: the model's own parts, your draft model (-md / --model-draft / --spec-draft-model,
    config and environment as llama-server resolves them) and the MTP head file the launcher adds (mtp_sidecar). Missing files are left out."""
    out = [model] if model else []
    try:
        md, _ = resolve_draft_model(list(extra or ()), os.environ)
        if md and os.path.isfile(md):
            out.append(md)
    except Exception:
        pass
    try:
        side = mtp_sidecar(model) if model and getattr(a, "mtp", None) else None
        if side and os.path.isfile(side[0]):
            out.append(side[0])
    except Exception:
        pass
    return out


def scale_state(model, extra=(), a=None):
    """-> "scaled", "unknown" (a tensor table that could not be read: the guard takes the safe side) or "none", over guard_models."""
    st = "none"
    for f in guard_models(model, extra, a):
        n = expert_scale_tensors(f)
        if n is None:
            st = "unknown"
        elif n > 0:
            return "scaled"
    return st


def scale_guard_needed(model, lib, stock, extra=(), a=None):
    """ENGINE-1652: True when the launcher must turn the plugin's long-prompt GPU block off for this model: not stock, the model's experts carry per-expert
    scales (expert_scale_tensors), the plugin library is not one that packs them (lib_has_scale_pack, S7), and no MOE_CACHE_GPU_MIN_TOKENS of yours. An
    unreadable tensor table counts as scaled (safe side: right answers, slower prompts)."""
    if stock or min_tokens_env()[0]:
        return False
    return scale_state(model, extra, a) != "none" and not lib_has_scale_pack(lib)


def exec_env():
    """Your MOE_CACHE_EXEC, trimmed ("" = unset)."""
    return (os.environ.get("MOE_CACHE_EXEC") or "").strip()


def exec_user_on():
    """ENGINE-1652 W3: False when your MOE_CACHE_EXEC turns the plugin's CPU executor off (read as the plugin reads it, exec_value_on); True when unset or on."""
    v = exec_env()
    return True if not v else exec_value_on(v)


def exec_guard_needed(model, lib, stock, extra=(), a=None):
    """ENGINE-1652 (critic 0c7b64ee E1): the plugin's CPU executor off (MOE_CACHE_EXEC=0), decided apart from the block: not stock, the experts carry
    per-expert scales (or the table is unreadable), the library is not a fixed one (lib_has_scale_pack), and no MOE_CACHE_EXEC of yours. Your
    MOE_CACHE_GPU_MIN_TOKENS does not change it: the executor runs decode, not the long-prompt block."""
    if stock or exec_env():
        return False
    return scale_state(model, extra, a) != "none" and not lib_has_scale_pack(lib)


def exec_value_on(v):
    """critic 27b39530 F2: MOE_CACHE_EXEC as the plugin's flag_value reads it (src/mc_env.h): off / false / no, or a whole number of 0 or less ("-1", "00")
    are off; on / true / yes, a number over 0 and any other text are on."""
    t = (v or "").strip().lower()
    if t in ("off", "false", "no"):
        return False
    if t in ("on", "true", "yes"):
        return True
    if re.fullmatch(r"[+-]?[0-9]+", t):
        return int(t) > 0
    return True


def exec_user_warning(model, lib, stock, extra=(), a=None):
    """E2: the WARNING when YOUR MOE_CACHE_EXEC keeps the executor on for a model whose experts carry per-expert scales. None otherwise (also for your 0 / off)."""
    v = exec_env()
    if stock or not v or not exec_value_on(v):
        return None
    if scale_state(model, extra, a) == "none" or lib_has_scale_pack(lib):
        return None
    return (f"moe-cache: WARNING: your MOE_CACHE_EXEC={v} keeps the plugin's CPU executor on for this model, whose experts carry per-expert scales: "
            "the executor never applies them, so the expert layers it computes give wrong answers with this plugin build; unset it")


def exec_guard_line(unknown=False):
    """The executor's own line, when the block is not part of it (your MOE_CACHE_GPU_MIN_TOKENS, or --cpu-only: E1, E3)."""
    why = ("this model's tensor table could not be read, so whether its experts carry per-expert scales is unknown: off to be safe"
           if unknown else "its experts carry per-expert scales, which the executor never applies")
    return (f"moe-cache: the plugin's CPU executor is off for this model (MOE_CACHE_EXEC=0): {why}; llama.cpp's own CPU kernels compute "
            "the experts (decode speed with them not measured); a MOE_CACHE_EXEC you set wins")


def cpu_side_experts(ncmoe, extra):
    """ENGINE-1652 N1: whether any expert stays on the CPU side in the final placement: --n-cpu-moe over 0 (999 = all), --cpu-moe, or an -ot /
    --override-tensor that puts expert tensors (_exps / _chexps) on the CPU (the looped-model rule's placement is such an -ot with --n-cpu-moe 0)."""
    if ncmoe is not None and str(ncmoe).strip() not in ("", "0"):
        return True
    ex = list(extra or ())
    for i, x in enumerate(ex):
        if x in ("--cpu-moe", "-cmoe"):
            return True
        val = ex[i + 1] if x in ("-ot", "--override-tensor") and i + 1 < len(ex) else (x.split("=", 1)[1] if x.startswith("--override-tensor=") else None)
        if val is not None and any("exps" in part and part.rstrip().endswith("=CPU") for part in str(val).split(",")):
            return True
    return False


def scale_guard_line(a=None, n_cpu_side=True, unknown=False, exec_off=True):
    """The one start line of the guard (S3, S5): what is off, why, what it costs, how to override. a: the launch args (for --hybrid), n_cpu_side: whether any
    expert stays on the CPU side (only then are prompts slower)."""
    cost = "prompt batches of the experts on the CPU side run on the CPU and are slower" if n_cpu_side else "no expert is on the CPU side, so nothing is slower"
    hyb = "; --hybrid's GPU bank is off too (it has the same flaw)" if getattr(a, "hybrid", False) else ""
    why = ("this model's tensor table could not be read, so whether its experts carry per-expert scales, which this plugin build reads wrongly on the GPU "
           "is unknown: off to be safe") if unknown else \
          "its experts carry per-expert scales, which this plugin build reads wrongly on the GPU"
    ex = "; the plugin's CPU executor is off too (MOE_CACHE_EXEC=0: it drops the scales; llama.cpp's own CPU kernels run the experts, decode speed with them not measured)" if exec_off else ""
    return f"moe-cache: long-prompt GPU block off for this model (MOE_CACHE_GPU_MIN_TOKENS=0): {why}{hyb}{ex}; {cost}; a MOE_CACHE_GPU_MIN_TOKENS you set wins"


def scale_guard_warning(model, lib, stock, extra=(), a=None):
    """S2: the WARNING when YOUR MOE_CACHE_GPU_MIN_TOKENS (over 0) keeps the block on for a model it gives wrong answers on. None when it does not apply
    (also with MOE_CACHE_GPU_PACK=0, which uploads whole tensors and is right, L12)."""
    is_set, n_ = min_tokens_env()
    v = (os.environ.get("MOE_CACHE_GPU_MIN_TOKENS") or "").strip()
    if stock or not is_set or (n_ is not None and n_ <= 0) or (os.environ.get("MOE_CACHE_GPU_PACK") or "").strip() == "0":
        return None
    if scale_state(model) == "none" or lib_has_scale_pack(lib):
        return None
    return (f"moe-cache: WARNING: your MOE_CACHE_GPU_MIN_TOKENS={v} keeps the long-prompt GPU block on for this model, whose experts carry per-expert scales "
            "on which this plugin build gives wrong answers; unset it, or set MOE_CACHE_GPU_PACK=0 as well")


def scale_guard_note(model, lib, stock, extra=(), a=None):
    """ENGINE-1652: the two guard decisions and their lines. -> (block_off, exec_off, lines): the block's line (with the executor clause when both), or the
    executor's own line (E1), then the WARNINGs for your own values that keep a wrong path on (S2, E2)."""
    block = scale_guard_needed(model, lib, stock, extra, a)
    exe = exec_guard_needed(model, lib, stock, extra, a)
    unknown = (block or exe) and scale_state(model, extra, a) == "unknown"
    lines = []
    if block:
        lines.append(scale_guard_line(a, unknown=unknown, exec_off=exe))
    elif exe:
        lines.append(exec_guard_line(unknown))
    if not block:
        w = scale_guard_warning(model, lib, stock, extra, a)
        if w:
            lines.append(w)
    w = exec_user_warning(model, lib, stock, extra, a)
    if w:
        lines.append(w)
    return block, exe, lines


def guard_pairs(env, block=True, exe=True):
    """ENGINE-1652: the guard's settings on an environment list: the long-prompt GPU block off (MOE_CACHE_GPU_MIN_TOKENS=0) and / or the plugin's own CPU
    executor off (MOE_CACHE_EXEC=0; critic 8ac795f5 B1: it never applies MUL_MAT_ID's scales, and it runs by default for Q2_0 / IQ experts, for --hybrid
    and --fast), so llama.cpp's own CPU kernels compute the experts. Each is decided apart (E1); a value of yours is never replaced."""
    out = list(env)
    if block:
        out = [(k, v) for k, v in out if k != "MOE_CACHE_GPU_MIN_TOKENS"] + [("MOE_CACHE_GPU_MIN_TOKENS", "0")]
    if exe and not exec_env():
        out = [(k, v) for k, v in out if k != "MOE_CACHE_EXEC"] + [("MOE_CACHE_EXEC", "0")]
    return out


def plugin_load_env(ls, lib, method, model, stock=False, machine=None, say_line=True, notes=None):
    """ENGINE-1652 (B1): the one way a plugin start gets its load environment: load_env plus the expert-scale guard (block and executor, each decided apart)
    and its lines. Every plugin start goes through here (server via memory_env_stage, learn, check / doctor, diffusion); tests/scale_guard_plan_test.py fails
    when bin/ calls load_env anywhere else. Returns (load, method)."""
    load, method = (machine.load_env if machine is not None else load_env)(ls, lib, method)
    if not model:                  # no model (a device probe): nothing to guard
        return load, method
    block, exe, lines = scale_guard_note(model, lib, stock)
    load = guard_pairs(load, block, exe)
    for line in lines:
        if notes is not None:          # N6: a caller without side effects (diffusion_plan) gets the lines back
            notes.append(line)
        elif say_line:
            say(line)
    return load, method


def scale_block_guard_stage(env, model, stock, scaled=None, a=None, n_cpu_side=True, lib=None, ncmoe=None, extra=()):
    """Interim guard (ENGINE-1652): when the model's experts carry a per-expert scale (NVFP4; expert_scale_tensors), the
    plugin's long-prompt GPU block gives WRONG output: it uploads only the used experts and renumbers their ids but uploads the scale unchanged, so the GPU reads
    another expert's scale. Measured on Inkling 2 Mini (perplexity KL check against stock, laptop RTX 4060 Laptop, b12969): KLD 1.19-1.62, the same top token 51-57 %,
    in the experimental and the track 3 plugin alike; block off KLD 0.003 and 98 %; the task check 118 of 202 right against stock's 153. Models without expert
    scales (Qwen) match stock's own GPU path exactly (prefill-1 fair KL). The launcher turns the block off (MOE_CACHE_GPU_MIN_TOKENS=0) for such models and says
    so, once, as the last word on the variable (after the looped-model rule's 32, --fast's 64 and the --no-op-offload stage). It switches itself off for a plugin
    build that packs the scales (lib_has_scale_pack, S7). A MOE_CACHE_GPU_MIN_TOKENS you set yourself wins, with a WARNING (S2). Not for stock runs. `scaled`
    overrides the decision (tests); else a.scale_guard (set once in _launch_plan) or scale_guard_needed. Returns env."""
    if stock:
        return env
    if scaled is not None:          # tests: the model is (not) scaled; the two decisions follow your values as at a real start
        exe = bool(scaled) and not exec_env()
    elif a is not None and hasattr(a, "exec_guard"):
        exe = bool(a.exec_guard)
    else:
        exe = exec_guard_needed(model, lib, stock, extra, a)
    if scaled is None and not exe and lib is not None and exec_guard_needed(model, lib, stock, extra, a):
        exe = True                  # D5a: a draft or MTP head file added after the first decision
        if a is not None:
            a.exec_guard = True
    if scaled is None:
        scaled = bool(getattr(a, "scale_guard", False)) if a is not None and hasattr(a, "scale_guard") else scale_guard_needed(model, lib, stock, extra, a)
        if not scaled and lib is not None and scale_guard_needed(model, lib, stock, extra, a):
            scaled = True           # D5a: a draft or MTP head file the launcher added after the first decision carries the scales
            if a is not None:
                a.scale_guard = True
    elif min_tokens_env()[0]:
        scaled = False
    unknown = (scaled or exe) and lib is not None and scale_state(model, extra, a) == "unknown"
    cpu_only = getattr(a, "cpu_only", False)
    if scaled and not cpu_only:
        cpu_side = cpu_side_experts(ncmoe, extra) if ncmoe is not None or extra else n_cpu_side       # N1: the real placement, -ot included
        say(scale_guard_line(a, cpu_side, unknown=unknown, exec_off=exe))
    elif exe:                      # E1: your MOE_CACHE_GPU_MIN_TOKENS keeps the block's say, not the executor's; E3: --cpu-only has no block but still the executor
        say(exec_guard_line(unknown))
    if not scaled:
        w = scale_guard_warning(model, lib, stock, extra, a) if lib is not None and min_tokens_env()[0] else None
        if w:
            say(w)
    w = exec_user_warning(model, lib, stock, extra, a) if lib is not None else None
    if w:
        say(w)
    return guard_pairs(env, scaled, exe)


def vulkan_listing(listing):
    """True when the server's own device list shows Vulkan devices and nothing else (LAUNCHER-1303 critic: where a looped model's relative-position bias is a dense buffer)."""
    kinds = re.findall(r"^\s+([A-Za-z]+)\d+: ", listing or "", re.M)
    return bool(kinds) and set(kinds) == {"Vulkan"}


def vk_devices_listed(listing):
    """PATCH-1674 G4: whether llama-server's own device list (--list-devices) names a Vulkan device: True / False, None when no list was read (the start then
    keeps the old behaviour)."""
    if not listing or not re.search(r"^\s+[A-Za-z]+\d+: ", listing, re.M):
        return None
    return bool(re.search(r"^\s+Vulkan\d+: ", listing, re.M))


def loop_bias_dense(a, gpu=None):
    """LAUNCHER-1303 critic: whether a looped model's dense relative-position bias buffer is counted (and planned at the rule's -ub, gguf_plan.loop_plan): only on a Vulkan
    llama-server (the PC's buffer lines, RX 9070 XT: 96 MiB at 4k -ub 128 = the formula). Not on CUDA (laptop 4060, b12642, -ub 2048, 4k: 547 MiB of compute in all, the dense
    bias alone would be 1536) nor where the backend is not known: there the plan stays as before 2026-11-25 (no bias counted)."""
    return bool(getattr(a, "vulkan_listing", False) or (gpu and str(gpu[0]).startswith("Vulkan")))


HYBRID_CUDA_BAD_BUILD = 12207          # CACHE-1199: the build --hybrid crashed on (CUDA illegal memory access at the first long-prompt block, 2026-11-16)


def hybrid_cuda_refusal(hybrid, listing, build):
    """CACHE-1199 (R22): --hybrid on a CUDA llama-server of build b12207 crashed with an illegal memory access at the first long-prompt block (cache1187-check, laptop
    RTX 4060; the plugin was then built against other ggml headers than that server: a header mismatch is the likely cause, not proven). The start now says so instead of
    crashing mid-prompt. Only the build that was seen failing is refused: no later build was tried with --hybrid, so none is claimed to work or to fail. Returns the
    refusal text, or None."""
    if not hybrid or build != HYBRID_CUDA_BAD_BUILD:
        return None
    if "CUDA" not in re.findall(r"^\s+([A-Za-z]+)\d+: ", listing or "", re.M):
        return None
    return (f"moe-cache: --hybrid is not supported with a CUDA llama-server of build b{HYBRID_CUDA_BAD_BUILD}: it crashed with an illegal memory access (CUDA) at the first "
            "long-prompt block there. Use a newer llama-server build (the kit's), or start without --hybrid (the GPU expert cache default works on this build).")


def cuda_only_listing(listing):
    """True when the server's own device list (`llama-server --list-devices`) shows one CUDA device and nothing else: the only setup the GPU expert cache default was measured on
    (CACHE-1187, one NVIDIA laptop, Linux). Read from the listing, never guessed from the machine."""
    kinds = re.findall(r"^\s+([A-Za-z]+)\d+: ", listing or "", re.M)
    return kinds == ["CUDA"]            # exactly one CUDA device: two cards (cache split across them) were not measured


def default_gpu_cache_stage(a, extra, ls, machine, listing, dense, stock_engine, gcache, ncmoe_user):
    """CACHE-1187 / LAUNCHER-1188 (owner 2026-11-16): `--gpu-cache auto` is the default where it was measured and nowhere else: Linux, a CUDA llama-server (device list: CUDA and nothing
    else), a MoE model that runs the stock engine with experts on the CPU side, a llama-server that has --moe-cache-mib. Off: --gpu-cache off (or any value you pass), --exact, --stock,
    --hybrid, --cpu-only, --multi-gpu, a draft model or MTP, dense models, the plugin engine, Windows / Vulkan / ROCm / SYCL / Metal, your own --n-cpu-moe / -cmoe / --moe-cache-mib / -ot after --.
    Returns the cache setting to use; says why when it turns it on."""
    if a.gpu_cache or gcache != "off" or machine.windows or a.exact or a.stock or a.hybrid or a.cpu_only or a.multi_gpu or dense or not stock_engine:
        return gcache
    if ncmoe_user is not None or a.n_cpu_moe is not None or not cuda_only_listing(listing):
        return gcache
    if any(x in ("--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe", "--moe-cache-mib", "-ot", "--override-tensor") or x.startswith(("--n-cpu-moe=", "--moe-cache-mib=")) for x in extra):
        return gcache
    if any(x in ("-md", "--model-draft", "draft-mtp") or x.startswith("--model-draft=") for x in extra):
        return gcache            # a draft model or MTP drafting with llama.cpp's cache: reported broken upstream (DOCS-090, #31497, fixed in b12207) and not tested here
    try:
        if "--moe-cache-mib" not in ls_help(ls, machine.run):
            return gcache
    except Exception:
        return gcache
    say("moe-cache: GPU expert cache on by default (--gpu-cache auto): Linux, a CUDA llama-server and a MoE model that fits in RAM, the combination it was measured on "
        "(one NVIDIA laptop, 35B model); the experts you use most stay on the GPU. --gpu-cache off or --exact turns it off")
    return "auto"


def gpu_cache_no_size_text(gcache, tuned, static):
    """LAUNCHER-1361: the line printed when --gpu-cache gave no usable cache size, saying what really happened: an odd value of yours, no planner answer, an answer with no GPU
    information, or the tuner's own answer (a cache would be under 1.5 GiB or 4 % of the experts, so the placement's static layers are used). static = n_cpu_moe the plan falls back to."""
    tail = "using the planner's static GPU layers"
    if gcache != "auto":
        return f"moe-cache: --gpu-cache {gcache}: not off, auto or a number of MiB, {tail}"
    if not tuned:
        return f"moe-cache: --gpu-cache: could not work out a size (planner unavailable?), {tail}"
    if tuned.get("static_n_cpu_moe") is None:
        return f"moe-cache: --gpu-cache: no cache: the planner has no GPU memory information for this model, {tail}"
    return (f"moe-cache: --gpu-cache: no cache: the tuner found it would be under 1.5 GiB or under 4 % of the experts; {tail} "
            f"(experts of {static} layers stay on the CPU side)")


def gpu_cache_room_check(gcmib, tuned):
    """LAUNCHER-1844: a numeric --gpu-cache against the GPU room the tuner planned with (tuned["cache_room_mib"]: the card's free memory after the rest of the model, the KV
    cache, the compute buffer, the reserve, the long-prompt block on the plugin path and, with MTP, the draft's own compute buffer that a cache needs; every expert on the CPU
    side; the same room an auto cache is sized from; room_mib for a plan from before that key). A bigger cache is cut to the room; a room under 512 MiB refuses the cache
    (the caller then uses the planner's static GPU layers). No room figure (no tuner ran, or no GPU memory information): the size stands and a line says it was not checked.
    --multi-gpu does not split a --gpu-cache plan (multi_gpu_apply: "the one-card plan stands"), so this is the one card's room. Returns the size to use as text ("" = no cache)."""
    t = tuned or {}
    room = t.get("cache_room_mib", t.get("room_mib"))
    if room is None:
        say(f"moe-cache: --gpu-cache: {gcmib} MiB not checked against the GPU's free memory (the planner gave no room figure for this plan): "
            "a cache bigger than the card can hold fails the load or spills into shared GPU memory")
        return gcmib
    room = int(room)
    if int(gcmib) <= room:
        return gcmib
    left = ("after the rest of the model, the KV cache, the compute buffer and the reserve" + ("" if not t.get("plugin") else ", and the long-prompt GPU block's room") + " (planner estimate)")
    if room < 512:
        say(f"moe-cache: --gpu-cache: {gcmib} MiB refused: only {max(room, 0)} MiB of GPU memory is left {left}, using the planner's static GPU layers")
        return ""
    say(f"moe-cache: --gpu-cache: {gcmib} MiB capped to {room} MiB: the GPU memory left {left}; a bigger cache fails the load or spills into shared GPU memory")
    return str(room)


def gpu_cache_stage(a, extra, env, ls, model, listing, gcache, ncmoe, tuned, stock, profile, machine, ctx=None):
    """ENGINE-029, stage "GPU expert cache and hybrid bank": the size of llama.cpp's GPU expert cache (--gpu-cache auto/MiB, capped by one Vulkan device buffer), or the hybrid bank (--hybrid); both put every expert on the CPU side (n_cpu_moe 999). env and extra grow in place. Returns n_cpu_moe as text."""
    LAUNCHER_CACHE[0] = False
    placeholder = getattr(a, "n_cpu_moe", None) is None and ncmoe == "999" and bool(tuned) and tuned.get("static_n_cpu_moe") is not None
    static = str(tuned["static_n_cpu_moe"]) if placeholder else ncmoe          # the placement's static layers (planner map fix 1: no more plan.py answer to fall back on)
    if gcache != "off" and placeholder and static == "0":
        ncmoe = "0"                       # every expert fits the GPU: no cache needed (the old plan.py "0" did this)
    if gcache != "off" and ncmoe != "0":
        gcmib = gcache
        if gcache == "auto":
            gcmib = str(tuned["gpu_cache_mib"]) if tuned and tuned["gpu_cache_mib"] else ""
            for w in (tuned or {}).get("why", []):
                say("moe-cache: tuner: " + w)
        if not gcmib.isdigit():
            say(gpu_cache_no_size_text(gcache, tuned, static))
            gcmib = ""
        else:
            cap, lim = machine.vk_cache_cap(ls, model, listing)
            if cap is not None and int(gcmib) > cap:
                say(f"moe-cache: --gpu-cache: {gcmib} MiB capped to {cap} MiB: on Vulkan each of llama.cpp's cache banks must fit in one device buffer "
                    f"({lim / 2**20:.0f} MiB on this GPU), a bigger cache aborts the load")
                gcmib = str(cap)
            if gcache != "auto":
                gcmib = gpu_cache_room_check(gcmib, tuned)
        if gcmib and int(gcmib) < 512:
            say(f"moe-cache: --gpu-cache: {gcmib} MiB is under the smallest useful cache (512 MiB), using the planner's static GPU layers"); gcmib = ""
        if not gcmib:
            ncmoe = static                # "using the planner's static GPU layers": the placement's own answer
        if gcmib:
            ncmoe = "999"; extra += ["--moe-cache-mib", gcmib]; env.append(("MOE_CACHE_GPU_CACHE", "1")); LAUNCHER_CACHE[0] = True
            say(f"moe-cache: GPU expert cache of {gcmib} MiB; " + ("llama.cpp keeps the hottest experts on the GPU" if stock else "all experts are managed by the plugin (RAM) and the hottest ones are computed on the GPU"))
    a.hybrid_applied = None if not a.hybrid else ncmoe != "0"          # LAUNCHER-1790: read by the tests and the plan record
    if a.hybrid and ncmoe != "0":
        ncmoe = "999"; env.append(("MOE_CACHE_HYBRID", os.environ.get("MOE_CACHE_HYBRID", "auto")))
        say("moe-cache: --hybrid (experimental): ON: every expert goes to the CPU side and the most used ones are computed on the GPU from a bank, the rest on the CPU in parallel "
            "(output no longer identical to stock); the server's own 'moe-cache: hybrid:' lines say what the bank holds ('GPU bank of N experts in M layers'), or why there is none")
        if not os.path.isfile(profile):
            say(f"moe-cache: --hybrid: no usage profile yet ({profile}): the bank is chosen from it, so this first session runs without one")
    elif a.hybrid:
        # LAUNCHER-1790 (rule 8, PC 12-26 Inkling-2-Mini UD-IQ4_XS): the placement left no expert layer to --n-cpu-moe, so the bank was never asked for, and nothing said so
        why = (hybrid_not_applied_ot if cpu_side_experts(ncmoe, extra) else
               "every expert fits in GPU memory (--n-cpu-moe 0), so a GPU bank has nothing to add")
        say(f"moe-cache: --hybrid not applied: {why}; this start runs without it", err=True)
    return ncmoe


hybrid_not_applied_ot = ("the expert placement here is an -ot rule (experts of some layers on the CPU, the rest kept on the GPU; the launcher's own or yours), and the GPU bank "
                         "is built only for a plan that puts every expert on the CPU side (--n-cpu-moe 999)")


def host_reserve_mib(cram, agent, ckpt_mib=0):
    """The host memory (MiB) the plugin keeps free for llama-server's prompt cache: the cache size (0 for none / unlimited) plus, for the conversation in use,
    the larger of 1 GiB for the agent's slots and its context checkpoints (LAUNCHER-1650, ckpt_reserve_mib)."""
    return max(int(cram), 0) + max(1024 if agent else 0, int(ckpt_mib or 0))


def ckpt_reserve_mib(model, ctx, kv, extra):
    """LAUNCHER-1650 (rule 8): (MiB, checkpoints, MiB each) of host RAM the context checkpoints of ONE conversation reach at this context: --ctx-checkpoints
    (the launcher passes 8 in agent mode; llama-server's default CKPT_DEFAULT otherwise) x one checkpoint at min(ctx, the window) (gguf_plan.ckpt_bytes).
    PC 030 (2026-12-23, Inkling-2-Mini UD-IQ4_XS, 8k, --ram 12): 8 checkpoints of up to 163.7 MiB grew inside the same --ram limit as the expert cache, whose
    budget fell 9.36 -> 7.61 GiB under the CPU-held experts with no word; decode lost about 9 %. None when the size is unknown or 0."""
    try:
        planner_path()
        import gguf_plan
        one = gguf_plan.ckpt_bytes(model, kv_q8=kv, tokens=int(ctx) if ctx else None)
    except Exception:
        return None
    if not one:
        return None
    cp = arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    n = int(cp) if cp is not None and re.fullmatch(r"[0-9]+", str(cp)) else CKPT_DEFAULT
    if n <= 0:
        return None
    each = one / 2**20
    return int(n * each + 0.999), n, each


DEEP_CKPT_MAX = 32            # SERVER-1743: llama-server's own --ctx-checkpoints default; the PC screens (n1226p1743) kept 32 and needed more than 16
DEEP_CKPT_MIN = 12            # fewer than this fit: keep the old plan (8 in agent mode, the server's own otherwise); cap16 lost depth 24 on both models
DEEP_CKPT_SHARE = 16          # the model does not fit in the server's memory: checkpoints may take at most 1/16 of it from the expert cache (our pick, not measured)


def deep_ckpt_plan(model, ctx, extra, size, avail, help_text, *, agent=False, off=None):
    """SERVER-1743 (rule 6, PC 2026-12-26 n1226p1743, plain llama-server b13565, n=1 screens, forecast): llama-server thins its context checkpoints by
    --checkpoint-min-step (8192), so in a conversation of short requests no checkpoint survives behind the last ~8k tokens and an edit further back reads the
    whole prompt again (server-context.cpp 2983-3018). --checkpoint-min-step 0 with 32 checkpoints kept them: an edit 12 requests back re-read 15,239 instead
    of 53,119 tokens (Qwen3.8-27B, 64k) and 29,519 instead of 102,393 (Qwen3.6-35B-A3B, 128k); the requests in between read the same tokens in every arm.
    -> dict(n, each, mib, source, line, args) or None when it does not apply (not a model with checkpoints, a server without the flag, your own
    --ctx-checkpoints / --checkpoint-min-step / MOE_CACHE_CKPT, or off). The fit: n = how many checkpoints of `each` MiB fit in the RAM left after the
    model file and STOCK_HEADROOM (half of avail - size - STOCK_HEADROOM), or in 1/DEEP_CKPT_SHARE of avail when that is less; at most DEEP_CKPT_MAX; under DEEP_CKPT_MIN = None."""
    if off:
        return None
    if arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints") is not None or arg_after(list(extra), "--checkpoint-min-step") is not None:
        return None
    if str(os.environ.get("MOE_CACHE_CKPT", "")).isdigit():
        return None
    if not help_text or "--checkpoint-min-step" not in str(help_text):
        return None
    try:
        planner_path()
        import gguf_plan
        one = gguf_plan.ckpt_bytes(model, kv_q8=False, tokens=int(ctx) if ctx else None)     # f16 KV: the larger size, so the fit is on the safe side
    except Exception:
        return None
    if not one or not avail:
        return None
    each = one / 2**20
    # critic 1767f5d9 F1: the RAM left beside the model also holds the KV cache on the CPU side, compute buffers and the prompt cache, so the room is
    # half of what is left after decide()'s own STOCK_HEADROOM, not all of it
    spare = max(avail - size - STOCK_HEADROOM, 0.0) / 2**20 / 2 if size and avail > size else 0.0
    share = avail / 2**20 / DEEP_CKPT_SHARE
    room, source = ((spare, "half the RAM left after the model file and a 1.5 GB headroom") if spare >= share
                    else (share, f"1/{DEEP_CKPT_SHARE} of the server's memory (our pick, not measured)"))
    n = min(DEEP_CKPT_MAX, int(room // each))
    if n < DEEP_CKPT_MIN:
        return None
    mib = int(n * each + 0.999)
    line = (f"moe-cache: context checkpoints: {n} kept deep (--ctx-checkpoints {n} --checkpoint-min-step 0, so an edit far back in a conversation is not "
            f"read again from the start), about {each:.0f} MiB each = {mib / 1024:.2f} GiB, fitted to {room / 1024:.1f} GiB = {source} "
            f"(the server's memory {avail / 2**30:.1f} GiB, measured at start); --no-deep-checkpoints turns it off")
    return {"n": n, "each": each, "mib": mib, "source": source, "line": line, "args": ["--ctx-checkpoints", str(n), "--checkpoint-min-step", "0"]}


def deep_ckpt_stage(a, extra, model, ctx, ls, machine, size, avail):
    """SERVER-1743: add the deep checkpoints (deep_ckpt_plan) to extra in place, before agent_stage (which then keeps them instead of its 8). Off with
    --no-deep-checkpoints, MOE_CACHE_DEEP_CKPT=0, --exact or --stock (the comparison arm); each says so in one line when the model has checkpoints."""
    off = ("--no-deep-checkpoints" if getattr(a, "no_deep_ckpt", False) else "MOE_CACHE_DEEP_CKPT=0" if str(os.environ.get("MOE_CACHE_DEEP_CKPT", "")).strip().lower() in ("0", "off", "false", "no")
           else "--exact" if a.exact else "--stock" if getattr(a, "stock", False) else None)      # the --stock comparison arm, not the stock engine
    a.deep_ckpt = None
    a.deep_ckpt_row = None
    has = bool(ckpt_reserve_mib(model, ctx, False, extra))
    if off:
        if not getattr(a, "stock", False) and has:
            say(f"moe-cache: context checkpoints: deep checkpoints off ({off}): llama-server's own spacing (one per 8192 tokens at most) is kept")
            a.deep_ckpt_row = (0, "user", f"{off}: llama-server's own spacing")
        return None
    if not has:                     # no window layers or recurrent state: no checkpoints, and no --help probe
        return None
    try:
        help_text = ls_help(ls, machine.run) if machine else ls_help(ls)
    except Exception:
        help_text = None
    plan = deep_ckpt_plan(model, ctx, extra, size, avail, help_text, agent=a.agent)
    if plan:
        extra += plan["args"]
        a.deep_ckpt = plan
        a.deep_ckpt_row = (plan["n"], "probe", f"{plan['n']} x about {plan['each']:.0f} MiB, fitted to {plan['source']} (the server's memory, measured at start)")
        say(plan["line"])
    elif has:
        a.deep_ckpt_row = (0, "probe", "not applied: your own checkpoint flags, a llama-server without --checkpoint-min-step, or fewer than "
                           f"{DEEP_CKPT_MIN} fit in the RAM left")
    return plan


def prompt_cache_fit_mib(state_parts, ctx, extra, mem_limit_bytes):
    """The --cache-ram of MOE_CACHE_PROMPT_CACHE_MIB=fit (prompt_cache_fit_info's "alloc"); None when the state size is unknown."""
    info = prompt_cache_fit_info(state_parts, ctx, extra, mem_limit_bytes)
    return info["alloc"] if info else None


def prompt_cache_fit_info(state_parts, ctx, extra, mem_limit_bytes):
    """PREFILL-093 (opt-in MOE_CACHE_PROMPT_CACHE_MIB=fit): the --cache-ram that holds ONE conversation filling the whole context (KV + recurrent state + its
    checkpoints: a long chat of many turns, the larger of the two estimates), capped at a quarter of the memory the server may use (mem_limit_bytes; None =
    no cap). llama-server drops an idle conversation whose state is bigger than --cache-ram without an error (a log line 'exceeds cache size limit ...,
    skipping'; laptop 2026-12-15, Qwen3.5-0.8B, 16k tokens, unified KV: 16,000 tokens read again, tests/live/slot_swap_repro.py), so a 2048 MiB cache loses a long
    conversation that another request displaces. None when the state size is unknown. The fixed 2048 MiB / 0 rule is unchanged unless the variable is set.
    Returns {"need": the full estimate, "alloc": what is set, "limit": None or why alloc is smaller, "ckpt": checkpoints counted (CKPT_PER_PROMPT + one per
    step tokens, at most ckpt_max: the start line says all three, critic 7d636f2a low 1), "step": the interval used, "ckpt_max": the server's checkpoint limit}
    (Codex 65e992aa: the start line says the estimate, the allocation and what limited it; the checkpoint interval is the server's, --checkpoint-min-step included)."""
    if not state_parts or not ctx:
        return None
    cp = arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    max_ckpt = int(cp) if cp is not None and re.fullmatch(r"[0-9]+", str(cp)) else CKPT_DEFAULT
    step = ckpt_min_step(extra)
    n = min(max_ckpt, CKPT_PER_PROMPT + int(ctx) // step)
    need = max(int(conv_state_mib_ckpt(state_parts, int(ctx), n)) + 1, 0)
    alloc, limit = need, None
    if mem_limit_bytes and int(mem_limit_bytes / 4 / 2**20) < need:
        alloc, limit = max(int(mem_limit_bytes / 4 / 2**20), 0), "a quarter of the memory the server may use"
    return {"need": need, "alloc": alloc, "limit": limit, "ckpt": n, "step": step, "ckpt_max": max_ckpt}


def prompt_cache_stage(a, extra, env, ls, machine, win, dry, state_parts=None, ctx=None, ckpt=None, stock=False):
    """ENGINE-029, stage "prompt cache": llama-server's --cache-ram (8 GiB by default, which competes with the expert cache): 2 GiB, 0 below 16 GB of memory, MOE_CACHE_PROMPT_CACHE_MIB, cut to what Windows' free commit can carry; and the host reserve told to the plugin. Yours after -- always wins. extra and env grow in place. Returns the cache size as text or None."""
    cram = arg_after(extra, "--cache-ram", "-cram")
    min_state = conv_state_mib_ckpt(state_parts, MIN_CACHED_TOKENS, CKPT_PER_PROMPT) if state_parts else None      # LAUNCHER-1473: a cache below this keeps nothing
    cram_auto = False             # True when the launcher chose it (yours after -- always wins)
    if cram is None:
        try:
            if "--cache-ram" in ls_help(ls, machine.run):
                # below 16 GB the reserve is a large share of the expert cache (Qwen3.6-35B at 12 GB: 16.9 tok/s with 2048 MiB, 19.2 with 512, 22.6 with 0;
                # RESULTS 44). The prompt cache only helps when one server switches between conversations; a single chat reuses its slot either way
                lim = machine.mem_for_server(a.ram)
                cram = "0" if lim and lim < 16e9 else "2048"
                # idea L05 (MOE_CACHE_PROMPT_CACHE_MIB=N, unset = the rule above): set the prompt cache from evidence instead of the fixed split (0 = off); the number
                # to use is the one where the saved reprocessing stops paying for the expert-cache RAM it takes (tools/agent_bench.py at two settings)
                pcm = os.environ.get("MOE_CACHE_PROMPT_CACHE_MIB", "")
                floored = False
                fit = prompt_cache_fit_info(state_parts, ctx, extra, lim) if pcm == "fit" else None
                if pcm == "fit" and fit is None:
                    say("moe-cache: MOE_CACHE_PROMPT_CACHE_MIB=fit: the model's state size is unknown here, so the usual rule stays")
                if fit is not None:
                    pcm = str(fit["alloc"])       # PREFILL-093: the usual size is not touched unless this opt-in is set
                    est = (f"MOE_CACHE_PROMPT_CACHE_MIB=fit: one conversation of the full {int(ctx) // 1024}k context with {fit['ckpt']} checkpoints "
                           f"({CKPT_PER_PROMPT} per chat prompt plus one per {fit['step']} tokens, at most {fit['ckpt_max']}) needs about {fit['need']} MiB, an estimate, not measured on the PC")
                    if fit["limit"]:
                        say(f"moe-cache: prompt cache {fit['alloc']} MiB, less than the {fit['need']} MiB it needs ({est}; limited by {fit['limit']}): "
                            "a replaced conversation longer than the cache holds is read again (the line below says about how long)")
                    else:
                        say(f"moe-cache: prompt cache {fit['alloc']} MiB ({est}): a replaced conversation of the full context should come back without being read again, "
                            "unless the cache is cut below (Windows commit)")
                if re.fullmatch(r"[0-9]+", pcm):
                    cram = pcm
                elif cache_floor_mib(cram, min_state) != int(cram):
                    floored = True      # LAUNCHER-1473: the rule's size cannot hold even a small conversation
                    say(f"moe-cache: prompt cache: 0 MiB instead of {cram}: a {MIN_CACHED_TOKENS // 1024}k-token conversation with its {CKPT_PER_PROMPT} checkpoints already needs about {int(min_state)} MiB "
                        "(KV cache + recurrent state), and llama-server silently skips a saved state bigger than its cache; -- --cache-ram MiB sets it")
                    cram = "0"
                extra += ["--cache-ram", cram]
                cram_auto = True
                if not re.fullmatch(r"[0-9]+", pcm) and not floored:
                    say(f"moe-cache: prompt cache: {cram} MiB (our-PC rule, not measured: 0 when the server may use under 16 GB, else 2048 MiB (the 16 GB cut-off was never swept); -- --cache-ram MiB sets it)")
        except Exception:
            pass
    if win:     # XA-3: llama-server's own buffers and Vulkan's GPU memory need Windows commit (RAM + page file), not only free RAM
        if not dry:
            warn_heavy_background()
        ctot, cfree = machine.win_commit()
        if ctot and cfree is not None:
            say(f"moe-cache: Windows memory: RAM {(machine.win_memory()[1] or 0) / 1e9:.1f} GB free; commit {cfree / 1e9:.1f} GB free of {ctot / 1e9:.1f} GB (RAM + page file)")
            if cram_auto and re.fullmatch(r"[0-9]+", str(cram)) and not commit_check_on(a, machine):
                fit, short = commit_plan(cfree, a.vram, int(cram), min_state_mib=min_state)
                if fit < int(cram):
                    extra[len(extra) - 1 - extra[::-1].index("--cache-ram") + 1] = str(fit)
                    room = commit_plan(cfree, a.vram, int(cram))[0]
                    if fit == 0 and room > 0:
                        say(f"moe-cache: prompt cache {cram} -> 0 MiB: Windows' free commit leaves room for {room} MiB, and a {MIN_CACHED_TOKENS // 1024}k-token (with its {CKPT_PER_PROMPT} checkpoints) "
                            f"conversation already needs about {int(min_state)} MiB, so a cache that small would keep nothing (llama-server skips a saved state "
                            "bigger than its cache)", err=True)
                    else:
                        say(f"moe-cache: prompt cache {cram} -> {fit} MiB so llama-server stays inside Windows' free commit (other programs hold the rest)", err=True)
                    cram = str(fit)
                if short:
                    say(f"moe-cache: WARNING: Windows commit is nearly full ({cfree / 1e9:.1f} GB free of {ctot / 1e9:.1f} GB): llama-server may fail to allocate "
                        "memory and stop. Close big programs, or set the page file to system-managed (or larger) in Windows' Advanced system settings", err=True)
    say(prompt_cache_note(cram, extra, a.agent))
    if (reach := cache_reach_line(cram, state_parts, ctx or 0, extra, keep_idle=idle_keep_on(a, ls))):
        say(reach)
    # critic d76e9601 N1 (main 12-23): the checkpoint reserve is for agent mode only (its 8 checkpoints per conversation); outside agent mode it would size the expert
    # cache about 2 GiB smaller from the first turn for llama-server's default 32 checkpoints, a default change that is the owner's (NEEDS_OWNER line by main)
    ck_env = os.environ.get("MOE_CACHE_CKPT_RESERVE", "").strip().lower()
    ck_off = "--no-ckpt-reserve" if getattr(a, "no_ckpt_reserve", False) else "MOE_CACHE_CKPT_RESERVE=0" if ck_env in ("0", "false", "no", "off") else None
    deep = getattr(a, "deep_ckpt", None)          # SERVER-1743: deep checkpoints are kept in every mode, so their RAM is kept free in every mode
    ck = ckpt[0] if (ckpt and (a.agent or deep) and not ck_off) else 0
    # critic 2eac1dfd C4: the plan file shows the reserve (setting ckpt_reserve_mib), on or off and why
    a.ckpt_reserve_row = (None if stock else (ck, "constant", f"{ckpt[1]} checkpoints of about {ckpt[2]:.0f} MiB at this context, from the model's header ({'deep checkpoints' if deep else 'agent mode'})") if ck
                          else (0, "user", f"{ck_off}: agent mode keeps its old 1 GiB") if (ckpt and a.agent and ck_off)
                          else (0, "constant", "not agent mode: llama-server's checkpoints are not reserved") if ckpt
                          else (0, "constant", "no checkpoint size for this model (no window layers or recurrent state in its header)"))
    if ckpt and a.agent and ck_off and not stock:          # LAUNCHER-1650 (rule 6): the reserve's own off flag
        say(f"moe-cache: context checkpoints: no host RAM kept free for them ({ck_off}): agent mode keeps its old 1 GiB; up to {ckpt[1]} checkpoints "
            f"of about {ckpt[2]:.0f} MiB each ({ckpt[0] / 1024:.2f} GiB) can then shrink the expert cache as they grow")
    if ck and not stock:
        a.ckpt_reserve = ckpt
        say(f"moe-cache: context checkpoints: up to {ckpt[1]} per conversation, about {ckpt[2]:.0f} MiB each at this context (the model's "
            f"window layers and recurrent state, from its header): {ck / 1024:.2f} GiB of host RAM kept free for them before the expert cache is sized "
            f"(they grow inside the same memory limit). -- --ctx-checkpoints N changes how many")
    if cram is not None and re.fullmatch(r"[0-9-]+", cram):
        env.append(("MOE_CACHE_HOST_RESERVE_MIB", str(host_reserve_mib(cram, a.agent, ck))))
    elif a.agent or ck:
        env.append(("MOE_CACHE_HOST_RESERVE_MIB", str(max(1024 if a.agent else 0, ck))))     # told to the plugin directly instead of it parsing our command line
    return cram


def stock_env_stage(a, env, stock, ncmoe, size, avail, method, dense=False):
    """ENGINE-029, stage "stock llama-server": a model that fits (or --stock) runs without the plugin: one line says so, every plugin setting leaves the environment, and a short-batch GPU offload threshold (T5, RESULTS 68) is added. Returns (environment, method)."""
    if stock:
        if a.stock:
            say("moe-cache: --stock: running stock llama-server without the plugin, as asked (to compare; a model bigger than RAM is read through the file cache)")
        elif getattr(a, "api_stock", None):
            say(a.api_stock, err=True)
        else:
            say(f"moe-cache: the model ({size / 1e9:.1f} GB) fits in the memory it may use ({avail / 1e9:.1f} GB): running stock llama-server without the plugin, "
                "which is usually the better choice when everything fits. --always-plugin to use the plugin anyway.")
        env = [(k, v) for k, v in env if not (k.startswith("MOE_CACHE") or k in ("LD_PRELOAD", "GGML_BACKEND_PATH", "LD_LIBRARY_PATH"))]
        method = "none (stock)"
        if not dense and size and avail and fits_ram_stable(getattr(a, "model", "") or "", size, avail, getattr(a, "ram", None), cap=getattr(a, "mem_cap_now", None)) and not os.environ.get("GGML_OP_OFFLOAD_MIN_BATCH") and (ncmoe != "0" or getattr(a, "loop_min_batch", None)):      # MoE only (DECODE-1168): measured with CPU expert layers; a dense layer split never had it measured
            # llama.cpp copies every CPU-held expert to the GPU for a batch of 32+ tokens (~1 s for Nemotron Bolt on the PC); the server cuts a prompt
            # 4 tokens before its end for a checkpoint, so every prompt of 36+ tokens paid it. Short batches are faster on the CPU (T5, RESULTS 68)
            env.append(("GGML_OP_OFFLOAD_MIN_BATCH", str(min(STOCK_OFFLOAD_MIN_BATCH, getattr(a, "loop_min_batch", None) or STOCK_OFFLOAD_MIN_BATCH))))      # a looped model with op-offload on: no higher than its -ub
    return env, method


def prompt_offload_stage(a, env, stock, gcache="off"):
    """PROMPT-1362 (PROTOTYPE, opt-in, not measured as a default): MOE_CACHE_PROMPT_OFFLOAD=1 in your environment, on the path where a model that fits in RAM runs through the
    plugin (partial offload), makes the hybrid: long batches go to llama.cpp's own op offload (as stock llama-server runs them), decode-sized ones stay with the plugin's executor.
    The placement is then planned as for stock (no room for the plugin's long-prompt block, a.plan_plugin False) and stock's short-batch threshold GGML_OP_OFFLOAD_MIN_BATCH is set.
    Not with --exact (R19: everything off), --stock, --hybrid, --fast or a GPU expert cache. Sets a.prompt_offload; appends to env."""
    a.prompt_offload = False
    want = os.environ.get("MOE_CACHE_PROMPT_OFFLOAD", "")
    if not prompt_offload_wanted(want):
        return env
    why = ("--stock or a model that runs stock" if stock else "--exact" if a.exact else ("it needs the launcher's own partial-offload path for a model that fits in RAM, which --always-plugin does not take" if getattr(a, "always_plugin", False) else "it is only for the launcher's partial-offload path (a model that fits in RAM and runs the plugin for its own reasons)")
           if not getattr(a, "partial_offload", False) else "--hybrid" if a.hybrid else "--fast" if a.fast else "a GPU expert cache" if gcache != "off" else None)
    if why:
        env[:] = [(k, v) for k, v in env if k != "MOE_CACHE_PROMPT_OFFLOAD"]
        env.append(("MOE_CACHE_PROMPT_OFFLOAD", "0"))
        say(f"moe-cache: MOE_CACHE_PROMPT_OFFLOAD ignored: {why}")
        return env
    a.prompt_offload = True
    env[:] = [(k, v) for k, v in env if k != "MOE_CACHE_PROMPT_OFFLOAD"]
    env.append(("MOE_CACHE_PROMPT_OFFLOAD", want))
    if not os.environ.get("GGML_OP_OFFLOAD_MIN_BATCH"):
        env.append(("GGML_OP_OFFLOAD_MIN_BATCH", str(STOCK_OFFLOAD_MIN_BATCH)))
    say(f"moe-cache: hybrid (MOE_CACHE_PROMPT_OFFLOAD={want}, from your environment; PROTOTYPE; read prompts slower than the default in our one Windows test): long prompts run through llama.cpp's own GPU offload, decode through the "
        f"plugin's executor; layers planned as for stock llama-server, GGML_OP_OFFLOAD_MIN_BATCH="
        f"{os.environ.get('GGML_OP_OFFLOAD_MIN_BATCH') or STOCK_OFFLOAD_MIN_BATCH} ({'yours' if os.environ.get('GGML_OP_OFFLOAD_MIN_BATCH') else 'the stock setting'})")
    return env


def leave_room_stage(a, env, extra, pinargs, machine):
    """ENGINE-029, stage "--leave-room": lower priority for llama-server and, unless threads are pinned or given, two physical cores left free. Returns the arguments for llama-server (a new list when -t was added)."""
    if a.leave_room:
        env.append(("MOE_CACHE_LEAVE_ROOM", "1"))      # run_child_once starts llama-server at a lower priority
        if not pinargs and not any(x in ("-t", "--threads") or x.startswith("--threads=") for x in extra):
            extra = extra + ["-t", str(max(1, machine.physical_cores() - LEAVE_ROOM_FREE_CORES))]    # hybrid CPUs keep their performance-core pinning
            say(f"moe-cache: --leave-room: {LEAVE_ROOM_FREE_CORES} CPU cores left free (-t {extra[-1]})")
    return extra


def multi_gpu_stage(a, env, extra, mg, model, ctx, kv_q8, ub, gcache, ncmoe, ncmoe_user, tuned, stock, machine, win):
    """ENGINE-029, stage "--multi-gpu" (PROTOTYPE): the split across the cards and the second card for the long-prompt block. Returns (n_cpu_moe, arguments for llama-server)."""
    a.mg_placed = False
    a.mg_ub_over = False
    if mg:
        extra_before = extra
        ncmoe, extra = multi_gpu_apply(mg, a, extra, model, ctx, kv_q8, ub, gcache, ncmoe, ncmoe_user, tuned, machine, win)
        a.mg_placed = extra is not extra_before          # the model is split across the cards (multi_gpu_apply returns the arguments unchanged when it does not split)
        if extra is not extra_before and not stock and not os.environ.get("MOE_CACHE_GPU_DEV2"):
            # N3/MG5 (PROTOTYPE): the plugin's long-prompt block may also use the second card of the --device list when it does not fit on the first
            env.append(("MOE_CACHE_GPU_DEV2", "auto"))
            say("moe-cache: --multi-gpu: the plugin's long-prompt GPU block may use the second card too (MOE_CACHE_GPU_DEV2=auto, PROTOTYPE)")
    return ncmoe, extra


def dense_k_ran(a, ot, extra, real_room=None):
    """LAUNCHER-1839 part 3 r2 (critic a56dc14c F1): on a dense start the room stage marked (REAL_ROOM["dense_learn"]), set REAL_ROOM["dense_k"] to the count of layers whose
    FFN weights this command really puts in RAM: the blocks of our -ot (learned or the FFN split's), 0 for llama.cpp's own placement; unset when your own -ot or
    --no-ffn-ram decides (the record then learns nothing). The learned count's start line is said only here, where it is applied."""
    rr_ = REAL_ROOM if real_room is None else real_room
    rr_.pop("dense_k", None)
    if not rr_.get("dense_learn"):
        return None
    if ot:
        m = re.match(r"blk\\\.\(([0-9|]+)\)", ot)
        if m:
            rr_["dense_k"] = len(m.group(1).split("|"))
            if getattr(a, "dense_ffn_k", None) and getattr(a, "dense_ffn_line", None):
                say(a.dense_ffn_line, err=True)
    elif not getattr(a, "no_ffn_ram", False) and not any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra):
        rr_["dense_k"] = 0
    return rr_.get("dense_k")


def head_cpu_part(a, r):
    """LAUNCHER-1067: the -ot rule for the output head when the dense plan r (dense_ffn_split or dense_gpu_fit) moved it to host RAM, with its start line; None otherwise.
    With --head-cpu asked and nothing to do, a line says why (R22: never a silent ignore)."""
    if not head_cpu_on(a):
        return None
    if not r or not r.get("head_cpu"):
        h = (r or {}).get("head") or {}
        why = ("the model and its KV cache fit the GPU" if r and (r.get("fits_all") or r.get("fits")) else
               "the model has no output head tensor" if r and not h.get("bytes") else "no dense GPU plan was made")
        say(f"moe-cache: --head-cpu: the output head stays where llama.cpp puts it ({why})")
        return None
    h = r["head"]
    planner_path()
    from gguf_plan import head_cpu_rule
    say(f"moe-cache: --head-cpu (opt-in, not measured): the output head ({h['tensor']}{', tied to the input embedding' if h['tied'] else ''}, {h['bytes'] / 2**20:.0f} MiB) stays in host RAM, "
        "memory-mapped from the GGUF, before any FFN layer: decode reads it from RAM every token, a prompt only for its logits rows (-ot; --no-head-cpu turns it off)")
    return head_cpu_rule(h["tensor"])


def dense_ffn_override(a, model, ctx, kv_q8, vram_user, machine, extra, mm_bytes=0):
    """Owner lever (a), LAUNCHER-732: a pure-attention dense model bigger than the GPU keeps attention, KV and most weights on the GPU and sends the FFN weights of the last
    layers to the RAM (-ot), instead of llama.cpp's layer split, whose CPU layers also compute attention over their KV (14B at 32k: 0.9 tok/s split vs 3.4-4.0 this way).
    Returns the -ot text or None (then --fit places the layers). --no-ffn-ram turns it off; your own -ot / -ngl after -- stand."""
    if getattr(a, "no_ffn_ram", False):
        say("moe-cache: dense model: FFN weights stay where llama.cpp's --fit puts them (--no-ffn-ram)")
        return None
    if any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra):
        say("moe-cache: dense model: your own -ot after -- stands; no FFN-in-RAM placement of ours")
        return None
    k = getattr(a, "dense_ffn_k", None)
    if k:          # LAUNCHER-1839 part 3 r2: a learned count (an earlier start of this plan shape spilled into shared GPU memory); the start line said it (bin/mcinc_loads.py)
        try:
            planner_path()
            from gguf_plan import ffn_layers
            ffn, blocks, n_next = ffn_layers(model)
            main = sorted(b for b in ffn if b < blocks - n_next)
            off = main[-int(k):]
            if off:
                return "blk\\.(" + "|".join(str(b) for b in off) + ")\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
        except Exception as e:
            say(f"moe-cache: dense model: the learned FFN-in-RAM count could not be applied ({type(e).__name__}: {e}); the usual placement below", err=True)
        a.dense_ffn_k = None          # not applied: the usual placement below decides, and its own count is what the record learns (critic a56dc14c F1)
    why = []
    try:
        planner_path()
        from gguf_plan import dense_ffn_split
        free = float(a.vram) * 2**30 if a.vram else machine.free_vram_bytes()
        if free and mm_bytes:
            free_before = free
            free = max(free - (mm_bytes + MMPROJ_VRAM_HEADROOM), 0.0)           # a vision projector's weights and compute buffer sit in VRAM too (same as the tuner)
            if free == 0.0:      # LAUNCHER-1514: the projector took it all: say that, not "the GPU reports 0 free" (the card has memory)
                say(f"moe-cache: dense model: no FFN-in-RAM placement, llama.cpp's --fit places the layers: the free GPU memory ({free_before / 2**20:.0f} MiB) is all taken by the vision projector and its headroom ({(mm_bytes + MMPROJ_VRAM_HEADROOM) / 2**20:.0f} MiB)")
                return None
        kv_q8 = kv_plan_type(extra, kv_q8)       # your own cache type after -- counts; q4_0 is sized as q4_0 (LAUNCHER-1063)
        margin = a.gpu_margin if a.gpu_margin is not None else 0.25
        if getattr(a, "cpu_gpu_split", None):
            margin += CPU_GPU_SPLIT_VRAM_GIB            # the split's staging tensors and its own GPU backend context (measured +56 MiB on the laptop)
        hkw = {"head_cpu": True} if head_cpu_on(a) else {}          # LAUNCHER-1067: passed only when on (older stubs keep their signature)
        r = dense_ffn_split(model, ctx, free, kv_q8=kv_q8, margin_gib=margin, free_source=(None if a.vram else (machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)), why=why, **hkw)
    except Exception as e:
        say(f"moe-cache: dense model: no FFN-in-RAM placement, llama.cpp's --fit places the layers ({type(e).__name__}: {e})")       # R22: never a silent skip
        return None
    head = head_cpu_part(a, r) if r else None
    if r:
        a.head_cpu_done, a.head_cpu_rule = True, head        # the --fit path below adds the rule when this plan hands over to llama.cpp's --fit
    if head and r.get("n_off") == 0:
        return head            # the head alone closes the gap: no FFN layer goes to RAM
    if not r:
        _why = "; ".join(why) or "the plan did not apply"
        if "reports 0 MiB free" in (getattr(a, "gpu_why", None) or ""):
            _why = _why.replace("the free GPU memory is unknown (no GPU found, or --vram not given)", "the card reports 0 MiB free right now (see the GPU memory line above)")      # LAUNCHER-1514: 0 free is said as 0 free, not as 'no GPU found'
        say("moe-cache: dense model: no FFN-in-RAM placement, llama.cpp's --fit places the layers: " + _why)
        return None
    if r["n_off"] is None:
        say(f"moe-cache: dense model: the KV cache for {ctx} tokens ({r['kv_gib']:.1f} GiB) leaves too little GPU memory even with every FFN weight in RAM; llama.cpp's --fit places the layers"
            + ("" if kv_q8 or kv_user_set(extra) else " (a q8_0 KV cache halves it, approximate: moe-cache-server ... -- -ctk q8_0 -ctv q8_0)"))      # your own KV types: no other suggested (kv_user_set)
        return None
    if not r["n_off"]:
        return None
    lm = (getattr(a, "model_type", None) or {}).get("loop") if isinstance(getattr(a, "model_type", None), dict) else None
    if lm and lm[1] == r["n_layers"] and loop_fit_on():
        # a dense LOOPED model (none exists yet: built, not measured): the once-used layers' FFN goes to RAM first, the loop layers (run loop.count times per token) last
        off = sorted(loop_first_order(lm[1], lm[2], lm[3])[:r["n_off"]])
        layers = "|".join(str(i) for i in off)
        say(f"moe-cache: dense looped model: the FFN weights of layers {','.join(str(i) for i in off)} go to RAM, once-used layers first; the loop layers {lm[2]}-{lm[3] - 1} "
            f"(run {lm[4]}x per token) stay on the GPU as long as they fit (source: {lm[0]}.loop.* in the GGUF header)")
        return f"blk\\.({layers})\\.ffn_(up|down|gate|gate_up)\\.weight=CPU" + ("," + head if head else "")
    layers = "|".join(str(i) for i in range(r["first_layer"], r["n_layers"]))
    say(f"moe-cache: dense model: attention, the KV cache and the other weights stay on the GPU; the FFN weights of layers {r['first_layer']}-{r['n_layers'] - 1} ({r['n_off']} of {r['n_layers']}, "
        f"{r.get('off_gib', r['n_off'] * r['ffn_gib']):.1f} GiB) stay in RAM (-ot; the model plus a {ctx}-token KV cache needs {r['need_gib']:.1f} GiB, the GPU has {r['free_gib']:.1f}). "
        "A plain layer split would run the attention of the RAM layers on the CPU: far slower in long chats. --no-ffn-ram turns this off")
    return f"blk\\.({layers})\\.ffn_(up|down|gate|gate_up)\\.weight=CPU" + ("," + head if head else "")


def dense_oom_replan(cmd, model, ctx, kv_q8, free_bytes, margin_gib, user_ot=False, free_source=None):
    """LAUNCHER-850: llama-server of a dense model ran out of GPU memory at load (a game or browser took memory after the plan was made). -> (new command, plain text) or
    (None, reason). One step smaller, from the free memory measured again: the FFN weights of at least one more layer go to RAM (-ot; never fewer than before + 1; without a
    free-memory figure an eighth of the layers more), or, when every layer's FFN is already there or the model is a hybrid recurrent one the FFN plan does not cover, half the
    micro-batch (-ub, its compute buffer is what scales), or a larger llama.cpp --fit margin (-fitt, +512 MiB) when --fit places the layers. Your own -ot / -ngl stand (user_ot)."""
    if user_ot:
        return None, "your own -ot stands"
    try:
        planner_path()
        from gguf_plan import dense_ffn_split
        r = dense_ffn_split(model, ctx, free_bytes, kv_q8=kv_q8, margin_gib=margin_gib, free_source=free_source) if free_bytes else None
    except Exception:
        r = None
    new = list(cmd)
    old_n = 0
    if "-ot" in new:
        m = re.search(r"blk\\\.\(([0-9|]+)\)\\\.ffn_", new[new.index("-ot") + 1])
        old_n = len(m.group(1).split("|")) if m else 0
    if r is None and free_bytes is None:
        try:
            from gguf_plan import dense_ffn_split as _s
            r = _s(model, ctx, 1e15, kv_q8=kv_q8, margin_gib=margin_gib)          # only for the layer count; the free memory is unknown
        except Exception:
            r = None
        if r:
            r = dict(r, n_off=0)
    if r and r["n_layers"]:
        n_layers = r["n_layers"]
        if r.get("n_off") is None:                  # even every FFN in RAM leaves too little: all of them, and a smaller micro-batch below
            want = n_layers
        else:
            want = old_n + max(1, -(-n_layers // 8)) if not free_bytes else max(r["n_off"], old_n + 1)
        if want <= n_layers:
            layers = "|".join(str(i) for i in range(n_layers - want, n_layers))
            ot = f"blk\\.({layers})\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
            if "-ot" in new:
                new[new.index("-ot") + 1] = ot
            else:
                new += ["-ot", ot]
            if r.get("n_off") is None and "-ub" in new and int(new[new.index("-ub") + 1]) >= 256:
                ub = int(new[new.index("-ub") + 1]) // 2
                new[new.index("-ub") + 1] = str(ub)
                if "-b" in new:
                    new[new.index("-b") + 1] = str(max(ub, 2048))
                return new, f"the FFN weights of all {n_layers} layers in RAM (was {old_n}) and -ub {ub}"
            return new, f"the FFN weights of {want} of {n_layers} layers in RAM (was {old_n})"
    if "-ub" in new and int(new[new.index("-ub") + 1]) >= 256:
        ub = int(new[new.index("-ub") + 1]) // 2
        new[new.index("-ub") + 1] = str(ub)
        if "-b" in new:
            new[new.index("-b") + 1] = str(max(ub, 2048))
        return new, f"-ub {ub} (was {ub * 2})"
    if "-fitt" in new:
        mib = int(new[new.index("-fitt") + 1]) + 512
        new[new.index("-fitt") + 1] = str(mib)
        return new, f"a --fit margin of {mib} MiB"
    return None, "nothing left to shrink"


CPU_GPU_SPLIT_VRAM_GIB = 0.15


def cpu_gpu_split_stage(a, env, cmd, ls, dense=True):
    """DECODE-917 (patch 0091), opt-in: for the weights of a dense model that stay in RAM (the FFN plan's -ot, or the layers --fit leaves there) the GPU also computes a
    share of their rows, fed by DMA from page-locked RAM (CUDA) or by reading the host rows in place (Vulkan), while the CPU computes the rest. Needs the kit's patched llama.cpp with patch 0091 and CUDA; the server then loads the model without mmap and without repacking (a file-backed
    mapping cannot be page-locked, a repacked tensor is not what the GPU kernels read). Returns the command; adds GGML_CPU_GPU_SPLIT to env."""
    want = getattr(a, "cpu_gpu_split", None)
    if not want:
        return cmd
    if want != "auto":
        try:
            ok = 0.05 <= float(want) <= 0.6
        except ValueError:
            ok = False
        if not ok:
            raise SystemExit("--cpu-gpu-split takes auto or a number from 0.05 to 0.6 (the GPU's share of the rows)")
    cpu_only = arg_after(cmd, "--device", "-dev") == "none" or arg_after(cmd, "-ngl", "--n-gpu-layers") == "0"
    if not dense or cpu_only:
        say("moe-cache: --cpu-gpu-split: only a dense model on a GPU uses it (the FFN-in-RAM plan, or the layers --fit leaves in RAM); not applied here")
        return cmd
    line = llama_patch_line(ls) or ""
    m = re.search(r"patches ([0-9,]+)", line)
    if not m or "0091" not in m.group(1).split(","):
        say("moe-cache: --cpu-gpu-split: this llama-server does not carry patch 0091 (the kit's patched llama.cpp does); not applied")
        return cmd
    cmd = list(cmd)
    if "--load-mode" in cmd:
        cmd[cmd.index("--load-mode") + 1] = "none"
    else:
        cmd += ["--load-mode", "none"]
    if "--no-repack" not in cmd:
        cmd.append("--no-repack")
    env.append(("GGML_CPU_GPU_SPLIT", want))
    say(f"moe-cache: --cpu-gpu-split {want}: the GPU computes part of the rows of the FFN weights that stay in RAM (patch 0091); "
        "the model loads without mmap and without repacking, and about 0.15 GiB of GPU memory is kept for it")
    return cmd


# LAUNCHER-1464 (trap 13): llama-server reads LLAMA_ARG_* environment variables, and a command-line flag wins over them. The launcher plans from its own
# flags, so a setting given only through the environment is missed by the plan, and one the launcher also passes is silently overridden. The names are
# llama.cpp's (common/arg.cpp set_env, b12931). Flags with no environment name: LLAMA_ARG_NO_ENV.
LLAMA_ARG_ENV = {("-m", "--model"): "LLAMA_ARG_MODEL", ("-ngl", "--n-gpu-layers", "--gpu-layers"): "LLAMA_ARG_N_GPU_LAYERS", ("--n-cpu-moe", "-ncmoe"): "LLAMA_ARG_N_CPU_MOE",
                 ("-c", "--ctx-size"): "LLAMA_ARG_CTX_SIZE", ("-fa", "--flash-attn"): "LLAMA_ARG_FLASH_ATTN", ("--load-mode", "-lm"): "LLAMA_ARG_LOAD_MODE",
                 ("--port",): "LLAMA_ARG_PORT", ("-ub", "--ubatch-size"): "LLAMA_ARG_UBATCH", ("-b", "--batch-size"): "LLAMA_ARG_BATCH",
                 ("-ctk", "--cache-type-k"): "LLAMA_ARG_CACHE_TYPE_K", ("-ctv", "--cache-type-v"): "LLAMA_ARG_CACHE_TYPE_V", ("--cache-ram", "-cram"): "LLAMA_ARG_CACHE_RAM",
                 ("-np", "--parallel"): "LLAMA_ARG_N_PARALLEL", ("--ctx-checkpoints", "-ctxcp", "--swa-checkpoints"): "LLAMA_ARG_CTX_CHECKPOINTS", ("--jinja",): "LLAMA_ARG_JINJA",
                 ("--chat-template-file",): "LLAMA_ARG_CHAT_TEMPLATE_FILE", ("--temp", "--temperature"): "LLAMA_ARG_TEMPERATURE", ("--top-p",): "LLAMA_ARG_TOP_P",
                 ("--top-k",): "LLAMA_ARG_TOP_K", ("--min-p",): "LLAMA_ARG_MIN_P", ("--presence-penalty",): "LLAMA_ARG_PRESENCE_PENALTY",
                 ("-ot", "--override-tensor"): "LLAMA_ARG_OVERRIDE_TENSOR", ("--device", "-dev"): "LLAMA_ARG_DEVICE", ("-t", "--threads"): "LLAMA_ARG_THREADS",
                 ("--alias", "-a"): "LLAMA_ARG_ALIAS", ("--slot-save-path",): "LLAMA_ARG_SLOT_SAVE_PATH", ("--spec-type",): "LLAMA_ARG_SPEC_TYPE",
                 ("--spec-draft-n-max",): "LLAMA_ARG_SPEC_DRAFT_N_MAX", ("-md", "--model-draft"): "LLAMA_ARG_SPEC_DRAFT_MODEL", ("--moe-cache-mib",): "LLAMA_ARG_MOE_CACHE_MIB",
                 ("-fitt", "--fit-target"): "LLAMA_ARG_FIT_TARGET", ("--reasoning-budget",): "LLAMA_ARG_THINK_BUDGET", ("-rea", "--reasoning"): "LLAMA_ARG_REASONING",
                 ("--chat-template-kwargs",): "LLAMA_ARG_CHAT_TEMPLATE_KWARGS", ("--host",): "LLAMA_ARG_HOST", ("--api-key",): "LLAMA_ARG_API_KEY"}
LLAMA_ARG_READ = {"LLAMA_ARG_TEMPERATURE", "LLAMA_ARG_TOP_P", "LLAMA_ARG_TOP_K", "LLAMA_ARG_MIN_P", "LLAMA_ARG_PRESENCE_PENALTY", "LLAMA_ARG_REASONING",
                  "LLAMA_ARG_THINK_BUDGET", "LLAMA_ARG_CHAT_TEMPLATE_KWARGS"}   # sampling_args reads these as your settings (no card value over them; the sampling line says so)
LLAMA_ARG_NEG_ENV = {"LLAMA_ARG_JINJA"}      # the variables in LLAMA_ARG_ENV whose flag has a --no- twin (--jinja / --no-jinja), so LLAMA_ARG_NO_<X> is read too
LLAMA_ARG_NO_ENV = {"--no-warmup", "--mlock", "--no-mmap", "--mmap", "-nopo", "--no-op-offload", "-sps", "--slot-prompt-similarity", "--threads-batch", "-tb", "--timeout",
                    "--fit", "--no-jinja", "--no-kv-offload", "-nkvo", "--cpu-moe"}
# set by the launcher itself, or harmless for the plan (logging, CORS, the key: passed through on purpose)
LLAMA_ARG_ENV_OK = {"LLAMA_ARG_HOST", "LLAMA_ARG_CORS_ORIGINS", "LLAMA_ARG_API_KEY", "LLAMA_ARG_API_KEY_FILE", "LLAMA_ARG_LOG_COLORS", "LLAMA_ARG_LOG_FILE", "LLAMA_ARG_LOG_PREFIX",
                    "LLAMA_ARG_LOG_TIMESTAMPS", "LLAMA_ARG_LOG_VERBOSITY", "LLAMA_ARG_LOG_JSONL", "LLAMA_ARG_ENDPOINT_METRICS", "LLAMA_ARG_ENDPOINT_PROPS", "LLAMA_ARG_ENDPOINT_SLOTS"}


def model_train_ctx(model):
    """The model's own training context (<arch>.context_length in the GGUF header), or None when it cannot be read."""
    try:
        planner_path()
        from gguf_plan import read_meta, shards
        m = read_meta(shards(model)[0])              # the planner's own shard rule (fourth critic F3)
        v = m.get(f"{m.get('general.architecture')}.context_length")
        return int(v) if v else None
    except Exception:
        return None


_ENV_OT_FOLDED = False      # LAUNCHER-1692: _launch_plan copied LLAMA_ARG_OVERRIDE_TENSOR into the command as -ot; the servers and probes it starts must not also inherit the variable


def child_environ(pairs):
    """The environment of a llama-server (or probe) this launcher starts: ours plus the plan's pairs, without LLAMA_ARG_OVERRIDE_TENSOR once the plan has put its value on the command line."""
    e = dict(os.environ, **dict(pairs))
    if _ENV_OT_FOLDED:
        e.pop("LLAMA_ARG_OVERRIDE_TENSOR", None)
    return e


def llama_arg_env_lines(cmd, environ=None):
    """LAUNCHER-1464 (trap 13): one WARNING per LLAMA_ARG_* variable that is set: overridden by a flag the launcher passes, or used by llama-server but not
    counted by the launcher's plan. -> list of lines (empty when none is set)."""
    environ = os.environ if environ is None else environ
    flag_env = {f: e for fl, e in LLAMA_ARG_ENV.items() for f in fl}
    passed = {}
    for t in cmd[1:]:
        f = t.split("=", 1)[0]
        if f in flag_env:
            passed.setdefault(flag_env[f], f)
    out = []
    for name in sorted(k for k in environ if k.startswith("LLAMA_ARG_") and k not in LLAMA_ARG_ENV_OK):
        # llama.cpp also reads LLAMA_ARG_NO_<X> for a switch that has a --no- twin (common/arg.cpp, get_value_from_env, only when args_neg is set;
        # critic finding 12 and second critic finding 1: LLAMA_ARG_NO_HOST is --no-host's own variable, and -fa has no negated variable)
        neg = "LLAMA_ARG_" + name[len("LLAMA_ARG_NO_"):] if name.startswith("LLAMA_ARG_NO_") else None
        pos = neg if neg in LLAMA_ARG_NEG_ENV else name
        if pos == "LLAMA_ARG_SPEC_TYPE" and pos in passed:      # critic 86226883 L2: --spec-type and LLAMA_ARG_SPEC_TYPE go through the same append handler: both are used
            out.append(f"moe-cache: {name}={environ[name]} is set and the launcher passes {passed[pos]} {arg_after(cmd, passed[pos]) or ''}".rstrip()
                       + ": llama-server adds the two lists together, so both are used (MTP is on if either has draft-mtp)")
        elif name == "LLAMA_ARG_OVERRIDE_TENSOR" and _ENV_OT_FOLDED:
            pass      # LAUNCHER-1692: said when it was folded into -ot
        elif pos in passed:
            v = arg_after(cmd, passed[pos]) or ""
            v = "" if re.match(r"--?[A-Za-z]", v) else v            # a switch (--jinja): the next token is another flag, not its value
            flag = ("--no-" + passed[pos].lstrip("-")) if pos != name else (f"{passed[pos]} VALUE" if v else passed[pos])     # a switch takes no value (third critic, finding 2)
            out.append(f"moe-cache: WARNING: {name}={environ[name]} is set, but the launcher passes {passed[pos]} {v}".rstrip()
                       + f", and a command-line flag wins in llama-server: your setting is NOT used; pass it after -- instead (moe-cache-server MODEL -- {flag})")
        elif name in KV_ENV_DRAFT and environ[name] and arg_after(cmd, *KV_FLAGS_DRAFT[KV_ENV_DRAFT.index(name)]) is not None:
            out.append(f"moe-cache: WARNING: {name}={environ[name]} is set, but {KV_FLAGS_DRAFT[KV_ENV_DRAFT.index(name)][0]} is on the command line and wins in llama-server: "
                       "your setting is NOT used")
        elif name in KV_ENV_DRAFT and not environ[name]:
            out.append(f"moe-cache: {name} is set but empty: ignored")
        elif name in KV_ENV_DRAFT:            # exact per path (Codex aa551d2b note 6, 3a3f83f4 note 3)
            md = arg_after(cmd, "-md", "--model-draft", "--spec-draft-model") or next((x for x in cmd if x.startswith(("-md=", "--model-draft=", "--spec-draft-model="))), None)
            mtp = mtp_in_args(cmd, environ)
            how = ("the memory plan counts the draft model's weights and the MTP draft estimate, which sizes the draft KV cache as f16, not as this type" if md and mtp
                   else "the memory plan sizes the draft model's KV cache (-md) with it" if md
                   else "the MTP draft estimate sizes the draft KV cache as f16, not as this type" if mtp
                   else "no draft in this command, so it has no effect")
            out.append(f"moe-cache: {name}={environ[name]} is set: the draft's KV type; llama-server uses it; {how}")
        elif name in KV_ENV and not environ[name]:      # DeepSeek c203654e note 5: an empty value is no type (llama-server and the plan both ignore it)
            out.append(f"moe-cache: {name} is set but empty: ignored (llama-server and the launcher's memory plan use f16 or the -ctk / -ctv given)")
        elif name in KV_ENV:                 # DeepSeek 7ad814bb: your KV type from the environment is planned and kept (no -ctk / -ctv of the launcher's)
            out.append(f"moe-cache: {name}={environ[name]} is set: llama-server uses it, and the launcher's memory plan sizes it (your KV type, as -ctk / -ctv after -- would be)")
        elif name not in LLAMA_ARG_READ:     # third critic, finding 1: the sampling and thinking variables ARE read (sampling_args), so no warning for them
            out.append(f"moe-cache: WARNING: {name}={environ[name]} is set: if llama-server reads it, the launcher's memory plan and its start lines do not "
                       "count it; pass the flag after -- instead so the plan sees it")
    return out


EXACT_FLAG_ALIASES = tuple(LLAMA_ARG_ENV) + (("--no-warmup", "--warmup"), ("--jinja", "--no-jinja"), ("--mmproj", "-mm"), ("--no-mmap", "--mmap"),      # critic 3a5c59bb: an opposite flag you typed replaces ours
                                            ("-C", "--cpu-mask"), ("-Cb", "--cpu-mask-batch"), ("-tb", "--threads-batch"), ("--cpu-strict",), ("--cpu-strict-batch",),
                                            ("--mlock",), ("--no-kv-offload", "-nkvo"), ("--cpu-moe", "-cmoe"))      # n5: -nkvo and -cmoe are spellings of flags the launcher may also put on the command
EXACT_FLAG_DEFAULTS = {"-ub": "512", "-b": str(LLAMA_DEFAULT_BATCH)}      # llama-server's own values (common/common.h n_ubatch / n_batch): not the launcher's choice
EXACT_FLAG_TOLD = ("-m", "-c", "--port", "--host")       # the model, the context (its own start line) and where it listens: not a placement or speed choice


def exact_launcher_flags(cmd, user_args=()):
    """The flags the launcher put on the llama-server command (cmd[0] is the program), from its own plan or from a launcher option you gave (--ub, --agent ...): every
    flag on it, by its first spelling, less the llama flags you typed yourself in any spelling (`-- -lm none` counts as --load-mode; `--cache-ram=4096` too), the
    model / context / port / host, and values equal to llama-server's own default. Launcher options are not mapped to flags on purpose (critic cbbe8687: a mapping
    hid flags the plan set by itself); the start line says "flags the launcher added", which holds for both.
    A repeated flag (-ot) is shown once with its count; a long value is cut, except a file or folder that exists (it has a slash), which is shown whole; a URL or inline text is cut. Used by the --exact start line (critics 9bbbccb3, 858ac81a)."""
    group = {}
    for names in EXACT_FLAG_ALIASES:
        for n in names:
            group.setdefault(n, names[0])
    canon = lambda f: group.get(f.split("=", 1)[0], f.split("=", 1)[0])
    upos = flag_positions(list(user_args))
    ua = list(user_args)
    # n5: `--mmproj auto` is the launcher's own option: the file on the command is the launcher's pick, so it is not "yours"; `--mmproj FILE` is yours
    mm_auto = lambda i, x: canon(x) == "--mmproj" and ((x.split("=", 1)[1].lower() == "auto") if "=" in x else (i + 1 < len(ua) and ua[i + 1].lower() == "auto"))      # `--mmproj auto` and `--mmproj=auto`
    users = {canon(x) for i, x in enumerate(ua) if i in upos and x.startswith("-") and not mm_auto(i, x)}
    pos = flag_positions(list(cmd))
    seen, order = {}, []
    for i, f in enumerate(cmd):
        if i == 0 or i not in pos or not f.startswith("-") or f == "--":
            continue
        c = canon(f)
        if c in users or c in EXACT_FLAG_TOLD:
            continue
        v = f.split("=", 1)[1] if "=" in f else (cmd[i + 1] if f in LLAMA_VALUE_FLAGS and i + 1 < len(cmd) else "")
        if EXACT_FLAG_DEFAULTS.get(c) == v:
            continue
        if c not in seen:
            order.append(c)
            seen[c] = []
        seen[c].append(v)
    out = []
    for c in order:
        vs = seen[c]
        if len(vs) > 1:
            out.append(f"{c} x{len(vs)}")
        else:
            v = vs[0] if len(vs[0]) <= 40 or (re.search(r"[\\/]", vs[0]) and os.path.exists(vs[0])) else vs[0][:37] + "..."      # a path (a projector file, a chat template) is shown whole: a cut one hides which file it is (critic fba96906)
            out.append(f"{c} {v}".strip())
    return out


def server_default_lines(a, cmd, ctx_defaulted, user_args=()):
    """LAUNCHER-1464 (trap 14): the settings the launcher passes where llama.cpp would pick another value by itself, said once at start."""
    out = []
    if ctx_defaulted:
        c = arg_after(cmd, "-c", "--ctx-size")
        out.append(f"moe-cache: context {c} tokens (the launcher's default{' for --agent' if a.agent else ''}; plain llama-server would use the model's own "
                   "training context; a longer prompt is refused; --ctx N changes it)")
    if arg_after(cmd, "-fa", "--flash-attn") == "on":
        out.append("moe-cache: flash attention on (-fa on; plain llama-server's default is auto; -- -fa auto or off changes it)")
    if getattr(a, "exact", False):      # AUDIT-PUBLIC 7: --exact keeps the token-changing modes off, but the command is still not plain llama-server's; say which flags are ours
        ours = exact_launcher_flags(cmd, user_args)      # v0.3.10.1 critics 9bbbccb3 / 858ac81a: every launcher flag on the real command, not a fixed list
        if ours:
            fa = ("flash attention (-fa on) is a different compute path from the unfused one, so answers can differ slightly from it; " if "-fa on" in ours else "")
            out.append("moe-cache: --exact: no token-changing mode is on, but the command still carries flags the launcher added (" + ", ".join(ours) + "; environment settings are not in this list): "
                       + fa + "to change one, pass your own value (or the opposite flag, such as --warmup) after --")
    return out


def drafting_warmup(cmd, user_args):
    """DECODE-1520: -> (cmd, start line or None). llama-server b13565 runs a 2-token probe decode at load only when the target cannot roll back recurrent state
    (common_context_can_seq_rm); drafting (MTP, n-gram) asks for that rollback (n_rs_seq > 0), so the probe is skipped, and with the launcher's --no-warmup no graph
    runs at load at all. The plugin's first graph (warm start fill: 4.1 s on our test PC, Qwen4-35B-A3B UD-Q4_K_M 64k, record mtc_1214 mtp_pf_q4_1_MU) then lands
    in the user's first request: turn 1 prompt 10.9 s with MTP vs 4.7 s without (n=1 per arm, forecast). With drafting on, the launcher's own --no-warmup becomes
    --warmup (the same 2-token decode the probe runs without drafting). Your own --warmup / --no-warmup stays as you gave it."""
    # DECODE-1661: drafting = a spec type other than "none" (command line, LLAMA_ARG_SPEC_TYPE, config.ini: they add up), or a draft model with no type at all (the
    # server infers the type from it); "--spec-type none" alone is no drafting
    types = spec_type_values(cmd, os.environ)
    drafting = any(t != "none" for t in types) or (not types and any(resolve_draft_model([str(x) for x in cmd], os.environ)))
    if not drafting or "--no-warmup" not in cmd or any(x in ("--warmup", "--no-warmup") for x in user_args):
        return cmd, None
    i = cmd.index("--no-warmup")
    return cmd[:i] + ["--warmup"] + cmd[i + 1:], ("moe-cache: drafting on: llama-server's 2-token warm-up runs at load (--warmup instead of --no-warmup), so the plugin's "
                                                  "start-up fill is not paid inside the first request (--no-warmup after -- turns it off)")


def command_stage(a, ls, model, ctx, port, ncmoe, extra, pinargs, vram_user, dense, method, profile, machine, kv_q8=False, mm_bytes=0, user_extra=None):
    """ENGINE-029, stage "command": CPU-only mode (--device none, -ngl 0), the llama-server command line with the placement and the pinning, --auto-fit for a dense model, and the line that says what the cache will manage. Returns (the command, the arguments for llama-server)."""
    a.head_cpu_done, a.head_cpu_rule = False, None          # LAUNCHER-1067: per plan (a re-plan builds the command again)
    if head_cpu_on(a) and not dense:
        say("moe-cache: --head-cpu: not used on a MoE model (an expert layer of the same size costs far less per token on the CPU, so experts leave the GPU first)")
    cpu_only, cpu_why = cpu_only_decision(a.cpu_only, extra, machine.list_devices(ls) if not a.cpu_only else "", bool(vram_user))
    if cpu_only:
        extra = ["--device", "none"] + extra          # -ngl 0 alone still lets the KV cache land on a loaded GPU backend
        say(f"moe-cache: CPU-only ({cpu_why}): --device none and -ngl 0, nothing is put on a GPU")
    cmd = [ls, "-m", model, "-ngl", "0" if cpu_only else "99", "--n-cpu-moe", ncmoe, "-c", str(ctx), "-fa", "on", "--load-mode", "mmap", "--no-warmup", "--port", str(port)] + pinargs + extra
    user_ngl = any(x in ("-ngl", "--n-gpu-layers", "--gpu-layers") or x.startswith(("--n-gpu-layers=", "--gpu-layers=")) for x in extra)
    if dense and not cpu_only and not user_ngl and (a.auto_fit or not a.no_auto_fit):
        # LAUNCHER-732 (laptop, RTX 4060 8 GB, Qwen3-14B Q4_K_M 8.4 GiB): -ngl 99 aborts at load ("n_gpu_layers already set by user to 99"); llama.cpp's own --fit
        # keeps 1 GiB free by default (6.3 tok/s), --fit-target 256 MiB places more layers (8.2 tok/s, same text). With -ngl set, --fit is off (fit.cpp).
        del cmd[cmd.index("--n-cpu-moe"):cmd.index("--n-cpu-moe") + 2]
        ot = dense_ffn_override(a, model, ctx, kv_q8, vram_user, machine, extra, mm_bytes)
        dense_k_ran(a, ot, extra)
        if ot:
            cmd += ["-ot", ot]
            EXPECT_CPU_WORK[0], LOAD_NONE_BY_RULE[0] = True, False     # LAUNCHER-1234 row 18: module globals, a plan returning here must not read the previous plan's values
            return cmd, extra
        del cmd[cmd.index("-ngl"):cmd.index("-ngl") + 2]
        if head_cpu_on(a) and not any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra):
            # LAUNCHER-1067: --fit places the layers; the output head goes to host RAM first when the plan does not fit with it on the GPU (llama.cpp's fit counts the -ot rule)
            if getattr(a, "head_cpu_done", False):
                hrule = getattr(a, "head_cpu_rule", None)
            else:
                pair = dense_gpu_fit_pair(a, model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, extra, machine), swa_full=swa_full_in(extra), n_seq=np_in(extra))
                hrule = head_cpu_part(a, kv_fit_entry(pair, *kv_given(extra), model))
            if hrule:
                cmd += ["-ot", hrule]
        margin = ""
        try:
            if any(x in ("-fitt", "--fit-target", "--fit", "-fit") or x.startswith(("--fit-target=", "--fit=")) for x in extra):
                margin = " (your own --fit / --fit-target after -- stands)"
            elif isinstance((fit_help := ls_help(ls, machine.run)), FailedHelp):
                margin = " (the llama-server's help could not be read: no --fit-target of ours; its own 1 GiB margin applies)"      # critic fda6e34e L7: not "has no --fit-target"
            elif "--fit-target" not in fit_help:
                margin = " (this llama-server has no --fit-target: its own 1 GiB margin applies)"
            else:
                mib = int(a.gpu_margin * 1024) if a.gpu_margin is not None else DENSE_FIT_TARGET_MIB
                cmd += ["-fitt", str(mib)]; margin = f" and keeps {mib} MiB of GPU memory free (--fit-target; --gpu-margin GiB changes it)"
        except Exception:
            margin = " (the llama-server's help could not be read: no --fit-target of ours)"
        # AUDIT-PUBLIC 8: the margin text above is built from what was really added to cmd (never printed for a flag that is not on the command line)
        say("moe-cache: dense model, no experts: no -ngl 99 (it makes a file bigger than the GPU abort at load); llama.cpp's --fit places the layers by free GPU memory" + margin
            + ("" if a.auto_fit else ". --no-auto-fit brings -ngl 99 back")
            + ". Nothing else to tune for a dense model: no experts, so --n-cpu-moe, the cache and --fast do not apply; --ctx N changes how much context (KV cache) must fit")
    # LAUNCHER-983: tell the log scan whether work on the CPU is part of this plan (experts on the CPU by design, FFN weights in RAM, CPU-only, a dense model the estimate says is over the GPU)
    expect = bool(cpu_only or (not dense and ncmoe not in (None, "0")) or (dense and ("-ot" in cmd or "--override-tensor" in cmd)))
    DENSE_PLACEMENT_WATCH[0] = bool(dense and not cpu_only and "-ngl" not in cmd)       # --fit decides the layers: read and print what it chose
    r = None
    if dense and not expect:
        pair = dense_gpu_fit_pair(a, model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, extra, machine), swa_full=swa_full_in(extra), n_seq=np_in(extra))
        r = kv_fit_entry(pair, *kv_given(extra), model)          # flags or environment (DeepSeek c203654e note 1)
        expect = bool(r and not r["fits"])
        if r and not r["fits"] and not cpu_only and r.get("over_gib"):
            dense_weights_ram_warn(r["over_gib"], machine, ctx, ctx_user=bool(getattr(a, "ctx", None)) and not getattr(a, "ctx_from_pick", False))
    EXPECT_CPU_WORK[0] = expect
    LOAD_NONE_BY_RULE[0] = False
    if dense and not cpu_only and not expect and "--load-mode" in cmd:
        why = load_mode_fit_none(a, cmd, extra, machine, ctx, dense_gpu_fit_pair(a, model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, extra, machine), swa_full=swa_full_in(extra), n_seq=np_in(extra)), *kv_given(extra))
        if why:
            cmd[cmd.index("--load-mode") + 1] = "none"
            LOAD_NONE_BY_RULE[0] = True
            say("moe-cache: " + why)
    elif dense and not cpu_only and "--load-mode" in cmd:
        why = load_mode_low_ram(a, cmd, extra, machine, model, r["over_gib"] if r and r.get("over_gib") is not None else None)
        if why:
            cmd[cmd.index("--load-mode") + 1] = "none"
            LOAD_NONE_BY_RULE[0] = True
            say("moe-cache: " + why)
    # LAUNCHER-1691 (owner yes E-344, v0.4.0): the stock path loads a MoE model with CPU-side experts with --load-mode none, not only when the launcher turns on the GPU expert cache
    # (CACHE-1187). Same fit test and the same exceptions (--exact, --stock, -ot, a load flag of yours; --load-mode mmap after -- turns it off); the commit check may still step back to mmap.
    if (method == "none (stock)" and not dense and not cpu_only and "--load-mode" in cmd
            and ((LAUNCHER_CACHE[0] and getattr(a, "cuda_listing", False)) or str(ncmoe) not in ("", "0", "None"))):
        _gc = bool(LAUNCHER_CACHE[0] and getattr(a, "cuda_listing", False))
        if _gc or getattr(machine, "windows", False):
            why = load_mode_cache_none(a, cmd, extra, machine, model, arg_after(extra, "--cache-ram", "-cram"), gpu_cache=_gc)
        else:      # LAUNCHER-1691 (main 12-25): Windows only. On Linux the mapped pages are page cache the system can take back; none made them private memory
            why = None
            if load_mode_cache_none(a, cmd, extra, machine, model, arg_after(extra, "--cache-ram", "-cram"), gpu_cache=False):
                say("moe-cache: load: --load-mode mmap kept on Linux: --load-mode none is the default on Windows only. On our test laptop (CUDA, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k, "
                    "two runs per arm, other jobs beside it, drafting off, a forecast) none was ready later (9.8 s instead of 6.4 after the file was dropped from the page cache, 14.3 s instead of 2.9 with it cached) "
                    "and left less RAM free (8.4 GiB instead of 15.1 at the lowest), because mapped pages "
                    "are page cache Linux can take back; --load-mode none after -- uses it anyway")
        if why:
            cmd[cmd.index("--load-mode") + 1] = "none"
            say("moe-cache: " + why)
    lazy_table_stage(cmd, extra, model, machine, ls, by_rule="--load-mode" in cmd and cmd[cmd.index("--load-mode") + 1] == "none")      # LAUNCHER-1010
    if method == "none (stock)":
        pass
    elif ncmoe == "0":
        if any(x in ('-ot', '--override-tensor') or x.startswith('--override-tensor=') for x in list(extra) + list(cmd)):
            # critic F1: `extra` also holds the rule inkling_loop_stage added; only what the user typed after -- makes it "your" rule
            say(f"moe-cache: {ot_cpu_managed_text(cmd, model, own=not any(x in ('-ot', '--override-tensor') or x.startswith('--override-tensor=') for x in (extra if user_extra is None else user_extra)))}; the rest of the experts fit in your GPU memory (profile {profile}; plugin loaded by {method})")
        else:
            say(f"moe-cache: all experts fit in your GPU memory; the cache has nothing to manage for this model/context (profile {profile}; plugin loaded by {method})")
    else:
        say(f"moe-cache: experts of {ncmoe} layers stay on the CPU and are managed by the cache; profile {profile}; plugin loaded by {method}")
    return cmd, extra


def template_stage(a, extra, model, dry=False):
    """AGENTS-992, stage "chat template": a model whose own template raises "System message must be at the beginning." (Qwen3.8: 27B, Flash-Next) answers HTTP 500 to
    Claude Code, which sends system messages mid-conversation. Gives llama-server a copy fixed by one line (a later system message becomes a user turn; made from the
    model's own template, planner/chat_template_fix.py) with --chat-template-file, plus --jinja when the template file needs it. Your own --chat-template[-file] / --no-jinja
    after -- (or LLAMA_ARG_CHAT_TEMPLATE[_FILE] / LLAMA_ARG_JINJA=off / LLAMA_ARG_NO_JINJA in the environment) win. INKLING-THINK: Inkling 2's own template cannot turn
    thinking off (reasoning_effort "none", enable_thinking false and --reasoning off were all ignored, and a turn could think until max_tokens with no answer); its copy
    opens the answer as a text block when thinking is off. A model file with a separate tool-use template keeps its own templates (llama-server would drop the tool-use
    one with --chat-template-file). Returns the flags to add."""
    try:
        planner_path()
        import chat_template_fix as ctf
        own = ctf.model_template(model)
        if ctf.user_chose_template(extra):
            if ctf.needs_inkling_fix(own):
                say("moe-cache: WARNING: you chose your own chat template or turned Jinja off (after -- or in a LLAMA_ARG_* variable); this model's own template cannot "
                    "turn thinking off (reasoning_effort \"none\", enable_thinking false and --reasoning off are ignored by it), so unless your template handles it, "
                    "thinking stays on", err=True)
            return []
        f, kind = ctf.fix_any(own)
        if f and ctf.model_tool_use_template(model):
            say("moe-cache: WARNING: this model's chat template needs the launcher's " + ("thinking-off" if kind == "thinking-off" else "mid-conversation system message")
                + " fix, but the model file also has a separate tool-use template, which llama-server would drop with --chat-template-file; the model's own "
                "templates are kept, so " + ("thinking off is NOT honoured (the model thinks anyway)" if kind == "thinking-off" else
                                             "a later system message still fails (HTTP 500)") + "; pass your own template after -- to change that", err=True)
            return []
        path, text = ctf.fixed_template_file(model, CACHE_DIR, write=not dry)
        if not path and ctf.needs_fix(own):
            say("moe-cache: WARNING: this model's chat template refuses system messages in the middle of a conversation (Claude Code sends them: HTTP 500), and the automatic "
                "fix does not recognise its shape; pass your own template: -- --chat-template-file FIXED.jinja", err=True)
    except Exception as e:      # LAUNCHER-1234 row 14: said, not silent (Claude Code then gets HTTP 500 on a model with a strict template)
        say(f"moe-cache: could not check or fix the chat template ({type(e).__name__}: {e}): the model's own template is used", err=True)
        return []
    if not path:
        return []
    if kind == "thinking-off":
        checked = ctf.inkling_checked(own)
        say("moe-cache: this model's own chat template cannot turn thinking off (it ignores reasoning_effort \"none\", enable_thinking false and --reasoning off: "
            "the model thinks anyway and can spend the whole answer length thinking, with no answer); using a copy that opens the answer as text when a request "
            "turns thinking off (reasoning_effort \"none\", chat_template_kwargs enable_thinking false or reasoning_effort none / 0, or --reasoning off after --; "
            "a numeric top-level reasoning_effort is not read by llama-server; within one request any off setting wins over an on one): " + path + "; "
            + (f"checked on our laptop with {checked} (one run each, forecast)" if checked else
               "this template is not the Inkling 2 Mini one that was checked: the copy is ASSUMED to work (not run)")
            + "; requests that declare tools are NOT changed and keep thinking (with the answer opened as text the model stopped calling tools in that check); "
            "the model may still open a thinking block after its text (it comes back as reasoning, not as the answer); with thinking on the prompt is the "
            "model's own; continuing a prefilled assistant message is unchanged "
            "(--chat-template-file FILE after -- uses your own; --exact or --stock keeps the model's own template)")
    else:
        say("moe-cache: this model's chat template refuses system messages in the middle of a conversation (some clients, Claude Code among them, send them: such a request would fail with HTTP 500 "
            f"\"System message must be at the beginning\"); using a copy fixed by one line, a later system message becomes a user turn: {path}; "
            "for such requests the prompt the model sees, and so the answer, differs from plain llama.cpp's "
            "(--chat-template-file FILE after -- uses your own; --exact or --stock keeps the model's own template)")
    return ["--chat-template-file", path] + ([] if "--jinja" in extra else ["--jinja"])


def template_own_note(a, extra, model):
    """INKLING-THINK (R22): --exact / --stock keep the model's own template; when that template cannot turn thinking off, say so at start. Returns [] (no flags)."""
    try:
        planner_path()
        import chat_template_fix as ctf
        if not ctf.user_chose_template(extra) and ctf.needs_inkling_fix(ctf.model_template(model)):
            say("moe-cache: WARNING: " + ("--exact" if a.exact else "--stock") + " keeps this model's own chat template, which cannot turn thinking off: "
                "reasoning_effort \"none\", enable_thinking false and --reasoning off are ignored, the model thinks on every turn and can use the whole answer "
                "length thinking (no answer); without " + ("--exact" if a.exact else "--stock") + " the launcher uses a copy that honours thinking off", err=True)
    except Exception as e:
        say(f"moe-cache: could not check the chat template ({type(e).__name__}: {e})", err=True)
    return []


# ---- LAUNCHER-994: measured auto-tune (logic and cache file: bin/moe_cache_autotune.py) ------------------------------------------------------------------------
def autotune_machine_sig(machine, ls):
    """What makes a tuned pick valid on this computer and no other: CPU, cores, RAM (rounded to GiB), the GPUs and their total memory (free memory is left out:
    it changes every minute), the OS and the llama-server build (size + content, LAUNCHER-1251)."""
    try:
        devs = re.sub(r"\(\s*(\d+) MiB,\s*\d+ MiB free\s*\)", lambda m: f"({int(m.group(1)) // 1024} GiB)", machine.list_devices(ls) or "")
    except Exception:
        devs = ""
    try:                 # LAUNCHER-1251: the program's content, not its modification time (a kit unpacked again kept nothing of its stored picks)
        planner_path()
        from load_record import content_id
        build = f"{os.path.getsize(ls)}:{content_id(ls)}"
    except Exception:
        build = ""
    try:
        mem = round(machine.mem_total() / 2**30)
    except Exception:
        mem = 0
    return {"cpu": cpu_name(), "cores": machine.physical_cores(), "ram_gib": mem, "gpus": sorted(set(l.strip() for l in devs.splitlines() if "MiB" in l or "GiB" in l)),
            "os": "windows" if machine.windows else sys.platform, "llama_server": build}


def autotune_model_id(model):
    """Name, size and a content sample (LAUNCHER-1251: a model copied again, e.g. to another drive or over the network, keeps its stored pick)."""
    try:
        planner_path()
        from load_record import content_id
        return f"{os.path.basename(model)}:{os.path.getsize(model)}:{content_id(model)}"
    except Exception:
        return os.path.basename(model)


AUTOTUNE_PROMPT = ("The lighthouse keeper had kept a logbook for thirty-one years, and in all that time he had never once written down a lie. "
                   "So when the ship appeared on the horizon on the first calm morning of October, with no flag, no lights and no one on deck, "
                   "he sat at his small wooden table for a long while before he picked up the pen. ")


def _takes_kw(fn, name):
    try:
        import inspect
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def autotune_probe(cmd, env, left_s, decode_n, record=None, load_cap=None):
    """(see _autotune_probe) plus LAUNCHER-1042: a probe the memory guard stopped says so in "guard_stop", which aborts the whole tune. record: a function cmd -> Recorder
    (load_recorder_for): the probe's load is a measurement like a real start's (follow-up 2)."""
    holder = {}
    r = _autotune_probe(cmd, env, left_s, decode_n, holder, record, load_cap)
    g = holder.get("guard")
    if not r.get("ok") and g is not None and getattr(g, "stopped", None):
        r["guard_stop"] = str(g.stopped)
    return r


def probe_failure_text(what, status, left_s):
    """TOOLS-1642 item 14.4: the auto-tune probe's failure in words: status 0 is no answer inside the time left (a timeout), not an HTTP code."""
    if status == 0:
        return f"the {what} probe got no answer in the time left ({max(left_s, 0):.0f} s of the budget): the server is too slow for it"
    return f"the {what} probe failed (HTTP {status})"


def decode_probe_too_slow(quick_tps, decode_n, left_s, margin_s=0.0):
    """TOOLS-1642 item 14.4: the reason (text) when a decode probe of decode_n tokens cannot finish in left_s seconds at the speed an 8-token pre-check measured (quick_tps), else None.
    No pre-check speed: None (the probe runs as before and its own failure text says what happened)."""
    if not quick_tps or quick_tps <= 0:
        return None
    need = float(decode_n) / float(quick_tps)
    if need <= left_s - margin_s:
        return None
    return (f"too slow to measure: decode runs at about {quick_tps:.1f} tok/s, so a {int(decode_n)}-token probe needs about {need:.0f} s and {max(left_s, 0):.0f} s are left "
            "(a dense model that spills into RAM is this slow); the plan as it is runs untuned")


def _autotune_probe(cmd, env, left_s, decode_n, holder, record=None, load_cap=None):
    """The real runner for moe_cache_autotune.tune: start llama-server with `cmd` on a free local port, wait until it is healthy (its load time), send one request that
    reads a ~1.5k-token prompt (prompt tok/s) and one that writes decode_n tokens (decode tok/s), stop the server. Never raises; a failure is {"ok": False, "error": ...}."""
    import moe_cache_autotune as at
    rec = None
    if record is not None:
        try:
            rec = record(cmd)           # reads the free memory once (nvidia-smi): before the probe's clock starts
        except Exception:
            rec = None
        if rec is not None and not user_set_log_verbosity(cmd, env):
            env = dict(env, LLAMA_ARG_LOG_VERBOSITY="4")        # the buffer lines only come at verbosity 4; the probe's log is never shown
    t0 = time.monotonic()
    left = lambda: left_s - (time.monotonic() - t0)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    cmd = at.set_flag(at.set_flag(list(cmd), "--port", port), "--host", "127.0.0.1")
    key = dict(env).get("LLAMA_API_KEY")
    errf = tempfile.TemporaryFile()       # stderr is kept (never shown) to recognise llama.cpp's known load abort (kv_abort below) and to record the load; closed in the finally
    kw = {"env": env, "stdout": subprocess.DEVNULL, "stderr": errf}
    if sys.platform.startswith("linux"):
        kw["preexec_fn"] = _own_group_child          # SERVER-1465: a group signal reaches the probe once (the finally below stops it)
    try:
        p = subprocess.Popen(cmd, **kw)
        OWN_SERVER_PIDS.add(p.pid)
    except OSError as e:
        errf.close()
        return {"ok": False, "error": f"could not start llama-server: {e}"}
    try:
        if WINDOWS:
            try:
                _kill_with_parent_windows(p, None)
            except Exception:
                pass
        try:
            guard = start_commit_guard(p, env)
        except Exception:
            guard = None
        holder["guard"] = guard
        while not healthy(port, key):
            if p.poll() is not None:
                r = {"ok": False, "error": f"llama-server stopped while loading (exit {p.returncode})" + (": " + str(guard.stopped) if guard is not None and guard.stopped else "")}
                try:
                    errf.seek(0, 2); errf.seek(max(0, errf.tell() - 65536))
                    if GGML_ABORT_RE.search(errf.read().decode("utf-8", "replace")):
                        r["kv_abort"] = True          # the known abort (Granite 1B with a q8_0 KV cache): the caller may measure the same plan with f16 KV
                except Exception:
                    pass
                return r
            if left() <= 0:
                return {"ok": False, "error": "the load did not finish in the time left"}
            if load_cap and time.monotonic() - t0 > load_cap:
                return {"ok": False, "slow_load": True, "load_s": round(time.monotonic() - t0, 1), "error": f"the load took over {load_cap:.0f} s (stopped: too slow to tune)"}
            time.sleep(0.5)
        load_s = time.monotonic() - t0
        if left() <= 0:           # healthy, but after the time was up (a slow poll): the budget is the owner's limit, so this plan is not measured
            return {"ok": False, "load_s": load_s, "error": "the load did not finish in the time left"}
        url = f"http://127.0.0.1:{port}/completion"
        if left() > 20:      # one untimed pass of the same prompt first: the first pass pages the experts in and wakes the GPU, which would make the first plan look slow
            http(url, {"prompt": AUTOTUNE_PROMPT * 11, "n_predict": 1, "cache_prompt": False, "temperature": 0}, key, timeout=max(5, left()))
        st, body = http(url, {"prompt": AUTOTUNE_PROMPT * 11, "n_predict": 1, "cache_prompt": False, "temperature": 0}, key, timeout=max(5, left()))
        pp = json.loads(body).get("timings", {}) if st == 200 else {}
        if not pp.get("prompt_per_second"):
            return {"ok": False, "load_s": load_s, "error": probe_failure_text("prompt", st, left())}
        # TOOLS-1642 item 14.4: a slow model (the dense 27B at 2 tok/s) cannot write decode_n tokens in the time left: the request then timed out after the whole budget and
        # was reported as "HTTP 0". A short pre-check (8 tokens) measures the speed; when decode_n tokens do not fit, the plan is stopped here with the real reason.
        st, body = http(url, {"prompt": "Write a long story about a lighthouse.", "n_predict": 8, "ignore_eos": True, "cache_prompt": False, "temperature": 0.7}, key, timeout=max(5, left()))
        quick = json.loads(body).get("timings", {}).get("predicted_per_second") if st == 200 else None
        why_slow = decode_probe_too_slow(quick, decode_n, left())
        if why_slow:
            return {"ok": False, "load_s": load_s, "slow_decode": True, "error": why_slow}
        st, body = http(url, {"prompt": "Write a long story about a lighthouse.", "n_predict": int(decode_n), "ignore_eos": True, "cache_prompt": False, "temperature": 0.7}, key,
                        timeout=max(5, left()))
        dd = json.loads(body).get("timings", {}) if st == 200 else {}
        if not dd.get("predicted_per_second"):
            return {"ok": False, "load_s": load_s, "error": probe_failure_text("decode", st, left())}
        return {"ok": True, "load_s": load_s, "prompt_tps": pp["prompt_per_second"], "prompt_n": pp.get("prompt_n"),
                "decode_tps": dd["predicted_per_second"], "decode_n": dd.get("predicted_n")}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            p.terminate(); p.wait(timeout=20)
        except Exception:
            try:
                p.kill(); p.wait(timeout=10)
            except Exception:
                pass
        if rec is not None:
            try:
                errf.seek(0)
                for ln in errf.read().decode("utf-8", "replace").splitlines():
                    rec.feed(ln)
                rec.finish()            # after the server ended: the exit table is in the log too; a load that ran out of GPU memory records its failed edge
            except Exception:
                pass
        try:
            errf.close()
        except Exception:
            pass


def commit_fits(a, cmd, env, argv, model, ctx, ncmoe, ub, kv_q8, gpu, machine, mm_bytes=0):
    """LAUNCHER-1042: (True, "") when the LAUNCHER-991 commit check would start `cmd` as it is; (False, why) when it would refuse it or shrink it (a probe of the unshrunk plan is
    the load that crashed the desktop). Same decision as commit_stage, said nowhere. Without a Windows commit figure, with --no-commit-check or MOE_CACHE_COMMIT_CHECK=0
    commit_stage changes nothing, and so everything fits."""
    old_notes, old_quiet, old_cpu = getattr(_TL, "notes", None), getattr(_TL, "quiet", 0), EXPECT_CPU_WORK[0]
    _TL.notes, _TL.quiet = [], old_quiet + 1
    try:
        new_cmd, _n, _u, _k, refusal = commit_stage(a, list(cmd), list(env), argv, model, ctx, ncmoe, ub, kv_q8, gpu, machine, mm_bytes)
    finally:
        _TL.quiet, EXPECT_CPU_WORK[0] = old_quiet, old_cpu
        if old_notes is None:
            del _TL.notes
        else:
            _TL.notes = old_notes
    if refusal:
        return False, refusal
    if list(new_cmd) != list(cmd):
        return False, "the commit check would shrink this plan (smaller batch, mmap, more weights in RAM)"
    return True, ""


_VRAM_AS_GIVEN = object()     # autotune_stage: no vram_user passed (tests, older callers): a.vram is taken as the user's own value


def autotune_ctv_key(k, v):
    """The V part of the auto-tune key: V's type (unset = llama.cpp's f16) whenever it is not K's (unset = f16); None (no entry) when both are the same type or none
    is set, so the keys stored with no type or with q8_0 / q8_0 still match (DeepSeek e4692071 note 3: -ctk q4_0 alone had the key of q4_0 / q4_0)."""
    if k is None and v is None:
        return None
    return (v or "f16") if (v or "f16") != (k or "f16") else None


def autotune_stage(a, argv, cmd, env, key_env, model, ctx, ls, machine, engine, n_layers, say_fn=None, runner=None, size=None, avail=None, fits=None, vram_user=_VRAM_AS_GIVEN):
    """LAUNCHER-994: returns (cmd, env, info). info is None when the tuner does not apply (silent: --exact / --stock / MOE_CACHE_NO_AUTOTUNE), else a dict for the plan:
    {"state": cached|tuned|too_slow|pending|..., "lines": [...], "picked", "rows", ...}. Reads the stored pick for this model + machine + context; measures only when
    a.autotune_probe is set (a real start, not --dry-run / --plan-json / the control page's plan) and there is no stored pick or --retune was given."""
    import moe_cache_autotune as at
    say_fn = say_fn or say
    if not model or not os.path.isfile(model):
        return cmd, env, None
    off = "--exact" if a.exact else "--stock" if a.stock else "MOE_CACHE_NO_AUTOTUNE is set" if os.environ.get("MOE_CACHE_NO_AUTOTUNE", "") not in ("", "0") else None
    if off:            # said, not silent: a user who looks for the tuner finds out why it is not there
        line = f"moe-cache: auto-tune: off ({off})"
        say_fn(line)
        return cmd, env, {"state": "off", "lines": [line], "why": f"off ({off})"}
    locked = at.locked_dims(a, argv, os.environ, windows=machine.windows, agent=bool(a.agent), project=bool(a.project), engine=engine)
    for k, v in loop_autotune_locks(a).items():
        locked.setdefault(k, v)
    if getattr(a, "spill_locked", False):           # critic of 59abd70: the dense spill rule set -ub and -np; the tuner leaves them as the rule set them
        locked.setdefault("ub", "set by the dense spill rule")
        locked.setdefault("np", "set by the dense spill rule")
    if getattr(a, "margin_locked", False):
        locked.setdefault("np", "set by the dense spill margin option")
        locked.setdefault("ub", "kept by the dense spill margin option")
    # what else shapes the plan a pick was measured on (LAUNCHER-1041): the user's memory caps, the modes (--fast, --mtp, --approx, long-prompt, --hybrid) and the settings the
    # tuner does not touch but the speed depends on (the prompt cache size the USER asked for - the planner's own value is not keyed: on Windows it follows the free commit of the moment -,
    # the KV type of the plan, flash attention)
    limits = {k: str(getattr(a, k)) for k in ('ram', 'vram', 'max_ram', 'gpu_margin', 'leave_room', 'fast', 'mtp', 'approx', 'long_prompt', 'no_long_prompt', 'hybrid', 'always_plugin') if getattr(a, k, None)}
    # the opt-in candidates and the dense spill rule change what was measured: a result tuned with them is kept apart from one without (LAUNCHER-1225 step 2)
    limits.update({k.lower(): "1" for k in ("MOE_CACHE_TUNE_MTP", "MOE_CACHE_TUNE_THREADS") if os.environ.get(k) == "1"})
    if getattr(a, "spill_locked", False):
        limits["moe_cache_dense_spill_rule"] = "1"
    if getattr(a, "margin_locked", False):
        limits["moe_cache_dense_spill_margin"] = "1"          # critic-fable-2 L1: a pick measured under the margin option is kept apart from one on the same typed plan
    if getattr(a, "handover_on", False):
        limits["moe_cache_handover"] = "1"          # R21 F5: a pick tuned under the hand-over is kept apart from one without (it changes the cost of CPU expert layers)
    if getattr(a, "mtp_layout", None) and "ncmoe" not in locked:
        limits["mtp_layout"] = "1"           # DEFAULTS-1478: a tune with the layout candidate and the conversation score is kept apart from older MTP tunes
    limits.update({k: str(v) for k, v in (("cache_ram", arg_after(argv, "--cache-ram", "-cram")), ("ctk", kv_given(cmd)[0]), ("ctv", autotune_ctv_key(*kv_given(cmd))), ("fa", arg_after(cmd, "-fa", "--flash-attn"))) if v is not None})
    if vram_user is not _VRAM_AS_GIVEN:
        # gpu_stage / multi_gpu_start overwrite a.vram with the free memory of the moment (Windows AMD / Intel: "14.65"); keyed on that, a stored pick was found again only when free
        # GPU memory was the same to 0.01 GiB, so nearly every start measured anew (up to 180 s). Only the --vram the USER gave is a limit of the key. (Found by the outside review of 7c3d024.)
        limits.pop("vram", None)
        if vram_user:
            limits["vram"] = str(vram_user)
    try:
        planner_path()
        from load_record import build_id
        build = build_id(ls)
    except Exception:
        build = ""
    parts = at.key_parts(autotune_model_id(model), ctx, autotune_machine_sig(machine, ls), locked, a.agent, engine, limits, launcher=VERSION, build=build)
    def apply_stored(stored):
        if stored.get("state") == "too_slow":
            info = dict(stored, state="too_slow", lines=[f"moe-cache: auto-tune: not tried again: {stored.get('why')}"], locked=locked)
            say_fn(info["lines"][0])
            return cmd, env, info
        if stored.get("bad"):           # LAUNCHER-1045: this pick did not load once; the plan as it is runs until --retune measures again
            line = (f"moe-cache: auto-tune: the stored pick {stored.get('picked')} failed to load on {stored['bad'].get('at')} ({stored['bad'].get('why', '')[:120]}) and is not used again: "
                    "the plan as it is runs; --retune measures again")
            say_fn(line)
            return cmd, env, dict(stored, state="bad", lines=[line], locked=locked, key=at.key_of(parts), changed=False)
        edits, held = at.replay_edits(cmd, stored, autotune_free_vram(a, machine), floor=getattr(a, "walk_floor", None))      # LAUNCHER-994 review: a part that puts more on the GPU needs as much free GPU memory as when it was measured
        new_cmd, new_env, skipped = at.apply_edits(cmd, env, edits, locked)
        lines = at.summary_lines(stored, cached=True, skipped=skipped, locked=locked, ran=at.flag_value(new_cmd, "--n-cpu-moe", "-ncmoe"))
        lines = [lines[0]] + [l for l in lines[1:] if "picked" in l or "stays" in l or "left alone" in l or "not applied" in l or "--retune" in l]       # the table is in the control page / --plan-json
        if held:
            lines.append("moe-cache: auto-tune: " + held)
        for l in lines:
            say_fn(l)
        # "before": the plan as the planner made it (for the fall-back when this pick does not load); "key_parts": where the file lives (to mark it bad)
        info = dict(stored, state="cached", lines=lines, locked=locked, key=at.key_of(parts), key_parts=parts, before=(list(cmd), list(env)))
        if held:
            info["held_back"] = held
            info["changed"] = bool(edits)       # nothing of the pick applied: a failed load is then not the pick's fault (tune_retry leaves the file alone)
        return new_cmd, new_env, info
    expired = []
    cut_hold = [None]          # LAUNCHER-1185 (critic a8748470): a cut pick held while it is measured again; used as it is when this start cannot measure
    def fresh(stored):
        """None for a stored pick older than PICK_MAX_AGE_DAYS (said once; the plan as it is runs and the next real start measures again)."""
        age = at.pick_age_days(stored) if stored else None
        if at.walk_cut_retry(stored) and stored.get("state") != "too_slow" and getattr(a, "autotune_probe", False) and cut_hold[0] is None:
            cut_hold[0] = stored          # held: said and counted only once this start really measures (count_cut_try; DeepSeek ab0493e3 item 1)
            return None
        if age is not None and age > at.PICK_MAX_AGE_DAYS and stored.get("state") != "too_slow":
            expired.append(f"moe-cache: auto-tune: the stored pick is {age:.0f} days old (tuned {stored.get('tuned_at')}; picks expire after {at.PICK_MAX_AGE_DAYS} days): measured again at the next real start")
            say_fn(expired[-1])
            return None
        if (stored and stored.get("state") in ("tuned", "cached") and not stored.get("bad") and not stored.get("free_vram_mib")
                and at.adds_gpu_use(cmd, at.pick_edits(stored, cmd)) and autotune_free_vram(a, machine)):
            # a result stored before the free GPU memory was recorded: a pick that adds GPU use cannot be compared with anything, and would stay unusable for good (a stored result is
            # never measured again). It counts as stale: the next real start measures again and records the figure.
            expired.append("moe-cache: auto-tune: the stored result has no record of the free GPU memory it was measured with, and its pick puts more on the GPU: measured again at the next real start")
            say_fn(expired[-1])
            return None
        return stored
    stored = None if a.retune else fresh(at.load(CACHE_DIR, parts))
    if stored:
        return apply_stored(stored)
    # LAUNCHER-1044: a model that cannot be loaded 3-5 times in the budget is not tuned (the default 75 GB model: one load alone is longer than 180 s). The size rule is now only
    # "bigger than the memory the server may use" (every load reads from the drive again). The old "more than 40 % of the RAM" part left the usual case (a 30B on a 32 GB machine)
    # untuned (LAUNCHER-1225 step 2); a model that fits is tuned, and the load-time gate in the tuner (at.SLOW_LOAD_S) stops after the first load when one load is too slow.
    if size and avail and float(size) > float(avail):
        line = (f"moe-cache: auto-tune: skipped: the model ({float(size) / 1e9:.1f} GB) is bigger than the memory the server may use ({float(avail) / 1e9:.1f} GB): every load reads it "
                f"from the drive again, so loading it up to 5 times does not fit the {at.BUDGET_S:.0f} s budget; the plan as it is runs untuned")
        if getattr(a, "autotune_probe", False):
            say_fn(line)             # a plan that only describes (--dry-run, --plan-json, the control page) shows it in plan.autotune and stays as it was
        if cut_hold[0]:
            return apply_stored(cut_hold[0])
        return cmd, env, {"state": "skipped", "lines": [line], "locked": locked}
    if not getattr(a, "autotune_probe", False):
        line = "moe-cache: auto-tune: " + ("--retune: the plans are measured again on the next real start" if a.retune else
                                           (expired[0].split("auto-tune: ", 1)[1] if expired else
                                            f"no stored pick for this model, machine and context yet: the first real start measures up to {at.BUDGET_S:.0f} s (--exact skips it)"))
        return cmd, env, {"state": "pending", "lines": [line], "locked": locked}      # not said: a plan that only describes stays as it was (the goldens); plan.autotune carries it
    why_not = None
    try:
        others = machine.other_llama_servers()
    except Exception:
        others = []
    if others:
        why_not = "another llama-server is running (its memory and speed would change the probe)"
    elif port_busy(a.port):
        why_not = f"port {a.port} is busy"
    if why_not:
        line = f"moe-cache: auto-tune: not measured now: {why_not}; it is tried again at the next start"
        say_fn(line)
        if cut_hold[0]:
            return apply_stored(cut_hold[0])          # the cut pick runs as before; it is measured again at a later start
        return cmd, env, {"state": "skipped", "lines": [line], "locked": locked}
    got, holder = at.acquire_lock(CACHE_DIR)             # LAUNCHER-1041: one tuning at a time
    if not got:
        line = (f"moe-cache: auto-tune: another start (pid {holder}) is measuring right now: the plan as it is runs untuned this time and the pick is looked up again at the next start"
                if holder else "moe-cache: auto-tune: the tuning lock could not be taken: the plan as it is runs untuned this time")
        say_fn(line)
        if cut_hold[0]:
            return apply_stored(cut_hold[0])
        return cmd, env, {"state": "skipped", "lines": [line], "locked": locked}
    try:
        if not a.retune:                                  # the other start may have finished while this one waited for its turn
            now_s = at.load(CACHE_DIR, parts)
            held = cut_hold[0]
            if not (held and now_s and at.same_tune(now_s, held)):      # re-critic 9b4e97a6: the held cut pick itself is measured, not applied
                stored = fresh(now_s)
                if stored:
                    return apply_stored(stored)
        a._cut_prev = cut_hold[0]                         # the tries count from the pick as it was before this start counted its try
        if cut_hold[0]:
            tries = int(cut_hold[0].get("walk_cut_tries") or 1)
            try:
                at.save(CACHE_DIR, parts, dict(cut_hold[0], walk_cut_tries=tries + 1))     # the try counts when it starts: an aborted measure cannot retry for ever
            except OSError:
                pass
            say_fn(f"moe-cache: auto-tune: the last tune's edge walk was cut by the {at.BUDGET_S:.0f} s budget (tune {tries + 1} of at most {at.WALK_CUT_TRIES}): "
                   "measured again now, so the pick does not depend on how fast the first loads were")
        try:
            recorder = load_recorder_for(a, cmd, machine, ls, model, ctx, engine, fit_probe=False)       # critic-opus-25 N2: no tool run beside the auto-tune's timed loads
        except Exception:
            recorder = None
        failed_at = known_failed_edge(a, machine, ls, model, ctx, cmd, engine)       # a load that ran out of GPU memory at this --n-cpu-moe before: the walk stops one step above
        out = _autotune_measure(a, cmd, env, key_env, ctx, n_layers, locked, parts, say_fn, runner, fits, free_vram=autotune_free_vram(a, machine), recorder=recorder,
                                 edge_floor=(failed_at + 2) if failed_at is not None else None)
        if cut_hold[0] and out[2].get("state") in ("too_slow", "aborted", "slow_load"):
            return apply_stored(cut_hold[0])          # LAUNCHER-1466: a re-measure that measured nothing keeps the held pick (this start and later)
        return out       # F failed, F + 1 was its edge: loaded with the reserve eaten, never picked; neither is loaded again
    finally:
        at.release_lock(CACHE_DIR)


def autotune_free_vram(a, machine):
    """Free GPU memory in bytes now (--vram, else the machine's own reading), None when unknown."""
    try:
        v = getattr(a, "vram", None)
        if v:
            return float(v) * 2**30
        return machine.free_vram_bytes() or None
    except Exception:
        return None


def _autotune_measure(a, cmd, env, key_env, ctx, n_layers, locked, parts, say_fn, runner, fits, free_vram=None, recorder=None, edge_floor=None):
    import moe_cache_autotune as at
    def default_probe(c, e, l, n, load_cap=None):
        kw = {"record": recorder} if recorder is not None else {}
        if load_cap and _takes_kw(autotune_probe, "load_cap"):          # a stand-in probe (tests) may not take it
            kw["load_cap"] = load_cap
        return autotune_probe(c, e, l, n, **kw)
    probe = runner or default_probe
    walk = at.walk_start(cmd, locked)          # planner map fix 2: --n-cpu-moe is walked down from the plan to the edge, one layer per load
    cands = at.build_candidates(cmd, env, locked, ctx, n_layers, walk=walk is not None, mtp=tune_mtp_ok(a, cmd), threads=tune_threads_of(cmd))
    lay = getattr(a, "mtp_layout", None) if "ncmoe" not in locked else None
    lay_c = at.layout_candidate(lay["mtp_ncmoe"], lay["nomtp_ncmoe"]) if lay else None
    if lay_c is not None and str(at.flag_value(cmd, "--n-cpu-moe", "-ncmoe")) == str(lay["mtp_ncmoe"]):
        cands = cands[:1] + [lay_c] + cands[1:]          # DEFAULTS-1478: the --no-mtp placement with MTP on, measured against the MTP plan (C0)
    else:
        lay_c = None
    cands, vetoed = never_filter(cands, getattr(a, "plan_facts", None) or {"ctx": ctx})       # LAUNCHER-1225: a setting measured as a loss in this scope is never tried
    if vetoed:
        say_fn("moe-cache: auto-tune: not tried (measured as a loss, or changes answers without a passed quality gate; planner/never_list.json): " + ", ".join(vetoed))
    if fits is not None and len(cands) > 1:          # LAUNCHER-1042: every command that would be loaded has passed the commit check first
        ok, why = fits(cmd, env)
        if not ok:
            line = f"moe-cache: auto-tune: skipped: the commit check does not start the plan as it is unchanged ({why[:200]}), so nothing is loaded to measure"
            say_fn(line)
            return cmd, env, {"state": "skipped", "lines": [line], "locked": locked}
        kept, dropped = [cands[0]], []
        for c in cands[1:]:
            c_cmd, c_env, _ = at.apply_edits(cmd, env, c.edits)
            ok, why = fits(c_cmd, c_env)
            (kept if ok else dropped).append(c if ok else c.id)
        if dropped:
            say_fn(f"moe-cache: auto-tune: not tried (the commit check would refuse or shrink them): {', '.join(dropped)}")
        cands = kept
    if len(cands) < 2 and walk is None:
        res = {"rows": [{"id": "C0", "label": "the plan as it is", "status": "not measured", "edits": []}], "total_s": 0, "budget_s": at.BUDGET_S, "picked": "C0", "changed": False,
               "state": "tuned", "why": "every setting that could be tuned is yours or does not apply here; nothing to try", "tuned_at": time.strftime("%Y-%m-%d %H:%M")}
        at.save(CACHE_DIR, parts, res)
        lines = at.summary_lines(res, locked=locked)
        for l in lines:
            say_fn(l)
        return cmd, env, dict(res, lines=lines, locked=locked)
    how_many = (f"{len(cands)} plans" if walk is None else
                f"the plan, then one more expert layer on the GPU per load from --n-cpu-moe {walk} until a load fails or decode stops rising, then {len(cands) - 1} other plan(s)")
    def walk_check(c):
        if fits is None:
            return True, ""
        c_cmd, c_env, _ = at.apply_edits(cmd, env, c.edits)
        return fits(c_cmd, c_env)
    if a.retune:       # not "first start": the stored pick is being replaced
        say_fn(f"moe-cache: auto-tune: --retune: measuring again, trying {how_many} for at most {at.BUDGET_S:.0f} s (the stored result for this model, machine and context is replaced)")
    else:
        say_fn(f"moe-cache: auto-tune: first start for this model, machine and context: tuning now, once: up to {at.BUDGET_S:.0f} s before the server starts (the result is stored; "
               f"later starts skip this; --retune measures again, --exact skips it). Trying {how_many}")
    kv_f16 = [False]         # after llama.cpp's known load abort with the launcher's q8_0 KV: this and the later plans are measured with f16 KV (the start's own retry ends there too)
    def run(c, left_s, n):
        c_cmd, c_env, _ = at.apply_edits(cmd, env, c.edits)
        if kv_f16[0]:
            c_cmd = kv_retry_cmd(c_cmd)[0]
            if fits is not None:        # the plans above passed the commit check with the KV types they had; f16 needs more, so this command is checked again (LAUNCHER-1042)
                ok, why = fits(c_cmd, c_env)
                if not ok:
                    return {"ok": False, "error": f"not loaded: the commit check does not pass this plan with the f16 KV cache ({why[:120]})"}
        t_start = time.monotonic()
        cap = getattr(c, "load_cap", None)
        r = (probe(c_cmd, child_environ(c_env + key_env), left_s, n, load_cap=cap) if cap and _takes_kw(probe, "load_cap")
             else probe(c_cmd, child_environ(c_env + key_env), left_s, n))
        if not r.get("ok") and r.get("kv_abort") and not kv_f16[0] and "kv" not in locked:       # a KV type the user gave (or --exact) is never changed
            new_cmd, was = kv_retry_cmd(c_cmd)
            if was and (fits is None or fits(new_cmd, c_env)[0]):
                say_fn(f"moe-cache: auto-tune: llama.cpp aborted at load with the {was} KV cache (known: stock llama-server on Granite 1B): the plans are measured with the f16 KV cache from here, like the start's own retry")
                kv_f16[0] = True
                r = probe(new_cmd, child_environ(c_env + key_env), left_s - (time.monotonic() - t_start), n)
        return r
    res = at.tune(cands, run, agent=bool(a.agent), say=lambda t: say_fn("moe-cache: auto-tune:   " + t), progress=lambda t: say_fn("moe-cache: auto-tune: " + t),
                  walk=walk, check=walk_check, floor=_max_floor(getattr(a, "walk_floor", None), edge_floor),
                  floor_edge=edge_floor if (edge_floor is not None and (getattr(a, "walk_floor", None) is None or edge_floor > a.walk_floor)) else None,
                  conv=lay_c is not None)
    if lay_c is not None:
        res["mtp_layout"] = dict(lay)
    if free_vram:
        res["free_vram_mib"] = int(free_vram / 2**20)       # what a pick that puts more on the GPU is later compared with (apply_stored)
    if walk is not None:
        res["base_ncmoe"] = walk                            # the plan's --n-cpu-moe the deltas were measured from (a later plan that learned from loads may differ)
    elif lay_c is not None:
        res["base_ncmoe"] = int(lay["mtp_ncmoe"])           # critic 0b9234a7 F1: a layout tune without a walk re-bases its delta on the MTP plan it was measured from too
    try:
        if res.get("state") == "too_slow" and getattr(a, "_cut_prev", None):
            pass                    # LAUNCHER-1466: a re-measure of a held cut pick that measured nothing does not overwrite the pick
        elif res.get("state") not in ("aborted", "slow_load"):          # LAUNCHER-1042: a guard stop stores nothing; a load over SLOW_LOAD_S neither (tried again at the next start)
            if res.get("walk_cut"):
                prev = getattr(a, "_cut_prev", None)
                if prev is None:
                    try:
                        prev = at.load(CACHE_DIR, parts)
                    except Exception:
                        prev = None
                res["walk_cut_tries"] = at.walk_cut_tries(res, prev)
            at.save(CACHE_DIR, parts, res)
    except OSError as e:
        say_fn(f"moe-cache: auto-tune: could not store the result ({e}); it is measured again at the next start", err=True)
    new_cmd, new_env, skipped = at.apply_edits(cmd, env, at.pick_edits(res, cmd, getattr(a, "walk_floor", None)), locked)
    lines = [l for l in at.summary_lines(res, locked=locked, ran=at.flag_value(new_cmd, "--n-cpu-moe", "-ncmoe")) if not l.startswith("moe-cache: auto-tune:   ")]
    for l in lines:
        say_fn(l)
    return new_cmd, new_env, dict(res, lines=lines, locked=locked, key=at.key_of(parts), key_parts=parts, before=(list(cmd), list(env)))


DENSE_SPILL_MIN_CTX = 65536          # the floor of the env override MOE_CACHE_DENSE_SPILL_RULE=1
DENSE_SPILL_DEFAULT_CTX = 131072     # the default turns on from here (LAUNCHER-1225 items 607 + 614); below it the rule lost 49 % prompt at 64k (item 606_r)
DENSE_SPILL_UB = 256                 # the rule's micro-batch above 128k (not measured against another there)
DENSE_SPILL_UB_128K = 1024           # LAUNCHER-1225 (owner decision 2026-12-19): at 128k exactly, -ub 1024 (27B UD-IQ4_XS, PC RX 9070 XT, 6-turn A B B A, n=2/arm, forecast: prompt +24.7 %, decode -4.4 % (misses the 3 % decode bar), whole-conversation time -16.0 %; B wrote 1290 vs 1029 decode tokens; raw record kept outside this repository). The owner judged it by the whole-conversation time (R23) with those figures shown.
DENSE_SPILL_UB_SAVES_GIB = 0.137     # 140 MiB, half the 280 MiB compute buffer, 27B on the PC, TEST-1121 (the saving of -ub 256 against the plan's -ub 512); a bigger -ub costs the same per token: see dense_spill_ub_saves


def dense_spill_ub(ctx):
    """The micro-batch of the dense spill rule at this context: 1024 at 128k exactly (measured), else 256."""
    return DENSE_SPILL_UB_128K if int(ctx or 0) == DENSE_SPILL_DEFAULT_CTX else DENSE_SPILL_UB


def dense_spill_pick_ub(ctx, np1_saves_gib, over_gib=None, fits256=None):
    """The rule's micro-batch for this plan: 1024 at 128k exactly, but ONLY when the plan spills even with the memory-saving -ub 256 (Opus critic of 8d355ee9: the owner approved 1024 for a
    model that still spills; a plan that fits at -ub 256 stays there, 1024 would push it 0.41 GiB over). over_gib: how far the default plan (-np 4, -ub 512) is over the free memory
    (None: unknown, treated as spilling at 256 too). And the -ub 1024 compute buffer costs 0.27 GiB more than -ub 512, so it needs -np 1 to free at least that (the 27B: 0.44 GiB,
    hybrid recurrent state); a model whose one slot frees less keeps -ub 256."""
    ub = dense_spill_ub(ctx)
    if ub == DENSE_SPILL_UB:
        return ub
    if fits256 is None and over_gib is not None:
        fits256 = over_gib - np1_saves_gib - dense_spill_ub_saves(DENSE_SPILL_UB) <= 0
    if fits256:
        return DENSE_SPILL_UB            # fits at 256: no spill, nothing to trade for speed
    return ub if np1_saves_gib + dense_spill_ub_saves(ub) >= 0 else DENSE_SPILL_UB


def dense_spill_ub_saves(ub):
    """GiB of GPU memory the rule's -ub saves against the plan's -ub 512 (negative: it costs): the compute buffer is linear in -ub, 280 MiB at 512 (TEST-1121), so 0.137 GiB at 256 and -0.274 GiB at 1024."""
    return DENSE_SPILL_UB_SAVES_GIB * (512 - int(ub)) / 256.0


def dense_spill_unruled_line(a, cmd, ctx, ls, machine, user_argv):
    """LAUNCHER-1395 (R22, PC 2026-12-20, kit f5d65826, Qwen3.8-27B UD-Q3_K_XL 64k, 4 slots, -ub 512, q8_0 KV, one short replay, n=1, forecast): the plan needs more GPU memory than the room it printed
    (log: model 11671 + KV 2176 + recurrent state 598 + compute 217 = 14666 MiB against 13.52 GiB) and llama.cpp's --fit only keeps its fit target (the launcher's -fitt, 256 MiB there) of ITS OWN free figure, so
    everything is placed on the GPU and Windows puts +959 MiB into the card's shared GPU memory (-np 1 alone: +360; per-adapter columns of the raw record, kept outside this repository; the iGPU
    adapter's ~630 MiB is the pinned host buffers, by design). The dense spill rule is off below 128k (at 64k it lost 49 % prompt: a different experiment), so the start said nothing. It says it now, only where it
    was measured: Windows, 64k to below 128k, a dense model the estimate puts over its room, no -np of yours (argument or LLAMA_ARG_N_PARALLEL). The plan itself is unchanged. The fit sentence is left out when the
    fit is off or unknown (your --fit off, -ngl, LLAMA_ARG_FIT; critic-sonnet-12 L2). MOE_CACHE_DEBUG=1 prints why the line did not appear (L5)."""
    try:
        if a.exact or not getattr(machine, "windows", False) or not (DENSE_SPILL_MIN_CTX <= int(ctx or 0) < DENSE_SPILL_DEFAULT_CTX):
            return
        if any(x in ("-np", "--parallel") or str(x).startswith("--parallel=") for x in list(user_argv) + list(cmd)) or os.environ.get("LLAMA_ARG_N_PARALLEL"):
            return
        triple = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fit = kv_fit_entry(triple, *kv_given(cmd), a.model)
    except Exception as e:
        if os.environ.get("MOE_CACHE_DEBUG"):
            say(f"moe-cache: dense spill line skipped ({type(e).__name__}: {e})", err=True)
        return
    if not fit or fit.get("fits"):
        return
    n_ram, g_ram = learned_ffn_ram(a, a.model, cmd=cmd)
    if n_ram and fit["over_gib"] <= g_ram:          # rule 8 (main 12-27): the learned FFN-in-RAM placement in the command covers what the estimate is over: no spill warning
        return
    if n_ram:
        fit = dict(fit, over_gib=fit["over_gib"] - g_ram, need_gib=fit["need_gib"] - g_ram)
    fit_off = (arg_after(cmd, "--fit", "-fit") or "").lower() in ("off", "0", "false", "no") or arg_after(cmd, "-ngl", "--n-gpu-layers", "--gpu-layers") is not None or (os.environ.get("LLAMA_ARG_FIT") or "").lower() in ("off", "0", "false", "no")
    ft = arg_after(cmd, "-fitt", "--fit-target") or os.environ.get("LLAMA_ARG_FIT_TARGET")
    if fit_off:
        fitnote = "llama.cpp is not told to place the layers by free memory here (your --fit / -ngl)"
    elif ft is not None:
        fitnote = f"llama.cpp's --fit keeps only {ft} MiB of its own free figure (--fit-target)"
    else:
        fitnote = "llama.cpp's --fit keeps its own default margin of its own free figure"
    how = "measured on an earlier load of this plan" if fit.get("measured") else "estimated from the GGUF header"
    say(f"moe-cache: dense model at {int(ctx) // 1024}k, {np_in(cmd)} slots: the plan needs {fit['need_gib']:.1f} GiB ({how}, including a {fit.get('margin_gib', 0.0):.2f} GiB reserve) against a GPU room of {fit['free_gib']:.1f} GiB, "
        f"{fit['over_gib']:.1f} GiB over; {fitnote}, so part of it may end up in shared GPU memory (slower). On our test PC (AMD RX 9070 XT, Vulkan, Qwen3.8-27B UD-Q3_K_XL, 64k, 4 slots, one short replay, n=1, forecast; other GPUs not measured) "
        f"the card's own shared GPU memory rose +959 MiB (the integrated GPU's adapter shows another ~630 MiB: the pinned host buffers for the token embedding and compute, by design); `-- -np 1` (frees {fit.get('np1_saves_gib', 0.0):.1f} GiB of per-slot state) gave +360 MiB there (n=1; a later n=2 test, A B C C B A, showed no whole-conversation gain from -np 1 alone (decode 0 to +15 %, unsettled)). "
        f"The automatic -np 1 / -ub rule starts at 128k (at 64k it lost 49 % prompt in a different test); --ctx smaller or `-- -np 1` are yours to choose.", err=True)


DENSE_MARGIN_DEFAULT_ON = True       # DEFAULTS-1613 (owner 2026-12-21: every built speed feature on for users): on for users wherever its own check passes (was opt-in until the PC gates n1223np1q items 001/002); MOE_CACHE_DENSE_SPILL_MARGIN=0 or --exact turns it off
DENSE_MARGIN_MAX_OVER_GIB = 1.25     # LAUNCHER-1395 default: the plan may be at most this far over the room (measured: 0.4 GiB placed, 1.1 GiB estimated; a model far over would move many layers: not measured)
DENSE_MARGIN_MIN_FREE_GIB = 4.0      # DEFAULTS-1613 (main 12-21, PC n1223np1q: 27B IQ4_XS at 64k with the margin + -np 1 peaked at 16.6 GB, 3.9 GB of RAM left): not applied when the RAM left would drop under this
DENSE_MARGIN_CARD_FRACTION = 0.20    # the margin never exceeds this share of the card (3.2 GiB on 16 GB, 1.6 GiB on 8 GB; R21 review of plan_1395_default.md, finding 8)


def dense_spill_margin_default(a, cmd, ub, ctx, ls, machine, user_argv):
    """LAUNCHER-1395 default (owner decision 2026-12-20: on, with its checks; after a plan review): a dense/hybrid model at 64k to below 128k on Windows whose plan the estimate puts over the GPU room,
    by at most DENSE_MARGIN_MAX_OVER_GIB, on any GPU (DEFAULTS-1613; measured only on the AMD Vulkan 15.5-16.5 GiB class), with a FRESH room measurement, gets -np 1 and a fit target of (llama-server's free
    figure minus the room), at most 20 % of the card and at least today's 256 MiB, so llama.cpp's --fit keeps room for what the desktop and other programs hold instead of placing everything and letting Windows page.
    PC n=2 per arm, kit f5d65826, Qwen3.8-27B UD-Q3_K_XL, 64k, 6 turns (n1221np1; A default, B -np 1, C -np 1 + margin 1.54 GiB): C placed 63 of 66 layers on the GPU (A 66, paging ~960 MiB into shared memory), prompt +61..+108 %
    per band, decode -2..0 %, whole-conversation time at fixed work -34 % (main's R23 figure), answers differ in length; -np 1 alone gave nothing (B = A). Not applied: --exact, MOE_CACHE_DENSE_SPILL_MARGIN=0, MOE_CACHE_DENSE_SPILL_RULE set,
    your own -np / -ub / -fitt / --fit / -ngl / --gpu-margin (or LLAMA_ARG_N_PARALLEL / _FIT / _FIT_TARGET), --agent / --project, a learned (not fresh) room. Returns (cmd, ub) when applied, else None."""
    try:
        sw_m = os.environ.get("MOE_CACHE_DENSE_SPILL_MARGIN", "").strip().lower()
        asked = sw_m in ("1", "true", "yes", "on")

        def skip(why):          # critic-fable-1 M1 (R22): a switch you set that is not applied says which condition failed
            if asked:
                say(f"moe-cache: MOE_CACHE_DENSE_SPILL_MARGIN=1: not applied ({why})", err=True)
            return None
        if a.exact or sw_m in ("0", "false", "no", "off") or not (DENSE_MARGIN_DEFAULT_ON or asked):
            return None
        if os.environ.get("MOE_CACHE_DENSE_SPILL_RULE", ""):
            return skip("MOE_CACHE_DENSE_SPILL_RULE is set: that switch decides")
        if not getattr(machine, "windows", False) or not (DENSE_SPILL_MIN_CTX <= int(ctx or 0) < DENSE_SPILL_DEFAULT_CTX):
            return skip("only on Windows at 64k up to (not including) 128k")
        if a.agent or a.project:
            return skip("--agent / --project need their slots")
        if a.gpu_margin is not None or a.ub != "auto":
            return skip("your own --gpu-margin / -ub wins")
        if not getattr(a, "room_fresh", False):
            return skip("the GPU room is a learned ceiling or was not measured at this start, not a fresh measurement")
        names = ("-np", "--parallel", "-ub", "--ubatch-size", "-fitt", "--fit-target", "--fit", "-fit", "-ngl", "--n-gpu-layers", "--gpu-layers", "-ot", "--override-tensor", "-dev", "--device", "-ts", "--tensor-split", "-sm", "--split-mode", "-mg", "--main-gpu")
        if any(str(x) in names or str(x).startswith(("--parallel=", "--ubatch-size=", "--fit-target=", "--fit=", "--n-gpu-layers=", "--gpu-layers=", "-ngl=", "-np=", "-ub=", "-fitt=", "--override-tensor=", "--device=", "--tensor-split=", "--split-mode=", "--main-gpu=", "-sm=", "-mg=", "-ts=", "-dev=", "-ot=")) for x in user_argv):
            return skip("your own -np / -ub / -fitt / --fit / -ngl / -ot / --device / --tensor-split / --split-mode / --main-gpu wins")
        envs = [v for k, v in LLAMA_ARG_ENV.items() if any(n in ("-np", "--parallel", "-ub", "--ubatch-size", "-ngl", "--n-gpu-layers", "--gpu-layers", "-fitt", "--fit-target", "--fit", "-fit", "-ot", "--override-tensor", "-dev", "--device", "-ts", "--tensor-split") for n in k)]
        if any(os.environ.get(k) for k in envs + ["LLAMA_ARG_N_PARALLEL", "LLAMA_ARG_UBATCH", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_FIT", "LLAMA_ARG_FIT_TARGET", "LLAMA_ARG_MAIN_GPU", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_TENSOR_SPLIT", "LLAMA_ARG_DEVICE", "LLAMA_ARG_OVERRIDE_TENSOR"]):
            return skip("a LLAMA_ARG_ environment variable of yours sets one of these")
        # DEFAULTS-1613: MTP / speculative decoding on is no longer a gate (not measured with it; the draft is part of the plan the estimate counts)
        # Codex ac112b91 (2): only a command whose auto-fit the LAUNCHER owns: it carries its own -fitt, and no -ngl / --fit off (--no-auto-fit sets -ngl 99; a builder that declined -fitt adds none)
        if arg_after(cmd, "-fitt", "--fit-target") is None or arg_after(cmd, "-ngl", "--n-gpu-layers", "--gpu-layers") is not None or (arg_after(cmd, "--fit", "-fit") or "on").lower() in ("off", "0", "false", "no"):
            return skip("the launcher does not own llama.cpp's auto-fit on this command (--no-auto-fit, no fit target, or -ngl / --fit off)")
        # DEFAULTS-1613: any GPU on Windows (was: the AMD Vulkan 15.5-16.5 GiB class it was measured on; other cards are not measured, which the line says). Windows stays a gate: the
        # margin exists to stop Windows paging the plan into shared GPU memory; elsewhere the driver does not page, so the margin would only move layers to the CPU
        driver, total, room = getattr(a, "room_driver_mib", None), getattr(a, "room_total_mib", None), getattr(a, "room_gib", None)
        if not driver or not total or not room:
            return skip("the room figures of this start are not known")
        triple = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fit = kv_fit_entry(triple, *kv_given(cmd), a.model)
        if not fit:
            return skip("no GPU memory estimate for this model")
        if fit.get("fits"):
            return skip("the plan fits the room")
        if fit["over_gib"] > DENSE_MARGIN_MAX_OVER_GIB:
            return skip(f"the plan is {fit['over_gib']:.1f} GiB over the room, more than the {DENSE_MARGIN_MAX_OVER_GIB} GiB measured range")
        want_margin = int(driver - room * 1024)
        margin = int(max(256, min(want_margin, total * DENSE_MARGIN_CARD_FRACTION)))
        if margin <= 256:
            return skip("the room is not below llama-server's own free figure: no margin to add")
        # DEFAULTS-1613 RAM check: the layers the margin keeps on the CPU are read from the mapped file every token, so the whole file (the moved layers are part of it) and ~1 GiB of host buffers must
        # stay in RAM; when the RAM available now minus that would leave less than DENSE_MARGIN_MIN_FREE_GIB, the margin is not applied (said: it is a default the user may wonder about)
        try:
            avail = machine.mem_available() if hasattr(machine, "mem_available") else mem_available_now()
        except Exception:
            avail = mem_available_now()
        mbytes = sum(os.path.getsize(p) for p in model_parts(a.model)) if a.model and os.path.exists(model_parts(a.model)[0]) else 0
        if avail and mbytes:
            left = (avail - mbytes - 2**30) / 2**30
            if left < DENSE_MARGIN_MIN_FREE_GIB:
                if not asked:
                    say(f"moe-cache: dense spill margin not applied: about {left:.1f} GiB of RAM would be left with the model file ({mbytes / 2**30:.1f} GiB) held in RAM, under the {DENSE_MARGIN_MIN_FREE_GIB:.0f} GiB floor "
                        f"(our PC run with it peaked at 16.6 GB with 3.9 GB left); closing programs or MOE_CACHE_DENSE_SPILL_MARGIN=1 changes it", err=True)
                    return None
                say(f"moe-cache: MOE_CACHE_DENSE_SPILL_MARGIN=1: applied although about {left:.1f} GiB of RAM would be left (under the {DENSE_MARGIN_MIN_FREE_GIB:.0f} GiB floor of the default)", err=True)
    except Exception as e:
        if os.environ.get("MOE_CACHE_DEBUG") or os.environ.get("MOE_CACHE_DENSE_SPILL_MARGIN", "").strip().lower() in ("1", "true", "yes", "on"):
            say(f"moe-cache: MOE_CACHE_DENSE_SPILL_MARGIN=1: not applied ({type(e).__name__}: {e})", err=True)
        return None
    new = set_cmd_flag(list(cmd), "-np", "1", ("--parallel",))
    new = set_cmd_flag(new, "-fitt", str(margin), ("--fit-target",))
    a.margin_locked = True          # critic-fable-1 L3: its own flag, so the auto-tune result is not filed under the 128k dense spill rule
    a.dense_margin_mib = margin
    a.dense_margin_source = f"dense spill margin option (llama-server free {driver:.0f} MiB - room {room * 1024:.0f} MiB)"
    say(f"moe-cache: dense model at {int(ctx) // 1024}k: the plan needs {fit['need_gib']:.1f} GiB against a GPU room of {fit['free_gib']:.1f} GiB ({fit['over_gib']:.1f} GiB over), so llama.cpp would place everything and Windows may then page part of it into shared GPU memory (a risk, measured +959 MiB on our PC): "
        f"-np 1 (one request at a time) and a fit margin of {margin} MiB" + (f" (capped from {want_margin} MiB at {int(DENSE_MARGIN_CARD_FRACTION * 100)} % of the card)" if want_margin > margin else "") + f" (llama-server's free figure {driver / 1024:.2f} GiB minus the room; this --fit-target replaces the 256 MiB one named above), so --fit leaves that much free and may keep a few layers on the CPU. "
        f"On our test PC, two separate tests with different arms (not comparable with each other; both drafting off): (A) AMD RX 9070 XT, Vulkan, Qwen3.8-27B UD-Q3_K_XL, 64k, 6 turns, n=2 per arm, forecast; measured with typed -np 1 --gpu-margin 1.54, q8_0 KV, -ub 512; this launcher-chosen path is built, not measured; other models and GPUs not measured): prompt +61 to +108 % per context band, decode -2 to 0 %, "
        f"whole conversation 34 % shorter at fixed work (raw wall 116 s vs 186 s), 63 of 66 layers on the GPU instead of 66; (B) a later run with its own arms, Qwen3.8-27B IQ4_XS at 64k: decode +6.8 % at equal prefill (n1223np1q, forecast). Same-meaning quality check passed on our PC (27B Q3_K_XL -ngl 63 against stock: KLD 0.0011, top-1 98.56 %, 0 task flips, n1223np1q, forecast). "
        f"--exact, MOE_CACHE_DENSE_SPILL_MARGIN=0, or your own -np / -fitt / --fit-target turn it off (on " + ("because MOE_CACHE_DENSE_SPILL_MARGIN=1" if asked else "by default") + ")", err=True)
    return new, ub


NGRAM_DEFAULT_ON = True              # DEFAULTS-1613 (owner 2026-12-21: "why is MTP and [n-gram] not already on? ... Why do we have to turn something on?"): drafting is ON for users on any dense, non-recurrent model (measured: dense qwen3 wholly on the GPU; main 12-21 widened it), OFF only in our own speed tests (chainkit arms pass --no-ngram, TOOLS-1614); --no-ngram / MOE_CACHE_NGRAM=0 / --exact turn it off
NGRAM_ARCHS = ("qwen3",)            # GGUF general.architecture values measured: Qwen3-4B-Instruct-2507 (dense) only; a hybrid / recurrent file is never in scope (checkpoints, not measured)
NGRAM_ARGS = ["--spec-type", "ngram-simple"]
NGRAM_MEASURED = ("Qwen3-4B Q4_K_M on our test laptop (RTX 4060, Vulkan b12969 build, one pass, forecast): a typo-fix answer 7.4x decode (74.8 to 553.8 tok/s), chat / extract / rewrite 0.98-1.00x, "
                  "same-meaning check passed on this one model, 48 copy-edit prompts, with the model wholly on the GPU and with half its layers on the CPU (as many tasks right as without it, no looping, drafts accepted; speed with layers on the CPU not measured); "
                  "other dense models, --agent / --project, several slots and a vision projector are not measured "
                  "(on there too; --no-ngram turns it off); the PC check is pending")
# LAUNCHER-1855 (rule 8, decode-1741-1 12-27): only a flag that PICKS a drafter is your own speculation: --spec-type, --spec-default, a draft model (-md / -hfd and their
# spellings). Tuning flags (--spec-ngram-*, --spec-draft-n-*, --spec-draft-p-min, draft-model threads / devices / cache types ...) pick no drafter: before this fix any --spec-*
# counted, the launcher dropped its n-gram and the run had no drafting at all. They now pass through beside the launcher's own speculation and the start line names them.
NGRAM_USER_PICK = ("--spec-type", "--spec_type", "--spec-default", "--spec_default", "--spec-draft-model", "--spec_draft_model", "-md", "--model-draft", "--model_draft",
                   "--spec-draft-hf", "--spec_draft_hf", "-hfd", "-hfrd", "--hf-repo-draft", "--hf_repo_draft")
NGRAM_USER_TUNE = ("--spec-", "--spec_", "--draft", "--lookup-cache", "-lcs", "-lcd", "-ctkd", "-ctvd", "-devd", "-ngld", "-td", "-tbd", "-otd", "-cmoed", "-ncmoed",
                   "--device-draft", "--gpu-layers-draft", "--n-gpu-layers-draft", "--threads-draft", "--threads-batch-draft", "--cache-type-k-draft", "--cache-type-v-draft",
                   "--override-tensor-draft", "--cpu-moe-draft", "--n-cpu-moe-draft", "--prio-draft", "--poll-draft")
NGRAM_USER_PREFIX = NGRAM_USER_PICK          # older name, kept for callers outside this file
NGRAM_USER_ENV = ("LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_SPEC_DRAFT_MODEL", "LLAMA_ARG_SPEC_DRAFT_HF_REPO",          # this build's names (critic e6163149 N1; --spec-default has none)
                  "LLAMA_ARG_MODEL_DRAFT", "LLAMA_ARG_HFD", "LLAMA_ARG_HF_REPO_DRAFT")                             # older builds' spellings: harmless extras
NGRAM_USER_INI = ("spec-type", "spec-default", "spec-draft-model", "model-draft", "md", "spec-draft-hf", "hf-repo-draft", "hfd", "hfrd")
NGRAM_EMBED_FLAGS = ("--embedding", "--embeddings", "--rerank", "--reranking", "--pooling")


def _flag_name(x):
    return str(x).split("=", 1)[0]


def ngram_user_spec(extra, env=None):
    """The reason (text) when your own arguments, LLAMA_ARG_* variables or a config.ini PICK a drafter (--spec-type, --spec-default or a draft model, `=` forms too), else None.
    Tuning flags alone are not (ngram_user_tuning; LAUNCHER-1855). The MTP flags the launcher itself added are the caller's to tell apart (mtp_in_args)."""
    e = os.environ if env is None else env
    for x in [str(t) for t in extra]:
        if _flag_name(x) in NGRAM_USER_PICK:
            return f"your own {_flag_name(x)}"
    for k in e:
        if k.startswith(NGRAM_USER_ENV) and (e.get(k) or "").strip():
            return f"your own {k}"
    if config_ini_spec_types(e):
        return "a spec-type in your config.ini"
    try:                    # critic L2: a drafter key of a config.ini (spec-type, spec-default, a draft model); tuning keys such as draft-max pick no drafter (LAUNCHER-1855)
        for path in llama_config_ini_paths(e):
            try:
                ini = parse_llama_ini(open(path, encoding="utf-8", errors="replace").read())
            except OSError:
                continue
            for sec in ("*", "default"):
                for k, v in (ini.get(sec) or {}).items():
                    if str(v).strip() and str(k).lstrip("-").replace("_", "-") in NGRAM_USER_INI:
                        return f"your config.ini ({k})"
    except Exception:
        pass
    return None


def ngram_user_tuning(extra):
    """LAUNCHER-1855: your speculation tuning flags (they pick no drafter, so they pass through beside the launcher's own speculation), for the start line."""
    out = []
    for x in [str(t) for t in extra]:
        n = _flag_name(x)
        if n.startswith(NGRAM_USER_TUNE) and n not in NGRAM_USER_PICK and n not in ("--special",) and n not in out:
            out.append(n)
    return out


def _ngram_tuning_note(f):
    """LAUNCHER-1855 (critic e6163149 F1): ngram-simple reads only the --spec-ngram-simple-* settings; the other tuning flags pass through and do nothing for it."""
    t = f.get("user_tuning") or []
    own = [x for x in t if x.replace("_", "-").startswith("--spec-ngram-simple-")]
    other = [x for x in t if x not in own]
    out = ""
    if own:
        out += f"; your {', '.join(own)} tune{'s' if len(own) == 1 else ''} it"
    if other:
        out += f"; your {', '.join(other)} pass{'es' if len(other) == 1 else ''} through but do{'es' if len(other) == 1 else ''} nothing for ngram-simple (settings of other drafters)"
    return out


def ngram_decide(want, f):
    """LAUNCHER-1855: _ngram_decide, and an off line says when your tuning flags then tune nothing (no drafter runs: not MTP, not one of yours)."""
    on, line, say_it = _ngram_decide(want, f)
    t = f.get("user_tuning") or []
    if not on and t and not f.get("user_spec") and not f.get("mtp_on"):
        line += f"; your {', '.join(t)} pick{'s' if len(t) == 1 else ''} no drafter, so no drafting runs (--spec-type or --ngram picks one)"
    return on, line, say_it


def _ngram_decide(want, f):
    """DECODE-1612: -> (on, one-line reason, say). want: True (--ngram), False (--no-ngram), None (default). f: the facts (see ngram_args). say: print the reason (on, or asked for and refused,
    or turned off by you); DEFAULTS-1703 (rule 6, main 12-25): every start says it, off included, with the reason. Order: your own choice, the scope conditions, then the default.
    A --ngram (or MOE_CACHE_NGRAM=1) of yours is honoured on a mixture-of-experts or recurrent model too (the default there stays off: not measured), and the on line says so."""
    asked = want is True or (f.get("env") or "").strip() == "1"
    off_by_you = want is False or (f.get("env") or "").strip() == "0"
    if f.get("exact"):
        return False, "moe-cache: n-gram drafting off (--exact)", True
    if off_by_you:
        return False, f"moe-cache: n-gram drafting off ({'--no-ngram' if want is False else 'MOE_CACHE_NGRAM=0'})", True
    if f.get("user_spec") and not f.get("stock") and not f.get("mtp_on"):
        # DEFAULTS-1703 (engine-b2-1 12-25): your own --spec-type is not "off": it runs as you gave it; the launcher adds no n-gram flags of its own
        return False, (f"moe-cache: n-gram drafting not added by the launcher: {f['user_spec']} sets the speculation, and it runs as you gave it"
                       + (f"; {f['user_spec'].replace('your own ', 'your ')} wins over --ngram (one speculation setting at a time)" if asked else "")), True
    if not (NGRAM_DEFAULT_ON or asked):
        return False, "moe-cache: n-gram drafting off: off by default in this build (--ngram or MOE_CACHE_NGRAM=1 turns it on)", True
    why = None
    if f.get("stock"):
        why = "--stock is the comparison arm"
    elif f.get("user_spec"):
        why = f"speculation is set by {f['user_spec']}: left as given"
    elif f.get("mtp_on"):
        why = "MTP is on (the two were not measured together)"
    elif not f.get("dense") and not asked:
        why = "a mixture-of-experts model (each drafted token reads more experts; MTP is the drafting there; --ngram turns it on anyway)"         # DEFAULTS-1613 (main 12-21): dense models of any architecture only
    elif f.get("recurrent") and not asked:
        why = "the model has recurrent / hybrid layers (not measured; --ngram turns it on anyway)"
    elif f.get("embeddings"):
        why = "an embeddings / rerank server"
    elif not f.get("server_has"):
        why = "this llama-server has no ngram-simple speculative type in its --help"
    # DEFAULTS-1613 (main 12-21, owner "Yes, all ON"): CPU offload is no longer a gate (measured with the whole model on the GPU only: said in the on line); ngram-simple drafts only where it
    # finds a match, so text with no repeats costs little (chat / extract / rewrite 0.98-1.00x measured)
    if why:
        # DEFAULTS-1613: with the default on, a model of the measured kind (qwen3, not recurrent) that loses it says why (a default the user would have had); other models stay quiet
        return False, f"moe-cache: n-gram drafting off: {why}", True
    unmeasured = "a mixture-of-experts" if not f.get("dense") else ("a recurrent / hybrid" if f.get("recurrent") else "")
    if unmeasured:       # DEFAULTS-1703: your --ngram on a model kind we have not measured: on, and said so
        return True, (f"moe-cache: n-gram drafting on ({' '.join(NGRAM_ARGS)}) because you asked for it; NOT measured on {unmeasured} model (the default there is off); "
                      + "--no-ngram turns it off" + _ngram_tuning_note(f)), True
    return True, (f"moe-cache: n-gram drafting on ({' '.join(NGRAM_ARGS)}): copies runs of tokens already in the prompt or the answer and lets the model check them; "
                  f"{NGRAM_MEASURED}; --no-ngram or MOE_CACHE_NGRAM=0 turns it off" + _ngram_tuning_note(f)), True


def ngram_over_mtp(a, extra, env=None, ls=None, model=None, dense=False, ctx=None, machine=None, will_ngram=None):
    """DEFAULTS-1703 (main 12-25, rule 8: a refused --ngram is a silent ignore): a --ngram (or MOE_CACHE_NGRAM=1) of yours turns the MTP DEFAULT off, with one line; with --mtp
    of yours as well the start is refused (one drafting at a time). Not under --exact or --stock, or with a --spec-type of your own (that one wins, and ngram_decide says so)."""
    env = os.environ if env is None else env
    a.ngram_blocked_why = None          # compact-1 cc2d555e N1: each plan decides afresh (no reason carried over from an earlier plan of the same a)
    asked = getattr(a, "ngram", None) is True or (env.get("MOE_CACHE_NGRAM") or "").strip() == "1"
    if not asked or getattr(a, "exact", False) or getattr(a, "stock", False) or ngram_user_spec(extra, env):
        return
    src = "--ngram" if getattr(a, "ngram", None) is True else "MOE_CACHE_NGRAM=1"          # compact-1 3956a2ca N2: name where it came from
    if getattr(a, "mtp", None) is True:
        raise SystemExit(f"moe-cache: --mtp and {src} both asked for: llama-server runs one speculative drafting at a time. Keep one: --mtp (the default on a model with an MTP "
                         "head) or --ngram (then MTP is turned off)")
    if getattr(a, "mtp", None) is None:
        # compact-1 3956a2ca F1: MTP goes off only when the n-gram drafting will really go on (a server with ngram-simple, not an embeddings server, not --cpu-only,
        # a readable header): the n-gram verdict is taken first, quietly, on a copy, with MTP off
        import copy
        probe = copy.copy(a); probe.mtp = False
        if will_ngram is None:
            try:
                will_ngram = bool(ngram_args(probe, ls, model, list(extra), ctx, machine, exact=getattr(a, "exact", False), quiet=True)) if model else False
            except Exception as e:          # compact-1 a10210de N4: the failure is named, not swallowed
                will_ngram = False
                probe.ngram_why = f"moe-cache: n-gram drafting off: the n-gram check failed: {e or type(e).__name__}"
        if not will_ngram:
            # main 12-25: MTP stays, and the n-gram line says why your --ngram did not take. compact-1 a10210de N1: the real ngram_args runs after mtp_args put MTP in the
            # command, and would say "MTP is on" (as if --no-mtp --ngram would run it); it prints the probe's reason instead (a.ngram_blocked_why), so the cause is said once, truly
            if getattr(probe, "ngram_why", "") and probe.ngram_why != "not decided":
                a.ngram_blocked_why = probe.ngram_why
            if model and mtp_will_run(a, ls, model, extra, dense):
                say(f"moe-cache: MTP stays on: your {src} cannot run here (the n-gram line says why)", err=True)
            return
        would = bool(model) and mtp_will_run(a, ls, model, extra, dense)          # said only when MTP would have run (a model with a head, a server with draft-mtp)
        a.mtp = False
        if would:
                say(f"moe-cache: MTP off because you asked for {src} (one speculative drafting at a time; --mtp instead of --ngram keeps MTP)")          # DEFAULTS-1761: doing what you asked: information


def _ngram_asked(a, env=None):
    """DEFAULTS-1761: a --ngram (or MOE_CACHE_NGRAM=1) of yours: only then is an n-gram off line a warning (stderr)."""
    env = os.environ if env is None else env
    return getattr(a, "ngram", None) is True or (env.get("MOE_CACHE_NGRAM") or "").strip() == "1"


def ngram_args(a, ls, model, extra, ctx, machine, exact=False, quiet=False):
    """The --spec-type ngram-simple arguments (an empty list when off) and the reason, decided BEFORE the placement and fit stages so their GPU plan counts the output buffers the flag adds
    (plan review F1: +(1 + 48 rows) x vocab x 4 B per slot at most; a.ngram_gib_per_slot). Sets a.ngram_on / a.ngram_why for the plan file. The auto-tune never sees it: the scope is a dense model
    wholly on the GPU, where it tunes no placement (critic L4); a probe load that did run with it would be stored with spec=True and counted as such."""
    a.ngram_on, a.ngram_why, a.ngram_gib_per_slot = False, "not decided", 0.0
    a.ngram_moe_bytes = 0
    blocked = getattr(a, "ngram_blocked_why", None)
    if blocked:          # compact-1 a10210de N1: ngram_over_mtp's probe found your --ngram cannot run here; that reason, not "MTP is on"
        a.ngram_why = blocked
        if not quiet:
            say(blocked, err=True)
        return []
    if getattr(a, "cpu_only", False):
        a.ngram_why = "moe-cache: n-gram drafting off: --cpu-only (the n-gram stage plans GPU buffers; not set up for a CPU-only server)"
        if not quiet:
            say(a.ngram_why, err=_ngram_asked(a))          # DEFAULTS-1703 (compact-1 F2): every start says it; DEFAULTS-1761: a warning only when you asked for it
        return []
    try:
        planner_path()
        from gguf_plan import ngram_header_facts, ngram_gib_per_slot
        h = ngram_header_facts(model)
    except Exception as e:
        a.ngram_why = f"moe-cache: n-gram drafting off: the model header could not be read ({e or type(e).__name__})"
        if not quiet:
            say(a.ngram_why, err=_ngram_asked(a))          # DEFAULTS-1703 (compact-1 F2); DEFAULTS-1761
        return []
    mtp_on = bool(mtp_in_args(extra))
    own = None if mtp_on else ngram_user_spec(extra)
    np_arg = arg_after(extra, "-np", "--parallel") or os.environ.get("LLAMA_ARG_N_PARALLEL")
    try:
        _dense = bool(is_dense_model(model))
    except Exception:
        _dense = False
    f = {"exact": exact, "stock": bool(getattr(a, "stock", False)), "agent": bool(getattr(a, "agent", False) or getattr(a, "project", None)), "env": os.environ.get("MOE_CACHE_NGRAM", ""), "user_spec": own, "user_tuning": ngram_user_tuning(extra), "mtp_on": mtp_on, "arch": h["arch"], "recurrent": h["recurrent"],
         "mmproj": bool(arg_after(extra, *MMPROJ_FLAGS) or getattr(a, "mmproj", None) or any(str(x).startswith(("--mmproj=", "-hf", "--hf-repo")) for x in extra)),
         "embeddings": any(str(x).split("=", 1)[0] in NGRAM_EMBED_FLAGS for x in extra), "np_user": np_in(extra) if np_arg else None, "in_scope_hint": bool(_dense and not h["recurrent"]), "dense": _dense,
         "server_has": False, "fits": None}
    quick = ngram_decide(getattr(a, "ngram", None), {**f, "server_has": True, "fits": True})        # the cheap conditions first: the help text and the GPU check run only when everything else holds
    if quick[0]:
        try:
            f["server_has"] = "ngram-simple" in ls_help(ls)
        except Exception:
            f["server_has"] = False
        if f["server_has"] and not h.get("vocab"):
            # DEFAULTS-1703 (main 12-25 test): ngram_header_facts gives vocab 0 for a file it cannot read (it does not raise); checked only here, where the buffers are sized,
            # so --exact, --stock and the other reasons keep their own line
            a.ngram_why = "moe-cache: n-gram drafting off: the model header could not be read (no vocabulary size in it)"
            if not quiet:
                say(a.ngram_why, err=_ngram_asked(a))          # DEFAULTS-1761
            return []
        if f["server_has"]:
            a.ngram_gib_per_slot = ngram_gib_per_slot(h["vocab"])          # the dense fit and the MoE placement below count it (a.ngram_moe_bytes)
            f["fits"] = True          # DEFAULTS-1613: not a gate any more; the plan counts the n-gram buffers (a.ngram_gib_per_slot) wherever it puts the layers
    on, why, say_it = ngram_decide(getattr(a, "ngram", None), f)
    a.ngram_on, a.ngram_why = on, why
    # DEFAULTS-1703 (compact-1 F1, main 12-25): the dense fit counts the buffers per slot (dense_gpu_fit_pair / measured_need); the MoE placement takes them off its free figure,
    # all slots at once (gpu_room_inputs and the out-of-memory re-plan, as the vision projector's share), so a --ngram of yours on a MoE model is planned with them
    a.ngram_moe_bytes = int(a.ngram_gib_per_slot * np_in(extra) * 2**30) if (on and not f.get("dense")) else 0
    if not on:
        a.ngram_gib_per_slot = 0.0
    if say_it and not quiet:
        say(why, err=(not on) and _ngram_asked(a))          # DEFAULTS-1761 (compact-1 babbe402 N2): a plain default's off line is information (stdout, plan notes); a warning only for a --ngram of yours that does not run
    return list(NGRAM_ARGS) if on else []


def ngram_verify(a, cmd):
    """DEFAULTS-1613 (main 12-21): n-gram drafting stays on when the finished plan puts layers on the CPU (it was the late undo of the whole-model-on-GPU scope, plan review F1); kept as the hook
    for a later check of the finished command."""
    return cmd


HANDOVER_DEFAULT_ON = True           # CACHE-1421 hand-over default; DEFAULTS-1613 (owner 2026-12-21: every built speed feature on for users): on for users wherever its own check passes, not only our PC class; MOE_CACHE_HANDOVER=0 or --exact turns it off. The same-meaning gate ran on the b12969 patch build (digest a7fb5fd531b7c5ab); its re-run on the b13565 port (HANDOVER_PATCH_DIGEST) and the 0107 PC proof are owed to the PC confirm night (PATCH-1336 P7)
HANDOVER_CAP = 400                   # GGML_SCHED_HANDOVER_MAX_NODES (patch 0101): one Inkling 4-arm run and one Qwen3.6 n=1 no-cap arm on our PC, no sweep
HANDOVER_PATCHES = ("0099", "0101", "0107")      # the hand-over, its cap + engage counter, the NaN fix (CACHE-1518)
HANDOVER_PATCH_DIGEST = "1de73fd28ea89302"       # PATCH-1336: the b13565 port of 0099/0101/0107. First 16 hex of sha256(cat 0099-* 0101-* 0107-*) at review time (tests/handover_default_launch_test.py recomputes it from patches/llama.cpp: an edited patch fails until re-reviewed)
HANDOVER_MEASURED = ("our test PC only: Windows, AMD RX 9070 XT 16 GB, Vulkan; 8k, 64k and 128k; one client; MTP off (typed env, n=2, forecast, Qwen4-35B-A3B Q4_K_M, 12-20): faster decode; same-meaning gate passed on our test laptop with the llama.cpp b12969 build of these patches (RTX 4060, Qwen4-35B-A3B UD-IQ3_XXS, 31 expert layers on the CPU, one run: same top token 100 %, 142 of 202 tasks right with and without it, no looping); "
                     "the gate is not yet re-run on this b13565 build (planned on our test PC); other machines, contexts, --agent / --project and MTP are not measured")     # DEFAULTS-1613: what is measured is said, no longer a gate (the owner: not measured = on)
HANDOVER_USER_FLAGS = ("-ot", "--override-tensor", "-dev", "--device", "-ts", "--tensor-split", "-sm", "--split-mode", "-mg", "--main-gpu", "-ngl", "--n-gpu-layers", "--gpu-layers")
HANDOVER_USER_ENV = ("LLAMA_ARG_OVERRIDE_TENSOR", "LLAMA_ARG_DEVICE", "LLAMA_ARG_TENSOR_SPLIT", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_MAIN_GPU", "LLAMA_ARG_N_GPU_LAYERS")


def llama_handover_digest(ls):
    """The 'patch handover content <16 hex>' line of the kit's PATCHES-moe-cache.txt (tools/bundle_llama_patched.sh: the digest of patches 0099 + 0101 + 0107 as built), or None."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(ls)), "PATCHES-moe-cache.txt"), encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.fullmatch(r"patch handover content ([0-9a-f]{16})", line.rstrip("\r\n"))
                if m:
                    return m.group(1)
    except Exception:
        return None
    return None


def handover_kit_why(ls):
    """None when the kit carries the hand-over patches with exactly the reviewed content, else why not (R21 F7/F10)."""
    codes = llama_patch_codes(ls)
    if not codes:
        return "the kit's patch list is missing or unreadable (PATCHES-moe-cache.txt)"
    missing = [c for c in HANDOVER_PATCHES if c not in codes]
    if missing:
        return "the kit lacks patch " + ", ".join(missing) + " (the hand-over needs " + ", ".join(HANDOVER_PATCHES) + ")"
    d = llama_handover_digest(ls)
    if d != HANDOVER_PATCH_DIGEST:
        return "the kit's hand-over patches are not the reviewed ones (digest " + (d or "missing") + ")"
    return None


HANDOVER_FLAG_OFF = [False]      # set from --no-handover at the end of every parse_server() call (as WATCH_OFF is)


def handover_switch():
    """-> (asked, off): MOE_CACHE_HANDOVER=1 asks for it where the scope holds, 0 turns it off; junk is said and ignored."""
    if HANDOVER_FLAG_OFF[0]:        # --no-handover (DEFAULTS-1613 rule 6): the feature's own off flag wins over MOE_CACHE_HANDOVER
        return False, True
    v = os.environ.get("MOE_CACHE_HANDOVER", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True, False
    if v in ("0", "false", "no", "off"):
        return False, True
    if v:
        say(f"moe-cache: MOE_CACHE_HANDOVER={v}: not understood (1 or 0): ignored", err=True)
    return False, False


HANDOVER_NO_PROBE_WHY = "the card could not be isolated (no device probe result)"
HANDOVER_NVIDIA_RE = re.compile(r"nvidia|geforce|quadro|tesla", re.I)
HANDOVER_NVIDIA_WHY = ("the picked GPU is an NVIDIA card on Vulkan: the server hung at its first request with the hand-over on, on our one test laptop (RTX 4060, "
                       "Linux, NVIDIA driver 620.85, Qwen4-35B-A3B UD-IQ3_XXS at 64k: 7 of 8 starts hung with it on, 4 of them knob-screen arms; 6 of 6 answered with it off). "
                       "Other NVIDIA drivers and Windows are not tested either way. Off until that is fixed; MOE_CACHE_HANDOVER=1 turns it on anyway")


HANDOVER_RDNA4_RE = re.compile(r"gfx12\d\d|\bRX\s*9\d{3}\b|\bR9\d{3}\b", re.I)    # RDNA4: RX 9060 / 9070 (XT), Radeon AI PRO R9700; RADV adds "(RADV GFX1201)"
HANDOVER_SCRATCH_WHY = ("in long prompts llama.cpp's flash attention copies the KV cache into a scratch buffer that grows in 16 MiB steps, and with the hand-over on the old buffers "
                        "stay allocated until the prompt ends, so the card can run out of GPU memory (HTTP 500 after about 41k tokens on our test laptop, RTX 4060 8 GB, f16 KV cache). "
                        "llama.cpp takes that path in llama-server's default setup (several slots sharing one KV cache, flash attention) on AMD and NVIDIA cards, on Intel Xe cards whose "
                        "flash-attention kernel reads row lists, on AMD cards before RDNA4 also without shared slots, and on every card with a quantized KV cache. "
                        "It stays on only on an AMD RDNA4 card on Windows (our test PC ran 64k and 128k with it without an error, one run each; Windows probably moves what does not fit into shared memory instead of failing). "
                        "Off until the fix is in; MOE_CACHE_HANDOVER=1 turns it on anyway")
HANDOVER_KV_WHY = ("the KV cache is quantized (--cache-type-k / --cache-type-v, or the draft model's -ctkd / -ctvd): llama.cpp's flash attention then converts it into a scratch buffer "
                   "that grows in 16 MiB steps in long prompts, and with the hand-over on the old buffers stay allocated until the prompt ends, so the card can run out of GPU memory. "
                   "Off until the fix is in; MOE_CACHE_HANDOVER=1 turns it on anyway")
HANDOVER_KV_PLAIN = ("f16", "bf16", "f32")


def handover_vendor_why(a, machine=None):
    """ENGINE-1673 / ENGINE-1705 (rule 8 guards): why the hand-over default stays off on this card, or None. NVIDIA on Vulkan: 1673 (a hang). Any other Vulkan card: 1705
    (the gated scratch growth can run the card out of GPU memory; llama-server's shared-slot default sends AMD, NVIDIA and Intel Xe down that path), except an AMD RDNA4 card
    on Windows, the one class measured with it (our test PC, 64k and 128k, n=1 each, no error; that Windows pages what does not fit instead of failing is likely, not recorded).
    machine None (unknown OS) counts as Windows, the measured case, only for RDNA4. Not applied when MOE_CACHE_HANDOVER=1 asks for it (handover_stage).
    Called before the command exists (phase A), so the KV type is checked apart (handover_kv_why). Remove the 1705 part when patch 0117 (ENGINE-1705 fix) is in the kit."""
    gpu = getattr(a, "ho_gpu", None)
    if gpu and str(gpu[0]).startswith("Vulkan"):
        if HANDOVER_NVIDIA_RE.search(str(gpu[1])):
            return HANDOVER_NVIDIA_WHY
        if not HANDOVER_RDNA4_RE.search(str(gpu[1])):
            return "the picked GPU is not an AMD RDNA4 card (RX 9000 series): " + HANDOVER_SCRATCH_WHY
        if machine is not None and not getattr(machine, "windows", False):
            return "the picked GPU is an AMD RDNA4 card, but not on Windows: " + HANDOVER_SCRATCH_WHY
    return None


def handover_kv_why(cmd):
    """ENGINE-1705 (rule 8 guard): the hand-over default stays off when the command quantizes the KV cache (llama.cpp's flash attention then takes the growing-scratch path on every
    vendor), or None. Not applied when MOE_CACHE_HANDOVER=1 asks for it."""
    for flags, env_name in ((("--cache-type-k", "-ctk"), "LLAMA_ARG_CACHE_TYPE_K"), (("--cache-type-v", "-ctv"), "LLAMA_ARG_CACHE_TYPE_V"),
                            (("--spec-draft-type-k", "-ctkd", "--cache-type-k-draft"), "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"),
                            (("--spec-draft-type-v", "-ctvd", "--cache-type-v-draft"), "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V")):
        t = arg_after(cmd, *flags) or os.environ.get(env_name, "")   # llama-server reads the env when the flag is absent
        if t and str(t).strip().lower() not in HANDOVER_KV_PLAIN:
            return HANDOVER_KV_WHY
    return None


def handover_scope_why(a, cmd, ctx, ls, machine, user_argv, final=False):
    """The first condition of the hand-over default that fails (a short reason), or None when all hold (R21 plan_handover_default.md, conditions 1-9). Pure: says nothing, changes nothing.
    final=True is the check on the finished command (after the auto-tune and the commit check): the kit and pin conditions were decided already."""
    if getattr(a, "exact", False):
        return "--exact"
    gpu = getattr(a, "ho_gpu", None)
    if not gpu:
        return "no GPU listing"
    if not str(gpu[0]).startswith("Vulkan"):
        return "the picked GPU is not a Vulkan device (patch 0099 has the hand-over hooks only in the Vulkan backend)"
    if is_igpu_name(str(gpu[1])):
        return "the picked GPU is an integrated GPU / APU (it shares system RAM: nothing to overlap)"
    ag = getattr(a, "ho_ag", None)
    if ag is not None and "," in str(ag[0]):
        return "more than one GPU is picked (patch 0099 hands over to exactly one GPU backend)"
    if ag is None and int(getattr(a, "ho_n_vulkan", 0) or 0) != 1:
        return "more than one Vulkan device is visible and the launcher picked none (the patch refuses every graph then, n1213ho7)"
    if os.environ.get("GGML_SCHED_HANDOVER", "").strip() or os.environ.get("GGML_VK_VISIBLE_DEVICES", "").strip():
        return "your own GGML_SCHED_HANDOVER / GGML_VK_VISIBLE_DEVICES decides"
    # your own GGML_SCHED_HANDOVER_MAX_NODES is not a reason to stay off: it is kept below (handover_stage)
    # DEFAULTS-1613: Windows, the AMD 16 GB class, the 8k/64k/128k bands, --agent / --project and MTP were 'not measured' limits, not correctness ones: dropped (HANDOVER_MEASURED says what was run)
    if any(str(x) in HANDOVER_USER_FLAGS or str(x).startswith(("--override-tensor=", "--device=", "--tensor-split=", "--split-mode=", "--main-gpu=", "--n-gpu-layers=", "--gpu-layers=", "-ngl=")) for x in user_argv):
        return "your own -ot / --device / --tensor-split / --split-mode / --main-gpu / -ngl wins"
    if any(os.environ.get(k) for k in HANDOVER_USER_ENV):
        return "a LLAMA_ARG_ environment variable of yours sets one of those"
    ncm = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
    ot = arg_after(cmd, "-ot", "--override-tensor") or ""
    if not ((ncm and str(ncm).isdigit() and int(ncm) > 0) or ("exps" in ot and "=CPU" in ot)):
        return "no expert layers on the CPU in the final command (nothing to hand over)"
    if not final:
        kit = handover_kit_why(ls)
        if kit:
            return kit
        pin = getattr(a, "ho_pin", None)
        if pin and not pin[0]:
            return "the card could not be isolated: " + str(pin[2])
        if ag is not None and not pin:
            return HANDOVER_NO_PROBE_WHY
    return None


def handover_stage(a, cmd, env, ctx, ls, machine, user_argv):
    """CACHE-1421 hand-over default, phase B (R21 F4): called once with the command the auto-tune is about to see. When MOE_CACHE_HANDOVER=1 (or HANDOVER_DEFAULT_ON) and every condition of
    handover_scope_why holds, the server gets GGML_SCHED_HANDOVER=1, the cap, and llama.cpp sees only the picked card (GGML_VK_VISIBLE_DEVICES + --device from the early raw-order probe, phase A).
    Returns the command; env is changed in place. a.handover_on / a.handover_why record the outcome for the plan file."""
    a.handover_on, a.handover_why, a.handover_undo = False, None, None
    asked, off = handover_switch()
    if off or not (HANDOVER_DEFAULT_ON or asked):
        a.handover_why = ("--no-handover" if HANDOVER_FLAG_OFF[0] else "MOE_CACHE_HANDOVER=0") if off else "off by default (opt-in with MOE_CACHE_HANDOVER=1)"
        if HANDOVER_FLAG_OFF[0]:
            say("moe-cache: hand-over off: --no-handover", err=True)
        return cmd
    try:
        why = handover_scope_why(a, cmd, ctx, ls, machine, user_argv)
        if not asked and (not why or why == HANDOVER_NO_PROBE_WHY):
            why = handover_vendor_why(a, machine) or handover_kv_why(cmd) or why   # ENGINE-1673 / 1705: checked last, so a start that is off for another reason says that one (phase A skips the probe for this card, so 'no device probe result' is the guard's)
    except Exception as e:
        why = f"not decided ({type(e).__name__}: {e})"
    if why:
        a.handover_why = why
        kit_has = not handover_kit_why(ls) if ls else False        # DEFAULTS-1613: said where it could have run (our kit), not on every stock llama-server or all-GPU plan
        if asked or (kit_has and "no expert layers on the CPU" not in why and "not a Vulkan device" not in why):
            say(f"moe-cache: hand-over off: {why}", err=True)
        return cmd
    pin = getattr(a, "ho_pin", None)
    prev_dev = arg_after(cmd, "--device", "-dev")
    new = list(cmd)
    undo = {"env": [], "device": prev_dev}
    if pin and pin[0]:
        new = set_cmd_flag(new, "--device", pin[1], ("-dev",))
        env.append(("GGML_VK_VISIBLE_DEVICES", pin[0]))
        undo["env"].append("GGML_VK_VISIBLE_DEVICES")
        a.vk_visible = pin[0]
    env.append(("GGML_SCHED_HANDOVER", "1"))
    undo["env"].append("GGML_SCHED_HANDOVER")
    cap_user = os.environ.get("GGML_SCHED_HANDOVER_MAX_NODES", "").strip()
    if not cap_user:
        env.append(("GGML_SCHED_HANDOVER_MAX_NODES", str(HANDOVER_CAP)))
        undo["env"].append("GGML_SCHED_HANDOVER_MAX_NODES")
    a.handover_on, a.handover_undo = True, undo
    a.handover_cap = cap_user or str(HANDOVER_CAP)
    a.handover_cap_user = bool(cap_user)
    card = (getattr(a, "ho_gpu", None) or ("", "the card"))[1]
    say(f"moe-cache: hand-over ON ({'MOE_CACHE_HANDOVER=1' if asked else 'default'}): GGML_SCHED_HANDOVER=1 (the next GPU split is submitted before the CPU split runs), cap GGML_SCHED_HANDOVER_MAX_NODES={a.handover_cap}"
        + (" (yours)" if cap_user else " (our measurement: one Inkling run and one Qwen3.6 arm on our PC, no sweep)")
        + (f", llama.cpp sees only {card} (GGML_VK_VISIBLE_DEVICES={pin[0]}, Vulkan's raw device order" + (f"; it is {pin[1]} there" if pin[1] != prev_dev else "") + ")" if pin and pin[0] else "")
        + f". Measured on {HANDOVER_MEASURED}; this launcher path built, not measured. The server prints 'hand-over: ... engaged on N % of decode graphs' every 512 graphs and at exit. "
          "MOE_CACHE_HANDOVER=0 or --exact turns it off", err=True)
    return new


def handover_verify(a, cmd, env, ctx, ls, machine, user_argv):
    """Phase B check on the FINISHED command (after the auto-tune, the commit check and the cache record): a later stage may have taken the experts off the CPU or changed the plan below a condition.
    Then the hand-over and the pin are undone together (the pin alone was never measured: its docstring says ONLY while the hand-over is on). Returns the command."""
    if not getattr(a, "handover_on", False):
        return cmd
    try:
        why = handover_scope_why(a, cmd, ctx, ls, machine, user_argv, final=True)
        if not why and not handover_switch()[0]:
            why = handover_kv_why(cmd)   # ENGINE-1705: a later stage (the KV ladder) may have quantized the KV cache
    except Exception as e:
        why = f"not decided ({type(e).__name__}: {e})"
    if not why:
        return cmd
    undo = a.handover_undo or {}
    drop = set(undo.get("env") or [])
    env[:] = [(k, v) for k, v in env if k not in drop]
    if undo.get("device"):
        cmd = set_cmd_flag(list(cmd), "--device", undo["device"], ("-dev",))
    a.vk_visible = None
    a.handover_on, a.handover_why = False, why
    say(f"moe-cache: hand-over OFF after all: {why} (the final command changed after the hand-over was chosen; the card pin is undone with it)", err=True)
    return cmd


def dense_spill_stage(a, cmd, ub, user_argv, ctx, ls, machine, dense):
    """LAUNCHER-1067 / TEST-1205 arm D, default since LAUNCHER-1225 (items 607 + 614): a dense model that still spills out of GPU memory at 128k+ (after the KV ladder) on Windows gets
    -np 1 (one slot: llama.cpp's per-slot buffers go; 449 MiB freed on the 27B) and -ub 256 (half the compute buffer; at 128k exactly -ub 1024, owner decision 2026-12-19: dense_spill_ub). Measured scope: PC RX 9070 XT, 27B UD-IQ4_XS, 128k,
    6-turn, one A and one B on a quiet PC (forecast): A 270.1 prompt / 8.57 decode, B 382.7 / 10.58 = +41.7 % / +23.5 %; quality gate item 357 passed (KLD ~0, top-1 100 %).
    Below 128k it is OFF by default: at 64k the 27B lost 49 % prompt (item 606_r, +9.4 % decode). The env switch overrides both ways: MOE_CACHE_DENSE_SPILL_RULE=1 forces it on
    from 64k up (the old test switch), =0 forces it off. Never with --exact, the user's own -np / --parallel / -ub / --ub, or a plan that does not spill. Returns (cmd, ub)."""
    sw = os.environ.get("MOE_CACHE_DENSE_SPILL_RULE", "")
    sw_m = os.environ.get("MOE_CACHE_DENSE_SPILL_MARGIN", "").strip().lower()
    if sw_m and sw_m not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
        say(f"moe-cache: MOE_CACHE_DENSE_SPILL_MARGIN={sw_m}: not understood (1 turns the option on, 0 keeps it off): ignored", err=True)      # critic-fable-2 M2 (R22)
    elif sw_m in ("1", "true", "yes", "on"):
        why_not = ("MOE_CACHE_DENSE_SPILL_RULE=0 switches the dense spill logic off" if sw == "0" else "MOE_CACHE_DENSE_SPILL_RULE=1 forces the 128k rule" if sw == "1" else
                   "--exact" if a.exact else "this is not a dense model" if not dense else f"{int(ctx or 0) // 1024}k is the dense spill rule's range (128k and up)" if int(ctx or 0) >= DENSE_SPILL_DEFAULT_CTX else "")
        if why_not:
            say(f"moe-cache: MOE_CACHE_DENSE_SPILL_MARGIN=1: not applied ({why_not})", err=True)
    if sw == "0":
        if dense and not a.exact and int(ctx or 0) < DENSE_SPILL_DEFAULT_CTX:
            dense_spill_unruled_line(a, cmd, ctx, ls, machine, user_argv)       # critic-opus-20 low: the rule's own switch off still says the plan spills
        return cmd, ub
    if a.exact or not dense:
        return cmd, ub
    forced = sw == "1"
    floor = DENSE_SPILL_MIN_CTX if forced else DENSE_SPILL_DEFAULT_CTX
    if int(ctx or 0) < floor:
        if not forced:
            done = dense_spill_margin_default(a, cmd, ub, ctx, ls, machine, user_argv)
            if done:
                return done
        dense_spill_unruled_line(a, cmd, ctx, ls, machine, user_argv)
        return cmd, ub
    if not forced and not machine.windows:
        # R19 (critic of 347bbf3): measured only on Windows (AMD Vulkan, where a plan that does not fit spills into shared memory); elsewhere off until measured
        say(f"moe-cache: dense spill rule: off on this machine (measured only on Windows; MOE_CACHE_DENSE_SPILL_RULE=1 turns it on)", err=True)
        return cmd, ub
    why = "MOE_CACHE_DENSE_SPILL_RULE=1, forced on" if forced else f"default at {DENSE_SPILL_DEFAULT_CTX // 1024}k+; MOE_CACHE_DENSE_SPILL_RULE=0 turns it off"
    if a.ub != "auto" or any(x in ("-np", "--parallel", "-ub", "--ubatch-size") or x.startswith(("--parallel=", "--ubatch-size=")) for x in user_argv):
        say(f"moe-cache: dense spill rule ({why}): your own -np / -ub win: not applied", err=True)
        return cmd, ub
    try:
        triple = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fit = kv_fit_entry(triple, *kv_given(cmd), a.model)
    except Exception:
        fit = None
    if not fit or fit.get("fits"):
        say(f"moe-cache: dense spill rule ({why}): " + ("the plan does not spill: not applied" if fit else "no GPU memory estimate: not applied"), err=True)
        return cmd, ub
    new = [x for x in cmd]
    # Opus critic #2 L1: "fits at -np 1 -ub 256" is read from the SAME sized plan the KV ladder uses (rule=True: its stored -np 1 -ub 256 record when there is one), so the two cannot disagree
    fits256 = None
    try:
        tr = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), rule=True, swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fr = kv_fit_entry(tr, *kv_given(cmd), a.model) if tr else None
        if fr and fr.get("one_slot"):
            fits256 = bool(fr.get("fits"))          # L6: an entry that is not the -np 1 plan says nothing about -ub 256: stay unknown and use the default plan's estimate
    except Exception:
        fits256 = None
    rub = dense_spill_pick_ub(ctx, fit.get("np1_saves_gib", 0.0), fit.get("over_gib"), fits256)
    new = set_cmd_flag(new, "-ub", str(rub), ("--ubatch-size",))
    new = set_cmd_flag(new, "-np", "1", ("--parallel",))
    a.spill_locked = True             # the auto-tune leaves -ub / -np alone (autotune_stage)
    ub_saves = dense_spill_ub_saves(rub)
    after = max(fit['over_gib'] - fit.get('np1_saves_gib', 0.0) - ub_saves, 0.0)
    a.dense_spill_after_gib = after
    say(f"moe-cache: dense spill rule ({why}): the plan spills {fit['over_gib']:.1f} GiB at {ctx // 1024}k (estimate with 4 slots and -ub 512): "
        f"-np 1 (frees {fit.get('np1_saves_gib', 0.0):.1f} GiB of per-slot state, from the GGUF header) and -ub {rub} (" + (f"frees about {ub_saves:.2f} GiB" if ub_saves >= 0 else f"costs about {-ub_saves:.2f} GiB more than -ub 512: faster prompts, the memory estimate counts it") + ", compute buffer scaled from one measurement on the 27B) "
        f"leave about {after:.1f} GiB spilled (planner estimate, not measured on this run); GPU weights {fit['model_gib']:.1f} GiB = file minus token embedding {fit['host_side_gib']:.1f} GiB (kept on the CPU)" + (" (a tied model: its output copy of the embedding is on the GPU and counted)" if (fit.get("head") or {}).get("tied") else "")
        + (f" minus MTP {fit['mtp_skipped_gib']:.1f} GiB (not loaded while MTP is off)" if fit['mtp_skipped_gib'] > 0 else "") + (f"; -ub {rub} at 128k: PC 27B UD-IQ4_XS, forecast n=2 per arm: prompt +25 %, decode -4 %, whole conversation 16 % shorter; the owner chose it knowing decode loses 4 %; MOE_CACHE_DENSE_SPILL_RULE=0 turns the rule off" if rub == DENSE_SPILL_UB_128K else "; rule tried on our test PC (27B UD-IQ4_XS, 128k); no speed figure is claimed") + ("; the learned FFN-in-RAM placement in this command stays (the estimate does not count it)" if any(str(x).endswith(".weight=CPU") for x in cmd) else ""))
    return new, str(rub)


def set_cmd_flag(cmd, name, value, also=()):
    """cmd with `name value` (every spelling in also replaced) at the place of the first one, or appended."""
    names = (name,) + tuple(also)
    out, i, done = [], 0, False
    while i < len(cmd):
        if cmd[i] in names and i + 1 < len(cmd):
            if not done:
                out += [name, value]
                done = True
            i += 2
            continue
        out.append(cmd[i])
        i += 1
    return out if done else out + [name, value]


def tune_mtp_ok(a, cmd):
    """LAUNCHER-1169 (test switch MOE_CACHE_TUNE_MTP=1, off by default): MTP drafting is an auto-tune candidate for a DENSE model with an MTP head on a llama-server that has
    draft-mtp, when the plan has no drafting yet (a dense model is off by default: measured slower; --mtp turns it on). False on any doubt."""
    if os.environ.get("MOE_CACHE_TUNE_MTP") != "1" or (getattr(a, "plan_facts", None) or {}).get("model") != "dense" or "--spec-type" in cmd:
        return False
    try:
        planner_path()
        from gguf_plan import mtp_layers
        return bool(mtp_layers(a.model)[0]) and "draft-mtp" in ls_help(cmd[0])
    except Exception:
        return False


def tune_threads_of(cmd):
    """LAUNCHER-1225 step 2 (test switch MOE_CACHE_TUNE_THREADS=1, off by default): the plan's thread count for a 'two fewer threads' auto-tune candidate: -t in the command, else
    the physical cores (llama.cpp's own default). None when switched off or unknown."""
    if os.environ.get("MOE_CACHE_TUNE_THREADS") != "1":
        return None
    t = arg_after(cmd, "-t", "--threads")
    if t is not None:
        return int(t) if str(t).isdigit() else None
    try:
        return int(physical_cores()) or None
    except Exception:
        return None


def never_facts(listing, dense, ctx):
    """The scope facts the never-list (planner/never_list.py) checks a row against: GPU backend from the device listing, dense or MoE, context."""
    try:
        planner_path()
        import never_list as nl
        backend = nl.backend_of(listing)
    except Exception:
        backend = None
    return {"backend": backend, "model": "dense" if dense else "moe", "ctx": int(ctx or 0)}


def never_filter(cands, facts):
    """(candidates without the ones the never-list forbids here or whose answer class needs a quality gate that has not passed, ["id (why)", ...] of those left out).
    C0 always stays. Never raises. A missing or broken never_list.json vetoes no row; the answer classes then come from never_list.BUILTIN_CLASSES (the known
    dimensions), and an unknown dimension still counts as changing answers (fail closed)."""
    try:
        planner_path()
        import never_list as nl
    except Exception:
        return cands, []
    kept, out = cands[:1], []
    for c in cands[1:]:
        r = nl.veto(c.edits, facts)
        ok, why = nl.tuner_may_pick(c.edits)          # answer classes: a setting that can change answers needs its passed quality gate
        if r:
            out.append(f"{c.id} ({nl.title(r)})")
        elif (facts or {}).get("model") == "dense" and any(e.get("dim") == "mtp" for e in (c.edits or [])):
            out.append(f"{c.id} (MTP on a dense model: {MTP_DENSE_WHY}; the launcher's own per-machine rule decides it, not the tuner)")       # LAUNCHER-1641: the forecast stage owns the dense MTP default
        elif not ok:
            out.append(f"{c.id} (changes answers: {why})")
        else:
            kept.append(c)
    return kept, out


def never_user_notes(cmd, env, facts):
    """The never-list's notes for listed settings in the finished command or the environment (the user's own; the launcher picks none). [] on any error."""
    try:
        planner_path()
        import never_list as nl
        return nl.user_notes(cmd, env, facts or {})
    except Exception:
        return []


def _max_floor(*floors):
    """The highest of the fit limits given (None = none)."""
    f = [x for x in floors if x is not None]
    return max(f) if f else None


def served_oom_line(line):
    """LAUNCHER-1433: llama-server's Vulkan line for a request whose graph ran out of GPU memory (bytes or str)."""
    t = line if isinstance(line, bytes) else str(line).encode("utf-8", "replace")
    return b"graph compute failed" in t and b"OutOfDeviceMemory" in t


def mtp_served_edge_stage(a, cmd, ncmoe, user_args, machine, ls, model, ctx, engine, n_layers):
    """LAUNCHER-1433: an MTP plan at or below a --n-cpu-moe that ran out of GPU memory here before (a failed load, or a server that failed while serving:
    load_record.save_served_oom) takes one layer more than that value. Only with MTP on, only when the user did not set --n-cpu-moe, and also when auto-tune
    did not run (a model bigger than the memory the server may use is never tuned, so the walk's own edge floor never applies to it). -> (cmd, ncmoe)."""
    try:
        if (not mtp_in_args(cmd) or arg_after(user_args, "--n-cpu-moe", "-ncmoe") is not None
                or any(str(x).startswith(("--n-cpu-moe=", "-ncmoe=")) for x in user_args)):
            return cmd, ncmoe
        cur = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
        if cur is None or not str(cur).isdigit():
            return cmd, ncmoe
        failed = known_failed_edge(a, machine, ls, model, ctx, cmd, engine)
        if failed is None or int(cur) > failed:
            return cmd, ncmoe
        cap = None
        if n_layers:
            cap = int(n_layers)
            if arg_after(cmd, "-md", "--model-draft") is None:       # the head inside the model file adds its block(s): --n-cpu-moe 41 is real on a 40-layer Qwen4 + 1 MTP block
                try:
                    planner_path()
                    from gguf_plan import mtp_layers
                    cap += int(mtp_layers(model)[0] or 0)
                except Exception:
                    pass
        new = failed + 1 if cap is None else min(failed + 1, cap)
        if new <= int(cur):
            return cmd, ncmoe
        out = list(cmd)
        for i, x in enumerate(out[:-1]):
            if x in ("--n-cpu-moe", "-ncmoe"):
                out[i + 1] = str(new)
        say(f"moe-cache: MTP: --n-cpu-moe {new} instead of {cur}: an MTP server ran out of GPU memory here at {failed} (recorded on this machine)", err=True)
        return out, str(new)
    except Exception:
        return cmd, ncmoe


def known_failed_edge(a, machine, ls, model, ctx, cmd, engine):
    """Follow-up 7: the highest --n-cpu-moe a load of this model failed at here (the recorded failed edge, planner/load_record.lookup_edge), or None. The auto-tune walk
    does not load it again: it stops one step above, as at a failed load. Never raises."""
    try:
        if not load_record_on() or getattr(a, "vram_user", a.vram):
            return None
        planner_path()
        import load_record as lr
        gid = (machine.gpu_identity() if hasattr(machine, "gpu_identity") else "") or getattr(a, "plan_gpu_ident", "")
        build, mid = lr.build_id(ls), lr.model_id(model)
        ub = ub_of_cmd(cmd, ctx)                 # LAUNCHER-1480 (Codex d061ace4 M): edges are keyed by the micro-batch llama.cpp runs, as the recorder stores them
        kv = kv_key(cmd)
        free = free_before_load(machine, getattr(a, "plan_free_mib", None))        # the same kind of reading as the one stored with the edge
        return lr.lookup_edge(CACHE_DIR, gid, build, mid, int(arg_after(cmd, "-c", "--ctx-size") or ctx), ub or 0, kv, engine,
                              mtp_in_args(cmd), free_now_mib=free, draft_ub=draft_ub_of(cmd, ls))
    except Exception:
        return None


def cuda_backend(ls):
    """True when the CUDA backend of ggml sits next to this llama-server (ggml-cuda.dll / libggml-cuda.so)."""
    try:
        d = os.path.dirname(which(ls) or ls)
        return any(os.path.isfile(os.path.join(d, n)) for n in ("ggml-cuda.dll", "libggml-cuda.so"))
    except Exception:
        return False


def nvidia_commit_warning(est_words, free, limit, vulkan_counted):
    """TOOLS-1642 item 14.5: the one warning line of an NVIDIA start whose estimated free commit is tight. It used to say 'the estimate is for AMD / Intel GPUs' on every NVIDIA start,
    although an NVIDIA card on the Vulkan build (the kit's llama-server) IS counted like AMD in the estimate (vulkan_counted: no CUDA backend beside llama-server). What is not
    known is whether such a card's memory really takes Windows commit; the outside 8 GB laptop (RTX 3070 Laptop, Vulkan build, 2026-12-21, 5 models) saw free commit fall from 12-17 GB to
    4-8 GB during runs that all finished (records: commit_free_gb), so it is a warning with the run-time guard behind it, never a refusal."""
    how = ("the estimate counts the card's memory like an AMD / Intel Vulkan driver does (this llama-server has no CUDA backend)" if vulkan_counted else
           "the estimate leaves the card's memory out (the CUDA backend is beside llama-server)")
    return (f"moe-cache: WARNING: free commit may be tight for this plan (estimate: {est_words}; {free / 1e9:.1f} GB free of {limit / 1e9:.1f} GB; {how}). "
            "Whether an NVIDIA card's memory takes Windows commit is not proven, so this is a warning, not a refusal and the plan is not changed: starting as planned; "
            "the memory guard stops llama-server if commit runs out. Close big programs if you can")


def commit_stage(a, cmd, env, argv, model, ctx, ncmoe, ub, kv_q8, gpu, machine, mm_bytes=0):
    """LAUNCHER-991, stage "commit": Windows charges GPU allocations (AMD / Intel Vulkan drivers), copied weights, the KV cache of a CPU-only run, the prompt cache and
    llama-server's own buffers to the commit limit (RAM + page file); when it runs out Windows kills programs (the PC, 2026-11-09: claude.exe, dwm.exe, codex.exe).
    Estimates the whole server (planner/commit_guard.py), and when free commit after the load would be under max(6 GB, 12.5 % of the limit) tries smaller layouts (mmap instead of
    copies, smaller -ub, smaller prompt cache, more weights in RAM, last of all the q8_0 KV cache (LAUNCHER-1354); never a shorter context; anything the user fixed stays) and otherwise refuses.
    Returns (cmd, ncmoe, ub, kv_q8, refusal text or None). Linux and macOS: nothing here (the run-time guard watches MemAvailable)."""
    import moe_cache_approx as ax
    if not machine.windows or a.no_commit_check or os.environ.get("MOE_CACHE_COMMIT_CHECK") == "0":
        return cmd, ncmoe, ub, kv_q8, None
    limit, free = machine.win_commit()
    if not limit or free is None:         # free commit of exactly 0 is a figure (the PC is out of commit: the worst case to refuse for), not "not reported"
        say("moe-cache: warning: Windows did not report the commit figures: the commit check is skipped for this start", err=True)
        return cmd, ncmoe, ub, kv_q8, None
    try:
        planner_path()
        import commit_guard as cgd
        f = cgd.facts_from_model(model)
    except Exception as e:
        say(f"moe-cache: warning: the commit check is skipped for this start (the model's layout could not be read: {type(e).__name__}: {e})", err=True)
        return cmd, ncmoe, ub, kv_q8, None
    vram = gpu[2] * 2**20 if gpu and gpu[2] > 0 else (float(a.vram) * 2**30 if a.vram else None)
    L = cgd.layout_from_cmd(cmd, env, f, vram_free=vram, mm_bytes=mm_bytes)
    ev = dict(env)
    user = " ".join(argv)
    flags = lambda *names: any(re.search(r"(^| )" + re.escape(n) + r"( |=|$)", user) for n in names)
    locked = set()
    if LOAD_NONE_BY_RULE[0]: locked.add("loadmode")      # critic L2: the commit check may not undo the launcher's own --load-mode none (it would bring back the mmap staging spike)
    if a.ub != "auto" or flags("-ub", "--ubatch-size", "-b", "--batch-size"): locked.add("ub")
    if a.exact or flags("-ctk", "--cache-type-k", "-ctv", "--cache-type-v") or any(os.environ.get(n) for n in KV_ENV): locked.add("kv")      # env types are yours too
    if flags("--cache-ram", "-cram") or arg_after(cmd, "--cache-ram") is None: locked.add("cache")      # no --cache-ram in the command: this llama-server may not have the option
    if ev.get("GGML_CPU_GPU_SPLIT") or flags("-ot", "--override-tensor", "-ngl", "--n-gpu-layers", "--gpu-layers", "--n-cpu-moe") or a.n_cpu_moe is not None or a.hybrid:
        locked.add("weights")
    # AMD / Intel Vulkan drivers charge GPU allocations to commit (measured: PC 2026-11-09). NVIDIA through the CUDA backend is not known to; an NVIDIA card on the Vulkan
    # build (the kit's llama-server) is not known either way, so it counts like AMD (errs high) unless the CUDA backend sits next to llama-server (LAUNCHER-991 review).
    gpu_counts = not (machine.nvidia_reports() and cuda_backend(cmd[0]))
    d = cgd.decide(f, L, free, limit, locked=locked, allow_q8=not a.exact and not a.stock and ax.default_on("kv-fit"), windows=gpu_counts)      # LAUNCHER-1354: the 8-bit step follows the kv-fit row (last step, D3)
    if d["ok"] and not d["steps"]:
        return cmd, ncmoe, ub, kv_q8, None
    if machine.nvidia_reports():
        # LAUNCHER-991 review: whether an NVIDIA card's memory is charged to Windows commit is NOT measured (CUDA or Vulkan): nothing here may refuse a start, or change the layout, on
        # that guess. It says so, with the estimate, and starts as planned; the run-time guard stops llama-server before Windows runs out of commit.
        say(nvidia_commit_warning(cgd.parts_words(d['est']), free, limit, gpu_counts), err=True)
        return cmd, ncmoe, ub, kv_q8, None
    if not d["ok"]:
        txt = cgd.refusal_text(d, free, limit, (machine.win_memory() or (None, None))[0] or machine.mem_total())
        if "weights" in locked:
            txt += " (-ot / -ngl / --n-cpu-moe given by you are not changed)"
        return cmd, ncmoe, ub, kv_q8, txt
    new_cmd, n_moe, new_ub, new_q8, ffn = cgd.apply_layout_to_cmd(cmd, L, d["layout"], f)
    say(cgd.apply_plan_text(d["steps"]) + f" (estimate: {cgd.parts_words(d['est'])}; {free / 1e9:.1f} GB free of {limit / 1e9:.1f} GB; --no-commit-check keeps the first plan)", err=True)
    if ffn or (not f["dense"] and n_moe and n_moe > (L.get("n_cpu_moe") or 0)):
        EXPECT_CPU_WORK[0] = True
    return new_cmd, (str(n_moe) if (n_moe is not None and not f["dense"]) else ncmoe), (str(new_ub) if new_ub != L["ub"] else ub), new_q8, None


def _launch_plan(a, extra, argv, machine):
    _SAID_ONCE.clear()                # LAUNCHER-1158: each plan (a control page plan, a nested quiet one) tells its own fallbacks once
    extra = split_equals_flags(extra)          # review finding 1/2: callers that did not come through parse_server (tests, on-demand, plan files)
    win = machine.windows
    dry = a.dry_run or a.plan_json         # a plan that only describes (or prints) what would run: no files written, llama-server need not exist
    if not a.model:
        from moe_cache_pick import picked       # bin/moe_cache_pick.py
        p = picked()
        if not p:
            from moe_cache_pick import pick_missing
            raise SystemExit("usage: moe-cache-server MODEL.gguf [options]  (no model given: " +
                             (pick_missing() or "none picked: `moe_cache.py pick` recommends one for this machine") + ")")
        a.model = p[0]
        a.ctx_from_pick = not a.ctx          # LAUNCHER-1165: a context the picker filled is not the user's own --ctx (the shorter-context hint still shows)
        a.ctx = a.ctx or p[1]
        a.agent = a.agent or p[2]
        say(f"moe-cache: no model given: using the picked one, {a.model} (context {a.ctx}" + (", agent mode" if a.agent else "") + "; moe_cache.py pick)")
    if a.max_ram:
        _TL.max_ram = a.max_ram          # the launcher's planning reads it (this thread, this plan); llama-server gets it through the plan's env
    if not win and any(x == "--api-key" or x.startswith("--api-key=") for x in argv):
        # llama-server gets it through the environment, but this launcher's own command line stays readable (/proc) for the server's lifetime
        say("moe-cache: note: a key on the command line is visible to other users of this machine (ps); LLAMA_API_KEY or the stored key "
            "(moe_cache.py key) keep it private", err=True)
    if not win:
        os.umask(0o077)       # the usage profile is private to this user
    ram_flag_check(a, machine)       # LAUNCHER-1382: only the user's own --ram is there at this point
    if a.leave_room:
        if a.ram:
            say(f"moe-cache: --leave-room: --ram {a.ram} GB as given")
        elif (lr := leave_room_ram_gb(machine)):
            a.ram = lr
            say(f"moe-cache: --leave-room: the server may use {lr} GB of RAM (the rest stays for your own programs) and runs at a lower priority: smoother PC, slower model "
                "(the GPU memory and CPU cores it leaves free are reported below when they were applied)")
    if not getattr(a, "no_share_ram", False):
        share_ram_start(a, machine)      # MULTIMODEL-003: on by default (silent when no other llama-server runs); --no-share-ram turns it off
    last_c = str(arg_after(extra, "-c", "--ctx-size") or "").strip()      # llama-server takes the LAST -c (fourth critic F1: -c 0 -c 8192 is 8192)
    user_flags, extra = adopt_user_flags(extra)
    _fp = flag_positions(extra)
    if any(x == "-nopo" and i in _fp for i, x in enumerate(extra)):        # LAUNCHER-1464 second critic, finding 2: llama.cpp has no -nopo and would refuse to start
        extra = ["--no-op-offload" if x == "-nopo" and i in _fp else x for i, x in enumerate(extra)]
        say("moe-cache: -nopo is not a llama.cpp flag (llama-server would refuse to start): passed as --no-op-offload")
    def _drop_c(xs):        # every "-c NUMBER" / "--ctx-size NUMBER" pair; a -c with no value or a non-number (-c foo) stays, so llama-server still reports it
        num = lambda i: i < len(xs) and re.fullmatch(r"[+-]?[0-9]+", xs[i]) is not None            # (fifth critic F4, sixth critic F3)
        fp = flag_positions(xs)                # a -c that is another flag's value (--alias -c 8192) is kept (LAUNCHER-1464 follow-up)
        pair = {j for i, x in enumerate(xs) if x in ("-c", "--ctx-size") and i in fp and num(i + 1) for j in (i, i + 1)}
        return [x for i, x in enumerate(xs) if i not in pair]
    if re.fullmatch(r"[0-9]+", last_c) and int(last_c) > 0:      # the same test adopt_user_flags uses (fifth critic F3: ASCII digits only)
        # adopted: an earlier -c of yours that adopt_user_flags left (-c 0) would follow the launcher's own -c in the command and win there (fourth critic F1)
        extra = _drop_c(extra)
    if re.fullmatch(r"[+-]?0+", last_c):       # 0, 00, +0, -0: llama.cpp's stoi reads all of them as 0 (fifth critic F2)
        # LAUNCHER-1464 third critic, finding 4: llama-server runs -c 0 at the model's own training context, so the plan must use that length too
        user_flags.pop("ctx", None)            # an earlier -c N of yours loses to the later -c 0, as in llama-server (both branches: fifth critic F1)
        own = model_train_ctx(a.model)
        if own:
            extra = _drop_c(extra)
            a.ctx, a.ctx_from_pick = own, False    # set here, so the generic "context N from the flags after '--'" line is not said too (fourth critic F2)
            say(f"moe-cache: -c {last_c} = the model's own context: {own} tokens (read from the GGUF header); the plan and the command use that number")
        else:
            say(f"moe-cache: WARNING: -c {last_c} asks for the model's own context, which could not be read from the GGUF header (or is 0): the memory plan uses "
                f"{a.ctx or (65536 if a.agent else 8192)} tokens while llama-server runs the model's own length; pass --ctx N instead", err=True)
    _ub = a.ub if str(a.ub).isdigit() else arg_after(extra, "-ub", "--ubatch-size")
    a.plan_ub = int(_ub) if _ub and str(_ub).isdigit() else None          # LAUNCHER-1131 F1: the user's own -ub (None: the dense plan runs at llama.cpp's default 512)
    global _ENV_OT_FOLDED
    _ENV_OT_FOLDED = False
    env_ot = os.environ.get("LLAMA_ARG_OVERRIDE_TENSOR") or ""      # LAUNCHER-1692 (rule 8): the RAW value, as llama-server parses it (a whitespace-only value is not "unset": llama-server stops on it, and so does the same text as a flag)
    if env_ot and not a.exact:
        # llama-server (common/arg.cpp, b13565) handles every variable BEFORE the command line and -ot APPENDS: with the variable AND an -ot after -- both lists are used, the variable's rules first (the first matching rule wins).
        # So the variable's rules go first in extra, the plan counts both in that order, and child_environ() leaves the variable out of what the server and the probes inherit, so llama-server sees each rule once, exactly as planned.
        had_flag = any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra)
        _ENV_OT_FOLDED = True       # child_environ() leaves the variable out of every environment a server or probe of this launcher gets
        extra = ["-ot", env_ot] + list(extra)
        say("moe-cache: LLAMA_ARG_OVERRIDE_TENSOR is set" + (" and -ot is given after --: llama-server uses both lists, the variable's rules first (the first matching rule wins); the plan counts both in that order"
                                                              if had_flag else ": taken as your -ot rule (planned, counted and named in the start line, as if it were given after --)"))
    user_extra = list(extra)             # LAUNCHER-994: what the user gave after `--` (the stages below add their own flags to extra); the auto-tune leaves those settings alone
    if "port" in user_flags and user_flags["port"] != a.port:
        say(f"moe-cache: port {user_flags['port']} from the flags after '--' (the health checks, warm sessions and agent snippets use it)")
        a.port = user_flags["port"]
    if "ctx" in user_flags and user_flags["ctx"] != a.ctx:
        say(f"moe-cache: context {user_flags['ctx']} from the flags after '--' (the GPU plan uses it)")
        a.ctx = user_flags["ctx"]
        a.ctx_from_pick = False
    if "ncmoe" in user_flags and a.n_cpu_moe is None:
        a.n_cpu_moe = user_flags["ncmoe"]
    ls, model, port = a.llama_server, a.model, a.port
    ctx_defaulted = not a.ctx and arg_after(user_extra, "-c", "--ctx-size") is None      # LAUNCHER-1464: said at start (server_default_lines); a -c 0 of yours is not a default
    ctx = a.ctx or (65536 if a.agent else 8192)     # agents send 5-20k-token preambles (tools, instructions); Hermes needs at least 64000
    gcache = a.gpu_cache or "off"
    if a.hybrid and gcache != "off":
        say("moe-cache: --hybrid replaces --gpu-cache: the GPU memory goes to the hybrid bank"); gcache = "off"
    if not os.path.isfile(model):
        raise SystemExit(f"usage: moe-cache-server MODEL.gguf [options]  (model file not found: '{model}')")
    ls = model_compat_stage(a, ls, model, argv)
    approx_stage(a, model)
    if a.stock and (a.fast or a.hybrid or a.always_plugin):
        raise SystemExit("--stock runs without the plugin: it cannot go with --fast, --hybrid or --always-plugin")
    try:
        a.mem_cap_now = None if a.ram else machine.mem_cap()      # ENGINE-1644: THIS machine's stable figure, for every fits-in-RAM test of this plan (a test's machine gives its own)
    except Exception:
        a.mem_cap_now = None
    stock, size, avail = decide(model, a.ram, plugin_wanted=bool(a.fast or a.hybrid or a.always_plugin), stock_wanted=a.stock, machine=machine)
    mm_file, mm_bytes, dense = None, 0, False
    mm_file, mm_bytes, dense, stock, size = vision_dense_start(a, extra, model, stock, size, avail)
    # LAUNCHER-1382: --always-plugin only forces the engine; whether the model fits in RAM still decides the long-prompt default (it was switched on for a fitting model)
    a.model_fits_ram = bool(size and avail and fits_ram_stable(model, size, avail, a.ram, cap=a.mem_cap_now))           # Opus critic #4 H2: decide()'s own size test (partial_offload stays False when --fast / --approx force the plugin); ENGINE-1644: with its margin
    a.forced_plugin_fits = bool((a.always_plugin or a.fast or a.hybrid) and a.model_fits_ram)
    vram_user, listing, gpu = gpu_stage(a, ls, win, machine, extra)         # the GPU facts first: the engine below is chosen with the memory the plan will have (follow-up 5)
    a.vram_user = vram_user           # a.vram may now be the launcher's own reading (Windows --list-devices, --multi-gpu): only this one is the user's
    a.plan_gpu_ident = f"listdev:{gpu[1]}:{int(gpu[3])}" if gpu and len(gpu) > 3 and gpu[3] else ""        # Windows AMD / Intel: no nvidia-smi, no sysfs
    if a.plan_gpu_ident:
        try:
            a.plan_gpu_ident += ";driver " + (machine.win_driver_version(gpu[1]) or "?")         # a new driver changes the buffer sizes: measured anew (follow-up 6)
        except Exception as e:
            say(f"moe-cache: could not read the GPU driver version ({type(e).__name__}: {e}): the plan keeps no driver tag", err=True)      # the version was lost silently
    if stock and not dense and not a.stock:
        why = plugin_for_partial_offload(a, ls, model, ctx, machine, gpu, mm_bytes, extra)
        if why and loop_keeps_stock(a, extra, model, ls, listing, machine, ctx):
            why = None                    # INKLING-1250: only where the plugin would have run; _loop_switch_plan keeps it only inside the measured case
        if why:
            say(why); stock = False
            a.partial_offload = True          # LAUNCHER-1236: the model fits in RAM; the long-prompt default (measured only on a model bigger than RAM) stays off here
    a.api_stock = None
    if not stock and api_mismatch_stage(a, ls, machine, argv):
        stock = True                  # LAUNCHER-1224: the plugin cannot load into this llama-server: plan the stock path, not a plugin-shaped plan that plain llama.cpp would run
    if a.llama_server != ls:          # LAUNCHER-1224 follow-up: switched to an installed server that a plugin build fits
        ls = a.llama_server
        if win or not vram_user:                       # critic of 59abd70: on Windows the device listing, the picked GPU (and --device below) come from llama-server itself: read them from the new one (LAUNCHER-1519: Linux too when the figure came from the list)
            a.vram = vram_user
            vram_user, listing, gpu = gpu_stage(a, ls, win, machine, extra)
            a.plan_gpu_ident = f"listdev:{gpu[1]}:{int(gpu[3])}" if gpu and len(gpu) > 3 and gpu[3] else ""
            if a.plan_gpu_ident:
                try:
                    a.plan_gpu_ident += ";driver " + (machine.win_driver_version(gpu[1]) or "?")
                except Exception:
                    pass
    lib = plugin_lib_stage(ls, dry, stock, win, machine)
    block_cap_lib_stage(a, lib, stock, machine, ctx, extra)
    try:
        ag = auto_gpu_device(extra, listing if listing is not None else machine.list_devices(ls), a.cpu_only, a.multi_gpu)
    except Exception:
        ag = None
    try:
        _ig_note = user_device_igpu_note(extra, listing if listing is not None else machine.list_devices(ls))
    except Exception:
        _ig_note = None
    if _ig_note:
        say(_ig_note, err=True)               # LAUNCHER-1679: a --device that names the integrated GPU next to a discrete card is said, not silent
    a.vk_visible = None
    a.ho_gpu, a.ho_ag, a.ho_pin = gpu, ag, None          # CACHE-1421 hand-over default: the facts handover_scope_why reads (phase A below probes the raw device order, nothing is set yet)
    _vk_devs = re.findall(VK_DEV_RE, (listing if listing is not None else machine.list_devices(ls)) or "", re.M)
    a.ho_n_vulkan = len(_vk_devs)
    if not gpu:          # DEFAULTS-1613: no GPU tuple from the memory stage (Linux: the figure came from nvidia-smi or your --vram): the card is the launcher's pick, else the one Vulkan device
        _pick = [d for d in _vk_devs if ag and d[0] == str(ag[0])] or (_vk_devs if len(_vk_devs) == 1 and not ag else [])
        if _pick:
            a.ho_gpu = (_pick[0][0], _pick[0][1].strip(), int(_pick[0][3]), int(_pick[0][2]))
    if ag:
        gpu_line = (f"moe-cache: GPUs: {', '.join(ag[2])}; using {ag[0]} ({ag[1]}): the integrated GPU is left out (it shares system RAM and is far slower); "
                    "--device after -- chooses otherwise")
        pin = vk_visible_pin(ag, listing if listing is not None else machine.list_devices(ls), ls, machine, exact=getattr(a, "exact", False))
        user_vk = (os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip()
        if pin and pin[0]:
            a.vk_visible = pin[0]                 # LAUNCHER-1501: memory_env_stage passes it to llama-server
            extra += ["--device", pin[1]]
            say(gpu_line)
            say(f"moe-cache: the hand-over is on (GGML_SCHED_HANDOVER={(os.environ.get('GGML_SCHED_HANDOVER') or '').strip()}): llama.cpp sees only {ag[1]} (GGML_VK_VISIBLE_DEVICES={pin[0]}, Vulkan's raw device order), "
                + (f"so it is {pin[1]} there; " if pin[1] != ag[0] else "")
                + "with the integrated GPU also visible the hand-over stayed off on our test PC (n1213ho7, RX 9070 XT + iGPU). "
                  "Your own GGML_VK_VISIBLE_DEVICES or --device wins")
        else:
            extra += ["--device", ag[0]]
            say(gpu_line)
            if pin:
                say(f"moe-cache: the hand-over is on, but the integrated GPU stays visible to llama.cpp: {pin[2]}; the hand-over may then stay off "
                    "(it did on our test PC, n1213ho7). Set GGML_VK_VISIBLE_DEVICES to the card's Vulkan index yourself to hide it", err=True)
    else:
        user_vk = (os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip()
    _ho_asked, _ho_off = handover_switch()
    if ag and not getattr(a, "exact", False) and not _ho_off and (_ho_asked or (HANDOVER_DEFAULT_ON and not handover_kit_why(ls) and not handover_vendor_why(a, machine))) and not user_vk and not os.environ.get("GGML_SCHED_HANDOVER", "").strip():      # DEFAULTS-1613: the default probes only a kit that has the hand-over
        try:
            a.ho_pin = vk_visible_pin(ag, listing if listing is not None else machine.list_devices(ls), ls, machine, exact=False, force=True)         # phase A: the raw index of the picked card, a probe only
        except Exception as e:
            a.ho_pin = (None, None, f"the device probe failed ({type(e).__name__}: {e})")
    if user_vk and _handover_on(os.environ.get("GGML_SCHED_HANDOVER")):      # low A (critic round 2); the same atoi rule as the pin (Opus critic of 8d355ee9: "2" kept the note out): said only where the launcher would otherwise set it
        say(f"moe-cache: your GGML_VK_VISIBLE_DEVICES={user_vk} is kept; the device names above follow its numbering")
    ncmoe_user = a.n_cpu_moe
    mg = multi_gpu_start(a, extra, machine, ls, listing, vram_user, win) if a.multi_gpu else None       # PROTOTYPE (--multi-gpu); None = off
    ncmoe = a.n_cpu_moe
    ncmoe, planner_info, planner_error = plan_placement(a, model, ctx, ncmoe, machine)
    # API key (DECISION_LLAMA_SERVER_KEY, option C): a key given on our command line or after `--` goes to llama-server through the environment
    # (LLAMA_API_KEY), not its argument list; agent mode and --project always get the stable per-user key. Plain chat servers get none, but a CORS
    # allow-list so a normal web page cannot read their answers.
    lan_addr = lan_stage(a, extra)
    api_key, key_env = api_key_stage(a, extra, lan_addr)
    extra += amd_windows_checkpoint_args(gpu, model, extra, agent=a.agent)
    deep_ckpt_stage(a, extra, model, ctx, ls, machine, size, avail)      # SERVER-1743: before agent_stage, which keeps a -ctxcp already there
    alias, slotdir = agent_stage(a, extra, model)
    # LAUNCHER-1244 (R19): --exact turns the chat-template fix and the model-card sampling defaults off too (your own flags after -- still win)
    # LAUNCHER-1464 (trap 2): --stock is the comparison arm, so it skips them too
    extra += template_own_note(a, extra, model) if (a.exact or a.stock) else template_stage(a, extra, model, dry)
    ngram_over_mtp(a, extra, ls=ls, model=model, dense=dense, ctx=ctx, machine=machine)          # DEFAULTS-1703 (main 12-25, rule 8): your --ngram wins over the MTP default; with your --mtp too it is refused
    _mtp = mtp_args(a.mtp, a.agent, ls, model, extra, exact=a.exact, dense=dense, tier=getattr(a, "approx_spec", False), stock=bool(getattr(a, "stock", False)))
    extra += _mtp
    mtp_added = bool(getattr(_mtp, "added", False))          # this plan's own answer: carried on the plan
    extra += ngram_args(a, ls, model, extra, ctx, machine, exact=a.exact)          # DECODE-1612: before the placement and fit stages below, so they plan with its buffers
    extra += sampling_args(a.no_sampling_defaults or a.exact or a.stock, a.agent, model, extra)
    host = bind_host(extra)
    if not (host == "" or __import__("moe_cache_lan").is_loopback_host(host)) and not api_key:
        say(f"WARNING: llama-server will listen on '{host}' without --api-key: anyone who can reach this machine can use the model and the web UI. "
            "Add --api-key KEY after the -- or bind to 127.0.0.1.", err=True)
    pname = a.profile or ""
    if pname and not NAME_RE.fullmatch(pname):
        raise SystemExit("--profile NAME may only contain letters, digits, _ and -")
    if a.project:
        if not NAME_RE.fullmatch(a.project):
            raise SystemExit("--project NAME may only contain letters, digits, _ and -")
        pname = pname or a.project
        slotdir = os.path.join(CACHE_DIR, "slots", a.project); os.makedirs(slotdir, exist_ok=True)
        extra += ["--slot-save-path", slotdir]
    profile = profile_stage(a, model, pname, dry)
    load, method, gcache, env, cap = memory_env_stage(a, ls, lib, model, profile, stock, gcache, machine)
    a.scale_guard = scale_guard_needed(model, lib, method == "none (stock)", extra, a)      # ENGINE-1652: decided once, before the stages that plan or describe the block
    a.exec_guard = exec_guard_needed(model, lib, method == "none (stock)", extra, a)        # E1: the executor apart (E4 --fast, E5 the looped note read it)
    a.exec_scaled_aside = (method != "none (stock)" and not a.exec_guard and lib_has_scale_pack(lib) and exec_user_on()
                           and not lib_exec_scales_applied(lib)      # F1 (critic e6b7fc42): a 2.1 build's executor runs the scaled layers itself
                           and scale_state(model, extra, a) == "scaled")      # L2: a fixed (packed2) plugin's executor leaves the scaled layers to llama.cpp (W3: not when your MOE_CACHE_EXEC turns it off)
    dev_listing = listing if listing is not None else machine.list_devices(ls)        # the server's own device list (Linux gives None up to here)
    a.cuda_listing = cuda_only_listing(dev_listing)
    refusal = hybrid_cuda_refusal(a.hybrid, dev_listing, ls_build_cached(ls) if a.hybrid and ls else None)       # CACHE-1199
    if refusal:
        raise SystemExit(refusal)
    a.vk_devices = vk_devices_listed(dev_listing)          # PATCH-1674 G4: True / False from the server's own list, None when no list was read
    a.vulkan_listing = vulkan_listing(dev_listing)          # LAUNCHER-1303 critic: a looped model's bias is counted only on Vulkan (loop_bias_dense)
    a.fa_off = flash_attn_off(extra)                         # DEFAULTS-1613: the compact-bias default (loop_compact_ub) needs flash attention: the compact bias exists only inside it
    gcache = default_gpu_cache_stage(a, extra, ls, machine, dev_listing, dense, method == "none (stock)", gcache, ncmoe_user)
    # --fast also stores the KV cache as q8_0 (idea I6: KL 0.0045 on its own, RESULTS 53): half the KV memory, which at agent-sized contexts is the
    # VRAM a bigger micro-batch needs. Your own -ctk / -ctv after the -- win.
    # LAUNCHER-1354 (owner 2026-12-03): the KV cache is f16 at every context; the 128k+ q8_0 default of 2026-10-30 is gone (quality gate at 4k only; users report lower quality on Flash-Next). q8_0 comes
    # only from --fast / --fast=kv / --approx safe, or when f16 cannot fit the GPU at all (kv_stage for a dense model, kv_fit_stage after the tuner for a MoE model). Not with --stock and not without a GPU
    # (q8_0 KV aborted on the CPU-only build in CI). --exact (or your own -ctk/-ctv after --) keeps llama.cpp's f16 KV.
    _mtp = mtp_dense_stage(a, extra, ctx, ls, machine, _mtp, dense)        # LAUNCHER-1641: a dense model's MTP default per machine, before the KV ladder sizes the plan
    kv_q8 = kv_stage(a, extra, ctx, ls, listing, machine, stock, dense)
    fast_env_stage(a, env, stock, model, machine)
    pinargs = cpu_pin_stage(a, env, extra, stock, win, machine, dense, model)
    # micro-batch size and GPU cache size: one shared tuner (planner/gguf_plan.py: tune), so the launcher and the benchmark tool decide the same way
    # (a micro-batch the user chose, with --ub N or llama-server's own -ub, goes into the same decision: the layers must still leave the long-prompt
    # block its room; before, a chosen -ub skipped the tuner and long prompts ran on the CPU, Flash-Next at 34k tokens 121-141 tok/s, RESULTS 61)
    prompt_offload_stage(a, env, stock, gcache)
    a.plan_plugin = method != "none (stock)" and not a.prompt_offload       # the plugin's long-prompt GPU block is planned for only when the plugin runs it (LAUNCHER-1177; PROMPT-1362: not in the hybrid)
    tuned, desk_kw, ub_asked = tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes)
    tuned, desk_kw, ub_asked, _mtp = mtp_fit_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked, _mtp)
    mtp_added = bool(getattr(_mtp, "added", False))
    a.mtp_launcher_args = list(_mtp) if mtp_added else []          # DEFAULTS-1613: what a restart without MTP takes out (start check, load out of memory)
    kv_q8, tuned, desk_kw, ub_asked = kv_fit_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked, dense)
    kv_q8, tuned, desk_kw, ub_asked = long_prompt_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked)
    draft_memory_line(tuned)
    ub, ncmoe, no_vram = layers_stage(a, extra, model, ctx, ncmoe, ncmoe_user, gcache, kv_q8, tuned, desk_kw, machine, ls, mm_bytes)
    # LAUNCHER-1285 (loop-speed-2): the looped-model stage runs on the ncmoe the GPU-cache stage resolved (a cache too small to keep becomes the planner's static N, a normal spilled
    # placement that gets the use-count order; a real cache plan, 999, stays untouched). That order changes the CUDA auto-cache fallback command (-ub 2048 + op-offload -> -ub 128 +
    # --no-op-offload; critic, unmeasured), so it is opt-in with MOE_CACHE_LOOP_FIT=1; without it the old order stands (stage first, owner rule: defaults stay as today).
    if loop_fit_on():
        ncmoe = gpu_cache_stage(a, extra, env, ls, model, listing, gcache, ncmoe, tuned, stock, profile, machine, ctx)
        ub, ncmoe = inkling_loop_stage(a, extra, model, ub, ncmoe, ncmoe_user, stock, ctx=ctx, tuned=tuned, ls=ls, dense=dense)
    else:
        ub, ncmoe = inkling_loop_stage(a, extra, model, ub, ncmoe, ncmoe_user, stock, ctx=ctx, tuned=tuned, ls=ls, dense=dense)
        ncmoe = gpu_cache_stage(a, extra, env, ls, model, listing, gcache, ncmoe, tuned, stock, profile, machine, ctx)
    # short prompts: in the approximate modes, batches under 64 tokens stay on the CPU (the exact default keeps llama.cpp's own threshold, 32)
    # DELIBERATE (owner decision 2026-11-08): the long-prompt default (and the 128k+ default) used to set a.fast = "kv", so this 64-token threshold applies to every default launch of a big
    # model at 32k+ context, not only to --fast users. LAUNCHER-1354: a.fast is no longer set by those defaults (the KV cache stays f16), so a.min_tokens_64 (kv_stage) keeps the threshold exactly
    # where it was; tests/kv_f16_test.py pins it. It is part of what the +77 % prompt speed (claim v038-longprompt-default) measured; do not drop it without a new measurement.
    if (a.hybrid or a.fast or getattr(a, "min_tokens_64", False)) and not os.environ.get("MOE_CACHE_GPU_MIN_TOKENS"):
        env.append(("MOE_CACHE_GPU_MIN_TOKENS", "64"))
    env = plugin_no_op_offload_stage(a, env, user_extra, stock, extra)
    env = scale_block_guard_stage(env, model, stock, a=a, lib=lib, ncmoe=ncmoe, extra=extra)
    env = block_cap_stage(env, tuned, stock or getattr(a, "scale_guard", False), ncmoe_user, ncmoe, a.exact, extra, user_extra)      # ENGINE-1652 S4: no block room to cap when the block is off
    env = floor_block_off_stage(a, env, tuned, stock or getattr(a, "scale_guard", False), ncmoe, extra, user_extra)                     # the guard has the block off already: not the floor's doing
    # llama-server keeps finished prompts in host RAM (--cache-ram, 8 GiB by default), which competes with the expert cache: capped at 2 GiB here
    # (the plugin keeps the same amount free). Pass --cache-ram yourself to change it.
    # LAUNCHER-1473: the size of a conversation's saved state (KV type as planned so far): the start says how long a conversation the cache holds
    cram = prompt_cache_stage(a, extra, env, ls, machine, win, dry, state_parts=conv_state_parts(model, ctx, kv_plan_type(extra, kv_q8)), ctx=ctx,
                              ckpt=ckpt_reserve_mib(model, ctx, kv_plan_type(extra, kv_q8), extra), stock=stock)
    env, method = stock_env_stage(a, env, stock, ncmoe, size, avail, method, dense=dense)
    if not env_has(env, "ZES_ENABLE_SYSMAN"):
        env += sycl_sysman_env(ls, listing)
    extra = leave_room_stage(a, env, extra, pinargs, machine)
    ncmoe, extra = multi_gpu_stage(a, env, extra, mg, model, ctx, kv_q8, ub, gcache, ncmoe, ncmoe_user, tuned, stock, machine, win)
    if getattr(a, "ub_over_line", None) and (not getattr(a, "mg_placed", False) or getattr(a, "mg_ub_over", False)):      # Codex d061ace4 B2: a split that is over-full too says it
        # the final plan's over-full warning: after the kv-fit retune (a q8_0 plan that fits cleared it; Codex aa551d2b note 3) and after the multi-GPU placement
        # (a split across the cards is judged by its own fit check, not by one card's estimate; Codex 3a3f83f4 note 1)
        say(a.ub_over_line, err=True)
    cmd, extra = command_stage(a, ls, model, ctx, port, ncmoe, extra, pinargs, vram_user, dense, method, profile, machine, kv_q8, mm_bytes, user_extra)
    vk_pipeline_cache_stage(a, ls, env, cmd, machine, dry)          # PATCH-1648: the kit's Vulkan pipeline cache (patch 0110) on by default; after the CPU-only choice
    if dry:                      # LAUNCHER-1744 (rule 6): a real start says both lines at ready, with what it found then (pinned sizes, /slots)
        try:
            planner_path()
            import vram_watch as _vw, stall_watch as _sw
            say("moe-cache: " + _vw.plan_line(WINDOWS, _vw.enabled(WATCH_OFF)) + "; " + _sw.plan_line(_sw.enabled(WATCH_OFF)))
        except Exception:
            pass
    cmd = cpu_gpu_split_stage(a, env, cmd, ls, dense)
    cmd, ub = dense_spill_stage(a, cmd, ub, list(argv) + user_extra, ctx, ls, machine, dense)
    cmd = handover_stage(a, cmd, env, ctx, ls, machine, list(argv) + user_extra)          # CACHE-1421 hand-over default (opt-in until the PC bar): GGML_SCHED_HANDOVER + the pin, before the auto-tune sees the command
    cmd, warm_line = drafting_warmup(cmd, list(argv) + user_extra)          # DECODE-1520: drafting skips llama-server's load-time probe graph
    if warm_line:
        say(warm_line)
    for line in server_default_lines(a, cmd, ctx_defaulted, list(argv) + user_extra) + llama_arg_env_lines(cmd):      # LAUNCHER-1464 (traps 13, 14)
        say(line, err="WARNING" in line)
    a.plan_facts = never_facts(dev_listing, dense, ctx)      # LAUNCHER-1225: the scope the never-list rows are checked in (auto-tune candidates, the user's own settings)
    # LAUNCHER-994: the measured pick (stored per model + machine + context) edits the finished command; the commit check below still has the last word on memory
    ncmoe0, ub0, kv_q80 = ncmoe, ub, kv_q8
    cmd, env_t, tune_info = autotune_stage(a, list(argv) + user_extra, cmd, env, key_env, model, ctx, ls, machine, "stock" if method == "none (stock)" else "plugin", (planner_info or {}).get("layers"),
                                          size=size, avail=avail, vram_user=vram_user,
                                          fits=lambda c_cmd, c_env: commit_fits(a, c_cmd, c_env, list(argv) + user_extra, model, ctx, arg_after(c_cmd, "--n-cpu-moe", "-ncmoe") or ncmoe, arg_after(c_cmd, "-ub", "--ubatch-size") or ub,
                                                                                 kv_quantized(c_cmd), gpu, machine, mm_bytes))
    env[:] = env_t                          # the same list object the plan keeps
    if tune_info and tune_info.get("changed"):
        ub = arg_after(cmd, "-ub", "--ubatch-size") or ub
        n_ = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
        ncmoe = n_ if n_ is not None else ncmoe
        kv_q8 = kv_quantized(cmd)        # q8_0, the dense ladder's K q8_0 / V q4_0 and q4_0/q4_0 all count (a plain == "q8_0" read q4_0 as f16 and let the commit check put q8_0 back)
    cmd, ncmoe = mtp_served_edge_stage(a, cmd, ncmoe, list(argv) + user_extra, machine, ls, model, ctx, "stock" if method == "none (stock)" else "plugin",
                                       (planner_info or {}).get("layers"))
    cmd_picked = list(cmd)
    for line in never_user_notes(cmd, env, a.plan_facts):
        say(line, err=True)
    cmd, ncmoe, ub, kv_q8, commit_refusal = commit_stage(a, cmd, env, list(argv) + user_extra, model, ctx, ncmoe, ub, kv_q8, gpu, machine, mm_bytes)
    if apply_cache_record(a, cmd, machine, ls, model, ctx, tuned) == 0:
        ncmoe, ub = arg_after(cmd, "--n-cpu-moe", "-ncmoe") or ncmoe, arg_after(cmd, "-ub", "--ubatch-size") or ub
    cmd = ngram_verify(a, cmd)          # DECODE-1612: an undo only (the decision was made before placement)
    cmd = handover_verify(a, cmd, env, ctx, ls, machine, list(argv) + user_extra)        # the finished command still inside the hand-over's scope, else it is undone with the pin
    tune_fallback = None
    if tune_info and tune_info.get("changed") and tune_info.get("before") and tune_info.get("state") in ("cached", "tuned"):
        # LAUNCHER-1041: the commit check may have changed the picked plan after all: the end state is said, not the pick alone
        diff = [f"{n} {arg_after(cmd_picked, *f)} -> {arg_after(cmd, *f)}" for n, f in (("-ub", ("-ub", "--ubatch-size")), ("--n-cpu-moe", ("--n-cpu-moe", "-ncmoe")), ("-np", ("-np", "--parallel")))
                if arg_after(cmd_picked, *f) != arg_after(cmd, *f)]
        if diff:
            line = f"moe-cache: auto-tune: the commit check changed the picked plan; the server starts with: {', '.join(diff)}"
            say(line)
            tune_info["lines"] = list(tune_info.get("lines", [])) + [line]
            tune_info["final_differs"] = diff
        before_cmd, before_env = tune_info["before"]
        tuned_env = {k for k, v in env_t if (k, v) not in before_env} | {k for k, v in before_env if (k, v) not in env_t}
        def tune_fallback():
            """LAUNCHER-1045: the plan as the planner made it (through the same commit check), for the one retry when the picked plan does not load -> (cmd, env list) or None."""
            c2, _n, _u, _k, refusal = commit_stage(a, list(before_cmd), list(before_env), list(argv) + user_extra, model, ctx, ncmoe0, ub0, kv_q80, gpu, machine, mm_bytes)
            if refusal:
                return None
            return c2, [(k, v) for k, v in env if k not in tuned_env] + [(k, v) for k, v in before_env if k in tuned_env]
    new_cram = arg_after(cmd, "--cache-ram")
    if new_cram is not None and cram is not None and re.fullmatch(r"[0-9]+", str(new_cram)) and str(new_cram) != str(cram):
        cram = new_cram                     # the stage shrank the prompt cache: the plan and the plugin's host reserve follow
        env[:] = [(k, str(host_reserve_mib(new_cram, a.agent, (getattr(a, "ckpt_reserve", None) or (0,))[0])) if k == "MOE_CACHE_HOST_RESERVE_MIB" else v) for k, v in env]
    if not dense:
        weights_ram_stage(a, model, ctx, cmd, machine, method == "none (stock)")      # LAUNCHER-1165: warns (never changes the plan) when the weights left in RAM will not fit beside the open apps
    if commit_refusal:
        say(commit_refusal, err=True)       # the plan still describes the launch (--dry-run, the control page); run_launch_plan refuses to start it
    say(f"moe-cache: web UI and API will be at http://127.0.0.1:{port}")
    # Windows has no cgroups: --ram became a job memory limit on llama-server when the plugin runs (WP3). Stock runs are not limited by it (their
    # model lives in the file cache, which job limits do not count), so it is left off there. A job limit caps committed memory, and Windows
    # commits Vulkan's GPU allocations too: with the file-view cache (the default since RESULTS 59) the experts use no commit, so the limit no
    # longer bounds the cache at all, only llama.cpp's own GPU memory (--ram 16 on the PC: "ggml_vulkan: Device memory allocation ... failed",
    # RESULTS 60). A Linux cgroup does not count GPU memory either. So the job limit is set only for the private-memory cache
    # (MOE_CACHE_WIN_VIEW=0); --ram still sizes the cache (MOE_CACHE_RAM_GIB).
    win_view = view_switch_on(os.environ.get("MOE_CACHE_WIN_VIEW"))
    win_limit = float(a.ram) * 1e9 if (win and a.ram and method != "none (stock)" and not win_view) else None
    if a.project and not dry and not getattr(a, "floor_twin", False):
        # after the long-prompt stage: the KV types in cmd are final. The floor's stock twin (a quiet plan made after ours, only to compare) never writes it: a floor that
        # keeps our first plan would otherwise leave the twin's KV types in server.id (--fast: q8_0 runs, f16 recorded; project_id_test, found with LAUNCHER-1728 fix 1)
        write_server_id(slotdir, model, ctx, cmd)
    plan = LaunchPlan()
    plan.mtp_added = mtp_added
    plan.a, plan.extra, plan.argv_in = a, extra, argv
    plan.model, plan.ls, plan.lib, plan.port, plan.ctx = model, ls, lib, port, ctx
    plan.stock, plan.size, plan.avail, plan.method = stock, size, avail, method
    if not plan.a.stock and size and avail:       # the final pick (after the sidecar sizing and the plugin checks), not the first one
        say(f"moe-cache: engine: {'stock llama-server' if stock else 'the plugin'}. Rule: stock when the model plus a {STOCK_HEADROOM / 1e9:.1f} GB headroom (our-PC rule, not measured: a fixed figure) "
            f"fits the memory the server may use: {size / 1e9:.1f} + {STOCK_HEADROOM / 1e9:.1f} GB against {avail / 1e9:.1f} GB (--stock / --always-plugin / --fast / --hybrid, a vision or MTP file and the plugin checks can change the pick)")
    plan.engine = "stock" if method == "none (stock)" else "plugin"
    plan.n_cpu_moe, plan.ncmoe_user, plan.ub, plan.kv_q8 = ncmoe, ncmoe_user, ub, kv_q8
    plan.ncmoe_floor = getattr(a, "floor_offset", None)          # LAUNCHER-1792: the floor set these layers (its measured offset), not you
    plan.cache_ram, plan.profile, plan.alias, plan.slotdir, plan.host = cram, profile, alias, slotdir, host
    plan.api_key, plan.cmd, plan.env, plan.key_env, plan.win_limit = api_key, cmd, env, key_env, win_limit
    plan.machine, plan.commit_refusal = machine, commit_refusal
    plan.mm_bytes = mm_bytes          # LAUNCHER-1324: the out-of-memory re-plans take the projector's share off the free figure too
    plan.tuned, plan.planner_info, plan.planner_error = tuned, planner_info, planner_error
    plan.autotune = tune_info
    plan.tune_fallback = tune_fallback
    plan.user_flags, plan.user_extra = user_flags, user_extra
    plan.commit_changed = {n: (arg_after(cmd_picked, *f), arg_after(cmd, *f)) for n, f in (("ub", ("-ub", "--ubatch-size")), ("n_cpu_moe", ("--n-cpu-moe", "-ncmoe")), ("kv_type", ("-ctk", "--cache-type-k")),
                                                                                         ("cache_ram_mib", ("--cache-ram",)), ("load_mode", ("--load-mode",)))
                           if arg_after(cmd_picked, *f) != arg_after(cmd, *f)}     # what the Windows commit check changed after the plan was made          # the plan file says which settings are yours (moe_cache_planfile.py)
    return plan


def run_launch_plan(plan):
    """--dry-run: print the plan's command; otherwise start llama-server with it and keep it running (warm-keeper, snippets, OOM retry)."""
    a, extra, machine = plan.a, plan.extra, plan.machine
    model, ls, port, ctx, host = plan.model, plan.ls, plan.port, plan.ctx, plan.host
    cmd, env, key_env, method, win_limit = plan.cmd, plan.env, plan.key_env, plan.method, plan.win_limit
    api_key, alias, slotdir, kv_q8, ncmoe_user = plan.api_key, plan.alias, plan.slotdir, plan.kv_q8, plan.ncmoe_user
    if plan.commit_refusal and not a.dry_run:
        raise SystemExit(plan.commit_refusal)
    if a.dry_run:
        if plan.job_limit_note():
            say(plan.job_limit_note())
        say(plan.command_line())
        if plan.commit_refusal:
            # LAUNCHER-1409: the plan is printed (it describes the launch), but a real start would refuse: say so and exit non-zero (chainkit's plan check reports it as a problem)
            say("moe-cache: --dry-run: a real start would REFUSE this plan (the reason is printed above); exit code 1", err=True)
            return 1
        return 0
    # audit 2026-10-29 L2: checked before any helper thread starts, as learn and check do: with another server on the port the restore thread
    # sent it our project state (with the stored key) and the plugin check called it ours (a missing llama-server is refused further up)
    if port_busy(port):
        raise SystemExit(f"moe-cache: port {port} is already in use (another llama-server, or on-demand: moe_cache.py on-demand --status); "
                         f"stop it or pick another with --port")
    say(loading_line(model, cached_disk_kind(model), drive_fs_class(model, remote=_win_remote(model))[0]))      # Windows: the kind is asked once per drive (PowerShell, about a second), then kept 30 days      # CACHE-181: the first load of a big model is silent for minutes
    preload_lazy()                # the HTTP openers (SSL context, CA certificates) and lazy modules, built here: never first inside the threads below (track 3 crash fix)
    pl = llama_patch_line(ls)     # the kit's patched llama.cpp says so (every patch built in and off); an official build prints nothing
    if pl:
        say(f"moe-cache: {pl}")
    if a.project and os.path.isfile(os.path.join(slotdir, a.project + ".bin")) and not project_id_ok(slotdir, a.project):
        say(f"moe-cache: not restoring the saved state of project {a.project}: it has no record of the model, context and cache types it was made with, "
            "or they differ from this server's (a state is only valid for the same model file); save it again with `moe_cache.py project save`", err=True)
    elif a.project and os.path.isfile(os.path.join(slotdir, a.project + ".bin")):
        def restore():
            for _ in range(900):
                if healthy(port, api_key):
                    start_check_wait()          # ENGINE-1617 N1
                    st, body = http(f"http://127.0.0.1:{port}/slots/0?action=restore", {"filename": a.project + ".bin"}, api_key, timeout=600)
                    if st == 200:
                        say(f"moe-cache: restored the saved prompt state of project {a.project}", err=True)
                    else:
                        say(f"moe-cache: could not restore project {a.project} (HTTP {st}): {body[:200]}", err=True)
                    return
                time.sleep(1)
        threading.Thread(target=restore, daemon=True).start()
    if a.agent and not a.no_warm and not a.project and slotdir:
        # a saved state is only valid for the same model file, context and KV settings: all of them go into the name
        ident = model_identity(model, ctx, *kv_given(cmd))          # the final command, and your LLAMA_ARG_CACHE_TYPE_K / _V: a state is never reused across KV types (DeepSeek c203654e note 4)
        tag = re.sub(r"[^A-Za-z0-9_-]", "_", f"{alias}-{ident}")      # file name + size + content fingerprint + ctx + KV types: files of another model never match
        if ident and not a.exact and slotdir and SLOT_DIR_OURS[0] == slotdir:
            prune_old_slot_saves(slotdir, tag.rstrip("-_"))      # LAUNCHER-1429 #13: only the folder the launcher chose itself; any --slot-save-path of yours (even one under the cache) is never pruned
        if ident: threading.Thread(target=warm_keeper, args=(port, api_key, slotdir, tag.rstrip("-_")), daemon=True).start()
    if a.agent:
        def snippets():
            for _ in range(1800):
                if healthy(port, api_key):
                    say(agent_snippets(port, alias, ctx, api_key, host, hide_key=True), err=True)
                    return
                time.sleep(1)
        threading.Thread(target=snippets, daemon=True).start()
    if a.open:
        def opener():
            for _ in range(600):
                if healthy(port, api_key):
                    import webbrowser
                    webbrowser.open(f"http://127.0.0.1:{port}")
                    return
                time.sleep(1)
        threading.Thread(target=opener, daemon=True).start()
    launcher_cache = LAUNCHER_CACHE[0]          # LAUNCHER-1200: the cache in this command is the launcher's own choice, not yours
    def _oom_replan():
        """llama-server could not allocate GPU memory at load: measure the free memory again, plan again with it (never fewer CPU expert layers than
        before + 1) and return the new command; None when nothing can be changed (the user fixed --n-cpu-moe, or there is no GPU figure)."""
        what_cache = cache_oom_decision(cmd, launcher_cache, a.exact, plan.engine)
        kv_r = kv_plan_type(extra, kv_q8)        # your own -ctk / -ctv sized as given, as the first plan does (DeepSeek 3a8fce84 follow-up, R22)
        if what_cache == "refuse":
            say("moe-cache: llama-server ran out of GPU memory while loading with a GPU expert cache that you asked for (--moe-cache-mib after --, --gpu-cache with --exact, or the plugin engine): "
                "no second try (it would keep the cache). Use a smaller cache, --gpu-cache off, or free some GPU memory", err=True)
            return None
        if what_cache == "fallback":
            # LAUNCHER-1200: the cache is the launcher's own choice: start once more with the static plan and no cache, and remember the size that failed
            try:
                planner_path()
                from gguf_plan import tune, gpu_total_free_bytes
                def free_now():
                    if WINDOWS:
                        g = pick_gpu_full(list_devices(ls, ttl=0))       # ttl=0: fresh numbers after a failed load (the memo must not answer with the plan-time free MiB)
                        return (g[3] * 2**20, g[2] * 2**20) if g and g[3] > 0 else None
                    return gpu_total_free_bytes()
                time.sleep(2)                          # the failed server's memory is given back a moment after it exits
                tf = free_now()
                def tune_free(tf_):
                    free_b, reserve = oom_replan_free(a, tf_, plan.mm_bytes)
                    t = tune(model, ctx, free=free_b, want_cache=False, kv_q8=kv_r, reserve_gb=reserve, plugin=False, mtp_head_loaded=getattr(a, "mtp_head_always", True), mtp=mtp_in_args(cmd), mtp_draft_ub=draft_ub_of(cmd, ls) if mtp_in_args(cmd) else None, mtp_draft_shared=mtp_in_args(cmd) and draft_compute_shared(ls, cmd), draft_model=user_draft_spec(a, cmd, model, ls), fit_params=plan_fit_params(ls),
                             free_source=retry_free_source(machine))
                    return t["n_cpu_moe"], t["ub"]
                def record_fail(mib, free_mib):
                    rid = cache_record_ident(a, machine, ls, model)
                    if not rid:
                        return False
                    return rid[0].save_cache_fail(CACHE_DIR, rid[1], rid[2], rid[3], int(arg_after(cmd, "-c", "--ctx-size") or ctx), kv_key(cmd), "stock", mib, free_mib)
                return cache_fallback_retry(cmd, tf, plan.tuned, tune_free, record_fail)
            except Exception as e:
                say(f"moe-cache: llama-server could not load with the GPU expert cache; the retry without it could not be planned ({e})", err=True)
            return None
        if ncmoe_user is None and ("--n-cpu-moe" not in cmd or is_dense_model(model)):       # LAUNCHER-850: a dense model (with --no-auto-fit its command keeps --n-cpu-moe, LAUNCHER-1324)
            raw = []
            free = dense_retry_free(a, machine, ls, plan.mm_bytes, raw)
            margin = a.gpu_margin if a.gpu_margin is not None else 0.25
            user_ot = any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra)
            kvq = kv_plan_type(extra, kv_q8)
            new, what = dense_oom_replan(cmd, model, ctx, kvq, free, margin, user_ot, free_source=(None if getattr(a, "vram_user", a.vram) else retry_free_source(machine)))
            REAL_ROOM.pop("dense_k", None)          # critic fb1ebf75 N1: this re-planned start runs another count (or -ub) than the plan said, so the dense record learns nothing from it
            if not new:
                say(f"moe-cache: llama-server ran out of GPU memory while loading ({what}): free some GPU memory (a game or browser may have taken it), or use a smaller --ctx / -ub / --gpu-margin", err=True)
                return None
            say("moe-cache: llama-server ran out of GPU memory while loading (another program took some after the plan" + (f", now {raw[0] / 2**30:.1f} GiB free" + (f", {free / 2**30:.1f} GiB of it for the model after the vision projector or MTP head file" if plan.mm_bytes else "") if raw and raw[0] else "") + f"): trying again once with {what} " + ("" if a.gpu_margin is not None else f" (it keeps a fixed {margin:.2f} GiB margin: a value from our test PC, not measured on this machine; --gpu-margin sets it)"))
            return new
        if ncmoe_user is not None or "--n-cpu-moe" not in cmd:
            say("moe-cache: llama-server ran out of GPU memory while loading: free some GPU memory, or give a larger --n-cpu-moe / smaller -ub / --gpu-margin"
                + (f" (the {ncmoe_user} CPU expert layers are the floor's measured offset for this model shape; --no-floor turns it off)" if getattr(a, "floor_offset", None) else ""), err=True)
            return None
        try:
            planner_path()
            from gguf_plan import tune, gpu_total_free_bytes, model_layout
            if WINDOWS:
                g = pick_gpu_full(list_devices(ls, ttl=0))       # ttl=0: fresh numbers after a failed load (the memo must not answer with the plan-time free MiB)
                tf = (g[3] * 2**20, g[2] * 2**20) if g and g[3] > 0 else None
            else:
                tf = gpu_total_free_bytes()
            if not tf:
                return None
            free_b, reserve = oom_replan_free(a, tf, plan.mm_bytes)
            # the tables, not the load records, after an out-of-memory load (a record may be what was too tight); the same engine, free-figure and MTP terms as the plan
            t = tune(model, ctx, free=free_b, want_cache=False, kv_q8=kv_r, reserve_gb=reserve, plugin=plan.engine == "plugin", mtp_head_loaded=getattr(a, "mtp_head_always", True), mtp=mtp_in_args(cmd), mtp_draft_ub=draft_ub_of(cmd, ls) if mtp_in_args(cmd) else None, mtp_draft_shared=mtp_in_args(cmd) and draft_compute_shared(ls, cmd), draft_model=user_draft_spec(a, cmd, model, ls), fit_params=plan_fit_params(ls),
                     free_source=retry_free_source(machine), cut_block=block_cut_on(a))
            lay = model_layout(model)
            old_n = int(cmd[cmd.index("--n-cpu-moe") + 1])
            new_n = min(lay["n_layers"] or 999, max(int(t["n_cpu_moe"]), old_n + 1)) if lay["n_layers"] else old_n + 1
            new = list(cmd)
            new[new.index("--n-cpu-moe") + 1] = str(new_n)
            new_ub = None
            if "-ub" in new and t["ub"] < int(new[new.index("-ub") + 1]):
                new_ub = str(t["ub"])
                new[new.index("-ub") + 1] = new_ub
                if "-b" in new:
                    new[new.index("-b") + 1] = str(max(int(new_ub), 2048))
            say(f"moe-cache: llama-server ran out of GPU memory while loading (now {tf[1] / 2**30:.1f} GiB free, another program took some after the plan): "
                f"trying again once with {new_n} layers of experts on the CPU (was {old_n})" + (f" and -ub {new_ub}" if new_ub else ""))
            return new
        except Exception as e:
            say(f"moe-cache: llama-server ran out of GPU memory while loading; could not plan again ({e})", err=True)
            return None
    def oom_retry():
        """_oom_replan(), and DEFAULTS-1613: when the launcher put MTP on (the default), the one restart also runs without it, said: the draft context is GPU memory the plan
        estimated (an out-of-memory load is a bug to guard against, not a reason for MTP off by default). The failed load is recorded as before, so the next start plans MTP
        again with more expert layers on the CPU (mtp_served_edge_stage). Your own --mtp or speculation flags are kept."""
        new = _oom_replan()
        mt = list(getattr(a, "mtp_launcher_args", None) or [])
        if new and mt and getattr(a, "mtp", None) is not True:
            n2 = mtp_strip(new, mt)
            if n2 != [str(x) for x in new]:
                say("moe-cache: MTP off for this restart (its draft context takes GPU memory; the next start plans MTP again with this failed load counted); --no-mtp keeps it off", err=True)
                return n2
        return new
    def kv_retry():
        """llama.cpp aborted at load (the scheduler's hash set is full) with the quantized K and V cache this launcher chose (--fast, the MoE no-fit step, or the dense KV ladder:
        q8_0/q8_0, K q8_0 / V q4_0, q4_0/q4_0): start once more with the f16 cache. Never for your own types (-ctk / -ctv after --, or LLAMA_ARG_CACHE_TYPE_K / _V:
        a.kv_user, saved by kv_stage before the launcher adds flags of its own), even when the auto-tune set kv_q8 from the command."""
        if not kv_q8 or getattr(a, "kv_user", False):          # your own types (flags or environment) are never dropped, even after the auto-tune set kv_q8 from the command
            return None
        new, was = kv_retry_cmd(cmd)
        if not was:
            return None
        if a.project and slotdir:
            write_server_id(slotdir, model, ctx, new)      # the retry runs with the f16 KV cache: server.id must say so
        # LAUNCHER-1222 (3): the 'fatal error' line just above comes from llama.cpp and reads like a crash of the whole start; say first that it is handled
        say(f"moe-cache: the 'fatal error' line above came from llama.cpp at load; most likely it refused the {was} KV cache for this model (a known llama.cpp limit, seen on Granite 1B "
            "with q8_0 at any context): starting again once with the f16 KV cache, nothing else changes; if that start fails too, the cause was something else (--exact starts with f16)", err=True)
        return new
    def tune_retry(rc, seen):
        """LAUNCHER-1045: llama-server stopped before it was ready with a plan the auto-tune picked (a stored pick is applied at every start, so a pick that fails once would fail
        at every start): mark the stored pick bad, start once with the plan as the planner made it. None when no pick was applied or the plan cannot be rebuilt."""
        nonlocal cmd, env
        t = plan.autotune
        if not (t and t.get("changed") and t.get("key_parts") and plan.tune_fallback):
            return None
        new = plan.tune_fallback()
        if not new:
            return None
        import moe_cache_autotune as at
        try:
            at.mark_bad(CACHE_DIR, t["key_parts"], f"llama-server stopped before it was ready (exit {rc}) with {t.get('picked')}")
        except OSError:
            pass
        say(f"moe-cache: auto-tune: llama-server did not come up with the picked plan {t.get('picked')} (exit {rc}): the pick is marked bad and the plan as it is starts once; "
            "--retune measures again", err=True)
        cmd, env = new
        return new[0], child_environ(env + key_env)
    try:
        _LOAD_RECORDER[0] = make_load_recorder(plan)          # every load is a measurement (planner map fix 1)
    except Exception:
        _LOAD_RECORDER[0] = None
    pkw = {}
    START_CHECK_DONE.set()
    try:
        pcfg = start_check_config(a, cmd, child_environ(env + key_env), model, port, api_key, extra, (a.ub if a.ub != "auto" else arg_after(extra, "-ub", "--ubatch-size")))
        if pcfg:
            START_CHECK_DONE.clear()           # N1: set again by probe_check when it has finished
            pkw = {"probe": pcfg["probe"], "probe_retry": pcfg["retry"]}
    except Exception as e:            # never block a start by the check's own setup
        say(f"moe-cache: start check not set up ({type(e).__name__}: {e}); the server starts without it", err=True)
    release_setup_job_windows()          # critic 644ebfd7 M1: setup is over, the launcher's own job stops killing on close (llama-server gets its own job)
    return run_child(cmd, child_environ(env + key_env), port=port, expect_plugin=method != "none (stock)", mem_limit=win_limit,
                     allow_sleep=a.allow_sleep, oom_retry=oom_retry, kv_retry=kv_retry, tune_retry=tune_retry, mtp_added=bool(getattr(plan, "mtp_added", False)), **pkw)


def _with_ub_2048(argv):
    """ENGINE-1617 H1: --ub 2048 goes BEFORE the first bare "--" (what follows it is llama-server's own extras, e.g. `-- --reasoning-budget 0`)."""
    argv = list(argv)
    i = argv.index("--") if "--" in argv else len(argv)
    return argv[:i] + ["--ub", "2048"] + argv[i:]


def start_check_known_bad(a, plan):
    """ENGINE-1617 N4: True when an earlier start with exactly this plan (long-prompt mode, -ub 4096) was found garbage and the safe -ub 2048 is the launcher's to choose. The caller
    plans the start again as --ub 2048 through the planner (placement, buffers and cache sized for 2048), not by swapping text in the 4096 plan."""
    import moe_cache_probe as pr
    if a.dry_run or a.plan_json:
        return False
    env = child_environ(plan.env + plan.key_env)
    if not pr.applies(plan.cmd, env, disabled=bool(getattr(a, "no_probe", False))):
        return False
    ub_asked = a.ub if a.ub != "auto" else arg_after(plan.extra, "-ub", "--ubatch-size")
    if not pr.retry_cmd(plan.cmd, str(ub_asked or "").isdigit(), bool(getattr(a, "long_prompt", False))):
        return False
    return pr.cache_get(CACHE_DIR, pr.cache_key(plan.model, plan.cmd, env)) == "bad"


def start_check_config(a, cmd, env, model, port, api_key, extra, ub_asked):
    """ENGINE-1617: what run_child needs for the start check: {"probe": {...}, "retry": fn, "cmd": new cmd or None}, or None when the check does not apply (--no-probe,
    MOE_CACHE_PROBE=0, an embedding or reranking server, a plan that only describes). The cache key covers the model file, server and plugin build and every
    setting that can change the numbers. A key already marked bad at -ub 4096 (an earlier start found garbage there) starts at -ub 2048 at once and says so."""
    import moe_cache_probe as pr
    if a.dry_run or a.plan_json or not pr.applies(cmd, env, disabled=bool(getattr(a, "no_probe", False))):
        return None
    ub = arg_after(cmd, "-ub", "--ubatch-size")
    ub_n = int(ub) if str(ub or "").isdigit() else 0
    ub_user = str(ub_asked or "").isdigit()                 # your own -ub / --ub: never changed by the check
    lp = bool(getattr(a, "long_prompt", False))
    pdir = CACHE_DIR
    def settings(c):
        v = lambda f: arg_after(c, f)
        return f"-ub {arg_after(c, '-ub') or 'default'}, -ngl {v('-ngl') or 'default'}, --n-cpu-moe {v('--n-cpu-moe') or 'none'}, -fa {v('-fa') or 'default'}, -c {v('-c') or 'default'}"
    def post(body, timeout):
        return http(f"http://127.0.0.1:{port}/completion", body, api_key, timeout=timeout)
    key1 = pr.cache_key(model, cmd, env)
    can_retry = bool(pr.retry_cmd(cmd, ub_user, lp))
    mtp_off = [str(x) for x in (getattr(a, "mtp_launcher_args", None) or [])] if getattr(a, "mtp", None) is not True else []
    can_mtp = bool(mtp_off) and mtp_strip(cmd, mtp_off) != [str(x) for x in cmd]          # DEFAULTS-1613: MTP the launcher put on can be taken off for a restart
    probe = {"settings": settings(cmd)}
    long_probe = str(os.environ.get("MOE_CACHE_START_CHECK_LONG", "")).lower() in ("1", "on", "true", "yes") and long_probe_fits(cmd, ub_n)
    def first_run():
        kind, why, cached, text = pr.run_full(post, pdir, key1, ub_n, long_chunk=long_probe)
        probe["first"] = probe["last"] = (kind, why, text)
        if kind in ("ok", "indeterminate"):
            return True, "", cached
        if kind == "unchecked":
            return True, why, cached
        if kind == "wrong" and not can_retry and not can_mtp:
            pr.cache_put(pdir, key1, "indeterminate", why)          # a note, not a pass: the next start does not ask again but is not told the settings were checked
            return True, f"start check: {why}; with your own settings (or no long-prompt mode) there is no safe setting to compare with, so this is only a note", cached
        return False, why, cached
    probe["run"] = first_run
    def retry(why):
        new = pr.retry_cmd(cmd, ub_user, lp)
        if not new:
            return None
        env2, how = env, "the placement of the -ub 4096 plan is kept, not re-planned; `--ub 2048` on its own plans the GPU split again"
        rp = getattr(a, "start_check_replan", None)
        if rp:
            try:
                r = rp()
                if r and str(arg_after(r[0], "-ub", "--ubatch-size")) == "2048" and arg_after(r[0], "--port") == arg_after(cmd, "--port"):
                    new, env2, how = r[0], r[1], "planned again for -ub 2048: the smaller compute buffer frees GPU memory, so the GPU split is decided again"
            except Exception:
                pass
        say(f"moe-cache: start check: llama-server answered a plain 8-token request with {why} at -ub {ub_n} (the long-prompt mode; issue 4): starting again once at -ub 2048 ({how})", err=True)
        key2 = pr.cache_key(model, new, env2)
        def run_again():
            kind, why2, cached, text = pr.run_full(post, pdir, key2, 2048, long_chunk=long_probe)
            k1, w1, t1 = probe.get("first", ("garbage", why, ""))
            probe["last"] = (kind, why2, text)
            if kind == "ok":
                pr.cache_put(pdir, key1, "bad", w1)
                return True, "", cached
            if kind == "unchecked":
                return True, why2, cached
            if kind == "wrong" and k1 == "wrong" and text == t1:
                pr.cache_put(pdir, key1, "indeterminate", "same wrong answer at both settings: the model's own answer; not a pass")
                return True, ("start check: the same answer at -ub 4096 and -ub 2048 (not the expected count): this model's own answer, not the long-prompt mode; the check could not tell, so it is not a pass; "
                              "this start keeps -ub 2048, the next one uses the planned -ub"), cached
            if kind == "wrong":
                pr.cache_put(pdir, key1, "indeterminate", "wrong at both settings, answers differ: no evidence against the mode, and no pass either")
                return True, ("start check: neither setting continued the count and the answers differ (rounding differs with -ub): no evidence against the long-prompt mode, so it is NOT turned "
                              "off for this file; this start keeps -ub 2048, the next one uses the planned -ub (a note, not a refusal)"), cached
            return False, why2, cached
        probe["run_again"] = run_again
        probe["say_ok"] = "moe-cache: start check passed at -ub 2048; -ub 4096 stays off for these settings until the model file, server build or plugin changes"
        return new, env2
    def mtp_retry(prev, why):
        """DEFAULTS-1613: (the command without the launcher's MTP, its check) for one more start, or None. Judged like the -ub restart: right without MTP = MTP is broken
        with these settings (remembered: the next start plans without it, start_check_mtp_bad); the same wrong answer both ways = the model's own answer (passed); garbage = stop."""
        if not can_mtp:
            return None
        new = mtp_strip(prev, mtp_off)
        if new == [str(x) for x in prev]:
            return None
        ub3 = arg_after(new, "-ub", "--ubatch-size")
        ub3 = int(ub3) if str(ub3 or "").isdigit() else 0
        key_prev, key3 = pr.cache_key(model, prev, env), pr.cache_key(model, new, env)
        say(f"moe-cache: start check: llama-server answered a plain 8-token request with {why} with MTP on (the launcher's default): starting again once without MTP "
            "(the rest of the plan is kept; --no-mtp turns it off yourself)", err=True)
        def run3():
            kind, why3, cached, text = pr.run_full(post, pdir, key3, ub3, long_chunk=long_probe and long_probe_fits(new, ub3 or ub_n))
            lk, lw, lt = probe.get("last", ("garbage", why, ""))
            if kind == "ok":
                for k in dict.fromkeys((key_prev, key1)):     # critic 09e5f6a7 #1: also under the FIRST command's key (the 4096 plan the next start looks up), not only the -ub 2048 restart's
                    pr.cache_put(pdir, k, "mtp-bad", lw)
                return True, "", cached
            if kind == "indeterminate":
                return True, "", cached
            if kind == "unchecked":
                return True, why3, cached
            if kind == "wrong" and lk == "wrong":
                pr.cache_put(pdir, key_prev, "indeterminate", "wrong with and without MTP: no evidence against MTP, and no pass either")
                return True, ("start check: neither start continued the count, with MTP or without it: no evidence against MTP, so it is NOT turned off for this file; "
                              "the check could not tell, so it is not a pass; this start runs without MTP, the next one with it (a note, not a refusal)"), cached
            return False, why3, cached
        return new, run3
    probe["mtp_retry"] = mtp_retry
    probe["say_ok_mtp"] = ("moe-cache: start check passed without MTP; MTP stays off for these settings until the model file, server build or plugin changes "
                           "(--mtp turns it on anyway)")
    return {"probe": probe, "retry": retry}


def start_check_mtp_bad(a, plan):
    """DEFAULTS-1613: True when an earlier start with exactly this plan answered the start check wrongly with the launcher's MTP on and right without it (cache "mtp-bad"):
    this start is planned with --no-mtp (said by the caller). Only for MTP the launcher put on."""
    import moe_cache_probe as pr
    if a.dry_run or a.plan_json or getattr(a, "mtp", None) is not None or not getattr(a, "mtp_launcher_args", None):
        return False
    env = child_environ(plan.env + plan.key_env)
    if not pr.applies(plan.cmd, env, disabled=bool(getattr(a, "no_probe", False))):
        return False
    return pr.cache_get(CACHE_DIR, pr.cache_key(plan.model, plan.cmd, env)) == "mtp-bad"


def _with_no_mtp(argv):
    """--no-mtp before the first bare "--" (what follows it is llama-server's own)."""
    argv = list(argv)
    i = argv.index("--") if "--" in argv else len(argv)
    return argv[:i] + ["--no-mtp"] + argv[i:]


def long_probe_fits(cmd, ub):
    """ENGINE-1617c L4: the optional long start-check prompt (about ub + 420 tokens) has to fit ONE slot: -c is split over -np slots unless the KV cache is unified (-kvu)."""
    try:
        c = int(arg_after(cmd, '-c', '--ctx-size') or 0)
        n = 1 if ({"-kvu", "--kv-unified"} & set(cmd)) else max(1, int(arg_after(cmd, '-np', '--parallel') or 1))
    except (TypeError, ValueError):
        return False
    return c // n >= ub + 600


def warm_save_wait(n_tokens, last_tokens, bytes_per_token, poll=10, idle_polls=2, per_gb=20, small_wait=180, small_per_gb=30, small_cap=600):
    """Idea N27: seconds a slot must stay unchanged before warm_keeper saves it. A save rewrites the whole slot (~7 GB at 256k on Flash-Next) and
    llama-server serves nothing else while it writes, so the bigger the file, the longer the wait (20 s + 20 s per GB). A slot that only grew a little
    since its last save (less than max(4096 tokens, a quarter)) waits much longer (180 s + 30 s per GB, at most 10 min): the file on disk is an older
    prefix of the same conversation, which a restore picks up exactly (llama-server processes only the tokens after it). A new or shorter
    conversation counts as a big change. bytes_per_token comes from the last save (None before the first: the plain 20 s)."""
    gb = n_tokens * bytes_per_token / 1e9 if bytes_per_token else 0.0
    base = poll * idle_polls
    if last_tokens is None or n_tokens < last_tokens or n_tokens - last_tokens >= max(4096, last_tokens // 4):
        return base + per_gb * gb
    return min(small_wait + small_per_gb * gb, small_cap)


def clean_stale_saves(slotdir, tag, older_than=120):
    """LAUNCHER-005 (A3-28): deletes <tag>-sN.new.bin files a server died in the middle of saving (multi-GB, never counted in disk checks). A file touched in the last
    `older_than` seconds may be a save in progress (another server on this tag) and stays. Returns the number deleted."""
    n = 0
    for f in glob.glob(os.path.join(glob.escape(slotdir), tag + "-s*.new.bin")):
        try:
            if time.time() - os.path.getmtime(f) > older_than:
                os.unlink(f)
                n += 1
        except OSError:
            pass
    return n


SLOT_SAVE_DAYS_DEFAULT = 30
SLOT_DIR_OURS = [None]      # the slot folder the launcher chose itself (no --slot-save-path from the user); never a folder of yours


def slot_save_days():
    """LAUNCHER-1429 #13: days after which a slot save of another model is deleted at start. MOE_CACHE_SLOT_SAVE_DAYS=N changes it; 0, off or no turns pruning off."""
    v = os.environ.get("MOE_CACHE_SLOT_SAVE_DAYS", "").strip().lower()
    if v in ("0", "off", "no", "false"):
        return 0
    try:
        return float(v) if v and float(v) > 0 else SLOT_SAVE_DAYS_DEFAULT
    except ValueError:
        return SLOT_SAVE_DAYS_DEFAULT


def prune_old_slot_saves(slotdir, keep_tag, days=None, now=None, emit=None):
    """LAUNCHER-1429 #13 (owner 2026-12-12 "Auto-delete after 30 days"): deletes saved conversations (<tag>-sN.bin, .new.bin) of OTHER model tags whose file time is
    older than `days`, one line per file (name, size, age) and a total. Never touches `keep_tag`'s files; only plain files directly inside `slotdir`; a file
    that is a symlink, or whose real path is outside the real slot folder, is refused (named, not deleted). Returns (files deleted, bytes freed)."""
    days = slot_save_days() if days is None else days
    emit = emit or (lambda m: say(m, err=True))
    if not days or not slotdir:
        return 0, 0
    now = time.time() if now is None else now
    try:
        root = os.path.realpath(slotdir)
        names = sorted(os.listdir(root))
    except OSError:
        return 0, 0
    cur = re.compile(re.escape(keep_tag) + r"-s\d+(\.new)?\.bin")
    n = freed = 0
    for name in names:
        if not re.search(r"-s\d+(\.new)?\.bin$", name) or cur.fullmatch(name):
            continue
        f = os.path.join(root, name)
        try:
            if os.path.islink(f) or not os.path.isfile(f) or os.path.dirname(os.path.realpath(f)) != root:
                emit(f"moe-cache: slot saves: {name} is a link or not a plain file in {root}: left alone")
                continue
            age = now - os.path.getmtime(f)
            if age <= days * 86400:
                continue
            size = os.path.getsize(f)
            os.unlink(f)
        except OSError:
            continue
        n += 1; freed += size
        emit(f"moe-cache: slot saves: deleted {name} ({size / 2**20:.0f} MiB, {age / 86400:.0f} days old; another model or other context / KV settings, older than {days:g} days)")
    if n:
        emit(f"moe-cache: slot saves: deleted {n} file(s), {freed / 2**20:.0f} MiB in total (--exact or MOE_CACHE_SLOT_SAVE_DAYS=0 turns this off)")
    return n, freed


def warm_keeper(port, api_key, slotdir, tag, poll=10, idle_polls=2, min_tokens=2048, keep=2):
    """Ideas I29 / I34: at start, restore the saved conversations (one file per slot, at most `keep`, longest first) into the slots they came from; afterwards
    save every idle slot of min_tokens or more (with its context checkpoints) once it has been unchanged for warm_save_wait() seconds (N27: longer for
    big files and for small changes). Each agent keeps
    its own slot (llama-server picks the slot whose prompt matches best), so Hermes and OpenCode both start warm after a restart. Saves go to a
    temporary name first, so a stop during a save never leaves a broken file. When the shared KV pool fills, llama-server clears idle slots itself."""
    # idea S09 (MOE_CACHE_WARM_KEEP=N, default 2): restore only the N longest saved conversations at start (0 = none), not the two largest states every time
    kv = os.environ.get("MOE_CACHE_WARM_KEEP", "")
    keep = int(kv) if kv.isdigit() else keep
    url = f"http://127.0.0.1:{port}"
    for _ in range(3600):
        if healthy(port, api_key):
            break
        time.sleep(1)
    else:
        return
    start_check_wait()          # ENGINE-1617 N1: the start check uses a slot; a restore must not race it
    clean_stale_saves(slotdir, tag)
    saved_tokens = {}           # slot -> token count of its file on disk (N27)
    bytes_per_token = None      # from the last save or restore (file size / tokens); sets the waits of warm_save_wait()
    files = [f for f in glob.glob(os.path.join(glob.escape(slotdir), tag + "-s*.bin")) if re.search(r"-s(\d+)\.bin$", f) and not f.endswith(".new.bin")]
    for f in sorted(files, key=os.path.getsize, reverse=True)[:keep]:
        to = int(re.search(r"-s(\d+)\.bin$", f).group(1))      # back into the slot it came from, so later saves replace this file
        t0 = time.time()
        st, body = http(f"{url}/slots/{to}?action=restore", {"filename": os.path.basename(f)}, api_key, timeout=600)
        try:
            n = json.loads(body).get("n_restored") if st == 200 else None
        except ValueError:
            n = None
        if n:
            saved_tokens[to] = n     # the file on disk holds n tokens: the slot's next save is judged against it (N27)
            bytes_per_token = os.path.getsize(f) / n
        say(f"moe-cache: warm session: restored a saved agent conversation ({n} tokens) into slot {to} in {time.time() - t0:.1f} s" if st == 200
            else f"moe-cache: warm session: could not restore {os.path.basename(f)} (HTTP {st}): {body[:160]}", err=True)
    saved, seen, tries = {}, {}, {}
    while True:
        time.sleep(poll)
        st, body = http(f"{url}/slots", api_key=api_key)
        if st != 200:
            if st == 0 and not healthy(port, api_key):
                return       # the server is gone
            continue
        try:
            slots = json.loads(body)
        except ValueError:
            continue
        if any(x.get("is_processing") for x in slots):
            seen = {}
            continue
        for x in slots:
            if (x.get("n_prompt_tokens") or 0) < min_tokens:
                continue
            sid = x["id"]
            key = (x.get("id_task"), x.get("n_prompt_tokens"))
            seen[(sid, key)] = seen.get((sid, key), 0) + 1
            if saved.get(sid) == key:
                continue
            wait = warm_save_wait(x["n_prompt_tokens"], saved_tokens.get(sid), bytes_per_token, poll, idle_polls)
            if seen[(sid, key)] * poll < wait:
                continue
            fname, tmp = f"{tag}-s{sid}.bin", f"{tag}-s{sid}.new.bin"
            t0 = time.time()
            st, body = http(f"{url}/slots/{sid}?action=save", {"filename": tmp}, api_key, timeout=600)
            tries[(sid, key)] = tries.get((sid, key), 0) + 1
            if tries[(sid, key)] >= 3:
                saved[sid] = key       # three failures for the same state: stop trying until the conversation changes
            if st != 200:
                say(f"moe-cache: warm session: save failed (HTTP {st}): {body[:160]}", err=True)
                continue
            try:
                os.replace(os.path.join(slotdir, tmp), os.path.join(slotdir, fname))
                saved[sid] = key       # only a save that really landed counts (a failed one is tried again at the next idle moment)
                saved_tokens[sid] = x["n_prompt_tokens"]
                bytes_per_token = os.path.getsize(os.path.join(slotdir, fname)) / x["n_prompt_tokens"]
                say(f"moe-cache: warm session: saved slot {sid} ({x.get('n_prompt_tokens')} tokens, "
                    f"{os.path.getsize(os.path.join(slotdir, fname)) / 1e6:.0f} MB) in {time.time() - t0:.1f} s", err=True)
            except OSError as e:
                say(f"moe-cache: warm session: save failed ({e})", err=True)


def server_info(url, api_key=None):
    """(model name, context) of a running llama-server, from /v1/models and /props; (None, None) when it cannot be reached."""
    st, body = http(url.rstrip("/") + "/v1/models", api_key=api_key)
    if st != 200:
        return None, None
    try:
        name = json.loads(body)["data"][0]["id"]
    except (ValueError, KeyError, IndexError):
        name = None
    ctx = None
    st, body = http(url.rstrip("/") + "/props", api_key=api_key)
    if st == 200:
        try:
            ctx = int(json.loads(body)["default_generation_settings"]["n_ctx"])
        except (ValueError, KeyError, TypeError):
            pass
    return name, ctx


def server_thinks(url, api_key=None):
    """LAUNCHER-1464 (trap 15): True when the running server's chat template can think (Qwen's enable_thinking switch or a <think> block), so an agent
    config does not tell the client the model never reasons. None when /props cannot be read."""
    st, body = http(url.rstrip("/") + "/props", api_key=api_key)
    if st != 200:
        return None
    try:
        t = json.loads(body).get("chat_template") or ""
    except ValueError:
        return None
    return "enable_thinking" in t or "<think>" in t


def server_models(url, api_key=None):
    """Every model id /v1/models lists (one for llama-server; all of them for an on-demand endpoint with several models)."""
    st, body = http(url.rstrip("/") + "/v1/models", api_key=api_key)
    try:
        return [m["id"] for m in json.loads(body)["data"]] if st == 200 else []
    except (ValueError, KeyError, TypeError):
        return []


def default_agent_url():
    """The agents' URL: the on-demand endpoint's port when one is set up (moe_cache.py on-demand), else the launcher's default 8080."""
    try:
        port = int(json.load(open(os.path.join(CACHE_DIR, "on-demand.json"), encoding="utf-8")).get("port", 8080))
    except (OSError, ValueError, TypeError, AttributeError):
        port = 8080
    return f"http://127.0.0.1:{port}"


def pick_cmd(argv):
    from moe_cache_pick import pick      # bin/moe_cache_pick.py
    return pick(argv)


def on_demand_cmd(argv):
    from moe_cache_on_demand import on_demand      # bin/moe_cache_on_demand.py
    return on_demand(argv)


_CONNECT_EXPORTS = frozenset(('AIDER_MARK', 'CODEX_BEGIN', 'CODEX_END', 'CODEX_TOP', 'HERMES_KEY_ENV', 'HERMES_MARK', 'KEY_HINT', 'NUMBERED_BACKUPS', 'QWEN_KEY_VAR', 'RUN_AGENTS', 'RUN_KEY_VAR', '_prune', 'agent_config_paths', 'agent_limits_line', 'agent_output', 'agent_run_spec', 'agent_snippets', 'agent_window', 'ambient_key', 'bak_json', 'bak_path', 'claude_backup_path', 'claude_env', 'claude_snippets', 'codex_blocks', 'codex_merge', 'connect', 'connect_apply', 'connect_check', 'connect_extra', 'connect_remove', 'connect_undo', 'copy_private', 'file_eol', 'free_name', 'gitignore_settings_local', 'hermes_backup', 'hermes_connected', 'hermes_env_file', 'json_text', 'keep_first_backup', 'keep_numbered_backup', 'load_json_object', 'model_rows', 'opencode_config_target', 'opencode_header_timeout', 'project_folder_hint', 'put_env_line', 'qwen_entries', 'stage_private', 'want_dict', 'write_claude_settings', 'write_private',))


def _connect_mod():
    import moe_cache_connect as _c
    return _c


def connect(argv):
    return _connect_mod().connect(argv)


def agent_snippets(port, model, ctx, api_key, host="", base=None, only=None, hide_key=False):
    return _connect_mod().agent_snippets(port, model, ctx, api_key, host=host, base=base, only=only, hide_key=hide_key)


def __getattr__(name):
    if name in _CONNECT_EXPORTS:
        return getattr(_connect_mod(), name)
    if name in _SUBCMDS_EXPORTS:          # CLEANUP-812: bin/moe_cache_subcmds.py
        return getattr(_subcmds_mod(), name)
    if name in _DRAFT_EXPORTS:            # CLEANUP-812 part 1: bin/moe_cache_draft.py
        return getattr(_draft_mod(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---- subcommands: bin/moe_cache_subcmds.py (CLEANUP-812) ----

_SUBCMDS_EXPORTS = frozenset(('KNOWN_UNSUPPORTED_ARCH', 'LEARN_DEFAULT_PORT', 'LLAMA_API', 'REPO_API', 'UNKNOWN_ARCH_RE', 'arch_in_log', 'default_diffusion_cli', 'diffusion_plan', 'fit_line', 'gpu_summary', 'header_has_experts', 'learn_default_ram', 'meminfo_total_gb', 'pick_free_port', 'run_check', 'run_plain_child', 'server_model_differs', 'unsupported_arch_message', 'update_advice', 'version_tuple',))


def _subcmds_mod():
    import moe_cache_subcmds as _s
    return _s


# ---- draft-model helpers: bin/moe_cache_draft.py (CLEANUP-812 part 1) ----

_DRAFT_EXPORTS = frozenset(('DRAFT_SHARE_MARK', 'MTP_FC_DECODE_TOKENS', 'MTP_FC_K_DENSE_GPU', 'MTP_FC_K_DENSE_RAM', 'MTP_FC_K_MOE', 'MTP_FC_LAYER', 'MTP_FC_PP_PER_DEC', 'MTP_FC_PREFILL', 'MTP_FC_RAM_SLOW', 'MTP_FC_UB_EXP', 'MTP_QWEN4_WHY', '_HEAD_WORDS', '_MTP_NOTE_SHOWN', '_draft_share_memo', '_is_zero', '_name_tokens', '_share_env_off', 'draft_n_max_env', 'draft_ub_env', 'hf_pick_draft_file', 'mtp_choice', 'mtp_decide', 'mtp_draft_ub_args', 'mtp_head_always_loaded', 'mtp_held',))


def _draft_mod():
    import moe_cache_draft as _d
    return _d


def check(*args, **kwargs):
    return _subcmds_mod().check(*args, **kwargs)


def cpu_name(*args, **kwargs):
    return _subcmds_mod().cpu_name(*args, **kwargs)


def diffusion(*args, **kwargs):
    return _subcmds_mod().diffusion(*args, **kwargs)


def gpu_driver(*args, **kwargs):
    return _subcmds_mod().gpu_driver(*args, **kwargs)


def key_cmd(*args, **kwargs):
    return _subcmds_mod().key_cmd(*args, **kwargs)


def learn(*args, **kwargs):
    return _subcmds_mod().learn(*args, **kwargs)


def pack_cmd(*args, **kwargs):
    return _subcmds_mod().pack_cmd(*args, **kwargs)


def project(*args, **kwargs):
    return _subcmds_mod().project(*args, **kwargs)


def room_cmd(*args, **kwargs):
    return _subcmds_mod().room_cmd(*args, **kwargs)


def update_cmd(*args, **kwargs):
    return _subcmds_mod().update_cmd(*args, **kwargs)




SERVER_USAGE = "moe_cache.py server MODEL.gguf [launcher options]"
SERVER_OWN = "launcher options such as --cpu-only, --ctx, --port"
def _arg_value(argv, flag):
    """The value of FLAG in ARGV (`--flag V` or `--flag=V`), or None."""
    for i, x in enumerate(argv):
        if x == flag and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith(flag + "="):
            return x.split("=", 1)[1]
    return None

def help_flags(text):
    """The flags a `--help` text lists: each line that starts with a flag, every comma-separated name of it (`-hf, -hfr, --hf-repo <x>`)."""
    flags = set()
    for line in (text or "").splitlines():
        if re.match(r"^\s{0,4}-[A-Za-z0-9-]", line):
            head = re.split(r"(?<![,\s])\s{2,}", line.strip(), maxsplit=1)[0]          # the names part: "-dev,  --device <dev1,dev2,..>" (two spaces after a comma stay)
            flags.update(re.findall(r"(?:^|,\s*)(-{1,2}[A-Za-z0-9][\w-]*)", head))
    return flags

def binary_flags(binary):
    """The flags BINARY's --help lists (ls_help: cached per binary fingerprint), or None when it cannot be read (missing, fails, prints nothing)."""
    try:
        flags = help_flags(ls_help(binary))
        return flags or None
    except Exception:          # a missing or broken binary: the message falls back to naming both ways
        return None

def unknown_args_message(unknown, usage=SERVER_USAGE, tool="llama-server", own=SERVER_OWN, options=(), tool_flags=None):
    """Rule 8 (prefill-1 12-24): argparse's bare "unrecognized arguments" said nothing about where the wrapped program's own flags go. Flags given
    before the bare -- now get the way to pass them (after --), with the user's own words as the example. Shared by `server`, `diffusion` and
    `on-demand` (which rewrites the server's usage to its own, on_demand_usage_hint).
    Critics compact-1 on a0893657 (F1) and 56784b9e (R1): a mistyped option of this command (--cpu-onyl) must not be called a llama-server flag,
    and a real llama-server flag must not be called a typo (-hf, --no-mmap, --spec-draft-ngl sit close to launcher options; a hand-made list went
    stale). So the tool's own --help decides (main's ruling 12-24): TOOL_FLAGS (binary_flags of the tool the user runs). A flag it lists always
    gets the -- way, plus "did you mean" when one of OPTIONS (this parser's option strings) is close; a flag it does not list gets "did you mean"
    when one is close, else is named as unknown to both. When TOOL_FLAGS is None (the help could not be read) a close match names both ways."""
    import difflib
    msg = "unrecognized arguments: " + " ".join(unknown)
    flags = [str(x) for x in unknown if str(x).startswith("-")]
    if not flags:
        return msg
    name = lambda f: f.split("=", 1)[0]
    pool = [o for o in options if o not in ("-h", "--help")]      # "did you mean -h" for -hf helps nobody
    close = {f: m[0] for f in flags for m in [difflib.get_close_matches(name(f), pool, 1, 0.8)] if m}
    if tool_flags is None:
        typo, theirs, neither = close, [f for f in flags if f not in close], []
    else:
        theirs = [f for f in flags if name(f) in tool_flags]
        typo = dict(close)                    # main's ruling 12-24: a real server flag close to a launcher option gets both, the -- way and "did you mean"
        neither = [f for f in flags if f not in theirs and f not in typo]
    parts = []
    if typo:
        parts.append("Did you mean " + ", ".join(f"{m} (for {f})" for f, m in typo.items()) + "?")
    if neither:
        parts.append(f"{' '.join(neither)}: not an option of this command, and not in {tool} --help either")
    if theirs or (tool_flags is None and typo):
        words = [x for x in unknown if tool_flags is None or str(x) in theirs or not str(x).startswith("-")]
        one = len(theirs) == 1
        if tool_flags is None:
            lead = "If they are" if typo else "These look like"
        elif (set(typo) - set(theirs)) or neither:          # other words need other advice: name the server flags
            lead = f"{' '.join(theirs)}: " + ("this is a" if one else "these are")
        else:
            lead = "This is a" if one else "These are"
        sing = lead.endswith(" a")
        parts.append(f"{lead} {tool} flag{'' if sing else 's'}: put {'it' if sing else 'them'} after a bare --, for example `{usage} -- " + " ".join(words)
                     + f"` ({own} come before it; --help lists them)")
    return msg + ". " + " ".join(p if p.endswith((".", "?", ")")) else p + "." for p in parts)

def restore_sigint():
    """Rule 8 (prefill-1 12-24): a launcher started as a background job of a non-interactive shell (`moe_cache.py server ... &` in a script, some
    service wrappers) inherits SIGINT as ignored, and Python keeps an ignored SIGINT: Ctrl-C / kill -INT then did nothing at all (the server runs in
    its own session and only hears the SIGINT the launcher passes on), while plain llama-server, which sets its own handler, stops at once. The
    launcher acts like llama-server: an ignored SIGINT gets Python's default handler back. Linux and macOS only (Windows unchanged: there an
    ignored Ctrl-C is a console-group setting that this handler does not show; not tested on Windows)."""
    if WINDOWS:
        return False
    try:
        if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            return True
    except (ValueError, OSError):        # not the main thread (embedded use): leave it
        pass
    return False


def win_break_as_ctrl_c(sig=None):
    """LAUNCHER-1787 (rule 8; PC a8_stops 12-26: 10 of 10 Ctrl+Break stops ended the launcher with 0xC000013A, no exit line, plan file left):
    Python's default Ctrl+Break action on Windows ends the process at once, without atexit or finally blocks, while llama-server in the same
    console stops cleanly
    (the a8_stops record: llama_exit 0x00000000 in all 10 tries). The launcher takes Ctrl+Break as Ctrl+C: the stop is said, the server is stopped and waited for, the exit line and the
    plan-file removal run; a second one escalates like a second Ctrl+C. Windows only (no SIGBREAK elsewhere); not the main thread: left alone.
    `sig` = a stand-in for the signal module (tests). True when the handler was set."""
    sig = sig or signal
    if not (WINDOWS or sig is not signal) or not hasattr(sig, "SIGBREAK"):
        return False
    try:
        sig.signal(sig.SIGBREAK, sig.default_int_handler)       # raises KeyboardInterrupt; the spawn hold swaps it with SIGINT's (_sig_int, critic F1)
        return True
    except (ValueError, OSError):        # not the main thread (embedded use): leave it
        return False


def main():
    restore_sigint()
    win_break_as_ctrl_c()
    cmds = {"room": room_cmd, "server": server, "pick": pick_cmd, "check": check, "doctor": check, "learn": learn, "project": project, "connect": connect, "key": key_cmd, "on-demand": on_demand_cmd, "diffusion": diffusion, "pack": pack_cmd, "update": update_cmd}
    if sys.argv[1:2] == ["ingest"] or sys.argv[1:2] in (["server"], ["check"], ["doctor"], ["learn"], ["pack"]):     # TOOLS-1769: a safetensors folder where a model file goes
        import moe_cache_ingest
        if sys.argv[1] == "ingest":
            return moe_cache_ingest.main(sys.argv[2:])
        sys.argv[2:] = moe_cache_ingest.rewrite_argv(sys.argv[2:], convert=sys.argv[1] not in ("check", "doctor"))
    if sys.argv[1:2] == ["ui"] or (sys.argv[1:2] == ["server"] and "--ui" in sys.argv[2:]):     # GUI1: the control page
        from moe_cache_ui import ui
        return ui([x for x in sys.argv[2:] if x != "--ui"]) or 0
    if sys.argv[1:2] == ["models"]:     # the model catalogue for this PC (bin/moe_cache_models.py)
        from moe_cache_models import models
        return models(sys.argv[2:]) or 0
    if sys.argv[1:2] == ["launch"]:     # the guided start (bin/moe_cache_launch.py)
        from moe_cache_launch import launch
        return launch(sys.argv[2:]) or 0
    if sys.argv[1:2] == ["bench-report"]:     # R2-1: stock vs moe-cache on this machine, a report to paste into a GitHub issue
        from moe_cache_bench import bench_report
        return bench_report(sys.argv[2:]) or 0
    if sys.argv[1:2] == ["bench-record"]:     # the benchmark record's tools: collect, monitor, assemble, validate, card (docs/reference/benchmark-template.md)
        from moe_cache_record import main as record_main
        return record_main(sys.argv[2:]) or 0
    if sys.argv[1:2] in (["--version"], ["-V"], ["version"]):
        say(f"moe-cache {VERSION}")      # RELEASE-1381: line 1 stays bare: installed updaters (0.3.8 - 0.3.9.2) compare it exactly, so the commit has its own line
        commit = build_commit()
        if commit:
            say(f"commit {commit}")
        return 0
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        say(__doc__.strip())
        return 0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 1
    return cmds[sys.argv[1]](sys.argv[2:]) or 0


def exit_status(rc):
    """LAUNCHER-005 (A3-21): a child killed by a signal comes back as -N from subprocess; sys.exit(-9) would be 247, scripts and systemd expect 128+N (137)."""
    return 128 - rc if isinstance(rc, int) and rc < 0 and not WINDOWS else rc


def _std_streams():
    """The interpreter's own stdout and stderr that still have a file behind them (None under pythonw, a daemon or `>&-`)."""
    return [f for f in (sys.stdout, sys.stderr) if f is not None and not getattr(f, "closed", False)]


def _flush_std():
    """Flush stdout and stderr while a BrokenPipeError can still be caught (LAUNCHER-1710): the flush at interpreter exit would print
    'Exception ignored ...' and exit 120 instead. A stream that is None or closed is skipped (LAUNCHER-1710 critic F1)."""
    for f in _std_streams():
        try:
            f.flush()
        except ValueError:                  # closed under us
            pass


def _reader_gone(streams=None):
    """True when the reader of stdout or stderr has gone away (a pipe whose read end is closed), so a BrokenPipeError means 'nobody listens';
    False when both still have a reader, so a BrokenPipeError came from somewhere else (a socket, a child) and must show its traceback
    (LAUNCHER-1710 critic F5). Windows has no poll() on pipes: there a broken pipe is taken as the reader going away."""
    if WINDOWS:
        return True
    import select
    fds = []
    for f in (streams or (sys.__stdout__, sys.__stderr__)):
        try:
            fds.append(f.fileno())
        except (AttributeError, ValueError, OSError):
            pass
    try:
        pl = select.poll()
        for fd in fds:
            pl.register(fd, select.POLLOUT)
        return any(ev & (select.POLLERR | select.POLLHUP) for _, ev in pl.poll(0))
    except (OSError, ValueError):
        return True


def _quiet_broken_pipe():
    """LAUNCHER-1710: the reader of our output went away (`moe_cache.py --version | head -1`): stdout and stderr point at devnull so the flush at
    exit cannot raise again (no traceback, no 'Exception ignored while flushing' line, no exit 120). Both fds go to devnull even when only one
    reader is gone, so after `2>file | head -0` the tail of stderr that was still buffered is lost (critic N1 on d4732697)."""
    try:
        null = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return
    for f in (sys.__stdout__, sys.__stderr__):
        try:
            os.dup2(null, f.fileno())
        except (AttributeError, ValueError, OSError):
            pass


def _is_broken_pipe(e, from_flush=False):
    """A BrokenPipeError; or, only from our own flush of stdout/stderr on Windows, the EINVAL that a write to a closed pipe raises there
    (LAUNCHER-1710 critic F6). An EINVAL out of main() is a real error (a bad path, handle or socket option) and is never taken for a pipe
    (critic W1 on d4732697/addeb39a)."""
    if isinstance(e, BrokenPipeError):
        return True
    return from_flush and WINDOWS and isinstance(e, OSError) and getattr(e, "errno", None) == 22


def run_cli():
    """The launcher's command line: main() with the exit code the shell should see. Every entry point calls this (`python3 bin/moe_cache.py`,
    bin/moe_cache_entry.py and the moe-cache-* wrappers; LAUNCHER-1710 critic F2), never main() alone.
    - a signal death of a child comes back as 128+N (exit_status);
    - argparse's help and errors and our own sys.exit(...) keep their code; their text is flushed here, where a broken pipe can be caught;
    - the reader went away (`| head -1`): no traceback, exit 141 (128 + SIGPIPE, the shell's own code; 1 on Windows), or the error code main
      already had when it was not 0;
    - a broken pipe that is not the reader going away (a socket, a child) is raised again: its traceback is the bug report."""
    rc = None
    argparse_exit = False
    try:
        try:
            rc = exit_status(main())
        except SystemExit as e:
            rc = e.code
            argparse_exit = True
    except OSError as e:
        if not _is_broken_pipe(e) or not _reader_gone():
            raise
        return _gone_rc(rc)
    try:
        _flush_std()
    except OSError as e:
        if not _is_broken_pipe(e, from_flush=True) or not _reader_gone():
            raise
        return _gone_rc(rc)
    # argparse's help and version text swallow their own write error (ArgumentParser._print_message catches OSError): with unbuffered
    # output (PYTHONUNBUFFERED, `python -u`) or a text over the buffer, `server --help | head -0` lost its text and still said 0
    # (LAUNCHER-1710, CI quick 51825838867). A clean SystemExit whose stdout reader is gone exits as if the write had failed.
    if argparse_exit and rc in (None, 0) and not WINDOWS and sys.__stdout__ is not None and _reader_gone((sys.__stdout__,)):
        return _gone_rc(rc)
    return rc


def _gone_rc(rc):
    """The reader went away: quiet the streams; exit 141 (1 on Windows) unless main already had an error code."""
    _quiet_broken_pipe()
    if rc in (None, 0):
        rc = 1 if WINDOWS else 141
    return rc


if __name__ == "__main__":
    sys.exit(run_cli())
