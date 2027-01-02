#!/usr/bin/env python3
"""njae launcher (Linux and Windows; Python 3.8+, standard library only).

  njae launch  [--yes] [--model M] [--agent [NAME]]               guided start in plain words: check this PC, pick a model, start the server, connect an agent
  njae server  MODEL.gguf [options] [-- extra llama-server args]   run llama-server with the expert-cache plugin
  njae pick    [--use agents|chat|docs] [--apply]                  recommend a model for this machine (RAM, VRAM, disk, CPU) and use; --apply uses it
  njae models  [--use agents|chat|docs] [--ctx N] [--all] [--json]  the model catalogue for this PC: fits / tight / no, size, downloaded or not
  njae doctor  [MODEL.gguf] [--llama-server PATH] [--ram GB]       the same as check (preflight: GPU, driver, RAM, disk, llama-server; what to fix)
  njae check   [MODEL.gguf] [--llama-server PATH] [--ram GB]       check that this machine, llama-server and the model are ready
  njae update --check                                            is a newer njae or llama.cpp out? (downloads nothing)
  njae update --apply [--tag vX.Y.Z] [--allow-downgrade] [--yes] [--require-attestation] [--dry-run]   install the newer release (sha256 always, the build attestation when gh can, insisted on with --require-attestation; Linux keeps the old version)
  njae migrate [--dir PROJECT] [--json]                          the old names in what njae set up and in your project: a report, nothing is changed
  njae bench-report MODEL.gguf [--ram GB] [--flush-from DIR]     stock vs njae on this machine; a report to paste into a GitHub issue (docs/guides/share-your-numbers.md)
  njae bench-pack SPEC.json --model MODEL.gguf [--out DIR]       the arms of a whitelisted JSON spec on this machine, drafting off; one zip for a tester (no port opened, nothing uploaded)
  njae bench-record collect|monitor|assemble|validate|card|ingest|ingest-issue|claim|board|lint|replay     the benchmark record (docs/reference/benchmark-template.md): VRAM, RAM, CPU, settings, versions
  njae learn   MODEL.gguf [options]                                build a warm-start profile from a set of prompts
  njae project save|restore|list [NAME] [--url URL] [--api-key KEY] save / restore a running server's prompt state
  njae connect hermes|opencode|claude|codex|pi|openclaw|aider|qwen [--url URL] [--write]   point Hermes Agent, OpenCode, Claude Code, Codex CLI, Pi, OpenClaw, Aider or Qwen Code at a running server (start it with --agent); --check proves the setup works (models, chat, tool call, window; --json)
  njae on-demand [MODEL.gguf] [options] [--install-autostart]      agent endpoint that starts the model on the first request, stops it when idle
  njae diffusion MODEL.gguf -p PROMPT [--canvas 256 --steps 64]  run llama-diffusion-cli (LLaDA-MoE, RND1) with the plugin, experts on the CPU side
  njae ingest  SAFETENSORS_DIR [--quant T]                             convert + quantize a Hugging Face safetensors folder into the cache (server, learn, pack accept the folder too; --ingest-quant T; check, doctor use an ingested one)
  njae pack    MODEL.gguf [--out PATH] [--verify]                 write MODEL.njaepack: one block per expert, so a missing expert is one large read
  njae key     [--path]                                            print the API key that agent mode and --project servers use
  njae room    [--reset]                                           show (or forget) what was learned about this GPU's real memory room (NJAE_LEARN_ROOM=0 turns it off)
  njae ui      [--ui-port 8070] [--no-browser]                     local control page (also: njae-server --ui); bin/moe_cache_ui.py
  njae --version                                                   print the njae version

`njae server --help` (and so on) lists the options. The bash scripts bin/moe-cache-server, -check, -learn and -project call this file.
"""
import os, sys
if __name__ == "__main__":          # LAUNCHER-1158 (critic): run as a script, `import moe_cache` in the helper modules would load a SECOND copy with its own quiet state and said-once set
    sys.modules.setdefault("moe_cache", sys.modules["__main__"])
    # Codex review cfc5c2fa #3 (critic F4): before any other import, no empty, relative or working-folder entry on our own search path (a PYTHONPATH of ":x" or "." would import from a model folder we are started in)
    _here = os.path.dirname(os.path.abspath(__file__))
    _cwd = os.path.normcase(os.path.realpath(os.getcwd()))
    sys.path[:] = [_here] + [_e for _e in sys.path if _e and os.path.isabs(_e) and _e != _here and os.path.normcase(os.path.realpath(_e)) != _cwd]
import importlib, math, re, signal, time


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

sys.path[:] = [os.path.dirname(os.path.abspath(__file__))] + [_e for _e in sys.path if _e != os.path.dirname(os.path.abspath(__file__))]   # tests load this file by path; own folder FIRST, no duplicate (LAUNCHER-1903: a host with the cwd ahead must not reach a planted sibling)
import njae_env  # noqa: E402  (RELEASE-1853: an NJAE_ name is mapped to its MOE_CACHE_ twin before anything reads the environment)
njae_env.apply_aliases()
from moe_cache_codecache import _code_of  # noqa: E402  (CLEANUP-1697: include files bin/mcinc_<area>.py run into these globals)
from moe_cache_syspath import path_first  # noqa: E402  (LAUNCHER-1906: a folder of ours FIRST on sys.path, no duplicate; used by the includes and _mc.path_first)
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

VERSION_LINE_NAME = "moe-cache"        # RELEASE-1853: line 1 of --version keeps the old name (installed updaters compare it exactly); a bare word, so the rename tool leaves it
VERSION = "0.4.1"                    # tools/set_version.sh fills this in with the release's version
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
    msg = njae_env.message_names(msg) if isinstance(msg, str) else msg      # RELEASE-1853: a launcher message names NJAE_X, whatever name the code holds inside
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
        return (f"use ggml-moe-cache-api{want}.dll from the kit: set NJAE_LIB to its full path (setx NJAE_LIB \"...\\ggml-moe-cache-api{want}.dll\" "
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


exec(_code_of(os.path.join(_INC_DIR, "mcinc_draftwrap.py"), "mcinc_draftwrap"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_stages1.py"), "mcinc_stages1"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_stages2.py"), "mcinc_stages2"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_stages3.py"), "mcinc_stages3"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_argenv.py"), "mcinc_argenv"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_tune.py"), "mcinc_tune"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_launch_body.py"), "mcinc_launch_body"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcinc_warm.py"), "mcinc_warm"), globals())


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




SERVER_USAGE = "njae server MODEL.gguf [launcher options]"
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
    """Rule 8 (prefill-1 12-24): a launcher started as a background job of a non-interactive shell (`njae server ... &` in a script, some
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
        sig.signal(sig.SIGBREAK, _counting_break(sig.default_int_handler))       # raises KeyboardInterrupt, counted (TOOLS-2065); the spawn hold swaps it with SIGINT's (_sig_int, critic F1)
        return True
    except (ValueError, OSError):        # not the main thread (embedded use): leave it
        return False


def main():
    restore_sigint()
    njae_env.apply_aliases()      # RELEASE-1853: a variable set after import (a test, a wrapper) is mapped too
    win_break_as_ctrl_c()
    invoked_as = os.environ.pop("NJAE_INVOKED_AS", None)      # LAUNCHER-1947: the shim says which command name started us; popped at once so no child process or server sees it
    if invoked_as == "moe-cache":
        try:
            from njae_migrate import maybe_notice      # a failure here must never stop a command
            maybe_notice(sys.argv[1:], CACHE_DIR)
        except Exception:
            pass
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
    if sys.argv[1:2] == ["migrate"]:     # LAUNCHER-1946: report-only: the old names in what njae set up and in a project (bin/njae_migrate.py; imported here only, so an import problem cannot fail another command)
        from njae_migrate import run as migrate_run
        return migrate_run(sys.argv[2:], cache_dir=CACHE_DIR) or 0
    if sys.argv[1:2] == ["bench-report"]:     # R2-1: stock vs moe-cache on this machine, a report to paste into a GitHub issue
        from moe_cache_bench import bench_report
        return bench_report(sys.argv[2:]) or 0
    if sys.argv[1:2] == ["bench-pack"]:     # LAUNCHER-1941: a whitelisted JSON spec, the arms on this machine, one zip (bin/moe_cache_bench_pack.py)
        from moe_cache_bench_pack import bench_pack
        return bench_pack(sys.argv[2:]) or 0
    if sys.argv[1:2] == ["bench-record"]:     # the benchmark record's tools: collect, monitor, assemble, validate, card (docs/reference/benchmark-template.md)
        from moe_cache_record import main as record_main
        return record_main(sys.argv[2:]) or 0
    if sys.argv[1:2] in (["--version"], ["-V"], ["version"]):
        say(f"{VERSION_LINE_NAME} {VERSION}")      # RELEASE-1381 / RELEASE-1853: line 1 stays `moe-cache X`: installed updaters (0.3.8 - 0.3.9.2, and every 0.4.x before this one) compare it exactly; the commit has its own line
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
    """LAUNCHER-1710: the reader of our output went away (`njae --version | head -1`): stdout and stderr point at devnull so the flush at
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
