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


def llama_exe():
    return "llama-server.exe" if WINDOWS else "llama-server"


def expand_win_vars(v):
    """%NAME% as the registry stores it (REG_EXPAND_SZ), from the process environment; unknown names stay as they are."""
    return re.sub(r"%([^%]+)%", lambda m: os.environ.get(m.group(1), m.group(0)), v)


def win_registry_env(name):
    """[(where, value)] of an environment variable as Windows stores it: the user's, then the machine's. `setx` writes here, and a program started
    earlier (Explorer, so moe-cache.bat started from it) never sees the new value in its own environment. [] off Windows."""
    out = []
    if not WINDOWS:
        return out
    try:
        import winreg
    except ImportError:
        return out
    for where, root, sub_ in (("the user environment (registry)", winreg.HKEY_CURRENT_USER, "Environment"),
                              ("the machine environment (registry)", winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
        try:
            with winreg.OpenKey(root, sub_) as k:
                v = winreg.QueryValueEx(k, name)[0]
            if isinstance(v, str) and v.strip():
                out.append((where, expand_win_vars(v.strip())))
        except OSError:
            pass
    return out


def saved_llama_server():
    """The path the control page saved (ui.json, key llama_server) when it could not find one itself; "" when none."""
    try:
        v = json.load(open(os.path.join(CACHE_DIR, "ui.json"), encoding="utf-8")).get("llama_server")
        return v if isinstance(v, str) else ""
    except Exception:
        return ""


def resolve_llama_server(v):
    """A path to llama-server: the file itself, or a folder that holds it (also bin / build\\bin below it); None when there is none."""
    if not v:
        return None
    v = os.path.expanduser(v.strip().strip('"'))
    if os.path.isfile(v):
        return os.path.abspath(v)
    if os.path.isdir(v):
        for sub_ in ("", "bin", os.path.join("build", "bin"), os.path.join("build", "bin", "Release")):
            c = os.path.join(v, sub_, llama_exe())
            if os.path.isfile(c):
                return os.path.abspath(c)
    return None


def llama_search_dirs():
    """Folders that may hold llama-server, in the order they are looked at (only existing files count)."""
    home = os.path.expanduser("~")
    if WINDOWS:
        up = os.environ.get("USERPROFILE") or home
        return ([r"C:\llama"] + sorted(glob.glob(r"C:\llama*")) + sorted(glob.glob(os.path.join(up, "llama*")))
                + sorted(glob.glob(os.path.join(up, "Downloads", "llama-b*-bin-win-*"))) + [HERE,
                os.path.join(HERE, "llama")])       # the kit's bundled official llama.cpp (one download for friends)
    return [os.path.join(home, "moe-cache-setup", "llama.cpp", "build", "bin"), os.path.join(home, "llama.cpp", "build", "bin"), HERE,
            os.path.join(HERE, "llama")]            # the tarball's bundled official llama.cpp (the -ggml0.26 file)


# llama.cpp commits (first 9 digits) that CI ran this plugin against: the tested "yes" rows of .github/workflows/identity.yml; the @commit entries of
# MOE_CACHE_TESTED_GGML in src/moe_cache_plugin.cpp are a subset. tests/tested_commits_test.py fails when they disagree.
TESTED_COMMITS = ("998200491", "f5e6915c2", "74e7f4465")


def tested_commit(ver):
    """True when `ver` ('commit 51fe42c5d', any length from 7 digits) is a build of TESTED_COMMITS."""
    m = re.search(r"[0-9a-f]{7,}", ver or "")
    return bool(m) and any(t.startswith(m.group(0)) or m.group(0).startswith(t) for t in TESTED_COMMITS)


# LAUNCHER-1646 (floor-1, 12-24): llama.cpp builds whose number is known by their commit: the pins CI builds and tests (.github/workflows/identity.yml rows,
# llama_patched.yml LLAMA_COMMIT). A build from a shallow clone or a source tarball reports 'build 1' or a small count (llama.cpp counts the commits it can see), so its
# number says nothing; its commit still names it. tests/ls_build_source_test.py checks this table against identity.yml.
KNOWN_LLAMA_COMMITS = {"998200491": 12207, "f5e6915c2": 12651, "74e7f4465": 12969, "223a76a1f": 13565}
LS_BUILD_MIN = 100            # a reported number under this is not a real build count (distro builds say 'build 1' / 0, a shallow clone a few dozen)
_LS_BUILD_SRC = {}            # llama-server path -> (source of its build number, what --version reported): ls_build fills it, ls_build_note reads it


LS_BUILD_TRUST_MIN = min(KNOWN_LLAMA_COMMITS.values())   # critic b0985538 L1: a --version number under the oldest pin we know, with a commit we do not know, may be a shallow
                              # clone's short count (a clone of 1000 commits says 'build 1000'): it is used, and the start line says so and names MOE_CACHE_LS_BUILD
_LS_BUILD_WARNED = set()


def ls_build(ls, use_env=True):
    """llama-server's build number, None when unknown. Sources, in order (LAUNCHER-1646 + critic b0985538: an unusable or short number no longer means 'oldest'):
    MOE_CACHE_LS_BUILD=N (you name it; use_env=False for the ranking of several servers, which it would flatten); the commit in `--version` when it is a pin CI built
    (KNOWN_LLAMA_COMMITS: it wins over a number that disagrees, a shallow clone counts only the commits it has); the `--version` number ('version: 1.1.0-dev (build 11669,
    commit ...)' or the old 'version: 4567 (abc)') when it is at least LS_BUILD_MIN; the kit's note next to it (PATCHES-moe-cache.txt, 'llama.cpp b13565 + ...').
    Disagreements between them are kept, with the source, for the start line (ls_build_note)."""
    reported, commit, text = None, None, ""
    try:
        r = subprocess.run([ls, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        text = r.stdout + r.stderr
    except Exception:
        text = ""
    m = re.search(r"\(build (\d+)", text) or re.search(r"version:\s*(\d+)\s*\(", text)
    if m:
        reported = int(m.group(1))
    c = re.search(r"commit ([0-9a-f]{7,})", text) or re.search(r"version:\s*\d+\s*\(([0-9a-f]{7,})\)", text)
    commit = c.group(1) if c else None
    env = os.environ.get("MOE_CACHE_LS_BUILD", "").strip()
    picks, conflicts = [], []
    if use_env and env:
        if env.isdigit() and int(env) >= LS_BUILD_MIN:
            picks.append((int(env), "MOE_CACHE_LS_BUILD"))
        elif env not in _LS_BUILD_WARNED:
            _LS_BUILD_WARNED.add(env)
            say(f"moe-cache: MOE_CACHE_LS_BUILD={env}: not understood (a llama.cpp build number of {LS_BUILD_MIN} or more, digits only, for example 12969): ignored", err=True)
    pin = next((v for k, v in KNOWN_LLAMA_COMMITS.items() if commit and (commit.startswith(k) or k.startswith(commit))), None)
    if pin is not None and pin != reported:
        picks.append((pin, f"its commit {commit[:9]} = b{pin}, a llama.cpp pin CI builds"))
    if reported is not None and reported >= LS_BUILD_MIN:
        trusted = pin is not None or reported >= LS_BUILD_TRUST_MIN
        picks.append((reported, "--version" if trusted else "--version, untrusted"))
    tag = llama_base_tag(ls) if ls else ""
    if tag:
        picks.append((int(tag[1:]), "the kit note PATCHES-moe-cache.txt (" + tag + ")"))
    if pin is not None and reported is not None and reported != pin:
        conflicts.append(f"--version reports build {reported}")
    if tag and picks and int(tag[1:]) != picks[0][0]:
        conflicts.append(f"the kit note PATCHES-moe-cache.txt says {tag} (a llama-server swapped into a kit folder?)")
    if picks:
        _LS_BUILD_SRC[ls] = (picks[0][1], reported, commit, conflicts)
        return picks[0][0]
    _LS_BUILD_SRC[ls] = (None, reported, commit, conflicts)
    return None


def ls_build_note(ls):
    """Where llama-server's build number came from, for the plan lines: '' for a trusted `--version` number that nothing contradicts, else e.g.
    ' (build number from its commit 74e7f4465 = b12969, a llama.cpp pin CI builds; --version reports build 38)'; for an unknown build, the reason."""
    src, reported, commit, conflicts = (_LS_BUILD_SRC.get(ls) or (None, None, None, []))
    rep = f"build {reported}" if reported is not None else "no build number"
    hint = "MOE_CACHE_LS_BUILD=N names the build"
    if src == "--version" and not conflicts:
        return ""
    if src == "--version, untrusted":
        return (f" (from --version, build {reported}, commit {commit[:9] if commit else 'not given'}: under b{LS_BUILD_TRUST_MIN}, the oldest pin we know, with a commit we do not know; "
                f"a shallow clone or a source tarball counts only the commits it has; {hint})")
    if src:
        return f" (build number from {src}; " + "; ".join(conflicts or [f"--version reports {rep}"]) + ")"
    if ls in _LS_BUILD_SRC:
        return (f" (--version reports {rep}" + (f", commit {commit[:9]}" if commit else "") + ": not a usable build count (a shallow clone or a source tarball"
                f" counts only the commits it has) and not a pin CI builds; {hint})")
    return ""


KIT_LINE_MAX = 1000      # the kit line's cut (was 200: the line was 172 characters on 12-23, so ~5 more patches would have cut the patch list; critic 8912fa1b)


def llama_patch_line(ls):
    """The one-line note the kit's patched llama.cpp carries next to llama-server (PATCHES-moe-cache.txt, written by tools/bundle_llama_patched.sh), e.g.
    'llama.cpp b13565 + moe-cache patches 0004,0020,0030,0040,0091,0092,0093,0097 built in, switches all off'. None for an official or any other build (no such file)."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(ls)), "PATCHES-moe-cache.txt"), encoding="utf-8", errors="replace") as f:
            line = f.readline().strip()
        return line[:KIT_LINE_MAX] if line.startswith("llama.cpp ") else None
    except Exception:
        return None


def llama_patch_codes(ls):
    """LAUNCHER-1592 (Codex f77b6761 H2): the patch numbers of a kit build, parsed STRICTLY from the whole first line of PATCHES-moe-cache.txt, exactly as tools/bundle_llama_patched.sh writes it:
    "llama.cpp bNNNNN + moe-cache patches 0004,0020,... built in, switches all off" (or, since 12-23, "... switches off except 0108,0111 (on by default)"). Anything else (a partial or odd list, a longer line, duplicates, no such file) is None, and None keeps the
    other-build compute margin. The bundler writes the list from the patch files of the checkout the kit is built from, the same directory tools/apply_llama_patches.sh applies in the same CI run
    Lines 2 and 3 (tools/bundle_llama_patched.sh, checked there against the CI build's own PATCHES-applied.txt): "patch content <16 hex>" = a digest of every patch but 0108, and "patch 0108 content <16 hex>";
    they become the tokens h<hex> and n<hex> beside the numbers (planner/load_record.py: a zero margin needs equal h tokens and the REVIEWED 0108 digest). Residual trust: the digests are of patch files, not of the binary."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(ls)), "PATCHES-moe-cache.txt"), encoding="utf-8", errors="replace") as f:
            line = f.readline().rstrip("\r\n")
            line2 = f.readline().rstrip("\r\n")
            line3 = f.readline().rstrip("\r\n")
    except Exception:
        return None
    m = re.fullmatch(r"llama\.cpp b\d+ \+ moe-cache patches ((?:\d{4},)*\d{4}) built in, switches (?:all off|off except (?:\d{4},)*\d{4} \(on by default\))", line)
    if not m:
        return None
    codes = m.group(1).split(",")
    h = re.fullmatch(r"patch content (?:without the compute-neutral ones )?([0-9a-f]{16})", line2)       # critic-opus-20 M1: the content hash of the other patches (second line)
    if h:
        codes.append("h" + h.group(1))
    n8 = re.fullmatch(r"patch 0108 content ([0-9a-f]{16})", line3)           # Codex ac112b91 (4): the content digest of the compute-neutral patch, third line
    if n8 and "0108" in codes:
        codes.append("n" + n8.group(1))
    return sorted(codes) if len(set(codes)) == len(codes) else None


def llama_base_tag(ls):
    """LAUNCHER-1521: the llama.cpp base tag of a kit build ("b12969", the first line of PATCHES-moe-cache.txt); "" for any other build (no tag, no other-build fallback)."""
    m = re.match(r"llama\.cpp (b\d+)\b", llama_patch_line(ls) or "")
    return m.group(1) if m else ""


def shipped_apis():
    """Backend APIs of the plugin builds that ship with (or were built next to) this launcher."""
    pats = [default_lib(), os.path.join(HERE, "build", "win*", "ggml-moe-cache*.dll"), os.path.join(HERE, "build-*", "ggml-moe-cache*.dll"),
            os.path.join(HERE, "ggml-moe-cache*.dll"), os.path.join(HERE, "..", "ggml-moe-cache*.dll"), os.path.join(HERE, "build-*", "libggml-moe-cache.so")]
    return {a for pat in pats for c in glob.glob(pat) for a in [lib_api(c)] if a}


def find_llama_server(saved=None):
    """Looks for llama-server (the same code for the launcher, check, the picker and the control page). Order: LLAMA_SERVER in the process
    environment; on Windows LLAMA_SERVER as stored in the registry (user, then machine); the control page's saved path; the PATH (process, and on
    Windows the registry's); then every default folder (Windows: C:\\llama*, %USERPROFILE%\\llama*, Downloads\\llama-b*-bin-win-*, the kit; Linux:
    install.sh's build, ~/llama.cpp/build/bin, the kit). An explicit setting that points at a file wins; among the folders the newest build whose
    ggml API a shipped plugin supports wins. One exception to "the PATH comes before the folders": a PATH llama-server whose ggml API no shipped plugin
    supports, or whose API cannot be read (the distro's, API 2, next to a kit that ships the API 3 plugin and a bundled llama.cpp) gives way to a default-folder one that has a supported
    API, with a note (v0.3.6-beta2 smoke test: `check` failed on /usr/bin/llama-server and advised another download); with no supported one anywhere the
    PATH one stays, as before. Returns {"path", "source", "build", "api", "others", "looked", "note"}; "path" is None when nothing was found."""
    looked = []
    res = {"path": None, "source": None, "build": None, "api": None, "others": [], "looked": looked, "note": None}
    def hit(path, source):
        res.update(path=path, source=source, api=ls_api(path) if os.path.isabs(path) else None)
        return res
    def folder_candidates():
        found = []
        for d in llama_search_dirs():
            r = next((os.path.join(d, x, llama_exe()) for x in ("", "bin", os.path.join("build", "bin"), os.path.join("build", "bin", "Release"))
                      if os.path.isfile(os.path.join(d, x, llama_exe()))), None)
            looked.append(f"folder {d}: " + ("found" if r else "no llama-server"))
            if r and os.path.abspath(r) not in found:
                found.append(os.path.abspath(r))
        return found
    def supported_folder_instead(found_path, label):
        """A default-folder llama-server with a supported API to use instead of the PATH one at found_path (None: keep the PATH one)."""
        apis, api = shipped_apis(), ls_api(found_path)
        if not apis or api in apis:           # LAUNCHER-689: an API that cannot be read (None) is not a supported one: a known-good kit server beats it
            return None
        found = folder_candidates()
        good = [c for c in found if ls_api(c) in apis]
        if not good:
            return None
        best = max(good, key=lambda c: (ls_build(c, use_env=False) or 0, os.path.getmtime(c)))
        hit(best, "a default folder")
        res["build"] = ls_build(best)
        res["others"] = [c for c in found if c != best]
        kit = os.path.abspath(best).startswith(os.path.abspath(HERE) + os.sep)
        res["note"] = (f"{label} llama-server (ggml API {api or 'unreadable'}) skipped: no shipped plugin for it; using "
                       + ("the kit's bundled llama-server" if kit else best) + f" (API {res['api']})")
        looked.append(res["note"])
        return res
    explicit = [("LLAMA_SERVER", os.environ.get("LLAMA_SERVER"))] + [("LLAMA_SERVER in " + w, v) for w, v in win_registry_env("LLAMA_SERVER")]
    explicit.append(("the control page's saved path", saved if saved is not None else saved_llama_server()))
    for src, v in explicit:
        if v:
            r = resolve_llama_server(v) or shutil.which(v)
            looked.append(f"{src}: {v}" + ("" if r else " (no llama-server there)"))
            if r:
                return hit(r, src)
        else:
            looked.append(f"{src}: not set")
    w = shutil.which("llama-server")
    looked.append("PATH: " + ("llama-server" if w else "not on it"))
    if w:
        w = os.path.abspath(w)                # an absolute path, so the one checked is the one started (not whatever "llama-server" means later)
        return supported_folder_instead(w, "PATH") or hit(w, "PATH")
    if WINDOWS:
        for where, v in win_registry_env("PATH"):
            for d in v.split(";"):
                r = resolve_llama_server(d) if d and os.path.isdir(d) and os.path.isfile(os.path.join(d, llama_exe())) else None
                if r:
                    looked.append(f"PATH in {where}: {d}")
                    return supported_folder_instead(r, "PATH in " + where) or hit(r, "PATH in " + where)
        looked.append("PATH in the registry: not on it")
    found = folder_candidates()
    if found:
        apis = shipped_apis()
        def rank(c):
            api = ls_api(c)
            return (2 if (not apis or api in apis) and api else 1 if api is None else 0, ls_build(c, use_env=False) or 0, os.path.getmtime(c))
        best = max(found, key=rank) if len(found) > 1 else found[0]
        hit(best, "a default folder")
        res["build"] = ls_build(best)
        res["others"] = [c for c in found if c != best]
    return res


def llama_candidates():
    """LAUNCHER-1224 follow-up: every llama-server installed where the launcher looks (the kit's own bundled or patched one first, then the default folders, then the PATH),
    as absolute paths, each once."""
    out = []
    dirs = llama_search_dirs()
    kit = [d for d in dirs if os.path.abspath(d) == os.path.abspath(HERE) or os.path.abspath(d).startswith(os.path.abspath(HERE) + os.sep)]
    for d in kit + [d for d in dirs if d not in kit]:
        for x in ("", "bin", os.path.join("build", "bin"), os.path.join("build", "bin", "Release")):
            c = os.path.abspath(os.path.join(d, x, llama_exe()))
            if os.path.isfile(c) and c not in out:
                out.append(c)
    w = shutil.which("llama-server")
    if w and os.path.abspath(w) not in out:
        out.append(os.path.abspath(w))
    return out


def planner_path():
    """Idea 28: the planner import path, inserted only when missing — every stage used to do its own sys.path.insert, so a long-lived process's sys.path grew one duplicate entry per stage."""
    p = os.path.join(HERE, "planner")
    if p not in sys.path:
        sys.path.insert(0, p)
    return p


def default_llama_server(refresh=False):
    """llama-server when --llama-server is not given (see find_llama_server; kept per process, refresh=True looks again). When nothing is found:
    LLAMA_SERVER as set, else plain "llama-server" (the callers then say it is missing and where this looked: ls_looked())."""
    if refresh or "done" not in _LS:
        _LS.clear()
        _LS.update(find_llama_server(), done=True)
    return _LS["path"] or os.environ.get("LLAMA_SERVER") or "llama-server"


def ls_looked():
    default_llama_server()
    return "; ".join(_LS.get("looked") or [])


def ls_found_line(ls):
    """One log line saying which llama-server was found by the search (None when it came from --llama-server or LLAMA_SERVER)."""
    default_llama_server()
    if _LS.get("path") != ls or _LS.get("source") in (None, "LLAMA_SERVER"):
        return None
    return (f"moe-cache: llama-server: {which(ls) if ls != 'llama-server' else ls} (found by {_LS['source']}"
            + (f", build b{_LS['build']}" if _LS.get("build") else "") + (f", ggml API {_LS['api']}" if _LS.get("api") else "")
            + (f"; also found, not used: {', '.join(_LS['others'])}" if _LS.get("others") else "") + (f"; {_LS['note']}" if _LS.get("note") else "") + ")")


def model_compat_stage(a, ls, model, argv=()):
    """LAUNCHER-1618: verify that the picked llama-server knows the model's general.architecture and tokenizer.ggml.pre.
    When an auto-found server (e.g. an older distro binary on PATH) lacks them, prefer a compatible installed/kit server;
    otherwise print a clear warning before llama-server fails at load."""
    try:
        planner_path()
        import gguf_plan as gp
        meta = gp.read_meta(gp.shards(model)[0])
        arch = meta.get("general.architecture") or ""
        pretok = meta.get("tokenizer.ggml.pre") or ""
    except Exception:
        return ls
    if not arch and not pretok:
        return ls
    ls_path = which(ls)
    missing = server_missing_model_features(ls_path, arch, pretok, ldd_fn=ldd)
    if not missing:
        return ls
    what = " and ".join(missing)
    explicit_ls = (any(x == "--llama-server" or x.startswith("--llama-server=") for x in (argv or ()))
                   or (_LS.get("path") == ls and _LS.get("source") in ("LLAMA_SERVER", "LLAMA_SERVER in user", "LLAMA_SERVER in machine", "the control page's saved path")))
    if not explicit_ls:
        cur = os.path.realpath(ls_path) if os.path.exists(ls_path) else ls_path
        compat = [c for c in llama_candidates() if os.path.realpath(c) != cur and server_missing_model_features(c, arch, pretok, ldd_fn=ldd) == []]
        if compat:
            apis = shipped_apis()
            def rank(c):
                api = ls_api(c)
                return (2 if (not apis or api in apis) and api else 1 if api is None else 0, ls_build(c, use_env=False) or 0, os.path.getmtime(c))
            better = max(compat, key=rank) if len(compat) > 1 else compat[0]
            a.llama_server = better
            say(f"moe-cache: {ls_path} does not support this model's {what}; using {better} instead (--llama-server forces a specific binary)")
            return better
    say(f"moe-cache: WARNING: {ls_path} does not appear to support this model's {what} and may fail to load it; update llama.cpp or pass --llama-server PATH to a newer build", err=True)
    return ls


# ---- how a llama-server loads the plugin ----

_LDD_MEMO = {}          # PACKAGING-027: path -> (time, ldd output); one launch asks three times, a long-lived control page asks again later
LDD_MEMO_SECONDS = 30


def ldd(path):
    if WINDOWS:
        return ""
    key, now = which(path), time.time()
    hit = _LDD_MEMO.get(key)
    if hit and now - hit[0] < LDD_MEMO_SECONDS:
        return hit[1]
    try:
        out = subprocess.run(["ldd", key], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20).stdout
    except Exception:
        return ""
    _LDD_MEMO[key] = (now, out)
    return out


def ls_fingerprint(ls):
    """What makes a llama-server's `--help` text change: the binary and the ggml/llama libraries it loads (the files next to it, and the ones ldd names).
    A list of [path, mtime_ns, size]; None when the binary cannot be found (a test's fake path: nothing is cached)."""
    try:
        exe = os.path.realpath(which(ls))
        files = [exe]
        d = os.path.dirname(exe)
        files += [os.path.join(d, f) for f in sorted(os.listdir(d)) if re.match(r"(lib)?(ggml|llama)", f)]
        for line in ldd(ls).splitlines():
            m = re.search(r"=>\s*(\S*(?:ggml|llama)\S*)", line)
            if m:
                files.append(os.path.realpath(m.group(1)))
        out = []
        for f in dict.fromkeys(files):
            st = os.stat(f)
            out.append([f, st.st_mtime_ns, st.st_size])
        return out
    except (OSError, TypeError):
        return None


def ls_help(ls, run=None):
    """The text of `llama-server --help` (starting it costs 0.3 s, a third of a dry-run launch), remembered in CACHE_DIR/probe-cache.json
    while the binary and its libraries are unchanged (PACKAGING-027). `run` replaces subprocess.run (tests, Machine.run); see can_use_disk for which runners use the file."""
    fp = ls_fingerprint(ls)
    path = os.path.join(CACHE_DIR, PROBE_CACHE_NAME)
    # critic F1 on 0fec64fd: the launcher's own calls pass machine.run, so "run is None" alone switched the cache off on every real start. The disk cache
    # is used for no runner, for the real Machine.run (subclasses that do not replace run), and for any runner when CACHE_DIR is not the default folder;
    # another runner (a test stub) never reads or writes the user's default cache (LAUNCHER-1615). help_cacheable() still refuses stub texts.
    real_run = run is None or getattr(run, "__func__", None) is Machine.run
    can_use_disk = real_run or (os.path.realpath(CACHE_DIR) != os.path.realpath(DEFAULT_CACHE_DIR))
    data = {}
    if fp and can_use_disk:
        try:
            data = json.load(open(path, encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        hit = data.get(fp[0][0])
        if isinstance(hit, dict) and hit.get("fp") == fp and help_cacheable(hit.get("help")):
            return hit["help"]
    res = (run or subprocess.run)([ls, "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    text = res.stdout
    ok = getattr(res, "returncode", 0) in (0, None)      # critic 0c0c8e32: a failed run (crash, missing library) may print part of the help: used now, never remembered
    if fp and ok and can_use_disk and help_cacheable(text):
        data[fp[0][0]] = {"fp": fp, "help": text}
        for old in list(data)[:-PROBE_CACHE_KEEP]:
            del data[old]
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, path)
        except OSError:
            pass
    return text if ok else FailedHelp(text)


SYSTEM_LIB_DIRS = ("/usr/lib", "/lib", "/usr/lib64", "/lib64", "/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu", "/usr/local/lib")


def load_env(ls, lib, method="auto"):
    """Environment that makes this llama-server load the plugin, and the method used.
    preload: llama-server links its backends directly (distro packages): LD_PRELOAD.  path: backends are separate files (official releases): GGML_BACKEND_PATH."""
    deps = ldd(ls)
    if not WINDOWS and "libggml-base" not in deps:
        say(f"warning: {which(ls)} does not use shared ggml libraries, the plugin cannot be loaded into it (build llama.cpp with BUILD_SHARED_LIBS=ON)", err=True)
    if method == "auto":
        method = "preload" if (not WINDOWS and "libggml-cpu" in deps) else "path"
    if method == "preload":
        if WINDOWS:
            raise SystemExit("--load-method preload does not exist on Windows (use path)")
        env = [("LD_PRELOAD", lib), ("MOE_CACHE_PRELOAD", "1")]
        # The plugin's own libggml-base (DT_NEEDED, RUNPATH of the build machine, usually /usr/lib) is loaded first because LD_PRELOAD comes first, and then the server's llama
        # library binds its ggml symbols to that copy, not to the libggml-base next to llama-server: a libggml-base 0.29 under the server's own 0.25 libggml/cpu/cuda, an ABI mix (distro llama-server with its own
        # /usr/lib/llama.cpp-cuda copy 0.25 against /usr/lib 0.29: SIGSEGV, exit 139, 2026-11-23). Put the directory of the server's own libggml-base first on the loader path.
        d = server_ggml_dir(deps)
        if d and d not in SYSTEM_LIB_DIRS:      # a system dir is searched anyway and would only shadow the RUNPATH of cuda/rocm libs (critic 2026-11-23)
            env.append(("LD_LIBRARY_PATH", d + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")))
        return env, method
    if method == "path":
        return [("GGML_BACKEND_PATH", lib)], method
    raise SystemExit(f"unknown load method: {method} (use auto, preload or path)")


GGML_API_OF = {(0, 24): "2", (0, 25): "2", (0, 26): "3", (0, 27): "3", (1, 0): "4", (1, 1): "4", (1, 2): "4", (1, 3): "4"}   # "4" = plugin build with the ggml 1.x headers (GGML_API=4; backend API is still 3, but op numbers moved at 1.0; 1.1 = b12931, b12969: only appends an op; 1.2 and 1.3 = b13565: backend API still 3, op enum unchanged, appends GGML_TYPE_PTQ1_0, PATCH-1336)


def ggml_api_of(major, minor):
    """Backend API of a ggml version. Newer 0.x versions than the table keep API 3 until ggml bumps GGML_BACKEND_API_VERSION (0.28 = llama.cpp
    b11966+ did not): without this, b11966 got no plugin match and `check` said the DLL was missing (task Q). The plugin's own start-up layout
    check still refuses a ggml whose ops really changed."""
    if (major, minor) in GGML_API_OF:
        return GGML_API_OF[(major, minor)]
    if major == 0:
        return "3" if minor > 27 else None
    return None            # ggml 1.0 and 1.1 are in the table; later 1.x are added when one is tested (a stray "1.2.3" string in a DLL must not pick a plugin build)


def ggml_api_in_dll(data):
    """Backend API from the bytes of ggml-base.dll. ggml's version string ("0.27.0") sits next to its commit string (hex digits or "unknown"), so a
    version followed by one of those wins over any other version-looking string in the file (a stray "0.30.1" from a library must not pick API 3 for a
    ggml 0.25). Without such a pair: the highest known version in the file. None when there is no usable version."""
    found = []
    for m in re.finditer(rb"\x00(\d+)\.(\d+)\.(\d+)(?=\x00((?:[0-9a-fA-F]{7,40}|unknown)\x00)?)", data):
        v = (int(m.group(1)), int(m.group(2)))
        if ggml_api_of(*v):
            found.append((v, m.group(4) is not None))
    for v, anchored in found:
        if anchored:
            return ggml_api_of(*v)
    return ggml_api_of(*max(v for v, _ in found)) if found else None


def _file_id(p):
    """(mtime_ns, size) of a file for memo keys; None when it cannot be stat'd."""
    try:
        st = os.stat(p)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


_LS_API_CACHE, _LIB_API_CACHE = {}, {}       # (resolved path, mtime, size) -> answer; ls_api runs ldd (a process) and lib_api reads the whole library, several times per launch.
# ls_api is keyed on llama-server's own file only: a libggml-base swapped underneath an unchanged llama-server is not noticed until the launcher restarts (finding the library needs ldd, which is what the memo avoids)


def ls_api(ls):
    """Backend API of the ggml this llama-server uses, from its libggml-base version (0.24-0.25 -> 2, 0.26 and newer -> 3); None when unknown."""
    key = (ls, _file_id(ls))
    if key in _LS_API_CACHE:
        return _LS_API_CACHE[key]
    api = _ls_api(ls)
    _LS_API_CACHE[key] = api
    return api


def _ls_api(ls):
    if WINDOWS:
        # no ldd there (the warning never fired on the Claw): ggml-base.dll next to llama-server.exe holds its version as a plain string ("0.27.0")
        try:
            return ggml_api_in_dll(open(os.path.join(os.path.dirname(which(ls)), "ggml-base.dll"), "rb").read())
        except (OSError, TypeError):
            pass
        return None
    for line in ldd(ls).splitlines():
        if "libggml-base" in line and "=>" in line:
            path = line.split("=>")[1].split()[0]
            m = re.search(r"(\d+)\.(\d+)\.(\d+)", os.path.basename(os.path.realpath(path)))
            if m:
                v = (int(m.group(1)), int(m.group(2)))
                return ggml_api_of(*v)
    return None


def lib_api(lib):
    """API a plugin build was made for (a plain string inside the library); None for builds from before 0.2.3."""
    key = (lib, _file_id(lib))
    if key in _LIB_API_CACHE:
        return _LIB_API_CACHE[key]
    try:
        m = re.search(rb"moe-cache-api=(\d+)", open(lib, "rb").read())
        api = m.group(1).decode() if m else None
    except OSError:
        api = None
    _LIB_API_CACHE[key] = api
    return api


def default_lib():
    return os.path.join(HERE, "build", "win", "ggml-moe-cache.dll") if WINDOWS else os.path.join(HERE, "build", "libggml-moe-cache.so")


_BLOCK_CAP_CACHE = {}


def lib_has_block_cap(lib):
    """LAUNCHER-1303 (c): True when this plugin library reads MOE_CACHE_GPU_BLOCK_CAP_MIB (the name is a plain string inside the binary); False when it is missing,
    unreadable or older. Read once per file."""
    key = (lib, _file_id(lib))
    if key not in _BLOCK_CAP_CACHE:
        try:
            with open(lib, "rb") as f:
                _BLOCK_CAP_CACHE[key] = b"MOE_CACHE_GPU_BLOCK_CAP_MIB" in f.read()
        except (OSError, TypeError):
            _BLOCK_CAP_CACHE[key] = False
    return _BLOCK_CAP_CACHE[key]


_SCALE_PACK_CACHE = {}


def lib_has_scale_pack(lib):
    """ENGINE-1652 (S7): True when this plugin library packs per-expert expert scales correctly on its GPU paths; it then carries the plain string
    `expert_scales=packed2` (its start-up line; critic 0c7b64ee E7: "packed2" = the scales packed on the GPU paths AND the CPU executor refusing scaled
    nodes; an older "expert_scales=packed" build lacks the second, so it is not taken as fixed). The guard switches itself off for such a library. False when missing,
    unreadable or older. Read once per file."""
    key = (lib, _file_id(lib))
    if key not in _SCALE_PACK_CACHE:
        try:
            with open(lib, "rb") as f:
                _SCALE_PACK_CACHE[key] = b"expert_scales=packed2" in f.read()
        except (OSError, TypeError):
            _SCALE_PACK_CACHE[key] = False
    return _SCALE_PACK_CACHE[key]


def lib_exec_scales_applied(lib):
    """ENGINE-1652 2.1 (critic e6b7fc42 F1): True when this plugin library's CPU executor applies per-expert weight scales itself; it then carries the plain
    string `exec_scales=applied` (its start-up line). An older packed2 build lacks it: its executor leaves the scaled layers to llama.cpp. False when missing,
    unreadable or older. Read once per file (same cache as lib_has_scale_pack, keyed by the marker)."""
    key = (lib, _file_id(lib), "exec_scales=applied")
    if key not in _SCALE_PACK_CACHE:
        try:
            with open(lib, "rb") as f:
                _SCALE_PACK_CACHE[key] = b"exec_scales=applied" in f.read()
        except (OSError, TypeError):
            _SCALE_PACK_CACHE[key] = False
    return _SCALE_PACK_CACHE[key]


def pick_lib(ls):
    """The plugin build in build*/ that matches the server's ggml, else the default build."""
    want = ls_api(ls)
    if want:
        if os.path.isfile(default_lib()) and lib_api(default_lib()) == want:
            return default_lib()
        # several builds for this API (old test builds, too): the newest one, which is the most likely to match the code
        if WINDOWS:   # build.sh --windows: build/win (API 2), build/win-api3 or BUILD_DIR; the windows-kit has ggml-moe-cache-api2.dll / -api3.dll next to moe_cache.py
            pats = [os.path.join(HERE, "build", "win*", "ggml-moe-cache*.dll"), os.path.join(HERE, "build-*", "ggml-moe-cache*.dll"),
                    os.path.join(HERE, "ggml-moe-cache*.dll"), os.path.join(HERE, "..", "ggml-moe-cache*.dll")]
        else:
            pats = [os.path.join(HERE, "build-*", "libggml-moe-cache.so")]
        found = [c for pat in pats for c in glob.glob(pat) if lib_api(c) == want]
        if found:
            return max(found, key=os.path.getmtime)
    return default_lib()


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
        return "moe-cache: loading the model (size unknown); a first load of a big model can take minutes, the server prints when it is ready"
    if fsclass == "share":
        return f"moe-cache: loading {gb:.1f} GB from a network share or another file system that is not a local drive; the time depends on the network and its server (no estimate), the server prints when it is ready"
    if kind == "HDD":
        lo, hi = max(1, round(gb / HDD_LOAD_GBS[1])), max(2, round(gb / HDD_LOAD_GBS[0]))
        return (f"moe-cache: loading {gb:.1f} GB from what the system reports as a hard disk, about {lo}-{hi} s on a cold start (assumed {HDD_LOAD_GBS[0]}-{HDD_LOAD_GBS[1]} GB/s, not measured; "
                f"less when the file is already cached); the server prints when it is ready")
    lo, hi = max(1, round(gb / 3.0)), max(2, round(gb / 0.5))
    unk = "" if kind == "SSD" or fsclass == "memory" else "; the type of this drive is not known, the range assumes an SSD"
    return (f"moe-cache: loading {gb:.1f} GB, about {lo}-{hi} s on a cold start (assumed 0.5-3 GB/s, not measured: fast NVMe to SATA SSD{unk}; "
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
    """True for the plugin's lines that say it is not caching (setup failed, MOE_CACHE_DISABLE, wrong backend API); its other "refused" lines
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
        return (f"moe-cache: prompt cache {cram} MiB cannot hold a conversation of this model (a short one already needs about "
                f"{conv_state_mib_ckpt(parts, 1000, min(max_ckpt, CKPT_PER_PROMPT)):.0f} MiB): conversations are not kept. -- --cache-ram MiB changes it")
    k = lambda t: "the whole context" if t >= int(ctx) else f"about {t // 1000}k tokens"
    both = f"{k(one)} for one long chat prompt, {k(chat)} for a long chat of many turns" if chat < one - 999 else k(one)
    ck = (f"; each saved conversation also carries its checkpoints, about {parts[0]:.0f} MiB each, up to {max_ckpt}" if parts[0] >= 1 and max_ckpt > 0 else "")
    later = ("(llama-server skips them; with patch 0111 one stays in the KV cache while its slot is idle and the cells are not needed, else it is processed "
             "again when it comes back)") if keep_idle else "(llama-server skips them, and they are processed again when they come back)"
    return (f"moe-cache: prompt cache {cram} MiB holds a conversation of {both} (estimates from the model's header{ck}); longer ones are not kept "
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


def dedicated_for(name, ded):
    """DOCS-058 item 19: dedicated VRAM of the adapter `name` that llama.cpp lists, from win_dedicated_vram()'s {registry name: bytes}. Exact name first;
    otherwise the registry name and the listed name may differ in trademark signs, case or a suffix (the Vulkan name can carry the driver), so a name
    contained in the other (after dropping (R), (TM), (C) and extra blanks, at least 8 letters) counts, and the largest match wins. -1 = not found."""
    def norm(t):
        t = re.sub(r"\((?:r|tm|c)\)|[\u00ae\u2122\u00a9]", "", t, flags=re.I)
        return re.sub(r"\s+", " ", t).strip().lower()
    if name in ded:
        return ded[name]
    n = norm(name)
    hits = [v for k, v in ded.items() if len(norm(k)) >= 8 and len(n) >= 8 and (norm(k) in n or n in norm(k))]
    return max(hits) if hits else -1


def dedicated_vram_of(name, ded):
    """Dedicated VRAM in bytes of the adapter `name` (as llama.cpp lists it) from win_dedicated_vram()'s {registry name: bytes}, matched like pick_gpu_full does (dedicated_for: the
    two names may differ in trademark signs, case or a driver suffix); None when the adapter is not in the registry list (LAUNCHER-991 review: the integrated-GPU checks looked the
    name up exactly, so 'AMD Radeon Graphics (RADV ...)' was not found and an iGPU's shared RAM was planned as VRAM)."""
    d = dedicated_for(name, ded or {})
    return None if d == -1 else d


def pick_gpu(listing):
    g = pick_gpu_full(listing)
    return g[:3] if g else None


def pick_gpu_full(listing):
    """(device, name, free MiB, total MiB) of the GPU llama.cpp will use, from `llama-server --list-devices` output; None without a GPU.
    llama.cpp skips an integrated GPU when a discrete one exists, but --list-devices lists both (on a Ryzen 7000 desktop the built-in Radeon
    comes first and reports shared RAM as its memory). Windows: the adapter with the most dedicated VRAM in the registry wins; else the most free memory."""
    devs = [d for d in re.findall(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL|Metal)\d*): (.+?) \((\d+) MiB, (\d+) MiB free\)", listing, re.M) if int(d[3]) <= int(d[2])]      # LAUNCHER-1519: free above total is no figure
    if not devs:
        m = re.search(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL|Metal)\d*): (.+)$", listing, re.M)     # a device line without memory figures
        return (m.group(1), m.group(2).strip(), 0, 0) if m else None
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
    out = subprocess.run([ls, "--list-devices"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
                         env=dict(os.environ, **dict(sycl_sysman_env(ls)), **env))
    return out.returncode, out.stdout + out.stderr


def list_devices(ls, ttl=60.0):
    """ the `--list-devices` text of this llama-server, memoized for `ttl` seconds: one spawn per launch instead of one per stage.
    A failed or empty run is not cached: a server still unpacking may answer nothing once and fine the next time."""
    hit = _LIST_DEVICES_CACHE.get(ls)
    now = time.time()
    if hit and now - hit[0] < ttl:
        return hit[1]
    try:
        out = subprocess.run([ls, "--list-devices"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
                             env=dict(os.environ, **dict(sycl_sysman_env(ls))))
        text = out.stdout + out.stderr
        _LIST_DEVICES_STDOUT[ls] = (text, out.stdout)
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
    return (f"moe-cache: note: `{os.path.basename(ls)} --list-devices` listed the devices and then crashed while exiting ({code}). The list is complete and is used for the plan's device choice (the Linux GPU-memory fallback is stricter and ignores a list from a probe that did not exit with 0); the crash is after it, in the "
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
            for line in open("/proc/cpuinfo"):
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
        say_once("physical_cores", f"moe-cache: {WIN_GROUPS_NOTE}; the thread count assumes {n} physical cores (half of the {os.cpu_count() or 2} logical CPUs), -t N in the server arguments sets it")
        return n
    say_once("physical_cores", f"moe-cache: the CPU's core count could not be read: assuming {n} physical cores (half of the {os.cpu_count() or 2} logical CPUs; hyper-threading is the common case), so the thread count may be off (-t N in the server arguments sets it)")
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
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def ram_gib(ram_gb):
    """--ram is GB (1e9 bytes, as the Windows job limit and mem_for_server use it); the plugin's MOE_CACHE_RAM_GIB and the planner's --ram-gib are GiB.
    PC 2026-10-27: passing --ram 20 unchanged planned 21.5 GB under a 20 GB job limit, the commit failed (error 1455) and the server died."""
    return f"{float(ram_gb) * 1e9 / 2**30:.3f}"


C_SPACE = " \t\n\v\f\r"      # C isspace(): what the plugin trims


def c_atoi(v):
    """C atoi(), as the plugin reads a count: leading blanks, a sign, the digits there are; no digits = 0."""
    m = re.match(r"[ \t\n\v\f\r]*([+-]?[0-9]+)", str(v))
    return int(m.group(1)) if m else 0


def plugin_flag_value(v, default):
    """src/mc_env.h flag_value as the plugin reads a MOE_CACHE_* boolean (TRAPS-D): blank = default; off / false / no = off; on / true / yes = on; a whole number is on when above 0;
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
    """MOE_CACHE_WIN_VIEW / MOE_CACHE_LINUX_VIEW as the plugin reads them (src/mc_env.h view_value): on unless the value says off (0 / off / false / no, any case)."""
    return plugin_flag_value(v, True)


def pack_wanted(v):
    """MOE_CACHE_PACK as the plugin reads it (src/mc_env.h pack_value): unset, blank or off (0 / off / false / no, a number <= 0) = no pack."""
    return bool((v or "").strip(C_SPACE)) and plugin_flag_value(v, True)


def prompt_offload_wanted(v):
    """MOE_CACHE_PROMPT_OFFLOAD as the plugin reads it (src/mc_prompt_offload.h threshold, mcenv::is_off_word): unset, blank, 0 / off / false / no (any case) = off."""
    return (v or "").strip(C_SPACE).lower() not in ("", "0", "off", "false", "no")


def env_ram_gib(env=None):
    """The user's MOE_CACHE_RAM_GIB when the plugin can read it (a number of GiB, 0 to 1048576; src/mc_common.inl parse_gib), else None with one warning:
    a typo must not switch the launcher's RAM sizing off while the plugin ignores the value too (TOOLS-1419)."""
    v = (os.environ if env is None else env).get("MOE_CACHE_RAM_GIB")
    if v is None or v == "":
        return None
    try:
        leading_number(v, 1048576)
        return v
    except ValueError:
        say_once("ram_gib_typo", f"moe-cache: MOE_CACHE_RAM_GIB={v!r} is not a number of GiB: ignored (as the plugin ignores it)")
        return None


def leading_number(v, hi=1e9):
    """LAUNCHER-005 (A3-22, redone 2026-11-16): the number a MOE_CACHE_MAX_RAM_GB text means, the way the plugin's mcargs::parse_number reads it: ALL of the text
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
    Windows does not run out of memory and Linux does not OOM; MOE_CACHE_MAX_RAM_GB (decimal GB; --max-ram sets it) overrides, 0 = no cap.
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
            say(f"moe-cache: MOE_CACHE_MAX_RAM_GB={v!r} is not a number of GB: the default cap is used", err=True)
    total = mem_total()
    if not total:
        return None
    keep = max(4 * 2**30, total / 8)
    return total - keep if total > keep else total / 2


def mem_for_server(ram_gb):
    """Bytes the server may use: --ram (GB), else the cgroup limit, else available RAM; never above mem_cap(); None when unknown."""
    cap = mem_cap()
    v = _mem_for_server(ram_gb)
    return min(v, cap) if v and cap else (v or cap)


def mem_available_now():
    """Bytes of RAM the system has free now (Windows: ullAvailPhys; Linux: MemAvailable), never the cgroup limit; None when unknown."""
    if WINDOWS:
        return win_memory()[1]
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024.0
    except (OSError, ValueError):
        pass
    return None


def cgroup_mem_limit(proc_cgroup="/proc/self/cgroup", root="/sys/fs/cgroup"):
    """Smallest memory limit in bytes of this process's cgroup AND its parents (a limit set on a systemd slice or a docker parent applies to a leaf that
    says "max"), cgroup v2 memory.max and memory.high (systemd's MemoryMax and MemoryHigh; SERVER-005: the cache is sized to stay below the soft limit too, or
    the kernel starts reclaiming it), cgroup v1 memory.limit_in_bytes; None when nothing limits it. The paths are arguments for tests/cgroup_test.py."""
    try:
        lines = open(proc_cgroup).read().strip().splitlines()
    except OSError:
        return None
    best = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        hier, ctrl, rel = parts
        if hier == "0" and ctrl == "":
            base, names = root, ("memory.max", "memory.high")
        elif "memory" in ctrl.split(","):
            base, names = os.path.join(root, "memory"), ("memory.limit_in_bytes",)
        else:
            continue
        d = rel or "/"
        while True:
            for name in names:
                try:
                    v = open(os.path.join(base, d.lstrip("/"), name)).read().strip()
                except OSError:
                    v = ""
                if v.isdigit() and int(v) < 2**60:            # v1 says 9223372036854771712 for "no limit"; "max" is not a number
                    best = int(v) if best is None else min(best, int(v))
            if d in ("/", ""):
                break
            d = os.path.dirname(d.rstrip("/")) or "/"
    return best


def _mem_for_server(ram_gb):
    if ram_gb:
        return float(ram_gb) * 1e9
    if WINDOWS:
        return win_memory()[1]      # found on the MSI Claw: /proc does not exist there, so stock-vs-plugin could not be decided without --ram
    lim = cgroup_mem_limit()
    if lim:
        return float(lim)
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024.0
    except (OSError, ValueError):
        pass
    return None


def parse_cpus(text):
    out = []
    for part in text.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def split_equals_flags(extra):
    """Review finding 1/2: the checks on the flags after `--` (arg_after, -ngl, --cache-ram, --host ...) compare whole tokens, so `--host=0.0.0.0` was invisible to them
    (the bind gate and the forced API key were skipped). Splits `--name=value` (long flags only) into `--name value`, once, where the arguments after `--` are read;
    every later check and the command llama-server gets then see one form. Short flags (-c=1) are left alone. Known limit: a VALUE that itself looks like `--name=text` (e.g. `-r "--stop=1"`) would be split too; llama.cpp takes such a value only after its flag, which is rare. Same for a bare VALUE token like `--alias --my_model`: its `_` is also rewritten to `-` here, which llama.cpp never does to values (critic N1)."""
    out = []
    for x in extra:
        m = re.match(r"^(--[A-Za-z][A-Za-z0-9_-]*)=(.*)$", x, re.S)
        if m:
            out += [m.group(1).replace("_", "-"), m.group(2)]
        elif re.match(r"^--[A-Za-z][A-Za-z0-9_-]*$", x):
            out.append(x.replace("_", "-"))      # LAUNCHER-1692 (outside review): llama.cpp's arg parser turns every "_" of a "--" argument into "-" (common/arg.cpp, std::replace), so --override_tensor IS --override-tensor: every check here must see the one spelling
        else:
            out.append(x)
    return out


def flag_positions(args):
    """The indexes of args that are flags or words, not the value of a llama-server flag before them (LAUNCHER-1464 follow-up, R22): in
    `--alias -c 8192` the -c is --alias's value. A flag of LLAMA_VALUE_FLAGS takes the next token whatever it looks like, as llama.cpp does."""
    out, skip = set(), False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        out.add(i)
        skip = a in LLAMA_VALUE_FLAGS
    return out


def arg_after(args, *names):
    """The value of the last of these flags in args: `-ub 512`, or for a long name also `--ubatch-size=512` (llama.cpp takes both; DeepSeek ab0493e3 item 5)."""
    v = None
    pos = flag_positions(args)
    for i, a in enumerate(args):
        if a in names and i + 1 < len(args) and i in pos:
            v = args[i + 1]
        elif isinstance(a, str) and a.startswith("--") and "=" in a and a.split("=", 1)[0] in names:
            v = a.split("=", 1)[1]
    return v


# ---- MTP decisions: bin/moe_cache_draft.py (CLEANUP-812 part 2); the moved functions this file calls keep a thin wrapper here ----

def draft_memory_line(tuned):
    return _draft_mod().draft_memory_line(tuned)


def draft_ub_of(args, ls=None):
    return _draft_mod().draft_ub_of(args, ls)


def draft_ub_zero_source(extra=()):
    return _draft_mod().draft_ub_zero_source(extra)


def mtp_args(want, agent, ls, model, extra, exact=False, dense=None, tier=False, stock=False):
    return _draft_mod().mtp_args(want, agent, ls, model, extra, exact, dense, tier, stock)


def mtp_forecast(ctx, dense=False, layers_lost=0, ram_gib_off=0.0, ram_gib_on=0.0, weights_gib=0.0):
    return _draft_mod().mtp_forecast(ctx, dense, layers_lost, ram_gib_off, ram_gib_on, weights_gib)


def mtp_forecast_line(fc, ctx, dense):
    return _draft_mod().mtp_forecast_line(fc, ctx, dense)


def mtp_forecast_moe(ctx, t_on, t_off):
    return _draft_mod().mtp_forecast_moe(ctx, t_on, t_off)


def mtp_off_advice(cmd, env=None, launcher_added=False):
    return _draft_mod().mtp_off_advice(cmd, env, launcher_added)


def mtp_sidecar(model):
    return _draft_mod().mtp_sidecar(model)


def mtp_sidecar_planned(want, model, extra, exact):
    return _draft_mod().mtp_sidecar_planned(want, model, extra, exact)


def mtp_will_run(a, ls, model, extra, dense=False):
    return _draft_mod().mtp_will_run(a, ls, model, extra, dense)


def server_has_draft_ub(ls):
    return _draft_mod().server_has_draft_ub(ls)


def user_draft_spec(a, extra, model, ls=None):
    return _draft_mod().user_draft_spec(a, extra, model, ls)


def bind_host(extra):
    """SECURITY-1231: the address llama-server will listen on: --host after `--` (the command line wins in llama-server), else LLAMA_ARG_HOST from the environment, else "" (its own default 127.0.0.1)."""
    return arg_after(extra, "--host") or os.environ.get("LLAMA_ARG_HOST", "").strip()


def bind_host_source(extra):
    """Where bind_host() took its value from, for the messages (R19: say the source)."""
    return "--host" if arg_after(extra, "--host") else "LLAMA_ARG_HOST"


def adopt_user_flags(extra):
    """Flags the launcher also sets, when the user gives them after `--`: llama-server takes the user's (the last one wins), so the plan, the health
    checks and the VRAM maths must use the same value. -> ({"port": int, "ctx": int, "ncmoe": str} for the ones found as plain numbers, extra without
    them: the launcher puts the value back itself). A value that is not a plain positive number (-c 0 = the model's own length) is left alone."""
    found, keep, i = {}, [], 0
    names = {"--port": "port", "-c": "ctx", "--ctx-size": "ctx", "--n-cpu-moe": "ncmoe", "-ncmoe": "ncmoe"}
    pos = flag_positions(extra)             # a -c that is another flag's value (--alias -c) is not adopted (LAUNCHER-1464 follow-up)
    while i < len(extra):
        key = names.get(extra[i]) if i in pos else None
        if key and i + 1 < len(extra) and re.fullmatch(r"[0-9]+", extra[i + 1]) and (int(extra[i + 1]) > 0 or key == "ncmoe"):
            found[key] = int(extra[i + 1]) if key != "ncmoe" else str(int(extra[i + 1]))
            i += 2
            continue
        keep.append(extra[i])
        i += 1
    return found, keep


_HTTP_OPENERS = None
_HTTP_OPENERS_LOCK = _thread.allocate_lock()      # _thread is built in: no import cost at start


def _http_opener(direct):
    """Build the no-redirect urllib openers lazily on first HTTP call so cold startup skips importing urllib.request/ssl/email. Built once, under a lock (threads
    call http() at the same time); the launcher builds them in the main thread first (preload_lazy) so no thread is inside OpenSSL at exit."""
    global _HTTP_OPENERS
    if _HTTP_OPENERS is not None:
        return _HTTP_OPENERS[1 if direct else 0]
    with _HTTP_OPENERS_LOCK:
        if _HTTP_OPENERS is not None:
            return _HTTP_OPENERS[1 if direct else 0]
        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            """urllib copies the Authorization header (our API key) onto a redirect to another host; a redirect is returned as the answer instead."""
            def redirect_request(self, *a, **k):
                return None
        # A request to this machine never goes through a proxy (http_proxy / the Windows registry proxy would send /health and the API key to it; 127.0.0.1 is
        # not bypassed unless no_proxy says so). Remote URLs keep the system proxy settings.
        _HTTP_OPENERS = (
            urllib.request.build_opener(_NoRedirect),
            urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect),
        )
    return _HTTP_OPENERS[1 if direct else 0]


def http(url, body=None, api_key=None, timeout=10):
    """(status, text) of a request; status 0 when the server cannot be reached. Redirects are not followed (they would carry the API key along)."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, headers)
    try:
        with _http_opener(loopback_url(url)).open(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except Exception:
        return 0, ""


KEY_FILE = os.path.join(CACHE_DIR, "api.key")


def model_identity(model, ctx=None, ctk=None, ctv=None):
    """The key of a saved prompt state (warm sessions, --project slots): bin/moe_cache_model.py slot_id, the one place that says what a model is (XA-1). The string is
    the same as before that module existed, so states saved earlier are still found. "" when the file cannot be read."""
    sys.path.insert(0, os.path.join(HERE, "bin"))
    from moe_cache_model import slot_id
    return slot_id(model, ctx, ctk, ctv)


def write_server_id(slotdir, model, ctx, cmd):
    """who runs on this project folder now: `project save` stamps the saved file with server.id, a restore requires the same. Written from the FINAL command line (after
    the long-prompt stage may have undone the q8_0 KV cache) and again when the f16 KV retry changes it; a KV type that differs from the saved state's gives another id."""
    try:
        write_text_atomic(os.path.join(slotdir, "server.id"),
                          model_identity(model, ctx, *kv_given(cmd)) + "\n")
    except OSError:
        pass


def model_profile(model, name, dry=False):
    """The usage profile file of this model (bin/moe_cache_model.py profile_path): the old <file>.usage unless the profile there was learned on another file."""
    sys.path.insert(0, os.path.join(HERE, "bin"))
    from moe_cache_model import profile_path
    return profile_path(model, name, CACHE_DIR, dry=dry, say=say)


def project_id_ok(slotdir, name):
    """True when the saved project file `name`.bin was written by a server with the model identity now recorded in server.id; files without an identity are not trusted."""
    try:
        want = open(os.path.join(slotdir, "server.id")).read().strip()
        have = open(os.path.join(slotdir, name + ".bin.id")).read().strip()
    except OSError:
        return False
    return bool(want) and want == have


def _read_key(wait=0.0):
    """The stored key, "" when there is none; waits up to `wait` seconds for a writer that has created the file but not finished it."""
    end = time.time() + wait
    while True:
        try:
            k = open(KEY_FILE).read().strip()
            if k:
                return k
        except OSError:
            pass
        if time.time() >= end:
            return ""
        time.sleep(0.02)


def harden_key_dir(d):
    """Windows only, best effort: replace the ACL a just-created folder inherits from its parent (when it is outside the user profile the key could
    end up readable by others) with one that gives only this user full control. Any failure is ignored (the key file itself is still 0600).
    POSIX gets the same from os.makedirs(mode=0o700); there this does nothing."""
    if not WINDOWS:
        return
    user = os.environ.get("USERNAME")
    if not user:
        return                      # no name to grant: removing the inherited entries would leave nobody with access
    try:
        # grant FIRST, then drop the inherited entries: if the grant fails, nothing was removed (the other order can leave an empty ACL and lock the user out)
        g = subprocess.run([win_tool("icacls"), d, "/grant:r", f"{user}:(OI)(CI)F"], capture_output=True, timeout=15)
        if g.returncode == 0:
            subprocess.run([win_tool("icacls"), d, "/inheritance:r"], capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        pass


def stored_key(create=False):
    """The stable per-user API key kept in the cache folder (mode 0600 on Linux; on Windows the user profile is private); "" when there is none yet.
    create=True makes one on first use (secrets.token_urlsafe(24)). Agent mode and --project servers use it, so a web page in the browser cannot
    use or read the server's slots and conversations (RESULTS/SECURITY: DECISION_LLAMA_SERVER_KEY, option C).
    The key is written completely to a private temp file and then published under its final name with os.link, which fails if the name exists:
    exactly one launcher wins, every other one reads the winner's key, and nobody ever sees a half-written file."""
    k = _read_key()
    if k or not create:
        return k
    import secrets, tempfile
    k = secrets.token_urlsafe(24)
    while k.startswith("-"):              # a key starting with "-" breaks `connect --api-key KEY` (argparse reads it as an option)
        k = secrets.token_urlsafe(24)
    kd = os.path.dirname(KEY_FILE)
    kd_new = not os.path.isdir(kd)
    os.makedirs(kd, mode=0o700, exist_ok=True)
    if kd_new:
        harden_key_dir(kd)          # Windows: a folder created outside the user profile inherits the parent's ACL — strip it (best effort)
    fd, tmp = tempfile.mkstemp(prefix="api.key.", suffix=".tmp", dir=os.path.dirname(KEY_FILE))      # mkstemp: mode 0600
    try:
        with os.fdopen(fd, "w") as f:
            f.write(k + "\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, KEY_FILE)
            return k
        except FileExistsError:
            w = _read_key(5.0)
            if w:
                return w
            os.replace(tmp, KEY_FILE)         # an empty leftover (a launcher that died between creating and writing): replace it with the complete file
            return k
        except OSError:                   # a file system without hard links: create the final name exclusively; readers wait for the content
            try:
                fd2 = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return _read_key(5.0) or k
            with os.fdopen(fd2, "w") as f:
                f.write(k + "\n")
            return k
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def loopback_url(url):
    """True when the URL's host is localhost or a loopback address (127.0.0.0/8, ::1), compared exactly."""
    import ipaddress
    try:
        h = (urllib.parse.urlsplit(url if "://" in url else "http://" + url).hostname or "").lower()
    except ValueError:
        return False
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


SERVER_DIR = os.path.join(CACHE_DIR, "servers")


def pid_alive(pid):
    if not pid or pid < 1:
        return False
    if WINDOWS:
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, pid)
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k.GetExitCodeProcess(h, ctypes.byref(code))
            k.CloseHandle(h)
            return bool(ok) and code.value == 259          # STILL_ACTIVE
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True            # EPERM: it exists
    return True


def pid_start(pid):
    """An opaque token for when process `pid` started ('' when it cannot be read): a record that names a pid also names this token, so a pid the system
    handed to another program later (pid reuse) is not taken for the process that wrote the record."""
    try:
        if WINDOWS:
            import ctypes
            from ctypes import wintypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, int(pid))
            if not h:
                return ""
            t = [wintypes.FILETIME() for _ in range(4)]
            ok = k.GetProcessTimes(h, *[ctypes.byref(x) for x in t])
            k.CloseHandle(h)
            return f"{t[0].dwHighDateTime}.{t[0].dwLowDateTime}" if ok else ""
        if sys.platform.startswith("linux"):
            return open(f"/proc/{int(pid)}/stat").read().rsplit(")", 1)[1].split()[19]        # field 22: start time in clock ticks since boot
        return subprocess.run(["ps", "-o", "lstart=", "-p", str(int(pid))], capture_output=True, text=True, timeout=3).stdout.strip().replace(" ", "_")
    except Exception:
        return ""


def pid_is(pid, start):
    """Is `pid` alive and, when the record gave a start token, still the process that started then?"""
    if not pid_alive(pid):
        return False
    return not start or pid_start(pid) == start


def _url_port(url):
    try:
        return urllib.parse.urlsplit(url if "://" in url else "http://" + url).port
    except ValueError:
        return None


class OwnsPort:
    """While this launcher runs llama-server on `port`, a record in the cache folder says so (its own pid): launcher_owns() is how another moe-cache command
    (connect, project save / restore, the launch ready check) knows a loopback port is the launcher's own server and may be sent the stored API key (SERVER-692)."""
    def __init__(self, port):
        self.path = os.path.join(SERVER_DIR, f"{int(port)}.pid") if port else None

    def __enter__(self):
        if self.path:
            try:
                os.makedirs(SERVER_DIR, mode=0o700, exist_ok=True)
                with open(self.path, "w") as f:
                    f.write(f"{os.getpid()} {pid_start(os.getpid())}".strip())
            except OSError:
                self.path = None
        return self

    def __exit__(self, *a):
        if self.path:
            try:
                if open(self.path).read().split()[0] == str(os.getpid()):
                    os.remove(self.path)
            except OSError:
                pass


def launcher_owns(url):
    """Is `url` a loopback port that a moe-cache launcher of this user is running llama-server on right now (its record names a live pid), or this
    user's on-demand listener (its pid file)? Only then is the stored API key ours to send there."""
    if not loopback_url(url):
        return False
    port = _url_port(url)
    if not port:
        return False
    try:
        rec = open(os.path.join(SERVER_DIR, f"{port}.pid")).read().split()
        if pid_is(int(rec[0]), rec[1] if len(rec) > 1 else ""):
            return True
    except (OSError, ValueError, IndexError):
        pass
    try:
        rec = open(os.path.join(CACHE_DIR, "on-demand.pid")).read().split()
        return int(rec[1]) == port and pid_is(int(rec[0]), rec[2] if len(rec) > 2 else "")
    except (OSError, ValueError, IndexError):
        return False


def key_for(url, given=None, trusted=False):
    """The key to send to the server at `url`: the given one, else the stored one only when `trusted` (the server is one this launcher started itself:
    launcher_owns(url)) and it answers 401/403 without a key. Any other server, however it answers, never gets the stored key: any local program can
    listen on a free port, answer 200 and then 401, and collect it (SERVER-692). A remote URL never does either."""
    if given:
        return given
    if not trusted or not loopback_url(url):
        return None
    st = http(url.rstrip("/") + "/v1/models", timeout=3)[0]
    return stored_key() if st in (401, 403) else None


def gb_arg(s):
    """argparse check for --ram / --vram: a positive finite number (kept as the text given, which the rest of the launcher passes on)."""
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {s!r}")
    if not (0 < v < 1e6):
        raise argparse.ArgumentTypeError(f"out of range: {s!r}")
    return s


def max_ram_arg(s):
    """--max-ram: 0 (any spelling: 0, 0.0, 0.00) = no cap, else the same check as --ram (review finding 21)."""
    try:
        if float(s) == 0:
            return "0"
    except ValueError:
        pass
    return gb_arg(s)


def port_arg(s):
    """argparse check for --port: 1-65535 (review finding 22: 0 and 70000 reached llama-server and died with a raw bind error)."""
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a port number: {s!r}")
    if not 1 <= v <= 65535:
        raise argparse.ArgumentTypeError(f"a port is 1-65535: {s!r}")
    return v


def take_api_key_from_args(extra):
    """Remove a user-given `--api-key KEY` from llama-server's arguments (it would show in the process list) and return KEY, else None."""
    for i, x in enumerate(extra):
        if x == "--api-key" and i + 1 < len(extra):
            k = extra[i + 1]
            del extra[i:i + 2]
            return k
        if x.startswith("--api-key="):
            del extra[i]
            return x.split("=", 1)[1]
    return None


def healthy(port, api_key=None):
    return http(f"http://127.0.0.1:{port}/health", api_key=api_key, timeout=2)[0] == 200


def port_busy(port):
    # a listening local port answers in well under 1 ms; a free one is refused at once on Linux, but Windows retries the refused connect until the
    # timeout (1 s with timeout 1, which was most of the on-demand listener's start on the PC)
    with socket.socket() as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def python_cmd():
    return os.environ.get("MOE_CACHE_PYTHON") or sys.executable or "python3"


_JOB = None   # Windows job object: kept open for the launcher's lifetime; closing it (the launcher exits or is killed) kills llama-server
_JOBS = []    # [(job handle, child)] of every job made, so the handle of a job whose child has ended can be closed (A3-20: one leaked per model start)


def prune_jobs(jobs, close):
    """Closes the handles of jobs whose child has ended (the job is empty, closing it kills nothing) and drops them from `jobs`; returns how many."""
    n = 0
    for item in list(jobs):
        job, child = item
        if child.poll() is not None:
            try:
                close(job)
            except Exception:
                pass
            jobs.remove(item)
            n += 1
    return n


_QE_UNDO = []


def win_console_no_quickedit(k=None):
    """WINDOWS-023: switch off the console's QuickEdit mode: a stray click (or a select) in the launcher's window pauses the process writing to it, so the server pipe
    stalls until a key is pressed. True when the mode was changed; False when there is nothing to change (not a console, already off, no Windows)."""
    if os.environ.get("MOE_CACHE_QUICKEDIT", "").strip().lower() in ("1", "on", "true", "yes"):
        return False                                   # the owner of the console wants QuickEdit (mouse selection of log lines) left on
    if k is None:
        if not WINDOWS:
            return False
        import ctypes
        k = ctypes.windll.kernel32
    import ctypes
    try:
        h = k.GetStdHandle(-10)                        # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if not h or not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False                               # input is not a console (redirected, service): nothing to do
        if not mode.value & 0x0040:                    # ENABLE_QUICK_EDIT_MODE
            return False
        old = mode.value
        if not k.SetConsoleMode(h, (old & ~0x0040) | 0x0080):      # 0x0080 = ENABLE_EXTENDED_FLAGS: without it the clear is ignored
            return False
        import atexit
        atexit.register(lambda: k.SetConsoleMode(h, old))          # the user's own shell keeps QuickEdit when moe-cache ends
        _QE_UNDO.append(lambda: k.SetConsoleMode(h, old))
        return True
    except Exception:
        return False


def _kill_with_parent_windows(p, mem_limit=None):
    """Put the child in a job object that kills it when the launcher's handle closes (the launcher exits, is closed or killed).
    Found on the MSI Claw (2026-10-15): without it a killed launcher left llama-server running on its port.
    mem_limit (bytes, task WP3): also cap the job's committed memory, the Windows counterpart of the cgroup limit used on Linux. It counts the plugin's
    cache and llama-server's own allocations; it does not count the file cache behind a memory-mapped model, so stock llama-server is never limited
    by it (compare stock and the plugin on Windows with a model bigger than the real RAM instead). Returns the limit read back, or None."""
    global _JOB
    import ctypes
    from ctypes import wintypes
    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
    class IOC(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]
    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IOC), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    prune_jobs(_JOBS, k32.CloseHandle)
    job = k32.CreateJobObjectW(None, None)
    info = EXT()
    info.Basic.LimitFlags = 0x2000           # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if mem_limit:
        info.Basic.LimitFlags |= 0x200       # JOB_OBJECT_LIMIT_JOB_MEMORY
        info.JobMemoryLimit = int(mem_limit)
    ok = job and k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)) and \
        k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(p._handle)))
    if ok:
        _JOB = job
        _JOBS.append((job, p))
    else:
        say("moe-cache: warning: could not tie llama-server to the launcher (closing this window may leave it running)", err=True)
        return None
    if mem_limit:
        back = EXT()
        if k32.QueryInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(back), ctypes.sizeof(back), None) and back.Basic.LimitFlags & 0x200:
            say(f"moe-cache: Windows job memory limit {back.JobMemoryLimit / 1e9:.1f} GB on llama-server (--ram; the model's file cache is not counted)", err=True)
            return back.JobMemoryLimit
        say("moe-cache: warning: the Windows job memory limit could not be set; the cache still sizes itself to --ram", err=True)
    return None


_PRCTL = None
if sys.platform.startswith("linux"):
    try:                       # looked up here, not in the forked child: imports and dlopen after fork() can deadlock in a threaded parent (the UI)
        import ctypes
        _PRCTL = ctypes.CDLL("libc.so.6", use_errno=True).prctl
    except Exception:
        _PRCTL = None


def _child_low_linux():
    """preexec_fn for --leave-room: as _die_with_parent_linux, at nice 10."""
    _die_with_parent_linux()
    try:
        os.nice(10)
    except OSError:
        pass


def _own_group_linux(low):
    """preexec_fn for the server run by run_child_once (SERVER-1375): as _die_with_parent_linux (or _child_low_linux), in a session of its own, so a
    SIGTERM / SIGINT sent to the launcher's whole process group (a service stop, kill -- -PGID, Ctrl-C) reaches the server once, through the launcher,
    and never twice (the server exits with code 1 on a second interrupt). The server's stdin is not the terminal any more (a new session has no
    controlling terminal); llama-server does not read it. Known limits: Ctrl-Z and Ctrl-\\ reach only the launcher; a Ctrl-C before the wait loop
    starts is not passed on (the server then ends through PR_SET_PDEATHSIG when the launcher exits). The other children (autotune probe, check, measure,
    run_plain_child, the bench's servers) use it too, through _own_group_child (SERVER-1465)."""
    try:
        os.setsid()
    except OSError:
        pass
    (_child_low_linux if low else _die_with_parent_linux)()


def _systemd_unit(cgroup_text):
    """(unit, user) of the cgroup this process sits in: its own leaf only when that leaf is a .service (a .scope, such as a terminal or an app, is not a
    service; the user@1000.service higher up is the user manager, not ours)."""
    for ln in cgroup_text.splitlines():
        path = ln.split(":", 2)[-1].strip()
        leaf = path.rsplit("/", 1)[-1]
        if leaf.endswith(".service"):
            return leaf, "/user@" in path
    return None, False


def _ancestors(pid=None, limit=64):
    """This process and its parents up to pid 1, read from /proc/<pid>/stat (Linux)."""
    out, pid = [], pid or os.getpid()
    while pid and pid not in out and len(out) < limit:
        out.append(pid)
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def systemd_stopping(unit):
    """True when systemd is stopping this unit (ActiveState=deactivating: `systemctl stop`, shutdown), False when it is not (a manual kill <pid>, the
    on-demand listener's idle stop), None when that could not be read. unit = (name, user) from systemd_kills_group."""
    try:
        r = subprocess.run(["systemctl", "--user" if unit[1] else "--system", "show", "-p", "ActiveState", "--value", unit[0]],
                           capture_output=True, text=True, timeout=3)
        st = r.stdout.strip()
        return None if r.returncode or not st else st == "deactivating"
    except Exception:
        return None


def systemd_kills_group():
    """SERVER-1375 / DeepSeek ab0493e3 item 2: (unit, user) when this launcher runs as a systemd service whose unit still has the default
    KillMode=control-group (installed before KillMode=mixed): a `systemctl stop` then sends SIGTERM to every process of the unit itself, llama-server
    included, so the launcher must not pass that one on (systemd_stopping tells it apart from other SIGTERMs). Else False. Read from INVOCATION_ID (set by
    systemd), /proc/self/cgroup (the unit's name) and `systemctl show -p KillMode -p MainPID`."""
    if not sys.platform.startswith("linux") or not os.environ.get("INVOCATION_ID"):
        return False
    try:
        cg = open("/proc/self/cgroup", encoding="utf-8", errors="replace").read()
        unit, user = _systemd_unit(cg)
        if not unit:
            return False
        r = subprocess.run(["systemctl", "--user" if user else "--system", "show", "-p", "KillMode", "-p", "MainPID", unit],
                           capture_output=True, text=True, timeout=3)
        props = dict(l.split("=", 1) for l in r.stdout.splitlines() if "=" in l)
        # only when the unit's main process is this launcher or one of its ancestors (the on-demand listener, a Type=simple wrapper script): a terminal or
        # an app started as a service passes INVOCATION_ID on to everything run inside it, and a stop sent there does not come from systemd
        main = int(props.get("MainPID") or 0)
        return (unit, user) if props.get("KillMode") == "control-group" and main > 1 and main in _ancestors() else False
    except Exception:
        return False


def _own_group_child():
    """SERVER-1465: preexec_fn of every other server or tool the launcher starts (autotune probe, check, measure, run_plain_child): its own session, so a
    group signal reaches it once, from the launcher (its finally / forward), and PR_SET_PDEATHSIG as before."""
    _own_group_linux(False)


def _die_with_parent_linux():
    """preexec_fn: the child gets SIGTERM when the launcher dies, even if the launcher is killed with SIGKILL."""
    if _PRCTL is not None:
        try:
            _PRCTL(1, signal.SIGTERM)    # PR_SET_PDEATHSIG
        except Exception:
            pass


AMD_CHECKPOINT_FIXED = "32.0.32015.7029"       # first AMD Windows display driver known to survive a Flash-Next context checkpoint (I44, 2026-10-27)


def driver_older(ver, fixed=AMD_CHECKPOINT_FIXED):
    """True when the dotted driver version `ver` is older than `fixed` (compared as integers, missing parts count as 0). An unknown or unparseable
    version counts as older: the workaround is the safe side."""
    try:
        a = [int(x) for x in ver.strip().split(".")]
        f = [int(x) for x in fixed.split(".")]
    except (ValueError, AttributeError):
        return True
    if not a:
        return True
    n = max(len(a), len(f))
    return a + [0] * (n - len(a)) < f + [0] * (n - len(f))


def amd_windows_checkpoint_args(gpu, model, extra, agent=False):
    """["--ctx-checkpoints", "0"] for Flash-Next (qwen4exp) on an AMD GPU through Vulkan on Windows, else []. Desktop PC 2026-10-26: llama-server
    (stock too) crashes in AMD's Windows Vulkan driver (amdvlk64.dll, access violation) when it saves a context checkpoint at the end of a Flash-Next
    prompt; --ctx-checkpoints 0 avoids it (Qwen3.6 / 3.5-122B are not affected, nor is Linux/RADV). The rule is keyed on the architecture on purpose
    (MODELS-1364): Qwen4 is qwen4exp too, with the same recurrent state in the checkpoint, but it was NOT tried on an affected driver, so it keeps the
    safe side there. Driver 32.0.32015.7029 (2026-10-27) does not crash: the
    workaround applies only to older drivers, and to an unknown version (safe side)."""
    if not (WINDOWS and gpu and gpu[0].startswith("Vulkan") and re.search(r"AMD|Radeon", gpu[1])):
        return []
    if arg_after(extra, "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints") is not None:
        return []
    try:
        planner_path()
        from gguf_plan import model_key
        if not (model_key(model) or "").startswith("qwen4exp"):
            return []
    except Exception:
        return []
    ver = win_driver_version(gpu[1])
    if ver and not driver_older(ver):
        say(f"moe-cache: AMD driver {ver} is {AMD_CHECKPOINT_FIXED} or newer: context checkpoints stay on (older drivers crash when saving one for this model)")
        return []
    say("moe-cache: AMD GPU on Windows + a qwen4exp model (crash seen on Qwen3.8-Flash-Next; others of this architecture not tried): context checkpoints off (--ctx-checkpoints 0; they crash AMD's Vulkan driver"
        + (f" {ver}" if ver else " (version unknown)") + f" here; AMD driver {AMD_CHECKPOINT_FIXED} or newer fixes it)"
        + ("; agents: the model cannot go back to an earlier point of a conversation, so edited history is processed again (Qwen3.6 keeps checkpoints)"
           if agent else ""))
    return ["--ctx-checkpoints", "0"]


MTP_ARGS = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
# draft length 2 (DECODE-1427, drafting-1 2026-12-09): best of 1 / 2 / 3 on Qwen4-35B Q4_K_M, laptop forecast, one run each (handover drafting-1 step1_results.md s6)
# LAUNCHER-1433 / DECODE-1427 (drafting-1, 2026-12-09): the MTP draft context takes the target's -ub by default, and its compute buffer is sized for it
# (Qwen4-35B Q4_K_M 32k on our laptop, forecast: 660 MiB at -ub 2048, 226 MiB at 512, decode within run-to-run noise; the draft KV itself is 80 MiB;
# at a fixed --n-cpu-moe 40 the 2048 draft ran out of GPU memory 2 of 2, 512 finished 2 of 2). A smaller draft micro-batch only splits the draft's
# prompt pass and the target verifies every token (3 greedy prompts gave the same text with it as MTP without it; MTP itself differs from no MTP on 2 of 3). Added when llama-server knows the flag and the user did not set it.
MTP_DRAFT_UB = 512
MTP_GAIN = ("faster decode, slower prompt processing (drafting on, not a published number): on our test PC at 64k with drafting measured alone, Qwen3.6-35B-A3B decode +42 % and prompt -13 % at the same expert placement, "
            "Qwen4-35B-A3B decode +43 % and prompt -9 % with 2 more expert layers on the CPU (two runs per arm each, forecast); not measured on other models")


MTP_DENSE_WHY = ("on a dense model MTP is decided per machine from the GPU fit (LAUNCHER-1641): on where the model's layers already run partly from system RAM, "
                 "off where MTP would push weights or KV cache off a GPU the model fits")

# LAUNCHER-1641 v2c' (owner 12-24 E-324: "yes, build the MTP fix after the lift"): the MTP default per machine is a rule on the plan this start runs, not the forecast. The forecast
# (above) stays for the cases the rule does not decide. Records (kept outside this repository): laptop RTX 4060 8 GB A B B A on whole conversations; PC records forecast.
MTP_RULE_MOE_LEVEL = 0.70    # MoE: MTP on when the MTP plan puts under this share of the model's expert layers on the CPU (laptop Swift-Qwen4-35B-A3B IQ2_S 8k at 70 %: MTP 2.6-3.1 % slower)
MTP_RULE_DENSE_RAM = 0.10    # dense: MTP on when at least this share of the model's weights runs from system RAM without MTP (laptop Qwen3.8-27B: about half, MTP decode x1.33-1.38)
# (share of the expert layers on the CPU in the MTP plan, what was found, where): the nearest one is printed with the pick
MTP_RULE_MOE_RECORDS = [
    (0.575, "Qwen3.6-35B-A3B Q4_K_M 64k, MTP plan 23 of 40 expert layers on the CPU: decode x1.37 with MTP, a conversation about even (forecast from measured speeds, our PC)"),
    (0.70, "Swift-Qwen4-35B-A3B IQ2_S 8k, MTP plan 28 of 40 on the CPU: a conversation took 3 % longer with MTP, a tie under our bar (measured by bench on our laptop, RTX 4060 8 GB)"),
    (0.825, "Qwen4-35B-A3B UD-IQ3_XXS 8k, MTP plan 33 of 40 on the CPU: a conversation took about as long with MTP (measured by bench on our laptop, RTX 4060 8 GB)"),
    (0.875, "Qwen4-35B-A3B UD-Q4_K_M 64k, MTP plan 35 of 40 on the CPU: a conversation about 4 % longer with MTP (forecast from one run, our PC)"),
    (1.0, "Qwen4-35B-A3B UD-IQ3_XXS 64k, all 40 expert layers on the CPU: a 61k conversation took 10 % longer with MTP (measured by bench on our laptop, RTX 4060 8 GB)"),
]
MTP_RULE_DENSE_ON = "Qwen3.8-27B with about half its weights in system RAM: decode x1.33-1.38 with MTP (measured by bench on our laptop, RTX 4060 8 GB)"
MTP_RULE_DENSE_OFF = "Qwen3.8-27B all on the GPU: decode x0.96 with MTP (our PC, one run each, an older build)"


def mtp_rule_moe(t_on, t_off, n_expert):
    """LAUNCHER-1641 v2c': the MoE MTP default from the plan this start runs with MTP (t_on: its --n-cpu-moe, from the sizes measured at the last load when there was one) and
    the plan without it (t_off, needed to know the rule applies). -> dict(on, level, why) or None when the rule does not decide (no plan without MTP, a GPU expert cache in a
    plan, an unknown layer count): the caller then uses the forecast and says so."""
    if not t_off or not t_on or t_on.get("gpu_cache_mib") or t_off.get("gpu_cache_mib") or not n_expert:
        return None
    try:
        n_on = max(0, min(int(t_on.get("n_cpu_moe")), int(n_expert)))      # critic N4: a negative --n-cpu-moe counts as 0, not as "on"
    except (TypeError, ValueError):
        return None
    level = n_on / float(n_expert)
    on = level < MTP_RULE_MOE_LEVEL
    near = min(MTP_RULE_MOE_RECORDS, key=lambda r: abs(r[0] - level))[1]
    why = (f"the MTP plan puts {n_on} of the model's {int(n_expert)} expert layers on the CPU ({n_on * 100 / float(n_expert):.0f} %, {'under' if on else 'at or above'} the "
           f"{MTP_RULE_MOE_LEVEL * 100:.0f} % line; without MTP {max(0, min(int(t_off.get('n_cpu_moe') or 0), int(n_expert)))}); nearest record: {near}")
    return {"on": on, "level": level, "why": why}


def mtp_rule_dense(ram_gib_off, model_gib):
    """LAUNCHER-1641 v2c': the dense MTP default from the share of the weights that runs from system RAM without MTP. -> dict(on, share, why), or None between 'fits' and
    MTP_RULE_DENSE_RAM (the forecast decides there, said by the caller)."""
    w = float(model_gib or 0.0)
    if w <= 0:
        return None
    share = max(float(ram_gib_off or 0.0), 0.0) / w
    if ram_gib_off is not None and float(ram_gib_off) < 0.05:
        return {"on": False, "share": 0.0, "why": f"the model fits the GPU without MTP, and MTP's head and draft would take GPU memory from it; nearest record: {MTP_RULE_DENSE_OFF}"}
    if share >= MTP_RULE_DENSE_RAM:
        return {"on": True, "share": share, "why": (f"{ram_gib_off:.1f} GiB of the model's {w:.1f} GiB ({share * 100:.0f} %) runs from system RAM without MTP (the line is "
                                                    f"{MTP_RULE_DENSE_RAM * 100:.0f} %); nearest record: {MTP_RULE_DENSE_ON}")}
    return None


def mtp_rule_line(r):
    """The start line of the LAUNCHER-1641 rule pick (R19: the source of the pick; ends with the flag that undoes it)."""
    return (f"moe-cache: MTP {'on' if r['on'] else 'off'} by the per-machine rule (LAUNCHER-1641): {r['why']}; "
            + ("--no-mtp turns it off" if r["on"] else "--mtp turns it on"))


def moe_expert_layers(model):
    """The model's expert layers that --n-cpu-moe counts against, without its MTP block(s) (Qwen4-35B-A3B: 41 in the header, 40 main ones). None when unknown."""
    try:
        planner_path()
        from gguf_plan import model_layout
        lay = model_layout(model)
        n = int(lay.get("n_layers") or 0) - int(lay.get("mtp_blocks") or 0)
        return n if n > 0 and lay.get("expert_bytes_per_layer") else None
    except Exception:
        return None



def is_dense_model(path):
    """True for a dense model (no expert layers), from the GGUF header; False when the header cannot be read (the MoE rule then applies)."""
    try:
        planner_path()
        from gguf_plan import model_layout
        lay = model_layout(path)
        return not lay["n_layers"] or not lay["expert_bytes_per_layer"]
    except Exception:
        return False


# Model-card sampling (I45): (temp, top_p, top_k, min_p, presence_penalty) per GGUF architecture and mode, as the official Hugging Face cards state
# them (read 2026-10-27, section "Best Practices" / "1. Sampling Parameters"). None = the card gives no value (llama.cpp's default stays).
#   qwen35moe  huggingface.co/Qwen/Qwen3.6-35B-A3B and Qwen/Qwen3.5-122B-A10B (same numbers): thinking general 1.0/0.95/20/0/1.5;
#              thinking precise coding 0.6/0.95/20/0/0.0 (used for --agent); non-thinking 0.7/0.8/20/0/1.5
#   qwen4exp   huggingface.co/Qwen/Qwen3.8-Flash-Next: thinking 1.0/0.95/20/0/0.0; non-thinking 0.7/0.8/20/0/1.5
#              huggingface.co/Qwen/Qwen4-35B-A3B (read 2026-12-04, same architecture): the same numbers; the label follows the model's name
#   qwen3moe, qwen3next  huggingface.co/Qwen/Qwen3-30B-A3B, Qwen3-Next-80B-A3B-*: thinking 0.6/0.95/20/0, non-thinking 0.7/0.8/20/0, presence
#              "between 0 and 2"; huggingface.co/Qwen/Qwen3-30B-A3B-GGUF: "presence_penalty to 1.5 for quantized models"
#   glm*       huggingface.co/zai-org/GLM-5.3-Flash: temperature 1.0, top_p 0.95 in its evaluation notes; nothing else stated
SAMPLING_CARDS = {
    "qwen35moe": ("Qwen3.5/3.6", {"think": (1.0, 0.95, 20, 0.0, 1.5), "code": (0.6, 0.95, 20, 0.0, 0.0), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    "qwen4exp": ("Qwen3.8 / Qwen4", {"think": (1.0, 0.95, 20, 0.0, 0.0), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    "qwen3moe": ("Qwen3", {"think": (0.6, 0.95, 20, 0.0, 1.5), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    "qwen3next": ("Qwen3-Next", {"think": (0.6, 0.95, 20, 0.0, 1.5), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    # AUDIT-PUBLIC 6 / critic M5 (LAUNCHER-741 a): the dense Qwen architectures, read from the official cards on 2026-12-12:
    #   qwen35  huggingface.co/Qwen/Qwen3.6-27B (the only dense card of this architecture read; Qwen3.5 dense cards not read): thinking general 1.0/0.95/20/0/presence 0.0;
    #           thinking precise coding 0.6/0.95/20/0/0.0; non-thinking 0.7/0.8/20/0/presence 1.5
    #   qwen3   huggingface.co/Qwen/Qwen3-8B and Qwen/Qwen3-32B (read, same numbers; Qwen3-14B not read): thinking 0.6/0.95/20/0, non-thinking 0.7/0.8/20/0; no presence value
    #           stated (the card only says "between 0 and 2" if answers loop), so none is set
    # The label is neutral: the architecture can also be a finetune of those models, whose own card may differ (a GGUF's general.sampling.* wins over these values).
    "qwen35": ("Qwen-family dense (Qwen3.6-27B)", {"think": (1.0, 0.95, 20, 0.0, 0.0), "code": (0.6, 0.95, 20, 0.0, 0.0), "nothink": (0.7, 0.8, 20, 0.0, 1.5)}),
    "qwen3": ("Qwen-family dense (Qwen3-8B/32B)", {"think": (0.6, 0.95, 20, 0.0, None), "nothink": (0.7, 0.8, 20, 0.0, None)}),
    "glm": ("GLM", {"think": (1.0, 0.95, None, None, None)}),
}
DENSE_CARD_MODELS = {"qwen35": r"qwen3\.6[-_ ]?27b", "qwen3": r"qwen3[-_ ]?(8|32)b",
                     "glm": r"glm[-_ ]?5[._]?3"}      # the models whose cards were read (critic m5; LAUNCHER-741 a: the GLM card was read for GLM-5.3-Flash, every glm* architecture got it)
SAMPLING_FLAGS = (("temp", ("--temp", "--temperature")), ("top_p", ("--top-p",)), ("top_k", ("--top-k",)), ("min_p", ("--min-p",)),
                  ("presence_penalty", ("--presence-penalty",)))
# LAUNCHER-1462: the card's presence penalty is never passed as a server default. llama-server uses a server default for every field a request leaves
# out, and its penalty step also runs at temperature 0, so a greedy or benchmark request that sends no presence_penalty got the card's 1.5 on its
# greedy text without asking for it. The value stays in the table: the start line names it, and a client (or `--presence-penalty N` after --) sets it.
SAMPLING_NOT_DEFAULT = {"presence_penalty"}
# plain llama-server's own values for the fields the card sets (common/common.h, common_params_sampling), named in the start line only for the flags actually set
LLAMA_SAMPLING_DEFAULTS = {"--temp": "temperature 0.8", "--top-p": "top-p 0.95", "--top-k": "top-k 40", "--min-p": "min-p 0.05"}


def extra_sets_sampling(extra):
    """True when you set any sampling field yourself (flags after --): then the 'no model card' note has nothing to add."""
    return any(a == f or a.startswith(f + "=") for a in extra for _, flags in SAMPLING_FLAGS for f in flags)


def sampling_decide(meta, filename, extra, agent):
    """-> (llama-server args, one-line reason or None): the model card's sampling settings for this model and mode, except those you set (flags
    after --) or that the GGUF carries (general.sampling.*, which llama.cpp applies itself). Request values (an agent's own temperature) still win:
    llama-server uses these only as defaults for fields a request leaves out."""
    arch = meta.get("arch") or ""
    fam = SAMPLING_CARDS.get("glm" if arch.startswith("glm") else arch)
    if not fam:
        if arch and not extra_sets_sampling(extra):      # R22 (AUDIT-PUBLIC 6): no card for this architecture: say that llama.cpp's own defaults apply
            carried = sorted({"temp", "top_p", "top_k", "min_p"} & set(meta.get("sampling") or {}))
            if carried:      # critic m6: the GGUF carries its publisher's values, which llama.cpp applies itself
                return [], (f"moe-cache: sampling: no model card on file for architecture '{arch}'; the GGUF carries its own sampling values "
                            f"({', '.join('general.sampling.' + k for k in carried)}), which llama.cpp applies; other fields stay at llama.cpp's defaults; --temp, --top-p, --top-k, --min-p after -- set yours")
            return [], (f"moe-cache: sampling: no model card on file for architecture '{arch}': llama.cpp's own defaults apply "
                        f"({', '.join(LLAMA_SAMPLING_DEFAULTS.values())}); --temp, --top-p, --top-k, --min-p after -- set yours")
        return [], None
    label, modes = fam
    names = " ".join([meta.get("name") or "", meta.get("basename") or "", os.path.basename(filename)])
    if arch == "qwen4exp":          # one architecture, several generations (Qwen3.8-Flash-Next, Qwen4): say the one the model's name gives
        gen = re.search(r"qwen[-_ ]?(3\.8|4)(?![.\d]*\d|exp)", names, re.I)     # only the two cards that were read
        label = f"Qwen{gen.group(1)}" if gen else "Qwen3.8 / Qwen4"
    card_of = DENSE_CARD_MODELS.get("glm" if arch.startswith("glm") else arch)       # critic m5: the dense cards were read for named models only; any other file of the architecture gets a note
    fam_note = ("; this is the card of another model in this family, so this file's own card may differ"          # critic m-a: its own clause after the card text
                if card_of and not re.search(card_of, names, re.I) else "")
    kw = (arg_after(extra, "--chat-template-kwargs") or "").replace(" ", "")
    rea = arg_after(extra, "-rea", "--reasoning")
    budget = arg_after(extra, "--reasoning-budget")
    on = rea == "on" or '"enable_thinking":true' in kw or (budget is not None and budget != "0")
    # an Instruct name means non-thinking unless a server flag says on (LAUNCHER-1464 critic, finding 11: --reasoning on used to lose to the name)
    off = (rea == "off" or budget == "0" or '"enable_thinking":false' in kw or (re.search(r"Instruct", names) is not None and not on))
    # LAUNCHER-1464 (trap 3): a request can turn thinking on or off itself (chat_template_kwargs), and the server cannot see that here. When no server
    # flag (or an Instruct name) fixes the mode and the card's thinking and non-thinking values differ, only the values both modes share are set
    # (Qwen: top-k 20, min-p 0); temperature and top-p are left to llama.cpp's defaults or the request. --agent follows the same rule.
    unknown = not off and not on and "nothink" in modes
    mode = "nothink" if off and "nothink" in modes else ("code" if agent and "code" in modes else "think")
    if unknown:
        cols = list(zip(*modes.values()))                       # one column per sampling field, one entry per mode
        shared = tuple(c[0] if all(x == c[0] for x in c) else None for c in cols)
    gguf = {"temp", "top_p", "top_k", "min_p"} & set(meta.get("sampling") or {})
    args, kept, left = [], [], ""
    for i, ((key, flags), v) in enumerate(zip(SAMPLING_FLAGS, modes[mode])):
        if unknown and key not in SAMPLING_NOT_DEFAULT:
            v = shared[i]
        if v is None or any(a == f or a.startswith(f + "=") for a in extra for f in flags):      # `--temp 0.2` and `--temp=0.2`
            continue
        if key in SAMPLING_NOT_DEFAULT:
            if v > 0:
                left = (f"the card's presence penalty {v:g} is not set as a server default (llama-server would apply it to every request that leaves "
                        f"the field out, a temperature-0 one included): send presence_penalty {v:g} in the request, or pass --presence-penalty {v:g} "
                        f"after --, if long answers loop")
            continue        # (a GGUF cannot carry it: llama.cpp reads general.sampling.penalty_last_n / penalty_repeat only, so `gguf` has no presence key)
        if key in gguf:
            kept.append(key.replace("_", "-"))
            continue
        args += [flags[0], f"{v:g}"]
    if not args and not left:
        return [], None
    # the fields the modes do not share, named from `shared` (second critic, finding 4: not a fixed "temperature and top-p")
    differ = [LLAMA_SAMPLING_DEFAULTS[fl[0]] for (key, fl), v in zip(SAMPLING_FLAGS, shared if unknown else ()) if v is None and fl[0] in LLAMA_SAMPLING_DEFAULTS]
    why = ("thinking or not is decided per request, so only the values the card's modes share; "
           + (f"{' and '.join(d.rsplit(' ', 1)[0] for d in differ)} {'is' if len(differ) == 1 else 'are'} left to llama.cpp ({' / '.join(d.rsplit(' ', 1)[1] for d in differ)}) "
              "or the request; " if differ else "")
           + "--reasoning on|off after -- fixes the mode and sets its card values"
           + ("; with --agent, --reasoning on gives the card's precise-coding values" if agent and "code" in modes else "") if unknown else
           {"think": "thinking", "nothink": "non-thinking", "code": "thinking, its precise-coding values for --agent"}[mode])
    if not args:        # every other value is yours or the GGUF's: the note about the presence penalty is still said (LAUNCHER-1462 plan review, finding 1)
        return [], f"moe-cache: sampling ({label} model card, {why}): {left}{fam_note}; --no-sampling-defaults turns this line off"
    # LAUNCHER-1464 (trap 1): llama-server uses these for every request that leaves a field out, so such answers differ from plain llama.cpp's
    return args, (f"moe-cache: sampling from the {label} model card ({why}): {' '.join(args)}"
                  + (f"; {', '.join(kept)} from the GGUF" if kept else "") + (f"; {left}" if left else "") + fam_note
                  + "; these are server defaults: a request that leaves a field out gets them, so its answers differ from plain llama.cpp's "
                  f"({', '.join(LLAMA_SAMPLING_DEFAULTS[f] for f in args[::2] if f in LLAMA_SAMPLING_DEFAULTS)}); requests that send their own values win; "
                  "--no-sampling-defaults or --exact turns it off")


def sampling_args(off, agent, model, extra):
    """sampling_decide() on the model's header; says what it set in one line."""
    if off:
        return []
    try:
        planner_path()
        from gguf_plan import sampling_meta
        # LAUNCHER-1464: llama-server also takes these from LLAMA_ARG_* variables; a setting there counts as yours (no card value over it, and the thinking mode is known)
        # every alias counts (critic finding 2: `-rea off` after -- with LLAMA_ARG_REASONING=on set made the card's thinking values win over the flag)
        env_flags = [x for fl, e in ((("--reasoning", "-rea"), "LLAMA_ARG_REASONING"), (("--reasoning-budget",), "LLAMA_ARG_THINK_BUDGET"),
                                     (("--chat-template-kwargs",), "LLAMA_ARG_CHAT_TEMPLATE_KWARGS"), (("--temp", "--temperature"), "LLAMA_ARG_TEMPERATURE"),
                                     (("--top-p",), "LLAMA_ARG_TOP_P"), (("--top-k",), "LLAMA_ARG_TOP_K"), (("--min-p",), "LLAMA_ARG_MIN_P"),
                                     (("--presence-penalty",), "LLAMA_ARG_PRESENCE_PENALTY"))
                     if not any(t.split("=", 1)[0] in fl for t in extra) and os.environ.get(e) for x in (fl[0], os.environ[e])]
        args, why = sampling_decide(sampling_meta(model), model, extra + env_flags, agent)
    except Exception as e:      # LAUNCHER-1234 row 14: said, not silent (the model-card sampling defaults are skipped)
        say(f"moe-cache: could not read the model's sampling defaults ({type(e).__name__}: {e}): none are added", err=True)
        return []
    if why:
        say(why)
    return args


_QUANT_TOKEN = re.compile(r"(ud|gsq|i?q\d+|tq\d+|f16|f32|bf16|fp16)")


class MtpArgs(list):
    """mtp_args' result: the --spec-* arguments, and .added = True when the launcher put the MTP flags on (the served-OOM advice then tells --no-mtp from your own settings). The answer travels with the plan; there is no process-global."""
    added = False


def win_request_save(pid, path, timeout=60.0, proc=None):
    """Windows: ask the plugin inside llama-server `pid` to save its usage profile now (named event Local\\moe-cache-save-<pid>; a server on
    Windows is killed, so the save at exit never runs) and wait up to `timeout` s for `path` to change (less if `proc` exits). True when it changed."""
    if not WINDOWS:
        return False
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)     # own instance: the types set here do not touch ctypes.windll.kernel32
        k.OpenEventW.restype, k.OpenEventW.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        k.SetEvent.restype, k.SetEvent.argtypes = wintypes.BOOL, [wintypes.HANDLE]
        k.CloseHandle.restype, k.CloseHandle.argtypes = wintypes.BOOL, [wintypes.HANDLE]
        h = k.OpenEventW(0x0002, False, f"Local\\moe-cache-save-{pid}")     # EVENT_MODIFY_STATE
        if not h:
            return False
        before = os.path.getmtime(path) if path and os.path.isfile(path) else None
        k.SetEvent(h)
        k.CloseHandle(h)
        t = time.time()
        while time.time() - t < timeout:
            if path and os.path.isfile(path) and (before is None or os.path.getmtime(path) > before):
                return True
            if proc is not None and proc.poll() is not None:
                break
            time.sleep(0.25)
    except Exception:
        pass
    return False

def keep_awake(cmd, allow_sleep=False):
    """Keep the machine from sleeping while the server runs, without changing any power setting (idea I47: the PC slept for 7 minutes in the middle of a
    benchmark). Windows: a power request on this process (SetThreadExecutionState, ES_CONTINUOUS | ES_SYSTEM_REQUIRED; the display may still turn off);
    Linux: a helper holds `systemd-inhibit --what=sleep:idle` while the server runs (ends with the launcher, however it ends); skipped quietly when
    systemd-inhibit is missing or logind refuses. --allow-sleep / MOE_CACHE_ALLOW_SLEEP=1 turn it off. Returns (cmd, release, note); note is the
    start-up line, or "" when nothing was done."""
    if allow_sleep or os.environ.get("MOE_CACHE_ALLOW_SLEEP") in ("1", "true", "yes"):
        return cmd, (lambda: None), "moe-cache: the machine may sleep while the server runs (--allow-sleep)"
    if WINDOWS:
        try:
            import ctypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.SetThreadExecutionState.restype = ctypes.c_uint32
            k.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
            if not k.SetThreadExecutionState(0x80000001):            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                return cmd, (lambda: None), ""
            return cmd, (lambda: k.SetThreadExecutionState(0x80000000)), \
                "moe-cache: keeping the PC awake while the server runs (no power setting changed; --allow-sleep to allow sleep)"
        except Exception:
            return cmd, (lambda: None), ""
    inh = shutil.which("systemd-inhibit")
    if sys.platform.startswith("linux") and inh:
        # the lock is held by a helper (`systemd-inhibit ... cat`) whose stdin is a pipe from this process: it ends when we release it, and also
        # when the launcher dies by any means (the pipe closes). llama-server itself is not wrapped (systemd-inhibit forks its command: pid, signals
        # and exit code would no longer be llama-server's)
        try:
            h = subprocess.Popen([inh, "--what=sleep:idle", "--who=moe-cache", "--why=llama-server is running", "--mode=block", "cat"],
                                 stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.3)
            if h.poll() is None:
                def release():
                    try:
                        h.stdin.close()
                        h.wait(timeout=5)
                    except Exception:
                        h.kill()
                return cmd, release, \
                    "moe-cache: keeping the machine awake while the server runs (systemd-inhibit; no power setting changed; --allow-sleep to allow sleep)"
        except Exception:
            pass
    return cmd, (lambda: None), ""


# LAUNCHER-001: plugin lines that mean a long-prompt block ran the slow way. One plain sentence per kind, the first time it shows up in the server's output.
# The plugin's own lines stay as they are (src/mc_backend.inl); a CPU block took about 22 s instead of 9 s on the PC (handover n23, Flash-Next, 128k prompt).
SLOW_PATH_LINES = [
    ("no-mem", re.compile(r"a long-prompt block needs (\d+) MiB of GPU memory but only (\d+) MiB are free")),
    ("no-op", re.compile(r"the GPU backend does not support .* such expert blocks stay on the CPU")),
    ("no-ram", re.compile(r"a long-prompt block would upload whole expert tensors with experts not in RAM: it stays on the CPU")),
    ("alloc", re.compile(r"could not allocate GPU memory for a long-prompt block: blocks stay on the CPU for \d+ graphs")),
    ("no-pin", re.compile(r"no pinned host buffer for the long-prompt block")),
]


SLOT_PURGE_RE = re.compile(r"purging slot (\d+) with (\d+) tokens")


def slot_purge_note(line):
    """One plain sentence (once per server) when llama-server pushed an idle conversation out of the context (LAUNCHER-1462 side bug 3), else None.
    llama-server's slots (4 by default) share ONE pool of --ctx cells; when a new conversation lands on another slot while an idle one still holds its tokens
    (idle slots are cleared at the start of a new task only with a prompt cache; --cache-ram 0 turns that off), the pool runs out part way through the new
    prompt: llama-server prints "failed to prepare attention ubatches / failed to find a memory slot", purges the idle slot and retries the same batch.
    Laptop repro 2026-12-10 (Qwen3.6-35B-A3B, ctx 52224, --cache-ram 0, two different 31k prompts): exactly those lines, and every request finished normally."""
    m = SLOT_PURGE_RE.search(line)
    if not m:
        return None
    return ("moe-cache: note: the 'failed to find a memory slot' / 'purging slot' lines above are llama-server's normal recovery, not a crash: its slots "
            f"share the one --ctx pool, so it dropped an idle conversation (slot {m.group(1)}, {m.group(2)} tokens) to make room and carried on with this "
            "request. That conversation is processed again if it comes back. One conversation at a time: -- -np 1 gives it the whole context")


def slow_path_note(line):
    """(kind, one plain sentence) when a server output line says a long-prompt block took the slow way, else None."""
    for kind, rx in SLOW_PATH_LINES:
        m = rx.search(line)
        if not m:
            continue
        if kind == "no-mem":
            need, free = int(m.group(1)), int(m.group(2))
            short = need - free
            return kind, (f"moe-cache: slow path: a long-prompt block ran on the CPU because the GPU had {free} MiB free and it needs {need} MiB"
                          + (f" (short by {short} MiB: close programs that use the GPU, or --vram / --moe-cache-mib a little lower)" if short <= 64 else
                             " (close programs that use the GPU, or lower --vram / --moe-cache-mib to leave room)")
                          + "; a block on the CPU took about 22 s instead of 9 s in our 128k-prompt measurement")
        return kind, {
            "no-op": "moe-cache: slow path: this GPU backend cannot compute some expert weights, so those blocks of a long prompt run on the CPU (slower prompts, answers are the same)",
            "no-ram": "moe-cache: slow path: a long-prompt block stays on the CPU because its experts are not in RAM (a bigger --ram or a smaller context lets the GPU do it)",
            "alloc": "moe-cache: slow path: the GPU would not give memory for a long-prompt block, so the next blocks run on the CPU for a while (free GPU memory: close programs that use it)",
            "no-pin": "moe-cache: slow path: no pinned host memory for the long-prompt block's result, so it is read back the plain way (a little slower, answers are the same)",
        }[kind]
    return None


GPU_OOM_RE = re.compile(r"ErrorOutOfDeviceMemory|Device memory allocation .* failed|cudaMalloc failed|CUDA error: out of memory|hipMalloc failed|"
                        r"(failed to allocate|unable to allocate) (Vulkan|CUDA|ROCm|HIP|SYCL)\w* (compute )?buffer|failed to allocate buffer for MoE cache", re.I)


# llama.cpp's own abort when its scheduler's hash set is full ("ggml-impl.h:330: fatal error", ggml_backend_sched_split_graph, found in llama.cpp's --fit probe):
# seen on the stock server too, with a q8_0 K and V cache on Granite 1B, at any context (2026-11-07). The launcher's q8_0 default from 128k on made it look like a 131072 crash.
GGML_ABORT_RE = re.compile(r"ggml-impl\.h:\d+: fatal error")


def kv_retry_cmd(cmd):
    """The command for the one f16 retry after llama.cpp aborted at load with a quantized KV cache this launcher chose: every -ctk / -ctv (long form too) whose type is not f16
    is dropped, so llama.cpp's f16 default applies to K and V alike. -> (new command, "K q8_0 / V q4_0"-style words for what was dropped), or (cmd, "") when there is nothing to
    drop. The KV ladder (LAUNCHER-1063) also picks K q8_0 / V q4_0 and q4_0 / q4_0: dropping only q8_0 values left V at q4_0 in the first case (a retry with f16 / q4_0, announced as
    f16) and changed nothing in the second (no retry at all). (Written by the outside review of 7c3d024; the caller only asks when the launcher chose the types.)"""
    names = {"-ctk": "K", "--cache-type-k": "K", "-ctv": "V", "--cache-type-v": "V"}
    new, was, i = [], {}, 0
    while i < len(cmd):
        if cmd[i] in names and i + 1 < len(cmd) and cmd[i + 1] != "f16":
            was[names[cmd[i]]] = cmd[i + 1]
            i += 2
            continue
        new.append(cmd[i])
        i += 1
    if not was:
        return list(cmd), ""
    return new, " / ".join(f"{k} {was[k]}" for k in ("K", "V") if k in was)


def oom_replan_free(a, tf, mm_bytes=0):
    """LAUNCHER-1182 (b)+(c): the free figure and reserve of the out-of-memory re-plans (the MoE re-plan and the cache fallback), from the fresh reading tf = (total, free) bytes taken
    after the failed load: the measured room when it is the smaller figure (Windows AMD / Intel; the driver's figure overstates the real room, LAUNCHER-1133), the same order as the
    plan's (gguf_plan.plan_free_bytes). Reserve: the user's --gpu-margin as given; on the room the 1.0 GB retry floor (2 GB with --leave-room) and no desk reserve on top (the room
    keeps the other programs' memory and its growth reserve); else the fresh desk reserve, at least 1.0 GB (2 with --leave-room). Returns (free bytes, reserve GB)."""
    from gguf_plan import plan_free_bytes, desk_reserve_gb
    mmb = ((mm_bytes + MMPROJ_VRAM_HEADROOM) if mm_bytes else 0) + int(getattr(a, "ngram_moe_bytes", 0) or 0)          # DEFAULTS-1703: + the MoE n-gram buffers; LAUNCHER-1324: the vision projector's weights and compute buffer, as gpu_room_inputs takes them off the plan's figure
    free, from_room = plan_free_bytes(tf[1], getattr(a, "room_gib", None), mmb)
    floor = max(1.0, LEAVE_ROOM_VRAM_GB if a.leave_room else 0)
    if a.gpu_margin is not None:
        return free, a.gpu_margin * 2**30 / 1e9
    return free, floor if from_room else max(desk_reserve_gb(*tf)[0], floor)


def dense_retry_free(a, machine, ls, mm_bytes=0, raw_out=None):
    """LAUNCHER-1324: the free GPU bytes for the dense out-of-memory retry: the user's own --vram (a.vram_user; a.vram may be the launcher's first Windows reading at plan time, stale
    after the failed load), else a fresh reading (the machine's, on Windows AMD / Intel llama-server's own free MiB with ttl=0), minus the vision projector's share as the plan took it."""
    user = getattr(a, "vram_user", a.vram)
    free = float(user) * 2**30 if user else None
    if free is None:
        try:
            free = machine.free_vram_bytes()
        except Exception:
            free = None
    if free is None and WINDOWS:
        g = pick_gpu_full(list_devices(ls, ttl=0))       # (device, name, free MiB, total MiB): the FREE figure is g[2], not the total g[3]
        free = g[2] * 2**20 if g and g[3] > 0 else None
    if raw_out is not None:
        raw_out.append(free)          # before the projector's share: what the retry line says is free now
    if free and mm_bytes:
        free = max(free - (mm_bytes + MMPROJ_VRAM_HEADROOM), 0.0)
    return free


def retry_free_source(machine):
    """LAUNCHER-1324: the source label of the fresh reading an out-of-memory re-plan used (so the 0.40 / 0.08 GiB gap matches the plan's): llama-server's own figure on Windows,
    else the machine's reading (nvidia-smi-free, nvidia-smi, amd-sysfs). Never the plan's label: with the user's --vram that is "user", but the retry reads the card again."""
    return "llama-server" if WINDOWS else (machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)


def cache_fallback_cmd(cmd, n_cpu_moe, ub=None):
    """LAUNCHER-1200: llama-server could not load with the cache the LAUNCHER chose (--gpu-cache auto / MIB, also the default): the same command without --moe-cache-mib, with the
    static plan (n_cpu_moe expert layers on the CPU, a smaller -ub when the static plan needs it). None when the command has no cache flag."""
    if "--moe-cache-mib" not in cmd or "--n-cpu-moe" not in cmd:
        return None
    new = list(cmd)
    i = new.index("--moe-cache-mib"); del new[i:i + 2]
    new[new.index("--n-cpu-moe") + 1] = str(n_cpu_moe)
    if ub and "-ub" in new and int(ub) < int(new[new.index("-ub") + 1]):
        new[new.index("-ub") + 1] = str(ub)
        if "-b" in new:
            new[new.index("-b") + 1] = str(max(int(ub), 2048))
    return new


def cache_fallback_retry(cmd, tf, tuned, tune_free, record_fail):
    """LAUNCHER-1200: the command for the one start without the launcher's GPU expert cache, or None (with one line saying why). tf = (total, free) GPU bytes read just now, or None;
    tune_free(tf) -> (n_cpu_moe, ub) of the plan without a cache for that free memory; tuned = the start's plan (its static layers and ub are used when tf is None);
    record_fail(mib, free_mib) -> True when the failed size was stored (only called with a free-memory reading: without one a later change could not be told from this failure)."""
    n_new = ub_new = None
    if tf:
        n_new, ub_new = tune_free(tf)
        free_txt = f"{tf[1] / 2**30:.1f} GiB free now"
    else:                                   # free memory cannot be read: the plan's own static answer (made with the free memory of the start, at the plan's own -ub)
        st = (tuned or {}).get("static_n_cpu_moe")
        if st is not None:
            n_new, ub_new = int(st), (tuned or {}).get("ub")
        free_txt = "free GPU memory unknown now, using the plan's static layers"
    new = cache_fallback_cmd(cmd, n_new, ub_new) if n_new is not None else None
    if not new:
        say("moe-cache: llama-server could not load with the GPU expert cache and no plan without it could be made (no free-memory reading, no static plan, or no --n-cpu-moe in the command): "
            "no second try. Use --gpu-cache off or a smaller --gpu-cache", err=True)
        return None
    mib = int(arg_after(cmd, "--moe-cache-mib"))
    saved = bool(tf) and record_fail(mib, tf[1] / 2**20)
    say(f"moe-cache: llama-server could not load with the GPU expert cache of {mib} MiB (not enough free GPU memory; {free_txt}): starting again once without "
        f"the cache, with {n_new} layers of experts on the CPU." + (" The next start plans a smaller cache or none." if saved else "") + " --gpu-cache off keeps it off", err=True)
    return new


def cache_oom_decision(cmd, launcher_cache, exact, engine):
    """LAUNCHER-1200: what the out-of-memory retry does with a command that has llama.cpp's GPU expert cache (--moe-cache-mib): "fallback" = start once without it (the cache is the
    launcher's own choice, not --exact, the stock engine: with the plugin the cache needs MOE_CACHE_GPU_CACHE in the environment too); "refuse" = your own cache flag, --exact or the
    plugin engine: no retry at all, the old retry would keep the cache and fail again; None = no cache in the command, the older retries apply."""
    if "--moe-cache-mib" not in cmd:
        return None
    return "fallback" if (launcher_cache and not exact and engine != "plugin") else "refuse"


def shrink_known_fail(gcmib, fail_mib):
    """The cache size (MiB) to plan after a recorded failure of fail_mib: unchanged below it, else 15 % under it in steps of 64 MiB, 0 (no cache) under 1536 MiB."""
    if not fail_mib or gcmib < fail_mib:
        return gcmib
    n = int(fail_mib * 0.85) // 64 * 64
    return n if n >= 1536 else 0


def kv_key(cmd):
    """The KV cache types of a command as the cache-failure record keys them (the one place, for saving and looking up)."""
    k, v = kv_given(cmd)              # flags, else LLAMA_ARG_CACHE_TYPE_K / _V (DeepSeek c203654e note 3)
    return (k or "f16", v or "f16")


def plan_known_cache(gcmib, st, auto_mib=None):
    """The cache size (MiB) to plan given the failure record st ({"fail_mib", "fails", "ok_mib"}, see load_record.lookup_cache_fail) and the tuner's own size from today's free
    memory (auto_mib, may be None): unchanged under the failed size; 0 (no cache) after two failures in a row; else the size that loaded before, else 15 % under the failed
    one, never over the tuner's size."""
    if not st or gcmib < st["fail_mib"]:
        return gcmib
    if st.get("fails", 1) >= 2:
        return 0
    n = st["ok_mib"] if st.get("ok_mib") else shrink_known_fail(gcmib, st["fail_mib"])
    if n and auto_mib and auto_mib > 0:
        n = min(n, auto_mib // 64 * 64)
    return n if n >= 1536 else 0


def apply_cache_record(a, cmd, machine, ls, model, ctx, tuned):
    """LAUNCHER-1200: on the FINAL command (so the KV types are the ones the load will use), a cache size that failed to load here before is planned smaller or dropped.
    Edits cmd in place and returns the new size (MiB, 0 = no cache) or None when nothing changed. The record is not trusted when more GPU memory is free now than after the failure."""
    if "--moe-cache-mib" not in cmd or not LAUNCHER_CACHE[0]:
        return None
    rid = cache_record_ident(a, machine, ls, model)
    if not rid:
        return None
    try:
        cur = int(arg_after(cmd, "--moe-cache-mib"))
        st = rid[0].lookup_cache_fail(CACHE_DIR, rid[1], rid[2], rid[3], int(arg_after(cmd, "-c", "--ctx-size") or ctx), kv_key(cmd), "stock", free_now_mib=getattr(a, "plan_free_mib", None))
    except Exception:
        return None
    new = plan_known_cache(cur, st, (tuned or {}).get("gpu_cache_mib"))
    if not st or new == cur:
        return None
    if new:
        cmd[cmd.index("--moe-cache-mib") + 1] = str(new)
    else:
        static = (tuned or {}).get("static_n_cpu_moe")
        nc = cache_fallback_cmd(cmd, static, (tuned or {}).get("ub")) if static is not None else None      # the static plan was made at the plan's own -ub
        if not nc:
            return None                          # no static plan to fall back to: the cache stays, the out-of-memory retry decides at load
        cmd[:] = nc
        LAUNCHER_CACHE[0] = False
    say(f"moe-cache: a GPU expert cache of {st['fail_mib']} MiB did not load here before (out of GPU memory; {st['fails']} failed start(s)): " + (f"planning {new} MiB instead" if new else "no cache this time"))
    return new


def cache_record_ident(a, machine, ls, model):
    """(load_record module, GPU identity, llama.cpp build id, model id) for the cache-failure record, or None (record off, --vram given, something unknown). Never raises."""
    try:
        if not load_record_on() or getattr(a, "vram_user", a.vram):
            return None
        planner_path()
        import load_record as lr
        gid = (machine.gpu_identity() if hasattr(machine, "gpu_identity") else "") or getattr(a, "plan_gpu_ident", "")
        build, mid = lr.build_id(ls), lr.model_id(model)
        return (lr, gid, build, mid) if (gid and build and mid) else None
    except Exception:
        return None


START_CHECK_DONE = threading.Event()      # ENGINE-1617 N1: set = no start check is pending; the slot restores (--project, --agent warm start) wait for it so the check never shares a slot with a restore
START_CHECK_DONE.set()


def start_check_wait(timeout=900):
    START_CHECK_DONE.wait(timeout)


def probe_check(probe, seen, p):
    """ENGINE-1617: the start check on a server that just answered /health. True = go on. False = it answered garbage: seen["probe_bad"] holds the reason and the server
    was asked to stop (terminate, kill after 20 s); the caller restarts or refuses. A check that cannot run never blocks (a note, True)."""
    t0 = time.monotonic()
    try:
        ok, why, cached = probe["run"]()
    except Exception as e:                      # the check is a safety net: its own failure is never a reason to stop a server
        say(f"moe-cache: start check could not run ({type(e).__name__}: {e}); the server starts without it", err=True)
        START_CHECK_DONE.set()
        return True
    if ok:
        if why:
            say(f"moe-cache: start check: {why}", err=True)
        elif not cached and probe.get("say_ok"):
            say(probe["say_ok"], err=True)
        elif not cached:
            say(f"moe-cache: start check passed ({time.monotonic() - t0:.1f} s, remembered for these settings; about half of it a first request would pay on a cold model anyway)", err=True)
        START_CHECK_DONE.set()
        return True
    seen["probe_bad"] = why
    try:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
    except OSError:
        pass
    return False


def run_child(cmd, env, port=None, expect_plugin=False, mem_limit=None, allow_sleep=False, oom_retry=None, kv_retry=None, tune_retry=None, mtp_added=None, probe=None, probe_retry=None):
    """run_child_once, and when llama-server stops before it is ready because the GPU ran out of memory at load (another program took the memory
    after the plan was made: desktop PC 2026-10-30, the control page planned with 13.4 GiB free), ask `oom_retry()` for a new command (it measures the
    free GPU memory again and plans again) and start once more. One retry only."""
    global STOP_ASKED
    STOP_ASKED = False        # DeepSeek c3fbbc69 F1: a stop from an earlier call in this process does not block this one's retries
    with OwnsPort(port):
        return _run_child(cmd, env, port, expect_plugin, mem_limit, allow_sleep, oom_retry, kv_retry, tune_retry, mtp_added, probe, probe_retry)


def _run_child(cmd, env, port, expect_plugin, mem_limit, allow_sleep, oom_retry, kv_retry=None, tune_retry=None, mtp_added=None, probe=None, probe_retry=None):
    pkw = {"probe": probe} if probe else {}
    rc, seen = run_child_once(cmd, env, port, expect_plugin, mem_limit, allow_sleep, mtp_added=mtp_added, **pkw)
    if seen.get("probe_bad") and not STOP_ASKED:
        # ENGINE-1617: the server answered the start check with garbage and was stopped. One restart at -ub 2048 when the long-prompt mode was the launcher's choice
        # (probe_retry gives the new command and says why); otherwise, or when the second start is garbage too, refuse with the fix to try.
        new = probe_retry(seen["probe_bad"]) if probe_retry else None
        if new:
            second = dict(probe, run=probe["run_again"], retry_done=True) if probe.get("run_again") else None
            rc2, seen2 = run_child_once(new[0], new[1], port, expect_plugin, mem_limit, allow_sleep, final=True, mtp_added=mtp_added, **({"probe": second} if second else {}))
            if seen2.get("probe_bad") and not STOP_ASKED:
                rc3 = _start_without_mtp(probe, new[0], new[1], seen2["probe_bad"], port, expect_plugin, mem_limit, allow_sleep)
                if rc3 is not None:
                    return rc3
                START_CHECK_DONE.set()
                say(probe_refusal(probe, seen2["probe_bad"], retried=True), err=True)
                return 3
            return rc2
        rc3 = _start_without_mtp(probe, cmd, env, seen["probe_bad"], port, expect_plugin, mem_limit, allow_sleep)
        if rc3 is not None:
            return rc3
        START_CHECK_DONE.set()
        say(probe_refusal(probe, seen["probe_bad"], retried=False), err=True)
        return 3
    quiet = (rc & 0xFFFFFFFF) == 0xC000013A if WINDOWS else rc in (-signal.SIGINT, -signal.SIGTERM, 130, 143)
    quiet = quiet or bool(seen.get("user_stop"))       # audit 2026-12-06 row 9 (critic): a server the launcher ended after Ctrl-C (terminate / kill, exit -9 or 1) is a stop, never a failure to retry
    def stopped():
        """A stop came: this server's own (quiet), or a SIGTERM after it ended (STOP_ASKED). Read again at each retry gate and right before a retry starts
        (DeepSeek 62d202bd item 2, c3fbbc69 C3): a stop that lands while the retry is being planned still wins."""
        return quiet or STOP_ASKED
    if getattr(seen.get("guard"), "stopped", None):
        # LAUNCHER-1029: the commit guard ended llama-server because free commit ran out. TerminateProcess gives exit code 1 (not "quiet"), and a log with an out-of-memory
        # line would then start a second load from the same low commit: the thing the guard exists to prevent. No retry; the guard's reason is already said.
        say_exit(rc, seen, expect_plugin and port)
        return rc
    if rc not in (0, None) and not stopped() and tune_retry and not seen["ready"]:
        # LAUNCHER-1045: the server did not come up with a plan the auto-tune picked: the pick is marked bad and the plan as it is starts once. The other retries still apply to that
        # load (a start without the GPU cache keeps the out-of-memory and KV retries as before); a plan WITH the cache keeps only the out-of-memory retry, which is the cache fallback
        # (LAUNCHER-1200: so a cache plan can make three loads in the worst case: picked plan, plan as it is, no cache)
        new = tune_retry(rc, seen)
        if new and not stopped():
            return _run_child(new[0], new[1], port, expect_plugin, mem_limit, allow_sleep, oom_retry, None if "--moe-cache-mib" in new[0] else kv_retry, None, mtp_added)
    if rc not in (0, None) and not stopped() and kv_retry and seen.get("kvabort") and not seen["ready"]:
        # The known abort (Granite 1B, 63a07fa) prints only "ggml-impl.h:NNN: fatal error", nothing about the KV type, so the text cannot be narrowed further; the retry is
        # limited instead to: an abort before the server was ready, a q8_0 KV cache this launcher chose (kv_retry is None otherwise), and ONE retry. The matched line is logged.
        new = kv_retry()
        if new and not stopped():
            say(f"moe-cache: abort line that triggered the f16 KV retry: {seen['kvabort']}", err=True)
            return run_child_once(new, env, port, expect_plugin, mem_limit, allow_sleep, final=True, mtp_added=mtp_added)[0]
    if rc not in (0, None) and not stopped() and oom_retry and seen["oom"] and not seen["ready"]:
        new = oom_retry()
        if new and not stopped():
            return run_child_once(new, env, port, expect_plugin, mem_limit, allow_sleep, final=True, mtp_added=mtp_added)[0]
    if STOP_ASKED:
        seen = dict(seen, user_stop=True)       # DeepSeek c3fbbc69 F3: the exit line knows a stop came
    say_exit(rc, seen, expect_plugin and port)
    return rc


def _start_without_mtp(probe, cmd, env, why, port, expect_plugin, mem_limit, allow_sleep):
    """DEFAULTS-1613: the start check failed on a server with the MTP the launcher put on (the default): one more start without it (probe["mtp_retry"], set up by
    start_check_config). None when there is nothing to take off (your own --mtp or speculation, MTP off) or a stop came; else the exit code (3 = garbage without MTP too)."""
    m = probe.get("mtp_retry") if probe else None
    got = m(cmd, why) if m and not STOP_ASKED else None
    if not got:
        return None
    new_cmd, run3 = got
    third = dict(probe, run=run3, retry_done=True, say_ok=probe.get("say_ok_mtp"))
    rc3, seen3 = run_child_once(new_cmd, env, port, expect_plugin, mem_limit, allow_sleep, final=True, mtp_added=False, probe=third)
    if seen3.get("probe_bad") and not STOP_ASKED:
        START_CHECK_DONE.set()
        say(probe_refusal(probe, seen3["probe_bad"], retried=True, without_mtp=True), err=True)
        return 3
    return rc3


def probe_refusal(probe, why, retried, without_mtp=False):
    """The text of a refused start (ENGINE-1617): what happened, with which settings, what to try."""
    first = f"moe-cache: start check FAILED: llama-server answered a plain 8-token request with {why}" + (" again, after the restart without MTP" if without_mtp else " again, after the restart at -ub 2048" if retried else "") + \
            f" (settings: {probe.get('settings', 'as planned')}). Its answers would be garbage, so it was stopped. "
    tries = ("Try: --exact (plain llama.cpp settings), a smaller --ub, --no-long-prompt, -- -fa off, or a different --n-cpu-moe; if --exact fails too the cause is the model file or "
             "this llama.cpp build: report it with the model name, the build and the first lines above (the project's GitHub issues). --no-start-check (or MOE_CACHE_START_CHECK=0) starts without the check.")
    return first + tries


# Game launchers that keep an embedded browser running. Only the EA app is measured (2026-11-01, paired, Flash-Next 34k: prompts 249 -> 192 tok/s, decode 28 -> 24);
# the others are the same kind of program and are named as untested.
HEAVY_BACKGROUND = {"eadesktop.exe": "EA app", "epicgameslauncher.exe": "Epic Games Launcher", "battle.net.exe": "Battle.net", "upc.exe": "Ubisoft Connect"}


def heavy_background_apps(csv_text):
    """Names of the programs in HEAVY_BACKGROUND found in `tasklist /FO CSV /NH` output."""
    found = {row.split('","')[0].strip('"').lower() for row in csv_text.splitlines()}
    return [name for exe, name in HEAVY_BACKGROUND.items() if exe in found]


# What is using the GPU and the CPU right now (Windows). The numbers are what Windows' own counters say over a few seconds; nothing here claims a
# program slows moe-cache down except the EA app, which was measured (paired, 2026-11-01; with it open the GPU's graphics engine was 27-29 % busy
# with it and 10 % with the desktop compositor, prompts ran 23 % slower, decode 14 % slower; quiet PC 2026-11-02: prompts the same, decode 8-9 % slower. It depends on how much it draws).
BUSY_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
$n = @{}; Get-Process | ForEach-Object { $n[[string]$_.Id] = $_.ProcessName }
$c1 = @{}; Get-Process | ForEach-Object { $c1[[string]$_.Id] = $_.TotalProcessorTime.TotalSeconds }
$g = (Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 3).CounterSamples
$e = @{}
foreach ($s in $g) { if ($s.InstanceName -match 'pid_(\d+)_.*engtype_(\w+?)(?:_\d+)?$' -or $s.InstanceName -match 'pid_(\d+)_.*engtype_(\w+)') { $k = $Matches[1] + '|' + $Matches[2]; $e[$k] += $s.CookedValue / 3 } }
foreach ($k in $e.Keys) { $p = $k.Split('|'); if ($e[$k] -ge 0.5) { "gpu`t$($n[$p[0]])`t$($p[1])`t$([math]::Round($e[$k],1))" } }
(Get-Counter '\GPU Process Memory(*)\Dedicated Usage').CounterSamples | ForEach-Object { if ($_.CookedValue -ge 100MB -and $_.InstanceName -match 'pid_(\d+)_') { "mem`t$($n[$Matches[1]])`t$([int]($_.CookedValue/1MB))" } }
Get-Process | ForEach-Object { $d = $_.TotalProcessorTime.TotalSeconds - $c1[[string]$_.Id]; if ($c1.ContainsKey([string]$_.Id) -and $d -ge 0.3) { "cpu`t$($_.ProcessName)`t$([math]::Round($d / 3 * 100))" } }
"""
STOP_REPEAT_S = 2.0          # DeepSeek 73a87bcd item 2: a second SIGTERM this long after the one passed on kills a server that did not exit (sooner ones are repeats)
STOP_TERM_S, STOP_KILL_S = 30.0, 45.0          # row 9: seconds after the first Ctrl-C before the launcher terminates / kills a server that did not exit
BUSY_SKIP = {"idle", "system", "dwm", "csrss", "llama-server", "python", "pythonw", "powershell", "pwsh", "conhost", "moe-cache", "memory compression", "registry"}
BUSY_LIMITS = {"gpu": 5.0, "mem": 1000.0, "cpu": 50.0}     # % of the engine, MB of GPU memory, % of one core: below these nothing is said


def parse_busy(text):
    """Programs above the limits, from the tab-separated lines of BUSY_SCRIPT, busiest first: [{"name", "kind", "value", "what"}]."""
    sums = {}
    for line in text.splitlines():
        f = line.rstrip("\r").split("\t")
        if len(f) < 3 or f[0] not in BUSY_LIMITS or f[1].lower() in BUSY_SKIP or not f[1]:
            continue
        try:
            val = float(f[-1])
        except ValueError:
            continue
        key = (f[0], f[1])
        if f[0] == "gpu" and f[2].lower() not in ("3d", "compute", "computeengine"):
            continue                   # copy and video engines do not compete with the expert uploads and compute
        sums[key] = sums.get(key, 0.0) + val
    out = []
    for (kind, name), val in sums.items():
        if val >= BUSY_LIMITS[kind]:
            what = {"gpu": f"{val:.0f} % of the GPU's graphics and compute engines", "mem": f"{val / 1024:.1f} GB of GPU memory", "cpu": f"{val / 100:.1f} CPU cores"}[kind]
            out.append({"name": name, "kind": kind, "value": val, "what": what})
    return sorted(out, key=lambda r: (r["kind"] != "gpu", -r["value"]))


def busy_programs(timeout=30):
    """Windows only: what is using the GPU and CPU for about 3 seconds. [] elsewhere or when PowerShell fails."""
    if not WINDOWS:
        return []
    try:
        r = subprocess.run([win_tool("powershell"), "-NoProfile", "-NonInteractive", "-Command", BUSY_SCRIPT], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except Exception:
        return []
    return parse_busy(r.stdout)


def busy_note(item):
    """One sentence for a program from busy_programs(): what Windows measured, and what closing it is worth (measured only for the EA app)."""
    base = f"{item['name']} is using {item['what']} right now."
    if item["name"].lower().startswith(("eacef", "eadesktop", "eabackground", "ealocal")):
        return base + " Closing it: on our test PC decode and long prompts were faster, depending on how much it draws; your machine can differ."
    return base + " Closing it: not measured for this program."


def warn_heavy_background():
    """Windows only; a failed tasklist or PowerShell says nothing."""
    try:
        r = subprocess.run([win_tool("tasklist"), "/FO", "CSV", "/NH"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
    except Exception:
        return
    named = heavy_background_apps(r.stdout)
    for name in named:
        if name == "EA app":
            say("moe-cache: the EA app is open: close it for full speed (on our test PC with it open decode and long prompts were slower, depending on how much it draws; your machine can differ)", err=True)
        else:
            say(f"moe-cache: {name} is open: if speed is low, close it (not measured for this program; on our test PC the EA app cost up to 23 %)", err=True)
    if "EA app" in named:
        return
    # audit 2026-12-06 row 8: the busy-programs sample takes 3 s or more (PowerShell start + a 3 s counter); it ran in line before every real Windows start. Now a daemon thread
    # says its lines when the sample is done (a hint while the model loads); the start does not wait for it.
    def _busy_hint():
        try:
            for item in busy_programs()[:3]:       # not the EA app (already named): programs busy on the GPU or CPU in the last seconds
                say("moe-cache: " + busy_note(item), err=True)
        except Exception:
            pass
    if not getattr(_TL, "quiet", 0):          # a caller that wants the plan as data (--plan-json, a re-plan) gets no thread that prints on its own
        threading.Thread(target=_busy_hint, daemon=True, name="busy-hint").start()


EXIT_CRASH_RCS = (-signal.SIGSEGV, -signal.SIGABRT, -signal.SIGBUS, 139, 134, 135) if hasattr(signal, "SIGBUS") else (-signal.SIGSEGV, -signal.SIGABRT, 139, 134)


def file_mtime(path):
    """The modification time of a file, or None (no path, no file)."""
    try:
        return os.stat(path).st_mtime_ns if path else None
    except OSError:
        return None


def say_exit(rc, seen, with_ready):
    g = seen.get("guard")
    if g is not None and g.min_free is not None and g.min_free < g.soft:
        say(f"moe-cache: memory guard: the lowest {g.label} seen while llama-server ran was {g.min_free / 1e9:.1f} GB (warning line {g.soft / 1e9:.1f} GB)", err=True)
    if g is not None and g.stopped:
        say("moe-cache: llama-server was stopped by the memory guard (see the WARNING above); it did not crash", err=True)
        return
    quiet = (rc & 0xFFFFFFFF) == 0xC000013A if WINDOWS else rc in (-signal.SIGINT, -signal.SIGTERM, 130, 143)   # Ctrl-C / terminate
    if seen.get("user_escalated") and not quiet:
        say("moe-cache: llama-server was stopped by the launcher after Ctrl-C or SIGTERM (it did not exit by itself" + (f": killed, {seen['stop_why']})" if seen.get("stop_why") else ")"), err=True)
        return
    if seen.get("user_stop") and not WINDOWS and rc in EXIT_CRASH_RCS:       # LAUNCHER-1630: a crash AFTER the stop we asked for, on a machine with the NVIDIA Linux driver
        ln = nvidia_exit_crash_line(seen, nvidia_driver_version())
        if ln:
            say(ln, err=True)
            return
    quiet = quiet or (bool(seen.get("user_stop")) and rc == 1)       # LAUNCHER-1623: llama-server's own exit code 1 after a SIGTERM / Ctrl-C we asked for is a clean stop; a signal death (SIGKILL, SIGSEGV) after the stop is still said (tests/launcher_audit_fixes_test.py)
    if rc not in (0, None) and not quiet:
        say("moe-cache: " + exit_reason(rc, seen["ready"] if with_ready else None, after_stop=bool(seen.get("user_stop"))) + (f"; last plugin line: {seen['last']}" if seen["last"] else ""), err=True)


def meminfo_available():
    """MemAvailable in bytes (Linux), None elsewhere or when unreadable."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024.0
    except (OSError, ValueError):
        pass
    return None


GUARD_SAVE_WAIT_S = 1.0      # seconds the guard's stop waits for a profile save (LAUNCHER-991 review: it used to wait up to 10 s while free commit was already under the hard floor)


def guard_stop(p, env, free, hard, request_save=None, windows=None):
    """The commit guard's stop of llama-server `p`: free commit is already under the hard floor, so every second counts. A profile save is tried first only on Windows with a
    profile, only while `free` is not under half the hard floor (then it terminates at once), and waits at most GUARD_SAVE_WAIT_S s; then the process is terminated whatever the save did."""
    save = request_save or win_request_save
    if (WINDOWS if windows is None else windows) and env.get("MOE_CACHE_PROFILE") and (free is None or free >= hard / 2):
        try:
            save(p.pid, env["MOE_CACHE_PROFILE"], timeout=GUARD_SAVE_WAIT_S, proc=p)      # TerminateProcess would lose what the cache learned
        except Exception:
            pass
    try:
        p.terminate()
    except OSError:
        pass


def start_commit_guard(p, env, say_fn=None, probe=None, loading=None):
    """LAUNCHER-991, run-time guard: while llama-server (process p) runs, poll free commit (Windows) or MemAvailable (Linux) every 2 s (every 0.25 s while `loading()` is true: a Vulkan load can take several GB in one call). Under the soft line (max(6 GB, 12.5 % of
    the commit limit) on Windows) a loud 'moe-cache: WARNING' line goes to the terminal, which the Monitor and the control page lift from the log; under the hard line (2 GB;
    Linux 1 GB) llama-server is stopped cleanly and the reason said, before the system starts killing programs. Windows stops by default; Linux only warns unless
    MOE_CACHE_COMMIT_GUARD=stop (the Linux line is not measured). =warn only warns, =off is off.
    Returns the guard (its .stopped holds the reason after a stop) or None."""
    planner_path()
    import commit_guard as cgd
    asked = env.get("MOE_CACHE_COMMIT_GUARD", os.environ.get("MOE_CACHE_COMMIT_GUARD"))
    mode = cgd.parse_mode(asked if asked else ("stop" if WINDOWS else "warn"))      # Linux warns only until the 1 GiB MemAvailable line is measured on real loads
    if mode == "off":
        return None
    say_fn = say_fn or (lambda m: say(m, err=True))
    if WINDOWS:
        limit = win_commit()[0]
        if not limit:
            say_fn("moe-cache: warning: Windows did not report the commit limit: the memory guard is off for this run")
            return None
        probe = probe or (lambda: win_commit()[1])
        soft, hard, label = cgd.soft_floor(limit), cgd.HARD_FLOOR, "free commit"
    else:
        tot = mem_total()
        if not tot:
            say_fn("moe-cache: warning: the machine's memory size is unknown: the memory guard is off for this run")
            return None
        probe = probe or meminfo_available
        (soft, hard), label = cgd.linux_floors(tot), "available memory"
    def stop(reason):
        guard_stop(p, env, g.last_free if g else None, hard)
    g = cgd.CommitGuard(probe, say_fn, stop, soft, hard, mode, label=label, loading=loading)
    g.start(lambda: p.poll() is None)
    return g


def proc_resident_bytes(pid):
    """Resident memory of one process in bytes (mapped model pages + private): Windows GetProcessMemoryInfo WorkingSetSize, Linux /proc/PID/status VmRSS; None when unreadable."""
    try:
        if WINDOWS:
            import ctypes
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            k = ctypes.WinDLL("kernel32", use_last_error=True); ps = ctypes.WinDLL("psapi", use_last_error=True)      # own instances: the types set here do not touch ctypes.windll
            k.OpenProcess.restype, k.OpenProcess.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k.CloseHandle.restype, k.CloseHandle.argtypes = wintypes.BOOL, [wintypes.HANDLE]
            ps.GetProcessMemoryInfo.restype, ps.GetProcessMemoryInfo.argtypes = wintypes.BOOL, [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return None
            try:
                c = PMC(); c.cb = ctypes.sizeof(PMC)
                return float(c.WorkingSetSize) if ps.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb) else None
            finally:
                k.CloseHandle(h)
        for line in open(f"/proc/{int(pid)}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024.0
    except Exception:
        pass
    return None


def ram_note_probe(pid):
    """(server resident, available physical RAM, total RAM) in bytes for the RAM note; Windows: GetProcessMemoryInfo + GlobalMemoryStatusEx, Linux: /proc/PID/status + MemAvailable."""
    srv = proc_resident_bytes(pid)
    if WINDOWS:
        tot, av = win_memory()
    else:
        tot, av = mem_total(), meminfo_available()
    return None if srv is None or not tot or av is None else (srv, float(av), float(tot))


def start_ram_note(p, env, say_fn=None, probe=None):
    """LAUNCHER-1145: while llama-server (process p) runs, ONE plain line (planner/commit_guard.py RamNote) when it holds a big part of the RAM and what is left is low, so the owner knows
    why the desktop got slow (other programs paged out). Read-only, rate limited (30 min), MOE_CACHE_RAM_NOTE=0 turns it off. Returns the note or None."""
    if env.get("MOE_CACHE_RAM_NOTE", os.environ.get("MOE_CACHE_RAM_NOTE", "")) == "0":
        return None
    planner_path()
    import commit_guard as cgd
    n = cgd.RamNote(probe or (lambda: ram_note_probe(p.pid)), say_fn or (lambda m: say(m, err=True)))
    n.start(lambda: p.poll() is None)
    return n


_LOAD_RECORDER = [None]         # planner map fix 1: a function cmd -> planner/load_record.Recorder (or None) for the launch running now; set by run_launch_plan


def user_set_log_verbosity(cmd, env):
    """The user chose llama-server's log level (flag after -- or LLAMA_ARG_LOG_VERBOSITY): the launcher then neither raises it nor hides lines."""
    return any(x in ("-lv", "--verbosity", "--log-verbosity", "-v", "--verbose", "--log-verbose") or x.startswith(("--verbosity=", "--log-verbosity="))
               for x in cmd) or "LLAMA_ARG_LOG_VERBOSITY" in env or "LLAMA_ARG_LOG_VERBOSE" in env or log_prefix_off(cmd, env)


def log_prefix_off(cmd, env):
    """The user turned llama-server's log timestamps or prefix off: the extra lines could not be told apart, so the level is left alone (critic L2)."""
    if any(x in ("--no-log-timestamps", "--no-log-prefix") for x in cmd):
        return True
    for flag, var in (("--log-timestamps", "LLAMA_ARG_LOG_TIMESTAMPS"), ("--log-prefix", "LLAMA_ARG_LOG_PREFIX")):
        v = arg_after(cmd, flag) if flag in cmd else env.get(var)
        if v is not None and str(v).strip().lower() in ("0", "off", "false", "no"):
            return True
    return False


FREE_DRIFT_MIB = 256           # the free GPU memory may move this much between the plan and the first load before the learned gap is dropped
RECORD_SKIP_FLAGS = ("-ot", "--override-tensor", "-ts", "--tensor-split", "-sm", "--split-mode", "-mg", "--main-gpu")     # not --device: the launcher sets it itself for the GPU it picked


def make_load_recorder(plan):
    """For a real start: a function cmd -> Recorder that stores what this load measured (planner/load_record.py); see load_recorder_for."""
    return load_recorder_for(plan.a, plan.cmd, plan.machine, plan.ls, plan.model, plan.ctx, plan.engine)


def free_before_load(machine, fallback):
    """The free GPU memory (MiB) read now, just before a load starts; the plan's figure when the machine cannot read it."""
    try:
        v = machine.free_vram_bytes()
        return v / 2**20 if v else fallback
    except Exception:
        return fallback


def _gap_stock(rec):
    """LAUNCHER-1690: a load whose ready-time overhead is learned (plain llama-server). The same test as learn_ready_gap's (critic 94ccb03d F6)."""
    return rec is not None and str((getattr(rec, "ctx", None) or {}).get("engine") or "stock") == "stock"


def room_watch_start(rec, cmd, pid, seen, alive, windows=None, real_room=None, cache_dir=None, watch=None, thread=True):
    """LAUNCHER-1131 / LAUNCHER-1690: start the Windows room watch for a running server (paging detector, learned ceiling, load measurement, and on a plain llama-server load
    the ready-time overhead from its own dedicated GPU memory). Rule 8 (PC Part 4b 12-25: a stock start learned nothing and said nothing): where the watch is the only way this
    load's overhead can be learned (Windows, plain llama-server, no free-memory reading: AMD / Intel cards; critic 94ccb03d F1), every way it ends without a figure says one line,
    and its first reading is said. windows, real_room, cache_dir, watch (real_room.watch_room) and thread=False are for tests. Never raises."""
    windows = WINDOWS if windows is None else windows
    real_room = REAL_ROOM if real_room is None else real_room
    cache_dir = CACHE_DIR if cache_dir is None else cache_dir
    if not windows or "--device none" in " ".join(cmd):
        return None
    only = _gap_stock(rec) and (getattr(rec, "ctx", None) or {}).get("free_before_raw") is None       # the watch is the only overhead reading for this load
    tail = "; the next start plans with what was learned before (no change in what is learned, only in what is said)"
    try:
        sys.path.insert(0, os.path.join(HERE, "planner"))
        import real_room as rr
    except Exception as e:
        if only:
            say(f"moe-cache: GPU overhead: not learned for this load (the GPU room watch could not be loaded: {type(e).__name__}: {e}){tail}", err=True)
        return None
    if not real_room.get("device"):
        if only:
            try:
                off = not rr.enabled()
            except Exception:
                off = False
            say_once("gap_nowatch", "moe-cache: GPU overhead: not learned for this load (no GPU room watch on this start: "
                     + ("MOE_CACHE_LEARN_ROOM=0" if off else "the GPU's per-process counters were not set up when it was planned") + f"){tail}", err=True)
        return None
    dev, done = real_room["device"], []
    def first_reading(ded, sha):
        if done:
            return
        done.append(1)                    # the first reading after the load: the overhead (first, critic F4a), then the buffers and counters as this plan's measurement
        if only:
            say(f"moe-cache: GPU room watch: first reading after ready: llama-server's own dedicated GPU memory {ded:.0f} MiB, shared {sha or 0:.0f} MiB", err=True)
        if rec is not None and ded is not None:
            try:
                learn_ready_gap(rec, dedicated_mib=ded)       # LAUNCHER-1690: Windows has no free-memory reading; llama-server's own counter instead
            except Exception as e:
                if only:
                    say(f"moe-cache: GPU overhead: not learned for this load ({type(e).__name__}: {e}){tail}", err=True)
        try:
            b = rr.parse_load_buffers(seen.get("buf", []))
            if b:
                rr.measure_save(cache_dir, cmd, dev, b, ded, sha)
        except Exception:
            pass
    def run():
        try:
            (watch or rr.watch_room)(pid, dev, cache_dir, lambda m: say(m, err=True), alive, lambda: seen.get("ready"),
                                     room_mib=real_room.get("room_mib"), others_mib=real_room.get("others_mib"), on_reading=first_reading,
                                     **({"pinned": lambda: pinned_now(seen)} if watch is None else {}))
        except Exception as e:
            if only and not done:
                say(f"moe-cache: GPU overhead: not learned for this load (the GPU room watch stopped: {type(e).__name__}: {e}){tail}", err=True)
                done.append(1)
        if only and not done:
            say("moe-cache: GPU overhead: not learned for this load (the GPU room watch ended before its first reading: the server ended or never became ready, "
                f"or the GPU's per-process counter could not be read){tail}", err=True)
    if thread:
        threading.Thread(target=run, daemon=True).start()
    else:
        run()
    return True


def learn_ready_gap(rec, dedicated_mib=None):
    """LAUNCHER-1690: after "model loaded", what the load held on the GPU beyond its printed buffers, stored for the next start of this machine and build (the
    largest of its last 8, a lone outlier left out) and said in one line. Learned on plain llama-server's loads only: the plugin allocates its long-prompt block and
    cache banks after the server is ready, which would read as overhead (the plugin's plan reads plain llama-server's figure). Two readings:
    - dedicated_mib given (Windows: llama-server's own '\\GPU Process Memory' dedicated usage, read after ready by the room watch): that minus the buffers;
    - else the machine's free memory just before the server started minus after the load (nvidia-smi, amdgpu sysfs), minus the buffers.
    Windows AMD / Intel cards have no free-memory reading (free_vram_bytes is None there), so the first path is the one our test PC uses."""
    try:
        planner_path()
        import load_record as lr
        c = rec.ctx
        last = getattr(rec, "last_rec", None)
        if c.get("ready_gap_saved"):
            return None
        if str(c.get("engine") or "stock") != "stock":
            return None                        # the plugin's plan uses plain llama-server's figure (no line: nothing is wrong)
        if not last:
            if dedicated_mib is not None:      # LAUNCHER-1690 rule 8 (PC 4b 12-25: nothing learned, nothing said): the Windows reading came, the load's buffers did not
                say(f"moe-cache: GPU overhead: not learned from this load (llama-server's own dedicated GPU memory read {dedicated_mib:.0f} MiB, but this load's buffer sizes "
                    "were not parsed by then); the next start plans with what was learned before", err=True)
            return None
        if c.get("mmproj"):
            return None                        # critic 818d126c M1: a projector's memory would read as overhead (the exit-table path skips it too; no line: nothing is wrong)
        if not last.get("model_mib"):
            say("moe-cache: GPU overhead: not learned from this load (llama-server printed no model buffer size); the next start plans with what was learned before", err=True)
            return None
        used = sum(float(last.get(k) or 0) for k in ("model_mib", "context_mib", "compute_mib", "draft_mib"))
        if dedicated_mib is not None:
            gap, how = lr.process_gap(last, dedicated_mib), f"llama-server's own dedicated GPU memory {dedicated_mib:.0f} MiB minus its buffers {used:.0f} MiB"
            why = None if gap is not None else (f"llama-server's own dedicated GPU memory {dedicated_mib:.0f} MiB is below its printed buffers {used:.0f} MiB"
                                                if dedicated_mib < used else f"{dedicated_mib - used:.0f} MiB is outside 0..{lr.READY_GAP_CAP_MIB} MiB")
        else:
            before, reader = c.get("free_before_raw"), c.get("read_free_mib")
            if reader is None:
                return None
            after = reader() if before is not None else None
            if before is None:
                return None                    # this machine cannot read its free memory: Windows learns from the process counter instead (no line here)
            gap = lr.ready_gap(last, before, after)
            how = f"free memory before the load {before:.0f} MiB minus after {after if after is None else round(after)} MiB minus its buffers {used:.0f} MiB"
            why = None if gap is not None else lr.ready_gap_why(last, before, after)
        if gap is None:
            say(f"moe-cache: GPU overhead: not learned from this load ({why}); the next start plans with what was learned before", err=True)
            return None
        use = lr.save_ready_gap(c["cache_dir"], c["machine"], c["build"], "stock", c.get("free_source"), gap)
        c["ready_gap_saved"] = True
        if use is None:
            say(f"moe-cache: GPU overhead: this load held {gap:.0f} MiB beyond its buffers at ready time, but it could not be stored (the next start plans with what was learned before)", err=True)
            return gap
        say(f"moe-cache: GPU overhead: this load held {gap:.0f} MiB beyond its buffers at ready time ({how}); "
            f"the next start plans with {round(use)} MiB (the largest of the last loads, one figure far above the rest left out)", err=True)
        return gap
    except Exception as e:
        say(f"moe-cache: GPU overhead: not learned from this load ({type(e).__name__}: {e})", err=True)          # critic O6, rule 8: never silent
        return None


def load_recorder_for(a, plan_cmd, machine, ls, model, ctx, engine, fit_probe=True):
    """A function cmd -> Recorder that stores what one load of llama-server measured (planner/load_record.py), keyed by this machine's GPU and driver, the llama.cpp
    build and the model; None when the record is off (MOE_CACHE_LOAD_RECORD=0), --vram was given, the GPU or build is unknown, or the plan places no experts. Used for the
    real start and for the auto-tune's probe loads (follow-up 2: a probe is a load like any other)."""
    if not load_record_on() or getattr(a, "vram_user", a.vram) or arg_after(plan_cmd, "--n-cpu-moe", "-ncmoe") is None:
        return None
    planner_path()
    import load_record as lr
    from gguf_plan import model_layout, gpu_expert_bytes, loaded_layout
    gid = (machine.gpu_identity() if hasattr(machine, "gpu_identity") else "") or getattr(a, "plan_gpu_ident", "")
    build, mid = lr.build_id(ls), lr.model_id(model)
    if not (gid and build and mid):
        return None
    lay = model_layout(model)
    runs = [0]

    def make(cmd):
        n = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
        if n is None or not str(n).isdigit():
            return None
        if any(x in RECORD_SKIP_FLAGS or x.startswith(tuple(f + "=" for f in RECORD_SKIP_FLAGS)) for x in cmd) or arg_after(cmd, "-ngl", "--n-gpu-layers", "--gpu-layers") not in (None, "99", "999"):
            return None                     # the user's own tensor placement or GPU split: the weights figure would not be the plan's (critic M4)
        ub_run = ub_of_cmd(cmd, ctx)            # LAUNCHER-1480: the micro-batch llama.cpp runs (your -ub capped by -b and the context): the record's key
        # LAUNCHER-1433: a draft at its own --spec-draft-n-ubatch IS recorded now: the entry carries the draft's micro-batch (draft_ub, from its log line) and the lookup uses it only for plans that give the draft at least that
        runs[0] += 1
        free_plan = getattr(a, "plan_free_mib", None)
        if runs[0] == 1 and free_plan and getattr(a, "plan_free_source", None) in ("nvidia-smi", "nvidia-smi-free"):
            # the auto-tune can run up to 180 s between the plan's reading and this load: when the free memory moved meanwhile (another program), the gap is not learned (critic M5)
            try:
                now = machine.free_vram_bytes()
                if now is None or abs(now / 2**20 - free_plan) > FREE_DRIFT_MIB:
                    free_plan = None
            except Exception:
                free_plan = None
        # LAUNCHER-1592: the experts this load placed on the GPU are counted on the model as llama-server loads it (MTP off: the head's layer is not there), the same layout tune() uses
        lay_run = loaded_layout(lay, mtp_in_args(cmd), getattr(a, "mtp_head_always", True))
        mtp = mtp_in_args(cmd)            # an MTP load is recorded with the draft context told apart (follow-up 1); its gap is not learned (planner/load_record.py: entries)
        return lr.Recorder({"cache_dir": CACHE_DIR, "machine": gid, "build": build, "base": llama_base_tag(ls), "patches": llama_patch_codes(ls), "fa": fa_key(cmd, "auto"), "model": mid, "ctx": int(arg_after(cmd, "-c", "--ctx-size") or ctx),
                            "ub": ub_run or 0,
                            "kv": kv_key(cmd),
                            "engine": engine, "mtp": mtp, "draft_ub": draft_ub_of(cmd, ls) if mtp else None, "cache_mib": int(arg_after(cmd, "--moe-cache-mib")) if (LAUNCHER_CACHE[0] and (arg_after(cmd, "--moe-cache-mib") or "").isdigit()) else 0,
                            "gpu_expert_mib": gpu_expert_bytes(lay_run, min(int(n), lay_run["n_layers"])) / 2**20,
                            # a load that runs out of GPU memory is a failed edge at this value (follow-up 7): with the free memory read just before this load, not the plan's
                            # (a plan with a GPU cache does not walk --n-cpu-moe: no edge from it)
                            "n_cpu_moe": None if "--moe-cache-mib" in cmd else int(n), "free_now_mib": free_before_load(machine, getattr(a, "plan_free_mib", None)),
                            # LAUNCHER-1690: the same reading, raw (None when the machine cannot read it), and a reader for after the load: the ready-time overhead
                            "free_before_raw": free_before_load(machine, None), "read_free_mib": (lambda: free_before_load(machine, None)),
                            "mmproj": bool(arg_after(cmd, "--mmproj", "-mm")),          # critic 818d126c M1: a projector's buffers are not llama's overhead
                            # the exit-table gap is learned only on the first load against the figure the plan used (a retry re-reads the memory; a projector's memory is not
                            # llama's) and only on the stock engine without a GPU cache: the plugin's long-prompt block and llama.cpp's cache banks are allocated after load and
                            # would read as overhead (the plan counts them itself). The ready-time gap (learn_ready_gap) keeps the same engine rule.
                            "free_plan_mib": free_plan if (runs[0] == 1 and engine == "stock" and not arg_after(cmd, "--mmproj", "-mm")
                                                           and "--moe-cache-mib" not in cmd) else None,
                            "free_source": getattr(a, "plan_free_source", None), "planned_compute": getattr(a, "planned_compute", None),
                            # LAUNCHER-1592 B': after the load, this build's own fit figure for the same plan is stored beside it (a later new kit compares its own with it)
                            "fit_probe": None if (getattr(a, "exact", False) or not fit_probe) else fit_probe_for(ls, model, int(arg_after(cmd, "-c", "--ctx-size") or ctx), kv_key(cmd), fa_key(cmd, "auto"),
                                                                              device=fit_device_for(a), pin=None),
                            "fit_recipe": None if getattr(a, "exact", False) else fit_recipe_now(fit_device_for(a), None),
                            "say": (lambda t: say(t, err=True))})
    return make


OFFLOAD_RE = re.compile(r"load_tensors: offloaded ([0-9]+)/([0-9]+) layers to GPU")


def offload_readback_line(gpu_layers, total_layers, ngl_planned, n_cpu_moe=None):
    """LAUNCHER-1561 (R16 'compare what ran'): a run without the plugin (stock llama-server, a dense model whose layers llama.cpp's --fit places) has no placement in the plan:
    the number of layers on the GPU is what the server printed at load. Returns the line, or None."""
    if gpu_layers is None or not total_layers:
        return None
    return (f"moe-cache: placement that ran (read from the server log): {gpu_layers} of {total_layers} layers on the GPU, {total_layers - gpu_layers} on the CPU"
            + (f"; the plan asked for -ngl {ngl_planned}" if ngl_planned else "; the plan sets no -ngl (llama.cpp's --fit places the layers by the GPU memory free at that moment)")
            # LAUNCHER-1675 (n1224engpick): "41 of 41 on the GPU, 0 on the CPU" with --n-cpu-moe 4 read as if no experts ran on the CPU; llama.cpp counts whole layers
            + (f"; the experts of {n_cpu_moe} of them stay on the CPU (--n-cpu-moe {n_cpu_moe}; llama.cpp's count is whole layers)" if n_cpu_moe and int(n_cpu_moe) > 0 else ""))


MOE_ROW_RE = re.compile(r"memory_breakdown_print: \|\s+- MOE_CACHE\s+\|\s*([0-9]+)\s*=\s*([0-9]+)")


def placement_readback_line(held_mib, per_layer_mib, n_layers, planned_ncmoe):
    """LAUNCHER-1564 (R22, R16 'compare what ran'): the plugin places expert layers itself (its cache placeholder), so the plan's --n-cpu-moe is not always what runs (Inkling 2 Mini 4k on
    the PC: plan 0, server 5). The server's own memory projection at load has a MOE_CACHE row: the expert weights the plugin holds in host memory. That divided by one expert layer's
    size is the number of expert layers on the CPU side. Returns the line to print, or None when a figure is missing. An estimate ('about'): the projection is llama's, not a per-layer list."""
    if not held_mib or not per_layer_mib or not n_layers:
        return None
    k = held_mib / per_layer_mib
    differs = planned_ncmoe is None or abs(k - float(planned_ncmoe)) >= 1.0
    return (f"moe-cache: placement that ran (read from the server's memory projection at load): the plugin holds {held_mib:.0f} MiB of expert weights in host memory = about {k:.1f} of "
            f"{n_layers} expert layers on the CPU side" + (f"; the plan said --n-cpu-moe {planned_ncmoe}" + (" (differs: the plugin's own placement decides, the plan's number is a placeholder here)" if differs else "")
                                                         if planned_ncmoe is not None else ""))


STOP_ASKED = False        # a SIGTERM reached the launcher during this run_child call (reset at its start): no retry starts after it
SYSD_GRACE_S = 10.0       # DeepSeek d290e818 item 1 / b0d5c451 item 2: a SIGTERM whose source could not be read waits this long for the server to end on systemd's own stop


def dense_placement_line(buf_lines):
    """DENSE-PLACE: the start line that says where llama.cpp's --fit put a dense model, from the load's buffer lines (planner/real_room.py parse_load_buffers): layers on the GPU,
    model weights in GPU memory and in system RAM (the token embedding always stays in RAM). None when no buffer line was seen."""
    try:
        planner_path()
        import real_room as rr
        b = rr.parse_load_buffers(buf_lines)
    except Exception:
        return None
    if not b:
        return None
    # a figure the log did not give says "not recorded", never 0 (critic 7d636f2a low 2: a log with only a compute-buffer line read as 0 MiB of weights and KV)
    mib = lambda *v: "not recorded" if all(x is None for x in v) else f"{sum(x or 0.0 for x in v):.0f} MiB"
    gm, cm = b["gpu"].get("model"), b["cpu"].get("model")
    off = b.get("offloaded")
    layers = f"{off[0]} of {off[1]} layers on the GPU, " if off else ""
    return (f"moe-cache: llama.cpp's --fit placed this dense model: {layers}weights in GPU memory {mib(gm)} and in system RAM {mib(cm)} "
            f"(the token embedding stays in RAM by design; more than that in RAM means part of the model runs on the CPU and decodes slower); "
            f"KV cache {mib(b['gpu'].get('kv'), b['cpu'].get('kv'))}, compute buffers on the GPU {mib(b['gpu'].get('compute'))}")


_CHILD = threading.local()


def stop_child_safely(p, grace=10.0):
    """Codex critic 12-15 fix 2: terminate, then kill, then reap, and a Ctrl-C (or any exception) during this cleanup neither skips the kill nor replaces the error being
    handled: a further Ctrl-C only shortens the wait for the SIGTERM."""
    end = time.monotonic() + grace
    termed = killed = False
    for _ in range(1000000):
        try:
            if p.poll() is not None:
                return
            if not termed:
                termed = True
                p.terminate()
            elif not killed and time.monotonic() >= end:
                killed = True
                p.kill()
            time.sleep(0.05)
        except KeyboardInterrupt:
            end = 0.0            # a second Ctrl-C: no more waiting for SIGTERM
        except OSError:
            return


def guard_child(f):
    """LAUNCHER-1431: an exception out of run_child_once (a thread that cannot start, say) leaves neither llama-server running nor the Ctrl-C hold handler installed."""
    @functools.wraps(f)
    def run(*args, **kwargs):
        before = signal.getsignal(signal.SIGINT)
        _CHILD.p = None
        try:
            return f(*args, **kwargs)
        except BaseException:
            p = _CHILD.p
            if threading.current_thread() is threading.main_thread() and before is signal.default_int_handler:
                signal.signal(signal.SIGINT, before)      # the hold handler goes first: a Ctrl-C during the cleanup is then seen (and shortens the wait) instead of swallowed
            if p is not None:
                stop_child_safely(p)
            raise
        finally:
            if threading.current_thread() is threading.main_thread() and before is signal.default_int_handler:
                signal.signal(signal.SIGINT, before)
    return run


WATCH_OFF = []        # LAUNCHER-1744: "--no-vram-watch" / "--no-stall-watch" as given on this command line


def watches_start(cmd, env, p, seen, port, windows=None, thread=True, http_get=None, others=None, sampler=None, sleep=None, clock=None):
    """LAUNCHER-1744: the GPU spill watch (Windows; planner/vram_watch.py) and the stall heartbeat (every platform; planner/stall_watch.py) for a running server. Both warn only.
    seen["watch_feed"]: the functions the reader thread gives every server line; seen["vram_state"]: the spill watch's state (its summary is said at the end).
    windows, thread, http_get, others, sampler, sleep and clock are for tests. Never raises."""
    windows = WINDOWS if windows is None else windows
    feeds = []
    seen["watch_feed"] = feeds
    try:
        planner_path()
        import vram_watch as vw
        import stall_watch as sw
    except Exception as e:
        say(f"moe-cache: GPU spill watch and stall heartbeat: not started ({type(e).__name__}: {e})", err=True)
        return None
    alive = lambda: p.poll() is None
    sayw = lambda m: say(m, err=True)
    cmds = [str(x) for x in cmd]
    try:
        gpu = not ("--device" in cmds and arg_after(cmds, "--device") == "none")
        if windows and gpu:
            pinned = vw.Pinned()
            seen["pinned"] = pinned                # also read by the opt-in paging watch (real_room.watch_room, plan F3), so fed with the spill watch off too
            feeds.append(pinned.feed)
            if vw.enabled(WATCH_OFF):
                st = {}
                seen["vram_state"] = st
                def ready_v():
                    if not seen.get("ready"):
                        return False
                    if "said" not in st:           # llama.cpp's pinned buffers are all printed by now (the ready line of LAUNCHER-1716 came before ready)
                        st["said"] = True
                        pinned_now(seen)
                        sayw(vw.start_line(True, True, pinned.known))
                    return True
                def others_now():
                    import gguf_plan as gp
                    return gp.others_dedicated_mib(gp.counters_text(), exclude_pid=p.pid)
                vw.start(p.pid, sayw, alive, ready_v, pinned, thread=thread, room_mib=REAL_ROOM.get("room_mib"), ncmoe=arg_after(cmds, "--n-cpu-moe", "-ncmoe"),
                         others=others or others_now, state=st, sampler=sampler, sleep=sleep, clock=clock)
            else:
                sayw(vw.start_line(True, False))
        if port:
            if sw.enabled(WATCH_OFF):
                try:
                    ub = int(arg_after(cmds, "-ub", "--ubatch-size") or 512)
                except ValueError:
                    ub = 512
                w = sw.StallWatch(ub=ub)
                sleep_s = arg_after(cmds, "--sleep-idle-seconds")
                if sleep_s is not None and str(sleep_s).strip() != "-1":
                    # critic F1 (compact-1 on 79add7c3): /slots waits for a sleeping server to wake (b13565 server-context.cpp get_slots: create_response() without
                    # bypass_sleep) and resets its idle clock, so a poll would wake it and keep it awake: no /slots requests when the user asked for idle sleep.
                    w.start_log_only(f"--sleep-idle-seconds {sleep_s}: a /slots request would wake the server and keep it awake")
                key = arg_after(cmds, "--api-key") or (env or {}).get("LLAMA_API_KEY") or (env or {}).get("LLAMA_ARG_API_KEY")
                get = http_get or (lambda: http(f"http://127.0.0.1:{port}/slots", api_key=key, timeout=sw.SLOTS_TIMEOUT_S))
                feeds.append(lambda line: w.feed_log(time.monotonic(), line))
                seen["stall_watch"] = w
                sw.start(w, get, sayw, alive, lambda: seen.get("ready"), thread=thread, sleep=sleep, clock=clock)
            else:
                sayw(sw.start_line(False))
    except Exception as e:
        say(f"moe-cache: GPU spill watch / stall heartbeat: stopped at start ({type(e).__name__}: {e})", err=True)
    return True


def pinned_now(seen):
    """LAUNCHER-1744: the server's pinned host buffers in MiB (llama.cpp's _Host lines + the plugin's total), or None when not known (no buffer sizes at this log level,
    or not ready yet). seen["pinned"] is fed by the reader thread (watches_start)."""
    pin = seen.get("pinned")
    if pin is None or not seen.get("ready"):
        return None
    if not getattr(pin, "llama_set", False):
        pin.set_llama(seen.get("host_buf") or [], bool(seen.get("any_buf")))
        pin.llama_set = True
    return pin.total() if pin.known else None


def watches_end(seen):
    """LAUNCHER-1744 V2-5: the spill watch's summary line when the server ends (by itself, a crash, or a stop we asked for). Never raises."""
    try:
        planner_path()
        import vram_watch as vw
        ln = vw.summary_line(seen.get("vram_state"))
        if ln:
            say(ln, err=True)
    except Exception:
        pass


@guard_child
def run_child_once(cmd, env, port=None, expect_plugin=False, mem_limit=None, allow_sleep=False, final=False, mtp_added=None, probe=None):
    """Run llama-server as a child (so helper threads can keep working), pass Ctrl-C / SIGTERM on and return its exit code.
    The child dies with the launcher. Its log is passed through; when the plugin was meant to load and the server becomes ready without a single
    'moe-cache:' line, a warning says it is running stock (found on the MSI Claw, 2026-10-15: the plugin failed to load and nothing said so)."""
    cmd, release_awake, awake_note = keep_awake(cmd, allow_sleep)
    if awake_note:
        say(awake_note)
    rec, hide_extra = None, False
    if _LOAD_RECORDER[0]:
        try:
            rec = _LOAD_RECORDER[0](cmd)
        except Exception:
            rec = None
    place_watch = DENSE_PLACEMENT_WATCH[0] and "--device none" not in " ".join(cmd)
    if (rec is not None or place_watch) and not user_set_log_verbosity(cmd, env):
        # llama-server prints its buffer sizes (and 'offloaded N/M layers') only at verbosity 4: raised through the environment (the command stays as planned), the extra
        # lines are kept off the terminal. DENSE-PLACE: a dense --fit plan too, so its placement is shown and the LAUNCHER-983 offload warning can fire
        env, hide_extra = dict(env, LLAMA_ARG_LOG_VERBOSITY="4"), True
    kw = {"env": env, "stderr": subprocess.PIPE}
    low = env.get("MOE_CACHE_LEAVE_ROOM", "0") not in ("", "0")       # --leave-room: the user's own programs come first
    own_group = sys.platform.startswith("linux")
    sysd_group = own_group and systemd_kills_group()      # read before the server starts: the SIGTERM handler below must be in place at once
    if own_group:
        kw["preexec_fn"] = (lambda: _own_group_linux(low))
    elif low and WINDOWS:
        kw["creationflags"] = 0x00004000      # BELOW_NORMAL_PRIORITY_CLASS
    held = [0]                         # LAUNCHER-1431: a Ctrl-C between the spawn and the wait loop below is only counted here and handled in the loop, or the launcher would leave the server behind
    hold = threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGINT) is signal.default_int_handler
    if hold:
        def hold_int(sig, frame):
            held[0] += 1
        signal.signal(signal.SIGINT, hold_int)
    try:
        prof_path = env.get("MOE_CACHE_PROFILE") if expect_plugin and not WINDOWS else None     # LAUNCHER-1630: was the plugin's profile written at exit?
        prof_before = file_mtime(prof_path)
        prof_at_stop = [None]
        def _mark_prof_at_stop():
            if prof_path and prof_at_stop[0] is None:
                prof_at_stop[0] = file_mtime(prof_path)
        if rec is not None and callable(getattr(rec, "ctx", {}).get("read_free_mib")):
            try:
                rec.ctx["free_before_raw"] = rec.ctx["read_free_mib"]()      # LAUNCHER-1690 critic O4: the free figure read just before the server starts
            except Exception:
                pass
        p = _CHILD.p = subprocess.Popen(cmd, **kw)
        OWN_SERVER_PIDS.add(p.pid)        # MULTIMODEL-003: never counted as "another" llama-server by a later check of this launcher
    except BaseException:
        if hold:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        raise
    # term["at"]: monotonic time at which a SIGTERM is passed on; "sent": when it was (at most one forward per run, DeepSeek b0d5c451 item 4); "asked": a
    # SIGTERM came; "kill": a later SIGTERM asked for the kill (DeepSeek 73a87bcd item 2); "why": why the launcher killed it (said once, by say_exit).
    # Only the main thread signals or polls the server (b0d5c451 item 1); the decide thread sets "at" and prints, and never signals the server
    term = {"at": None, "sent": None, "asked": False, "kill": False, "why": None}
    escalated = [False]                # True once the launcher itself terminated or killed the server (a graceful exit after Ctrl-C or SIGTERM stays silent)
    def note(msg):
        try:
            say(msg, err=True)
        except Exception:              # stderr gone (closed pipe, no console): the stop goes on without its line (DeepSeek 73a87bcd item 1)
            pass
    def forward_term():
        """Main thread only (the wait loop, or the SIGTERM handler on the plain path): passes a pending SIGTERM on, once; a server that has not exited
        STOP_KILL_S later, or when a second SIGTERM asked for it, is killed (DeepSeek 73a87bcd item 2)."""
        try:
            if term["at"] is not None and term["sent"] is None and time.monotonic() >= term["at"]:
                term["sent"] = time.monotonic()
                if p.poll() is None:
                    p.terminate()
            elif term["sent"] is not None and p.poll() is None and (term["kill"] or time.monotonic() - term["sent"] > STOP_KILL_S):
                term["why"] = "a second SIGTERM came" if term["kill"] else f"it did not exit {STOP_KILL_S:g} s after the SIGTERM"
                p.kill()
                escalated[0] = True
                term["sent"], term["kill"] = float("inf"), False        # once; the line comes from say_exit (DeepSeek aaef9082 item 2)
        except OSError:
            pass
    def stop(sig, frame):
        global STOP_ASKED
        STOP_ASKED = True
        if term["asked"]:
            if term["sent"] is not None and time.monotonic() - term["sent"] >= STOP_REPEAT_S:
                term["kill"] = True                                    # the main loop kills it within a second and says so
            return
        term["asked"] = True
        _mark_prof_at_stop()
        if not sysd_group:
            term["at"] = time.monotonic()
            forward_term()
            return
        def decide():
            """DeepSeek d290e818 item 1: only systemd's own stop of a KillMode=control-group unit also signals llama-server; any other SIGTERM (kill <pid>,
            the on-demand idle stop) is passed on. State unreadable: the server gets SYSD_GRACE_S to end on systemd's signal, then it is passed on.
            Only decides: the main loop sends (item 1) and says nothing else to the server."""
            st = systemd_stopping(sysd_group)
            if st is True:
                note("moe-cache: SIGTERM: systemd is stopping this unit and signals llama-server itself; not passed on")
            elif st is False:
                term["at"] = time.monotonic()
                note("moe-cache: SIGTERM: not a systemd stop of this unit (unit still active): passed on to llama-server")
            else:
                term["at"] = time.monotonic() + SYSD_GRACE_S
                note(f"moe-cache: SIGTERM: this unit's state could not be read: llama-server gets {SYSD_GRACE_S:g} s to end on systemd's stop, then it is passed on")
        threading.Thread(target=decide, daemon=True).start()
    if not WINDOWS:
        signal.signal(signal.SIGTERM, stop)        # at once after the start (DeepSeek d290e818 item 4): a SIGTERM from here on reaches the server
    def fwd_int():
        """SERVER-1375: on Linux the server is in its own session, so the terminal's Ctrl-C does not reach it: the launcher passes each one on."""
        if own_group:
            try:
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)
            except OSError:
                pass
    if env.get("MOE_CACHE_GPU_MEM_LOG", "") not in ("", "0"):         # R2-06, default off: dedicated / shared GPU memory of llama-server, once a second
        try:
            planner_path()
            from gguf_plan import start_gpu_mem_log
            start_gpu_mem_log(p.pid, lambda m: say(m, err=True), WINDOWS, env, lambda: p.poll() is None)
        except Exception:
            pass
    if WINDOWS:
        try:
            _kill_with_parent_windows(p, mem_limit)
        except Exception as e:
            say(f"moe-cache: warning: could not tie llama-server to the launcher ({e})", err=True)
    if WINDOWS and env.get("MOE_CACHE_PROFILE"):
        def save_now_and_then():      # closing the console window kills llama-server: keep at most 10 minutes of learning unsaved
            while p.poll() is None:
                time.sleep(600)
                if p.poll() is None:
                    win_request_save(p.pid, env["MOE_CACHE_PROFILE"], timeout=0)
        threading.Thread(target=save_now_and_then, daemon=True).start()
    vk_dev = arg_after(cmd, "--device", "-dev") or next((str(x).split("=", 1)[1] for x in cmd if str(x).startswith(("--device=", "-dev="))), None) or env.get("LLAMA_ARG_DEVICE")
    seen = {"plugin": False, "disabled": "", "last": "", "ready": False, "oom": False, "vk_device": vk_dev}
    try:
        seen["guard"] = start_commit_guard(p, env, loading=lambda: not seen["ready"])       # LAUNCHER-991
    except Exception as e:
        say(f"moe-cache: warning: the memory guard did not start ({e})", err=True)
    try:
        start_ram_note(p, env)       # LAUNCHER-1145: read-only note when this server squeezes the RAM
    except Exception:
        pass
    def pump():
        out = getattr(sys.stderr, "buffer", None)
        planner_path()
        from load_record import LineFilter
        shown = LineFilter()
        plugin_held_mib = [None]
        for line in iter(p.stderr.readline, b""):
            for f in seen.get("watch_feed") or ():         # LAUNCHER-1744: the spill watch's pinned lines, the heartbeat's progress and device-lost lines
                try:
                    f(line)
                except Exception:
                    pass
            if b"ggml_" in line:
                try:
                    note_backend_line(line.decode(errors="replace"), seen)       # LAUNCHER-1630: which backend and devices ran (the driver-crash line is for one case only)
                except Exception:
                    pass
            if not expect_plugin and not seen.get("offload_said"):
                try:
                    om = OFFLOAD_RE.search(line.decode(errors="replace"))
                    if om:
                        seen["offload_said"] = True
                        ng = arg_after(cmd, "-ngl", "--gpu-layers", "--n-gpu-layers")
                        ln = offload_readback_line(int(om.group(1)), int(om.group(2)), ng, arg_after(cmd, "--n-cpu-moe", "-ncmoe"))
                        if ln:
                            say(ln, err=True)
                except Exception:
                    pass
            if expect_plugin:
                try:
                    mm = MOE_ROW_RE.search(line.decode(errors="replace"))
                    if mm:
                        plugin_held_mib[0] = float(mm.group(2))         # the expert weights the plugin holds (MiB): the last projection before the load is the one that ran
                    elif b"model loaded" in line and plugin_held_mib[0] and not seen.get("placement_said"):
                        seen["placement_said"] = True
                        mp = arg_after(cmd, "-m", "--model")
                        lay = None
                        if mp:
                            planner_path()
                            import gguf_plan
                            lay = gguf_plan.model_layout(mp)
                        if lay and lay.get("expert_bytes_per_layer"):
                            nc = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
                            ln = placement_readback_line(plugin_held_mib[0], lay["expert_bytes_per_layer"] / 1048576, lay["n_layers"], int(nc) if nc and str(nc).isdigit() else None)
                            if ln:
                                say(ln, err=True)
                except Exception:
                    pass
            if rec is not None:
                try:
                    rec.feed(line)
                    if b"model loaded" in line:
                        _ent = rec.finish()                 # the load's figures, kept even when the server is killed later
                        threading.Thread(target=learn_ready_gap, args=(rec,), daemon=True).start()     # LAUNCHER-1690: never on the reader thread
                        _pc, _real = rec.ctx.get("planned_compute"), ((_ent or {}).get("buffers") or {}).get("compute_mib")
                        if _pc and _real and not seen.get("compute_said"):
                            seen["compute_said"] = True          # LAUNCHER-1592 B' (R22): a plan sized from another build's load says how it compared with the real one
                            _d = _pc[0] - float(_real)
                            say(f"moe-cache: compute buffer: planned at the first sizing {_pc[0]:.0f} MiB ({_pc[1]}), this load's real figure {float(_real):.0f} MiB ({_d:+.0f} MiB)"
                                + ("" if _d >= -0.01 * float(_real) else ": the plan was LOW, the card may be over-filled; the next start of this build plans with its own figure"), err=True)
                        if rec.note and not getattr(rec, "note_said", False):     # LAUNCHER-1480 (R22): a load whose buffer sizes were not stored as planned says so, once
                            rec.note_said = True
                            say(f"moe-cache: load record: {rec.note}", err=True)
                except Exception:
                    pass
            try:                                # LAUNCHER-1716: llama.cpp's pinned host buffers, said once at ready (chainkit's spill tool subtracts them, TOOLS-1721)
                if b"buffer size" in line:
                    seen["any_buf"] = True
                    if b"_Host" in line:
                        seen.setdefault("host_buf", []).append(line)
                elif b"model loaded" in line and not seen.get("host_said"):
                    seen["host_said"] = True              # N1 (critic 28d12a42): always one line at ready, 0 or "not known" when no pinned buffer was printed
                    planner_path()
                    import load_record as _lr
                    say(_lr.host_pinned_ready_line(seen.get("host_buf") or [], bool(seen.get("any_buf"))), err=True)
            except Exception:
                pass
            if place_watch and b"model loaded" in line and not seen.get("place_said"):
                seen["place_said"] = True
                pl = dense_placement_line(seen.get("buf", []))
                say(pl or ("moe-cache: llama.cpp's --fit chose the layer split, but llama-server printed no buffer sizes (verbosity set by you, or an older build): "
                           "the split is not shown"), err=True)
            # a verbosity-4 line the user did not ask for (it was fed to the recorder above) is not printed; the checks below still read every line
            if out is not None and not (hide_extra and not shown.show(line.decode(errors="replace"))):
                try:
                    out.write(line); out.flush()
                except (OSError, ValueError):
                    out = None          # our own stderr is gone (closed pipe, no console): keep draining, or llama-server blocks in its next log write
            if GPU_OOM_RE.search(line.decode(errors="replace")):
                seen["oom"] = True
            # LAUNCHER-1433: an MTP server that came up and then runs out of GPU memory in a request keeps running but fails that request (and often the next
            # ones). Said once; stored so the next start with this plan takes one more CPU layer (load_record.save_served_oom). No restart from here.
            # Vulkan's text only (served_oom_line); CUDA / ROCm say it differently and are not caught here (untested there, and on Windows). Any graph's failure
            # counts, the target's own too (conservative: one more CPU layer). Limits: one served entry per plan key (a failure with another draft micro-batch
            # replaces it); it does not expire on free-memory change, only by age (EDGE_MAX_AGE_DAYS); a user --n-cpu-moe only skips the stage that applies it, the entry stays stored.
            if seen["ready"] and not seen.get("served_oom") and served_oom_line(line):
                _is_mtp = mtp_in_args(cmd, env)
                _unk = None if _is_mtp else mtp_head_unchecked(cmd, env)
                if _is_mtp or _unk:
                    seen["served_oom"] = True
                    saved = False
                    if rec is not None and _is_mtp:           # the stored layer is an MTP-draft fact: not stored for a draft that is not known to be an MTP head (it could be the target's own failure)
                        try:
                            saved = rec.served_oom()
                        except Exception:
                            saved = False
                    say(("moe-cache: MTP ran out of GPU memory while serving" if _is_mtp else f"moe-cache: the GPU ran out of memory while serving, with a draft model (-hfd {_unk}) that was not checked for an MTP head (not found in the launcher's HF cache)")
                        + ": this request failed and later ones may too. " + mtp_off_advice(cmd, env, launcher_added=bool(mtp_added))
                        + (", or restart: the next start with this plan takes one more expert layer on the CPU unless you set --n-cpu-moe" if saved else ""), err=True)
            if b"buffer size" in line or b"offloaded " in line:           # LAUNCHER-1131: the load's own buffer lines (a measurement of this plan)
                seen.setdefault("buf", []).append(line.decode(errors="replace").strip()) if len(seen.get("buf", ())) < 400 else None
            cpn = None if EXPECT_CPU_WORK[0] else cpu_placement_note(line, cpu_run=("--device none" in " ".join(cmd) or " -ngl 0 " in " ".join(cmd) + " "))
            if cpn and cpn[0] not in seen.setdefault("cpuplace", set()):
                seen["cpuplace"].add(cpn[0])
                say(cpn[1], err=True)
            if GGML_ABORT_RE.search(line.decode(errors="replace")):
                seen["kvabort"] = line.decode(errors="replace").strip()[-200:] or True       # the matched line, so the retry can say which abort it answered
            if b"purging slot" in line and not seen.get("purge"):
                pn = slot_purge_note(line.decode(errors="replace"))
                if pn:
                    seen["purge"] = True
                    say(pn, err=True)
            if b"moe-cache:" in line:
                seen["plugin"] = True
                seen["last"] = line.decode(errors="replace").strip()
                note = slow_path_note(seen["last"])
                if note and note[0] not in seen.setdefault("slow", set()):
                    seen["slow"].add(note[0])
                    say(note[1], err=True)
                if plugin_off_line(line):
                    seen["disabled"] = line.decode(errors="replace").strip()
    pump_t = threading.Thread(target=pump, daemon=True)
    pump_t.start()
    room_watch_start(rec, cmd, p.pid, seen, lambda: p.poll() is None)      # LAUNCHER-1131 paging detector and load measurement; LAUNCHER-1690 the Windows overhead
    watches_start(cmd, env, p, seen, port)                                 # LAUNCHER-1744: GPU spill watch (Windows) and stall heartbeat, warn only
    if port:
        def check():       # seen["ready"] for every engine (LAUNCHER-1045 needs it for stock runs too); the plugin warnings only when the plugin was meant to load
            while True:    # no cap: a model that loads in 20 minutes is ready then, and a crash hours later must not look like "never came up"
                if p.poll() is not None:
                    return
                if healthy(port):
                    seen["ready"] = True
                    if probe and not probe_check(probe, seen, p):         # ENGINE-1617: garbage answer: the server was stopped, the caller decides the restart
                        return
                    if not expect_plugin:
                        return
                    time.sleep(1)
                    if seen["disabled"]:
                        say(f"moe-cache: WARNING: the plugin loaded but disabled itself ({seen['disabled']}): llama-server runs stock", err=True)
                    elif not seen["plugin"]:
                        say("moe-cache: WARNING: the plugin did not load: llama-server is running stock llama.cpp. Likely causes: the plugin library "
                            "does not match this llama-server's ggml version (API 2 vs 3), a wrong MOE_CACHE_LIB path, or (preload method) a llama-server "
                            "without shared ggml libraries. Run: moe_cache.py check MODEL --llama-server ...", err=True)
                    return
                time.sleep(1)
        threading.Thread(target=check, daemon=True).start()
    if sysd_group:
        say("moe-cache: this systemd unit has KillMode=control-group (installed before v0.3.10): systemd stops llama-server itself, so the launcher does not "
            "pass systemd's stop on (other SIGTERMs still are). Install the unit again (on-demand --install-autostart, or add KillMode=mixed to your own unit) for a clean stop", err=True)
    saved = False
    first_int = [None, 0]              # audit 2026-12-06 row 9: time of the first Ctrl-C, and how many came
    def escalate():
        """After a Ctrl-C the child got the same signal and may still be saving: it gets time. A second Ctrl-C (or 30 s after the first) terminates it, a third (or 45 s) kills it:
        a server that ignores the signal can always be stopped from here."""
        try:
            if p.poll() is not None or not first_int[0]:
                return
            waited = time.monotonic() - first_int[0]
            if first_int[1] >= 3 or waited > STOP_KILL_S:
                p.kill(); escalated[0] = True
            elif (first_int[1] >= 2 or waited > STOP_TERM_S) and not escalated[0]:
                p.terminate(); escalated[0] = True          # once: a server that handles SIGTERM gets its cleanup time until the kill threshold
        except OSError:
            pass
        except KeyboardInterrupt:          # another Ctrl-C while signalling: counted, and the next look escalates further
            first_int[1] += 1
            fwd_int()
    while True:
        try:
            try:
                if hold:                           # from here a Ctrl-C raises inside this try again; the ones held during setup are raised now
                    hold = False
                    signal.signal(signal.SIGINT, signal.default_int_handler)
                    if held[0]:
                        first_int[1] += held[0] - 1
                        raise KeyboardInterrupt
                rc = p.wait(timeout=1)             # never an unbounded wait: on Windows Ctrl-C cannot interrupt WaitForSingleObject, and after a first Ctrl-C the time limits above must act
                break
            except subprocess.TimeoutExpired:
                forward_term()
                escalate()
            except KeyboardInterrupt:      # the child got the same Ctrl-C (Linux: passed on by fwd_int); wait for it to finish
                _mark_prof_at_stop()
                first_int[0] = first_int[0] or time.monotonic()
                first_int[1] += 1
                fwd_int()
                try:
                    if WINDOWS and env.get("MOE_CACHE_PROFILE") and not saved and p.poll() is None:
                        saved = True           # Windows may end the server without its save at exit: ask for the save first (at most 30 s)
                        win_request_save(p.pid, env["MOE_CACHE_PROFILE"], timeout=30, proc=p)
                except KeyboardInterrupt:      # a second Ctrl-C (also inside poll()): stop waiting for the save, count it
                    first_int[1] += 1
                    fwd_int()
                escalate()
                continue
        except KeyboardInterrupt:          # a Ctrl-C that landed inside a handler or between two lines of the loop: counted like any other, the next pass escalates
            _mark_prof_at_stop()
            first_int[0] = first_int[0] or time.monotonic()
            first_int[1] += 1
            fwd_int()
    if prof_path:
        base_mtime = prof_at_stop[0] if prof_at_stop[0] is not None else prof_before
        seen["profile"] = (base_mtime, file_mtime(prof_path))
    seen["user_stop"] = bool(first_int[1]) or term["asked"]      # DeepSeek aaef9082 item 1: any SIGTERM (passed on or systemd's own) is a stop, never a failure to retry
    seen["stop_why"] = term["why"]
    seen["user_escalated"] = escalated[0]
    release_awake()
    pump_t.join(timeout=5)             # the last lines llama-server printed (why it stopped) come before the launcher's own verdict
    watches_end(seen)                  # LAUNCHER-1744 V2-5: the spill watch's summary, also after a kill or a crash
    if rec is not None:
        try:
            rec.finish()                       # the exit table (what was really held) or the size a failed load asked for
        except Exception:
            pass
    if final:
        say_exit(rc, seen, expect_plugin and port)
    return rc, seen


def exit_reason(rc, ready, after_stop=False):
    """One line on why llama-server stopped (the Claw's cache-mode crash ended the launcher without a word: RESULTS 50). after_stop: a Ctrl-C or SIGTERM
    came first, so a SIGKILL is the end of that stop (systemd's, or another process's), not an out-of-memory kill (DeepSeek 62d202bd item 1)."""
    when = "" if ready is None else (" after it was ready" if ready else " before it was ready")
    if WINDOWS:
        code = rc & 0xFFFFFFFF
        names = {0xC0000005: "access violation", 0xC0000409: "stack buffer overrun / fast fail", 0xC000001D: "illegal instruction (CPU lacks an instruction set)",
                 0xC0000135: "a DLL was not found", 0xC0000139: "a DLL entry point was not found", 0xC00000FD: "stack overflow", 0xC0000017: "out of memory",
                 0xFFFFFFFF: "stopped from outside (Stop-Process, Task Manager), not a crash"}
        return f"llama-server exited{when} with code 0x{code:08X}" + (f" ({names[code]})" if code in names else "")
    if rc < 0:
        try:
            nm = signal.Signals(-rc).name
        except ValueError:
            nm = f"signal {-rc}"
        hint = ("" if -rc != signal.SIGKILL else
                " (killed after the stop request, by systemd or another process; not a crash)" if after_stop else
                " (killed: out of memory? check 'journalctl -k' or the cgroup limit)")
        return f"llama-server was stopped{when} by {nm}{hint}"
    return f"llama-server exited{when} with code {rc}"


# ---- server ----

SERVER_HELP = """\
--fast     DEPRECATED alias (still works; forces the mode on): approximate routing (MOE_CACHE_ROUTE=skip): a low-ranked expert that is not in RAM is skipped instead of read from the SSD;
           also a q8_0 KV cache (half the KV memory; KL on its own: 0.0120 on our test PC's Vulkan GPU, 0.0045 on our test laptop's CUDA GPU).
           Faster only in a laptop test with memory far below the model; no win on the PC. About 1 top token in 40-50 differs from stock (KL 0.005-0.012 on our test laptop).
--fast=kv  only the q8_0 KV cache of --fast (no skipped experts): at 128k+ it frees VRAM for more GPU layers and a bigger micro-batch (docs/reference/quality-gate.md, level kv). OPT-IN since 2026-12-03 (the KV cache is f16 by default); users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next. The launcher also picks it by itself when the f16 cache cannot fit the GPU at all
--exact    (NOT "plain llama-server": the launcher still sets -fa on, a -fitt margin for a dense model, --load-mode mmap, --no-warmup, -ub, --cache-ram and CPU pinning, and one start line names them; pass your own value after -- to replace one) turn EVERY mode off that changes tokens (the 8-bit KV cache of --fast=kv, the long-prompt mode, MTP drafting; the table is TOKEN_MODES in bin/moe_cache_approx.py): the answers are the same as plain
           llama.cpp's (docs/reference/exactness.md). It also turns off the model-card sampling defaults and the chat-template fix (--no-sampling-defaults / --chat-template-file after -- are the single switches). Without --exact the default is faster and NOT token-identical: it switches on the long-prompt mode from 32k (-ub 4096 with the f16 KV cache: quality not measured) and drafting (MTP where the model has the head; prompt n-gram for any dense, non-recurrent model, measured only on Qwen3-4B wholly on the GPU); the KV cache stays f16 unless it cannot fit the GPU at all
--retune   auto-tune: on the first real start for a model + machine + context the launcher tries 2-4 plans (n-cpu-moe, a bigger -ub from a small plan, RAM_LOCK, -np; only what you did not set; never the KV type; one more expert layer on the GPU per load, 2 while far from a known fit limit; not for a model bigger than the memory the server may use; a first load over 60 s stops it), for at most 180 s in
           all, measures prompt and decode speed on each (a 1.5k-token prompt and 512 generated tokens; a shorter decode says "short probe"), keeps the fastest (it must beat the plan by 5 %, and its second run, the confirm run, must win too) and stores
           it under <cache>/autotune/. Later starts use the stored pick. --retune measures again. --exact and every flag of yours win (a dimension you set is left alone); --dry-run and --plan-json only show the stored pick
--plan-file PATH  write the launch plan as JSON there: every setting the launcher decided, its value, where it came from (probe / measured / constant / user / llama) and a plain reason. A real start writes it to <cache>/plans/port-PORT.json and prints a short summary; --plan-json shows the same under "settings"
--long-prompt  the long-prompt mode: a prompt chunk of 4096 tokens (-ub 4096) with the f16 KV cache, only when the memory plan of this card leaves room for it (otherwise nothing
           changes). It is ON BY DEFAULT from 32k up to 128k context (--long-prompt asks for it at any context). With the f16 KV cache its speed was measured on one model only and its quality is NOT MEASURED (answers may be slower). Answers
           differ from plain llama.cpp's only through the bigger batch (docs/reference/exactness.md). Not with --exact, --stock or your own --ub
--kv-4bit        dense models: when the q8_0 KV cache would still spill the GPU, also try K q8_0 / V q4_0 and then q4_0 / q4_0 before moving layers to system RAM. Off by default (a quality cost, README); your own -ctk/-ctv win
--no-start-check  skip the start check (also --no-probe, MOE_CACHE_START_CHECK=0): after llama-server answers /health, one greedy 8-token request (a count that must continue with 41)
            with the real settings. A wrong answer in the long-prompt mode (-ub 4096, the launcher's choice) restarts the server once at -ub 2048 and compares: right there = the mode is broken
            on this file (the start stays at 2048, one line says so); the same wrong answer at both = the model's own answer. Garbage at both stops the start (exit 3) with what to try.
            A pass is remembered per model file, server and plugin build and settings, so a repeated start adds no request
--no-long-prompt  turn the long-prompt mode off: -ub 2048 and the f16 KV cache, as before v0.3.8 (also switches the plugin's 64-token GPU threshold off)
--fast=fewer  --fast, and the 2 lowest-ranked experts of every token are dropped on the CPU-held layers even when they are in RAM (MOE_CACHE_FEWER=2; opt-in, new)
--fast=2   stronger level for memory much smaller than the model: up to 4 low-ranked picks may be skipped (at least half are kept).
           Tested on a laptop only (not yet measured on the PC); no gain at 24 GB. Speed figures follow in a later release.
--hybrid   opt-in, experimental: a bank of your most used experts (from the usage profile) lives in free GPU memory; the GPU computes the picks it holds
           while the CPU computes the rest at the same time (laptop test on 8 GB; speed figures follow in a later release). Not identical to stock (GPU float order, like
           --gpu-cache); replaces --gpu-cache and keeps all experts on the CPU side. MOE_CACHE_HYBRID=MIB sets the bank size (default: all free VRAM)
--approx safe|careful|aggressive  DEPRECATED alias (still works; forces the modes of the tier on; the default launch enables the modes measured as a win by itself). Speed tiers that CHANGE THE ANSWERS (none is identical to stock; `exact` = off). safe: 8-bit KV cache + the model's own MTP drafting if it has the
           head (every expert is computed). careful: --fast (rarely picked experts not in RAM are skipped, about 1 token in 40-50 differs) + the same. aggressive: --fast=2 (up to 4 low-ranked experts skipped, about 1 token
           in 28 differs). Each mode has a quality gate (docs/reference/quality-gate.md, docs/reference/configuration.md) and runs only for models with a gate record, else --approx-unverified. Your own --fast wins and is reported.
           At the start a short canary (about 256 scored tokens, against the exact setting of the same model) re-measures the tier and steps it down when the KL divergence is past its gate
           (--no-approx-canary skips it; it guards, it never proves). Not with --exact or --stock. --approx-off MODE removes one mode (kv8, spec-exact, fast1, fast2)
--profile NAME  use (and keep learning) a separate usage profile for one kind of work, e.g. coding, thinking, research; default: one shared profile
--project NAME  its own profile plus a saved prompt state (KV cache) restored at start; save it with: moe_cache.py project save NAME
--gpu-cache off|auto|MIB  (Linux, preload method only) llama.cpp's GPU expert cache (--moe-cache-mib) on top of this cache. auto = all free VRAM the tuner sees minus --gpu-margin GiB.
           Default: auto on Linux with a CUDA llama-server for a MoE model that fits in RAM (stock engine, experts on the CPU side); off everywhere else. --gpu-cache off, --exact, --stock, --hybrid, your own --n-cpu-moe / --moe-cache-mib / -ot / -md turn it off.
           Not bit-identical to CPU-computed experts (GPU float order), identical to llama.cpp's own cache. Needs llama.cpp 23b0202a1 or newer (API 3 plugin build).
--leave-room  I use this PC while the model runs: RAM for the server = total minus max(8 GiB, 25 %) instead of max(4 GiB, 12.5 %), at least 2 GB of
           GPU memory kept free for the desktop (not with --gpu-margin), 2 CPU cores left free (not with pinned hybrid cores or your own -t), lower priority; the start-up
           lines say which of these were applied. Smoother PC, slower model. MOE_CACHE_LEAVE_ROOM=1 turns it on for good
--gpu-margin GiB  VRAM the tuner leaves free next to everything it places (default about 0.47 GiB = 0.5 GB; raise it if the GPU runs out of memory with a large -ub)
--ub auto|N  micro-batch size (a bigger micro-batch reads prompts faster). auto = the largest that fits next to the KV cache of --ctx
--ram GB   memory the cache and the layer plan are sized to (default: the cgroup limit or free RAM). A sizing hint, NOT a RAM cap: the launcher sets no
           limit on Linux (only a cgroup you set yourself is a hard limit). On Windows a job memory limit is set only for the plugin, only with --ram and
           only with MOE_CACHE_WIN_VIEW set to an off word (0, off, false, no); the default file-view cache, the on-demand listener and stock llama-server get none (a job limit counts GPU
           memory too and broke Vulkan), so the server can use more RAM than --ram says
--max-ram GB  hard cap on the whole server's memory (default: physical RAM minus max(4 GiB, 12.5 %), = 28 GiB on a 32 GiB machine; 0 = none).
           Same rule on Linux and Windows; --ram and the free-memory logic stay below it (MOE_CACHE_MAX_RAM_GB does the same)
           The cap is kept by planning (cache budget, layer plan), never by stopping a running server (owner's rule)
--vram GiB GPU memory to plan with (default: what the GPU reports free)
--n-cpu-moe N  layers whose experts stay on the CPU (default: chosen by the planner from free VRAM)
--no-ecores  do not let the expert executor use efficiency cores (hybrid Intel CPUs: up to 4 are used by default)
--always-plugin  use the plugin even where the launcher would run stock llama-server (a model that fits in the memory the server may use and whose experts
           all fit the GPU, or that only nearly fits the GPU; a model that fits but keeps expert layers on the CPU already runs the plugin)
--stock    run stock llama-server without the plugin whatever the model's size (to compare stock and moe-cache on the same model)
--no-ckpt-reserve  in --agent mode, do not keep host RAM free for llama-server's context checkpoints (the launcher's 8 x one checkpoint at --ctx);
           the old 1 GiB stays ("context checkpoints:" line at start); the same as MOE_CACHE_CKPT_RESERVE=0. --exact leaves the reserve on: it is a
           memory safety margin (the checkpoints grow inside the same memory limit as the expert cache), not a speed feature
--no-floor  do not hold the plan to plain llama.cpp's own plan. By default the launcher also plans the model the way --stock would and never keeps more expert layers
           on the CPU, a bigger -ub (without a measured win) or a smaller KV type (without a reason) than that plan: the plugin then takes llama.cpp's placement and keeps
           running ("floor:" line at start; built, not measured). Not with --stock or --exact
--no-vram-watch  Windows: no GPU spill watch (by default llama-server's shared GPU memory beyond its pinned host buffers is read every 2 s and a move of
           +128 MiB is said, a rule of ours; warn only; MOE_CACHE_VRAM_WATCH=0 does the same)
--no-stall-watch  no stall heartbeat (by default /slots is read every 2 s during a request and no progress for 10 s decoding / 30 s on the prompt, or more on
           a slow machine, is said, and a GPU device lost; it never stops the server; MOE_CACHE_STALL_WATCH=0 does the same)
--allow-sleep  let the machine sleep while the server runs (by default it is kept awake without changing a power setting: Windows power request,
           Linux systemd-inhibit; MOE_CACHE_ALLOW_SLEEP=1 does the same)
--no-pin     do not pin llama-server's threads (hybrid Intel CPUs: one thread per performance core by default; faster decode on such CPUs)
--agent    for coding agents (Hermes Agent, OpenCode, ...): context 65536 unless --ctx is given (Hermes refuses less than 64000), tool calls on (--jinja), a stable model name
           (--alias, the file name) and, once the server is ready, the base URL and config snippets for Hermes and OpenCode. Prompt reuse across
           turns is llama-server's own: each slot keeps its conversation, and models with recurrent layers (Qwen3-Next, Qwen3.5/3.6) roll back to a
           checkpoint made at the last user message and just before the end of each prompt (at most 8 per slot here; 1 GiB kept free for them and for restored conversations).
           moe_cache.py connect hermes|opencode [--write] sets the agent up for a running server
           Warm sessions: every idle conversation of 2k+ tokens (with its checkpoints) is saved to disk 20 s after it changes,
           one file per slot, and the two longest are restored at the next start (each agent finds its own), so the agent's 5-20k-token preamble is not processed again after a restart (a session that finds the preamble cached starts with only the new tokens). --no-warm to turn it off
--cpu-only    run on the CPU only: llama-server gets --device none and -ngl 0 (also chosen by itself when --list-devices shows no GPU)
--no-ffn-ram  dense model bigger than the GPU: by default attention, the KV cache and most weights stay on the GPU and the FFN weights of the last layers stay in RAM (-ot), which keeps long chats usable (Qwen3-14B on an 8 GB card at 32k tokens: a plain layer split is slower there); this brings llama.cpp's --fit layer split back
--cpu-gpu-split [auto|FRACTION]  dense model with FFN weights in RAM (see --no-ffn-ram), CUDA or Vulkan GPU, patched llama.cpp with patch 0091: the GPU computes part of the rows of those weights while the CPU computes the rest (CUDA copies them over PCIe by DMA from page-locked RAM; Vulkan imports the host rows and reads them in place); auto follows the measured wait, a number (0.05-0.6) fixes the GPU's share. Opt-in until the PC run decides. Loads the model without mmap and without repacking (needed to page-lock or import it); laptop RTX 4060 + Qwen3-14B: no clear gain when the machine is quiet, a gain only with a busy CPU core (speed figures follow in a later release)
--no-commit-check  Windows: do not refuse a start whose estimated commit (GPU memory counts as commit on some drivers) leaves under max(6 GB, 12.5 % of the commit limit) free, and do not shrink the layout for it. The run-time guard stays (MOE_CACHE_COMMIT_GUARD=warn|off changes that)
--no-auto-fit  dense model: pass -ngl 99 again (a file bigger than the GPU then aborts at load)
--no-starter  do not start from the shipped usage profile for this model family when you have no profile yet (the shipped agent one profiles/<arch>-<layers>x<experts>.agent.usage if shipped, else profiles/<arch>-<layers>x<experts>.usage)
--mtp / --no-mtp  multi-token prediction with the model's own draft head (blk.N.nextn.*, e.g. Qwen3.6, GLM-5.3): --spec-type draft-mtp --spec-draft-n-max 2.
           Output can differ slightly for some models (GLM-5.3 code text did); Qwen3.6 on the PC: faster decode, slower prompt processing (speed figures follow in a later release; one contended laptop run with experts on the CPU took 18 % longer, not a speed figure). ON BY DEFAULT
           for a MoE model with the head inside its file (owner 2026-12-21: drafting is on for users, off only in our own speed tests, which pass --no-mtp --no-ngram); off for a dense model
           (measured slower), a separate head file, --stock and --exact, and when the plan cannot fit the GPU with the draft; a start check that fails with MTP on, or a load out of GPU memory,
           restarts once without it. One line says why it is on or off
--ngram / --no-ngram  prompt n-gram drafting (--spec-type ngram-simple, no draft model, no extra weights): copies a run of tokens already in the prompt or the answer and lets the model check it,
           so answers that repeat the prompt (rewrite, fix, summarise-with-quotes) decode several times faster and others are unchanged. ON BY DEFAULT for any dense, non-recurrent model (measured only on Qwen3-4B wholly on the GPU; the start line says what is not measured); --no-ngram, MOE_CACHE_NGRAM=0 and --exact turn it off;
           drafting in your own --spec-type / -md / --draft* arguments wins
--no-sampling-defaults  do not pass the model card's sampling settings. By default, for Qwen3 / 3.5 / 3.6 / 3.8 / Qwen3-Next (MoE and dense) and GLM models,
           top-k and min-p follow the official card; temperature and top-p only when the server fixes the mode (--reasoning on|off,
           --reasoning-budget, enable_thinking in --chat-template-kwargs, or an Instruct model), since a request can switch thinking itself
           (--agent with a fixed mode: the card's coding values where it has them), skipping any you pass after -- and any the GGUF carries;
           low-bit quants loop less with them. These are server defaults, so a request that leaves a field out gets answers that differ from
           plain llama.cpp's. --exact and --stock set none of them.
           Requests that send their own values (agents send a temperature) still win. The card's presence penalty is not set as a server
           default: llama-server would apply it to every request that leaves the field out, a temperature-0 one included. The start line
           names the card's value; send it in the request (presence_penalty) or pass --presence-penalty N after -- if long answers loop
--api-key KEY  require this key on the API (passed to llama-server; better: LLAMA_API_KEY, not visible in the process list); needed when other machines can reach the server
MOE_CACHE_PYTHON  python with the gguf package for the planner (default: this python)"""


DENSE_FIT_TARGET_MIB = 256     # dense models: GPU memory --fit leaves free (llama.cpp default 1024: 6.3 tok/s vs 8.2 at 256 on a 14B that spills, laptop 8 GB)
PLUGIN_EXECUTOR_BEST_GAIN = 1.29    # LAUNCHER-1236: the best decode gain of the plugin's expert executor over stock for a model that fits in RAM (v0.3.8 laptop band, +29 %; release-code audit: -4 %)
LP35_MIN_CTX, LP35_MAX_CTX = 65536, 131072     # LAUNCHER-1477: the contexts the Qwen3.6-35B-A3B -ub 4096 default was measured at (64k, 128k); 256k went over the RAM budget


# LAUNCHER-1477 M1/M2: used RAM of the Qwen3.6-35B-A3B Q4_K_M runs on our test PC (--ram 24, Windows, Vulkan; n1219gain / l1477_ub_q36 records, PC 12-19, one run each = forecast): -ub 2048 against
# -ub 4096 at 64k 11414 -> 12239 MiB (+825) and at 128k 12987 -> 15132 MiB (+2145); between the two contexts the figures are interpolated. The check keeps 2 GiB of margin.
LP35_RAM_POINTS = ((65536, 11414, 825), (131072, 12987, 2145))      # (ctx, used RAM MiB at -ub 2048, what -ub 4096 adds MiB)
LP35_RAM_MARGIN_MIB = 2048


def lp35_ram_need_mib(ctx):
    """(peak MiB with -ub 4096, added MiB) for this context on our test PC's measurements, interpolated between 64k and 128k (clamped outside)."""
    (c0, b0, d0), (c1, b1, d1) = LP35_RAM_POINTS
    f = min(max((int(ctx or c0) - c0) / (c1 - c0), 0.0), 1.0)
    base, add = b0 + (b1 - b0) * f, d0 + (d1 - d0) * f
    return base + add, add


def lp35_ram_ok(a, machine, ctx=65536):
    """(ok, line): the Qwen3.6-35B -ub 4096 default adds host RAM (825 MiB at 64k, 2145 MiB at 128k on our test PC); it is taken only when the memory this server may use (--ram, the cgroup limit
    or the machine's own cap, mem_for_server) holds that run's peak at this context plus 2 GiB. The line says the figures and where they come from, both when it passes and when it does not.
    Unknown budget: not taken (nothing to check it against)."""
    try:
        got = machine.mem_for_server(a.ram)
    except Exception:
        got = None
    if not got:
        return False, "RAM check for -ub 4096: the memory budget for this server is unknown"
    peak, add = lp35_ram_need_mib(ctx)
    need = (peak + LP35_RAM_MARGIN_MIB) * 1048576
    line = (f"RAM check for -ub 4096 at {int(ctx) // 1024}k{' (below 64k: the 64k figure)' if int(ctx) < 65536 else ''}: this server may use {got / 2**30:.1f} GiB; on our test PC (Qwen3.6-35B-A3B Q4_K_M, --ram 24) the run peaked at {peak / 1024:.1f} GiB used "
            f"(-ub 4096 adds {add / 1024:.1f} GiB over -ub 2048) and {need / 2**30:.1f} GiB with a {LP35_RAM_MARGIN_MIB // 1024} GiB margin are needed")
    return got >= need, line + (": enough" if got >= need else ": not enough")


def gguf_plan_qwen35b(model):
    """True for a file with the Qwen3.6-35B-A3B shape the -ub 4096 default was measured on (planner/gguf_plan.qwen35b_dims_ok); False when unreadable."""
    try:
        planner_path()
        import gguf_plan
        return bool(gguf_plan.qwen35b_dims_ok(model))
    except Exception:
        return False


LONG_PROMPT_MIN_CTX = 32768     # the long-prompt mode is the default from this context up (--long-prompt: any context)
STOCK_HEADROOM = 1.5e9     # stock when model + this fits in the memory the server may use
STOCK_OFFLOAD_MIN_BATCH = 512     # stock runs with CPU expert layers: batches below this stay on the CPU (llama.cpp: 32; T5, RESULTS 68)


def decide(model, ram_gb=None, plugin_wanted=False, stock_wanted=False, machine=None):
    """Stock llama-server or the plugin for this model: (stock, size bytes, memory the server may use). The one rule server() and the control page
    (moe_cache_ui.plan_model) both use. When the model fits, stock is faster (its page cache holds the whole file and stays warm across restarts;
    Qwen3.6-35B at 24 GB: stock 42.9 vs plugin 36.6 warm / 33.4 cold, RESULTS 44). --fast, --hybrid and --always-plugin need the plugin;
    --stock runs stock whatever the size (to compare the two)."""
    try:
        size = sum(os.path.getsize(p) for p in model_parts(model))
    except OSError:
        size = None
    avail = machine.mem_for_server(ram_gb) if machine else mem_for_server(ram_gb)
    cap = None
    if not ram_gb:
        try:
            cap = machine.mem_cap() if machine else mem_cap()
        except Exception:
            cap = None
    return bool(stock_wanted or (size and avail and fits_ram_stable(model, size, avail, ram_gb, cap=cap) and not plugin_wanted)), size, avail


ENGINE_FIT_MARGIN = 1.5e9      # ENGINE-1644: the band around the fit line (model + STOCK_HEADROOM against the free memory) in which the last answer is kept (our rule, not measured)


def fits_ram_stable(model, size, avail, ram_gb=None, cap=None):
    """ENGINE-1644 (rule 8: the default engine flipped between two dry runs minutes apart near the line, Inkling 2 Mini 8k on the PC): "the model fits the memory the server may
    use" with hysteresis. Outside +-ENGINE_FIT_MARGIN of the line the plain test decides and is stored (CACHE_DIR/engine_fit.json, per model file and RAM size); inside the band the
    stored answer stands, and with none stored the answer is "does not fit" (the side that keeps memory headroom). Your --ram is a fixed figure: the plain test, nothing stored."""
    if not size or not avail:
        return False
    plain = size + STOCK_HEADROOM <= avail
    if ram_gb:
        return plain
    try:
        cap = float(cap or 0)               # THIS machine's mem_cap() (physical RAM minus max(4 GiB, 12.5 %)), from the caller
    except Exception:
        cap = 0.0
    if cap > 0:
        # critic d76e9601 B3 (main 12-23): the figure is the memory the server may use (the cgroup limit, else the RAM available now: mem_for_server), never more than the cap.
        # It used to be the cap itself, which ignored a cgroup limit under the model size and RAM other programs hold for hours. The bench's file-cache flush just before a
        # start (ENGINE-1644) moves the free figure by up to the band below, where the stored answer stands; it no longer replaces the reading.
        avail = min(avail, cap)
        plain = size + STOCK_HEADROOM <= avail
    gap = avail - (size + STOCK_HEADROOM)
    path = os.path.join(CACHE_DIR, "engine_fit.json")
    try:
        key = f"{os.path.realpath(model)}|{int(size)}|{int(mem_total() or 0) >> 30}"
    except Exception:
        return plain
    try:
        with open(path) as f:
            store = json.load(f)
        if not isinstance(store, dict):
            store = {}
    except (OSError, ValueError):
        store = {}
    if abs(gap) < ENGINE_FIT_MARGIN:
        got = store.get(key)
        return bool(got) if isinstance(got, bool) else False
    if store.get(key) is not plain:
        store[key] = plain
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = path + f".{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(store, f)
            os.replace(tmp, path)
        except OSError:
            pass                    # no cache folder: the plain test next time too (nothing worse than before)
    return plain


def prompt_cache_note(cram, extra, agent):
    """One plain line for the log (and so the control page's "What the launcher decided"): how much host RAM llama-server keeps for finished
    conversations (--cache-ram), how many conversations (slots) it serves at once and how many checkpoints each keeps. Two agents on one server
    reuse each other's shared prompt only while the prompt cache holds it (another project sizes its cache from free memory; ours: 2048 MiB, or off below
    16 GB of server memory where the RAM is worth more to the expert cache, RESULTS 44). Change it with: -- --cache-ram MiB."""
    if cram is None:
        mem = "this llama-server has no --cache-ram: its own prompt-cache default"
    elif re.fullmatch(r"-?\d+", str(cram)) and int(cram) == 0:
        mem = "off (--cache-ram 0): a conversation that is replaced is processed again when it comes back"
    elif re.fullmatch(r"-?\d+", str(cram)) and int(cram) < 0:
        mem = "no size limit (--cache-ram -1)"
    else:
        mem = f"up to {cram} MiB of host RAM keeps finished conversations for reuse (--cache-ram)"
    np_ = arg_after(extra, "-np", "--parallel")
    slots = f"{np_} slot{'s' if str(np_) != '1' else ''} (-np)" if np_ else "llama-server's default number of slots"
    cp = arg_after(extra, "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    cps = f", {cp} checkpoint{'s' if str(cp) != '1' else ''} per slot" if cp is not None and agent else ""
    pool = ""
    if re.fullmatch(r"-?\d+", str(cram)) and int(cram) == 0 and str(np_) != "1":
        # LAUNCHER-1462 side bug 3: without a prompt cache llama-server does not clear idle slots, and its slots share the one --ctx pool
        pool = ("; the slots share the one --ctx pool and idle conversations are not cleared, so a second conversation can fill it, and llama-server then "
                "drops the idle one (it prints 'failed to find a memory slot', its normal recovery)")
    return f"moe-cache: prompt cache: {mem}; {slots}{cps}{pool}. To change it: moe-cache-server ... -- --cache-ram MiB"


def default_alias(model):
    """The model name agent mode gives llama-server: the file name without .gguf and the shard suffix; for an Ollama blob (sha256-<hex>, no
    extension) the Ollama tag with ':' and '/' turned into '-' ('qwen3.6-35b-a3b'), so agents and saved conversations get a readable name."""
    base = os.path.basename(model)
    if re.fullmatch(r"sha256-[0-9a-f]{64}", base):
        try:
            from moe_cache_pick import ollama_name
            n = ollama_name(model)
        except Exception:
            n = None
        if n:
            return re.sub(r"[^A-Za-z0-9._-]", "-", n)
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", base)


class Machine:
    """The facts about this computer that launch decisions use (XA-2): memory and commit, the GPU list, drivers, CPU cores, which llama-server and plugin
    build are here, and the child processes the planning runs (the planner, `llama-server --help`). Every method asks the real system through the module's
    small probes (so a test can replace a probe, or pass a Machine subclass with fixed answers to launch_plan). Cheap probes are not cached: a launch
    asks each once or twice."""
    @property
    def windows(self):
        return WINDOWS

    def which(self, prog): return shutil.which(prog)
    def ldd(self, path): return ldd(path)
    def gpu_driver(self, name): return gpu_driver(name)
    def mem_total(self): return mem_total()
    def physical_cores(self): return physical_cores()
    def mem_cap(self): return mem_cap()
    def mem_for_server(self, ram_gb): return mem_for_server(ram_gb)
    def cgroup_limit(self): return cgroup_mem_limit()
    def mem_free(self): return mem_available_now()           # the system's free RAM, whatever the cgroup limit says (LAUNCHER-1382)
    def mem_available(self): return _mem_for_server(None)      # the RAM available now, not clipped at mem_cap() (the reserve is taken once, in ram_cap_decision)
    def win_memory(self): return win_memory()
    def win_commit(self): return win_commit()
    def win_dedicated_vram(self): return win_dedicated_vram()
    def win_driver_version(self, name): return win_driver_version(name)
    def win_cores(self): return win_cores()
    def win_core_groups(self): return getattr(win_cores, "groups", 1)      # set by win_cores() on its last call
    def list_devices(self, ls): return list_devices(ls)
    def list_devices_stdout(self, ls):
        """the device rows alone (stdout of the probe); the whole text when this text did not come from a probe that kept the two apart"""
        text = self.list_devices(ls)
        full, out = _LIST_DEVICES_STDOUT.get(ls, (None, None))
        return out if full == text and out is not None else text
    def list_devices_env(self, ls, env): return list_devices_env(ls, env)
    def pick_gpu(self, listing): return pick_gpu(listing)
    def pick_gpu_full(self, listing): return pick_gpu_full(listing)
    def nvidia_reports(self): return nvidia_reports()
    def ls_api(self, ls): return ls_api(ls)
    def lib_api(self, lib): return lib_api(lib)
    def pick_lib(self, ls): return pick_lib(ls)
    def ls_found_line(self, ls): return ls_found_line(ls)
    def ls_looked(self): return ls_looked()
    def load_env(self, ls, lib, method="auto"): return load_env(ls, lib, method)
    def vk_cache_cap(self, ls, model, listing=None): return vk_cache_cap(ls, model, listing)
    def run(self, cmd, **kw): return subprocess.run(cmd, **kw)
    def planner_answer(self, model, ctx, ram_gib, vram_gib): return planner_answer(model, ctx, ram_gib, vram_gib)
    def lib_exists(self, lib): return os.path.isfile(lib)
    def lib_has_block_cap(self, lib): return lib_has_block_cap(lib)
    def llama_candidates(self): return llama_candidates()

    def other_llama_servers(self): return other_llama_servers()
    def other_servers_vram(self, pids): return other_servers_vram(pids)

    def gpu_process_text(self): return win_gpu_process_text()       # LAUNCHER-1133

    def free_vram_bytes(self):
        planner_path()
        from gguf_plan import free_vram_bytes
        return free_vram_bytes()

    def free_vram_source(self):
        """Where free_vram_bytes' last figure came from: "nvidia-smi-free" (memory.free), "nvidia-smi" (total - used), "amd-sysfs" or None."""
        planner_path()
        import gguf_plan
        return gguf_plan.LAST_FREE_SOURCE[0]

    def gpu_identity(self):
        planner_path()
        from gguf_plan import gpu_identity
        return gpu_identity()

    def gpu_total_free_bytes(self):
        planner_path()
        from gguf_plan import gpu_total_free_bytes
        return gpu_total_free_bytes()

    def has_cpu_atom(self): return os.access("/sys/devices/cpu_atom/cpus", os.R_OK)
    def has_cpu_core(self): return os.access("/sys/devices/cpu_core/cpus", os.R_OK)

    def cpu_atom_count(self):
        """Efficiency cores of a hybrid Intel CPU on Linux (0 when unreadable)."""
        try:
            return len(parse_cpus(open("/sys/devices/cpu_atom/cpus").read()))
        except Exception:
            return 0

    def perf_core_mask(self):
        """Hex mask of one hardware thread per performance core (Linux hybrid CPUs); None when unreadable."""
        try:
            cores = parse_cpus(open("/sys/devices/cpu_core/cpus").read())
            prim = [c for c in cores if min(parse_cpus(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read())) == c]
            return hex(sum(1 << c for c in prim))
        except Exception:
            return None


    def dense_core_mask(self):
        """(hex mask, thread count) for a dense model that runs partly on the CPU next to a GPU: BOTH hardware threads of all performance cores but two (Linux hybrid CPUs),
        so the GPU driver's threads have cores of their own. Laptop i7-13620H (6 P-cores), Qwen3-14B, FFN in RAM: 8 threads on 4 cores 8.7 tok/s, 12 threads 7.3, the old
        6 single threads (one per core) 5.1; layer split 8.3 vs 5.9-6.8; RAM only +8 %; a MoE does not gain (17.3 with 6 singles, 12-14 with 8 threads). None when unreadable."""
        try:
            cores = parse_cpus(open("/sys/devices/cpu_core/cpus").read())
            prim = sorted(c for c in cores if min(parse_cpus(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read())) == c)
            use = prim[:max(1, len(prim) - 2)]
            cpus = sorted({t for c in use for t in parse_cpus(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read())})
            return hex(sum(1 << c for c in cpus)), len(cpus)
        except Exception:
            return None


class LaunchPlan:
    """What server() will do: the decisions (engine stock/plugin, GPU layers, micro-batch, KV type, prompt cache), the environment and the llama-server
    command line, and every line the launcher said while deciding (notes: (text, is_error)). Built by launch_plan(); run_launch_plan() runs it."""
    notes = ()
    autotune = None              # LAUNCHER-994: the auto-tune result (bin/moe_cache_autotune.py) or None
    tune_fallback = None         # LAUNCHER-1045: callable -> (cmd, env) of the plan without the stored pick, or None
    commit_refusal = None        # LAUNCHER-991: why this plan must not be started (Windows commit too small even for the smallest layout), or None

    @property
    def reasons(self):
        return [t for t, e in self.notes if not e]

    @property
    def warnings(self):
        return [t for t, e in self.notes if e]

    @property
    def kv(self):
        return "q8_0" if self.kv_q8 else "f16"

    def numbers(self):
        """ENGINE-029: the figures the control page shows, from this plan alone (the model's layers and sizes from the planner's answer, the placement the launcher
        chose: n_cpu_moe, micro-batch, KV type). None when the planner gave no answer. The page used to combine planner_info, tuned and these fields itself."""
        pl, tuned = self.planner_info, self.tuned
        if not pl:
            return None
        ncmoe = int(self.n_cpu_moe) if str(self.n_cpu_moe).isdigit() else pl["n_cpu_moe"]
        layers = pl["layers"]
        import moe_cache_planfile
        return {"layers": layers, "gpu_expert_layers": max(0, layers - min(ncmoe, layers)), "n_cpu_moe": ncmoe, "cache_GiB": pl["cache_GiB"],
                "cpu_experts_GiB": pl["cpu_experts_GiB"], "free_vram_GiB": moe_cache_planfile.planned_free_gib(self) or pl["free_vram_GiB"],   # LAUNCHER-1152
                "ub": int(self.ub) if str(self.ub).isdigit() else (tuned["ub"] if tuned else None), "kv_cache": self.kv,
                "experts": pl["experts"], "used": pl["used"], "arch": pl["arch"]}

    def command_line(self, windows=None):
        """The line --dry-run prints: environment settings, then the command (PowerShell form on Windows); the API key is never shown."""
        shown = [(k, "(hidden)" if k == "LLAMA_API_KEY" else v) for k, v in self.env + self.key_env]
        if self.machine.windows if windows is None else windows:
            return "".join(f'$env:{k}="{v}"; ' for k, v in shown) + "& " + " ".join(f'"{c}"' if " " in c else c for c in self.cmd)
        # LAUNCHER-1429 #15: an argument or an environment value with a space is quoted (single quotes, shell-safe), as the Windows form quotes it, so the printed line can be pasted;
        # every other argument is printed as it is (the -ot patterns keep their ( | \\ characters: the goldens and the tools that read the plan line depend on them)
        q = lambda x: shlex.quote(x) if " " in x else x
        return ("env " + " ".join(f"{k}={q(str(v))}" for k, v in shown) + " " if shown else "") + " ".join(q(str(c)) for c in self.cmd)

    def job_limit_note(self):
        return f"moe-cache: (would set a Windows job memory limit of {self.win_limit / 1e9:.1f} GB on llama-server)" if self.win_limit else None

    def dry_run_lines(self):
        """What --dry-run shows, as one list: the reasons (stdout), the job-limit note, the command, then the warnings (stderr)."""
        out = [t for t, e in self.notes if not e]
        if self.job_limit_note():
            out.append(self.job_limit_note())
        out.append(self.command_line())
        out += [t for t, e in self.notes if e]
        return [l for l in "\n".join(out).splitlines() if l.strip()]

    def autotune_dict(self):
        t = self.autotune
        return None if not t else {k: t.get(k) for k in ("state", "picked", "changed", "why", "rows", "total_s", "budget_s", "tuned_at", "locked", "lines", "prompt_tokens", "decode_tokens")}

    def settings(self):
        """The plan file's content: every setting decided, with value, source (probe / measured / constant / user / llama) and a plain reason (bin/moe_cache_planfile.py)."""
        import moe_cache_planfile
        return moe_cache_planfile.build(self)

    def settings_safe(self):
        try:
            return self.settings()
        except Exception:                          # the plan file never breaks --plan-json (the control page reads it)
            return None

    def to_dict(self):
        return {"engine": self.engine, "method": self.method, "model": self.model, "llama_server": self.ls, "ctx": self.ctx, "port": self.port,
                "n_cpu_moe": self.n_cpu_moe, "micro_batch": self.ub, "kv_cache": self.kv, "prompt_cache_mib": self.cache_ram,
                "model_bytes": self.size, "memory_bytes": self.avail, "profile": self.profile, "alias": self.alias,
                "windows_job_limit_bytes": self.win_limit, "argv": list(self.cmd),
                "env": [[k, "(hidden)" if k == "LLAMA_API_KEY" else v] for k, v in self.env + self.key_env],
                "command_line": self.command_line(), "reasons": self.reasons, "warnings": self.warnings,
                "notes": [[t, e] for t, e in self.notes], "dry_run_lines": self.dry_run_lines(), "autotune": self.autotune_dict(), "settings": self.settings_safe(),
                **({"approx": getattr(self.a, "approx_info")} if getattr(self.a, "approx_info", None) else {}),
                **({"floor": self.floor} if getattr(self, "floor", None) else {})}


def parse_server(argv):
    """-> (options, arguments for llama-server after --, the launcher's own argument list): the command line of `moe_cache.py server`."""
    ap = argparse.ArgumentParser(prog="moe_cache.py server", description="run llama-server with the expert-cache plugin",
                                 epilog=SERVER_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="the .gguf file (leave out to use the one `moe_cache.py pick --apply` chose)")
    ap.add_argument("--project"); ap.add_argument("--profile"); ap.add_argument("--ram", type=gb_arg); ap.add_argument("--vram", type=gb_arg)
    ap.add_argument("--max-ram", type=max_ram_arg)    # 0 = no cap (the help says so; gb_arg refused it)
    ap.add_argument("--ctx", type=int); ap.add_argument("--n-cpu-moe"); ap.add_argument("--port", type=port_arg, default=8080)
    ap.add_argument("--llama-server", default=default_llama_server())
    ap.add_argument("--load-method", default="auto", choices=["auto", "preload", "path"])
    ap.add_argument("--gpu-cache", default=""); ap.add_argument("--gpu-margin", type=float); ap.add_argument("--ub", default="auto")
    ap.add_argument("--fast", nargs="?", const="1", choices=["1", "2", "kv", "fewer"]); ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--leave-room", action="store_true", default=os.environ.get("MOE_CACHE_LEAVE_ROOM", "0") not in ("", "0"))   # I use this PC too
    ap.add_argument("--long-prompt", action="store_true")      # long-prompt mode (v0.3.8): -ub 4096 + --fast=kv when the memory plan allows; since 2026-11-08 also the DEFAULT (see kv_stage); the flag asks for it at any context
    ap.add_argument("--kv-4bit", dest="kv_4bit", action="store_true")      # opt in to the 4-bit KV steps (K q8_0 / V q4_0, then q4_0 / q4_0) of the dense ladder; off by default since 2026-11-20 (owner)
    ap.add_argument("--no-start-check", "--no-probe", dest="no_probe", action="store_true")           # ENGINE-1617: no start check (one greedy 8-token request after /health; --no-probe is the first name)
    ap.add_argument("--no-long-prompt", action="store_true")   # opt out of the default long-prompt mode: -ub 2048 and the f16 KV cache, as before v0.3.8
    ap.add_argument("--retune", action="store_true")    # LAUNCHER-994: measure the candidate plans again and replace the stored auto-tune pick (bin/moe_cache_autotune.py)
    ap.add_argument("--exact", action="store_true")     # keep the f16 KV cache at 128k+ (default there is --fast=kv, owner 2026-10-30)
    ap.add_argument("--no-ecores", action="store_true"); ap.add_argument("--no-pin", action="store_true"); ap.add_argument("--allow-sleep", action="store_true")
    ap.add_argument("--open", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--always-plugin", action="store_true")
    ap.add_argument("--mmproj", metavar="auto|FILE")        # PROTOTYPE (MM6): pass a vision projector and count it in the plan; default off
    ap.add_argument("--cpu-only", action="store_true", help="run on the CPU only: --device none and -ngl 0 (also chosen by itself when llama-server lists no GPU)")
    ap.add_argument("--auto-fit", action="store_true")      # MM6: a dense model gets no -ngl 99, so llama.cpp's --fit places the layers; since the dense route (LAUNCHER-732) this is the default for dense models
    ap.add_argument("--cpu-gpu-split", nargs="?", const="auto", default=None, metavar="auto|FRACTION")   # DECODE-917 (patch 0091): the GPU also computes part of the rows of the RAM-held FFN weights (opt-in, CUDA or Vulkan)
    ap.add_argument("--no-ffn-ram", action="store_true")    # dense models bigger than the GPU: no FFN-weights-in-RAM plan (-ot), llama.cpp's --fit layer split instead
    ap.add_argument("--no-auto-fit", action="store_true")   # dense models: go back to the blind -ngl 99
    ap.add_argument("--no-commit-check", action="store_true")    # LAUNCHER-991: start although the estimate says Windows' free commit is too small (see commit_stage)
    ap.add_argument("--share-ram", action="store_true")     # MULTIMODEL-003: the check below is on by default now; the flag only adds the "none running" line
    ap.add_argument("--no-share-ram", action="store_true")  # MULTIMODEL-003: do not count the RAM other llama-servers hold (this server keeps its full budget)
    ap.add_argument("--peers", action="store_true")         # PROTOTYPE (N2/MM2): servers started with this share one memory cap at run time through a folder of small files; default off
    ap.add_argument("--multi-gpu", action="store_true")     # PROTOTYPE: plan for 2+ GPUs (planner/multigpu.py); default off
    ap.add_argument("--no-mg-drop", action="store_true", help="with --multi-gpu: use every card (the default also leaves out a much slower card when the bandwidth model says it slows decode; --exact keeps every card too)")
    ap.add_argument("--lan", action="store_true")           # SERVER-016: listen on this PC's home-network address, API key forced (bin/moe_cache_lan.py, docs/guides/lan-access.md)
    ap.add_argument("--lan-address", default=None)          # with --lan: which private address of this PC (default: the first one found)
    ap.add_argument("--allow-public", action="store_true")  # lets --host / --lan listen on a public (internet) address; off by default
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--no-ckpt-reserve", dest="no_ckpt_reserve", action="store_true")      # LAUNCHER-1650: agent mode keeps 1 GiB, not the checkpoints' size
    ap.add_argument("--no-floor", dest="no_floor", action="store_true")      # LAUNCHER-1646: do not hold the plan to plain llama.cpp's own plan
    ap.add_argument("--agent", action="store_true"); ap.add_argument("--no-warm", action="store_true"); ap.add_argument("--no-starter", action="store_true"); ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"))
    ap.add_argument("--mtp", action="store_true", default=None); ap.add_argument("--no-mtp", dest="mtp", action="store_false")
    ap.add_argument("--ngram", action="store_true", default=None); ap.add_argument("--no-ngram", dest="ngram", action="store_false")      # DECODE-1612: prompt n-gram drafting
    ap.add_argument("--no-sampling-defaults", action="store_true")
    ap.add_argument("--no-vram-watch", action="store_true"); ap.add_argument("--no-stall-watch", action="store_true")      # LAUNCHER-1744: the GPU spill watch (Windows) and the stall heartbeat, both warn only
    ap.add_argument("--no-vk-pipeline-cache", action="store_true")      # PATCH-1648: keep the Vulkan pipeline cache (patch 0110, on by default where the kit has it) off
    ap.add_argument("--approx", choices=["exact", "safe", "careful", "aggressive"], default=None)      # QUALITY-970: opt-in tiers that change answers (bin/moe_cache_approx.py); off by default
    ap.add_argument("--approx-off", action="append", default=[], metavar="MODE"); ap.add_argument("--approx-unverified", action="store_true"); ap.add_argument("--no-approx-canary", action="store_true")
    ap.add_argument("--spec-draft-n-max", type=int, default=None, metavar="N")        # LAUNCHER-1565: the MTP / draft length, a launcher flag too (it used to need `-- --spec-draft-n-max N`); merged into the llama-server flags below
    ap.add_argument("--print-systemd", action="store_true")  # SERVER-005: print docs/reference/moe-cache-server.service filled with this command line and the memory limits, and exit
    ap.add_argument("--plan-file", metavar="PATH", help=argparse.SUPPRESS)           # write the plan file (every setting, its source and reason) there; a real start writes it to <cache>/plans/port-PORT.json
    ap.add_argument("--plan-json", action="store_true")      # print the launch plan as JSON (argv, environment, reasons, warnings) and exit; nothing is started
    extra = []
    if "--" in argv:
        i = argv.index("--"); argv, extra = argv[:i], split_equals_flags(argv[i + 1:])
    # critic R1 on 56784b9e: argparse reads a short flag glued to -h (llama-server's -hf / -hfr / -hff) as "-h -f": the launcher printed its own
    # help and exited 0, and the flag never reached the hint below. Such a word is not a launcher option: it is refused with the hint like any other
    for i, x in enumerate(argv):
        if re.match(r"^-h[A-Za-z]", x) and x.split("=", 1)[0] not in ap._option_string_actions:
            bad = [x] + ([argv[i + 1]] if i + 1 < len(argv) and not argv[i + 1].startswith("-") else [])
            ap.error(unknown_args_message(bad, options=ap._option_string_actions, tool_flags=binary_flags(_arg_value(argv, "--llama-server") or default_llama_server())))
    a, unknown = ap.parse_known_args(fast_levels_only(argv))
    WATCH_OFF[:] = [f for f, on in (("--no-vram-watch", a.no_vram_watch), ("--no-stall-watch", a.no_stall_watch)) if on]       # LAUNCHER-1744
    if unknown:
        ap.error(unknown_args_message(unknown, options=ap._option_string_actions,
                                      tool_flags=binary_flags(a.llama_server) if any(str(x).startswith("-") for x in unknown) else None))
    if a.spec_draft_n_max is not None:
        if a.spec_draft_n_max < 1:
            raise SystemExit("--spec-draft-n-max needs a number of 1 or more (the draft length, tokens guessed per step)")
        if arg_after(extra, "--spec-draft-n-max") is None and not any(str(x).startswith("--spec-draft-n-max=") for x in extra):
            extra = extra + ["--spec-draft-n-max", str(a.spec_draft_n_max)]
        elif arg_after(extra, "--spec-draft-n-max") != str(a.spec_draft_n_max):
            raise SystemExit(f"--spec-draft-n-max {a.spec_draft_n_max} and the one after -- differ: give one")
    return a, extra, argv


FAST_LEVELS = ("1", "2", "kv", "fewer")


def fast_levels_only(argv):
    """LAUNCHER-004: a bare `--fast` followed by anything that is not a level (1, 2, kv, fewer) means level 1: `--fast model.gguf` must not read the path as the level."""
    return ["--fast=1" if t == "--fast" and (i + 1 >= len(argv) or argv[i + 1] not in FAST_LEVELS) else t for i, t in enumerate(argv)]


SYSTEMD_TEMPLATE = os.path.join(HERE, "docs", "reference", "moe-cache-server.service")


def unit_word(w):
    """One word of a systemd ExecStart= line: double-quoted when it has a space or a quote, \\ and \" escaped, % and $ doubled (systemd expands both)."""
    w = str(w).replace("%", "%%").replace("$", "$$")
    return '"' + w.replace("\\", "\\\\").replace('"', '\\"') + '"' if re.search(r"[\s\"'\\;]", w) else w


def systemd_unit(a, extra, argv, template=None):
    """SERVER-005: the text of docs/reference/moe-cache-server.service with this launcher's paths and this command line in ExecStart (absolute model, llama-server and
    launcher paths, because a user unit has no shell PATH), and MemoryMax / MemoryHigh from --ram, else the launcher's own memory cap (MemoryHigh 8 % below
    it). The API key never goes into the unit (a unit file is readable); returns (text, notes)."""
    notes = []
    text = template if template is not None else open(SYSTEMD_TEMPLATE, encoding="utf-8").read()
    args, i = [], 0
    while i < len(argv):
        t = argv[i]
        if t == "--print-systemd":
            pass
        elif t == "--api-key":
            i += 1
            notes.append("--api-key left out of the unit (it would be readable there): put LLAMA_API_KEY=... in a file and add EnvironmentFile=%h/.config/moe-cache/key.env, "
                         "or use the stored key (python3 bin/moe_cache.py key)")
        elif t.startswith("--api-key="):
            notes.append("--api-key left out of the unit (it would be readable there): use EnvironmentFile= or the stored key (python3 bin/moe_cache.py key)")
        else:
            args.append(os.path.abspath(t) if (a.model and t == a.model) else t)
        i += 1
    if extra and "--" not in args:
        args += ["--"] + extra
    if not any(x == "--llama-server" or x.startswith("--llama-server=") for x in args):
        ls = shutil.which(a.llama_server) or a.llama_server
        if os.path.isabs(ls):
            args = args[:1] + ["--llama-server", ls] + args[1:] if args and not args[0].startswith("-") else ["--llama-server", ls] + args
        else:
            notes.append("llama-server was not found: add --llama-server /full/path to the ExecStart line")
    exe = os.path.join(HERE, "bin", "moe-cache-server")
    lines = ["ExecStart=" + " ".join(unit_word(x) for x in [exe] + args)]
    cap = float(a.ram) * 1e9 if a.ram else mem_cap()
    if cap:
        gib = cap / 2**30
        mx = max(1, int(gib + 0.999))
        hi = max(1, int(gib * 0.92))
        lines += [f"MemoryHigh={min(hi, mx)}G", f"MemoryMax={mx}G"]
        notes.append(f"MemoryMax={mx}G is " + (f"--ram {a.ram} GB" if a.ram else "the launcher's memory cap for this machine") + f"; MemoryHigh={min(hi, mx)}G makes the kernel reclaim first; "
                     "moe-cache sizes its cache below the smaller of the two")
    out = []
    for l in text.splitlines():
        if l.startswith("ExecStart="):
            out.append(lines[0])
        elif l.startswith("MemoryHigh=") and len(lines) == 3:
            out.append(lines[1])
        elif l.startswith("MemoryMax=") and len(lines) == 3:
            out.append(lines[2])
        elif l.startswith("# EDIT 1:"):
            out.append("# Generated by moe-cache-server --print-systemd from your command line: the paths are absolute. Check the model and options.")
        elif l.startswith("# EDIT 2:") and len(lines) == 3:
            out.append("# The memory the server may use in total (see the note printed with this unit). MemoryMax is the hard stop, MemoryHigh makes the kernel reclaim first")
        else:
            out.append(l)
    return "\n".join(out) + "\n", notes


def my_child_pids():
    """Linux: the pids whose parent is this process (read from /proc). Windows and other systems: []."""
    out = []
    if not sys.platform.startswith("linux"):
        return out
    me = os.getpid()
    try:
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat", "rb") as f:
                    st = f.read()
                if int(st[st.rindex(b")") + 2:].split()[1]) == me:       # field 4 after the command name = ppid
                    out.append(int(d))
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        pass
    return out


def kill_my_children(grace=2.0):
    """SERVER-1375 / TEST-1439 (R22): a SIGTERM while the launcher is still in its setup used to end it at once and leave the probe it was waiting on (llama-server --version
    / --list-devices) running to its own time limit. The launcher's own children (and their groups) get SIGTERM first (critic 644ebfd7 L4: a server that was just started can
    shut down cleanly and write what it learned), and SIGKILL after `grace` seconds for any that is still there. Linux only: Windows has no /proc; there the launcher is tied to
    its children with a job object instead (tie_setup_children_to_launcher_windows). Returns the pids it signalled."""
    pids = my_child_pids()
    mine = os.getpgid(os.getpid())
    groups = {}
    for pid in pids:
        try:
            groups[pid] = os.getpgid(pid)
        except OSError:
            pass
    def send(pid, sig):
        try:
            g = groups.get(pid)
            os.killpg(g, sig) if g is not None and g != mine else os.kill(pid, sig)
        except (OSError, ProcessLookupError):
            pass
    for pid in pids:
        send(pid, signal.SIGTERM)
    end = time.time() + grace
    left = set(pids)
    while left and time.time() < end:
        for pid in list(left):
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
                if done:
                    left.discard(pid)
            except OSError:
                left.discard(pid)          # reaped elsewhere (the Popen object): gone
        if left:
            time.sleep(0.05)
    for pid in left:
        send(pid, signal.SIGKILL)
    for g in {g for g in groups.values() if g != mine}:       # critic 2aed5a88 L-e: members of a child's group that ignored TERM are killed even when the leader is already gone
        try:
            os.killpg(g, signal.SIGKILL)
        except OSError:
            pass
    return pids


_SETUP_JOB = None
_SETUP_JOB_STATE = {}


def tie_setup_children_to_launcher_windows(k32=None):
    """SERVER-1375 / TEST-1439, the Windows half (R22): the probes of the setup stages (llama-server --version / --list-devices) are children of the launcher; when the
    launcher is killed (task manager, a closed window, a script's TerminateProcess) they used to run on to their own time limit. The launcher puts ITSELF into a job object
    with KILL_ON_JOB_CLOSE: every child it starts afterwards is born inside that job, and when the launcher ends by any means the last handle closes and Windows kills them.
    The flag is cleared again when setup ends (release_setup_job_windows): a browser started by --open must outlive the launcher. A launcher already inside another job
    (Windows 8 and later nest jobs) keeps that job too. Not Windows: returns False silently. When Windows refuses (a parent job that forbids nesting or breakaway, no
    rights) it prints ONE line and returns False, the launch goes on (the probes then keep their time limit, as before). `k32` = a stand-in for ctypes.windll.kernel32 (tests).
    Every handle goes through wintypes.HANDLE with argtypes set: a bare Python int is converted to a 32-bit C long on Windows and the pseudo-handle -1 of GetCurrentProcess
    overflows it (critic 644ebfd7 H2)."""
    global _SETUP_JOB
    if _SETUP_JOB is not None:
        return True
    if k32 is None and sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
        class IOC(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class EXT(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("Io", IOC), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        k32 = k32 or ctypes.windll.kernel32
        H = wintypes.HANDLE
        k32.CreateJobObjectW.restype = H
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.GetCurrentProcess.restype = H
        k32.GetCurrentProcess.argtypes = []
        k32.SetInformationJobObject.argtypes = [H, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [H, H]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [H]
        job = k32.CreateJobObjectW(None, None)
        info = EXT()
        info.Basic.LimitFlags = 0x2000           # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if job and k32.SetInformationJobObject(H(job), 9, ctypes.byref(info), ctypes.sizeof(info)) and \
                k32.AssignProcessToJobObject(H(job), H(k32.GetCurrentProcess())):
            _SETUP_JOB = job            # kept open for the launcher's life (the handle closes when it ends)
            _SETUP_JOB_STATE.update(k32=k32, info=info, H=H, ctypes=ctypes)
            return True
        if job:
            k32.CloseHandle(H(job))
        why = "Windows refused the job object"
    except Exception as e:
        why = f"{type(e).__name__}: {e}"
    say(f"moe-cache: note: the launcher could not tie its setup checks to itself ({why}); if it is killed during setup, a llama-server check may run on to its own time limit", err=True)
    return False


def release_setup_job_windows():
    """Setup is over: the launcher's own job no longer kills on close (a browser opened by --open, or anything else the launcher starts later, outlives it; llama-server has its
    own job from _kill_with_parent_windows). Returns True when the flag was cleared, False when there was nothing to clear. When the launcher is tied but Windows refuses to
    clear the flag it prints ONE line (a browser opened by --open would then end with the launcher) and returns False."""
    st = _SETUP_JOB_STATE
    if _SETUP_JOB is None or not st:
        return False
    try:
        st["info"].Basic.LimitFlags = 0
        if st["k32"].SetInformationJobObject(st["H"](_SETUP_JOB), 9, st["ctypes"].byref(st["info"]), st["ctypes"].sizeof(st["info"])):
            return True
        why = "Windows refused"
    except Exception as e:
        why = f"{type(e).__name__}: {e}"
    say(f"moe-cache: note: the launcher could not release its setup job ({why}): a browser opened by --open will end with the launcher", err=True)
    return False


def install_setup_sigterm(a=None):
    """The SIGTERM handler for the launcher's setup stages (before the server is started and run_child installs its own): kill the probe children, then end by the signal
    as before (default action, return code -15). Windows: no signal; on a real start the launcher is tied to its children with a job object instead (not for --dry-run,
    --plan-json or --print-systemd, which start nothing)."""
    if WINDOWS:
        if a is None or a.dry_run or a.plan_json or a.print_systemd:
            return False
        return tie_setup_children_to_launcher_windows()
    if threading.current_thread() is not threading.main_thread():
        return False
    def on_term(signum, frame):
        kill_my_children()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
    signal.signal(signal.SIGTERM, on_term)
    return True


def server(argv):
    full_argv = list(argv)
    a, extra, argv = parse_server(argv)
    install_setup_sigterm(a)         # SERVER-1375 / TEST-1439: a SIGTERM during setup also ends the probe child; run_child replaces it once the server runs
    if a.print_systemd:
        if not a.model:
            raise SystemExit("--print-systemd needs the model: moe-cache-server /path/MODEL.gguf --agent --print-systemd")
        try:
            unit, notes = systemd_unit(a, extra, argv)
        except OSError as e:
            raise SystemExit(f"--print-systemd: the template {SYSTEMD_TEMPLATE} cannot be read ({e})")
        sys.stdout.write(unit)
        for n in notes:
            say("moe-cache: " + n, err=True)
        return 0
    ex_ = [str(x) for x in (extra or [])]
    for i_, x_ in enumerate(ex_):          # LAUNCHER-1521 L2 (R22): llama.cpp's -fa takes on|off|auto; a bare -fa makes llama-server refuse to start, and said nothing here before
        if x_ in ("-fa", "--flash-attn") and (i_ + 1 >= len(ex_) or ex_[i_ + 1].startswith("-")):
            say("moe-cache: warning: your -fa has no value (on, off or auto): llama-server will refuse to start with it", err=True)
            break
    a.autotune_probe = not (a.dry_run or a.plan_json)       # LAUNCHER-994: only a real start measures; everything that just describes the launch reads the stored pick
    plan = launch_plan(a, extra, argv, quiet=a.plan_json)
    if a.autotune_probe:
        plan = settle_first_start(plan, lambda: _replan_from_stored(full_argv, plan.machine))        # LAUNCHER-1323
    if plan.commit_refusal and not a.dry_run and not a.plan_json:
        raise SystemExit(plan.commit_refusal)       # LAUNCHER-991: before anything loads a model, the --approx canary included
    if a.max_ram and not a.plan_json:
        os.environ["MOE_CACHE_MAX_RAM_GB"] = a.max_ram     # this process is the launch: its later memory decisions (OOM retry, warm-keeper threads) keep the cap
    if a.dry_run or a.plan_json:
        plan_file_stage(a, plan)
    if a.plan_json:
        print(json.dumps(plan.to_dict(), indent=1))
        return 0
    if WINDOWS and not a.dry_run:
        win_console_no_quickedit()                    # WINDOWS-023: a stray click in this window must not freeze the server pipe
    argv_final = list(full_argv)           # the arguments the final plan is made from (the start check's -ub 2048 re-plan starts from them)
    if getattr(a, "approx_info", None) and not a.dry_run:
        final = approx_canary(plan)
        if final and final != a.approx:
            argv_full = list(full_argv)
            i = next((k for k, t in enumerate(argv_full) if t == "--approx" or t.startswith("--approx=")), None)
            if i is not None:
                argv_full[i:i + (1 if "=" in argv_full[i] else 2)] = [f"--approx={final}"]
                a2, extra2, argv2 = parse_server(argv_full)
                a2.autotune_probe = getattr(a, "autotune_probe", False)       # LAUNCHER-1234 row 19: the stepped-down plan is tuned like the first one
                plan = launch_plan(a2, extra2, argv2)
                argv_final = argv_full
                if getattr(a2, "approx_info", None):
                    a2.approx_info["canary"] = f"stepped down from {a.approx} to {final}"
    try:
        if start_check_known_bad(a, plan):         # ENGINE-1617 N4: an earlier start with this plan answered with garbage: plan it again as --ub 2048 (the launcher's own plan for 2048)
            a2, extra2, argv2 = parse_server(_with_ub_2048(argv_final))
            a2.autotune_probe = getattr(a, "autotune_probe", False)
            say("moe-cache: start check: an earlier start with these settings (-ub 4096, the long-prompt mode) answered a plain request with garbage: planning this start at -ub 2048 (a changed model file, server build or plugin is checked at 4096 again)")
            plan = launch_plan(a2, extra2, argv2)
            a2._ub2048_replan = True
            a = a2
    except SystemExit:
        raise
    except Exception as e:           # never block a start by the check's own re-plan: the 4096 plan stays and the check runs as usual
        say(f"moe-cache: start check: could not plan at -ub 2048 ({type(e).__name__}: {e}); the plan stays", err=True)
    try:
        if start_check_mtp_bad(a, plan):         # DEFAULTS-1613: an earlier start with this plan answered wrongly with MTP on and right without it: plan it again without MTP
            argv_m = _with_no_mtp(_with_ub_2048(argv_final) if getattr(a, "_ub2048_replan", False) else argv_final)
            a2, extra2, argv2 = parse_server(argv_m)
            a2.autotune_probe = getattr(a, "autotune_probe", False)
            say("moe-cache: start check: an earlier start with these settings answered a plain request wrongly with MTP on and rightly without it: this start runs without MTP "
                "(a changed model file, server build or plugin is checked with MTP again; --mtp turns it on anyway)")
            plan = launch_plan(a2, extra2, argv2)
            a = a2
            argv_final = argv_m              # the -ub 2048 restart keeps MTP off too
    except SystemExit:
        raise
    except Exception as e:
        say(f"moe-cache: start check: could not plan without MTP ({type(e).__name__}: {e}); the plan stays", err=True)
    if not a.dry_run:
        plan_file_stage(a, plan)                      # the final plan (after the canary), and not over the file of a server that already holds the port
    plan.a.start_check_replan = make_replan_2048(argv_final, plan)
    return run_launch_plan(plan)


def make_replan_2048(full_argv, plan):
    """ENGINE-1617: the start check's one restart at -ub 2048 plans again (placement for the smaller compute buffer), without measuring (stored picks).
    ENGINE-1617c L3: --retune is dropped and the first plan's fit-probe budget is shared (no fresh budget). Returns None / (cmd, env) like the hook the start check calls."""
    _fa = list(full_argv)
    def _replan_2048():
        a3, e3, v3 = parse_server(_with_ub_2048(_fa))
        a3.autotune_probe = False
        a3.retune = False
        a3.fit_budget = fit_budget_for(plan.a)
        p3 = launch_plan(a3, e3, v3, machine=plan.machine, quiet=True)
        if p3.commit_refusal:
            return None
        return p3.cmd, child_environ(p3.env + p3.key_env)
    return _replan_2048


def _replan_from_stored(full_argv, machine=None):
    """LAUNCHER-1323: the plan the NEXT start would make: the same arguments planned again from scratch (fresh options, so no state of the first plan leaks), without measuring
    (the auto-tune reads the pick it just stored; --retune is dropped here, it only said "measure", which was just done), quiet (nothing printed twice). machine: the first plan's
    own Machine object (its 60 s device-listing memo may still hold; its free-memory and RAM readings are LIVE and are read again, seconds after the probe servers stopped: why
    settle_first_start ignores the RAM-derived settings and takes a stricter plan only on a bigger measured buffer)."""
    a2, extra2, argv2 = parse_server(list(full_argv))
    a2.autotune_probe = False
    a2.retune = False
    return launch_plan(a2, extra2, argv2, machine=machine, quiet=True)


SETTLE_FLAGS = (("-ub", ("-ub", "--ubatch-size")), ("--n-cpu-moe", ("--n-cpu-moe", "-ncmoe")), ("-np", ("-np", "--parallel")), ("-ctk", ("-ctk", "--cache-type-k")),
                ("-ctv", ("-ctv", "--cache-type-v")), ("--moe-cache-mib", ("--moe-cache-mib",)))


SETTLE_LIVE_ENV = ("MOE_CACHE_RAM_GIB", "MOE_CACHE_MAX_RAM_GB", "MOE_CACHE_PEER_CAP_GIB", "MOE_CACHE_HOST_RESERVE_MIB")      # worked out from the RAM / commit available NOW: they drift between two plans made seconds apart


def _settle_view(cmd, env):
    """(command without the port and the live --cache-ram value, environment without the live RAM readings): what a re-plan has to change to count as a different plan."""
    c, mask = [], False
    for t in cmd:
        c.append("<live>" if mask else t)
        mask = t in ("--port", "--cache-ram")
    return c, sorted((k, v) for k, v in env if k not in SETTLE_LIVE_ENV)


def settle_line(engine, n1, n2):
    """LAUNCHER-1521 (R22; critic 3e6f02eb M1): what runs after a first-start settle changed --n-cpu-moe from n1 to n2 (None = no flag: all experts on the GPU); None when it did not change.
    Only the plugin engine printed "experts of N layers stay on the CPU and are managed by the cache" for the first plan, so only there is a number to correct; the stock engine says it once."""
    if (n1 or 0) == (n2 or 0):
        return None
    what = f"experts of {n2} layers stay on the CPU" if n2 else "all experts fit on the GPU"
    if engine == "plugin":
        return (f"moe-cache: {what}" + (" and are managed by the cache" if n2 else "")
                + (f" (not the {n1} named above: the auto-tune's loads measured this machine)" if n1 else " (the auto-tune's loads measured this machine)"))
    return f"moe-cache: after measuring, {what}" + (f" (the plan first said {n1})" if n1 else "")


def settle_first_start(plan, replan):
    """LAUNCHER-1323 (R19): the first start of a model on a machine plans with our compute-buffer table; the auto-tune's own probe loads then record llama-server's real buffer sizes
    (planner/load_record), and the NEXT start plans from them. PC RX 9070 XT, 35B UD-IQ3_XXS (records 2026-11-28, chain30 day_b): compute buffer 1750 -> 676 MiB at 64k, 3150 -> 816 at
    128k, so the first start ran --n-cpu-moe 8 / 17 and the second 4 / 8 (decode 76.5 -> 93.3, 59.8 -> 80.4, n=1 each, forecast). The walk could not close it: its fit limit used the same table.
    Right after a tune that measured in THIS start, the plan is made once more the way the next start makes it (replan() -> a plan with the stored pick replayed on the measured buffers,
    the commit check included), and that plan starts the server when its command or environment differs (not counted: the port, the live --cache-ram value and the RAM-derived environment values, SETTLE_LIVE_ENV: they drift between two plans made seconds apart). Nothing new is guessed: it is the plan the second start already runs. Not done when
    the tune did not measure here (stored pick, --exact, skipped, too slow, aborted), when the replan is not the replay of the same stored result, or is refused/failed: then the first plan
    starts as before. A STRICTER re-plan (more expert layers on the CPU, smaller -ub, a smaller GPU expert cache, any step down the KV ladder f16 > q8_0/q8_0 > K q8_0 + V q4_0 > q4_0/q4_0) is taken only when the measured compute buffer is bigger than the planned one: a smaller GPU room alone
    is not a measurement of the buffers (the free figure moves right after the probe servers stop). Returns the plan to run."""
    info = getattr(plan, "autotune", None)
    if not isinstance(info, dict) or info.get("state") != "tuned" or not info.get("key") or plan.commit_refusal:
        return plan
    # the plan functions keep their last answers in module globals that run time reads (cache fallback retry, load record, CPU note): a re-plan that is not taken must leave plan 1's
    saved = (LAUNCHER_CACHE[0], EXPECT_CPU_WORK[0], LOAD_NONE_BY_RULE[0])
    def keep():
        LAUNCHER_CACHE[0], EXPECT_CPU_WORK[0], LOAD_NONE_BY_RULE[0] = saved
        pa = getattr(plan, "a", None)
        if pa is not None and getattr(pa, "project", None) and not getattr(pa, "dry_run", False) and getattr(plan, "slotdir", None):
            try:
                write_server_id(plan.slotdir, plan.model, plan.ctx, plan.cmd)        # the re-plan wrote server.id from its own command (--project): plan 1's again
            except Exception:
                pass
        return plan
    try:
        p2 = replan()
    except Exception as e:                       # never costs the launch: the first plan runs
        say(f"moe-cache: auto-tune: the re-plan from the measured buffers failed ({type(e).__name__}: {e}); the first plan runs", err=True)
        return keep()
    i2 = getattr(p2, "autotune", None)
    if (p2 is None or p2.commit_refusal or not isinstance(i2, dict) or i2.get("state") != "cached" or i2.get("key") != info.get("key")
            or getattr(p2, "engine", None) != plan.engine or getattr(p2, "model", None) != plan.model or getattr(p2, "ctx", None) != plan.ctx):
        return keep()
    def mib(pl):
        v = next((r.get("value") for r in (getattr(pl, "tuned", None) or {}).get("inputs", []) if r.get("setting") == "gpu_compute_mib"), None)
        return v if isinstance(v, (int, float)) else None
    def num(cmd, *names):
        v = arg_after(cmd, *names)
        return int(v) if isinstance(v, str) and v.isdigit() else None
    diff = [f"{n} {arg_after(plan.cmd, *f)} -> {arg_after(p2.cmd, *f)}" for n, f in SETTLE_FLAGS if arg_after(plan.cmd, *f) != arg_after(p2.cmd, *f)]
    same = _settle_view(p2.cmd, p2.env) == _settle_view(plan.cmd, plan.env)
    if same:
        return keep()
    if not diff:
        diff = ["other settings (cache size, -ot, environment other than the RAM readings)"]
    n1, n2, u1, u2 = num(plan.cmd, "--n-cpu-moe", "-ncmoe"), num(p2.cmd, "--n-cpu-moe", "-ncmoe"), num(plan.cmd, "-ub", "--ubatch-size"), num(p2.cmd, "-ub", "--ubatch-size")
    g1, g2 = num(plan.cmd, "--moe-cache-mib"), num(p2.cmd, "--moe-cache-mib")
    kvq = ((kv_fit_index(*kv_given(p2.cmd)) or 0)
           > (kv_fit_index(*kv_given(plan.cmd)) or 0))          # a step down the KV ladder (f16, q8/q8, K q8 / V q4, q4/q4): less memory, a quality cost
    stricter = (kvq or (n1 is not None and n2 is not None and n2 > n1) or (u1 is not None and u2 is not None and u2 < u1)
                or (g1 is not None and g2 is not None and g2 < g1))          # a smaller GPU expert cache and a KV switch to a quantized type count too (-ot moves are not looked at: slower, never an out-of-memory risk, but a quantized KV cache is a quality change, so it needs its measured reason)
    c1, c2 = mib(plan), mib(p2)
    if stricter and not (c1 is not None and c2 is not None and c2 > c1):
        return keep()
    say("moe-cache: auto-tune: first start: the tune's own loads measured this machine (llama-server's buffer sizes), so the server starts with the plan the next start would make: "
        + ", ".join(diff))
    line = settle_line(getattr(plan, "engine", None), n1, n2)
    if line:
        say(line)
    return p2


def plan_file_stage(a, plan):
    """The plan as a data file and a short summary: written on a real start (<cache>/plans/port-PORT.json) or where --plan-file says (also with --dry-run); printed on a
    real start. Describes the finished plan only: no decision and no command line changes."""
    import moe_cache_planfile as pf
    try:
        rec = pf.build(plan)
    except Exception as e:                       # never stops a launch
        say(f"moe-cache: plan file not written ({type(e).__name__}: {e})", err=True)
        return
    real = not (a.dry_run or a.plan_json)
    path = a.plan_file or (pf.default_path(CACHE_DIR, plan.port) if real else None)
    if path and real and not a.plan_file and port_busy(plan.port):
        path = None                                   # another server holds this port: its plan file stays (run_launch_plan refuses this start)
    if path and pf.write(path, rec) and not a.plan_json:
        say(f"moe-cache: plan file: {path}")
        if real and not a.plan_file:
            import atexit
            atexit.register(pf.remove, path, rec)     # a plan file describes a running server: gone when this launcher ends
    if not a.plan_json and (a.plan_file or not a.dry_run):
        for line in pf.summary(rec):
            say(line)


def approx_canary(plan):
    """QUALITY-970 startup canary for --approx: about 256 scored tokens (tools/approx_canary.txt: prose, code, French and German, numbers, SQL) through llama-perplexity with this
    launch's own placement flags, against the exact setting of the same model (no route skip, f16 KV cache). The tier is stepped down when the KL divergence or the top-token share
    is past its gate (bin/moe_cache_approx.py GATE_LEVELS). A result is stamped per model file, plugin library and tier, so the next start does not measure again. It guards, it never proves,
    and a canary that cannot run (no llama-perplexity, a failed run) leaves the tier as asked and says so. Returns the tier to run, or None when nothing was checked."""
    import tempfile
    import moe_cache_approx as ax
    a = plan.a
    info = a.approx_info
    if a.no_approx_canary or a.approx == "exact":
        info["canary"] = "off"
        return None
    if a.fast not in {"safe": (None, "kv"), "careful": ("1",), "aggressive": ("2",)}[a.approx]:
        info["canary"] = "skipped: your own --fast replaced the tier's expert mode, so the tier's gate does not describe this run"
        say("moe-cache: --approx: canary skipped (your own --fast replaced the tier's expert mode): nothing was checked")
        return None
    perp = shutil.which("llama-perplexity", path=os.path.dirname(os.path.abspath(plan.ls)) + os.pathsep + os.environ.get("PATH", "")) or shutil.which("llama-perplexity.exe", path=os.path.dirname(os.path.abspath(plan.ls)))
    if not perp or not os.path.isfile(ax.CANARY_TEXT):
        info["canary"] = "skipped: no llama-perplexity next to llama-server"
        say("moe-cache: --approx: canary skipped (llama-perplexity not found next to llama-server): the tier runs as asked, nothing was checked")
        return None
    stampdir = os.path.join(CACHE_DIR, "approx")
    lib = getattr(plan, "lib", None) or ""
    base_env = {k: v for k, v in plan.env if k not in ax.ROUTE_ENV}
    place = ax.model_args_from_cmd(plan.cmd)
    with tempfile.TemporaryDirectory(prefix="approx_canary_") as work:
        raw = ax.make_measure(perp, plan.model, ax.CANARY_TEXT, place, ax.tier_kv, ax.tier_env, base_env, work)

        def measure(tier):
            key = ax.canary_key(plan.model, lib, tier)
            rec = ax.stamp_read(stampdir, key)
            if rec and "kld" in rec:
                return rec["kld"], rec["top1"]
            say(f"moe-cache: --approx {tier}: startup canary (about 256 tokens against the exact setting; the first start of this model and kit only; "
                "a minute or two on a GPU; each llama-perplexity run is stopped after 1 h; --no-approx-canary skips it)")
            got = raw(tier)
            if got:
                ax.stamp_write(stampdir, key, {"kld": got[0], "top1": got[1], "tier": tier, "model": os.path.basename(plan.model), "time": int(time.time())})
            return got
        final, hist, note = ax.canary_decide(a.approx, measure)
    for t, kld, top1, ok in hist:
        say(f"moe-cache: --approx {t}: canary mean KL {kld:.4f}, same top token {top1:.1f} % -> " + ("within its gate" if ok else f"PAST its gate (limit {ax.GATE_LEVELS[ax.TIERS[t]['gate']][0]}): stepping down"))
    if note:
        say("moe-cache: --approx: " + note, err=final != a.approx)
    info["canary"] = ("passed" if final == a.approx and not note else note or f"stepped down to {final}")
    info["canary_history"] = [{"tier": t, "kld": k, "top1": p, "ok": ok} for t, k, p, ok in hist]
    return final if hist or note else None


MMPROJ_VRAM_HEADROOM = 0.5e9      # compute buffer of the vision encoder, on top of the projector's file size (estimate; llama.cpp's own memory margin does not count it either)


def find_mmproj(model):
    """The vision projector next to a model: mmproj*.gguf in the same folder, the one that shares the model's name when several; None when not exactly clear."""
    d = os.path.dirname(os.path.abspath(model))
    try:
        found = sorted(f for f in os.listdir(d) if f.lower().startswith("mmproj") and f.lower().endswith(".gguf"))
    except OSError:
        return None
    if len(found) == 1:
        return os.path.join(d, found[0])
    stem = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(model)).lower()
    close = [f for f in found if stem and stem.split("-")[0] in f.lower()]
    return os.path.join(d, close[0]) if len(close) == 1 else None


MMPROJ_FLAGS = ("--mmproj", "-mm")
MMPROJ_OPT_OUT = ("--no-mmproj", "--no-mmproj-auto", "--mmproj-url", "-mmu")      # llama.cpp (common/arg.cpp): no projector, or one fetched from a URL: the launcher adds none beside them


def normalize_mmproj(launcher_value, extra, finder, base_dir=None):
    """ONE place for every spelling of the projector (critics 7a70bb23, cc3ed9ea): -> (extra without any projector token, the projector file or None, error text or None).
    User tokens after `--` in all four spellings (`--mmproj X`, `--mmproj=X`, `-mm X`, `-mm=X`) are found with the shared flag parser; a dangling flag or an empty value is an
    error (also the launcher's own `--mmproj ""`). A value that starts with "-" is taken when that file exists. The LAST value wins (llama.cpp's rule), else the launcher's;
    "auto" (any case) is resolved by `finder()` (None = no single projector next to the model). `--no-mmproj`, `--no-mmproj-auto`, `--mmproj-url` / `-mmu` after `--` are the
    user's choice: the launcher adds no projector and says so (their tokens and values are never read as projector tokens). An earlier value that loses is named in one line
    (after every error check, with the file `auto` resolved to). A relative file is looked for in the current folder, then in `base_dir` (the model's folder); a file whose
    name starts with "-" is taken when it exists, with one line saying so. The caller appends exactly one `--mmproj FILE`."""
    def resolve(v):
        if os.path.isfile(v):
            return v, "the current folder"
        if base_dir and not os.path.isabs(v) and os.path.isfile(os.path.join(base_dir, v)):
            return os.path.join(base_dir, v), "the model's folder"
        return None
    dashed = set()
    if launcher_value is not None and not launcher_value:
        return list(extra), None, "--mmproj: no projector file given (pass a file, or auto, as --mmproj auto)"
    pos = flag_positions(list(extra))
    vals, spells, drop, opt_out, i = [], [], set(), None, 0
    while i < len(extra):
        x = extra[i]
        name = x.split("=", 1)[0]
        if i in pos and name in MMPROJ_OPT_OUT and opt_out is None:
            opt_out = name
        if i in pos and name in MMPROJ_FLAGS and (x == name or "=" in x):
            drop.add(i)
            if "=" in x:
                v = x.split("=", 1)[1]
                if v.startswith("-"):
                    dashed.add(v)
            elif i + 1 < len(extra) and (not extra[i + 1].startswith("-") or resolve(extra[i + 1])):
                v = extra[i + 1]; drop.add(i + 1); i += 1
                if v.startswith("-"):
                    dashed.add(v)
            else:
                v = ""
            if not v:
                nxt = extra[i + 1] if "=" not in x and i + 1 < len(extra) else ""
                why = f": '{nxt}' starts with - and is not a file here, so it is read as the next flag" if nxt.startswith("-") else ""
                return list(extra), None, f"{name} after --: no projector file given{why} (pass a file, or auto, as --mmproj auto)"
            vals.append(v)
            spells.append(x if "=" in x else f"{x} {v}")      # the user's own spelling, for the lines below
        elif i in pos and name in ("--mmproj-url", "-mmu") and x == name and i + 1 < len(extra):
            i += 1                                      # the URL is the flag's value, never a projector token
        i += 1
    rest = [x for n, x in enumerate(extra) if n not in drop]
    if opt_out:      # your choice: no projector from the launcher and none of your own --mmproj tokens beside it (the opt-out flag and the URL stay)
        if launcher_value:
            say(f"moe-cache: --mmproj {launcher_value} not added: {opt_out} after -- is your choice (no projector from the launcher)")
        for sp in spells:
            say(f"moe-cache: {sp} dropped: {opt_out} after -- is your choice")
        return rest, None, None
    chosen = vals[-1] if vals else launcher_value
    if not chosen:
        return rest, None, None
    where = None
    if chosen.lower() == "auto":
        f = finder()
        if not f or not os.path.isfile(f):
            return rest, None, "--mmproj auto: no single mmproj*.gguf next to the model; pass the file: --mmproj FILE"
    else:
        hit = resolve(chosen)
        if not hit:
            return rest, None, f"--mmproj {chosen}: file not found: {chosen}"
        f, where = hit
    if where and (chosen in dashed or where == "the model's folder"):
        say(f"moe-cache: --mmproj takes the file {f} ({'its name starts with - and it is a file in ' + where if chosen in dashed else 'found in ' + where})")
    for sp in spells[:-1] + ([f"--mmproj {launcher_value}"] if vals and launcher_value else []):      # only after every error check
        say(f"moe-cache: {sp} ignored: a later --mmproj wins ({f})")
    return rest, f, None


def vision_dense_start(a, extra, model, stock, size, avail):
    """Two jobs. (1) --mmproj (PROTOTYPE, MM6): find the projector (`--mmproj auto` or a file), pass it to llama-server, count its size in the RAM decision
    (added to the model's size) and report it for the VRAM plan. (2) Every launch (LAUNCHER-732): read the GGUF header and detect a dense model (no experts), which gets
    the dense route. Returns (mmproj file, its bytes, dense, stock, size)."""
    planner_path()
    mm, mmb = None, 0
    new_extra, mm_want, mm_err = normalize_mmproj(a.mmproj, extra, lambda: find_mmproj(model), os.path.dirname(os.path.abspath(model)))
    if mm_err:
        raise SystemExit(mm_err)
    extra[:] = new_extra + (["--mmproj", mm_want] if mm_want else [])       # every non-error path: exactly one --mmproj on the command, or none (opt-out); llama.cpp logs "specified multiple times" otherwise
    if mm_want:
        mm = mm_want
        mmb = os.path.getsize(mm)
        size = (size or 0) + mmb
        if not a.stock and not (a.fast or a.hybrid or a.always_plugin) and size and avail:
            stock = fits_ram_stable(model, size, avail, a.ram, cap=getattr(a, "mem_cap_now", None))
        say(f"moe-cache: --mmproj (PROTOTYPE): vision projector {os.path.basename(mm)} ({mmb / 1e9:.2f} GB) counted in the RAM floor and, with {MMPROJ_VRAM_HEADROOM / 1e9:.1f} GB "
            "for its compute buffer, taken off the GPU memory the planner may use; never run with a real vision model by the author")
    # LAUNCHER-732: every launch asks the header, a dense model gets the dense route. engine-review-2 (2026-11-23): the type is read once here (model_type), printed as one
    # plan line with its source, and kept on `a` for the later stages (inkling_loop_stage, dense_ffn_override)
    mt = model_type(model)
    a.model_type = mt
    if mt:
        say(mt["line"])
    dense = bool(mt and mt["dense"])
    side = mtp_sidecar_planned(a.mtp, model, extra, a.exact)
    if side:                                # MODELS-1364: a separate head file takes memory of its own; counted like the projector (weights + a compute buffer)
        mmb += side[2] + (MMPROJ_VRAM_HEADROOM if mm else 0)      # a compute buffer for each side file (the users of mm_bytes add one headroom)
        size = (size or 0) + side[2]
        if not a.stock and not (a.fast or a.hybrid or a.always_plugin) and size and avail:
            stock = fits_ram_stable(model, size, avail, a.ram, cap=getattr(a, "mem_cap_now", None))
        say(f"moe-cache: MTP head file {os.path.basename(side[0])} ({side[2] / 1e9:.2f} GB) counted in the RAM floor and, with {MMPROJ_VRAM_HEADROOM / 1e9:.1f} GB "
            "for compute (an estimate), taken off the GPU memory the planner may use; not measured")
    return mm, mmb, dense, stock, size


OWN_SERVER_PIDS = set()      # MULTIMODEL-003 (critic N5 12-23): the llama-servers this launcher started itself (run_child, the probe): never "another" server, on every path


def _win_structs():
    """The Windows structures win_llama_processes() reads (PROCESSENTRY32W, PROCESS_MEMORY_COUNTERS_EX, FILETIME), at module level so tests can check their
    sizes on any machine (critic 12-23: the Windows reader ran in no test): 568 and 80 bytes on 64-bit Windows, as the SDK headers give."""
    import ctypes
    U32, I32 = ctypes.c_uint32, ctypes.c_int32          # DWORD / LONG are 32-bit on Windows; fixed widths keep the layout the same wherever it is checked

    class PE32(ctypes.Structure):
        _fields_ = [("dwSize", U32), ("cntUsage", U32), ("th32ProcessID", U32), ("th32DefaultHeapID", ctypes.c_void_p),
                    ("th32ModuleID", U32), ("cntThreads", U32), ("th32ParentProcessID", U32), ("pcPriClassBase", I32),
                    ("dwFlags", U32), ("szExeFile", ctypes.c_uint16 * 260)]

        @property
        def exe(self):          # WCHAR[260] (UTF-16 code units), read up to the first 0
            units = list(self.szExeFile)
            n = units.index(0) if 0 in units else len(units)
            return bytes((ctypes.c_uint16 * n)(*units[:n])).decode("utf-16-le", errors="replace")

    class PMCX(ctypes.Structure):
        _fields_ = [("cb", U32), ("PageFaultCount", U32)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]

    class FT(ctypes.Structure):
        _fields_ = [("lo", U32), ("hi", U32)]
    return PE32, PMCX, FT


def win_process_table():
    """MULTIMODEL-003, Windows: {pid: (parent pid, exe name, creation time or None, private bytes or None)} of every process, from one Toolhelp snapshot; the creation
    time (FILETIME ticks) and private bytes (PROCESS_MEMORY_COUNTERS_EX.PrivateUsage) only for llama-server.exe and for the processes asked in `ctime_of` later.
    Query rights only (PROCESS_QUERY_LIMITED_INFORMATION): the processes are never touched. None when the API cannot be used."""
    try:
        import ctypes
        from ctypes import wintypes
        PE32, PMCX, FT = _win_structs()
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.OpenProcess.restype = wintypes.HANDLE
        snap = k32.CreateToolhelp32Snapshot(0x2, 0)          # TH32CS_SNAPPROCESS
        if not snap or snap == wintypes.HANDLE(-1).value:
            return None
        table, pe = {}, PE32()
        pe.dwSize = ctypes.sizeof(PE32)
        try:
            ok = k32.Process32FirstW(snap, ctypes.byref(pe))
            while ok:
                table[int(pe.th32ProcessID)] = (int(pe.th32ParentProcessID), pe.exe, None, None)
                ok = k32.Process32NextW(snap, ctypes.byref(pe))
        finally:
            k32.CloseHandle(snap)

        def facts(pid):
            h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION: read its counters and times, nothing else
            if not h:
                return None, None
            try:
                c, e, kt, ut = FT(), FT(), FT(), FT()
                ct = (c.hi << 32 | c.lo) if k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)) else None
                pm = PMCX(); pm.cb = ctypes.sizeof(PMCX)
                priv = int(pm.PrivateUsage) if psapi.GetProcessMemoryInfo(h, ctypes.byref(pm), pm.cb) else None
                return ct, priv
            finally:
                k32.CloseHandle(h)
        win_process_table.facts = facts
        for pid, (pp, name, _, _) in list(table.items()):
            if name.lower() == "llama-server.exe" or pid == os.getpid():
                table[pid] = (pp, name) + facts(pid)
        return table
    except Exception:
        return None


def win_parent_of(table):
    """parent_of(pid) for is_descendant over a Windows process table, safe against pid reuse (critic N7 12-23): Windows keeps a dead parent's pid in its
    children's records, and a later process may get that pid; a parent counts only when it was created before the child (creation times read as needed)."""
    facts = getattr(win_process_table, "facts", None)

    def ctime(pid):
        rec = table.get(pid)
        if rec is None:
            return None
        if rec[2] is None and facts:
            table[pid] = rec[:2] + facts(pid)
        return table[pid][2]

    def parent_of(pid):
        rec = table.get(pid)
        if rec is None:
            return None
        pp = rec[0]
        c, cp = ctime(pid), ctime(pp)
        if c is None or cp is None or cp > c:
            return None          # unknown or reused: not a parent link
        return pp
    return parent_of


def win_llama_processes():
    """MULTIMODEL-003, Windows: [(pid, private bytes, parent pid)] of every llama-server.exe (exact name), read with the process API (win_process_table), no
    subprocess, so it costs a few ms at every start. Private bytes leave out the mapped model file, which the system can drop (critic N6). None when the API
    cannot be used (then the caller asks PowerShell, then tasklist). Its own function so the recorded launch-plan tests can replace it."""
    t = win_process_table()
    if t is None:
        return None
    win_llama_processes.table = t
    return [(p, rec[3] or 0, rec[0]) for p, rec in t.items() if rec[1].lower() == "llama-server.exe"]


def share_ram_skip():
    """Pids the user (or the control page, for the server a restart will stop first: critic N4) asks the check to leave out: MOE_CACHE_SHARE_RAM_SKIP="pid,pid"."""
    return {int(x) for x in re.findall(r"\d+", os.environ.get("MOE_CACHE_SHARE_RAM_SKIP", ""))}


def linux_ppid(pid, proc="/proc"):
    """The parent pid of a Linux process from /proc/PID/stat (the field after the parenthesised name, which may itself hold spaces or ')'); None when gone."""
    try:
        st = open(os.path.join(proc, str(pid), "stat")).read()
        return int(st[st.rindex(")") + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def is_descendant(pid, root, parent_of, depth=64):
    """True when `root` is an ancestor of `pid` (parent_of(pid) -> parent pid or None), at most `depth` steps."""
    for _ in range(depth):
        pid = parent_of(pid)
        if not pid or pid <= 1:
            return False
        if pid == root:
            return True
    return False


def linux_private_rss(status_text):
    """Linux: bytes of a process's own resident memory from /proc/PID/status: RssAnon + RssShmem (critic N6: VmRSS also counts the mapped model file, page cache
    the kernel can drop). Falls back to VmRSS on a kernel without the split. None when neither is there."""
    kv = {}
    for line in status_text.splitlines():
        k, _, v = line.partition(":")
        m = re.match(r"\s*(\d+)\s*kB", v)
        if m:
            kv[k] = int(m.group(1)) * 1024
    if "RssAnon" in kv:
        return kv["RssAnon"] + kv.get("RssShmem", 0)
    return kv.get("VmRSS")


def linux_is_llama_server(pid, proc="/proc"):
    """Linux: True when the process is a llama-server: its name is exactly llama-server (comm), or its program file is (critic N6: a prefix match also took
    llama-server-anything)."""
    try:
        if open(os.path.join(proc, str(pid), "comm")).read().strip() == "llama-server":
            return True
    except OSError:
        return False
    try:
        return os.path.basename(os.readlink(os.path.join(proc, str(pid), "exe"))).removesuffix(" (deleted)") == "llama-server"
    except OSError:
        return False


def win_ps_llama_processes():
    """Windows fallback when the process API fails: [(pid, private bytes, parent pid, creation time ticks)] of every llama-server.exe and of this launcher itself
    (its creation time is what a child's is compared with), from PowerShell's Win32_Process (a second or so; critic N5: tasklist has no parent pid). None when
    PowerShell fails."""
    try:
        r = subprocess.run([win_tool("powershell"), "-NoProfile", "-NonInteractive", "-Command",
                            f"Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe' OR ProcessId={os.getpid()}\" | " + "ForEach-Object { \"$($_.ProcessId),$($_.PrivatePageCount),$($_.ParentProcessId),$($_.CreationDate.ToFileTimeUtc())\" }"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        if r.returncode != 0:
            return None
        return [tuple(int(x) for x in row.strip().split(",")) for row in r.stdout.splitlines() if re.fullmatch(r"\s*\d+,\d+,\d+,\d+\s*", row)]
    except Exception:
        return None


def other_llama_servers():
    """[(pid, bytes of the process's own RAM)] of the llama-server processes that are not this launcher's own (the servers it started, OWN_SERVER_PIDS, and its
    descendants: its own child on a re-plan or a retry is not "another" server) nor its parent, nor the pids in MOE_CACHE_SHARE_RAM_SKIP. The same answer on Linux
    (/proc: RssAnon + RssShmem) and Windows (the process API: private bytes; PowerShell, then tasklist, when that fails). Read only: nothing is sent to these
    processes (MULTIMODEL-003: never kill or touch them)."""
    out, me = [], os.getpid()
    mine = {me, os.getppid()} | OWN_SERVER_PIDS | share_ram_skip()
    if WINDOWS:
        procs = win_llama_processes()
        if procs is not None:
            parent_of = win_parent_of(getattr(win_llama_processes, "table", {}))
            return [(p, b) for p, b, pp in procs if p not in mine and not is_descendant(p, me, parent_of)]
        ps = win_ps_llama_processes()
        if ps is not None:
            mine_ct = next((ct for p, _, _, ct in ps if p == me), None)
            return [(p, b) for p, b, pp, ct in ps if p not in mine and not (pp == me and (mine_ct is None or ct >= mine_ct))]
        try:          # last resort: working set (counts mapped file pages), no parent pid; the launcher's own servers are left out by OWN_SERVER_PIDS
            r = subprocess.run([win_tool("tasklist"), "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
            for row in r.stdout.splitlines():
                f = [x.strip('"') for x in row.split('","')]
                if len(f) >= 5 and f[0].lower() == "llama-server.exe" and f[1].isdigit() and int(f[1]) not in mine:
                    out.append((int(f[1]), int(re.sub(r"[^0-9]", "", f[4]) or 0) * 1024))
        except Exception:
            pass
        return out
    try:
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) in mine:
                continue
            try:
                if not linux_is_llama_server(int(d)):
                    continue
                if is_descendant(int(d), me, linux_ppid):
                    continue          # this launcher's own server (a re-plan or a retry while it runs)
                b = linux_private_rss(open(f"/proc/{d}/status").read())
                if b is not None:
                    out.append((int(d), b))
            except OSError:
                pass
    except OSError:
        pass
    return out


DRM_VRAM_KEYS = ("drm-memory-vram", "drm-resident-vram0", "drm-total-vram0")       # amdgpu's own key first, then the common DRM keys (xe, i915, newer amdgpu)


def drm_vram_bytes(pid, proc="/proc"):
    """Linux: bytes of GPU memory (VRAM) a process holds, from its DRM fdinfo (one figure per DRM client, a client opened through several fds counted once);
    None when it holds none or the files cannot be read (another user's process). Read only. `proc` is an argument for tests."""
    seen, total = set(), None
    try:
        names = os.listdir(os.path.join(proc, str(pid), "fdinfo"))
    except OSError:
        return None
    for n in names:
        try:
            lines = open(os.path.join(proc, str(pid), "fdinfo", n)).read().splitlines()
        except OSError:
            continue
        kv = {}
        for line in lines:
            k, _, v = line.partition(":")
            kv[k.strip()] = v.strip()
        client = (kv.get("drm-pdev"), kv.get("drm-client-id"))
        if client[1] is None or client in seen:
            continue
        for key in DRM_VRAM_KEYS:
            m = re.fullmatch(r"(\d+)\s*(KiB|MiB|GiB)?", kv.get(key, ""))
            if m:
                seen.add(client)
                total = (total or 0) + int(m.group(1)) * {"KiB": 1024, "MiB": 2**20, "GiB": 2**30, None: 1}[m.group(2)]
                break
    return total


def nvidia_vram_by_pid():
    """{pid: bytes} of the CUDA processes nvidia-smi lists (compute apps); {} when there is no nvidia-smi or it fails. Read only."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        r = subprocess.run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except Exception:
        return {}
    out = {}
    for row in r.stdout.splitlines():
        f = [x.strip() for x in row.split(",")]
        if len(f) == 2 and f[0].isdigit() and f[1].isdigit():
            out[int(f[0])] = out.get(int(f[0]), 0) + int(f[1]) * 2**20
    return out


def win_vram_by_pid(text):
    """{pid: bytes} of dedicated GPU memory from the Windows 'GPU Process Memory' counters (win_gpu_process_text's 'path|value;...')."""
    out = {}
    for item in (text or "").replace("\n", ";").split(";"):
        path, _, val = item.rpartition("|")
        m = re.search(r"gpu process memory\(pid_(\d+)_", path.lower())
        if not m or not path.lower().endswith("dedicated usage"):
            continue
        try:
            out[int(m.group(1))] = out.get(int(m.group(1)), 0) + int(float(val))
        except ValueError:
            pass
    return out


def other_servers_vram(pids):
    """{pid: bytes of VRAM} for the given processes (Linux: DRM fdinfo, then nvidia-smi; Windows: the GPU Process Memory counters); a pid with no figure is left out."""
    if not pids:
        return {}
    if WINDOWS:
        by = win_vram_by_pid(win_gpu_process_text())
        return {p: by[p] for p in pids if p in by}
    out = {}
    for p in pids:
        v = drm_vram_bytes(p)
        if v:
            out[p] = v
    if len(out) < len(pids):
        nv = nvidia_vram_by_pid()
        out.update({p: nv[p] for p in pids if p not in out and nv.get(p)})
    return out


def mem_cap_off():
    """True when the user switched the memory cap off (--max-ram 0 / MOE_CACHE_MAX_RAM_GB=0), as mem_cap() reads it; False when it is on or only unknown."""
    v = getattr(_TL, "max_ram", None)
    if v is None:
        v = os.environ.get("MOE_CACHE_MAX_RAM_GB")
    try:
        return v is not None and float(leading_number(v)) == 0
    except ValueError:
        return False


def share_ram_plan(others, vram, cap, mine, ram_given, cap_off=True):
    """MULTIMODEL-003 (pure): (the --ram GB text to set or None, the start line, True when too little is left) for the other llama-servers found. `others` [(pid, RSS bytes)], `vram` {pid: bytes},
    `cap` the one memory cap for all servers (bytes, or None when the cap is off: --max-ram 0), `mine` what this server could use alone (bytes or None; free RAM, which
    already leaves out what the others hold), `ram_given` the user's --ram or None.
    With a cap: the RAM the others hold comes off the cap, and this server's share is the smaller of that and what it could use alone. With no cap there is nothing
    to share: free RAM already counts the others, so the budget is not cut (critic F3 12-23: it was taken off twice). A --ram of yours is kept."""
    held = sum(b for _, b in others)
    each = ", ".join(f"pid {p}: RAM {b / 1e9:.1f} GB, VRAM " + (f"{vram[p] / 1e9:.1f} GB" if p in vram else "not readable") for p, b in others)
    msg = f"moe-cache: other llama-server(s) running: {len(others)} ({each}); they hold {held / 1e9:.1f} GB of their own RAM (not counting mapped model files), left untouched"
    if ram_given:
        left = f" (the cap leaves {max(cap - held, 0) / 1e9:.1f} GB for this one)" if cap else ""
        return None, msg + f"; --ram {ram_given} GB as given{left}. --no-share-ram stops this check", False
    if not cap:
        room = f"free RAM ({mine / 1e9:.1f} GB) already leaves out what they hold" if mine else "free RAM could not be read"
        why = "the memory cap is off (--max-ram 0)" if cap_off else "the memory cap is not known (total RAM could not be read)"
        return None, msg + f"; {why}, so the budget is not cut: {room}. --no-share-ram stops this check", False
    mine = mine or cap
    share = max(min(mine, cap - held), 0)
    if share >= 2e9:
        if share >= mine:
            return None, msg + f"; this server's own RAM room ({mine / 1e9:.1f} GB) already fits under the {cap / 1e9:.1f} GB cap. --no-share-ram stops this check", False
        return f"{share / 1e9:.1f}", msg + f": this server's RAM budget is cut to {share / 1e9:.1f} GB of the {cap / 1e9:.1f} GB cap (--no-share-ram keeps the full budget; --ram GB sets it)", False
    return None, msg + f": only {share / 1e9:.1f} GB of the {cap / 1e9:.1f} GB cap is left, the budget is not cut below 2 GB; stop one of them, or --ram GB forces a size (--no-share-ram stops this check)", True


def share_ram_start(a, machine):
    """MULTIMODEL-003 (default on since 2026-12-23; --no-share-ram turns it off; was the MM7 --share-ram prototype): other llama-servers hold RAM the cap (28 GiB on a
    32 GiB PC) is meant to cover once; their use is taken off this server's share unless --ram was given. One line names each one with its RAM and VRAM; nothing
    is printed when none runs, unless --share-ram was asked for. The other processes are only read, never stopped or signalled."""
    others = machine.other_llama_servers()
    if not others:
        if getattr(a, "share_ram", False):
            say("moe-cache: --share-ram (PROTOTYPE): no other llama-server is running")
        return
    try:
        vram = machine.other_servers_vram([p for p, _ in others])
    except Exception:
        vram = {}
    ram, line, short = share_ram_plan(others, vram, machine.mem_cap(), machine.mem_for_server(None), a.ram, cap_off=mem_cap_off())
    if ram:
        a.ram = ram
    say(line, err=short)


def multi_gpu_start(a, extra, machine, ls, listing, vram_user, win):
    """--multi-gpu, first half (PROTOTYPE): read the cards and, when the planner will be asked for one card's number anyway, make that the card the launcher
    names (MG4: the planner took line 0 of nvidia-smi, the launcher's pick_gpu the card with most free memory). Returns the facts for multi_gpu_apply."""
    say("moe-cache: --multi-gpu is a PROTOTYPE: planned from the device list, not speed-tested on a machine with two discrete GPUs (docs/reference/platforms.md)")
    planner_path()
    import multigpu
    listing = listing if listing is not None else machine.list_devices(ls)
    cards = multigpu.list_cards(listing, machine.win_dedicated_vram() if win else None)
    mg = {"cards": cards, "listing": listing, "vram_user": vram_user, "ls": ls}
    left = multigpu.skipped_igpus(listing, cards)
    if cards:
        say("moe-cache: GPUs: " + "; ".join(f"{c['dev']} {c['name']} ({c['free_mib'] / 1024:.1f} GiB free)" for c in cards) + (f"; left out: {', '.join(left)}" if left else ""))
    if len(cards) >= 2 and not vram_user and not multigpu.user_split_flags(extra):
        c = cards[0]
        a.vram = f"{c['free_mib'] / 1024:.2f}"            # until the split is known, plan with the card the plugin's GPU work will use (the largest, listed first)
    elif len(cards) >= 2 and not vram_user:
        dev = arg_after(extra, "--device", "-dev")
        first = next((c for c in cards if dev and c["dev"] == dev.split(",")[0]), None)
        if first:
            a.vram = f"{first['free_mib'] / 1024:.2f}"     # the user named the card: plan with that one
    return mg


def multi_gpu_apply(mg, a, extra, model, ctx, kv_q8, ub, gcache, ncmoe, ncmoe_user, tuned, machine, win):
    """--multi-gpu, second half: replace the one-card answer with the split plan when 2+ cards are usable and nothing the user chose is in the way.
    Returns (ncmoe, extra)."""
    import multigpu
    cards = mg["cards"]
    why = None
    if len(cards) < 2:
        why = f"{len(cards)} usable GPU(s)"
    elif mg["vram_user"]:
        why = "--vram given (one pool of memory)"
    elif ncmoe_user is not None:
        why = "--n-cpu-moe given"
    elif multigpu.user_split_flags(extra):
        why = "--device / -ts / -sm / --main-gpu given after --"
    elif gcache != "off" or a.hybrid:
        why = "--gpu-cache / --hybrid manage one GPU"
    elif ncmoe == "0" or ncmoe == "999" and not tuned:
        why = "nothing to place"
    if why:
        if len(cards) >= 2 or a.multi_gpu:
            say(f"moe-cache: --multi-gpu: not applied ({why}): the one-card plan stands")
        return ncmoe, extra
    free = [c["free_mib"] * 2**20 for c in cards]
    kv = kv_plan_type(extra, kv_q8)          # your own -ctk / -ctv sized as given (q4_0, a K / V pair), as the one-card plan does
    # (Windows commit: commit_stage counts the whole server after the plan; the old fixed 4 GiB cap of the pool is gone, LAUNCHER-991)
    kw = {"reserve_gb": a.gpu_margin * 2**30 / 1e9} if a.gpu_margin is not None else {}
    kw["cut_block"] = block_cut_on(a)          # --exact / MOE_CACHE_GPU_CHUNKS=0: the first card keeps the full long-prompt block room, as the one-card plan does (LAUNCHER-1303/1236)
    # LAUNCHER-1635 (critic 94a80126 F1): more than one device can mean pipeline parallelism, where llama.cpp does not share: mtp_draft_shared=False, the full draft reserve
    kw.update(mtp=mtp_in_args(extra), mtp_draft_ub=draft_ub_of(extra, getattr(a, "draft_ls", None)) if mtp_in_args(extra) else None, mtp_draft_shared=False, draft_model=user_draft_spec(a, extra, model, getattr(a, "draft_ls", None)), mtp_head_loaded=getattr(a, "mtp_head_always", True))      # LAUNCHER-813
    # LAUNCHER-1480 (Codex d061ace4 B2): the split is sized for the micro-batch the command will run: your -ub after -- (layers_stage returns no -ub for it) or --ub,
    # capped as llama.cpp caps it; else the launcher's own -ub
    bp = batch_plan(a, extra, ctx)
    ub_n = bp["eff"] if bp["asked"] else (int(ub) if (ub or "").isdigit() else None)
    kw["drop_slow"] = not (getattr(a, "exact", False) or getattr(a, "no_mg_drop", False))      # MULTIGPU-1699 P1: leave out a card the bandwidth model says slows decode (spec-sheet bandwidth; unknown card = all cards)
    res = multigpu.launch_args([dict(c, free_mib=f / 2**20) for c, f in zip(cards, free)], model, ctx, kv_q8=kv, ub=ub_n, **kw)
    if res.get("kept") and len(res["kept"]) < len(cards):
        cards = res["kept"]                                  # the cards the plan uses: the fit check below and the one-card memory figure follow them
        a.vram = f"{cards[0]['free_mib'] / 1024:.2f}"
    a.mg_ub_over = bool((res.get("plan") or {}).get("ub_over"))      # the split's own estimate: that -ub does not fit even the largest card (used when llama-fit-params gives no projection)
    if "skip" in res:
        say(f"moe-cache: --multi-gpu: not applied ({res['skip']}): the one-card plan stands")
        return ncmoe, extra
    say("moe-cache: --multi-gpu (PROTOTYPE, estimate not measured): " + res["line"])
    import gguf_plan
    fp = gguf_plan.find_fit_params(mg.get("ls"))
    if fp:       # MG2 (PROTOTYPE): llama.cpp's own projection for the same flags, per card, next to our plan; it only reports, the plan stands
        ubn = int(res["plan"]["ub"]) if res.get("plan") else 1024
        chk = multigpu.fit_check(fp, model, ctx, ubn, res["args"], res["n_cpu_moe"], cards, kv_q8=kv)
        if chk:
            a.mg_ub_over = False         # llama.cpp's own projection per card judges the split (and says a card that is over): no second, one-card estimate (Codex 3a3f83f4 note 1)
            say("moe-cache: --multi-gpu: llama-fit-params projects " + "; ".join(f"{d} {need / 1024:.1f} of {free / 1024:.1f} GiB free" for d, need, free in chk["rows"]) +
                (f"; {', '.join(chk['over'])} would not leave 256 MiB for the plugin's block: use a smaller --ub or context" if chk["over"] else ""), err=bool(chk["over"]))
        else:
            say("moe-cache: --multi-gpu: llama-fit-params gave no figures for this plan; the plan stands")
    return str(res["n_cpu_moe"]), extra + res["args"]


def ram_flag_notes(ram_gb, avail, cgroup_limit=None, cap=None):
    """LAUNCHER-1382: warning lines for the user's own --ram (GB, 1e9 bytes), which was never checked against what the machine can give: above the process's cgroup memory
    limit (Linux), and above the RAM available at the start (bytes; None: unknown). cap: the launcher's memory cap in bytes; a --ram above it is clamped to it elsewhere,
    so the RAM check uses the smaller of the two and says so when even the cap is more than what is free. A warning only: nothing in the plan changes. Pure: no probes."""
    if not ram_gb:
        return []
    want = float(ram_gb) * 1e9
    out = []
    if cgroup_limit and want > cgroup_limit:
        out.append(f"moe-cache: warning: --ram {ram_gb} GB is above this process's cgroup memory limit of {cgroup_limit / 1e9:.1f} GB: past it the system slows the server "
                   "or stops it; give a smaller --ram or raise the limit (a warning only: the plan is not changed)")
    use = min(want, cap) if cap else want
    if avail and use > avail:
        what = f"--ram {ram_gb} GB is" if use == want else f"--ram {ram_gb} GB, and even the memory cap of {use / 1e9:.1f} GB it is cut to, is"
        out.append(f"moe-cache: warning: {what} more than the {avail / 1e9:.1f} GB of RAM available now: the machine can run out of memory, swap or stop programs; "
                   "close programs or give a smaller --ram (a warning only: the plan is not changed)")
    return out


def ram_flag_check(a, machine):
    """LAUNCHER-1382: say ram_flag_notes for a --ram the user typed. Call before the launcher fills a.ram itself (--leave-room, --share-ram)."""
    if not a.ram:
        return
    try:
        limit = None if machine.windows else machine.cgroup_limit()
        avail = machine.mem_free() if limit else machine.mem_available()          # with a cgroup limit mem_available() IS that limit, not the free RAM
        for line in ram_flag_notes(a.ram, avail, limit, machine.mem_cap()):
            say(line, err=True)
    except (OSError, ValueError, TypeError):
        pass          # an unreadable figure never stops a start


def launch_plan(a, extra, argv, machine=None, quiet=False):
    """Every launch decision in one place (XA-2): stock or plugin, GPU layers, micro-batch, KV type, cache and prompt-cache sizes, environment and the final
    llama-server command line, from the parsed options `a`, the arguments for llama-server after `--` (`extra`, changed in place), the launcher's own
    arguments `argv` and the facts of the machine (`machine`, a Machine; tests pass a fake). Returns a LaunchPlan; the lines the launcher said while
    deciding are in plan.notes, errors (warnings) flagged. quiet=True: nothing is printed (the control page, bench-report, --plan-json read the plan).
    server() runs the plan; --dry-run prints it."""
    machine = machine or Machine()
    notes = []
    recorders = _TL.__dict__.setdefault("notes", [])
    recorders.append(notes)
    old_quiet, old_max_ram = getattr(_TL, "quiet", 0), getattr(_TL, "max_ram", None)
    _TL.quiet = old_quiet + (1 if quiet else 0)
    old_umask = None
    lock = _UMASK_LOCK if quiet and not WINDOWS else None
    if lock:
        lock.acquire()
        old_umask = os.umask(0o077)       # the plan builder sets 0077 for the files a launch writes; a caller that only describes a launch keeps its own
    try:
        plan = _floor_plan(a, extra, argv, machine, notes, _TL.quiet)
    finally:
        recorders.remove(notes)
        _TL.quiet, _TL.max_ram = old_quiet, old_max_ram
        if lock:
            os.umask(old_umask)
            lock.release()
    plan.notes = notes
    return plan


def loop_final_ok(cmd, model, allow_ub=None):
    """INKLING-1250 (critic d608376c B1): the measured case judged on the FINAL llama-server command (after the commit check and every later stage): -ub LOOP_DEFAULT_UB,
    no --no-op-offload, no GPU-cache placement (999), and no loop-layer expert on the CPU by --n-cpu-moe N (layers 0..N-1) or by an -ot ...=CPU pattern. The final -c picks the tier: up to 64k (or none) no loop layer on the CPU; above it, up to 128k, exactly the CPU layers of loop_wide_layout; above 128k never."""
    lm = loop_meta(model)
    if not lm or not cmd:
        return False
    ls_, le_ = lm[2], lm[3]
    ctx = arg_after(cmd, "-c", "--ctx-size")
    wide = loop_wide_ctx(ctx)
    if (str(ctx or "").isdigit() and int(ctx) > LOOP_SWITCH_WIDE_CTX) or (wide and lm[0] not in LOOP_WIDE_ARCHS):
        return False
    loop_cpu, all_cpu = set(), set()
    # INKLING-1250 graded step (12-11): allow_ub is set only by _loop_switch_plan's ub 256 step (a.loop_ub_step) and only counts in the wide tier; a -ub 256 of yours, the 64k tier
    # and any later stage that moves -ub stay outside the measured case (tests/inkling_loop_test.py)
    want_ub = str(allow_ub) if (allow_ub and wide) else str(LOOP_DEFAULT_UB)
    if str(arg_after(cmd, "-ub", "--ubatch-size")) != want_ub or "--no-op-offload" in cmd or "-nopo" in cmd:
        return False
    nc = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
    if nc is not None and (not str(nc).isdigit() or int(nc) > ls_):
        return False                              # 999 (GPU cache) or layers 0..N-1 reaching into the loop range
    for i, x in enumerate(cmd):
        if x in ("-ot", "--override-tensor") and i + 1 < len(cmd):
            for part in str(cmd[i + 1]).split(","):
                if not part.endswith("=CPU"):
                    continue
                m = re.match(r"^blk\\\.\(([0-9|]+)\)\\\.", part)
                if not m:
                    return False                  # an -ot the check cannot read: not the measured case
                got = {int(n) for n in m.group(1).split("|")}
                all_cpu |= got
                loop_cpu.update(n for n in got if ls_ <= n < le_)
    if wide:
        return all_cpu | set(range(int(nc or 0))) == set(loop_wide_layout(lm[1], ls_, le_))
    return not loop_cpu


def _loop_case_ok(a, cmd, model):
    """The loop stage's facts and the final command together are a measured case: up to 64k no loop layer on the CPU; above it the measured layout (two loop layers), with its headroom check passed."""
    wide = loop_wide_ctx(arg_after(cmd, "-c", "--ctx-size"))
    layers = a.loop_cpu_loop == 2 and getattr(a, "loop_wide_ok", False) if wide else a.loop_cpu_loop == 0
    return bool(a.loop_switched and a.loop_opo is True and layers and loop_final_ok(cmd, model, getattr(a, "loop_ub_step", None) if wide else None))


LOOP_UB_STEP = 256       # INKLING-1250 graded step (owner 12-11 "Fix all, tag tomorrow"): the stock 128k layout at -ub 256 when -ub 512 has no room for op-offload's copies.
                         # Compute buffer by the planner (gguf_plan.loop_compact_mib): on Windows + AMD Vulkan the PC fit of the recorded compact-bias loads (critic m-4,
                         # 12-11): 649 MiB at 128k -ub 512, 324 at 256 (+15 % in both), so the step frees ~324 MiB; elsewhere the older sizing (1270 / 635, errs high).
                         # A fit, not a recorded load at -ub 256. NOT measured at 64k-128k before v0.3.10 (PC spec n1212b).
                         # MOE_CACHE_LOOP_UB_STEP=0 turns it off (the old rule: the plugin).


def loop_compact_fit_why(gpu, windows=None):
    """INKLING-1250 critic m-4 (12-11), scope narrowed after the critic of 991a5da8 (N-A, R19): (use the PC fit, why or None) for the compact-bias compute buffer
    (gguf_plan.loop_compact_fit_mib). The fit comes from loads recorded on one RX 9070 XT (16 GB) under Windows' AMD Vulkan driver, so it is on by default only for that
    class of card: Windows, a Vulkan device whose name says AMD / Radeon, and 15.5 to 16.5 GiB of total VRAM. Anywhere else the older sizing stays (errs high: 2.2-4.7x the PC's
    records) and the reason is said. MOE_CACHE_LOOP_COMPACT_FIT=0 turns the fit off, =1 uses it on any GPU. why is None only when the default applies as measured.
    Model scope (critic a1662324 N3): the only caller is the looped-model branch of tune_launch (a GGUF with loop.start / loop.end: today Inkling 2); the fit's records are Inkling 2 Mini only,
    two quants, so for another looped model it is an extrapolation (the 15 % margin and the printed line say so)."""
    want = os.environ.get("MOE_CACHE_LOOP_COMPACT_FIT", "").strip().lower()
    if want in ("0", "false", "no", "off"):
        return False, "the older formula (MOE_CACHE_LOOP_COMPACT_FIT=0; errs high, 2.2-4.7x the loads recorded on our PC)"
    if want in ("1", "true", "yes", "on"):
        return True, "our PC's fit of its recorded loads (MOE_CACHE_LOOP_COMPACT_FIT=1: used outside the GPU class it was measured on, Windows + AMD Vulkan with 15.5-16.5 GiB of VRAM)"
    windows = WINDOWS if windows is None else windows
    if not gpu and windows:             # Windows but no device answered: the older sizing, and the line says so (R22)
        return False, ("the older formula (errs high, 2.2-4.7x the loads recorded on our PC): no GPU listing, so it is not known whether this is the card our PC's fit was measured on "
                       "(one RX 9070 XT, 16 GB, Windows, AMD Vulkan). MOE_CACHE_LOOP_COMPACT_FIT=1 uses the fit anyway (not measured here)")
    problems = []
    if not windows:                     # Linux: tune_launch has no device list (gpu is None there), and the answer does not depend on one
        problems.append("not Windows")
    if gpu:
        total_gib = (gpu[3] / 1024) if len(gpu) > 3 and isinstance(gpu[3], (int, float)) else None
        if not str(gpu[0]).startswith("Vulkan"):
            problems.append("not a Vulkan device")
        if not re.search(r"AMD|Radeon", str(gpu[1])):
            problems.append("not an AMD GPU")
        if total_gib is None or not 15.5 <= total_gib <= 16.5:
            problems.append("GPU memory " + (f"{total_gib:.1f} GiB" if total_gib is not None else "not known") + " is outside 15.5-16.5 GiB")
    if problems:
        return False, ("the older formula (errs high, 2.2-4.7x the loads recorded on our PC): our PC's fit was measured on one RX 9070 XT (16 GB, Windows, AMD Vulkan) only and this is "
                       + "; ".join(problems) + ". MOE_CACHE_LOOP_COMPACT_FIT=1 uses the fit here anyway (not measured here)")
    return True, None


def loop_ub_step_on():
    """The graded -ub 256 step of the 128k looped-model switch: on unless MOE_CACHE_LOOP_UB_STEP=0/false/no/off."""
    return os.environ.get("MOE_CACHE_LOOP_UB_STEP", "").strip().lower() not in ("0", "false", "no", "off")


def _loop_case_why(t, cmd, model):
    """INKLING-1250 (12-11): why the check pass did not keep the switch, in words (the plan line names the failing check: never silent). (why, room) where room is True when
    only the GPU room failed in the 128k tier (the headroom bar, or more CPU layers than the measured layout): the case the -ub 256 step may fix."""
    wide = loop_wide_ctx(arg_after(cmd, "-c", "--ctx-size"))
    if not getattr(t, "loop_switched", False):
        # LAUNCHER-1303 (R22, misleading message): with --always-plugin / --fast / --hybrid the engine was asked for, loop_keeps_stock is never reached and the line said "outside its scope"
        asked = [f for f, on in (("--always-plugin", getattr(t, "always_plugin", False)), ((f"--approx {t.fast_from_approx}" if getattr(t, "fast_from_approx", None) else "--fast"), getattr(t, "fast", None)), ("--hybrid", getattr(t, "hybrid", False))) if on]
        return "the switch's conditions do not hold: " + (getattr(t, "loop_switch_why", None) or (
            f"you asked for the plugin ({' / '.join(asked)}), so plain llama-server was not considered; on this model the plugin was slower at short context: our test PC (RX 9070 XT 16 GB, Windows), "
            "Inkling 2 Mini UD-IQ4_XS, 16k, 6-turn replay, A B B A, n=2 each (forecast): prompt 384 tok/s on the plugin against 769 on plain llama-server (-ub 512, the launcher's own pick), "
            "decode 44.7 against 47.1; without that flag the launcher runs plain llama-server" if asked else "outside its scope (see loop_keeps_stock)")), False
    if wide and getattr(t, "loop_wide_n_fail", None):
        return t.loop_wide_n_fail, bool(getattr(t, "loop_wide_room_fail", False))
    if wide and getattr(t, "loop_wide_sums", None) and not getattr(t, "loop_wide_ok", False):
        return "the headroom check failed: " + t.loop_wide_sums, bool(getattr(t, "loop_wide_room_fail", False))
    if getattr(t, "loop_opo", None) is not True:
        return "op-offload is off in this plan (" + (getattr(t, "loop_opo_why", None) or "no reason recorded") + ")", False
    if (t.loop_cpu_loop != 2) if wide else (t.loop_cpu_loop != 0):
        return f"{t.loop_cpu_loop} loop layer(s) on the CPU, not the measured {2 if wide else 0}", False
    ub = arg_after(cmd, "-ub", "--ubatch-size")
    if ub is not None and str(ub) not in (str(LOOP_DEFAULT_UB), str(getattr(t, "loop_ub_step", None))):          # LAUNCHER-1303 (R22): a -ub other than the measured one (typed, or after --; the launcher itself only picks 512 or its step) moves the engine: say so
        return f"your -ub {ub} is not the measured -ub {LOOP_DEFAULT_UB} (a typed -ub keeps the plugin: the plain llama-server case was measured at -ub {LOOP_DEFAULT_UB} only)", False
    return (f"the final command left the measured case (-ub {ub}, op-offload {'off' if '--no-op-offload' in cmd else 'on'}, or the CPU layers changed by a later stage such "
            "as the commit check)"), False


def _loop_check_pass(a0, x0, argv, machine, notes, outer_quiet, mdl, step=None):
    """One quiet plan with the switch armed (and the -ub step when given); returns (ok, why, room_fail). Says nothing."""
    import copy
    t, tx = copy.deepcopy(a0), list(x0)
    t.loop_armed, t.loop_switched, t.loop_opo, t.loop_cpu_loop = True, False, None, None
    t.loop_ub_step = step
    t.autotune_probe = False                      # critic c6755b25 N1: the check pass must not measure
    _TL.quiet = outer_quiet + 1
    n0 = len(notes)
    try:
        tplan = _launch_plan(t, tx, argv, machine)
        cmd = getattr(tplan, "cmd", None) or []
        ok = _loop_case_ok(t, cmd, mdl)
        why, room = ("", False) if ok else _loop_case_why(t, cmd, mdl)
    except Exception as e:
        ok, why, room = False, f"the check plan failed ({type(e).__name__}: {e})", False      # the real plan below shows the error with the old engine choice
    finally:
        _TL.quiet = outer_quiet
        del notes[n0:]                            # the check pass says nothing; its verdict is said with the real plan
    return ok, why, room


def _loop_switch_plan(a, extra, argv, machine, notes, outer_quiet):
    """INKLING-1250 (critics of c6bcca23, 438f6399, c6755b25, 12-05): the engine switch of loop_keeps_stock is used only when the stock plan has what the PC measured: op-offload
    on, no loop-layer experts on the CPU and -ub LOOP_DEFAULT_UB, at a context up to LOOP_SWITCH_MAX_CTX. A looped model is first planned quietly with the switch armed and no
    auto-tune measurement (a plan, not a start); then the real plan is made from the same inputs, printed live: with the switch armed when the check held (and the switch line
    after it), else with the old engine choice (a.loop_no_switch). Every other model, and a model picked by the launcher (no MODEL given): one plan, as before.
    12-11 (INKLING-1250 128k cliff): when only the GPU room failed in the 128k tier, the same layout is checked once more at -ub LOOP_UB_STEP (the graded step); a failed check is
    printed with its reason (the plugin line), never silent."""
    import copy
    planner_path()                                # loop_meta reads the header through planner/gguf_plan (critic c6755b25: without this the check was skipped on a real launch)
    mdl = str(getattr(a, "model", "") or "")
    a.loop_armed = False
    if not (mdl and os.path.isfile(mdl) and loop_meta(mdl)) or getattr(a, "loop_no_switch", False):
        return _launch_plan(a, extra, argv, machine)
    if floor_skip_why(a, extra) is None:
        # LAUNCHER-1646 (owner 12-22: "Why should it run plain llama.cpp when we should be the one improving upon it?"): with the never-slower floor on, a looped
        # model is not handed to plain llama-server; the plugin runs and the floor holds its placement to llama.cpp's own (PC Inkling 2 Mini 64k, one run each, forecast: stock with
        # 9 CPU expert layers 242-261 prompt / 36.5-38.7 decode tok/s, with all 24 on the CPU 84.7-85.4 / 17.9-18.4: the placement is the speed). --no-floor gives the old switch.
        a.loop_no_switch = True
        a.loop_check_why = "the never-slower floor runs the plugin at plain llama.cpp's own placement instead (--no-floor gives the old switch)"
        return _launch_plan(a, extra, argv, machine)
    try:
        fit_budget_for(a)                                 # critic-opus-25 S1: made before the copies, so every pass spends from the same one
        a0, x0 = copy.deepcopy(a), list(extra)
    except Exception:
        return _launch_plan(a, extra, argv, machine)      # cannot plan twice from the same inputs: the old engine choice (not armed)
    ok, why, room = _loop_check_pass(a0, x0, argv, machine, notes, outer_quiet, mdl)
    step, why512 = None, why
    mine_ub = str(getattr(a0, "ub", "auto")) != "auto" or any(x in ("-ub", "--ubatch-size") or x.startswith("--ubatch-size=") for x in x0)
    if not ok and room and loop_ub_step_on() and not mine_ub:
        ok, why, _r = _loop_check_pass(a0, x0, argv, machine, notes, outer_quiet, mdl, step=LOOP_UB_STEP)
        step = LOOP_UB_STEP if ok else None
        if not ok:
            why = f"at -ub {LOOP_DEFAULT_UB}: {why512}; the -ub {LOOP_UB_STEP} step did not pass either: {why}"
    elif not ok and room and not mine_ub:
        why += f" (the -ub {LOOP_UB_STEP} step is off: MOE_CACHE_LOOP_UB_STEP)"
    a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
    extra[:] = x0
    n0 = len(notes)
    if ok:
        a.loop_armed = True
        a.loop_ub_step = step
        plan = _launch_plan(a, extra, argv, machine)
        ub = arg_after(getattr(plan, "cmd", None) or [], "-ub", "--ubatch-size")
        if _loop_case_ok(a, getattr(plan, "cmd", None) or [], mdl):
            if loop_wide_ctx(arg_after(plan.cmd, "-c", "--ctx-size")):
                if step:
                    say(f"moe-cache: looped model: plain llama-server runs it instead of the plugin's expert executor, with -ub {ub}, op-offload on and two loop layers on the CPU: "
                        f"a step down from the measured -ub {LOOP_DEFAULT_UB}, which had no room here ({why512}); -ub {ub} "
                        f"{'was measured at 128k on our test PC in two runs (not paired, a forecast, figures later in this line)' if str(arg_after(plan.cmd, '-c', '--ctx-size')) == '131072' else 'was measured only at 128k (two runs, a forecast), not at context ' + str(arg_after(plan.cmd, '-c', '--ctx-size'))}; op-offload then also moves batches from {ub} tokens up); the -ub {LOOP_DEFAULT_UB} layout was faster on our test PC (RX 9070 XT 16 GB, Inkling 2 Mini "
                        "UD-IQ4_XS at 128k, one run, thinking off, against two v0.3.9.2 runs: prompt about 3.8x, decode +40 %, a forecast); the -ub 256 step itself on that PC with 13.2 GiB of GPU room: "
                        "prompt about 2x, decode +24 % against v0.3.9.2 (two runs each, not paired, a forecast), with about 165 MiB spilled into shared GPU memory; 128k context quality not measured; MOE_CACHE_LOOP_UB_STEP=0 keeps the old "
                        "rule (the plugin); --always-plugin keeps the plugin")
                    return plan
                say(f"moe-cache: looped model: plain llama-server runs it instead of the plugin's expert executor, because with -ub {ub} and op-offload (two loop layers on the CPU) "
                    "it was faster on our test PC (RX 9070 XT 16 GB, Inkling 2 Mini UD-IQ4_XS at 128k, one run, thinking off, against two v0.3.9.2 runs: prompt about 3.8x, decode +40 %, a forecast; that run had more GPU room, and this default was checked by a plan on that PC only; "
                    "other contexts between 64k and 128k use the same rule and were not run; 128k context quality not measured); op-offload's copies have "
                    "no room reserved in this plan (see the op-offload line); --always-plugin keeps the plugin")
                return plan
            say(f"moe-cache: looped model: plain llama-server runs it instead of the plugin's expert executor, because its compact-bias default (here -ub {ub}, op-offload on, "
                "no loop layer on the CPU) exists only there (on our test PC, RX 9070 XT 16 GB, Inkling 2 Mini UD-IQ4_XS at 64k: prompt about 2.5x, decode about +1 % against v0.3.9.2, A B B A, two runs each, thinking off; "
                "--always-plugin keeps the plugin)")
            return plan
        why = f"the real plan left the measured case after the check pass (-ub {ub}): " + _loop_case_why(a, getattr(plan, "cmd", None) or [], mdl)[0]
        del notes[n0:]                            # the real plan left the measured case after all: plan again with the old choice
        a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
        extra[:] = x0
    a.loop_no_switch = True
    a.loop_check_why = why
    plan = _launch_plan(a, extra, argv, machine)
    if getattr(plan, "engine", None) == "plugin" and why:
        if getattr(a, "exec_guard", False):
            who = "the plugin runs it (its CPU executor is off for this model, ENGINE-1652)"
        elif getattr(a, "exec_scaled_aside", False):     # ENGINE-1652 L2: never say the executor runs the layers it leaves to llama.cpp
            who = "the plugin runs it (its CPU executor leaves the expert layers with per-expert scales to llama.cpp's own CPU kernels, ENGINE-1652)"
        elif not exec_user_on():                          # W3: your MOE_CACHE_EXEC turned the executor off
            who = "the plugin runs it (its CPU executor is off: your MOE_CACHE_EXEC)"
        else:
            who = "the plugin's expert executor runs it"
        say(f"moe-cache: looped model: {who}, not plain llama-server (the old rule), because the stock plan is outside the measured case: {why}")
    return plan


FLOOR_DEFAULT_ON = True        # LAUNCHER-1646: the floor runs on every default plan; tests of the rules beneath it (long-prompt, looped models, auto-tune) set it False to test those rules alone


FLOOR_UB_WINS = (
    # critic d76e9601 B4 (main 12-23): empty until a real run of ours against the stock twin's placement backs an entry (rule 7); the floor pins -ub to the twin's.
    # The two forecasts that stood here (lp_shape35: PC 12-19 Q4_K_M -ub 4096 vs our -ub 2048, neither arm at the twin's placement; lp_kv: items 361/613, an older KV form,
    # two dates and builds) are a staged laptop screen (LAUNCHER-1646 notes). Entry form: (flag on the planned options, record with its raw link, extra layers covered).
)
FLOOR_UB_WINS_PARKED = (
    # LAUNCHER-1646: the only plans whose -ub may sit above the stock twin's: a measured win, with its record (owner 2026-12-23: "whatever we build always has to be faster than llama.cpp").
    # (flag on the planned options, record, extra layers covered): the record's -ub 4096 arm carried more CPU expert layers than its -ub 2048 arm and still won, so up to that many
    # more layers than the stock twin are part of the measured win (the mean of the record's repeats, rounded down); beyond it the layers come first and the -ub falls back to the twin's.
    ("lp_shape35", "Qwen3.6-35B-A3B on a Windows Vulkan GPU at 64k-128k, -ub 4096 with the f16 KV cache: PC RX 9070 XT 2026-12-19, a typed --ub 4096 (the launcher placed the layers for it) "
                   "against our -ub 2048 default, A B B A n=2 per arm, whole conversation -7.6 % (64k) / -8.3 % (128k), decode -1.3 / -1.9 %, forecast; the 4096 arm kept 6 and 1 more CPU layers than the 2048 arm in its repeats (LAUNCHER-1477 notes)", 3),
    ("lp_kv", "long-prompt mode, a model bigger than RAM (Qwen3.8-Flash-Next): PC 2026-11-21 items 361 (64k, prompt +50.7 %, decode +5.3 %) and 613 (128k, +17.6 % / +5.9 %), one A B B A each, "
              "forecast; our default with 3 more CPU expert layers than stock's plan (46 vs 43) decoded 20.87 vs 11.45 and read prompts at 359.8 vs 43.4 tok/s (PC 64k 6-turn, ours 12-10 v0.3.10, stock 11-25 b12651, kept outside this repository)", 3),
)


def _floor_num(cmd, *flags):
    v = arg_after(cmd or [], *flags)
    return int(v) if v is not None and re.fullmatch(r"[0-9]+", str(v)) else None


def floor_facts(plan):
    """LAUNCHER-1646: the three numbers the floor compares, read from a finished plan's command: (--n-cpu-moe, -ub, KV type). -ub absent = llama.cpp's own 512; KV absent = f16."""
    cmd = list(getattr(plan, "cmd", None) or [])
    n = _floor_num(cmd, "--n-cpu-moe", "-ncmoe")
    ot = [cmd[i + 1] for i, x in enumerate(cmd[:-1]) if x in ("-ot", "--override-tensor")]
    if ot:
        # an -ot placement (looped models: the layers by use count, inkling_loop_stage): the expert layers it sends to the CPU, plus any --n-cpu-moe on top
        lay, readable = set(), True
        for o in ot:
            for part in str(o).split(","):
                m = re.match(r"^blk\\?\.\(?([0-9|]+)\)?\\?\.ffn_.*exps.*=CPU$", part)
                if not m:
                    readable = False            # an -ot of another shape: no layer count to compare (said in the floor line)
                    break
                lay.update(int(x) for x in m.group(1).split("|"))
        n = len(lay) + (n or 0) if readable else None
    ub = _floor_num(cmd, "-ub", "--ubatch-size") or 512
    k = arg_after(cmd, "-ctk", "--cache-type-k") or "f16"
    v = arg_after(cmd, "-ctv", "--cache-type-v") or "f16"
    return n, ub, (k, v)


def floor_skip_why(a, extra):
    """None when the floor applies; else (why, say_it). The floor holds our own default plan to plain llama.cpp's own plan; it does not judge the comparison arm itself (--stock),
    --exact (unchanged by design), a plan made for the floor's own twin, or a GPU-less run (no placement to compare)."""
    if not FLOOR_DEFAULT_ON or getattr(a, "stock", False) or getattr(a, "floor_twin", False) or getattr(a, "exact", False):
        return "", False
    if getattr(a, "no_floor", False):
        return "off (--no-floor): the plan is not checked against plain llama.cpp's own plan", True
    if getattr(a, "cpu_only", False) or str(getattr(a, "vram", "") or "") in ("0", "0.0"):
        return "", False
    if getattr(a, "hybrid", False) or str(getattr(a, "gpu_cache", "") or "").strip().lower() not in ("", "off"):
        return "not checked: you asked for " + ("--hybrid" if getattr(a, "hybrid", False) else f"--gpu-cache {a.gpu_cache}") + ", a mode with its own expert placement (a GPU bank or cache, not layers)", True
    if getattr(a, "multi_gpu", False):
        return "not checked: --multi-gpu (prototype) splits the model across cards, which plain llama.cpp's one-card plan does not", True
    return None


FLOOR_KV_BITS = {"f32": 32, "f16": 16, "bf16": 16, "q8_0": 8, "q5_1": 5, "q5_0": 5, "q4_1": 4, "q4_0": 4, "iq4_nl": 4}     # bits per value, to tell a smaller KV type from a bigger one


def _floor_kv_why(a, ours_kv, stock_kv, extra):
    """Why our KV type may be smaller than the stock twin's (None = it may not). "same" for the same types or a type at least as big as the twin's on both K and V
    (critic d76e9601 N3: ours f16 against a twin on q8_0 is bigger, not smaller, and used to be reported as "smaller")."""
    if ours_kv == stock_kv:
        return "same"
    if all(FLOOR_KV_BITS.get(o, 16) >= FLOOR_KV_BITS.get(t, 16) for o, t in zip(ours_kv, stock_kv)):
        return "same"
    if getattr(a, "dense_kv", False):          # the dense ladder sets a.fast = "kv" itself: not your --fast
        if getattr(a, "dense_kv_spills", False):
            # owner decision D2 (2026-12-03) / LAUNCHER-982: q8_0 even when the model still spills, for the smaller spill (more of the model on the GPU; PC 27B at 64k with f16 spilling:
            # 18.9 tok/s against 35 at 24k). PREFILL-1640 L2 (prompt 0.47x, noisy, outside laptop) questions it: left to that row, not overruled by the floor
            return "more of the model stays on the GPU that way (the smaller spill, owner decision D2)"
        return "the context only fits the GPU that way"
    if kv_user_set(extra) or getattr(a, "fast", None) or getattr(a, "approx_kv", False) or getattr(a, "kv_4bit", False):
        return "you asked for it"
    if getattr(a, "kv_nofit", None):
        return "the context only fits the GPU that way"
    return None


def _floor_twin(a0, x0, argv, machine, mtp=False):
    """The stock twin: the same machine, model, context and options planned the way --stock plans them (bench-report's stock arm), quietly, its lines kept apart.
    mtp: our plan drafts with the model's MTP head, so the twin does too (plain llama.cpp runs MTP with --spec-type draft-mtp): the floor compares placement like with like,
    and whether MTP pays for its GPU memory is the MTP fit stage's own forecast (LAUNCHER-1641), not the floor's."""
    import copy
    a_s, x_s = copy.deepcopy(a0), list(x0)
    a_s.stock, a_s.floor_twin = True, True
    a_s.fast, a_s.hybrid, a_s.always_plugin, a_s.autotune_probe = None, False, False, False
    if mtp:
        a_s.mtp = True
    saved = _TL.__dict__.get("notes")
    _TL.notes = [[]]
    _TL.quiet = getattr(_TL, "quiet", 0) + 1
    try:
        return _loop_switch_plan(a_s, x_s, argv, machine, _TL.notes[0], _TL.quiet)
    finally:
        _TL.quiet -= 1
        _TL.notes = saved if saved is not None else []


def _floor_compare(a, extra, ours, twin):
    """-> dict: the floor's verdict on `ours` against the stock twin: ok, the three numbers both ways, the pin a re-plan needs, and the line to print."""
    n_o, ub_o, kv_o = floor_facts(ours)
    n_s, ub_s, kv_s = floor_facts(twin)
    user_n = getattr(a, "n_cpu_moe", None) is not None or any(x in ("-ot", "--override-tensor", "--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe") for x in extra)
    user_ub = (str(getattr(a, "ub", "auto")) != "auto" or any(x in ("-ub", "--ubatch-size") for x in extra)
               or bool(getattr(a, "fast", None)) or bool(getattr(a, "approx", None)) or bool(getattr(a, "long_prompt", False)))     # a mode you asked for (--fast, --approx, --long-prompt) sets its own -ub
    bad, pin, why = [], {}, []
    pa = getattr(ours, "a", None) or a          # the planned options carry the measured-win flags (lp_shape35, lp_kv), the copy made before planning does not
    win_e = next((e for e in FLOOR_UB_WINS if getattr(pa, e[0], False) and ub_o == 4096), None)
    win = win_e[1] if win_e else None
    if n_o == 999 and n_s != 999:
        why.append("a GPU expert cache plan (its experts are not placed by layer)")
    elif not user_n and n_o is not None and n_s is not None and n_s < n_o <= n_s + (win_e[2] if win_e else 0) and ub_o > ub_s:
        why.append(f"{n_o} CPU layers where llama.cpp keeps {n_s}: the cost of -ub {ub_o}, inside its measured win")
    elif not user_n and n_o is not None and n_s is not None and n_o > n_s:
        bad.append(f"{n_o} expert layers on the CPU where llama.cpp keeps {n_s}")
        pin["ncmoe"] = n_s
    elif user_n:
        why.append("layers yours")
    if not user_ub and ub_o > ub_s and not win:
        bad.append(f"-ub {ub_o} where llama.cpp runs {ub_s} (no measured win for it)")
        pin["ub_max"] = ub_s
    elif win and ub_o > ub_s:
        why.append(f"-ub {ub_o} by a measured win ({win})")
    kv_why = _floor_kv_why(pa, kv_o, kv_s, extra)
    if kv_why is None:
        bad.append(f"KV {kv_o[0]}/{kv_o[1]} smaller than llama.cpp's {kv_s[0]}/{kv_s[1]} without a reason")

    elif kv_why != "same":
        why.append(f"KV {kv_o[0]} ({kv_why})")
    return {"ok": not bad, "ours": (n_o, ub_o, kv_o), "stock": (n_s, ub_s, kv_s), "bad": bad, "pin": pin, "notes": why}


def floor_line(v, adopted=None, engine=None, block_off=False):
    n_o, ub_o, kv_o = v["ours"]
    n_s, ub_s, kv_s = v["stock"]
    lay = (f"layers {n_o} vs {n_s} on the CPU" if n_o is not None and n_s is not None else "layers: none to compare (a dense model, or a placement that is not by expert layer)")
    # critic d76e9601 B1/N6: the check is placement, -ub and KV, not speed; with the long-prompt block off the plugin reads long prompts' CPU-layer experts on the CPU
    head = ("floor: llama.cpp's own placement, long-prompt GPU block off" if block_off else "floor: placement, -ub and KV at least llama.cpp's own plan") if v["ok"] else "floor: NOT MET: placement below llama.cpp's own plan"
    off = (["the room left after llama.cpp's GPU layers is under the plugin's 128 MiB block headroom, so the long-prompt GPU block is off "
            "(prompt work of the CPU-held layers runs on the CPU; not measured against plain llama.cpp)"] if block_off else [])
    tail = ([f"took llama.cpp's own {adopted}" + (" (the plugin keeps running)" if engine == "plugin" else "")] if adopted else []) + off + v["notes"] + v["bad"]
    return f"moe-cache: {head} ({lay}, ub {ub_o} vs {ub_s}, kv {kv_o[0]} vs {kv_s[0]})" + ("; " + "; ".join(tail) if tail else "") + "; --no-floor turns the check off (built, not measured)"


def _floor_plan(a, extra, argv, machine, notes, outer_quiet):
    """LAUNCHER-1646 (owner 2026-12-23), the never-slower floor: our default plan is held to plain llama.cpp's own plan for the same machine, model and context (the stock twin,
    planned as --stock plans it): never more expert layers on the CPU, never a bigger -ub without a measured win (FLOOR_UB_WINS), never a smaller KV type without a reason. When our
    plan is below it, the plan is made again with the twin's numbers as caps (a.floor_pin): the engine stays ours (the plugin keeps running, its long-prompt block gets what room is
    left, or none when that is under the plugin's block headroom: critic d76e9601 B1). Where that re-plan still cannot hold llama.cpp's placement on a model that nearly fits
    the GPU, the old nearly-fits rule runs it on plain llama-server, with a line saying why (critic d76e9601 B2, main 12-23; row LAUNCHER-1655 for a plugin plan there).
    The first plan, the twin and the re-plan are made quietly; the plan that is kept prints its lines, then the floor line."""
    import copy
    skip = floor_skip_why(a, extra)
    if skip is not None:
        plan = _loop_switch_plan(a, extra, argv, machine, notes, outer_quiet)
        plan.floor = {"applied": False, "why": skip[0]}
        if skip[1]:
            say(f"moe-cache: floor: {skip[0]}")
        return plan
    try:
        fit_budget_for(a)                     # one probe budget for every pass (FitBudget is shared by deepcopy): the twin and the re-plan spend from it, never a fresh one
        a0, x0 = copy.deepcopy(a), list(extra)
    except Exception as e:
        say(f"moe-cache: floor: not checked: the options could not be copied for the twin plan ({type(e).__name__}: {e})", err=True)
        return _loop_switch_plan(a, extra, argv, machine, notes, outer_quiet)
    a.floor_active = a0.floor_active = True        # the nearly-fits rule leaves the plugin running only under a floor that checks the plan (critic d76e9601 B2)

    def old_nearly_plan(why, counts=None):
        """critic d76e9601 B2 (main's decision 12-23): where the floor cannot hold llama.cpp's placement and the model nearly fits the GPU, the plan is made again with
        a.floor_old_nearly and printed live. LAUNCHER-1675 (n1224engpick, 12-24): that plan is the plugin's own (it was 2x faster there than plain llama-server); it used to be
        plain llama-server."""
        a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
        extra[:] = x0
        a.floor_old_nearly = True
        a.floor_counts = counts              # LAUNCHER-1675: (plain llama.cpp's, our first plan's) CPU expert layers, from the twin and the first plan; None when not known
        say(f"moe-cache: floor: {why}; the model nearly fits the GPU, so the nearly-fits rule picks the engine (its line says which: the plugin's own plan "
            "up to the CPU-layer ratio measured as a win, LAUNCHER-1675, else plain llama-server); a plugin plan that meets the floor here is row LAUNCHER-1655", err=True)
        return _loop_switch_plan(a, extra, argv, machine, notes, outer_quiet)
    mine = []
    saved = _TL.__dict__.get("notes")
    _TL.notes = [mine]
    _TL.quiet = getattr(_TL, "quiet", 0) + 1
    try:
        plan = _loop_switch_plan(a, extra, argv, machine, mine, _TL.quiet)
    except BaseException:
        _TL.quiet -= 1; _TL.notes = saved
        for t, e in mine:
            say(t, err=e)
        raise
    _TL.quiet -= 1; _TL.notes = saved
    waived = getattr(a, "floor_waived_nearly", None)          # the first plan gave up the nearly-fits switch (the re-plans below start from a0 again)
    try:
        twin = _floor_twin(a0, x0, argv, machine, mtp=bool(getattr(plan, "mtp_added", False)))
        v = _floor_compare(a0, x0, plan, twin)
        if getattr(plan, "mtp_added", False):
            v["notes"].append("MTP drafting on in both plans")
    except SystemExit as e:
        twin, v = None, None
        twin_why = f"the stock twin was refused ({e.code})"
    except Exception as e:
        twin, v = None, None
        twin_why = f"the stock twin could not be planned ({type(e).__name__}: {e})"
    if v is None:
        if waived:
            plan = old_nearly_plan(f"not checked: {twin_why}")
            plan.floor = {"applied": False, "why": twin_why, "old_nearly": True}
            return plan
        for t, e in mine:
            say(t, err=e)
        plan.floor = {"applied": False, "why": twin_why}
        say(f"moe-cache: floor: not checked: {twin_why}", err=True)
        return plan
    adopted = None
    if not v["ok"] and v["pin"]:
        pin = dict(v["pin"])
        if "ncmoe" in pin and "ub_max" not in pin and v["ours"][1] > v["stock"][1]:
            # the layers come first (owner's floor rule 1): a -ub above the twin's by a measured win stays only if it still holds the twin's GPU layers; else the twin's -ub (a quiet try)
            a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
            extra[:] = x0
            a.floor_pin = dict(pin)
            try_notes = []
            _TL.notes = [try_notes]
            _TL.quiet = getattr(_TL, "quiet", 0) + 1
            try:
                trial = _loop_switch_plan(a, extra, argv, machine, try_notes, _TL.quiet)
            finally:
                _TL.quiet -= 1; _TL.notes = saved
            tn = floor_facts(trial)[0]
            if tn is not None and v["stock"][0] is not None and tn > v["stock"][0]:
                pin["ub_max"] = v["stock"][1]
                pin["ub_why"] = f"-ub {v['ours'][1]} (a measured win) cannot hold llama.cpp's GPU layers here ({tn} vs {v['stock'][0]} on the CPU): the layers come first"
        a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
        extra[:] = x0
        a.floor_pin = {k: pin[k] for k in ("ncmoe", "ub_max") if k in pin}
        re_notes = []
        _TL.notes = [re_notes]
        _TL.quiet = getattr(_TL, "quiet", 0) + 1
        try:
            plan = _loop_switch_plan(a, extra, argv, machine, re_notes, _TL.quiet)   # quiet: printed below unless the old nearly-fits rule takes over
        except BaseException:
            _TL.quiet -= 1; _TL.notes = saved
            for t, e in re_notes:
                say(t, err=e)
            raise
        _TL.quiet -= 1; _TL.notes = saved
        v2 = _floor_compare(a0, x0, plan, twin)
        if not v2["ok"] and "ncmoe" in pin and waived and (v2["ours"][0] is None or v2["ours"][0] > pin["ncmoe"]):
            plan = old_nearly_plan(f"the plugin plan cannot hold llama.cpp's placement ({v2['ours'][0]} vs {pin['ncmoe']} expert layers on the CPU)",
                                   counts=(v["stock"][0], v["ours"][0]))
            v3 = _floor_compare(a0, x0, plan, twin)
            v3["notes"].append(f"the plugin's best plan kept {v2['ours'][0]} expert layers on the CPU")
            v3["first"] = v["ours"]
            plan.floor = {"applied": True, "ok": v3["ok"], "ours": list(v3["ours"]), "stock": list(v3["stock"]), "bad": v3["bad"], "pin": pin, "adopted": "plain llama-server",
                          "first": list(v["ours"]), "twin_cmd": list(getattr(twin, "cmd", None) or []), "block_off": False, "old_nearly": True}
            say(floor_line(v3, "plan on plain llama-server (the nearly-fits rule)", getattr(plan, "engine", None)), err=not v3["ok"])
            return plan
        for t, e in re_notes:
            say(t, err=e)
        # only what the re-plan reached is said to be taken (a pin the planner could not hold is named as such, never claimed)
        got_n = "ncmoe" in pin and v2["ours"][0] is not None and v2["ours"][0] <= pin["ncmoe"]
        got_ub = "ub_max" in pin and v2["ours"][1] is not None and v2["ours"][1] <= pin["ub_max"]
        adopted = ", ".join(x for x in ((f"placement (--n-cpu-moe {pin['ncmoe']})" if got_n else ""), (f"-ub {pin['ub_max']}" if got_ub else "")) if x) or None
        if "ncmoe" in pin and not got_n:
            v2["notes"].append(f"llama.cpp's placement (--n-cpu-moe {pin['ncmoe']}) could not be taken: " + (
                "this plugin build cannot cap its long-prompt block, so the block keeps the GPU room those layers need (a current plugin build meets the floor here)"
                if getattr(a, "plan_lib_nocap", False) else f"the plan still needs {v2['ours'][0]} expert layers on the CPU"))
        if pin.get("ub_why"):
            v2["notes"].append(pin["ub_why"])
        v2["first"] = v["ours"]
        v2["pin"] = pin
        v = v2
    else:
        for t, e in mine:
            say(t, err=e)
    block_off = bool(getattr(a, "floor_block_off", False)) and getattr(plan, "engine", None) == "plugin"
    plan.floor = {"applied": True, "ok": v["ok"], "ours": list(v["ours"]), "stock": list(v["stock"]), "bad": v["bad"], "pin": v.get("pin"), "adopted": adopted,
                  "first": list(v["first"]) if v.get("first") else None, "twin_cmd": list(getattr(twin, "cmd", None) or []), "block_off": block_off}
    say(floor_line(v, adopted, getattr(plan, "engine", None), block_off), err=not v["ok"])
    return plan


_PLAN_MODULE = []
_PLAN_LOCK = threading.Lock()      # ENGINE-029 (critic BR-16): the control page and the launcher can ask at once; plan.py is loaded once


def planner_answer(model, ctx, ram_gib=None, vram_gib=None):
    """ENGINE-029: planner/plan.py's answer (the dict `plan.py --json` prints), computed in this process. The launcher used to start a second Python for it (about
    0.06 s of every launch, and a second decision path nobody could step into); plan.py stays runnable as a script for people who call it directly.
    Raises planner.plan.PlanError (a message for the user) or the GGUF reader's ValueError / OSError for a model it cannot read."""
    with _PLAN_LOCK:
        if not _PLAN_MODULE:
            import importlib.util
            spec = importlib.util.spec_from_file_location("moe_cache_plan", os.path.join(HERE, "planner", "plan.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _PLAN_MODULE.append(mod)
    return _PLAN_MODULE[0].plan_info(model, ctx=ctx, ram_gib=ram_gib, vram_gib=vram_gib)


def plan_placement(a, model, ctx, ncmoe, machine):
    """ENGINE-029, stage "model facts": planner/plan.py's answer, which the control page shows (layers, experts, cache size, free VRAM). Since the planner map
    fix 1 (LAUNCHER-1177) it no longer decides --n-cpu-moe: the one placement function is gguf_plan.tune (layers_stage takes its answer, always; the old
    "plan.py said 0, keep it" shortcut let a formula with fixed sizes put every expert on the GPU and spill 2.2 GiB on the PC 35B at 32k, LAUNCHER-1152).
    ncmoe: --n-cpu-moe as the user gave it (None: the tuner decides; "999" stands in until it does). Returns (n_cpu_moe as text, the planner's answer as a dict or None, why it failed or None)."""
    planner_info, planner_error = None, None       # planner/plan.py's answer (the control page shows its numbers) or why it failed
    if ncmoe is None:
        ram_gib = float(f"{(avail_reserve_gib(a, machine, model=model) or (machine.mem_for_server(a.ram) / 2**30,))[0]:.3f}") if (a.ram or machine.mem_cap()) else None      # the planner plans with the capped memory too
        vram_gib = float(a.vram) if a.vram else None
        try:
            planner_info = machine.planner_answer(model, ctx, ram_gib, vram_gib)
            ncmoe = "999"           # all experts on the CPU until the tuner (gguf_plan.tune) places them
        except Exception as e:
            # say why (the Claw's planner failed on /proc/meminfo and this line blamed the gguf package, which was not the cause)
            why = str(e) if type(e).__name__ == "PlanError" else f"{type(e).__name__}: {e}"
            planner_info, planner_error = None, why
            if "does not look like a MoE" in why:       # LAUNCHER-732: a dense model has no experts to place; the old line blamed the planner and talked about experts
                say("moe-cache: this model has no expert tensors (dense): the cache has nothing to manage (llama.cpp places the layers, see below)"); ncmoe = "999"
            else:
                say(f"moe-cache: planner failed ({why}); keeping all experts on the CPU"); ncmoe = "999"
    return ncmoe, planner_info, planner_error


def plan_vram_bytes(a, machine):
    """The free GPU bytes the plan starts from: --vram / the figure gpu_stage read (GiB text), else the machine's own reading. A figure read from the server's device list is used in its
    exact MiB while --vram still holds its rounded text (LAUNCHER-1323 L-D: the 6 GB stock-row cutoff and the layer count are not decided on a 2-decimal GiB figure)."""
    if not a.vram:
        return machine.free_vram_bytes()
    vmib = getattr(a, "vram_mib", None)
    if vmib and a.vram == f"{vmib / 1024:.2f}":
        return vmib * 2**20
    return float(a.vram) * 2**30


ROOM_RESERVE_SINGLE_GB = 0.25      # MOE_CACHE_ROOM_RESERVE=single: the tuner's reserve on the room figure (see gpu_room_inputs)


def gpu_room_inputs(a, machine, gpu, mm_bytes, say_desk=None, say_leave=None):
    """The GPU memory the placement plans with, the one place it is worked out (follow-ups 4, 5, 9, 11): the free figure (--vram, the exact figure of the server's device list, the Windows AMD / Intel room, or the machine's
    own reading; the projector's share off), the reserve to keep free next to everything the tuner places (the user's --gpu-margin, else what the desktop and other programs
    hold, else --leave-room's 2 GB, else the tuner's own 0.5 GB), and where the figure came from. On the room figure the tuner's default 0.5 GB stays on top of the room's own
    growth reserve (ROOM_RESERVE_MIB): dropping it (follow-up 4) is HELD for the owner (decision (b)); a --gpu-margin is the user's number and stays as given, --leave-room
    keeps its 2 GB in all (the room's own reserve counts toward them). say_desk / say_leave: called with the line about the desk reserve / --leave-room's reserve (None: not said).
    Returns {"free": bytes or None, "kw": the tune() arguments reserve_gb / free_source, "desk_kw": GB the desktop forced or None, "use_room": bool}."""
    planner_path()
    from gguf_plan import plan_free_bytes
    fresh = plan_vram_bytes(a, machine)
    mmb = (mm_bytes + MMPROJ_VRAM_HEADROOM) if mm_bytes else 0        # MM6: the projector's weights and its compute buffer sit in VRAM too
    mmb += int(getattr(a, "ngram_moe_bytes", 0) or 0)          # DEFAULTS-1703: a --ngram of yours on a MoE model: its output buffers, all slots
    kw = {"reserve_gb": a.gpu_margin * 2**30 / 1e9} if a.gpu_margin is not None else {}     # default: the tuner's own 0.5 GB
    desk_kw = None
    room = getattr(a, "room_gib", None)          # LAUNCHER-1133: Windows AMD / Intel, the room the card really gives (never set for the user's own --vram)
    free, use_room = plan_free_bytes(fresh, room if a.vram else None, mmb)          # LAUNCHER-1182 (c): the shared free-memory calculation
    if use_room:
        # planner map fix 1, "real room on every path": the MoE plan used the Vulkan budget (PC, desktop on the card: 15.4 GiB "free", 13.1-13.5 GiB kept); without the plugin's
        # block on the stock path that alone put every expert of the 35B on the card at 32k (the 2.2 GiB spill of LAUNCHER-1152). The room already leaves the other programs
        # their memory and a growth reserve, so the desk reserve is not added on top of it; the tuner's default 0.5 GB still is (follow-up 4 is held, owner decision (b)).
        from gguf_plan import ROOM_RESERVE_MIB
        room_reserve_gb = ROOM_RESERVE_MIB * 2**20 / 1e9
        if a.gpu_margin is None:
            # follow-up 4 (the tuner's 0.5 GB on top of the room's own 300 MiB) is HELD: dropping it moves every Windows AMD / Intel plan one layer onto the GPU and leaves the
            # auto-tune walk no room (owner decision (b), LAUNCHER-1182). Without --leave-room the tuner's own 0.5 GB stays, as in 404dfd5.
            if a.leave_room:
                kw["reserve_gb"] = max(LEAVE_ROOM_VRAM_GB - room_reserve_gb, 0.0)
                desk_kw = kw["reserve_gb"]
                if say_leave:
                    say_leave(f"moe-cache: --leave-room: {LEAVE_ROOM_VRAM_GB:.0f} GB of GPU memory kept free for the desktop (the room's own {ROOM_RESERVE_MIB} MiB reserve counts toward them)")
            elif os.environ.get("MOE_CACHE_ROOM_RESERVE", "").strip().lower() == "single" and getattr(a, "room_fresh", False):
                # placement-1 (LAUNCHER-1236, opt-in, default OFF): the room figure already holds the other programs and a 300 MiB growth reserve; the tuner's own 0.5 GB on top is a
                # SECOND growth reserve (n1214l1323 PC plan: room 13.85 GiB, peak use 13795 of ~16300 MiB at 3 CPU layers). One reserve = the room's 300 MiB + 0.25 GB here.
                # Not measured: the PC pair is staged as spec placement1_ncm, item 030, in the maintainers' private notes; the default stays the owner's (decision (b) above).
                kw["reserve_gb"] = ROOM_RESERVE_SINGLE_GB
                desk_kw = kw["reserve_gb"]
                if say_desk:
                    say_desk(f"moe-cache: MOE_CACHE_ROOM_RESERVE=single: the plan keeps {ROOM_RESERVE_SINGLE_GB:.2f} GB free on top of the room's own {ROOM_RESERVE_MIB} MiB growth reserve "
                             f"(default {0.5:.2f} GB; source: your setting, forecast: about one more expert layer on the GPU; watch for GPU memory spilling into shared memory)")
            elif os.environ.get("MOE_CACHE_ROOM_RESERVE", "").strip().lower() == "single" and say_desk:
                say_desk("moe-cache: MOE_CACHE_ROOM_RESERVE=single is not used: the GPU room is a ceiling learned from an earlier start (it holds no fresh growth reserve), so the usual 0.5 GB stays")
    if a.gpu_margin is None and not use_room:
        # the margin grows with the VRAM other programs (desktop, browser) already hold: their use grows while the server runs
        from gguf_plan import desk_reserve_gb
        tf = (gpu[3] * 2**20, gpu[2] * 2**20) if (a.vram and gpu and gpu[3] > 0 and abs(float(a.vram) * 1024 - gpu[2]) < 2) else (None if a.vram else machine.gpu_total_free_bytes())      # --vram given by the user: no way to know what others hold
        if tf and getattr(a, "room_used_gib", None) is not None and a.vram and gpu and tf[0]:
            tf = (tf[0], max(tf[0] - a.room_used_gib * 2**30, 0.0))       # LAUNCHER-1133: "used" = the other programs' dedicated use from the counters, not total minus the driver's budget figure
        if tf:
            res, used = desk_reserve_gb(*tf)
            if res > 0.5:
                desk_kw = kw["reserve_gb"] = res
                if say_desk:
                    say_desk(f"moe-cache: other programs hold {used:.1f} GiB of the GPU memory: keeping {res:.1f} GB free for them and the long-prompt block "
                             f"(--gpu-margin GiB to change)")
        if a.leave_room and kw.get("reserve_gb", 0) < LEAVE_ROOM_VRAM_GB:
            desk_kw = kw["reserve_gb"] = LEAVE_ROOM_VRAM_GB
            if say_leave:
                say_leave(f"moe-cache: --leave-room: {LEAVE_ROOM_VRAM_GB:.0f} GB of GPU memory kept free for the desktop")
    kw["free_source"] = ("user" if getattr(a, "vram_user", a.vram) else "llama-server" if a.vram else
                         (machine.free_vram_source() if hasattr(machine, "free_vram_source") else None))
    if use_room:
        kw["free_source"] = "room"
    kw["reread"] = False      # LAUNCHER-1585: tune() must not look at this host's nvidia-smi when the launcher's own reading gave no figure
    return {"free": free, "kw": kw, "desk_kw": desk_kw, "use_room": use_room}


def plan_fit_params(ls):
    """LAUNCHER-1236: the llama-fit-params path the plan rule measures with, or None when the rule is off (then tune() uses the table, as before)."""
    planner_path()
    from gguf_plan import plan_rule_active, find_fit_params
    fp = find_fit_params(ls)
    return fp if plan_rule_active(fp) else None


def tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes):
    """ENGINE-029, stage "tuner": micro-batch, GPU expert cache and the number of static expert layers, from the one shared tuner (planner/gguf_plan.py: tune),
    with the VRAM other programs hold (desk reserve), --gpu-margin and --leave-room counted (gpu_room_inputs). Returns (tuned dict or None, the reserve in GB when the desktop
    forced one or None, the micro-batch the user asked for or None)."""
    a.draft_ls = ls          # Q2 (critic 24d15b7c): set first, so every later stage (--multi-gpu, the re-plans) reads the draft micro-batch with the same server
    tuned = None
    desk_kw = None
    a.walk_floor = None
    a.mtp_layout = None           # DEFAULTS-1478: set by mtp_layout_alt for this plan only
    a.ub_over_line = None          # Codex aa551d2b note 3: the over-full warning of THIS tune; said once, for the final plan (over_full_line), not for a provisional one
    # LAUNCHER-1480 (Codex d061ace4 B1): the plan sizes, and looks up records at, the micro-batch llama.cpp will RUN: your -ub capped by your -b / LLAMA_ARG_BATCH and
    # the context size (a `-- -ub 4096 -b 2048` launch was sized at 4096 while its own load was recorded at 2048, so a warm start never used it)
    bp = batch_plan(a, extra, ctx)
    ub_asked = str(bp["eff"]) if bp["asked"] else (a.ub if a.ub != "auto" else arg_after(extra, "-ub", "--ubatch-size"))
    a.batch_plan = bp
    a.loop_ub_over = str(ub_asked or "").isdigit() and int(ub_asked) > LOOP_COMPACT_MAX_UB      # your -ub above the measured compact range: see loop_default_on
    # DeepSeek 3a8fce84 (pre-existing): your own -ctk / -ctv after -- are sized as given (q4_0, a K q8_0 / V q4_0 pair), as the dense path does (kv_plan_type); kv_q8 alone is
    # False whenever you set them, so a q4_0 KV cache was planned as f16. Without -ctk / -ctv this is kv_q8 itself (the kv-fit comparison passes True / False).
    kv_plan = kv_plan_type(extra, kv_q8)
    kv_user = kv_user_set(extra)
    if a.ub == "auto" or gcache == "auto" or (ub_asked or "").isdigit():
        try:
            planner_path()
            from gguf_plan import tune
            inp = gpu_room_inputs(a, machine, gpu, mm_bytes, say_desk=None if getattr(a, "lp_retune", False) else say, say_leave=say)
            free, kw, desk_kw, use_room = inp["free"], inp["kw"], inp["desk_kw"], inp["use_room"]
            if (ub_asked or "").isdigit():
                kw["ub"] = int(ub_asked)
            from gguf_plan import plan_rule_active, find_fit_params
            fp = find_fit_params(ls)
            if plan_rule_active(fp):          # MOE_CACHE_PLAN_RULE=1 (default off): reserve measured by llama-fit-params or from the formula, monotone in -ub
                from gguf_plan import plan_table, plan_table_lines
                kw["fit_params"] = fp
                say("moe-cache: plan rule: compute-buffer reserve " + ("measured with " + kw["fit_params"] if kw["fit_params"] else "from the formula (no llama-fit-params found)"))
                if a.dry_run and free:
                    for line in plan_table_lines(plan_table(model, ctx, free=free, kv_q8=kv_plan, reserve_gb=kw.get("reserve_gb", 0.5), fit_params=kw["fit_params"]), ctx):
                        say(line)
            if getattr(a, "long_prompt", False) and not (ub_asked or "").isdigit() and getattr(a, "lp_kv", False):
                kw["long_prompt"] = True
            kw["plugin"] = getattr(a, "plan_plugin", True)          # the long-prompt GPU block only when the plugin runs (LAUNCHER-1177)
            from gguf_plan import model_shape, SCALABLE_SHAPES
            kw["stock_row_ok"] = not kw["plugin"] and not a.exact and not getattr(a, "prompt_offload", False) and fa_on_in(extra)          # the prompt-offload prototype is not the measured stock path
            if model_shape(model) in SCALABLE_SHAPES:          # LAUNCHER-1382: only these ask llama-server for its build; LAUNCHER-1323: the stock path too (its one measured point)
                kw["llama_build"] = ls_build_cached(ls)
            kw["keep_ub"] = bool(getattr(a, "cuda_listing", False))        # CUDA llama-server: a stock cache keeps -ub 2048 (CACHE-1187); other backends keep the old 1024 rule
            kw["mtp"] = mtp_in_args(extra)
            kw["mtp_head_loaded"] = a.mtp_head_always = mtp_head_loaded_lazy(ls, machine)          # critic 6404c994: the weights estimate drops the MTP head only on a build that really skips it
            kw["mtp_draft_ub"] = draft_ub_of(extra, ls) if kw["mtp"] else None          # LAUNCHER-813: the draft's compute buffer follows its micro-batch
            kw["mtp_draft_shared"] = bool(kw["mtp"]) and draft_compute_shared(ls, extra)          # LAUNCHER-1635: the draft uses the target's compute buffers on this build
            kw["draft_model"] = user_draft_spec(a, extra, model, ls)                   # LAUNCHER-813: a draft model you gave is counted too
            # LAUNCHER-1284/1303 (2026-11-25, default for looped models; was opt-in with MOE_CACHE_LOOP_FIT=1): when the looped-model rule will run a small -ub (inkling_loop_stage),
            # the planner plans at that -ub (loop_ubs, loop_plan) and counts the model's dense bias buffer there. Only on a Vulkan llama-server, where the bias is a dense buffer
            # (PC buffer lines); on CUDA it is not (laptop 4060, -ub 2048, 4k: 547 MiB of compute in all), so other backends keep the old plan, as do --exact / --cpu-only.
            lm_ = loop_meta(model)
            ld_ = bool(lm_) and loop_default_on(a, extra, model, ls, not a.plan_plugin and not getattr(a, "prompt_offload", False))      # INKLING-1250: the compact-bias default
            _lrc_on, _lrc_off = loop_rule_compact_why(a, extra, ls, lm_) if (lm_ and not ld_ and kw.get("plugin")) else (False, None)
            _over_scope = bool(_lrc_off) and getattr(a, "loop_ub_over", False) and bool(lm_) and bool(kw.get("plugin")) and loop_rule_compact_why(a, extra, ls, lm_, over_ok=True)[0]
            if _lrc_off and not _over_scope and not getattr(a, "loop_compact_note_said", False) and not getattr(a, "lp_retune", False):
                # INKLING-1250 critic d14a8412 (R22): the compact-bias sizing of the plugin path is skipped by a switch: said, not silent
                say(f"moe-cache: looped model on the plugin engine: the compact-bias compute-buffer sizing at -ub {LOOP_RULE_UB} is not used ({_lrc_off}); the plan sizes the "
                    "compute buffer by that setting's own rule (see MOE_CACHE_LOOP_COMPACT_SIZING in docs/reference/configuration.md)")
                a.loop_compact_note_said = True
            if ld_:
                kw["loop_n_head"] = 0
                kw["loop_compact"] = True
                kw["loop_ub_max"] = getattr(a, "loop_ub_step", None) or LOOP_DEFAULT_UB      # INKLING-1250: the -ub 256 step plans at 256
                if "--no-op-offload" not in extra and "-nopo" not in extra and os.environ.get("MOE_CACHE_INKLING_OP_OFFLOAD", "").strip().lower() not in ("0", "false", "no", "off"):
                    kw["loop_stage_mib"] = loop_stage_bytes(model) / 1048576
                    kw["loop_stage_by_tensor"] = True          # LAUNCHER-1303 (a): the planner sizes it from the layers it puts on the CPU (the scalar stays the fallback)
            elif a.exact or a.cpu_only or not lm_ or not loop_bias_dense(a, gpu) or loop_compact_ub(a, ls, extra, lm_)[0]:      # PATCH-1336: compact bias = no dense buffer to count
                kw["loop_n_head"] = 0
                if lm_ and not (a.exact or a.cpu_only) and loop_compact_ub(a, ls, extra, lm_)[0]:
                    kw["loop_compact"] = True       # PATCH-1336: plan at -ub <= LOOP_COMPACT_MAX_UB with the measured compact-bias buffer (gguf_plan.loop_compact_mib)
            elif getattr(a, "loop_ub_over", False) and lm_ and kw.get("plugin") and loop_rule_compact_why(a, extra, ls, lm_, over_ok=True)[0]:
                # LAUNCHER-1598 (R22, PC 64k 2026-12-19: a typed -ub 4096 kept 24 expert layers on the CPU where the default keeps 10, 4 GB of the card unused): above -ub 1024 the plan
                # counted the DENSE bias (2 x ctx x -ub x heads x 4 B = 48 GiB at 64k -ub 4096) that a Vulkan b12931+ llama-server with flash attention on does not build. Same scope
                # as the compact rule, the line carried up linearly in -ub (forecast, said in the plan line). No op-offload room: the plugin runs it with op-offload off.
                kw["loop_n_head"] = 0
                kw["loop_compact"] = True
                kw["loop_compact_over"] = True
                if not getattr(a, "loop_over_said", False) and not getattr(a, "lp_retune", False):
                    say(f"moe-cache: looped model on the plugin engine: your -ub {ub_asked} is above the measured compact range (-ub {LOOP_COMPACT_MAX_UB}); the compute buffer is the compact-bias line carried up linearly in -ub, a forecast, not the dense bias (see the gpu_compute_mib line of the plan)")
                    a.loop_over_said = True
            elif _lrc_on:
                # INKLING-1250 (128k cliff, 12-11; review F9): the old rule's plan (the plugin engine) counted a DENSE relative-position bias (2 x ctx x -ub x heads x 4 B: 3 GiB
                # at 128k -ub 128) that a Vulkan llama-server of b12931+ with flash attention on does not build (compact bias; the engine does not change llama.cpp's
                # attention), so the -ub 128 plan came out no better than the -ub 2048 one and that one (3150 MiB compute) was kept: 20 CPU layers where 14 fit (laptop dry-run
                # at the PC's 13.44 GiB). Now planned at the -ub the rule runs, with the compact-bias buffer. Built, not measured on the PC (spec n1212b).
                kw["loop_n_head"] = 0
                kw["loop_compact"] = True
                a.loop_rule_compact = True
                if a.ub == "auto" and not (ub_asked or "").isdigit():
                    kw["loop_ub_max"] = LOOP_RULE_UB
            else:
                kw["loop_n_head"] = lm_[5]
                if a.ub == "auto" and not (ub_asked or "").isdigit():
                    kw["loop_ubs"] = LOOP_UBS if loop_fit_on() else (LOOP_RULE_UB,)
            a.loop_compact_fit = False
            if kw.get("loop_compact"):
                kw["loop_compact_fit"], _lcf_why = loop_compact_fit_why(gpu)        # INKLING-1250 critic m-4: the PC fit of the recorded compact-bias loads, inside its scope
                a.loop_compact_fit = kw["loop_compact_fit"]          # the 128k headroom check counts what that sizing no longer hides (loop_stage_headroom)
                if _lcf_why and not getattr(a, "loop_compact_fit_said", False) and not getattr(a, "lp_retune", False):
                    say(f"moe-cache: looped model: compute buffer of the compact bias sized by {_lcf_why}")
                    a.loop_compact_fit_said = True
            kw["cut_block"] = block_cut_on(a)          # --exact / MOE_CACHE_GPU_CHUNKS=0: the full long-prompt block room at every context (LAUNCHER-1303/1236)
            _fp = getattr(a, "floor_pin", None) or {}          # LAUNCHER-1646: the never-slower floor (plain llama.cpp's own plan for this machine) caps layers and -ub
            if _fp.get("ncmoe") is not None:
                kw["floor_ncmoe"] = int(_fp["ncmoe"])
            if _fp.get("ub_max") and not (ub_asked or "").isdigit():
                kw["floor_ub_max"] = int(_fp["ub_max"])
            kw["measured"] = measured_loads(a, ls, model, ctx, kv_plan, machine, kw["plugin"], kw["mtp"], ub_asked, kw["free_source"], draft_ub=kw["mtp_draft_ub"], fa=fa_key(extra, "on"))
            a.plan_free_mib = (free / 2**20) if free else None
            a.plan_free_source = kw["free_source"]
            tuned = tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **kw)
            cap = min(bp["user_b"], int(ctx)) if (bp["user_b"] and ctx) else bp["user_b"]
            if not bp["asked"] and cap and tuned.get("ub") and int(tuned["ub"]) > cap:
                # LAUNCHER-1480 (Codex d061ace4 M): your own batch size caps the micro-batch the launcher picks (llama.cpp would run min(-b, -ub) anyway): planned at what runs
                u = next((x for x in (4096, 2048, 1024, 512) if x <= cap), cap)
                say(f"moe-cache: your batch size {bp['user_b']} ({bp['b_src']}) caps the micro-batch: planned at -ub {u}, not the -ub {tuned['ub']} the plan would pick")
                kw["ub"] = u
                kw["measured"] = measured_loads(a, ls, model, ctx, kv_plan, machine, kw["plugin"], kw["mtp"], str(u), kw["free_source"], draft_ub=kw["mtp_draft_ub"], fa=fa_key(extra, "on"))
                tuned = tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **kw)
            if kw["mtp"] and kw["mtp_draft_ub"] is None and int(tuned.get("ub") or 0) > 2048 and not getattr(a, "cpu_only", False):
                # critic f7c54b6b M2 / a36c155b N3: the draft then runs at the target's -ub, and past 2048 its size is an extrapolation that was short on the PC (Qwen4-35B-A3B, 64k, -ub 4096: about 1.9 GiB planned,
                # about 2.6 GiB loaded). The launcher's own pick is capped at the measured-safe 2048; a -ub you asked for stays, with the warning. The cause is named: no flag on the server, or your own MTP flags.
                own = arg_after(extra, "--model-draft", "-md") is not None or bool(spec_type_values(extra, os.environ))          # P4: --spec-type, LLAMA_ARG_SPEC_TYPE and a config.ini spec-type are all your own
                zero = draft_ub_zero_source(extra) if server_has_draft_ub(ls) else None
                cause = (f"{zero} makes the draft run at the target's -ub: unset it, or give a number" if zero
                         else "you gave your own MTP settings (--spec-type / -md, LLAMA_ARG_SPEC_TYPE or a config.ini spec-type), so the launcher added no --spec-draft-n-ubatch: add --spec-draft-n-ubatch 512 yourself" if own and server_has_draft_ub(ls)
                         else "this llama-server has no --spec-draft-n-ubatch (a newer build has it)")
                if not (ub_asked or "").isdigit():
                    say(f"moe-cache: MTP draft at the target's -ub: {cause}; planned at -ub 2048 instead of {tuned['ub']} (the draft's size is measured up to -ub 2048 only; --ub N asks for another)")
                    kw["ub"] = 2048
                    kw["measured"] = measured_loads(a, ls, model, ctx, kv_plan, machine, kw["plugin"], kw["mtp"], "2048", kw["free_source"], draft_ub=kw["mtp_draft_ub"], fa=fa_key(extra, "on"))
                    tuned = tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **kw)
                else:
                    say(f"moe-cache: WARNING: the MTP draft runs at -ub {tuned['ub']} ({cause}); its GPU memory is planned from a line measured at -ub 512 and 2048 only and may be short here: --ub 2048 or --no-mtp avoids it", err=True)
            if kw["mtp"] and (kw["mtp_draft_ub"] or 0) > 2048 and not getattr(a, "cpu_only", False):
                # critic 54829abb F1: a draft micro-batch you set above 2048 is yours and stays; its GPU memory is the extrapolated estimate. No cap: the target's -ub does not change the draft's size
                # (the draft is sized by its own micro-batch), so capping the target would not help; the warning names the measured risk instead.
                say(f"moe-cache: WARNING: the MTP draft micro-batch is {kw['mtp_draft_ub']} (set by you): its GPU memory is planned from a line measured up to 2048 only, and on the PC (Qwen4-35B-A3B UD-Q4_K_M, 64k, "
                    f"the draft at the target's 4096) it was short: the plugin fell back to the CPU for expert blocks (one PC run, with the draft at 512 the same card had none, but those runs also placed a different number of expert layers on the CPU, so the draft size alone is not shown; forecast, n=1 each; numbers: the CHANGELOG row on the MTP draft micro-batch). --spec-draft-n-ubatch 512 (the launcher's own) avoids it; "
                    f"the plan is not changed here, your value stays", err=True)
            if tuned.get("ub_nofit"):
                say(f"moe-cache: WARNING: -ub {ub_asked} leaves no room on the GPU for the long-prompt block ({tuned.get('block_mib', 0)} MiB) and no smaller -ub fits "
                    "either: long prompts are read on the CPU (fewer GPU expert layers, --gpu-margin or a smaller context leave room)", err=True)
            if tuned.get("ub_over") and not a.cpu_only:          # stage-2 arm B (main38 12-10): an asked -ub that does not fit even without the block was planned silently
                o = tuned["ub_over"]
                blk = bool(o.get("block_mib"))          # a stock plan reserves no long-prompt block: no word about one (Codex aa551d2b note 3)
                parts = "model weights, KV cache, compute buffer" + (f", {o.get('draft_what') or 'the draft'} ({o['draft_mib']} MiB)" if o.get("draft_mib") else "") + " and reserve"   # DeepSeek 099eedcc note 3
                a.ub_over_line = (f"moe-cache: WARNING: -ub {ub_asked} does not fit on the GPU by this plan" + (", even without the long-prompt block" if blk else "") + f": {parts} "
                    f"are about {o['over_mib']} MiB more than the card's free memory (estimates). llama-server may fail to allocate or run slowly"
                    + (", and long prompts are read on the CPU; " if blk else "; ") + (f"-ub {o['fit']} fits" + (" with the block" if blk else "") if o.get("fit") else "no smaller -ub fits either")
                    + ". Kept as asked: a smaller --ub" + (", a smaller context or --fast=kv leaves" if not kv_q8 and not kv_user else " or a smaller context leaves") + " room")
                # --fast=kv is offered only for an f16 KV cache the launcher chose: your own -ctk / -ctv win over it (q8_0: it does nothing; q4_0: it would be bigger)
            if tuned.get("ub_fit") and lm_:
                say(f"moe-cache: WARNING: -ub {ub_asked} leaves no room on the GPU for the long-prompt block: long prompts are read on the CPU; -ub {tuned['ub_fit']} fits "
                    "(a looped model keeps its own -ub rules, so it is not changed here)", err=True)
            if tuned.get("ub_fit") and not lm_:          # a looped model keeps its own -ub rules (its loop decisions were made from the asked -ub)
                tuned, ub_asked = ub_too_big(a, extra, tuned, ub_asked, lambda u: tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **dict(kw, ub=u)))
            if tuned.get("compute_note") and not getattr(a, "lp_retune", False):          # LAUNCHER-1382: a figure that is not this -ub's own measurement is said
                say(f"moe-cache: GPU {tuned['compute_note']} ({tuned.get('compute_mib') or 0:.0f} MiB)")
            _lay_ub, _lay_fa = layout_record_keys(tuned, kw, ub_asked, extra)
            a.mtp_layout = mtp_layout_alt(a, tuned, kw, lambda **k: tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **k),
                                          # critic d6743bfa: the --no-mtp plan reads the load records of MTP-off loads (non_expert_mib / gap_mib are MTP-keyed), same fa and -ub
                                          remeasure=lambda: measured_loads(a, ls, model, ctx, kv_plan, machine, kw["plugin"], False, _lay_ub, kw["free_source"], draft_ub=None, fa=_lay_fa))
            try:            # the walk's limit never costs the placement (critic F3)
                a.walk_floor = walk_floor(tune, model, ctx, free, kv_plan, kw, tuned, a, spill=bool(getattr(machine, "windows", False)), use_room=use_room)
            except Exception as e:
                say(f"moe-cache: the autotune walk-floor could not be computed ({type(e).__name__}: {e}): continuing without it", err=True)       # a bug here must not be invisible
                a.walk_floor = None
        except Exception as e:
            say(f"moe-cache: the model header or GPU plan is unreadable, so every expert stays on the CPU ({type(e).__name__}: {e})", err=True)      # the fallback stays, the reason is no longer silent
            tuned = None
    a.planned_compute = None
    try:       # LAUNCHER-1592 B' (R22): the compute buffer this plan used, and whether it came from another build's load: told against the real figure after the load
        row = next((r for r in ((tuned or {}).get("inputs") or []) if r.get("setting") == "gpu_compute_mib"), None)
        if row and isinstance(row.get("value"), (int, float)) and "measured on build" in str(row.get("why") or ""):
            a.planned_compute = (float(row["value"]), str(row["why"]).split(" (", 1)[0])
    except Exception:
        a.planned_compute = None
    return tuned, desk_kw, ub_asked


def ub_too_big(a, extra, tuned, ub_asked, retune):
    """LAUNCHER-1378 (not covered: -ub set through LLAMA_ARG_UBATCH, and multi-GPU plans): your -ub leaves the card no room for the long-prompt GPU block (every block of a long prompt would stay on the CPU, much slower, with
    no word before). The plan says why and uses the largest micro-batch whose block fits; --exact keeps your -ub (and says what it costs).
    Returns (tuned, ub_asked)."""
    asked, fit = int(ub_asked), int(tuned["ub_fit"])
    if a.exact:
        say(f"moe-cache: WARNING: -ub {asked} leaves no room on the GPU for the long-prompt block ({tuned.get('block_mib', 0)} MiB): long prompts are read on the CPU, "
            f"much slower; -ub {fit} fits (kept as asked because of --exact)", err=True)
        return tuned, ub_asked
    say(f"moe-cache: -ub {asked} leaves no room on the GPU for the long-prompt block ({tuned.get('block_mib', 0)} MiB), so long prompts would be read on the CPU: "
        f"using -ub {fit}, the largest that fits (--exact keeps your -ub)", err=True)
    if str(a.ub) != "auto":
        a.ub = str(fit)
    for i, x in enumerate(extra):
        if x in ("-ub", "--ubatch-size") and i + 1 < len(extra):
            extra[i + 1] = str(fit)
        elif x.startswith("--ubatch-size="):
            extra[i] = f"--ubatch-size={fit}"
    return retune(fit), str(fit)


def layout_record_keys(tuned, kw, ub_asked, extra):
    """(-ub as text or None, fa key) the --no-mtp layout plan and its load-record lookup use: the -ub the server RUNS (the final plan's tuned["ub"], which ub_too_big may
    have made smaller than your --ub; critic d636ebeb FIX-1), else the planned / asked one; fa as the MTP plan's own lookup reads it."""
    ub = (tuned or {}).get("ub") or kw.get("ub")
    return (str(ub) if ub else ub_asked), fa_key(extra, "on")


def mtp_layout_alt(a, tuned, kw, retune, remeasure=None):
    """DEFAULTS-1478 (MTP layout auto-pick, owner 2026-12-14): with MTP on, the --n-cpu-moe the planner gives the same start with MTP off (the --no-mtp placement), next to
    the MTP plan's. The auto-tune measures both layouts and keeps the faster (moe_cache_autotune.layout_candidate). None when MTP is off, --exact / --cpu-only, the plan has a
    GPU expert cache or no static expert layers, or both plans place the same layers. Never raises (the plan as it is runs).
    remeasure(): the load records for MTP OFF (measured_loads with mtp=False): the records of MTP-on loads count the draft, so the --no-mtp plan must not reuse them
    (critic d6743bfa). A plan with MTP on and static expert layers that ends with no layout to measure says why (R22), once per start; --exact, --cpu-only and an
    unreadable plan (said elsewhere) stay silent here."""
    def no_choice(why):
        if not getattr(a, "mtp_layout_said", False) and not getattr(a, "lp_retune", False):
            say(f"moe-cache: MTP layout: only the MTP plan is used: {why}", err=True)
            a.mtp_layout_said = True
        return None
    try:
        if not kw.get("mtp") or a.exact or getattr(a, "cpu_only", False) or not tuned:
            return None
        if tuned.get("gpu_cache_mib"):
            return no_choice("the plan uses a GPU expert cache, not static expert layers")
        n_m = int(tuned.get("n_cpu_moe", 999))
        if not 0 < n_m < 999:
            return no_choice("no expert layer is on the CPU" if n_m <= 0 else "the plan has no static expert-layer count")
        kw_off = dict(kw, mtp=False, mtp_draft_ub=None)
        if tuned.get("ub"):
            kw_off["ub"] = int(tuned["ub"])          # critic d636ebeb FIX-1: the layout candidate runs at the MTP plan's final -ub, so the --no-mtp placement is planned there
        if remeasure is not None:
            kw_off["measured"] = remeasure()
        alt = retune(**kw_off)
        if not alt or alt.get("gpu_cache_mib"):
            return no_choice("the --no-mtp plan uses a GPU expert cache" if alt else "the --no-mtp plan could not be made")
        n_n = int(alt.get("n_cpu_moe", 999))
        if not 0 <= n_n < n_m:
            return no_choice(f"the --no-mtp plan puts as many or more expert layers on the CPU (--n-cpu-moe {n_n} vs {n_m})")
        return {"mtp_ncmoe": n_m, "nomtp_ncmoe": n_n}
    except Exception as e:
        say(f"moe-cache: MTP layout: the --no-mtp placement could not be planned ({type(e).__name__}: {e}): the MTP plan runs", err=True)       # R22: said, not silent
        return None


WALK_DESK_GIVE_GB = 0.25          # LAUNCHER-1182 (a): how much of the desk reserve the auto-tune walk's fit limit gives back


def walk_floor(tune, model, ctx, free, kv_q8, kw, tuned, a, spill=True, use_room=False):
    """The auto-tune walk's fit limit on a machine where a load that does not fit spills into shared memory instead of failing (Windows; critic H1): the lowest
    --n-cpu-moe the same tuner places with a smaller reserve at the plan's micro-batch. The reserve kept is the user's --gpu-margin / --leave-room or the desk reserve
    for other programs minus 0.25 GB when one applies (their memory grows while the server runs; the 0.25 GB given back is what lets the walk go past the plan, LAUNCHER-1182 a), else none on the room figure (the room keeps its own) and 0.25 GB on another figure.
    None where a failed load stops the walk itself (Linux, macOS: there the walk goes to the edge) or the plan places no static expert layers. Written into the plan's inputs."""
    if not spill or not tuned or tuned.get("gpu_cache_mib") or not (0 < int(tuned.get("n_cpu_moe", 999)) < 999):
        return None
    if a.gpu_margin is not None or a.leave_room:
        reserve = kw.get("reserve_gb", 0.5)          # the user's margin or --leave-room, kept whole
    elif kw.get("reserve_gb", 0.5) > 0.5:
        reserve = max(kw["reserve_gb"] - WALK_DESK_GIVE_GB, 0.0)          # LAUNCHER-1182 (a): the desk reserve minus 0.25 GB, so the walk can run past the plan on Windows
    else:
        reserve = 0.0 if use_room else 0.25
    fkw = dict(kw, reserve_gb=reserve, ub=tuned["ub"])
    fkw.pop("long_prompt", None)
    fkw.pop("loop_ubs", None)
    # explicit heads without loop_ubs (Vulkan with your own -ub): tune counted the bias at that -ub, so the floor counts it too (coordinator follow-up of LAUNCHER-1303 c)
    counted = bool(kw.get("loop_n_head")) and not kw.get("loop_ubs")
    if not counted and not any(r.get("setting") == "loop_plan_ub" for r in tuned.get("inputs", [])):
        fkw["loop_n_head"] = 0             # LAUNCHER-1303 critic: a looped model's bias only where loop_plan planned at the rule's -ub (the usual plan does not count it)
    ftuned = tune(model, ctx, free=free, want_cache=False, kv_q8=kv_q8, **fkw)
    floor = min(int(ftuned["n_cpu_moe"]), int(tuned["n_cpu_moe"]))
    srcs = {r["source"] for r in ftuned.get("inputs", []) if r["setting"] in ("gpu_weights_mib", "gpu_kv_mib", "gpu_compute_mib", "gpu_overhead_mib")}
    tuned.setdefault("inputs", []).append({"setting": "walk_floor_n_cpu_moe", "value": floor,
                                           "source": "measured" if srcs == {"measured"} else "constant" if "constant" in srcs else "probe",
                                           "why": f"the lowest --n-cpu-moe the auto-tune walk may load here (a load that does not fit spills instead of failing): the same sizes "
                                                  f"with {reserve:.2f} GB kept free"})
    return floor


FIT_START_BUDGET_S = 10.0      # critic-opus-25 M2: all fit probes of one start together


def fit_probe_tool(ls):
    """LAUNCHER-1592 B': the llama-fit-params of THIS build for the other-build fit rule: the one next to llama-server (or the one MOE_CACHE_FIT_PARAMS names). A binary found only on
    PATH may belong to another build, so it is refused (review M1). None when there is none."""
    planner_path()
    import gguf_plan as gp
    fp = gp.find_fit_params(ls)
    if not fp:
        return None
    if os.environ.get("MOE_CACHE_FIT_PARAMS") and os.path.abspath(os.environ["MOE_CACHE_FIT_PARAMS"]) == os.path.abspath(fp):
        return fp
    return fp if ls and os.path.dirname(os.path.abspath(fp)) == os.path.dirname(os.path.abspath(ls)) else None


class FitBudget(list):
    """critic-opus-25 S1: the probe budget [seconds left]; a deepcopy of the launch args (the looped-model check plans several passes from copies) shares it instead of copying it."""
    def __deepcopy__(self, memo):
        return self


def fit_budget_for(a):
    """critic-opus-25 R1: ONE probe budget per start, kept on `a` and created once (every measured_loads call of the start spends from it)."""
    b = getattr(a, "fit_budget", None)
    if b is None:
        b = FitBudget([FIT_START_BUDGET_S])
        try:
            a.fit_budget = b
        except Exception:
            pass
    return b


def fit_device_for(a):
    """critic-opus-25 N1: the device of the fit probe's recipe, the same on the store side and the plan side: the card the launcher's own listing picked (before any Vulkan pin renames it),
    probed in the launcher's own environment, never the child's pin: the figure is only compared with the same recipe on this machine, so the bias cancels. None with no pick."""
    ag = getattr(a, "ho_ag", None)
    return str(ag[0]) if ag else None


def fit_recipe_now(device, pin):
    planner_path()
    import gguf_plan as gp
    return gp.fit_recipe_tag(device, pin)


def fit_probe_for(ls, model, ctx, kv, fa, device=None, pin=None, budget=None):
    """-> a function ub -> (fit figure MiB, probe recipe) from this build's own llama-fit-params with the plan's context, KV types and flash-attention setting, or None
    (LAUNCHER-1592 B'); None for the whole when the tool is not next to the server or the switch is off (MOE_CACHE_OTHER_BUILD_FIT=0, --exact is checked by the callers)."""
    planner_path()
    import load_record as lr
    import gguf_plan as gp
    if not lr.other_build_fit_on():
        return None
    fp = fit_probe_tool(ls)
    if not fp:
        return None

    def probe(ub):
        # critic-opus-25 M2: one shared deadline for all probes of a start (budget = [seconds left]); when it is spent the margin stays and the reason says so
        t = gp.FIT_PROBE_SECONDS
        if budget is not None:
            if budget[0] < 0.5:
                return (None, None, f"this start's probe budget ({FIT_START_BUDGET_S:.0f} s) was spent")
            t = min(t, budget[0])
        t0 = time.monotonic()
        v = gp.fit_probe_mib(fp, model, int(ctx), int(ub), kv, fa, timeout=t, device=device, pin=pin)
        if budget is not None:
            budget[0] -= time.monotonic() - t0
        return (v, gp.fit_recipe_tag(device, pin)) if v else None
    return probe


def load_record_on():
    """Every load is a measurement (planner map fix 1): on unless MOE_CACHE_LOAD_RECORD=0."""
    return os.environ.get("MOE_CACHE_LOAD_RECORD", "1") != "0"


def measured_loads(a, ls, model, ctx, kv_q8, machine, plugin, mtp, ub_asked=None, free_source=None, draft_ub=None, fa=None, fit_probe=True):
    """What the last real loads of this model on this machine and llama.cpp build measured (planner/load_record.py), in the form gguf_plan.tune takes. Nothing measured
    (the record is off with MOE_CACHE_LOAD_RECORD=0, --vram was given, the GPU is unknown, nothing recorded): no sizes, and LAUNCHER-1480 (R22) "miss" says why; "miss_by_ub"
    says it per micro-batch that found no buffers (a plan at -ub 4096 with a record only at 2048 names it), "miss_weights" for the weights."""
    if not load_record_on():
        return {"miss": "the load record is off (MOE_CACHE_LOAD_RECORD=0): recorded loads are neither stored nor used"}
    if getattr(a, "vram_user", a.vram):
        return {"miss": "your --vram: the plan does not use recorded loads (they were measured against the card's own free memory, not a figure you set)"}
    try:
        planner_path()
        import load_record as lr
        if not os.path.isfile(lr.store_path(CACHE_DIR)):
            return {"miss": lr.NO_LOAD_YET, "miss_weights": lr.NO_LOAD_YET}       # nothing recorded yet on this machine: no GPU name asked for
        gid = (machine.gpu_identity() if hasattr(machine, "gpu_identity") else "") or getattr(a, "plan_gpu_ident", "")
        build, mid = lr.build_id(ls), lr.model_id(model)
        if not (gid and build and mid):
            why = ("the GPU (no name and driver could be read)" if not gid else "the llama.cpp build (its server program was not found)" if not build else "the model file")
            return {"miss": f"{why} could not be identified, so no recorded load can be matched"}
        engine = "plugin" if plugin else "stock"
        base_tag = llama_base_tag(ls)
        out, bufs = {}, {}
        # LAUNCHER-1303: also the looped-model rule's small micro-batches (LOOP_UBS, 128 is what runs): a load recorded at -ub 128 was never looked up, so the plan
        # kept the table's compute buffer and the PC placed 5 CPU layers with 2.5 GB free after a recorded load
        ubs = sorted({512, 1024, 2048, 4096} | set(LOOP_UBS) | ({int(ub_asked)} if (ub_asked or "").isdigit() else set()))
        fp_ = None if (getattr(a, "exact", False) or not fit_probe) else fit_probe_for(ls, model, ctx, kv_q8, fa, device=fit_device_for(a), pin=None, budget=fit_budget_for(a))          # LAUNCHER-1592 B': only a donor of another build runs it (lookup calls it then); one ~10 s budget for the whole start
        for u in ubs:
            m = lr.lookup(CACHE_DIR, gid, build, mid, ctx, u, kv_q8, engine, mtp, free_source, draft_ub=draft_ub if mtp else None, base=base_tag, fa=fa, patches=llama_patch_codes(ls),
                          fit_now=(lambda u=u, fp_=fp_: fp_(u)) if fp_ else None)          # the draft micro-batch the command gives it (None: it runs at the target's -ub, and a record at a smaller one is not used)
            for k in ("non_expert_mib", "gap_mib", "gap_mib_at", "gap_mib_how", "draft_mib"):
                if k in m:
                    out[k] = m[k]
            if "draft_mib" in m:
                out.setdefault("drafts", {})[u] = m["draft_mib"]       # LAUNCHER-813: a draft measured at one -ub is used only at that -ub
                if "draft_shared_compute_mib" in m:
                    out.setdefault("drafts_shared_compute", {})[u] = m["draft_shared_compute_mib"]       # LAUNCHER-1635: the draft's own compute if the plan turns the sharing off
            b = {k: m[k] for k in ("compute_mib", "context_mib", "compute_mib_at", "buffer_loads", "buffer_engine") if k in m}     # LAUNCHER-1688: the plan row says when, over how many loads, whose
            if b and m.get("compute_from"):
                b["from_build"] = m["compute_from"]           # LAUNCHER-1521: the compute buffer is another build's (same base tag) plus a margin
            if b and m.get("compute_from_kv"):
                b["from_kv"] = m["compute_from_kv"]           # LAUNCHER-1676: the compute buffer is another KV type's load plus a margin
            if b:
                bufs[u] = b
        if bufs:
            out["buffers"] = bufs
        missing = [u for u in ubs if not bufs.get(u, {}).get("compute_mib")]
        if missing or "non_expert_mib" not in out:
            # LAUNCHER-1480 (R22): a part with no record says why: which stored load of this model was skipped and for what (the plan rows gpu_* print it)
            why = lr.explain_miss(CACHE_DIR, gid, build, mid, ctx, ubs, kv_q8, mtp, base=base_tag, engine=engine, fa=fa)
            if not bufs and why.get("buffers"):
                out["miss"] = why["buffers"]
            if missing:
                out["miss_by_ub"] = {u: t for u, t in (why.get("buffers_by_ub") or {}).items() if u in missing}
            if "non_expert_mib" not in out and why.get("weights"):
                out["miss_weights"] = why["weights"]
        return out
    except Exception as e:
        return {"miss": f"the load records could not be read ({type(e).__name__}: {e})"}


def lan_stage(a, extra):
    """SERVER-016, stage "network address": --lan serves the home network (the server listens on all interfaces because the launcher and the page reach it through
    127.0.0.1; the address told to the user is the PC's private one), and any explicit --host is checked: a public address is refused without --allow-public. The
    address rules live in bin/moe_cache_lan.py. extra gets "--host 0.0.0.0" for --lan. Returns the address to tell the user (None without --lan)."""
    lan_addr = None
    if a.lan or bind_host(extra):
        import moe_cache_lan as lan
        addrs = lan.local_addresses()
        if a.lan:
            if arg_after(extra, "--host"):
                raise SystemExit("--lan chooses the address itself: remove --host (or name the address with --lan-address ADDR)")
            lan_addr, err = lan.pick_address(addrs, a.lan_address)
            if err:
                raise SystemExit("--lan: " + err)
            extra += ["--host", "0.0.0.0"]
        err = lan.check_bind(bind_host(extra), addrs, a.allow_public) if bind_host(extra) else None
        if err:
            raise SystemExit(bind_host_source(extra) + ": " + err if not a.lan else "--lan: " + err)
    return lan_addr


def api_key_stage(a, extra, lan_addr=None):
    """ENGINE-029, stage "API key": a key given on our command line or after `--` goes to llama-server through the environment (LLAMA_API_KEY), never its argument list; agent mode, --project, --lan and any other non-loopback --host always get the stable per-user key; plain chat servers get none, but a CORS allow-list. Returns (api_key or None, the environment settings for it)."""
    api_key = take_api_key_from_args(extra) or a.api_key
    import moe_cache_lan as lan
    host_open = bool(bind_host(extra)) and not lan.is_loopback_host(bind_host(extra))        # ANY non-loopback bind gets a key, --lan or not
    if not api_key and (a.agent or a.project or a.lan or host_open):
        api_key = stored_key(create=True)
        say(f"moe-cache: this server needs an API key ({'--lan: other computers can reach it' if a.lan else bind_host_source(extra) + ' ' + bind_host(extra) + ': other computers can reach it' if host_open else 'agent mode / projects keep conversations on disk'}); it is stored in {KEY_FILE} "
            "(`python3 bin/moe_cache.py key` prints it; `connect hermes|opencode --write` puts it into the agent's config)")
    if a.lan:
        for line in lan.risk_lines(f"http://{lan_addr}:{a.port}", KEY_FILE if api_key == stored_key() else None):
            say(line)
    key_env = [("LLAMA_API_KEY", api_key)] if api_key else []
    if "--cors-origins" not in extra and "LLAMA_ARG_CORS_ORIGINS" not in os.environ:
        # llama-server answers any website's cross-origin request by default (it echoes the Origin back); `localhost` allows only local pages (b12207) or, since
        # llama.cpp b12651, only the same origin (the built-in page; a browser app on another local port such as :3000 gets 403 unless the user passes --cors-origins http://localhost:3000).
        # Passed as the environment variable so a llama-server without the flag just ignores it
        key_env.append(("LLAMA_ARG_CORS_ORIGINS", "localhost"))
        # LAUNCHER-1464 (trap 14): said, not silent
        say("moe-cache: browser access: only pages from this machine's own server may call the API (LLAMA_ARG_CORS_ORIGINS=localhost); a web app on "
            "another origin gets HTTP 403: pass -- --cors-origins http://localhost:3000 (its address) to allow it")
    return api_key, key_env


def agent_stage(a, extra, model):
    """ENGINE-029, stage "agent flags": --jinja, recurrent checkpoints, slot similarity, the alias and (without --no-warm / --project) the folder for saved conversations. extra grows in place. Returns (alias or None, slot folder or None)."""
    alias = None
    slotdir = None
    if a.agent:
        if not any(x in ("--jinja", "--no-jinja") for x in extra):
            extra.append("--jinja")         # the default in current llama.cpp; explicit for older builds (tool calls need the model's own template)
        if arg_after(extra, "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints") is None:
            # models with recurrent layers keep a copy of that state per checkpoint in host RAM (about 60 MiB on Qwen3.6-35B), outside the cache's budget
            # idea S03 (MOE_CACHE_CKPT=N, default 8): how many recurrent checkpoints each conversation keeps; more cost host RAM, fewer cost reprocessing
            ck = os.environ.get("MOE_CACHE_CKPT", "8")
            extra += ["--ctx-checkpoints", ck if ck.isdigit() else "8"]
            if not os.environ.get("MOE_CACHE_CKPT", "").isdigit():
                say("moe-cache: context checkpoints: 8 per conversation (our default from tests on our test PC, not measured on this machine; MOE_CACHE_CKPT=N or -- --ctx-checkpoints N changes it)")
        # idea S02 (MOE_CACHE_SLOT_SIMILARITY=0..1, default unset = the server's own): a request takes a busy conversation's slot only if its prompt is at least
        # this similar to what the slot holds, so a short request from another agent goes to a free slot instead of displacing a long conversation
        sps = os.environ.get("MOE_CACHE_SLOT_SIMILARITY")
        if sps and arg_after(extra, "-sps", "--slot-prompt-similarity") is None:
            try:
                if 0.0 <= float(sps) <= 1.0:
                    extra += ["--slot-prompt-similarity", sps]
            except ValueError:
                pass
        alias = arg_after(extra, "-a", "--alias")
        if alias is None:
            alias = default_alias(model)
            extra += ["--alias", alias]
        if not a.no_warm and not a.project:
            if arg_after(extra, "--slot-save-path") is None:
                slotdir = os.path.join(CACHE_DIR, "slots", "agent"); os.makedirs(slotdir, exist_ok=True)
                extra += ["--slot-save-path", slotdir]
                SLOT_DIR_OURS[0] = slotdir          # LAUNCHER-1429 #13: only this folder, the one the launcher chose, is ever pruned
            else:
                slotdir = arg_after(extra, "--slot-save-path")
                SLOT_DIR_OURS[0] = None
    return alias, slotdir


def commit_check_on(a, machine):
    """LAUNCHER-991: the whole-server commit estimate (commit_stage) is active: Windows, and neither --no-commit-check nor MOE_CACHE_COMMIT_CHECK=0. It then owns the
    prompt-cache shrink too (the older commit_plan rule stays for --no-commit-check)."""
    return bool(machine.windows and not a.no_commit_check and os.environ.get("MOE_CACHE_COMMIT_CHECK") != "0")


_GPU_PROC = [0.0, "", None]       # time, text, the reader that gave it (LAUNCHER-1725, critic F3: kept with the text, not read from the module's last-reader global)
GPU_PROC_TTL_S = 15.0       # the control page plans every model of its list: one PowerShell read serves them all (a plan only describes; a start a few seconds later sees the same desktop)


def win_gpu_process_text():
    """LAUNCHER-1133: every process's dedicated GPU memory now (Windows counters, one PowerShell read, kept GPU_PROC_TTL_S seconds); '' when it fails (not kept). Its own function so the
    recorded launch-plan tests can replace it."""
    now = time.monotonic()
    if _GPU_PROC[1] and now - _GPU_PROC[0] < GPU_PROC_TTL_S:
        return _GPU_PROC[1]
    planner_path()
    from gguf_plan import counters_text
    text = counters_text()
    if text:
        try:
            import win_counters as wc_
            src = wc_.LAST_SOURCE[0]
        except Exception:
            src = None
        _GPU_PROC[:] = [now, text, src]
    return text


REAL_ROOM = {}        # LAUNCHER-1131: {"device": GPU name, "room_mib": pre-load room} while the planner plans against the room the card really gives; the watcher of _run_child learns for it


DENSE_COMPUTE_BASE_GIB, DENSE_COMPUTE_PER_512_GIB = 0.20, 0.15      # the table's compute buffer of a dense plan (planner/commit_guard.py): 0.20 GiB at -ub 512, +0.15 GiB per further 512


def measured_kv_applies(model, ctx, rung, m, ub, swa_full, n_seq=4):
    """critic b16e4ae9 (SWA): a stored load's KV figure holds for this plan only when the sliding-window cache would have the same size: a model with window layers sizes
    them by -ub and --swa-full, so a load at another -ub or another --swa-full mode is not used (the formula sizes the plan instead). Models without window layers: always."""
    try:
        import gguf_plan as gp_
        kvq = gp_.kv_type_of(*rung)[0]
        if "swa_full" not in m:
            return False             # a record that does not say its window mode
        # this plan's slots against the record's (critic c355c01f: a one-slot load approved a four-slot plan)
        now = gp_.kv_bytes(model, int(ctx), kvq, n_seq=int(n_seq), ub=ub, swa_full=swa_full)
        then = gp_.kv_bytes(model, int(ctx), kvq, n_seq=int(m.get("np") or 1), ub=int(m.get("ub") or 512), swa_full=bool(m["swa_full"]))
        return now is not None and now == then          # an unknown size never matches (critic bf6c89db low: None == None was a match)
    except Exception:            # sizes not computable: only an exact match of the plan counts
        return ("swa_full" in m and bool(m["swa_full"]) == bool(swa_full) and int(m.get("np") or 1) == int(n_seq) and int(m.get("ub") or 512) == int(ub))


def measured_need(model, ctx, rung, ub=512, swa_full=False, n_seq=4, spec_gib_per_slot=0.0):
    """LAUNCHER-1131 (every load is a measurement): GiB an earlier load of this model at this context with this KV type needed on the GPU (llama-server's own buffer lines), or None. Only on the
    Windows AMD / Intel path that knows the GPU (REAL_ROOM); never raises."""
    try:
        dev = REAL_ROOM.get("device")
        if not dev:
            return None
        sys.path.insert(0, os.path.join(HERE, "planner"))
        from real_room import measure_load, measured_need_gib, enabled
        if not enabled():
            return None
        m = measure_load(CACHE_DIR, model, ctx, rung[0], rung[1], dev, exe=REAL_ROOM.get("ls"))
        ub = int(ub or 512)
        if m and not measured_kv_applies(model, ctx, rung, m, ub, swa_full, n_seq):
            return None           # critic F1: the stored compute buffer belongs to the -ub it was measured with; another -ub takes the table's figure for THIS -ub
        if not m:
            return None
        v = measured_need_gib(m, ub, DENSE_COMPUTE_BASE_GIB + DENSE_COMPUTE_PER_512_GIB * max(0, ub - 512) / 512)[0]
        # DECODE-1612 (critic H1): a stored load that ran WITHOUT n-gram drafting does not hold the flag's output buffers: they are added on top (per slot of THIS plan); one that ran with it already holds them
        return v + (float(spec_gib_per_slot or 0.0) * max(1, int(n_seq or 1)) if not m.get("spec") else 0.0)
    except Exception:
        return None


def room_by_driver(total, driver, others):
    """LAUNCHER-1649 (rule 8): llama-server's free figure minus the part of the other programs' use it does not already count, in MiB.
    The old rule took the others off only when the figure was at or above the card's size minus the others, and took the figure whole just under
    that line: a 16304 MiB card with 15000 free gave 14.36 GiB of room at 1300 MiB of desktop use and 13.08 GiB at 1304 MiB. At or above the line
    the answer stays as before (all of the others' use comes off: on our test PC the RX 9070 XT's figure did not count the desktop, 15770 of
    16304 MiB free with about 1.3 GiB held). At or under the card's size minus twice the others the figure is taken as it is, as before. In
    between, the part that comes off grows with the figure, so the room there is the card's size minus twice the others: the narrowest band that
    keeps the room smooth, never rising when the others' use rises and never falling when the figure rises. Inside the band it is the careful
    side (critic N2's 12000 free with 2400 held: 11504 MiB, not 12000)."""
    total, driver, others = float(total), float(driver), max(0.0, float(others))
    part = min(others, max(0.0, driver - (total - 2.0 * others)))
    return driver - part


def real_room_stage(a, g, machine):
    """LAUNCHER-1133 (Windows AMD / Intel, --vram not given; build's LAUNCHER-1131 WIP, pre-load half only): llama-server's free figure is the Vulkan budget; with the desktop on the card the
    process keeps only its dedicated share and the rest is paged silently (PC 2026-11-11, RX 9070 XT: 15.4 GiB "free", 13.1-13.5 GiB kept; q8_0 KV at 64k ran 18.5 tok/s against 27.8 with q4_0).
    Sets a.room_gib = the card's size minus the other programs' dedicated use minus a reserve when that is smaller than the driver's figure (the dense fit plans against it) and a.room_used_gib
    (what the desk reserve counts as used). The counters unreadable: the driver's figure as before, said in one line. Never raises."""
    try:
        planner_path()
        from gguf_plan import others_dedicated_mib, real_room_mib, ROOM_RESERVE_MIB
        from real_room import _age_text
        from real_room import room_ceiling_info, room_forget, enabled, NEAR_ROOM_MIB, OTHERS_MOVED_MIB, others_moved, const_label
        total, driver = float(g[3]), float(g[2])
        REAL_ROOM.clear(); REAL_ROOM["device"] = g[1]
        others = others_dedicated_mib(machine.gpu_process_text())
        how = {"native": ", Windows counters read natively", "PowerShell": ", Windows counters read through PowerShell"}.get((_GPU_PROC[2:] or [None])[0], "")     # LAUNCHER-1725 (R19): which reader gave the text this plan used
        learn = enabled()                                  # MOE_CACHE_LEARN_ROOM=0: no learned ceiling, no stored measurements (the pre-load room below stays)
        if not learn:
            REAL_ROOM.pop("device")
        ci = room_ceiling_info(CACHE_DIR, g[1]) if learn else None
        ceil_ = ci[0] if ci else None                      # LAUNCHER-1131: what an earlier start of this GPU kept in dedicated memory when it paged
        if ceil_ and others is not None:
            by_card0 = total - others
            pre = real_room_mib(min(by_card0, room_by_driver(total, driver, others)), 0.0)      # the same room as below (critic N1-N3)
            mv = others_moved(CACHE_DIR, g[1], others)     # LAUNCHER-1154: the other programs' use moved since the ceiling was stored: measure again, do not wait for 30 days
            if mv:
                room_forget(CACHE_DIR, g[1])
                say(f"moe-cache: GPU room: the other programs held {mv[0] / 1024:.1f} GiB of the card when the {ceil_ / 1024:.1f} GiB ceiling was learned ({_age_text(ci[1])} ago), they hold {mv[1] / 1024:.1f} GiB now (a move of more than {OTHERS_MOVED_MIB} MiB: "
                    f"{const_label('OTHERS_MOVED_MIB')}): that ceiling is dropped and the room is measured again (MOE_CACHE_LEARN_ROOM=0 turns the learning off)")
                ceil_ = None
            elif pre and pre > ceil_ + NEAR_ROOM_MIB:      # critic F2: the desktop gave the room back (the counters show it now): do not plan against the stale ceiling, and forget it
                room_forget(CACHE_DIR, g[1])
                say(f"moe-cache: GPU room: the card has {pre / 1024:.1f} GiB of room now, more than the {ceil_ / 1024:.1f} GiB learned {_age_text(ci[1])} ago: that ceiling is dropped ({const_label('NEAR_ROOM_MIB')}; MOE_CACHE_LEARN_ROOM=0 turns the learning off)")
                ceil_ = None
        if others is None:
            say("moe-cache: GPU room: the other programs' GPU memory use could not be read (Windows counters, natively and through PowerShell): planning with llama-server's free figure as before")
            if ceil_ and ceil_ < driver - 256:
                a.room_gib = ceil_ / 1024
                a.room_fresh = False          # placement-1: a learned ceiling, not a fresh measurement
                say(f"moe-cache: GPU room: planning with {a.room_gib:.2f} GiB, the most an earlier start kept in dedicated memory before the card paged, learned {_age_text(ci[1])} ago (trusted for {const_label('ROOM_KEEP_S')} unless the room changes; `moe_cache.py room --reset` forgets it)")
            return
        a.room_used_gib = others / 1024
        REAL_ROOM["others_mib"] = others
        # critic N1-N3: the room is the smaller of (a) the card's size minus the others and (b) llama-server's free figure minus the others, then the growth reserve comes off the result.
        # (b) only when that figure does not already count the others (driver >= card - others); otherwise the driver's figure is taken as it is.
        by_card = total - others
        by_driver = room_by_driver(total, driver, others)          # LAUNCHER-1649: continuous in the others' use (no 1.3 GiB jump for 4 MiB)
        which = ("the card's size minus that" if by_card <= by_driver else "llama-server's own free figure minus that" if driver >= by_card
                 else "llama-server's own free figure as it is" if by_driver >= driver else "the card's size minus twice that, since llama-server's figure may or may not count it already")      # LAUNCHER-1649
        room = real_room_mib(min(by_card, by_driver), 0.0)     # the reserve off the smaller term; None when implausible (< 1 GiB)
        if room is None:
            say_once("room_implausible", f"moe-cache: GPU room: after the other programs' use and the reserve the card has under 1 GiB ({min(by_card, by_driver):.0f} MiB before the reserve), too little to plan with: the driver's own free figure ({driver:.0f} MiB) or a learned ceiling plans instead")
        if room:
            REAL_ROOM["room_mib"] = room
        why_ceil = bool(ceil_ and (room is None or ceil_ < room))
        if why_ceil:
            room = ceil_
        if room is None or room >= (driver - 256 if why_ceil else driver):
            return
        a.room_gib = room / 1024
        a.room_driver_mib = driver; a.room_total_mib = total; a.room_gpu = g          # LAUNCHER-1395 default: llama-server's own free figure and the card's size of THIS start
        a.room_fresh = not why_ceil          # placement-1 (Codex e2e23c66): MOE_CACHE_ROOM_RESERVE=single only on a fresh measurement (others' use + 300 MiB reserve), not a learned ceiling
        if why_ceil:
            say(f"moe-cache: GPU room: planning with {a.room_gib:.2f} GiB, the most an earlier start kept in dedicated memory before the card paged, learned {_age_text(ci[1])} ago (the desktop and other programs hold {others / 1024:.1f} GiB now; "
                f"trusted for {const_label('ROOM_KEEP_S')} unless the room changes; `moe_cache.py room` shows what was learned, `moe_cache.py room --reset` forgets it, MOE_CACHE_LEARN_ROOM=0 turns it off)")
            return
        # LAUNCHER-1480 (R22): said whenever the room replaces the driver's figure; with under 1 GiB held by others it was silent
        say(f"moe-cache: GPU room: planning with {a.room_gib:.2f} GiB, not llama-server's {driver / 1024:.2f} GiB (the desktop and other programs hold {others / 1024:.1f} GiB of the card's "
            f"{total / 1024:.1f} GiB{how}: {which}, minus a {ROOM_RESERVE_MIB} MiB reserve for their growth); --vram GiB sets it by hand")
    except Exception:
        pass


def gpu_memory_line(a, vram_user, machine):
    """LAUNCHER-1153 (release critic #5): ONE plain line saying which GPU memory figure the plan uses when no other line already said it (the Windows AMD / Intel path says it with llama-server's own figure):
    the user's --vram, nvidia-smi or the amdgpu sysfs (Linux and NVIDIA), or none (no GPU memory is read, the plan is made without one). Never raises."""
    try:
        if vram_user:
            say(f"moe-cache: GPU memory: planning with {float(vram_user):.1f} GiB, as you gave with --vram")
            return
        pr = getattr(a, "gpu_probe", None)
        f, fsrc = pr if pr else (machine.free_vram_bytes(), machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)       # the probe gpu_stage already made
        if f:
            src = {"nvidia-smi-free": "nvidia-smi (memory.free)", "nvidia-smi": "nvidia-smi (total - used)", "amd-sysfs": "the AMD GPU's sysfs (mem_info_vram_total - used)"}.get(fsrc, "nvidia-smi or the AMD GPU's sysfs")      # LAUNCHER-1519 (R19): the source, not both
            say(f"moe-cache: GPU memory: planning with {f / 2**30:.1f} GiB free (read now from {src}; --vram GiB sets it by hand)")
        else:
            say("moe-cache: GPU memory: no figure could be read (no NVIDIA GPU through nvidia-smi, no AMD GPU through sysfs" + ("; " + a.gpu_why if getattr(a, "gpu_why", "") else "") + "): planning without GPU memory; --vram GiB sets it by hand")
    except Exception:
        pass


def gpu_stage(a, ls, win, machine, extra=None):
    """ENGINE-029, stage "GPU facts": which GPU llama-server will use and how much of its memory is free. On Windows with an AMD or Intel GPU nothing else answers, so --list-devices does (an integrated GPU plans without dedicated VRAM; Vulkan allocations are charged to the free commit). Sets a.vram when it found the figure. Returns (the --vram the user gave, the device listing or None, the picked GPU or None)."""
    vram_user = a.vram
    said_gpu = False
    REAL_ROOM.clear()               # LAUNCHER-1131: no state of an earlier plan in this process (the control page plans many times)
    listing = machine.list_devices(ls) if win else None
    gpu = machine.pick_gpu_full(listing) if win else None
    if win and not a.vram and not machine.nvidia_reports():
        # the planner reads free VRAM from nvidia-smi or Linux sysfs; on Windows with an AMD or Intel GPU neither answers and it would plan without a GPU
        # (nvidia-smi.exe can stay installed after an NVIDIA card is gone: seen on the desktop PC)
        g = gpu
        ded = dedicated_vram_of(g[1], machine.win_dedicated_vram()) if g else None
        if g and ded is not None and ded < 2**30:
            # an integrated GPU (the Claw's Arc 140V, Ryzen APUs): Vulkan's "free" is shared system RAM, which the cache also counts;
            # plan with the dedicated carve-out only, as Linux does (planner/plan.py amd_free)
            say(f"moe-cache: GPU {g[1]} ({g[0]}) is integrated ({ded / 2**20:.0f} MiB of its own memory): planning without dedicated VRAM")
            said_gpu = True
            g = None
        if g and g[2] > 0:
            a.vram = f"{g[2] / 1024:.2f}"
            a.vram_mib = g[2]          # the exact figure the list gave (L-D: the 6 GB stock-row cutoff is compared on it, not on the 2-decimal GiB text)
            say(f"moe-cache: GPU {g[1]} ({g[0]}): {a.vram} GiB free (llama-server --list-devices; --vram GiB to override)")
            said_gpu = True
            real_room_stage(a, g, machine)
            if REAL_ROOM.get("device"):
                REAL_ROOM["ls"] = ls          # the llama-server binary a measurement belongs to (planner/real_room.py exe_ident)
            # (Vulkan's GPU allocations are charged to Windows commit on AMD / Intel drivers: commit_stage estimates the whole server after the plan; LAUNCHER-991
            # replaced the old cap of the GPU plan, free commit minus a fixed 4 GiB, which ignored the KV cache and the compute buffers)
    a.vram_from_list = False
    a.gpu_probe = None
    a.gpu_why = ""
    if not win and not a.vram and not getattr(a, "cpu_only", False):
        # LAUNCHER-1519: Linux with no nvidia-smi and no readable amdgpu sysfs (a ROCm / HIP build in a container or on a driver without sysfs memory files, Intel Arc, a non-AMD
        # Vulkan card) planned every expert layer on the CPU. The server's own device list names the card and its free memory for every backend, so it answers here too, but only
        # when it is unambiguous which card the server will use: ONE discrete GPU listed and no --device / --main-gpu / --split-mode / --tensor-split given (critic ea87ab03).
        try:
            f = machine.free_vram_bytes()                        # ONE probe: the figure and its source are used below by the plan line too
            a.gpu_probe = (f, machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)
            if not f:
                pinned = gpu_pinned(extra)
                lst = None if pinned else (machine.list_devices_stdout(ls) if hasattr(machine, "list_devices_stdout") else machine.list_devices(ls))      # LAUNCHER-1519 (critic 4547f36d L-A): device rows are on stdout; an indented `word: text` line of the driver's stderr is not a device
                # every device the list names counts, whether or not its memory figures are usable (critic 5d329e56: a second card with a missing or impossible figure was not counted)
                # llama.cpp prints rows while it queries each device's memory (arg.cpp), so a probe that died after one row looks like a complete one-card list: only exit code 0 counts
                # here (the LAUNCHER-1471 crash-at-exit case stays valid for the other callers). Every row under the header is a GPU unless its name says integrated, whatever its backend
                # prefix is (an unknown one such as GPUOpenCL0 counts), and a CPU row is not a GPU.
                # only the rows under the "Available devices:" header (not other indented `word: text` lines of the probe's output); an ACCEL backend (BLAS, ZenDNN, zDNN, AMX) lists 0 MiB and is no GPU;
                # an RPC device (`RPC[host:port]`) is a GPU on another machine and counts
                sect = re.split(r"^Available devices:[ \t]*\r?$", lst or "", maxsplit=1, flags=re.M)
                named = [d for d in re.findall(r"^[ \t]+(\S+?): (.+?)(?: \(\d+ MiB, \d+ MiB free\))?[ \t]*$", sect[1] if len(sect) > 1 else "", re.M)
                         if not re.match(r"(?i)(cpu|blas|zendnn|zdnn|amx)\d*$", d[0])]
                real = [d for d in named if not is_igpu_name(d[1].strip())]
                if lst and _LIST_DEVICES_RC.get(ls, 0) != 0:
                    lst = None
                    a.gpu_why = "the server's device probe did not exit cleanly: its list is not trusted"
                if a.gpu_why:
                    pass
                elif pinned:
                    a.gpu_why = "a GPU was chosen or added with --device / --main-gpu / --split-mode / --tensor-split / --rpc, or LLAMA_ARG_DEVICE / LLAMA_ARG_MAIN_GPU / LLAMA_ARG_SPLIT_MODE / LLAMA_ARG_TENSOR_SPLIT / LLAMA_ARG_RPC: not guessed from the device list"
                elif not lst:
                    a.gpu_why = "the server's device list could not be read"
                elif len(real) > 1:
                    a.gpu_why = f"the server's device list names {len(real)} discrete GPUs: which one it uses is not guessed"
                elif len(real) == 1:
                    g = machine.pick_gpu_full(lst)
                    if g and g[2] > 0 and g[3] > 0 and not is_igpu_name(g[1]) and g[1].strip() == real[0][1].strip():     # an integrated GPU lists shared system RAM as its memory: not counted, as on Windows
                        listing, gpu = lst, g
                        a.vram = f"{g[2] / 1024:.2f}"
                        a.vram_mib = g[2]          # the exact figure the list gave (L-D: the 6 GB stock-row cutoff is compared on it, not on the 2-decimal GiB text)
                        a.vram_from_list = True
                        say(f"moe-cache: GPU {g[1]} ({g[0]}): {a.vram} GiB free (read from the server's --list-devices: no nvidia-smi and no amdgpu sysfs figure on this machine; --vram GiB to override)")
                        said_gpu = True
                    else:
                        if g and g[2] == 0 and g[3] > 0 and not is_igpu_name(g[1]):
                            a.gpu_why = f"the one discrete GPU in the server's device list ({g[1]}) reports 0 MiB free of {g[3]} MiB right now: no usable memory figure to plan with (free some GPU memory and start again, or --vram GiB)"      # LAUNCHER-1514 F2': 0 free is said as 0 free, not as 'no figure'
                        else:
                            a.gpu_why = "the one discrete GPU in the server's device list has no usable memory figure"
                else:
                    a.gpu_why = "the server's device list has no discrete GPU"
        except Exception:
            pass
    if not said_gpu and not getattr(a, "cpu_only", False):
        gpu_memory_line(a, vram_user, machine)         # LAUNCHER-1153: which GPU memory figure the plan uses, on NVIDIA and Linux too
    return vram_user, listing, gpu


def dense_fit_free(a, machine):
    """(free GPU bytes, gap in GiB) for the dense fit estimate: --vram or the figure llama-server's own --list-devices gave (Windows AMD / Intel; no gap) else nvidia-smi / sysfs
    (SMI_GAP_GIB too high, see planner/gguf_plan.py); (None, 0) without a GPU figure."""
    try:
        planner_path()
        from gguf_plan import smi_gap_gib
        if a.vram:
            room = getattr(a, "room_gib", None)           # LAUNCHER-1133: the room the card really gives (gpu_stage; never set for the user's own --vram)
            return (min(float(a.vram), room) if room else float(a.vram)) * 2**30, 0.0
        f = machine.free_vram_bytes()
        return (f, smi_gap_gib(machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)) if f else (None, 0.0)
    except Exception:
        return None, 0.0


LLAMA_SYSTEM_CONFIG = None      # tests point this at a file; None = the pinned server's own system path


def llama_config_ini_paths(env):
    """The config files the pinned llama-server applies before env and CLI (common/arg.cpp common_params_apply_system_config): system-wide, then user-level."""
    paths = []
    if LLAMA_SYSTEM_CONFIG is not None:
        paths.append(LLAMA_SYSTEM_CONFIG)
    elif os.name == "nt":
        if env.get("PROGRAMDATA"):
            paths.append(os.path.join(env["PROGRAMDATA"], "llama.cpp", "config.ini"))
    else:
        paths.append("/etc/llama.cpp/config.ini")
    if os.name == "nt":
        base = env.get("APPDATA")
    else:
        base = env.get("XDG_CONFIG_HOME") or (os.path.join(env.get("HOME") or os.path.expanduser("~"), ".config"))
    if base:
        paths.append(os.path.join(base, "llama.cpp", "config.ini"))
    return paths


_SPEC_OPT_KEYS = {
    "spec-type": ("spec-type", "LLAMA_ARG_SPEC_TYPE"),
    "model": ("spec-draft-model", "md", "model-draft", "LLAMA_ARG_SPEC_DRAFT_MODEL"),
    "hf": ("spec-draft-hf", "hfd", "hfrd", "hf-repo-draft", "LLAMA_ARG_SPEC_DRAFT_HF_REPO"),
    "draft_ub": ("spec-draft-n-ubatch", "LLAMA_ARG_SPEC_DRAFT_N_UBATCH"),
}


def parse_llama_ini(text):
    """The pinned server's config.ini parser (common/preset.cpp parse_ini_from_file): {section: {key: value}}. Lines before any header belong to `default`; a header
    resets that section; a repeated key keeps its LAST value; a value ends at the first `;` or `#` (no whitespace needed before it), trailing blanks dropped (critic fda6e34e L3)."""
    out, sec = {"default": {}}, "default"
    for ln in text.splitlines():
        s = ln.strip(" \t")
        if not s or s[0] in ";#":
            continue
        if s[0] == "[" and "]" in s:
            sec = s[1:s.index("]")].lstrip(" \t")      # the server skips blanks after "[" and keeps the ones before "]"
            out[sec] = {}
            continue
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[sec][k.strip(" \t")] = re.split(r"[;#]", v, 1)[0].strip(" \t")
    return out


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
        ms = [measured_need(model, ctx, rung, pub, swa_full, n_seq, **spec_kw) for rung in rungs]      # LAUNCHER-1131: what an earlier load of this exact plan needed


        def sized(i):
            # LAUNCHER-1487 (critic N1): ONE decision for the plan that runs. The default plan (-np 4, -ub 512 or the user's) is sized first, exactly as dense_spill_stage sizes it; only
            # when that does not fit and the rule would run (rule=True), the -np 1 -ub 256 plan is sized (its own measured record, keyed on -ub 256) and the fit says one_slot.
            f4 = dense_gpu_fit(model, ctx, free, kvs[i], m, gap, fixed, skip_mtp, ms[i], ub=pub, swa_full=swa_full, n_seq=n_seq, **spec_kw)
            if not rule or not f4 or f4["fits"]:
                return f4
            # Opus critic of 8d355ee9 (HIGH): the KV ladder is sized with the memory-saving -ub 256 plan, as before -ub 1024 existed (the KV pick is unchanged). The 128k rule takes -ub 1024
            # only in dense_spill_stage, and only when the plan spills even at -ub 256 (dense_spill_pick_ub): a plan that fits at 256 must not be moved to 1024 (it would spill 0.41 GiB).
            rub = DENSE_SPILL_UB
            f1 = dense_gpu_fit(model, ctx, free, kvs[i], m, gap, fixed, skip_mtp, measured_need(model, ctx, rungs[i], rub, swa_full, 1, **spec_kw), True, dense_spill_ub_saves(rub),
                               ub=rub, swa_full=swa_full, **spec_kw)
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
                            "per-layer embedding table into RAM at start (LAUNCHER-1010)")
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


def load_mode_cache_none(a, cmd, extra, machine, model, cram):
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
            + (f"; the plugin's own plan won on our PC only up to {ENGPICK_MAX_RATIO:g}x the CPU layers (7 vs 4, LAUNCHER-1675), this one is "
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
    if getattr(a, "exact", False) or getattr(a, "no_vk_pipeline_cache", False):
        say("moe-cache: Vulkan pipeline cache: off (" + ("--exact" if getattr(a, "exact", False) else "--no-vk-pipeline-cache") + "): llama.cpp compiles its GPU pipelines again in the first request of each start")
        return None
    d = vk_pipeline_cache_dir(windows=windows)
    why = vk_pipeline_cache_private_dir(d, windows=windows, make=not dry)
    if why:
        say(f"moe-cache: Vulkan pipeline cache: off ({why}); llama.cpp compiles its GPU pipelines again in the first request of each start")
        return None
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
                "the RAM limit; the plugin prints its decision (built, not measured at this version: LAUNCHER-1396); MOE_CACHE_PREFETCH_EXPERTS=0 turns it off; --exact passes 0 unless you set "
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
            else "RAM available now minus the reserve for your programs, at least max(4 GiB, the cache size); LAUNCHER-1249, passed to the plugin" if limit_env[0] is not None
            else "physical RAM minus max(4 GiB, 12.5 %)") + "; --max-ram GB changes it)")
        if a.ram and float(a.ram) * 1e9 > cap:
            say(f"moe-cache: --ram {a.ram} GB is above the memory cap: the cap ({cap / 1e9:.1f} GB) wins", err=True)
    return load, method, gcache, env, cap


def approx_stage(a, model):
    """QUALITY-970, stage "approximate tier": --approx safe|careful|aggressive turns on a group of the switches below (bin/moe_cache_approx.py): a.fast, the 8-bit KV cache
    (a.approx_kv) and the model's own MTP drafting (a.approx_spec). Off unless asked. Your own --fast wins; --exact and --stock refuse. Sets a.approx_info (the control page and --plan-json show it)."""
    a.approx_kv = a.approx_spec = False
    a.approx_info = None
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
            say("moe-cache: MTP on (dense): the GPU fit of this model is not known here, so the per-machine forecast cannot weigh it (LAUNCHER-1641); --no-mtp turns it off")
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
        say(f"moe-cache: MTP: not decided by the per-machine rule (LAUNCHER-1641): under {MTP_RULE_DENSE_RAM * 100:.0f} % of the model runs from system RAM without MTP; "
            "the forecast from our PC's and an outside tester's constants is used")
        say(mtp_forecast_line(fc, ctx, True))
    a.mtp_forecast = fc
    if fc["on"]:
        return mtp_list
    extra[:] = mtp_strip(extra, list(mtp_list))
    return MtpArgs()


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
                    if not (k8v4_on and mixed["fits"]) and not q4_on:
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
            say("moe-cache: MTP: not decided by the per-machine rule (LAUNCHER-1641): " + (fc["parts"] if not t_off or tuned.get("gpu_cache_mib") or t_off.get("gpu_cache_mib")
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
            "scales, ENGINE-1652); the output stays as without --fast")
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
    if (ncmoe_user or "").isdigit() and tuned and not no_vram and gcache == "off" and mtp_in_args(extra) and int(ncmoe_user) < int(tuned["n_cpu_moe"]) < 999:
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


def ls_build_cached(ls):
    """ls_build, asked once per llama-server path (it runs `--version`, up to 20 s)."""
    if ls not in _LS_BUILD:
        _LS_BUILD[ls] = ls_build(ls)
        note = ls_build_note(ls) if ls in _LS_BUILD_SRC else ""
        if note:            # critic b0985538 L4: said once for the server this start uses, so every rule that reads the number (looped -ub, LOOP_FIT, hybrid CUDA) has its source
            b = _LS_BUILD[ls]
            say(f"moe-cache: llama-server build {'b' + str(b) if b else 'unknown'}{note}")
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
            "the executor never applies them, so the expert layers it computes give wrong answers with this plugin build (ENGINE-1652); unset it")


def exec_guard_line(unknown=False):
    """The executor's own line, when the block is not part of it (your MOE_CACHE_GPU_MIN_TOKENS, or --cpu-only: E1, E3)."""
    why = ("this model's tensor table could not be read, so whether its experts carry per-expert scales is unknown: off to be safe"
           if unknown else "its experts carry per-expert scales, which the executor never applies")
    return (f"moe-cache: the plugin's CPU executor is off for this model (MOE_CACHE_EXEC=0): {why} (ENGINE-1652); llama.cpp's own CPU kernels compute "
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
           "is unknown: off to be safe (ENGINE-1652)") if unknown else \
          "its experts carry per-expert scales, which this plugin build reads wrongly on the GPU (ENGINE-1652)"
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
            "on which this plugin build gives wrong answers (ENGINE-1652); unset it, or set MOE_CACHE_GPU_PACK=0 as well")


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
        if gcmib and int(gcmib) < 512:
            say(f"moe-cache: --gpu-cache: only {gcmib} MiB of VRAM would be left, using the planner's static GPU layers"); gcmib = ""
        if not gcmib:
            ncmoe = static                # "using the planner's static GPU layers": the placement's own answer
        if gcmib:
            ncmoe = "999"; extra += ["--moe-cache-mib", gcmib]; env.append(("MOE_CACHE_GPU_CACHE", "1")); LAUNCHER_CACHE[0] = True
            say(f"moe-cache: GPU expert cache of {gcmib} MiB; " + ("llama.cpp keeps the hottest experts on the GPU" if stock else "all experts are managed by the plugin (RAM) and the hottest ones are computed on the GPU"))
    if a.hybrid and ncmoe != "0":
        ncmoe = "999"; env.append(("MOE_CACHE_HYBRID", os.environ.get("MOE_CACHE_HYBRID", "auto")))
        say("moe-cache: --hybrid (experimental): the most used experts are computed on the GPU from a bank, the rest on the CPU in parallel (output no longer identical to stock)")
        if not os.path.isfile(profile):
            say(f"moe-cache: --hybrid: no usage profile yet ({profile}): the bank is chosen from it, so this first session runs without one")
    return ncmoe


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
                            "bigger than its cache; LAUNCHER-1473)", err=True)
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
    ck = ckpt[0] if (ckpt and a.agent and not ck_off) else 0
    # critic 2eac1dfd C4: the plan file shows the reserve (setting ckpt_reserve_mib), on or off and why
    a.ckpt_reserve_row = (None if stock else (ck, "constant", f"{ckpt[1]} checkpoints of about {ckpt[2]:.0f} MiB at this context, from the model's header (agent mode; LAUNCHER-1650)") if ck
                          else (0, "user", f"{ck_off}: agent mode keeps its old 1 GiB") if (ckpt and a.agent and ck_off)
                          else (0, "constant", "not agent mode: llama-server's checkpoints are not reserved (critic d76e9601 N1)") if ckpt
                          else (0, "constant", "no checkpoint size for this model (no window layers or recurrent state in its header)"))
    if ckpt and a.agent and ck_off and not stock:          # LAUNCHER-1650 (rule 6): the reserve's own off flag
        say(f"moe-cache: context checkpoints: no host RAM kept free for them ({ck_off}): agent mode keeps its old 1 GiB; up to {ckpt[1]} checkpoints "
            f"of about {ckpt[2]:.0f} MiB each ({ckpt[0] / 1024:.2f} GiB) can then shrink the expert cache as they grow")
    if ck and not stock:
        a.ckpt_reserve = ckpt
        say(f"moe-cache: context checkpoints: up to {ckpt[1]} per conversation, about {ckpt[2]:.0f} MiB each at this context (the model's "
            f"window layers and recurrent state, from its header): {ck / 1024:.2f} GiB of host RAM kept free for them before the expert cache is sized "
            f"(they grow inside the same memory limit; LAUNCHER-1650). -- --ctx-checkpoints N changes how many")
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
        r = dense_ffn_split(model, ctx, free, kv_q8=kv_q8, margin_gib=margin, free_source=(None if a.vram else (machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)), why=why)
    except Exception as e:
        say(f"moe-cache: dense model: no FFN-in-RAM placement, llama.cpp's --fit places the layers ({type(e).__name__}: {e})")       # R22: never a silent skip
        return None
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
        return f"blk\\.({layers})\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
    layers = "|".join(str(i) for i in range(r["first_layer"], r["n_layers"]))
    say(f"moe-cache: dense model: attention, the KV cache and the other weights stay on the GPU; the FFN weights of layers {r['first_layer']}-{r['n_layers'] - 1} ({r['n_off']} of {r['n_layers']}, "
        f"{r.get('off_gib', r['n_off'] * r['ffn_gib']):.1f} GiB) stay in RAM (-ot; the model plus a {ctx}-token KV cache needs {r['need_gib']:.1f} GiB, the GPU has {r['free_gib']:.1f}). "
        "A plain layer split would run the attention of the RAM layers on the CPU: far slower in long chats. --no-ffn-ram turns this off")
    return f"blk\\.({layers})\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"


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
        if ot:
            cmd += ["-ot", ot]
            EXPECT_CPU_WORK[0], LOAD_NONE_BY_RULE[0] = True, False     # LAUNCHER-1234 row 18: module globals, a plan returning here must not read the previous plan's values
            return cmd, extra
        del cmd[cmd.index("-ngl"):cmd.index("-ngl") + 2]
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
    if method == "none (stock)" and not dense and LAUNCHER_CACHE[0] and getattr(a, "cuda_listing", False) and "--load-mode" in cmd:
        why = load_mode_cache_none(a, cmd, extra, machine, model, arg_after(extra, "--cache-ram", "-cram"))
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
NGRAM_USER_PREFIX = ("--spec-", "--spec_", "--draft", "--model-draft", "-md", "-hfd", "--hf-repo-draft", "-hfrd", "--lookup-cache", "-lcs", "-lcd", "-ctkd", "-ctvd", "-devd", "--device-draft", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft")
NGRAM_EMBED_FLAGS = ("--embedding", "--embeddings", "--rerank", "--reranking", "--pooling")


def ngram_user_spec(extra, env=None):
    """The reason (text) when speculation or a draft model is set by the user's own arguments, LLAMA_ARG_* variables or a config.ini (any --spec* / --draft* / -md / -hfd / --lookup-cache* spelling,
    `=` forms too: plan review F7), else None. The MTP flags the launcher itself added are the caller's to tell apart (mtp_in_args)."""
    e = os.environ if env is None else env
    for x in [str(t) for t in extra]:
        if x.startswith(NGRAM_USER_PREFIX):
            return f"your own {x.split('=', 1)[0]}"
    for k in e:
        if k.startswith(("LLAMA_ARG_SPEC", "LLAMA_ARG_DRAFT", "LLAMA_ARG_LOOKUP", "LLAMA_ARG_MODEL_DRAFT", "LLAMA_ARG_HFD", "LLAMA_ARG_HF_REPO_DRAFT")) and (e.get(k) or "").strip():
            return f"your own {k}"
    if config_ini_spec_types(e):
        return "a spec-type in your config.ini"
    try:                    # critic L2: any speculation / draft key of a config.ini (draft-max, model-draft, hf-repo-draft, lookup-cache ...), not only spec-type
        for path in llama_config_ini_paths(e):
            try:
                ini = parse_llama_ini(open(path, encoding="utf-8", errors="replace").read())
            except OSError:
                continue
            for sec in ("*", "default"):
                for k, v in (ini.get(sec) or {}).items():
                    if str(v).strip() and str(k).lstrip("-").replace("_", "-").startswith(("spec-", "draft", "model-draft", "hf-repo-draft", "hfd", "md", "lookup-cache", "ctkd", "ctvd")):
                        return f"your config.ini ({k})"
    except Exception:
        pass
    return None


def ngram_decide(want, f):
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
                       + ("; your --spec-type wins over --ngram (one speculation setting at a time)" if asked else "")), True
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
                      + "--no-ngram turns it off"), True
    return True, (f"moe-cache: n-gram drafting on ({' '.join(NGRAM_ARGS)}): copies runs of tokens already in the prompt or the answer and lets the model check them; "
                  f"{NGRAM_MEASURED}; --no-ngram or MOE_CACHE_NGRAM=0 turns it off"), True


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
                say(f"moe-cache: MTP off because you asked for {src} (one speculative drafting at a time; --mtp instead of --ngram keeps MTP)", err=True)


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
            say(a.ngram_why, err=True)          # DEFAULTS-1703 (compact-1 F2): every start says it
        return []
    try:
        planner_path()
        from gguf_plan import ngram_header_facts, ngram_gib_per_slot
        h = ngram_header_facts(model)
    except Exception as e:
        a.ngram_why = f"moe-cache: n-gram drafting off: the model header could not be read ({e or type(e).__name__})"
        if not quiet:
            say(a.ngram_why, err=True)          # DEFAULTS-1703 (compact-1 F2)
        return []
    mtp_on = bool(mtp_in_args(extra))
    own = None if mtp_on else ngram_user_spec(extra)
    np_arg = arg_after(extra, "-np", "--parallel") or os.environ.get("LLAMA_ARG_N_PARALLEL")
    try:
        _dense = bool(is_dense_model(model))
    except Exception:
        _dense = False
    f = {"exact": exact, "stock": bool(getattr(a, "stock", False)), "agent": bool(getattr(a, "agent", False) or getattr(a, "project", None)), "env": os.environ.get("MOE_CACHE_NGRAM", ""), "user_spec": own, "mtp_on": mtp_on, "arch": h["arch"], "recurrent": h["recurrent"],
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
                say(a.ngram_why, err=True)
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
        say(why, err=not on)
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


def handover_switch():
    """-> (asked, off): MOE_CACHE_HANDOVER=1 asks for it where the scope holds, 0 turns it off; junk is said and ignored."""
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
HANDOVER_NVIDIA_WHY = ("the picked GPU is an NVIDIA card on Vulkan: the server hung at its first request with the hand-over on, on our one test laptop (ENGINE-1673: RTX 4060, "
                       "Linux, NVIDIA driver 620.85, Qwen4-35B-A3B UD-IQ3_XXS at 64k: 7 of 8 starts hung with it on, 4 of them knob-screen arms; 6 of 6 answered with it off). "
                       "Other NVIDIA drivers and Windows are not tested either way. Off until that is fixed; MOE_CACHE_HANDOVER=1 turns it on anyway")


def handover_vendor_why(a):
    """ENGINE-1673 (rule 8 guard): the hand-over default stays off on an NVIDIA card on Vulkan, or None. Not applied when MOE_CACHE_HANDOVER=1 asks for it (handover_stage)."""
    gpu = getattr(a, "ho_gpu", None)
    if gpu and str(gpu[0]).startswith("Vulkan") and HANDOVER_NVIDIA_RE.search(str(gpu[1])):
        return HANDOVER_NVIDIA_WHY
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
        a.handover_why = "MOE_CACHE_HANDOVER=0" if off else "off by default (opt-in with MOE_CACHE_HANDOVER=1)"
        return cmd
    try:
        why = handover_scope_why(a, cmd, ctx, ls, machine, user_argv)
        if not asked and (not why or why == HANDOVER_NO_PROBE_WHY):
            why = handover_vendor_why(a) or why   # ENGINE-1673: checked last, so a start that is off for another reason says that one (phase A skips the probe for this card, so 'no device probe result' is the guard's)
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
        f"leave about {after:.1f} GiB spilled (planner estimate, not measured on this run); GPU weights {fit['model_gib']:.1f} GiB = file minus token embedding {fit['host_side_gib']:.1f} GiB (kept on the CPU)"
        + (f" minus MTP {fit['mtp_skipped_gib']:.1f} GiB (not loaded while MTP is off)" if fit['mtp_skipped_gib'] > 0 else "") + (f"; -ub {rub} at 128k: PC 27B UD-IQ4_XS, forecast n=2 per arm: prompt +25 %, decode -4 %, whole conversation 16 % shorter; the owner chose it knowing decode loses 4 %; MOE_CACHE_DENSE_SPILL_RULE=0 turns the rule off" if rub == DENSE_SPILL_UB_128K else "; rule tried on our test PC (27B UD-IQ4_XS, 128k); no speed figure is claimed"))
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
            out.append(f"{c.id} ({r['source']})")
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
    if ag and not getattr(a, "exact", False) and not _ho_off and (_ho_asked or (HANDOVER_DEFAULT_ON and not handover_kit_why(ls) and not handover_vendor_why(a))) and not user_vk and not os.environ.get("GGML_SCHED_HANDOVER", "").strip():      # DEFAULTS-1613: the default probes only a kit that has the hand-over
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
    if a.project and not dry:
        write_server_id(slotdir, model, ctx, cmd)        # after the long-prompt stage: the KV types in cmd are final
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
            if not new:
                say(f"moe-cache: llama-server ran out of GPU memory while loading ({what}): free some GPU memory (a game or browser may have taken it), or use a smaller --ctx / -ub / --gpu-margin", err=True)
                return None
            say("moe-cache: llama-server ran out of GPU memory while loading (another program took some after the plan" + (f", now {raw[0] / 2**30:.1f} GiB free" + (f", {free / 2**30:.1f} GiB of it for the model after the vision projector or MTP head file" if plan.mm_bytes else "") if raw and raw[0] else "") + f"): trying again once with {what} " + ("" if a.gpu_margin is not None else f" (it keeps a fixed {margin:.2f} GiB margin: a value from our test PC, not measured on this machine; --gpu-margin sets it)"))
            return new
        if ncmoe_user is not None or "--n-cpu-moe" not in cmd:
            say("moe-cache: llama-server ran out of GPU memory while loading: free some GPU memory, or give a larger --n-cpu-moe / smaller -ub / --gpu-margin", err=True)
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


def main():
    restore_sigint()
    cmds = {"room": room_cmd, "server": server, "pick": pick_cmd, "check": check, "doctor": check, "learn": learn, "project": project, "connect": connect, "key": key_cmd, "on-demand": on_demand_cmd, "diffusion": diffusion, "pack": pack_cmd, "update": update_cmd}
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
