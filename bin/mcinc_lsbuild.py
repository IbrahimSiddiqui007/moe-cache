# mcinc_lsbuild: part of bin/moe_cache.py (llama-server discovery, build id, patches, plugin loading, ldd, pick_lib; CLEANUP-1697 P4), run into its globals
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


LS_VERSION_CACHE_MAX = 32       # entries kept in <cache>/ls_version_v1.json (one per llama-server file seen)


def ls_version_text(ls):
    """`llama-server --version` (stdout + stderr), kept on disk per file (LAUNCHER-1752: the spawn took 236 ms of a ~1 s dry run on the laptop, 12-25).
    The key is (absolute path, size, mtime_ns): a rebuilt or replaced binary is asked again. Only a run that exited 0 with text is kept.
    MOE_CACHE_LS_VERSION_CACHE=0 asks llama-server every time. A cache file that cannot be read or written is ignored (the answer is the same, only slower)."""
    key = None
    if os.environ.get("MOE_CACHE_LS_VERSION_CACHE", "1").strip() != "0":
        try:
            st = os.stat(ls)
            key = (os.path.abspath(ls), st.st_size, st.st_mtime_ns)
        except OSError:
            key = None
    path = os.path.join(CACHE_DIR, "ls_version_v1.json")
    if key:
        try:
            with open(path, encoding="utf-8") as f:
                hit = json.load(f).get(key[0])
            if isinstance(hit, list) and len(hit) == 3 and hit[0] == key[1] and hit[1] == key[2] and isinstance(hit[2], str):
                return hit[2]
        except (OSError, ValueError, AttributeError):
            pass
    try:
        r = subprocess.run([probe_prog(ls), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, cwd=tool_dir(ls))
        text = (r.stdout or "") + (r.stderr or "")
    except Exception:
        return ""
    if key and getattr(r, "returncode", 1) == 0 and text.strip():
        try:
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                d = d if isinstance(d, dict) else {}
            except (OSError, ValueError):
                d = {}
            d.pop(key[0], None)
            d[key[0]] = [key[1], key[2], text]
            while len(d) > LS_VERSION_CACHE_MAX:
                d.pop(next(iter(d)))
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f)
            os.replace(tmp, path)
        except OSError:
            pass
    return text


def ls_build(ls, use_env=True):
    """llama-server's build number, None when unknown. Sources, in order (LAUNCHER-1646 + critic b0985538: an unusable or short number no longer means 'oldest'):
    MOE_CACHE_LS_BUILD=N (you name it; use_env=False for the ranking of several servers, which it would flatten); the commit in `--version` when it is a pin CI built
    (KNOWN_LLAMA_COMMITS: it wins over a number that disagrees, a shallow clone counts only the commits it has); the `--version` number ('version: 1.1.0-dev (build 11669,
    commit ...)' or the old 'version: 4567 (abc)') when it is at least LS_BUILD_MIN; the kit's note next to it (PATCHES-moe-cache.txt, 'llama.cpp b13565 + ...').
    Disagreements between them are kept, with the source, for the start line (ls_build_note)."""
    reported, commit = None, None
    text = ls_version_text(ls)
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
    sys.path[:] = [p] + [_e for _e in sys.path if _e != p]  # own folder FIRST, no duplicate (LAUNCHER-1903: a host with the cwd ahead must not reach a planted sibling)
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
    res = (run or subprocess.run)([probe_prog(ls), "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, cwd=tool_dir(ls))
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


def nvidia_driver_present():
    """ENGINE-1863 round 3: the NVIDIA proprietary driver is loaded (the plugin makes the same check). A probe of its own so tests fix the answer
    (Machine.nvidia_driver, tests/launch_plan_test.py fake_machine): plans must not depend on the machine the tests run on."""
    return os.path.exists("/proc/driver/nvidia/version")


def exit_preload(load, lib, *, exact=False, environ=None, nvidia=None, windows=None):
    """ENGINE-1863 round 3: the load environment with libmoe-cache-exit.so on LD_PRELOAD, and a line to print (or None).
    That library wraps __libc_start_main, so the process leaves right after main returns (the plugin's teardown, then the llama.cpp log drain, then _exit)
    instead of going through the library destructors, where the NVIDIA driver can abort llama-server at exit. It is preloaded in BOTH load modes: in path
    mode (GGML_BACKEND_PATH) ggml dlopen()s the plugin with RTLD_LOCAL, so a wrapper inside the plugin is never called.
      - Windows: (load, None). --exact, MOE_CACHE_FAST_EXIT=0 (or no / false) or no NVIDIA driver: no exit library; in preload mode your own
        LD_PRELOAD is still kept after the plugin (critic de6b9feb N1: the same command line keeps it on every machine);
      - the library is not a file next to the plugin: (load, a line saying so) - the plugin keeps its weaker on_exit form, which can still abort at exit;
      - else the LD_PRELOAD pair of `load` is replaced (or added): the entry `load` already carries (preload mode: the plugin), then your own LD_PRELOAD
        from `environ` (kept, not replaced), then the exit library; no duplicates, empty parts dropped; every other pair keeps its place.
    environ defaults to os.environ; nvidia to nvidia_driver_present() (plugin_load_env passes Machine.nvidia_driver()); windows to this machine's."""
    environ = os.environ if environ is None else environ
    if windows is None:
        windows = WINDOWS
    if nvidia is None:
        nvidia = nvidia_driver_present()
    if windows:
        return load, None
    line, ex = None, None
    if not (exact or (environ.get("MOE_CACHE_FAST_EXIT") or "")[:1] in ("0", "n", "N", "f", "F") or not nvidia):
        d = os.path.dirname(lib)
        ex = os.path.join(d, "libmoe-cache-exit.so")
        if not os.path.isfile(ex):
            ex, line = None, (f"moe-cache: libmoe-cache-exit.so not found next to the plugin ({d}): the NVIDIA exit-abort guard uses its weaker on_exit form, "
                              "which can still abort at exit (ENGINE-1863)")
    has_pre = any(k == "LD_PRELOAD" for k, _ in load)
    if ex is None and not has_pre:
        return load, line           # path mode, nothing to add: your own LD_PRELOAD is inherited as it is
    # critic de6b9feb N1: your own LD_PRELOAD is kept on every machine (preload mode used to replace it with the plugin), not only with the driver
    parts = [p for k, v in load if k == "LD_PRELOAD" for p in v.split(":")]
    parts += (environ.get("LD_PRELOAD") or "").split(":")
    if ex is not None:
        parts.append(ex)
    seen, keep = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            keep.append(p)
    value = ":".join(keep)
    out, replaced = [], False
    for k, v in load:
        if k != "LD_PRELOAD":
            out.append((k, v))
        elif not replaced:
            out.append((k, value))
            replaced = True
    if not replaced:
        out.append(("LD_PRELOAD", value))
    return out, line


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
