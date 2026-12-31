"""njae migrate (LAUNCHER-1946): a report of the old names, nothing is written. `njae migrate --help` prints the details (DOC below)."""
import json
import os
import re
import shutil
import sys

import njae_env

OLD = "moe-cache"
OLDE = "MOE_CACHE_"
DOC = """njae migrate: a report, nothing is written. It finds the old @OLD@ names in the places njae set up on this machine and, with
--dir, in a project of yours, and shows each hit as  file:line  old -> new  with a class:
  SAFE   a command word that is the first word of a command in a shell script (.sh .bash .zsh .ps1 .bat .cmd) and this machine has the njae command: replace it by hand or
         with sed; the old command keeps working too.
  CHECK  a name that could be changed, but only you know what else reads it (an environment name another machine or an older install reads, a compose or CI file, a path,
         a call of moe_cache.py, a name an agent looks up): look at it, then decide.
  STAYS  a name that is data and must not change (the connect agent entries, the cache folder, the login item, the PATH folders, the 5 settings the patched llama-server reads).
Nothing is written, nothing is moved, no file is touched. Both spellings keep working: `@OLD@` and `njae` are the same command, @OLDE@X and NJAE_X the same setting.
Standard library only, Python 3.8 and up.

  njae migrate                      the places njae set up on this machine
  njae migrate --dir PROJECT        also scripts, .env files, compose and unit files under PROJECT (more than one --dir is fine)
  njae migrate --json               the same as one JSON document
  njae migrate --dir PROJECT --apply [--yes]   replace the SAFE words only, in the scripts of PROJECT; a copy of each file is kept in the cache folder
  njae migrate --undo RUN           put the files of that run back (a file you changed since is left alone)
  njae migrate --link               make `njae` a link to the cache folder `@OLD@` beside it (a symlink; a junction on Windows); the real folder keeps its name, nothing moves
  njae migrate --unlink             remove that link again (only a link to the cache folder)
  njae migrate --no-notice          stop the once-a-day "the old name is now njae" line (the one thing this command writes: a marker in the cache folder)"""
DOC = DOC.replace("@OLD@", OLD).replace("@OLDE@", OLDE)
NEW = "njae"
MAX_FILE = 1 << 20
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env", "__pycache__", ".tox", ".mypy_cache", ".pytest_cache", "site-packages"}
SHELL_EXT = (".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd")
OTHER_EXT = (".env", ".yml", ".yaml", ".toml", ".service", ".mk", ".conf", ".cfg", ".ini", ".json")
BASENAMES = ("makefile", "dockerfile", "procfile", "justfile")
# the command words that have an njae twin (bin/njae-server, njae-check, ...); anything else after moe-cache- is left to the reader
TWINS = ("server", "check", "learn", "project", "diffusion", "bench-report", "ui")
CMD_RE = re.compile(r"(?<![\w./\\~@:$%-])moe-cache(?:-(@TWINS@))?(?![\w\\/-]|\.\w|:)".replace("@TWINS@", "|".join(TWINS)))
PYCALL_RE = re.compile(r"(?<![\w./\\~@-])(?:[\w./\\~:-]*[/\\])?moe_cache\.py\b")
ENV_RE = re.compile(r"(?<![A-Za-z0-9_])MOE_CACHE_([A-Z0-9_]+)")
# a command starts a line, or follows one of these (an assignment prefix, sudo and call count as part of the start)
POS_RE = re.compile(r"(?:^|[;&|(`]|\$\(|\bthen\b|\bdo\b|\belse\b)\s*(?:@?(?:call|start|sudo|exec|nohup|env(?:\s+\w+=\S+)*)\s+)*$", re.I)

HEREDOC_RE = re.compile(r"(?<!<)<<-?\s*[\\'\"]?([A-Za-z_]\w*)")
SAFE, CHECK, STAYS = "SAFE", "CHECK", "STAYS"


def new_name(word):
    """The old command word -> the njae one (the old name keeps working)."""
    return NEW + word[len(OLD):]


def have_njae_command(which=shutil.which):
    """The path of the njae command that install.sh / install.ps1 wrote (it carries the install marker), else None. A hand-made file called njae does not count."""
    p = which(NEW) or (which("njae.cmd") if os.name == "nt" else None)
    if not p:
        return None
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            head = f.read(4096)
    except OSError:
        return None
    return p if ("command written by" in head or "NJAE_PYTHON" in head or "njae_entry" in head or "moe_cache_entry" in head) else None


def scan_text(text, shell=False, njae=False, spans=None):
    """The hits in one file's text: [(line number, old, new, class, why)]. Pure: it reads nothing and writes nothing."""
    hits = []
    cont, heredocs, herestr = False, [], False      # a continued line (the previous one ends in a backslash or a PowerShell backtick); the end words of the here-documents still to come, in order; inside a PowerShell here-string
    for n, line in enumerate(text.splitlines(), 1):
        was_cont, was_here = cont, bool(heredocs) or herestr
        cont = line.rstrip().endswith(("\\", "`"))
        if herestr:
            herestr = not line.startswith(("'@", '"@'))
        elif heredocs:
            if line.strip() == heredocs[0]:
                heredocs.pop(0)
        else:
            heredocs.extend(HEREDOC_RE.findall(line))
            herestr = line.rstrip().endswith(("@'", '@"'))
        if OLD not in line and "MOE_CACHE_" not in line and "moe_cache.py" not in line:
            continue
        for m in ENV_RE.finditer(line):
            name = m.group(1)
            if any(name == p or name.startswith(p + "_") for p in njae_env.PATCH_READ):
                hits.append((n, m.group(0), m.group(0), STAYS, "the patched llama-server reads this one under its old name"))
            elif name == "API_KEY":
                hits.append((n, m.group(0), "NJAE_API_KEY", CHECK, "agents and old installs read the old name: change both sides together"))
            else:
                hits.append((n, m.group(0), "NJAE_" + name, CHECK, "both names work; another machine or an install older than v0.4.0 reads only the old one"))
        for m in CMD_RE.finditer(line):
            old = m.group(0)
            before = line[:m.start()]
            if shell and njae and (was_cont or was_here or before.count('"') % 2 or before.count("'") % 2):
                hits.append((n, old, new_name(old), CHECK, "inside quotes, a here-document or a continued line: it may be text, an argument or a file's content"))
            elif shell and njae and POS_RE.search(before):
                hits.append((n, old, new_name(old), SAFE, "the first word of a command; the old name keeps working"))
                if spans is not None:
                    spans.append((n, m.start(), m.end(), new_name(old)))
            elif not shell:
                hits.append((n, old, new_name(old), CHECK, "not a shell script: the file may run somewhere that has no njae command (a container, a CI job)"))
            elif not njae:
                hits.append((n, old, new_name(old), CHECK, "this machine has no njae command yet: run `njae update --apply` first"))
            else:
                hits.append((n, old, new_name(old), CHECK, "not the first word of a command (an argument, a path part or text)"))
        for m in PYCALL_RE.finditer(line):
            hits.append((n, m.group(0), NEW, CHECK, "this runs one particular copy; njae runs the installed one"))
    return hits


def want_file(name):
    low = name.lower()
    return low.endswith(SHELL_EXT) or low.endswith(OTHER_EXT) or low in BASENAMES or low.startswith(".env") or low.startswith("docker-compose") or low.startswith("compose.")


def read_text(path, follow=False):
    """The file's text, or None for a symlink (unless follow: a user's own start-up files are often links), a file over 1 MiB, a binary or an unreadable file."""
    try:
        if (os.path.islink(path) and not follow) or os.path.getsize(path) > MAX_FILE:
            return None
        with open(path, "rb") as f:
            raw = f.read(MAX_FILE + 1)
    except OSError:
        return None
    if b"\0" in raw[:4096]:
        return None
    return raw.decode("utf-8", errors="replace")


def _is_own(path, cache_dir):
    """True for a folder that belongs to njae itself: the cache folder, an install prefix (a .installed record with version= and prefix= lines, beside a versions folder) or a
    Windows install root (install.json beside kit with the launcher in it). A bare .installed stamp in a project (a Makefile's `touch .installed`) is not one."""
    try:
        if cache_dir and os.path.realpath(path) == os.path.realpath(cache_dir):
            return True
        rec = os.path.join(path, ".installed")
        if os.path.isfile(rec) and os.path.isdir(os.path.join(path, "versions")):
            with open(rec, encoding="utf-8", errors="replace") as f:
                keys = {l.split("=", 1)[0] for l in f.read(4096).splitlines() if "=" in l}
            if {"version", "prefix"} <= keys:
                return True
        return os.path.isfile(os.path.join(path, "install.json")) and os.path.isfile(os.path.join(path, "kit", "bin", "moe_cache.py"))
    except OSError:
        return False


def walk_project(root, cache_dir=None, notes=None):
    """os.walk over a project: no symlinked folders, no SKIP_DIRS, and none of njae's own folders (see _is_own; each one left out is added to `notes`)."""
    for d, dirs, files in os.walk(root, followlinks=False):
        if _is_own(d, cache_dir):
            dirs[:] = []
            if notes is not None:
                notes.append(d)
            continue
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not os.path.islink(os.path.join(d, x)))
        yield d, files


def scan_dir(root, njae, cache_dir=None, notes=None):
    """Walk `root` (symlinked folders and files are not followed) -> ({path: hits}, files looked at)."""
    out, seen = {}, 0
    for d, files in walk_project(root, cache_dir, notes):
        for fn in sorted(files):
            if not want_file(fn):
                continue
            p = os.path.join(d, fn)
            t = read_text(p)
            if t is None:
                continue
            seen += 1
            hits = scan_text(t, shell=fn.lower().endswith(SHELL_EXT), njae=bool(njae))
            if hits:
                out[p] = hits
    return out, seen


def own_places(home, environ, njae):
    """What njae set up on this machine, as [(path, line or 0, old, new, class, why)]."""
    rows = []
    cache = os.path.join(environ.get("XDG_CACHE_HOME") or os.path.join(home, ".cache"), OLD)
    if os.path.isdir(cache):
        rows.append((cache, 0, OLD, OLD, STAYS, "the cache and settings folder keeps its name: njae reads it under this name (key, settings, chats)"))
    if os.path.isdir(cache):
        lp = link_path(cache)
        if os.path.lexists(lp):
            rows.append((lp, 0, NEW, NEW, STAYS, "the njae folder name: " + ("a link to the real folder" if _same(lp, cache) else "NOT a link to the real folder: look at it yourself")))
        else:
            rows.append((lp, 0, NEW, NEW, STAYS, "optional: `njae migrate --link` makes this name a link to the real folder (nothing is moved or renamed)"))
    if njae:
        rows.append((njae, 0, NEW, NEW, STAYS, "the njae command is installed (the " + OLD + " command stays beside it as an alias)"))
    else:
        rows.append(("", 0, OLD, NEW, CHECK, "no njae command found: run `njae update --apply` (or install.sh / install.ps1) to get it"))
    for rel, what in ((".codex/config.toml", "codex: the provider entry is looked up by its old name"),
                      (".config/opencode/opencode.json", "opencode: the provider entry is looked up by its old name"),
                      (".aider.moe-cache.conf.yml", "aider: the file name is the one `njae connect aider` wrote"),
                      (".claude/settings.json", "Claude Code: njae connect wrote ANTHROPIC_* settings, nothing to rename")):
        p = os.path.join(home, rel)
        if os.path.isfile(p):
            rows.append((p, 0, OLD, OLD, STAYS, what + " (still works; change it only with `njae connect`)"))
    unit = os.path.join(environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config"), "systemd", "user", "moe-cache-on-demand.service")
    if os.path.isfile(unit):
        rows.append((unit, 0, OLD, OLD, STAYS, "login item: njae finds it by this name (--remove-autostart); fine as it is"))
    app = environ.get("APPDATA")
    if app:
        lnk = os.path.join(app, "Microsoft", "Windows", "Start Menu", "Programs", "Startup", "moe-cache on-demand.lnk")
        if os.path.isfile(lnk):
            rows.append((lnk, 0, OLD, OLD, STAYS, "login item: njae finds it by this name (--remove-autostart); fine as it is"))
    for rc in (".bashrc", ".bash_profile", ".zshrc", ".profile", ".config/fish/config.fish"):
        p = os.path.join(home, rc)
        t = read_text(p, follow=True) if os.path.isfile(p) else None
        if not t:
            continue
        for n, old, new, cls, why in scan_text(t, shell=True, njae=bool(njae)):
            if cls == SAFE:
                cls, why = CHECK, "a shell start-up file: you decide"       # an rc file is never touched by a tool, even a SAFE word
            rows.append((p, n, old, new, cls, why))
        for n, line in enumerate(t.splitlines(), 1):
            if re.search(r"\bPATH\b", line) and OLD in line:
                rows.append((p, n, OLD, OLD, STAYS, "a PATH folder: the install folders keep the " + OLD + " name"))
    return rows


# ---- --apply and --undo (LAUNCHER-1948): only the SAFE words of a project given with --dir, with a copy of every file and an undo ----
import hashlib
import tempfile
import time


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _write_like(path, data, like):
    """Replace `path` by `data` atomically, keeping the mode (+x) of `like`; the temp file sits beside it, so the replace never crosses a disk."""
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".njae-migrate-", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        shutil.copymode(like, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def edit_text(text, spans):
    """`text` with each (line, start, end, new) span replaced, right to left on a line; the line endings are kept exactly (a .bat keeps its CRLF)."""
    lines = text.splitlines(True)
    for n, a, b, new in sorted(spans, key=lambda x: (x[0], -x[1])):
        lines[n - 1] = lines[n - 1][:a] + new + lines[n - 1][b:]
    return "".join(lines)


def runs_dir(cache_dir):
    return os.path.join(cache_dir, "njae-migrate")


def _mine(path):
    """POSIX: owned by this user and not writable by group or others. Elsewhere (Windows: the profile folder's ACL does it) True."""
    if not hasattr(os, "geteuid"):
        return True
    try:
        st = os.stat(path)
    except OSError:
        return False
    return st.st_uid == os.geteuid() and not st.st_mode & 0o022


def apply_safe(dirs, njae, cache_dir, out):
    """Edit the SAFE words in the project folders. -> (exit code, run id). Nothing is touched when the cache folder (where the undo copies go) does not exist."""
    if not njae:
        out("njae migrate: no njae command on this machine, so no word is SAFE: nothing to apply (run `njae update --apply` first)")
        return 2, None
    if not os.path.isdir(cache_dir):
        out("njae migrate: there is no cache folder yet to keep the undo copies in (it is made the first time njae runs a model: `njae launch`). Nothing was changed.")
        return 2, None
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-%d-%s" % (os.getpid(), os.urandom(2).hex())
    rd = os.path.join(runs_dir(cache_dir), run_id)
    os.makedirs(rd, mode=0o700)
    try:
        os.chmod(rd, 0o700)
        os.chmod(runs_dir(cache_dir), 0o700)
    except OSError:
        pass
    entries, skipped, failed, own = [], [], 0, []
    for d in dirs:
        for root, files in walk_project(d, cache_dir, own):
            for fn in sorted(files):
                if not fn.lower().endswith(SHELL_EXT):
                    continue
                path = os.path.join(root, fn)
                text = read_text(path)
                if text is None:
                    continue
                spans = []
                scan_text(text, shell=True, njae=True, spans=spans)
                if not spans:
                    continue
                try:
                    raw = open(path, "rb").read()
                    raw.decode("utf-8")
                    st = os.stat(path)
                except (OSError, ValueError):
                    skipped.append((path, "not UTF-8 or not readable"))
                    continue
                if st.st_nlink > 1:
                    skipped.append((path, "a hard link: an edit would change every name of it"))
                    continue
                if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
                    skipped.append((path, "owned by another user: a new file would take over your ownership"))
                    continue
                if not os.access(path, os.W_OK):
                    skipped.append((path, "not writable"))
                    continue
                new = edit_text(raw.decode("utf-8"), spans).encode("utf-8")
                idx = len(entries)
                orig = os.path.join(rd, "%d.orig" % idx)
                try:
                    with open(orig, "wb") as f:
                        f.write(raw)
                    os.chmod(orig, 0o600)
                except OSError as e:
                    skipped.append((path, "could not keep a copy (%s)" % e))
                    failed += 1
                    continue
                entries.append({"file": os.path.abspath(path), "copy": orig, "before": hashlib.sha256(raw).hexdigest(), "after": hashlib.sha256(new).hexdigest(), "edits": len(spans), "_new": new})
    journal = os.path.join(rd, "journal.json")
    roots = [os.path.abspath(d) for d in dirs]

    def save(state):
        tmp = journal + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"run": run_id, "state": state, "roots": roots, "files": [{k: v for k, v in e.items() if k != "_new"} for e in entries]}, f, indent=1)
        os.replace(tmp, journal)
        os.chmod(journal, 0o600)
    save("planned")
    done = 0
    for e in entries:
        try:
            if _sha(e["file"]) != e["before"]:
                skipped.append((e["file"], "changed while this ran"))
                e["after"] = e["before"]
                continue
            _write_like(e["file"], e["_new"], e["file"])
            done += 1
            out("  edited %s: %d word(s)" % (e["file"], e["edits"]))
        except OSError as err:
            skipped.append((e["file"], "could not be written (%s)" % err))
            e["after"] = e["before"]
            failed += 1
    save("applied")      # always: the files written so far can be undone even when one later file failed
    for d in own:
        out("  skipped %s: njae's own install or cache folder" % d)
    for path, why in skipped:
        out("  skipped %s: %s" % (path, why))
    if not done:
        shutil.rmtree(rd, ignore_errors=True)
        if failed:
            out("njae migrate: %d file(s) could not be written; nothing was changed" % failed)
            return 1, None
        out("njae migrate: nothing to change")
        return 0, None
    out("njae migrate: %d file(s) edited; a copy of each is in %s (close a script that is running before you rely on it)" % (done, rd))
    out("undo: njae migrate --undo " + run_id)
    return (1 if failed else 0), run_id


def undo_run(run_id, cache_dir, out):
    """Put the files of one run back. A file whose content is neither what this run wrote nor what it found is left alone and named."""
    rd = os.path.join(runs_dir(cache_dir), os.path.basename(run_id))
    journal = os.path.join(rd, "journal.json")
    try:
        with open(journal, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        out("njae migrate: no run %s here (%s)" % (run_id, journal))
        return 2
    if not (_mine(runs_dir(cache_dir)) and _mine(rd) and _mine(journal)):
        out("njae migrate: %s is not yours alone (another owner, or writable by others): refusing to undo from it" % rd)
        return 2
    roots = [os.path.abspath(r) for r in doc.get("roots", [])]
    bad = 0
    for e in doc.get("files", []):
        path = e["file"]
        try:
            if not any(os.path.abspath(path).startswith(r.rstrip(os.sep) + os.sep) for r in roots):
                out("  not restored %s: it is outside the folders this run worked in" % path)
                bad += 1
                continue
            now = _sha(path)
            if now == e["before"]:
                out("  already as it was: " + path)
            elif now == e["after"]:
                with open(os.path.join(rd, os.path.basename(e["copy"])), "rb") as f:
                    data = f.read()
                if hashlib.sha256(data).hexdigest() != e["before"]:
                    out("  not restored %s: the saved copy is damaged" % path)
                    bad += 1
                    continue
                _write_like(path, data, path)
                out("  restored " + path)
            else:
                out("  not restored %s: it was changed after this run (your edit is kept; the saved copy is in %s)" % (path, rd))
                bad += 1
        except OSError as err:
            out("  not restored %s: %s" % (path, err))
            bad += 1
    return 1 if bad else 0


# ---- the njae folder link (LAUNCHER-1949, owner E-574): the real folder keeps its name, `njae` is a link to it ----
# Nothing moves and nothing is renamed: njae still reads and writes the real folder, so the key, the settings and the chats stay where an install
# of any age finds them. The link (a relative symlink; a junction on Windows) only gives the folder a name the user can know it by.
import subprocess


def link_path(cache_dir):
    return os.path.join(os.path.dirname(os.path.abspath(cache_dir)), NEW)


def link_target(path):
    """Where `path` points when it is a symlink or a Windows junction, else None."""
    try:
        return os.readlink(path)
    except (OSError, ValueError, NotImplementedError):
        return None


_NT_PREFIXES = ("\\\\?\\", "\\??\\")


def _strip_nt_prefix(x):
    """Strip Windows \\\\?\\ / \\??\\ prefixes (converting UNC\\ to \\\\) before os.path.realpath so ntpath does not prepend a drive letter."""
    for pre in _NT_PREFIXES:
        if x.startswith(pre):
            if x[len(pre):].upper().startswith("VOLUME{"):
                return x                      # \\?\Volume{GUID}\... has no drive letter: without the prefix it would read as a relative path and lose its root
            x = x[len(pre):]
            if x.upper().startswith("UNC\\"):
                x = "\\\\" + x[4:]
            break
    return x


def _plain(x):
    """A junction reads back as \\\\?\\C:\\... (or \\??\\C:\\...): drop that prefix before comparing paths."""
    return os.path.normcase(_strip_nt_prefix(x))


def _same(path, cache_dir, real=os.path.realpath):
    t = link_target(path)
    if t is None:
        return False
    prefixed = t.startswith(_NT_PREFIXES)
    clean_t = _strip_nt_prefix(t) if prefixed else t
    full = clean_t if (prefixed or os.path.isabs(clean_t)) else os.path.join(os.path.dirname(os.path.abspath(path)), clean_t)
    return _plain(real(full)) == _plain(real(_strip_nt_prefix(cache_dir)))


def make_link(cache_dir, out=print, windows=None, run=subprocess.run):
    """Create njae -> the cache folder beside it. -> exit code. Never overwrites: a real folder or another link called njae is named and left alone.
    os.symlink and mklink /J are each one atomic step that fails when the name exists, so a launcher starting at the same time cannot make half of it."""
    windows = (os.name == "nt") if windows is None else windows
    lp = link_path(cache_dir)
    if not os.path.isdir(cache_dir) or os.path.islink(cache_dir):
        out("njae migrate: there is no cache folder yet (it is made the first time njae runs a model): nothing to link")
        return 0
    if os.path.lexists(lp):
        if _same(lp, cache_dir):
            out("njae migrate: %s already points at %s" % (lp, cache_dir))
            return 0
        out("njae migrate: %s exists and is not a link to %s: look at it yourself, nothing was changed" % (lp, cache_dir))
        return 1
    try:
        if windows:
            cmd = os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32", "cmd.exe")      # by full path: never a cmd.exe from the current folder
            r = run([cmd, "/d", "/c", "mklink", "/J", lp, os.path.abspath(cache_dir)], capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                out("njae migrate: could not make the junction (%s)" % ((r.stdout or "") + (r.stderr or "")).strip()[:200])
                return 1
        else:
            os.symlink(os.path.basename(os.path.abspath(cache_dir)), lp)      # relative: the pair can be moved together
    except FileExistsError:
        out("njae migrate: %s appeared while this ran: nothing was changed" % lp)
        return 1
    except (OSError, subprocess.SubprocessError) as e:
        out("njae migrate: could not make the link (%s)" % e)
        return 1
    out("njae migrate: %s -> %s (the real folder keeps its name; njae reads it as before)" % (lp, os.path.basename(os.path.abspath(cache_dir))))
    return 0


def remove_link(cache_dir, out=print, windows=None):
    """Remove njae only when it is a link to the cache folder; never a real folder, never another link."""
    windows = (os.name == "nt") if windows is None else windows
    lp = link_path(cache_dir)
    if not os.path.lexists(lp):
        out("njae migrate: no %s to remove" % lp)
        return 0
    if not _same(lp, cache_dir):
        out("njae migrate: %s is not a link to %s: left alone" % (lp, cache_dir))
        return 1
    try:
        os.rmdir(lp) if windows else os.unlink(lp)       # a junction goes with rmdir and the folder behind it stays
    except OSError as e:
        out("njae migrate: could not remove the link (%s)" % e)
        return 1
    out("njae migrate: removed the link %s (the folder %s is untouched)" % (lp, cache_dir))
    return 0


# ---- the once-a-day notice (LAUNCHER-1947) ----
NOTICE_FILE = "njae-notice"
NOTICE_COMMANDS = ("launch", "models", "pick", "doctor", "check", "room", "update", "learn", "connect", "bench-report")      # commands a person reads; never key, server, on-demand, ui or --json output a script parses
NOTICE_EVERY = 24 * 3600


_SYS = object()      # the default: use sys.stdout / sys.stderr (None itself means there is no stream)


def maybe_notice(args, cache_dir, environ=None, stdout=_SYS, stderr=_SYS, which=shutil.which, now=None):
    """Print the one-line "the old name is now njae" notice on stderr, at most once a day, only when ALL of these hold: the program was started as the old command name
    (the caller checks NJAE_INVOKED_AS), the subcommand is one a person reads, stdout and stderr exist and stdout is a terminal (a script, a pipe and the pythonw login
    items never see it), NJAE_NO_NOTICE is not 1, the cache folder already exists (this never creates it: the key folder is hardened only when it creates it) and the
    marker says neither "off" nor "shown in the last 24 hours". Never raises. -> True when it printed."""
    import time
    try:
        environ = os.environ if environ is None else environ
        stdout = sys.stdout if stdout is _SYS else stdout
        stderr = sys.stderr if stderr is _SYS else stderr
        if environ.get("NJAE_NO_NOTICE") == "1" or not args or args[0] not in NOTICE_COMMANDS or "--json" in args or "--plan-json" in args:
            return False
        if stdout is None or stderr is None or not stdout.isatty():
            return False
        if not os.path.isdir(cache_dir):
            return False
        marker = os.path.join(cache_dir, NOTICE_FILE)
        t = time.time() if now is None else now
        if os.path.isfile(marker):
            with open(marker, encoding="utf-8", errors="replace") as f:
                if f.read(16).strip() == "off":
                    return False
            if t - os.path.getmtime(marker) < NOTICE_EVERY:
                return False
        cmd = NEW if which(NEW) else OLD
        stderr.write("njae: " + OLD + " is now " + NEW + "; run `" + cmd + " migrate` to see what to change (both names keep working; silence: NJAE_NO_NOTICE=1 or `" + cmd + " migrate --no-notice`)\n")
        with open(marker, "w", encoding="utf-8") as f:
            f.write("shown\n")
        return True
    except (OSError, ValueError, AttributeError):
        return False


def silence_notice(cache_dir, out=print):
    """`njae migrate --no-notice`: remember "off" in the cache folder. Creates nothing else; with no cache folder yet it says how to silence it by the environment."""
    if not os.path.isdir(cache_dir):
        out("njae migrate: there is no cache folder yet to remember it in; set NJAE_NO_NOTICE=1 in your shell profile instead")
        return 0
    try:
        with open(os.path.join(cache_dir, NOTICE_FILE), "w", encoding="utf-8") as f:
            f.write("off\n")
    except OSError as e:
        out("njae migrate: could not write the marker (%s); set NJAE_NO_NOTICE=1 instead" % e)
        return 1
    out("njae migrate: the notice is off (remembered in " + os.path.join(cache_dir, NOTICE_FILE) + ")")
    return 0


def run(argv, environ=None, out=print, which=shutil.which, cache_dir=None, ask=input, tty=None):
    environ = os.environ if environ is None else environ
    if cache_dir is None:
        cache_dir = os.path.join(environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), OLD)
    dirs, as_json, i, apply_, yes, undo = [], False, 0, False, False, None
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            out(DOC.strip())
            return 0
        if a == "--no-notice":
            return silence_notice(cache_dir, out)
        if a == "--json":
            as_json = True
        elif a == "--link":
            return make_link(cache_dir, out)
        elif a == "--unlink":
            return remove_link(cache_dir, out)
        elif a == "--apply":
            apply_ = True
        elif a in ("--yes", "-y"):
            yes = True
        elif a == "--undo" and i + 1 < len(argv):
            i += 1
            undo = argv[i]
        elif a == "--dir" and i + 1 < len(argv):
            i += 1
            dirs.append(argv[i])
        elif a.startswith("--dir="):
            dirs.append(a[6:])
        else:
            out("njae migrate: unknown option %s (njae migrate --help)" % a)
            return 2
        i += 1
    for d in dirs:
        if not os.path.isdir(d):
            out("njae migrate: %s is not a folder" % d)
            return 2
    if undo:
        return undo_run(undo, cache_dir, out)
    home = os.path.expanduser("~")
    njae = have_njae_command(which)
    if apply_:
        if not dirs:
            out("njae migrate: --apply works on a project folder only: add --dir PROJECT (what njae set up on this machine is never edited)")
            return 2
        if not yes:
            if not (sys.stdin.isatty() if tty is None else tty):
                out("njae migrate: no terminal to ask on: add --yes to go ahead. Nothing was changed.")
                return 2
            out("njae migrate: --apply replaces only the SAFE words (a command at the start of a command in a .sh .bash .zsh .ps1 .bat .cmd file) and keeps a copy of every file to undo with.")
            if ask("go ahead? [y/N] ").strip().lower() not in ("y", "yes"):
                out("nothing was changed")
                return 0
        rc, _rid = apply_safe(dirs, njae, cache_dir, out)
        return rc
    rows = [{"file": p, "line": n, "old": o, "new": w, "class": c, "why": y} for p, n, o, w, c, y in own_places(home, environ, njae)]
    looked, own_skipped = 0, []
    for d in dirs:
        found, seen = scan_dir(d, njae, cache_dir, own_skipped)
        looked += seen
        for p, hits in found.items():
            rows += [{"file": p, "line": n, "old": o, "new": w, "class": c, "why": y} for n, o, w, c, y in hits]
    counts = {k: sum(1 for r in rows if r["class"] == k) for k in (SAFE, CHECK, STAYS)}
    if as_json:
        out(json.dumps({"hits": rows, "counts": counts, "files_looked_at": looked, "njae_command": njae, "writes": 0, "skipped_njae_own": own_skipped}, indent=1))
        return 0
    out("njae migrate: report only; nothing is written. Both names keep working (" + OLD + " = njae, " + OLDE + "X = NJAE_X).")
    for r in rows:
        where = r["file"] + (":%d" % r["line"] if r["line"] else "") if r["file"] else "(this machine)"
        arrow = "%s -> %s" % (r["old"], r["new"]) if r["old"] != r["new"] else r["old"]
        out("  %-5s %s  %s   [%s]" % (r["class"], where, arrow, r["why"]))
    for d in own_skipped:
        out("  skipped %s: njae's own install or cache folder" % d)
    out("%d SAFE, %d CHECK, %d STAYS%s" % (counts[SAFE], counts[CHECK], counts[STAYS], "; %d project file(s) looked at" % looked if dirs else ""))
    if not dirs:
        out("to look through a project too: njae migrate --dir PROJECT")
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
