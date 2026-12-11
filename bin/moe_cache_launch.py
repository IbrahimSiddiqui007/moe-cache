#!/usr/bin/env python3
"""moe_cache.py launch: a guided start in plain words. It checks this PC, shows two or three models that fit it (from `pick`), prints the exact
download command (and runs it only after an explicit yes), starts the server or the on-demand listener, and offers `connect` for the coding
agents found on the PC. Every step reuses what exists (pick, check's facts, server, on-demand, connect); this file only asks and decides.

  moe-cache launch                         asks; Enter takes the suggestion at each question
  moe-cache launch --yes --model PATH      no questions: start that model (chat); never downloads
  moe-cache launch claude|opencode|codex    start that agent against the running server; the key only in its environment, no config file
  moe-cache launch --yes --agent opencode  agent mode with the recommended model if it is on this PC, then connect OpenCode

Standard library only. The decisions are plain functions of the answers and of `Deps` (the machine facts, pick's recommendation, running things),
so tests/launch_test.py runs the whole walk-through on a fake machine."""
import argparse, json, os, re, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_cache as mc  # noqa: E402
import moe_cache_pick as pk  # noqa: E402
import moe_cache_catalogue as cat  # noqa: E402
import moe_cache_fetch as fx  # noqa: E402

AGENTS = ("hermes", "opencode", "claude")
USE_ASK = {"1": "chat", "2": "agents", "3": "docs"}
USE_WORDS = {"chat": "plain chat", "agents": "a coding agent (64k context)", "docs": "long documents"}
GIB = 2 ** 30


def same_model(served, path, args=()):
    """Does the model name a server reports name the file we started it with? Its path or file name (maybe a split file's first shard), or the alias it was
    started with: agent mode gives it default_alias(path) (for an Ollama blob, the Ollama tag), and a --alias in `args` wins."""
    def stem(x):
        x = os.path.basename(str(x).replace("\\", "/")).lower()
        x = x[:-5] if x.endswith(".gguf") else x
        return re.sub(r"-0*1-of-0*\d+$", "", x)
    names = {stem(path)}
    try:
        names.add(stem(mc.default_alias(path)))
    except Exception:
        pass
    alias = mc.arg_after(list(args), "-a", "--alias")
    if alias:
        names.add(stem(alias))
    return stem(served) in names


class Deps:
    """Everything the walk-through touches outside itself. Tests replace these."""
    def __init__(self):
        self.ask_fn = None           # (question, default) -> answer, lower-cased and stripped; None: input()
        self.say = mc.say

    def ask(self, q, default=""):
        if self.ask_fn:
            return self.ask_fn(q, default)
        try:
            return input(q).strip().lower() or default
        except EOFError:
            return default

    def llama(self):
        return mc.find_llama_server()

    def machine(self, models_dirs, llama_path):
        return pk.machine_specs(models_dirs, llama_path)

    def recommend(self, spec, use, model=None):
        return pk.recommend(spec, use, model)

    def find_local(self, models_dirs):
        return pk.find_local(pk.model_folders(models_dirs))

    def which(self, name):
        return shutil.which(name)

    def run_agent(self, cmd, env):
        """Runs the agent in the foreground with `env` added to a copy of our environment; returns its exit code. Nothing is written anywhere."""
        try:
            return subprocess.call(cmd, env=dict(os.environ, **env))
        except KeyboardInterrupt:
            return 130

    def download(self, rec):
        """Runs the download of recommendation `rec` (hf, then the link step if the model has one). Returns 0 or an error text."""
        d = rec["download"]
        m = pk.MODELS[rec["id"]]
        os.makedirs(d["folder"], exist_ok=True)
        files = (pk.CAT.get(rec["id"]) or {}).get("files") or []
        if files and all(f.get("sha256") and f.get("bytes") for f in files):
            err = self.fetch_files(rec, files, d["folder"])       # resumable, hash-checked (LAUNCHER-007)
            if err:
                return err
        else:
            err = fx.free_check(d["folder"], pk.need_free(rec["id"]) - fx.MARGIN, fx.MARGIN)
            if err:
                return err
            rc = subprocess.call(["hf", "download", m["repo"], "--include", *pk.includes(m), "--local-dir", d["folder"]])
            if rc:
                return f"the download failed (exit {rc}); nothing was changed. {pk.DOWNLOAD_HINT}"
        if m.get("link"):
            shard, target = (os.path.join(d["folder"], x) for x in m["link"])
            try:
                if not os.path.exists(shard):
                    os.link(target, shard)
            except OSError as e:
                return f"the download is done, but the link failed ({e}); run: {d['steps'][1]}"
        return 0

    def fetch_files(self, rec, files, folder, say=print):
        """Download the catalogue files of rec (one resumable, sha256-checked path shared with `pick`: pk.fetch_catalogue_files). None, or an error sentence."""
        return pk.fetch_catalogue_files(rec["id"], folder, say)

    def verify(self, rec, say):
        """AUD-030: compare the downloaded files with the sha256 in models.json. Returns None when all match (or none is listed), else a sentence."""
        m = pk.CAT.get(rec["id"]) or {}
        folder = rec["download"]["folder"]
        bad = []
        for f in m.get("files") or []:
            if not f.get("sha256"):
                say(f"     (no checksum listed for {f['name']}; not checked)")
                continue
            path = os.path.join(folder, f.get("path") or f["name"])
            if not os.path.isfile(path):
                bad.append(f"{f['name']} is missing in {folder}")
                continue
            say(f"     checking {f['name']} ({gbs(f['bytes'])}) against the checksum in models.json ...")
            got = sha256_file(path, f["bytes"], say)
            if got != f["sha256"]:
                bad.append(f"{f['name']}: sha256 {got} is not the expected {f['sha256']}")
        return ("the downloaded file does not match the catalogue: " + "; ".join(bad) +
                ". Nothing was started. Delete the file(s) and run the download again (a cut-off download resumes wrong sometimes); --no-verify skips this check.") if bad else None

    def start(self, cmd):
        return subprocess.Popen(cmd)

    def up(self, url, on_demand):
        """Is the thing at `url` answering? The server: its model is loaded (/v1/models); the on-demand listener: it accepts connections."""
        if on_demand:
            import socket
            from urllib.parse import urlparse
            u = urlparse(url)
            try:
                socket.create_connection((u.hostname, u.port), timeout=2).close()
                return True
            except OSError:
                return False
        try:
            return bool(mc.server_info(url, mc.key_for(url, None, mc.launcher_owns(url)))[0])
        except Exception:
            return False

    def served_model(self, url):
        """The model name the server at `url` reports (/v1/models), or None."""
        try:
            return mc.server_info(url, mc.key_for(url, None, mc.launcher_owns(url)))[0]
        except Exception:
            return None

    def connect(self, argv):
        return mc.connect(argv)

    def sleep(self, s):
        time.sleep(s)


def sha256_file(path, size, say, chunk=8 << 20, every=10.0):
    """sha256 of a big file, with a progress line every `every` seconds."""
    import hashlib
    h, done, t0 = hashlib.sha256(), 0, time.time()
    last = t0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            done += len(b)
            if time.time() - last >= every:
                last = time.time()
                say(f"       ... {100 * done / max(size, 1):.0f} %")
    return h.hexdigest()


def gbs(b):
    return "?" if b is None else f"{b / 1e9:.1f} GB"


def stop_child(child):
    child.terminate()
    try:
        child.wait(timeout=20)
    except Exception:
        child.kill()


def installed_command():
    """LAUNCHER-1222 (2): the command the installer wrote for this kit (install.ps1: <root>/install.json "command"; install.sh: <prefix>/.installed "command="), when it
    still exists; None in a checkout or when the record is missing. Looked for next to the kit (<root>/kit, <prefix>/current) and one folder above (<prefix>/versions/X)."""
    for d in (os.path.dirname(mc.HERE), os.path.dirname(os.path.dirname(mc.HERE))):
        try:
            with open(os.path.join(d, "install.json"), encoding="utf-8-sig") as f:
                cmd = (json.load(f) or {}).get("command")
        except (OSError, ValueError, AttributeError):
            cmd = None
        if not cmd:
            try:
                with open(os.path.join(d, ".installed"), encoding="utf-8") as f:
                    cmd = next((l.split("=", 1)[1].strip() for l in f if l.startswith("command=")), None)
            except OSError:
                cmd = None
        if cmd and os.path.isfile(cmd):
            return cmd
    return None


def command_word():
    """How to write moe-cache in the commands we print: `moe-cache` when that is on the PATH; else the command the installer wrote (its full path: installed with -NoPath or
    a PATH this terminal does not have yet); else this interpreter and file (a checkout)."""
    if shutil.which("moe-cache"):
        return "moe-cache"
    cmd = installed_command()
    if cmd:
        return f'"{cmd}"' if " " in cmd else cmd
    return f'"{sys.executable}" "{os.path.join(mc.HERE, "bin", "moe_cache.py")}"'


def agents_lines(say, found, use, cw, url, want_agent, started):
    """Step 5 when nothing is connected now: no agent found, a plain-chat start (agents need agent mode), or a run that started no server (--dry-run, "show me the
    commands"). LAUNCHER-1222 (2): names the connect command for the agents found (docs/guides/install.md step 5) and the short `moe-cache launch --agent` line."""
    names = "|".join(found) if found else "NAME"
    if not found:
        say("     none of hermes, opencode, claude found on this PC" + (f" ({want_agent} is not installed; skipped)" if want_agent not in (None, "all") else "")
            + f" (install one, then: {cw} connect NAME --url {url} --write).")
    elif use != "agents":
        say(f"     found: {', '.join(found)}. Coding agents need agent mode (64k context, tool calls): " + ("stop this server and " if started else "") + f"run  {cw} launch --agent"
            f"  (step 5 then offers: connect {names})")
    else:
        say(f"     found: {', '.join(found)}. " + ("Step 5 would offer" if not started else "Offered") + f":  {cw} connect {names} --url {url} --write"
            "  (after the server is up; the old config is kept as .bak)")


def this_pc_lines(spec, ls):
    """Step 1, in plain words."""
    out = [f"RAM:           {gbs(spec['ram_total'])} (the server may use up to {gbs(spec['ram_cap'])}; the rest stays for Windows/Linux and your programs)"]
    if spec.get("gpu"):
        out.append(f"graphics card: {spec['gpu']}" + (f", {spec['vram'] / GIB:.1f} GiB of its own memory" if spec.get("vram") else ""))
    else:
        out.append("graphics card: none with its own memory found (everything runs on the CPU; slower)")
    out.append(f"free disk:     {gbs(spec['disk_free'])} at {spec['disk_path']} ({spec['disk_kind'] or 'type unknown'})")
    path = ls.get("path")
    if path:
        own = os.path.abspath(path).startswith(os.path.abspath(mc.HERE) + os.sep) if os.path.isabs(path) else False
        out.append(f"llama-server:  {path} ({'the one that came with moe-cache' if own else 'found by ' + str(ls.get('source'))}"
                   + (f", build b{spec['llama_build']}" if spec.get("llama_build") else "") + ")")
    else:
        out.append("llama-server:  NOT FOUND")
    return out


SHOW_MEASURED_SPEED = cat.SHOW_MEASURED_SPEED     # v0.3.9 ships no speed figures: the one switch is in moe_cache_catalogue.py


def speed_text(r):
    """Expected speed only when it was measured on a PC like this one; otherwise say so."""
    if not SHOW_MEASURED_SPEED:
        return "speed: figures follow in a later release"
    if r.get("untested") or not r.get("key"):
        return "speed: not measured on a PC like this one"
    nums = ", ".join(f"{label} {v}" for label, v in r["key"] if label in ("decode", "prompt"))
    return f"speed: {nums} (measured by the maintainer on a similar PC; yours will differ)" if nums else "speed: not measured on a PC like this one"


def short(t, n=180):
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " ..."


def candidate_lines(i, r, first, why=None):
    out = [f"  {i}) {r['name']}  ({gbs(r['size'])})" + ("   <- suggested" if first else "")]
    if r["local"]:
        out.append(f"     on this PC: yes ({r['local']})")
    elif not r["fits_disk"]:
        out.append(f"     on this PC: no, and the disk is {gbs(r['disk_missing'])} too small for the download")
    else:
        out.append(f"     on this PC: no (download {gbs(r['download']['size'])} from {r['download']['source']})")
    if r.get("fit"):
        out.append(f"     fit for this PC: {r['fit']['verdict']} ({short(r['fit']['reason'], 140)})")
    out.append("     " + speed_text(r))
    out.append(f"     runs as: {r['engine']}, context {r['ctx']}")
    if why or r.get("why"):
        out.append(f"     why: {short(why or r['why'][0])}")
    if r.get("warnings"):
        out.append(f"     note: {short(r['warnings'][0])}")
    return out


def candidates(deps, spec, use, models_dirs):
    """The suggestion plus up to two alternatives, each a full recommendation for the same use."""
    first = deps.recommend(spec, use)
    recs, whys = [first], [None]
    for alt in first["alternatives"]:
        if len(recs) >= 3:
            break
        try:
            recs.append(deps.recommend(spec, use, alt["id"]))
            whys.append(alt["why"])
        except Exception:
            continue
    return recs, whys


def parse(argv):
    ap = argparse.ArgumentParser(prog="moe_cache.py launch", allow_abbrev=False,
                                 description="guided start: check this PC, pick a model, (download it if you say yes), start the server, connect your coding agent")
    ap.add_argument("--yes", "-y", action="store_true", help="no questions: take the suggestion at each step. Never downloads (add --download), never edits an agent's config (add --agent)")
    ap.add_argument("--model", help="a .gguf file, or a candidate name from `pick --help` (default: the suggestion for this PC)")
    ap.add_argument("--use", choices=list(pk.USES), help="chat, agents (coding agents, 64k+ context) or docs (long documents)")
    ap.add_argument("--agent", nargs="?", const="all", metavar="NAME",
                    help="start in agent mode and connect this agent (hermes, opencode or claude) after the server is up; without a name: every agent found on this PC")
    ap.add_argument("--no-verify", action="store_true", help="after a download, do not compare the file with the checksum in models.json (a 20 GB file takes a minute or two to check)")
    ap.add_argument("--download", action="store_true", help="the explicit yes to downloading the chosen model when it is not on this PC")
    ap.add_argument("--start", choices=["server", "on-demand", "no"], help="server: run it in this window; on-demand: a listener that loads the model on the first request; no: only print the commands")
    ap.add_argument("--port", type=mc.port_arg, default=None, help="the port (default 8080)")
    ap.add_argument("--models-dir", action="append", default=[], help="another folder with .gguf files (repeatable)")
    ap.add_argument("--wait", type=int, default=900, help="seconds to wait for the model to load (default 900)")
    ap.add_argument("--dry-run", action="store_true", help="show the steps and the commands; start and download nothing")
    a = ap.parse_args(argv)
    if a.agent and a.agent != "all" and a.agent not in AGENTS:
        ap.error(f"--agent: one of {', '.join(AGENTS)} (or no name for every agent found)")
    return a


def launch_agent(argv, deps):
    """AGENTS-865: `moe-cache launch claude|opencode|codex [--url URL] [--api-key KEY] [-- agent arguments]`: start the agent against the running server with the
    API key ONLY in the child's environment. No config file is written, no `connect --write`; the agent's own settings stay as they are."""
    say = deps.say
    ap = argparse.ArgumentParser(prog="moe_cache.py launch " + argv[0], allow_abbrev=False,
                                 description="start the agent against the running server; the API key goes only into the agent's environment, no config file is written. Arguments after -- go to the agent.")
    ap.add_argument("--url", default=None, help="the server (default: the launcher's default, http://127.0.0.1:8080)")
    ap.add_argument("--api-key", default=None, help="the server's API key (default: LLAMA_API_KEY, or the stored key for a server this launcher started)")
    a, rest = ap.parse_known_args(argv[1:])
    if rest and rest[0] == "--":
        rest = rest[1:]
    agent = argv[0]
    exe = deps.which(agent)       # the full path: on Windows npm agents are .cmd shims that a bare name does not find
    if not exe:
        say(f"{agent} is not on PATH; install it first (nothing was changed).")
        return 1
    url = a.url or mc.default_agent_url()
    key = mc.key_for(url, a.api_key or mc.ambient_key(url), mc.launcher_owns(url))
    name, ctx = mc.server_info(url, key)
    if not name:
        say(f"no llama-server answers at {url} (or it refuses the key). Start one with `{command_word()} launch --agent` or `{command_word()} server --agent`; nothing was changed.")
        return 1
    ctx = ctx or 65536
    names = [name] + [n for n in mc.server_models(url, key) if n != name]
    args, env = mc.agent_run_spec(agent, url, names, ctx, key)
    if ctx < 64000:
        say(f"moe-cache: warning: the server's context is {ctx}; coding agents want 64k or more (restart with --agent)")
    say(f"starting {agent} against {name} at {url} (context {ctx}); no config file is written" + ("; the API key is in its environment only" if key else ""))
    return deps.run_agent([exe] + args + rest, env)


def needs_hf(rec):
    """True when the download of this recommendation runs through the `hf` tool (a catalogue row without sha256 + bytes for every file); False when moe-cache fetches it itself."""
    return not pk.own_fetch(rec["id"])


def launch(argv, deps=None):
    if argv and argv[0] in mc.RUN_AGENTS:
        return launch_agent(argv, deps or Deps())
    a = parse(argv)
    deps = deps or Deps()
    say = deps.say
    interactive = not a.yes
    ask = (lambda q, d="": deps.ask(q, d)) if interactive else (lambda q, d="": d)
    say(f"moe-cache {mc.VERSION} guided start. Nothing is downloaded or changed without your yes; Ctrl+C leaves at any time.\n")

    # 1/5 this PC
    say("1/5  This PC")
    ls = deps.llama()
    spec = deps.machine(a.models_dir, ls.get("path"))
    for line in this_pc_lines(spec, ls):
        say("     " + line)
    if not ls.get("path"):
        say("\n     No llama-server was found. The moe-cache download for Windows and the ggml0.26 Linux download carry one (in the llama folder);\n"
            "     if you installed with the moe-cache installer, run it again. Or point to your own build:  set LLAMA_SERVER=C:\\path\\llama-server.exe  (Linux: export LLAMA_SERVER=...).\n"
            "     `moe-cache doctor` explains what it looked at.")
        return 1

    # what for
    use = "agents" if a.agent else a.use
    if not use:
        if interactive:
            say("\n     What will you use it for?  1) plain chat in the browser   2) a coding agent (Hermes, OpenCode, Claude Code)   3) long documents")
            use = USE_ASK.get(ask("     choose 1-3 [1]: ", "1"), "chat")
        else:
            use = "chat"
    say(f"     -> {USE_WORDS[use]}")

    # 2/5 models
    say("\n2/5  Models for this PC")
    model_path, rec = None, None
    if a.model and (os.path.isfile(a.model) or a.model.lower().endswith(".gguf")):
        if not os.path.isfile(a.model):
            say(f"     {a.model} does not exist.")
            return 1
        model_path = os.path.abspath(a.model)
        say(f"     using your file: {model_path}")
    else:
        if a.model:
            if a.model not in pk.MODELS:
                say(f"     --model: a .gguf file or one of: {', '.join(pk.MODELS)}")
                return 1
            recs, whys = [deps.recommend(spec, use, a.model)], [None]
        else:
            recs, whys = candidates(deps, spec, use, a.models_dir)
            if recs[0].get("nothing_fits"):      # GUI-1155: say so plainly, suggest nothing
                say("     " + recs[0]["why"][0])
                return 1
        for i, r in enumerate(recs, 1):
            for line in candidate_lines(i, r, i == 1 and not a.model, whys[i - 1]):
                say(line)
        n = 1
        if not interactive and not a.model and not recs[0]["local"]:
            here = next((i for i, r in enumerate(recs, 1) if r["local"]), None)
            if here:
                n = here
                say(f"     (no questions: taking {recs[n - 1]['name']}, which is already on this PC; the suggestion would need a download)")
        if len(recs) > 1 and interactive:
            c = ask(f"     which one? [1-{len(recs)}, Enter = 1]: ", "1")
            n = int(c) if c.isdigit() and 1 <= int(c) <= len(recs) else 1
        rec = recs[n - 1]
        say(f"     -> {rec['name']}")
        model_path = rec["local"]
        if rec.get("warnings") and interactive and len(rec["warnings"]) > 1:
            for w in rec["warnings"][1:]:
                say(f"     note: {w}")

    # 3/5 download
    if not model_path:
        say("\n3/5  Getting the model")
        skips = [x for x in pk.catalogue_skips(pk.model_folders(a.models_dir)) if x[1] == rec["id"]]
        for path_, id_, got_, want_, why_ in skips:          # critic m-e / m1 (R22): say why a file of this name was not taken, also when the disk is too small
            say(f"     Skipped your file {path_}: {why_}. To use it anyway: --model PATH.")
        if not rec["fits_disk"]:
            say(f"     The disk has {gbs(rec['disk_missing'])} too little room for {rec['name']}. Free some space or choose another model (run this again, or use --models-dir).")
            return 1
        d = rec["download"]
        own = pk.own_fetch(rec["id"])
        folder_ = os.path.abspath(d["folder"])
        elsewhere = [x for x in skips if x[4].startswith("incomplete") and not os.path.abspath(x[0]).startswith(folder_ + os.sep)]          # critic mi2
        for x in elsewhere:
            say(f"     Your partial download {x[0]} is not at {d['folder']}/<catalogue path>, so this download goes to {d['folder']} from zero and leaves those files where they are. "
                f"To continue it instead, keep the files at their catalogue path ({pk.CAT[rec['id']]['files'][0]['path']}) in a model folder and pass that folder with --models-dir.")
        cut, clash = [], []
        for fe in pk.catalogue_files(rec["id"]):
            p_ = os.path.join(d["folder"], *fe["path"].split("/"))
            if not os.path.exists(p_):
                continue
            sz_ = os.path.getsize(p_) if os.path.isfile(p_) else -1
            if sz_ == fe["bytes"]:
                continue                                # complete: kept as it is
            (cut if 0 <= sz_ < fe["bytes"] else clash).append((p_, sz_, fe["bytes"]))
        if clash:
            say(f"     Not downloading: {clash[0][0]} already exists in {d['folder']} (a download would overwrite it) and is not the complete catalogue file (a partial download or another file). Move it away, or use it with --model PATH.")
            return 1
        for p_, sz_, b_ in cut:                         # critic mi2 (R22): never replace a file without a printed line
            say(f"     {p_} is {sz_ / 1e9:.2f} GB of the catalogue's {b_ / 1e9:.2f} GB (a cut-off download): the download fetches it again and replaces it (sha256-checked).")
        say(f"     {rec['name']} is not on this PC. This is the download ({gbs(d['size'])}, from {d['source']}, into {d['folder']}):")
        if own:          # critic mi3: say what launch really does
            say(f"       moe-cache fetches these files itself (resumable, sha256-checked, no `hf` tool needed; {gbs(d.get('remaining', d['size']))} still to fetch):")
            for path_, bytes_ in d.get("files") or []:
                say(f"         {path_}  ({gbs(bytes_)})")
            say("       by hand instead:")
        for step in d["steps"]:
            say("       " + step)
        if d.get("note"):
            say("       (" + d["note"] + ")")
        if needs_hf(rec) and not deps.which("hf"):          # critic m8: a row with sha256 and bytes is fetched by our own resumable download, no `hf` needed
            say("     The `hf` tool is not installed. Install it once with:   pip install -U huggingface_hub\n"
                "     then run the command above (or run `moe-cache launch` again and answer yes).")
            return 2
        yes = a.download or (interactive and ask(f"     Download {gbs(d['size'])} now? [y/N]: ", "n") in ("y", "yes"))
        if not yes or a.dry_run:
            say("     Not downloaded." + ("" if a.dry_run else (f" Run `moe-cache launch --model {rec['id']} --download` (its own resumable download), or the hf command above yourself, or `moe-cache launch` again and answer y" if own
                                                              else " Run the command above yourself, or `moe-cache launch` again and answer y") + ("; scripts: add --download." if a.yes else ".")))
            return 2
        err = deps.download(rec)
        if err:
            say("     " + err)
            return 1
        if not a.no_verify:
            err = deps.verify(rec, say)
            if err:
                say("     " + err)
                return 1
            say("     checksum ok")
        found = deps.find_local(a.models_dir)
        model_path = found.get(rec["id"])
        if not model_path:
            say(f"     The download finished but the file was not found in {d['folder']}; use --model PATH.")
            return 1
        say(f"     downloaded: {model_path}")
    else:
        say("\n3/5  Getting the model: not needed, it is on this PC")

    # 4/5 start
    # fallback when the recommender gives no context of its own: 64k for agents (our test rule: agent work runs at 64k+), 32k otherwise
    ctx = (rec or {}).get("ctx") or (65536 if use == "agents" else 32768)
    sargs = ["--ctx", str(ctx)] + (["--agent"] if use == "agents" else [])
    port = a.port or 8080
    start = a.start
    if not start:
        if not interactive:
            say("\n4/5  Starting it")
        if interactive:
            say("\n4/5  Starting it\n     1) start the server now, in this window (Ctrl+C stops it)\n"
                "     2) on-demand: a small listener that loads the model on the first request and lets go of the memory when idle\n"
                "     3) not now; just show me the commands")
            start = {"1": "server", "2": "on-demand", "3": "no"}.get(ask("     choose 1-3 [1]: ", "1"), "server")
        else:
            start = "server"
    else:
        say("\n4/5  Starting it")
    script = os.path.join(mc.HERE, "bin", "moe_cache.py")
    base = [sys.executable, script]
    server_cmd = base + ["server", model_path] + sargs + (["--port", str(port)] if port != 8080 else [])
    od_cmd = base + ["on-demand", model_path, "--port", str(port)] + sargs      # on-demand passes --ctx and --agent on to the server it starts
    cw = command_word()
    shown = {"server": f'{cw} server "{model_path}" ' + " ".join(sargs) + (f" --port {port}" if port != 8080 else ""),
             "on-demand": f'{cw} on-demand "{model_path}" --port {port} ' + " ".join(sargs)}
    url = f"http://127.0.0.1:{port}"
    if start == "no" or a.dry_run:
        say("     the commands (nothing was started):")
        say("       " + shown["server" if start != "on-demand" else "on-demand"])
        # LAUNCHER-1222 (4): --dry-run (and "just show me the commands") used to end here, so step 5 was never shown; it now says what step 5 would offer
        say("\n5/5  Coding agents" + (" (nothing connected: --dry-run)" if a.dry_run else " (nothing connected: the server was not started)"))
        found = [x for x in AGENTS if deps.which(x)]
        agents_lines(say, found, use, cw, url, a.agent, started=False)
        return 0
    cmd = server_cmd if start == "server" else od_cmd
    say("     starting: " + shown[start])
    child = deps.start(cmd)
    say("     loading the model; the first start can take a few minutes (it reads the file from the drive)...")
    waited, last, ready, other = 0, 0, False, None
    try:
        while True:
            # LAUNCHER-690: ready means OUR child is alive and what answers is OUR model; another process on the port (an older server, a squatter) is neither
            if child.poll() is not None:
                say(f"     it stopped with exit code {child.returncode}. `{cw} doctor \"{model_path}\"` says what is wrong."
                    + (f" (Something else answers on {url}: model {other}.)" if other else ""))
                return 1
            if deps.up(url, start == "on-demand") and child.poll() is None:
                name = None if start == "on-demand" else deps.served_model(url)
                if name is None or same_model(name, model_path, sargs):
                    ready = True
                    say(f"     ready: {url}  (chat page in your browser: {url})")
                    break
                other = name
            if waited >= a.wait:
                say(f"     still not answering after {a.wait} s; leaving it running. Check {url} later, or `{cw} doctor`."
                    + (f" (What answers on {url} is model {other}, not {os.path.basename(model_path)}: another server may hold the port.)" if other else ""))
                break
            deps.sleep(2)
            waited += 2
            if waited - last >= 30:
                last = waited
                say(f"     ... still loading ({waited} s)")
    except KeyboardInterrupt:
        stop_child(child)
        say("stopped while loading.")
        return 130
    except Exception as e:           # review finding 12: any other error here left the llama-server child running detached with nobody to stop it
        stop_child(child)
        say(f"     the launcher hit an error while waiting ({type(e).__name__}: {e}); the server it started was stopped.")
        return 1

    # 5/5 agents
    say("\n5/5  Coding agents")
    found = [x for x in AGENTS if deps.which(x)]
    if not ready:
        say(f"     the server is not answering yet, so no agent was connected (a config written now would point at nothing). When {url} answers:  {cw} connect NAME --write")
    elif not found or use != "agents":
        agents_lines(say, found, use, cw, url, a.agent, started=True)
    else:
        say(f"     found: {', '.join(found)}")
        want = []
        for x in found:
            if a.agent and a.agent != "all":
                if x == a.agent:
                    want.append(x)
                continue
            if a.agent == "all" or (interactive and ask(f"     connect {x} to this server (edits its config; the old one is kept as .bak)? [y/N]: ", "n") in ("y", "yes")):
                want.append(x)
        if a.agent and a.agent != "all" and a.agent not in found:
            say(f"     {a.agent} is not installed on this PC; skipped.")
        for x in want:
            if x == "claude":     # AGENTS-865: no settings.local.json with the key in the project folder; `launch claude` puts it in the child's environment only
                continue
            try:
                deps.connect([x, "--url", url, "--write"])
            except (SystemExit, Exception) as e:       # audit row 28: a write error (read-only config, bad JSON) is a message, not a traceback after the server is up
                say(f"     could not connect {x}: {e}")
        if "claude" in want:
            say(f"     Claude Code: nothing was written (its settings file would hold the API key). In another terminal start it with:  {cw} launch claude --url {url}\n"
                "     (the key goes only into Claude Code's own environment)")
        if not want:
            say(f"     not connected. Later:  {cw} connect NAME --write")

    say(f"\nRunning at {url}. Ctrl+C stops it." if child.poll() is None else "")
    try:
        rc = child.wait()
        return rc if rc >= 0 else 128 + -rc          # review finding 13: a signal ends a child with a NEGATIVE code (-2 for Ctrl+C); sys.exit(-2) was 254 in the shell, now 130 as shells report it
    except KeyboardInterrupt:
        stop_child(child)
        say("stopped.")
        return 0


if __name__ == "__main__":
    sys.exit(launch(sys.argv[1:]))
