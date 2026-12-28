#!/usr/bin/env python3
"""moe_cache.py on-demand: an always-on agent endpoint that starts the model only when an agent asks for it (the way Ollama works).

A small listener (standard library, a few MB of RAM) holds the agent port (default 8080). The first request that needs the model starts the
launcher in agent mode (`moe_cache.py server MODEL --agent ...`) on a private port, waits until it is ready and passes requests through, streaming
included. After --idle minutes (default 15) without a request the server is stopped and the RAM is free again; the next request starts it again.
The API key check (the stable per-user key, `moe_cache.py key`) and the localhost-only CORS rule sit in front, so a web page cannot wake the model.
Model listing (/v1/models, /props) is answered without starting the model, so agents can probe the endpoint for free.

  moe_cache.py on-demand MODEL.gguf [launcher options] [-- llama-server args]   remember this model and its options, then listen
  moe_cache.py on-demand                                                         listen with the remembered choice
  moe_cache.py on-demand MODEL2.gguf [launcher options] --add                    a second model (Ollama-style: the request's "model" picks
                                                                                 it; one runs at a time, the other is stopped first)
  moe_cache.py on-demand --remove NAME                                           forget an added model (NAME as /v1/models lists it)
  moe_cache.py on-demand [MODEL ...] --install-autostart                         start it at login (systemd --user unit / Windows Startup folder)
  moe_cache.py on-demand --remove-autostart | --stop | --status
"""
import argparse, hmac, ipaddress, http.client, json, math, os, re, shutil, signal, socket, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_cache as mc  # noqa: E402
mc.preload_lazy()      # this command's threads call mc.http(): the HTTP openers (SSL context) are built here, in the main thread, never first in a thread at exit (critic eb637984)
from moe_cache_wintool import win_tool  # noqa: E402
import moe_cache_stopevent as stopevent  # noqa: E402  (LAUNCHER-1765: graceful stop of the launcher on Windows)
from moe_cache_codecache import _code_of  # noqa: E402  (CLEANUP-1709: include files bin/mcmod_on_demand_<area>.py run into these globals)
_INC_DIR = os.path.dirname(os.path.realpath(__file__))   # realpath: a module reached through a file symlink finds its includes

WINDOWS = mc.WINDOWS


try:
    time.clock_gettime(time.CLOCK_BOOTTIME)           # decided ONCE: a clock that fails later must not swap to another clock in the middle of an interval
    _USE_BOOTTIME = True
except (AttributeError, OSError):                     # no such clock (macOS, Windows) or a kernel / container that refuses the id
    _USE_BOOTTIME = False


exec(_code_of(os.path.join(_INC_DIR, "mcmod_on_demand_proxy.py"), "mcmod_on_demand_proxy"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcmod_on_demand_serve.py"), "mcmod_on_demand_serve"), globals())


def _llama_server_flag(x):
    """The launcher's parser reads a shortened flag (--llama, --llama-s) as --llama-server; every option starting --ll is that one, so a prefix of at least --ll counts (L1)."""
    name = x.split("=", 1)[0]
    return len(name) >= 4 and "--llama-server".startswith(name) and name.startswith("--ll")


def last_llama_server_arg(args):
    """The value of the last --llama-server (either spelling, or a shortened flag the launcher accepts) in args, or None: the launcher uses the last one."""
    v = None
    for i, x in enumerate(args):
        if x == "--":
            break
        if _llama_server_flag(x):
            if "=" in x:
                v = x.split("=", 1)[1]
            elif i + 1 < len(args):
                v = args[i + 1]
    return v


def absolute_llama_server(args, found):
    """args with the LAST --llama-server (either spelling, shortened flags too) given as the absolute path of the program found, so what is saved works from any folder; earlier ones are left as typed (the launcher ignores them)."""
    out = list(args)
    stop = out.index("--") if "--" in out else len(out)
    for i in range(stop - 1, -1, -1):
        if _llama_server_flag(out[i]):
            if "=" in out[i]:
                out[i] = out[i].split("=", 1)[0] + "=" + os.path.abspath(found)
                break
            if i + 1 < len(out):
                out[i + 1] = os.path.abspath(found)
                break
    return out


def expand_launcher_flags(args):
    """args (up to a `--`) with each shortened launcher flag (--api, --por, --plan-j, --llama) written out in full, as the launcher's own parser (argparse) reads it; a flag it would refuse as ambiguous is left as typed (the dry run refuses it)."""
    options = mc.server_parser()._option_string_actions
    out = []
    for i, t in enumerate(args):
        if t == "--":
            return out + list(args[i:])         # what follows is llama-server's own: not the launcher's to read
        name, eq, val = t.partition("=")
        out.append(mc._resolve_opt(name, options) + eq + val if t.startswith("--") else t)
    return out


def saved_launcher_args(args):
    """The options of a saved choice as the backend runs them: shortened flags written out (expand_launcher_flags) and the options the listener sets itself (OWN) dropped: a
    choice saved before on-demand read shortened flags can hold `--por 9000`, which the launcher would read as --port and which beats the listener's own --port (N2)."""
    out, i = [], 0
    args = expand_launcher_flags(args)
    stop = args.index("--") if "--" in args else len(args)
    while i < len(args):
        t = args[i]
        if i < stop and t.split("=", 1)[0] in OWN:
            i += 2 if t == "--port" and i + 1 < stop else 1      # --port takes a value; the others are switches
            continue
        out.append(t)
        i += 1
    return out


def take_choice_key(args, flag="--api-key"):
    """Remove the --api-key words (or another secret's: TOOLS-1901 --hf-token) from a choice's args (in place) and return the key: the launcher's own words (before a `--`) by the
    launcher's rule (N1), the words after `--` by llama-server's (the next word is always the key); llama-server's, which comes last, wins (F1)."""
    stop = args.index("--") if "--" in args else len(args)
    head, tail = args[:stop], args[stop:]
    k_head = mc.take_secret_flag_from_args(head, flag, launcher_words=True)
    n = len(tail)
    k_tail = mc.take_secret_flag_from_args(tail, flag)
    if tail and all(t == "--" for t in tail) and len(tail) < n:
        tail = []                                   # the key was all that followed the `--`
    args[:] = head + tail
    return k_tail or k_head


def masked_args(args):
    """args as --status prints them: shortened flags written out, every --api-key and --hf-token value hidden (a choice saved before the secrets moved to their own files can still hold one)."""
    out, i = [], 0
    args = saved_launcher_args(args)
    stop = args.index("--") if "--" in args else len(args)
    while i < len(args):
        t = args[i]
        if t in SECRET_FLAGS and i + 1 < len(args) and not (i < stop and args[i + 1].startswith("--")):      # a launcher-side next option is no key (N1 of 41143620)
            out += [t, "(hidden)"]
            i += 2
            continue
        out.append(next((f + "=(hidden)" for f in SECRET_FLAGS if t.startswith(f + "=")), t))
        i += 1
    return out


def minutes_arg(s):
    """argparse type for --idle and --idle-release: minutes >= 0; inf means never stop (as in every earlier version). What the saved-file validator keeps, so the command never saves a value that is dropped on the next load."""
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of minutes: {s!r}")
    if v != v or v < 0:
        raise argparse.ArgumentTypeError(f"minutes are 0 or more (inf = never): {s!r}")
    return v


def on_demand(argv):
    ap = argparse.ArgumentParser(prog="moe_cache.py on-demand", allow_abbrev=False, description=__doc__.split("\n\n")[0],
                                 epilog="Any other option goes to `moe_cache.py server` (for example --ram 20, --mtp, --fast, --llama-server PATH); "
                                        "--agent is always on. The choice is kept in " + CHOICE_FILE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="model to serve (remembered; leave out to use the remembered one)")
    ap.add_argument("--port", type=mc.port_arg, help="the agents' port (default 8080; remembered)")
    ap.add_argument("--idle", type=minutes_arg, help="stop the model after this many minutes without a request (default 15; remembered)")
    ap.add_argument("--idle-release", type=minutes_arg, help="before that, give the expert cache's RAM back after this many minutes without a request "
                                                      "(the server keeps running, the next request needs no restart; default 5, 0 = off; remembered)")
    ap.add_argument("--concurrent", action="store_true", help="PROTOTYPE: keep all added models running at once, each with a fixed share of the memory cap, "
                                                            "the VRAM and its own CPU cores (default off: one at a time; not speed-tested; remembered)")
    ap.add_argument("--peers", action="store_true", help="PROTOTYPE, with --concurrent: the servers also trade memory at run time (a quiet one gives to a busy one) "
                                                       "through a folder of small status files; their share above is the start size (default off; remembered)")
    ap.add_argument("--start-timeout", type=int, default=900, help="seconds to wait for the model to load")
    ap.add_argument("--install-autostart", action="store_true", help="start the listener at login (systemd --user unit / Windows Startup folder)")
    ap.add_argument("--remove-autostart", action="store_true", help="undo --install-autostart and stop the listener")
    ap.add_argument("--remember-only", action="store_true", help="check and remember MODEL and its options, then return (no listener is started; the control page uses this, then runs the listener itself)")
    ap.add_argument("--stop", action="store_true", help="stop a running listener (and its model)")
    ap.add_argument("--status", action="store_true", help="print the remembered choice and whether the listener runs")
    ap.add_argument("--forget-key", action="store_true", help="remembering a default without --api-key keeps the custom key of an earlier one (a port or idle change "
                                                             "must not lock the agents out); this forgets it, and the launcher's own agent key applies again")
    ap.add_argument("--add", action="store_true", help="add MODEL as another model (the default stays); a request's \"model\" picks it")
    ap.add_argument("--remove", metavar="NAME", help="forget an added model (its name as /v1/models lists it)")
    extra = []
    if "--" in argv:
        i = argv.index("--"); argv, extra = argv[:i], argv[i:]
    a, rest = ap.parse_known_args(model_first(argv))
    rest = expand_launcher_flags(rest)       # F2: the launcher's parser reads --api as --api-key and --por as --port; so do the checks below
    srv = None
    if a.remove_autostart:
        return remove_autostart()
    if a.stop:
        return 0 if stop_running() else (say("on-demand: no listener is running") or 1)
    c = load_choice()
    if not c and not a.model and not (a.remove or a.add or a.status or rest or extra):
        from moe_cache_pick import picked           # the model `moe_cache.py pick --apply` chose (bin/moe_cache_pick.py)
        p = picked()
        if p:
            a.model, rest = p[0], ["--ctx", str(p[1])]
            say(f"on-demand: no model given: using the picked one, {os.path.basename(p[0])} (context {p[1]}; moe_cache.py pick)")
    if a.remove:
        if not c:
            raise SystemExit("no model chosen yet: moe_cache.py on-demand MODEL.gguf [launcher options]")
        keep = [e for e in c.get("extra") or [] if model_alias(e["model"], e.get("args", [])) != a.remove]
        if len(keep) == len(c.get("extra") or []):
            raise SystemExit(f"no added model named {a.remove} (the default {model_alias(c['model'], c.get('args', []))} is replaced, not removed: "
                             "on-demand MODEL.gguf)")
        c["extra"] = keep
        save_choice(c)
        say(f"on-demand: forgot {a.remove}; restart the listener to use the change")
        return 0
    if not (a.add or a.status or a.install_autostart):
        # bind before the option check below (a launcher dry run: 16 s on a Windows PC): the OS accepts connections into the backlog from
        # now on, so an agent that connects meanwhile is not refused; its request is answered once serve_forever runs
        port = a.port or (c or {}).get("port") or 8080
        if mc.port_busy(port):
            raise SystemExit(f"port {port} is already in use (another server, or on-demand already runs: moe_cache.py on-demand --status)")
        if not a.remember_only:
            srv = Server(("127.0.0.1", port), Handler)
    if a.remember_only and not a.model:
        raise SystemExit("--remember-only needs the model: moe_cache.py on-demand MODEL.gguf [options] --remember-only")
    if a.add and not a.model:
        raise SystemExit("give the model to add: moe_cache.py on-demand MODEL.gguf [options] --add")
    if a.add and not c:
        raise SystemExit("choose the default model first: moe_cache.py on-demand MODEL.gguf [options]; then add others with --add")
    if a.model or rest or extra:
        if not a.model:
            raise SystemExit("give the model first: moe_cache.py on-demand MODEL.gguf [options]")
        bad = [x for x in rest if x.split("=")[0] in OWN]
        if bad:
            raise SystemExit(f"on-demand sets {', '.join(sorted(set(bad)))} itself (the agents' port is on-demand's --port)")
        model = os.path.abspath(a.model)
        if not os.path.isfile(model):
            raise SystemExit(f"model file not found: {a.model}")
        args = rest + extra
        ukey = take_choice_key(args)       # AUD-029: the key goes to a 0600 file and the environment, never into on-demand.json or an argument list
        utoken = take_choice_key(args, "--hf-token")       # TOOLS-1901: the Hugging Face token the same way (file, and HF_TOKEN in the environment)
        if ukey and a.add:
            raise SystemExit("--api-key cannot be given with --add: every model uses the default model's key. Give the key with the default model, not with an added one")
        env = {k: os.environ[k] for k in ("LLAMA_SERVER", "MOE_CACHE_LIB") if os.environ.get(k)}   # autostart has no shell environment
        # check the options now (the launcher's plan, --plan-json, reads the model's header and refuses what it would refuse at start) rather than on the first agent request
        r = subprocess.run(LAUNCHER + [model, "--agent", "--plan-json", "--port", "1"] + args, capture_output=True, text=True,
                           env=dict(os.environ, **dict(env, **({"LLAMA_API_KEY": ukey} if ukey else {}), **({"HF_TOKEN": utoken} if utoken else {}))), timeout=600)
        if r.returncode:
            raise SystemExit("the launcher refused these options:\n" + on_demand_usage_hint((r.stderr or r.stdout).strip()[-1500:]))
        # the dry run does not start llama-server: check it exists now, not at the first agent request (a 503 then; audit 2026-10-29 A1), and
        # keep its full path, since autostart has no shell PATH
        ls = last_llama_server_arg(args) or env.get("LLAMA_SERVER") or mc.default_llama_server()      # the LAST --llama-server wins, as in the launcher
        found = ls if os.path.isfile(ls) else mc.shutil.which(ls)
        if not found:
            raise SystemExit(f"llama-server not found: {ls} (looked: {mc.ls_looked()}). Pass --llama-server PATH (after the model)" +
                             (r' or set it once: setx LLAMA_SERVER "C:\path\to\llama-server.exe" and open a new window' if mc.WINDOWS else " or set LLAMA_SERVER"))
        if last_llama_server_arg(args) is None:
            env["LLAMA_SERVER"] = os.path.abspath(found)
        else:
            args = absolute_llama_server(args, found)       # the login autostart has another working folder: a relative path typed here would not be found there
        if utoken:
            save_hf_token(utoken)            # one token per user: it belongs to the listener, not to one model
        if a.add:
            alias = model_alias(model, args)
            if alias == model_alias(c["model"], c.get("args", [])):
                raise SystemExit(f"{alias} is already the default model (give the second one another file or -- --alias NAME)")
            c["extra"] = [e for e in c.get("extra") or [] if model_alias(e["model"], e.get("args", [])) != alias] + [{"model": model, "args": args, "env": env}]
            c.update({k: v for k, v in (("port", a.port), ("idle", a.idle)) if v is not None})
            if a.idle_release is not None:
                c["idle_release"] = a.idle_release
            save_choice(c)
            say(f"on-demand: added {alias} ({os.path.basename(model)}) with {' '.join(args) or 'the default options'}; the default stays "
                f"{model_alias(c['model'], c.get('args', []))}. One model runs at a time; restart the listener to use the change")
            return 0
        else:
            old = c or {}
            if ukey:
                save_custom_key(ukey)
            elif a.forget_key:
                for _f in (CUSTOM_KEY_FILE, HF_TOKEN_FILE):
                    try:
                        os.unlink(_f)       # SERVER-624: only when asked; a new start without --api-key keeps the earlier custom key (and the Hugging Face token)
                    except OSError:
                        pass
            c = {"model": model, "args": args, "env": env, "port": a.port or old.get("port", 8080), "idle": old.get("idle", 15) if a.idle is None else a.idle,
                 "idle_release": old.get("idle_release", 5) if a.idle_release is None else a.idle_release}
            save_choice(c)
            say(f"on-demand: remembered {os.path.basename(model)} with {' '.join(args) or 'the default options'} ({CHOICE_FILE})"
                + (f"; the added models ({', '.join(model_alias(e['model'], e.get('args', [])) for e in old.get('extra') or [])}) are forgotten"
                   if old.get("extra") else ""))
        if a.remember_only:
            return 0
    elif not c and a.status:
        return status(None)          # --status with nothing chosen is an answer, not an error
    elif not c:
        from moe_cache_pick import pick_missing
        raise SystemExit("no model chosen yet: moe_cache.py on-demand MODEL.gguf [launcher options] (" +
                         (pick_missing() or "or let moe_cache.py pick choose one") + ")")
    elif a.port or a.idle is not None or a.idle_release is not None:
        c.update({k: v for k, v in (("port", a.port), ("idle", a.idle)) if v is not None})
        if a.idle_release is not None:
            c["idle_release"] = a.idle_release
        save_choice(c)
    if a.concurrent and c and not c.get("concurrent"):
        c["concurrent"] = True
        save_choice(c)
        say("on-demand: --concurrent (PROTOTYPE) remembered: the added models run at the same time, each with its own share of RAM, VRAM and CPU cores")
    if a.peers and c and not c.get("peers"):
        c["peers"] = True
        save_choice(c)
        say("on-demand: --peers (PROTOTYPE) remembered: with --concurrent the servers trade memory at run time")
    if a.status:
        return status(c)
    if a.install_autostart:
        return install_autostart()
    if sys.stdout is None:          # pythonw (Windows autostart) has no console: keep the start/stop lines in a file
        os.makedirs(mc.CACHE_DIR, exist_ok=True)
        sys.stdout = sys.stderr = open(LISTENER_LOG, "a", encoding="utf-8", buffering=1)
    port = c.get("port", 8080)
    if not WINDOWS:
        os.umask(0o077)
    b = Pool([Backend(e, idle_min=c.get("idle", 15), start_timeout=a.start_timeout, release_min=c.get("idle_release", 5)) for e in [c] + list(c.get("extra") or [])],
             concurrent=bool(c.get("concurrent")) and len(c.get("extra") or []) > 0, peers=bool(c.get("peers")))
    srv = serve(b, port, srv=srv)
    write_pid_file(port)
    d = b.bs[0]
    log(f"listening on http://127.0.0.1:{port}/v1 for {', '.join(x.alias for x in b.bs)} (context {d.ctx}); the model starts on the first request "
        f"and {idle_stops(d.idle)}" + (("; all models at once (--concurrent, prototype)" if b.concurrent else "; one model at a time") + ", the request's model name picks it" if len(b.bs) > 1 else "")
        + ". Connect agents: moe_cache.py connect hermes|opencode --write")
    def bye(sig, frame):
        raise KeyboardInterrupt
    if not WINDOWS:
        signal.signal(signal.SIGTERM, bye)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        try:
            b.stop("the listener was stopped")
        except RuntimeError:
            pass      # a stop/swap already in progress holds the server lock — its own thread finishes that stop
        try:
            if open(PID_FILE, encoding="utf-8").read().split()[0] == str(os.getpid()):
                os.remove(PID_FILE)
        except OSError:
            pass
    return 0
