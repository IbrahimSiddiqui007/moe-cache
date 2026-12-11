#!/usr/bin/env python3
"""moe_cache.py launch (bin/moe_cache_launch.py): the guided start's decisions on a fake machine, with fake pick output and answers piped in.
No model, no llama-server, no network, nothing downloaded or started: Deps is replaced by a fake that records what would have run.
   python3 tests/launch_test.py"""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-launch-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["HOME"] = os.environ["USERPROFILE"] = os.path.join(TMP, "home")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_launch as L  # noqa: E402
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

GIB = 2**30
MODEL = os.path.join(TMP, "models", "big.gguf")
os.makedirs(os.path.dirname(MODEL)); open(MODEL, "wb").write(b"x")

def rec(id_, name, size_gb, local=None, ctx=65536, use="agents", measured=None, fits=True, warns=()):
    return {"id": id_, "name": name, "use": use, "size": size_gb * 1e9, "ctx": ctx, "args": ["--ctx", str(ctx)], "engine": "stock llama.cpp (fits in RAM)",
            "measured": measured or "untested on this class of machine", "untested": not measured, "key": [("decode", "42 tok/s")] if measured else [],
            "why": [f"{name} fits"], "warnings": list(warns), "alternatives": [], "memory": {}, "local": local, "fits_disk": fits, "disk_missing": 0 if fits else 30e9,
            "download": None if local or not fits else {"size": size_gb * 1e9, "source": "https://huggingface.co/x/y", "folder": os.path.join(TMP, "dl"),
                                                        "steps": ["hf download x/y --include \"y.gguf\" --local-dir \"" + os.path.join(TMP, "dl") + "\""], "command": "hf download x/y"}}

class FakeProc:
    def __init__(self, cmd, dies=False):
        self.cmd, self.returncode, self.dies, self.waited = cmd, None, dies, False
        if dies: self.returncode = 3
    def poll(self): return self.returncode
    def wait(self, timeout=None): self.waited = True; self.returncode = 0; return 0
    def terminate(self): pass

class Fake(L.Deps):
    def __init__(self, answers=(), llama="/kit/llama/llama-server", local_first=False, agents=("opencode", "claude"), hf=True, dies=False, up_after=2):
        super().__init__()
        self.lines, self.answers, self.asked, self.started, self.connected, self.downloaded = [], list(answers), [], [], [], []
        self.llama_path, self.agents, self.hf, self.dies, self.up_after, self.polls = llama, agents, hf, dies, up_after, 0
        self.recs = [rec("bolt", "Alpha 35B", 22, local=MODEL if local_first else None, measured="decode 42 tok/s"), rec("qwen3.6-35b", "Beta 20B", 12, local=MODEL + ".b"), rec("flash-next-q2_0", "Gamma 8B", 5)]
        self.say = self.lines.append
        self.ask_fn = self._ask
    def _ask(self, q, default=""):
        self.asked.append(q)
        a = self.answers.pop(0) if self.answers else ""
        return a.strip().lower() or default
    def llama(self): return {"path": self.llama_path, "source": "test"}
    def machine(self, dirs, lp):
        return {"os": "test", "ram_total": 32 * GIB, "ram_cap": 28 * GIB, "gpu": "Test GPU", "vram": 8 * GIB, "disk_path": "/models", "disk_free": 300e9,
                "disk_kind": "SSD", "avx2": True, "avx512": False, "llama_build": 12064, "local": {}}
    def recommend(self, spec, use, model=None):
        r = next((x for x in self.recs if model in (None, x["id"])), self.recs[0])
        r = dict(r, use=use); r["alternatives"] = [{"id": "qwen3.6-35b", "name": "Beta 20B", "why": "smaller, already here"}, {"id": "flash-next-q2_0", "name": "Gamma 8B", "why": "smallest"}] if model is None else []
        return r
    def find_local(self, dirs): return {"bolt": MODEL}
    def which(self, n): return ("/bin/" + n) if (n == "hf" and self.hf) or n in self.agents else None
    def download(self, r): self.downloaded.append(r["id"]); return 0
    verify_err = None
    def verify(self, r, say): self.verified = getattr(self, "verified", []) + [r["id"]]; return self.verify_err
    def start(self, cmd): self.started.append(cmd); self.proc = FakeProc(cmd, self.dies); return self.proc
    def up(self, url, on_demand): self.polls += 1; return self.polls > self.up_after
    served = None
    def served_model(self, url): return self.served or os.path.basename(self.started[-1][3])       # the model the fake child was started with
    def connect(self, argv): self.connected.append(argv)
    def sleep(self, s): pass
    def text(self): return "\n".join(self.lines)

def run(fake, *argv):
    return L.launch(list(argv), fake)

# ---- 1. an interactive walk-through: agents, the 2nd model (already here), start the server, connect opencode but not claude ----
f = Fake(answers=["2", "2", "1", "y", "n"])
rc = run(f)
t = f.text()
check(rc == 0, "interactive walk-through ends 0")
check("RAM:" in t and "Test GPU" in t and "8.0 GiB" in t and "llama-server:  /kit/llama/llama-server" in t, "step 1 shows RAM, GPU/VRAM and the llama-server")
check(t.index("1) Alpha") < t.index("2) Beta") < t.index("3) Gamma"), "step 2 lists up to three models")
check("tok/s" not in t and "speed: figures follow in a later release" in t, "no speed figure in 0.3.9: the launch walk-through says they follow in a later release")
check("on this PC: no (download 22.0 GB" in t and "on this PC: yes" in t, "each model says whether it is already downloaded")
check(len(f.started) == 1 and f.started[0][2:4] == ["server", MODEL + ".b"] and "--agent" in f.started[0] and "65536" in f.started[0], f"it started the server for the chosen model in agent mode ({f.started[0][2:] if f.started else None})")
check(f.downloaded == [], "nothing was downloaded (the chosen model was here)")
check(f.connected == [["opencode", "--url", "http://127.0.0.1:8080", "--write"]], f"only the agent answered 'y' was connected ({f.connected})")
check(f.proc.waited, "it stays in the foreground until the server ends")
print("\n----- sample transcript (interactive, answers: 2, 2, 1, y, n) -----"); print(t); print("----- end of sample -----\n")

# ---- 2. a model that is not here: no download without an explicit yes ----
f = Fake(answers=["", "1", "", "n"])             # use=chat, model 1 (needs download), answer n
rc = run(f, "--start", "no")
check(rc == 2 and f.downloaded == [] and "Not downloaded" in f.text() and "hf download x/y" in f.text(), "download refused: the exact command is printed, nothing downloaded")
f = Fake(answers=["", "1", "y", "", ""])
rc = run(f)
check(f.downloaded == ["bolt"] and rc == 0 and f.started and f.started[0][3] == MODEL, "download only after 'y', then the downloaded file is started")
f = Fake()
rc = run(f, "--yes", "--use", "agents")
check(rc == 0 and f.downloaded == [] and f.started and f.started[0][3] == MODEL + ".b", "--yes alone never downloads; it takes the model that is already here")
f = Fake()
rc = run(f, "--yes", "--model", "bolt")
check(rc == 2 and f.downloaded == [] and f.started == [] and "--download" in f.text(), "--yes --model <not here>: prints the command, mentions --download, downloads nothing")
f = Fake()
rc = run(f, "--yes", "--model", "bolt", "--download")
check(rc == 0 and f.downloaded == ["bolt"] and f.started, "--download is the explicit yes")
_nh = L.needs_hf
L.needs_hf = lambda r: True           # a catalogue row without sha256 + bytes still goes through `hf`
f = Fake(hf=False, answers=["", "1", "y"])
rc = run(f)
check(rc == 2 and f.downloaded == [] and "pip install -U huggingface_hub" in f.text(), "no hf tool (row fetched by `hf`): says how to get it, downloads nothing")
L.needs_hf = _nh
f = Fake(hf=False, answers=["", "1", "y"])
rc = run(f)
check("pip install -U huggingface_hub" not in f.text() and f.downloaded, "no hf tool, row with sha256 + bytes: our own resumable download runs, `hf` is not asked for (critic m8)")
f = Fake(answers=["", "1"])
f.recs[0]["fits_disk"] = False; f.recs[0]["download"] = None; f.recs[0]["disk_missing"] = 30e9
rc = run(f)
check(rc == 1 and "too little room" in f.text() and f.started == [], "not enough disk: said plainly, nothing started")

# ---- 3. scripts: flags only ----
f = Fake()
rc = run(f, "--yes", "--model", MODEL)
check(rc == 0 and f.asked == [] and f.started[0][2:] [:2] == ["server", MODEL] and "--agent" not in f.started[0] and "32768" in f.started[0], "--yes --model FILE: no question asked, chat server started")
check(f.connected == [], "...and no agent connected without --agent")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode")
check(rc == 0 and "--agent" in f.started[0] and f.connected == [["opencode", "--url", "http://127.0.0.1:8080", "--write"]], "--agent opencode: agent mode, connects only that one")
f = Fake(agents=("opencode", "claude", "hermes"))
rc = run(f, "--yes", "--model", MODEL, "--agent")
check([c[0] for c in f.connected] == ["hermes", "opencode"] and "launch claude" in f.text(), f"bare --agent: every agent found except claude, which gets no config file (AGENTS-865) ({[c[0] for c in f.connected]})")
class FakeBadConnect(Fake):       # audit row 28: a connect that fails with a write error (not SystemExit) is a message, not a traceback
    def connect(self, argv): raise PermissionError("config is read-only")
f = FakeBadConnect(agents=("opencode",))
try:
    rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode"); err = None
except Exception as e:
    rc, err = None, e
check(err is None and rc == 0 and "could not connect opencode: config is read-only" in f.text(), f"a connect that raises OSError: said, the launch goes on ({err!r}, rc {rc})")
f = Fake(agents=())
rc = run(f, "--yes", "--model", MODEL, "--agent", "claude")
check(rc == 0 and f.connected == [] and "not installed" in f.text(), "--agent NAME that is not installed: said, skipped")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--start", "on-demand", "--port", "9090", "--use", "agents")
check(f.started[0][2:] == ["on-demand", MODEL, "--port", "9090", "--ctx", "65536", "--agent"], f"--start on-demand: the listener on the chosen port, with the chosen context and agent mode (AUD-042) ({f.started[0][2:]})")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--start", "on-demand", "--use", "chat")
check("--agent" not in f.started[0] and "32768" in f.started[0], "on-demand for plain chat: no --agent, the chat context")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--dry-run")
check(rc == 0 and f.started == [] and "nothing was started" in f.text(), "--dry-run starts nothing")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--start", "no")
check(rc == 0 and f.started == [], "--start no: prints the commands only")
# LAUNCHER-1222 (4) and (2): --dry-run and --start no reach step 5 and say what it offers; a plain-chat start names the short `launch --agent` line and the connect step
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--dry-run", "--use", "agents")
t = f.text()
check(rc == 0 and "5/5  Coding agents (nothing connected: --dry-run)" in t and "connect opencode|claude --url http://127.0.0.1:8080 --write" in t and f.connected == [],
      "--dry-run shows step 5 with the connect command for the agents found, connects nothing")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--start", "no", "--use", "chat")
t = f.text()
check("5/5" in t and "launch --agent" in t and "stop this server" not in t and "connect opencode|claude" in t, "--start no, plain chat: step 5 names `launch --agent` and the connect step")
f = Fake()
rc = run(f, "--yes", "--model", MODEL, "--use", "chat")
t = f.text()
check("stop this server and run" in t and "launch --agent" in t and "connect opencode|claude" in t and f.connected == [], "plain chat with agents found: `launch --agent`, then connect is offered")
f = Fake(agents=())
rc = run(f, "--yes", "--model", MODEL, "--dry-run")
check("none of hermes, opencode, claude found" in f.text(), "--dry-run with no agent installed says so in step 5")
# the command word: the installer's command (install.json / .installed) when moe-cache is not on the PATH
import tempfile, json as _json
_saved_here, _saved_which = L.mc.HERE, L.shutil.which
try:
    with tempfile.TemporaryDirectory() as td:
        kit = os.path.join(td, "root", "kit"); os.makedirs(kit)
        shim = os.path.join(td, "root", "bin", "moe-cache.cmd"); os.makedirs(os.path.dirname(shim)); open(shim, "w").close()
        L.mc.HERE = kit
        L.shutil.which = lambda n: None
        check(L.command_word().startswith('"') and "moe_cache.py" in L.command_word(), "no record, not on the PATH: interpreter and file")
        with open(os.path.join(td, "root", "install.json"), "w", encoding="utf-8") as fh:
            _json.dump({"command": shim}, fh)
        check(L.command_word() == shim, f"install.ps1 record (-NoPath): the installed command's full path ({L.command_word()})")
        os.remove(os.path.join(td, "root", "install.json"))
        cur = os.path.join(td, "pre", "current"); os.makedirs(cur); sh2 = os.path.join(td, "b in", "moe-cache"); os.makedirs(os.path.dirname(sh2)); open(sh2, "w").close()
        with open(os.path.join(td, "pre", ".installed"), "w") as fh:
            fh.write(f"version=9\nprefix={td}/pre\ncommand={sh2}\n")
        L.mc.HERE = cur
        check(L.command_word() == f'"{sh2}"', f"install.sh record: the command, quoted when the path has a space ({L.command_word()})")
        L.shutil.which = lambda n: "/usr/bin/moe-cache" if n == "moe-cache" else None
        check(L.command_word() == "moe-cache", "on the PATH: just moe-cache")
finally:
    L.mc.HERE, L.shutil.which = _saved_here, _saved_which

# ---- 3b. the download is checked against models.json (AUD-030) ----
f = Fake(); f.verify_err = "the downloaded file does not match the catalogue: x. Nothing was started."
rc = run(f, "--yes", "--model", "bolt", "--download")
check(rc == 1 and f.downloaded == ["bolt"] and f.started == [] and "does not match" in f.text(), "a download whose checksum is wrong is not started")
f = Fake(); f.verify_err = "bad"
rc = run(f, "--yes", "--model", "bolt", "--download", "--no-verify")
check(rc == 0 and f.started and not getattr(f, "verified", None), "--no-verify skips the check")
f = Fake()
rc = run(f, "--yes", "--model", "bolt", "--download")
check(rc == 0 and f.verified == ["bolt"] and "checksum ok" in f.text(), "a good download is verified, then started")
# the real check, on small files and a fake catalogue entry
import hashlib
D = os.path.join(TMP, "vdl"); os.makedirs(D)
open(os.path.join(D, "a.gguf"), "wb").write(b"hello model")
good = hashlib.sha256(b"hello model").hexdigest()
real = L.Deps()
orig = L.pk.CAT
L.pk.CAT = {"t": {"files": [{"name": "a.gguf", "path": "a.gguf", "bytes": 11, "sha256": good}]}}
lines = []
r_ = {"id": "t", "download": {"folder": D}}
check(real.verify(r_, lines.append) is None, "Deps.verify: a file with the right sha256 passes")
L.pk.CAT = {"t": {"files": [{"name": "a.gguf", "path": "a.gguf", "bytes": 11, "sha256": "0" * 64}]}}
check("does not match" in (real.verify(r_, lines.append) or ""), "Deps.verify: a wrong sha256 is reported")
L.pk.CAT = {"t": {"files": [{"name": "b.gguf", "path": "b.gguf", "bytes": 11, "sha256": good}]}}
check("missing" in (real.verify(r_, lines.append) or ""), "Deps.verify: a missing file is reported")
L.pk.CAT = orig

f = Fake(); rc = run(f, "--yes", "--model", MODEL, "--agent", "claude")
check(f.connected == [] and "launch claude --url http://127.0.0.1:8080" in f.text(), "--agent claude: no settings file written, the key-free `launch claude` line is printed (AGENTS-865, replaces the AUD-083 export lines)")
f = Fake(); rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode")
check("export ANTHROPIC" not in f.text(), "...and only for Claude Code")

# ---- 3c. waiting for the model (AUD-041) ----
class Wait(Fake):
    def up(self, url, od): return False
f = Wait(); rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode", "--wait", "4")
check(f.connected == [] and "not answering yet" in f.text() and "ready:" not in f.text(), "--wait runs out: no agent is connected to a server that is still loading")
class Ctrl(Fake):
    def up(self, url, od): raise KeyboardInterrupt
f = Ctrl(); f.terminated = False
rc = run(f, "--yes", "--model", MODEL)
check(rc == 130 and "stopped while loading" in f.text() and f.connected == [], "Ctrl+C while loading: no traceback, the server is stopped, exit 130")

class Boom(Fake):
    def up(self, url, od): raise OSError("boom")
f = Boom(); f.terminated = False
rc = run(f, "--yes", "--model", MODEL)
check(rc == 1 and "hit an error while waiting" in f.text() and "OSError" in f.text() and f.proc.waited and f.connected == [], "review 12: an error other than Ctrl+C while loading stops the child (stop_child waits for it) and exits 1, no traceback")
class Sig(Fake):
    def start(self, cmd):
        p = super().start(cmd); p.wait = lambda timeout=None: -2; return p
f = Sig(); rc = run(f, "--yes", "--model", MODEL)
check(rc == 130, f"review 13: a child ended by Ctrl+C (wait() = -2) exits 130, not 254 (got {rc})")
f = Fake(); rc = run(f, "--yes", "--model", MODEL)
check(rc == 0, "review 13: a child that ends 0 still exits 0")

# ---- 3d. LAUNCHER-690: ready needs our own live child and our own model ----
class Squat(Fake):
    def up(self, url, od): return True                  # something answers on the port from the start
f = Squat(); f.dies = True
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode")
check(rc == 1 and "ready:" not in f.text() and f.connected == [], "our child died but something else answers on the port: not ready, no agent connected")
f = Squat(); f.served = "some-other-model.gguf"
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode", "--wait", "4")
check("ready:" not in f.text() and f.connected == [] and "some-other-model.gguf" in f.text() and "another server may hold the port" in f.text(), "another model answers: not ready, and the message names it")
f = Fake(); f.served = os.path.basename(MODEL).replace(".gguf", "-00001-of-00003.gguf")
rc = run(f, "--yes", "--model", MODEL)
check("ready:" in f.text(), "our own model (first shard name of a split file) answers: ready")
f = Fake(); rc = run(f, "--yes", "--model", MODEL)
check("ready:" in f.text(), "our child alive and our model: ready, as before")
# agent mode starts the server with --alias (default_alias: the file name; an Ollama blob: its tag), so that is the name /v1/models reports
f = Fake(); f.served = "my-agent-alias"; _da = L.mc.default_alias; L.mc.default_alias = lambda p: "my-agent-alias"
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode")
L.mc.default_alias = _da
check("ready:" in f.text() and f.connected, f"the server reports its alias (agent mode): ready ({f.text()[-160:]!r})")
_blob = os.path.join(TMP, "models", "sha256-" + "a" * 64); open(_blob, "wb").write(b"x")
f = Fake(); f.served = "qwen3.6-35b-a3b"; L.mc.default_alias = lambda p: "qwen3.6-35b-a3b"
rc = run(f, "--yes", "--model", _blob, "--agent", "opencode")
L.mc.default_alias = _da
check("ready:" in f.text(), "an Ollama blob (sha256-... file name) served under its tag: ready")
f = Fake(); f.served = "unrelated-alias"
rc = run(f, "--yes", "--model", MODEL, "--agent", "opencode", "--wait", "4")
check("ready:" not in f.text(), "an alias that is not ours: still not ready")

# ---- 4. things that go wrong ----
f = Fake(llama=None)
rc = run(f, "--yes", "--model", MODEL)
check(rc == 1 and f.started == [] and "NOT FOUND" in f.text() and "LLAMA_SERVER" in f.text(), "no llama-server: stops at step 1 with the way out")
f = Fake(dies=True)
rc = run(f, "--yes", "--model", MODEL)
check(rc == 1 and "exit code 3" in f.text() and "doctor" in f.text(), "the server dies while loading: exit code and `doctor` are named")
f = Fake()
rc = run(f, "--yes", "--model", os.path.join(TMP, "nope.gguf"))
check(rc == 1 and f.started == [], "--model FILE that does not exist: stops")
f = Fake()
rc = run(f, "--yes", "--model", "no-such-candidate")
check(rc == 1 and f.started == [], "--model NAME that is unknown: stops and lists the names")
f = Fake(answers=[])            # EOF on every question: the defaults
rc = run(f)
check(rc == 2 or rc == 0, "closed input takes the defaults and never downloads")
check(f.downloaded == [], "...no download on EOF")

# ---- 5. the real command line ----
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "launch", "--help"], capture_output=True, text=True, timeout=60)
check(r.returncode == 0 and "--yes" in r.stdout and "--agent" in r.stdout and "--download" in r.stdout, "`moe_cache.py launch --help` lists the flags")
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py")], capture_output=True, text=True, timeout=60)
check("launch" in (r.stdout + r.stderr), "the command overview names launch")
env = dict(os.environ, LLAMA_SERVER=os.path.join(TMP, "no-such"))
r = subprocess.run([sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "launch", "--yes", "--model", MODEL, "--dry-run"], capture_output=True, text=True, timeout=120, env=env, stdin=subprocess.DEVNULL)
check(r.returncode in (0, 1) and "This PC" in r.stdout, f"the real command runs on this machine without crashing (exit {r.returncode})")

print("FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
