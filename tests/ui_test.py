#!/usr/bin/env python3
"""Control page (GUI1, bin/moe_cache_ui.py) without a model: fake GGUF files, a mocked planner and a fake launcher that answers /health and
prints the lines llama-server and the plugin print (timings, 'moe-cache-stats {json}'). Linux and Windows; standard library only.
   python3 tests/ui_test.py"""
import http.client, json, os, socket, sys, tempfile, threading, time, urllib.error, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-ui-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")          # before the import: the launcher reads it once
os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP, "config")        # 'connect opencode --write' writes here, not into the real config
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ui as ui  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# ---- ENGINE-2062 critic F4: a missing nvidia-smi is looked for again after _SMI_RETRY_S, not never ----
def _f4():
    import subprocess as _sp
    calls = []
    real_run, real_mono, real_glob = ui.subprocess.run, ui.time.monotonic, ui.glob.glob
    t = [1000.0]
    def fake_run(*a, **k):
        calls.append(1)
        raise FileNotFoundError("nvidia-smi")
    try:
        ui.subprocess.run, ui.time.monotonic, ui.glob.glob = fake_run, (lambda: t[0]), (lambda pat: [])
        ui._VRAM_CACHE.update(ts=0.0, val=None, has_smi=None, smi_miss=0.0)
        ui.vram_now(ttl=0); ui.vram_now(ttl=0)
        check(len(calls) == 1, "F4: a missing nvidia-smi is not run again at once")
        t[0] += ui._SMI_RETRY_S + 1
        ui.vram_now(ttl=0)
        check(len(calls) == 2, "F4: after _SMI_RETRY_S it is looked for again")
        t[0] += 0.5
        check(ui.vram_now(ttl=2.0) is None and len(calls) == 2, "F4: within the TTL the shared sample answers, no new run")
    finally:
        ui.subprocess.run, ui.time.monotonic, ui.glob.glob = real_run, real_mono, real_glob
        ui._VRAM_CACHE.update(ts=0.0, val=None, has_smi=None, smi_miss=0.0)
_f4()

# ---- fake models ----
models = os.path.join(TMP, "models")
os.makedirs(os.path.join(models, "sub")); os.makedirs(os.path.join(models, ".hidden"))
def touch(p, n=1024):
    with open(os.path.join(models, p), "wb") as f:
        f.write(b"GGUF" + b"\0" * (n - 4))
touch("Small-MoE-Q4_K_M.gguf")
touch("sub/Big-UD-IQ2_XXS-00001-of-00002.gguf", 2000); touch("sub/Big-UD-IQ2_XXS-00002-of-00002.gguf", 3000)
touch("mmproj-Small-F16.gguf"); touch(".hidden/Secret-Q8_0.gguf"); touch("notes.txt")
ui.default_folders = lambda: [models]
ui.ollama_roots = lambda: []

found = ui.find_models([models])
names = [m["name"] for m in found]
check(names == ["Big-UD-IQ2_XXS", "Small-MoE-Q4_K_M"], f"model list: split model once, projector and hidden folders left out ({names})")
big = next(m for m in found if m["name"].startswith("Big"))
small = next(m for m in found if m["name"].startswith("Small"))
check(big["size"] == 5000 and big["quant"] == "UD-IQ2_XXS" and small["quant"] == "Q4_K_M", "sizes add up over the parts; quant from the name")

# ---- quant from the header (Ollama's blobs have no name) and measured speeds by model family ----
import struct
def gguf_header(path, kv):
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)))
        for k, v in kv:
            f.write(struct.pack("<Q", len(k)) + k.encode())
            if isinstance(v, str):
                f.write(struct.pack("<IQ", 8, len(v)) + v.encode())
            else:
                f.write(struct.pack("<II", 4, v))
blob = os.path.join(TMP, "sha256-0123")
gguf_header(blob, [("general.architecture", "qwen35moe"), ("qwen35moe.block_count", 41), ("qwen35moe.expert_count", 256), ("general.file_type", 15)])
check(ui.header_quant(blob) == "Q4_K_M", f"quant from general.file_type ({ui.header_quant(blob)})")
m = ui.measured(blob, 21.7e9)
check(m == [] and not ui.catalogue.SHOW_MEASURED_SPEED, "v0.3.9 shows no measured speed table (SHOW_MEASURED_SPEED False)")
ui.catalogue.SHOW_MEASURED_SPEED = True
m = ui.measured(blob, 21.7e9)
check(len(m) == 4 and "22.6" in m[1] and m[1].startswith("laptop,"), "measured speeds for a known model family and size (Qwen3.6-35B Q4_K_M), switch on")
check(m[3].startswith("PC, 32 GB RAM"), f"measured: the PC's row too ({m[3]})")

fnx = os.path.join(TMP, "fnx-blob")
gguf_header(fnx, [("general.architecture", "qwen4exp"), ("qwen4exp.block_count", 48), ("qwen4exp.expert_count", 512), ("general.file_type", 15)])
mf = ui.measured(fnx, 68.0e9)
check(any("stock 14.89 tok/s, njae 21.94" in r for r in mf) and any(r.startswith("PC, 16 GB RAM") and "stock" not in r for r in mf),
      f"measured: Flash-Next IQ2_XS on the PC, and the --ram 16 row without a stock number ({mf})")
mq = ui.measured(fnx, 66.4e9)
check(len(mq) == 1 and "stock 18.41 tok/s, njae 22.16" in mq[0] and "Q2_0" in mq[0], f"measured: Flash-Next Q2_0 gets its own row, not IQ2_XS's (closest size; {mq})")
check(any("njae 21.94" in r for r in ui.measured(fnx, 67.5e9)), "measured: a size nearer IQ2_XS still gets IQ2_XS")
m122 = os.path.join(TMP, "q122-blob")
gguf_header(m122, [("general.architecture", "qwen35moe"), ("qwen35moe.block_count", 48), ("qwen35moe.expert_count", 256)])
check(any("stock 15.95 tok/s, njae 19.73" in r and "RESULTS 61" in r for r in ui.measured(m122, 36.6e9)), "measured: the 122B row is RESULTS 61's re-measure (+24 %)")
ui.catalogue.SHOW_MEASURED_SPEED = False
check(ui.measured(blob, 30e9) == [], "no measured speeds for another size of the same family")

# ---- the plan and its reasons (planner mocked) ----
PLAN = {"arch": "qwen3moe", "layers": 48, "experts": 128, "used": 8, "n_cpu_moe": 40, "cache_GiB": 6.0, "cpu_experts_GiB": 18.0,
        "free_vram_GiB": 7.5, "note": ""}
TUNE = {"n_cpu_moe": 38, "ub": 1024, "gpu_cache_mib": 0, "why": ["10 layers of experts stay on the GPU", "micro-batch 1024"]}
# the page asks the launcher for its plan (ui.launcher_view -> mc.launch_plan); here the plan's planner answer and tuner answer are mocked, the stock-or-plugin rule is the launcher's own
_planner = [lambda path, ctx, ram, vram, kv="f16": dict(PLAN)]
_partial = [False]                                   # True: the mocked launcher takes the partial-offload branch for a model that fits in RAM
def fake_view(path, ram, vram, ctx, mode, agent, engine, mtp, ls, leave_room=False, no_long_prompt=False):
    info = _planner[0](path, ctx, ram, vram)          # a RuntimeError here is the planner's refusal
    stock = ui.mc.decide(path, ram, plugin_wanted=engine == "plugin" or mode in ("fast", "hybrid"), stock_wanted=engine == "stock")[0]
    t = dict(TUNE)
    if stock and engine != "stock" and _partial[0] and int(t["n_cpu_moe"]) > 0:
        stock = False                                # the launcher's plugin_for_partial_offload (v0.3.8): fits in RAM, expert layers on the CPU -> the plugin (own cases in planner_test.py)
    lp = ui.mc.LaunchPlan()                          # the real class: the page now asks it for its numbers (ENGINE-029)
    lp.engine, lp.n_cpu_moe, lp.ub, lp.kv_q8 = "stock" if stock else "plugin", str(t["n_cpu_moe"]), str(t["ub"]), mode == "fast"
    lp.planner_info, lp.tuned, lp.planner_error = info, t, None
    return lp
real_view, ui.launcher_view = ui.launcher_view, fake_view

p = ui.plan_model(small["path"], ram="2")
check(p["kind"] == "stock" and "fits in RAM" in p["verdict"], f"model + 1.5 GB under the RAM budget: stock ({p['verdict']})")
check("launcher keeps stock" in p["verdict"], f"stock verdict names the launcher's rule ({p['verdict']})")
check(p["summary"].startswith("Stock llama-server: the model") and "keeps stock here" in p["summary"] and "fastest" not in p["summary"]
      and "only helps models bigger than RAM" not in p["summary"], f"summary: why stock ({p['summary']})")
# fits in RAM, some expert layers stay on the CPU: the launcher runs the plugin, the page says so with README's evidence
_partial[0] = True
p = ui.plan_model(small["path"], ram="2")
check(p["kind"] == "cache" and "fits in RAM" in p["verdict"] and "stay on the CPU" in p["verdict"], f"fits in RAM, experts on the CPU: runs with njae ({p['verdict']})")
check(any("+10 to +29" not in r and "did not reproduce" in r and "our test laptop" in r and "1.06x" not in r and "%" not in r for r in p["reasons"]) and not any("+10 to +29" in r for r in p["reasons"] + [p["summary"]]),
      "partial offload: reasons carry the honest evidence (no +10 to +29 % claim, labelled our test laptop / PC)")
check("fits in" in p["summary"] and "expert executor" in p["summary"] and "1.07x" not in p["summary"] and "likely be faster" not in p["summary"], f"partial offload: summary ({p['summary']})")
p = ui.plan_model(small["path"], ram="2", engine="stock")
check(p["kind"] == "stock", f"--stock still gives stock when the plugin would run ({p['verdict']})")
TUNE["n_cpu_moe"] = 0
p = ui.plan_model(small["path"], ram="2")
check(p["kind"] == "stock" and "every expert fits the GPU" in p["verdict"] and "right choice" in p["summary"], f"fits in RAM, all experts fit the GPU: stock ({p['verdict']}; {p['summary']})")
TUNE["n_cpu_moe"] = 38
_partial[0] = False
p = ui.plan_model(small["path"], ram="1")
check(p["kind"] == "cache" and p["verdict"] == "runs with njae (bigger than free RAM)", f"over the budget: runs with njae, said as what happens ({p['verdict']})")
check(any("10 of 48 layers keep their experts on the GPU" in r for r in p["reasons"]), "reasons: GPU layers from the tuner (as the launcher)")
check(any("holds 33 %" in r for r in p["reasons"]), "reasons: share of the CPU experts the cache holds")
check(any(r.startswith("tuner: ") for r in p["reasons"]), "reasons: the tuner's own lines")
check(p["summary"].startswith("njae: the model") and "keeps 33 %" in p["summary"] and "not byte-identical" in p["summary"] and "same as stock" not in p["summary"], f"summary: why njae, Default mode ({p['summary']})")
p = ui.plan_model(small["path"], ram="1", mode="exact")
check("same as stock" in p["summary"] and any("exact (--exact)" in r for r in p["reasons"]), f"summary + reason: Exact mode keeps the stock promise ({p['summary']})")
p = ui.plan_model(small["path"], ram="1", mode="default")
check(any(r.startswith("default: ") and "differ slightly from plain llama.cpp" in r and "long-prompt mode" in r and "f16 KV cache" in r for r in p["reasons"]), "reasons: Default mode says what the launcher's defaults do (f16 KV, long-prompt not measured: LAUNCHER-1354)")
p = ui.plan_model(small["path"], ram="1", engine="stock")
check(p["kind"] == "stock" and "Run as Stock" in p["summary"] and "compare" in p["summary"], f"summary: stock as asked, model bigger than RAM ({p['summary']})")
p = ui.plan_model(small["path"], ram="2", engine="plugin")
check(p["kind"] == "cache" and "as you chose" in p["summary"] and "stock would likely be faster" in p["summary"], f"summary: plugin on a model that fits ({p['summary']})")
p = ui.plan_model(small["path"], ram="2", mode="fast")
check(p["kind"] == "cache" and "needs the plugin" in p["verdict"], f"--fast keeps the plugin even when the model fits ({p['verdict']})")
TUNE["n_cpu_moe"] = 0
p = ui.plan_model(small["path"], ram="1")
check(p["kind"] == "gpu" and "nothing to do" in p["summary"], f"every expert layer on the GPU ({p['verdict']}; {p['summary']})")
TUNE["n_cpu_moe"] = 38
_planner[0] = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no expert tensors (blk.N.ffn_{gate,up,down,gate_up}_exps) found: this does not look like a MoE GGUF"))
p = ui.plan_model(small["path"], ram="1")
check(p["kind"] == "dense" and "cannot plan" not in p["verdict"] and p["summary"].startswith("Dense model"), f"AUDIT-PUBLIC 2: a dense model the planner cannot plan gets the dense verdict ({p['verdict']})")
_mk = ui.model_kind; ui.model_kind = lambda path: "moe"         # a MoE file whose planner failed keeps the old error verdict
p = ui.plan_model(small["path"], ram="1")
ui.model_kind = _mk
check(p["kind"] == "error" and any("not a MoE model" in r for r in p["reasons"]), "planner error: shown with the planner's own words")
check(p["summary"].startswith("The planner could not read"), f"summary: planner error ({p['summary']})")
_planner[0] = lambda path, ctx, ram, vram, kv="f16": dict(PLAN)

args = ui.server_args({"model": "m.gguf", "port": 8123, "ctx": 32768, "ram": 12, "mode": "fast", "agent": True})
check(args[:2] == ["m.gguf", "--port"] and "--fast" in args and "--agent" in args and args[-2:] == ["--", "--metrics"] and "12.0" in args,
      "launcher arguments: " + " ".join(args))
_b = {"model": "m.gguf", "agent": True}
for _mode, _want in (("default", False), ("exact", True), ("fast", False), ("hybrid", False)):
    _a = ui.server_args(dict(_b, mode=_mode))
    check(("--exact" in _a) == _want, f"mode {_mode}: --exact passed = {_want} ({' '.join(_a)})")
check("--exact" not in ui.server_args({"model": "m.gguf"}) and "--exact" in ui.server_args({"model": "m.gguf", "mode": "exact"}), "no mode set = Default (no --exact)")
check("--fast" in ui.server_args(dict(_b, mode="fast")) and "--hybrid" in ui.server_args(dict(_b, mode="hybrid")), "Fast / Hybrid unchanged")
check("--exact" not in ui.server_args(dict(_b, mode="exact", engine="stock")) and "--stock" in ui.server_args(dict(_b, mode="exact", engine="stock")), "stock engine: --stock, no --exact")
check("--exact" not in ui.server_args(dict(_b, mode="exact", approx="safe")), "an --approx tier does not get --exact")
import types
_hs = types.SimpleNamespace(known=lambda m: m, store=types.SimpleNamespace(ls="llama-server"))
_set = lambda d: ui.Handler.settings(_hs, dict({"model": "m.gguf"}, **d))["mode"]
check(_set({"mode": "exact"}) == "exact" and _set({"mode": "default"}) == "default" and _set({}) == "default" and _set({"mode": "bogus"}) == "default",
      "saved settings: a saved 'exact' stays Exact; none or unknown = Default")
check(_set({"mode": "fast", "engine": "stock"}) == "exact" and _set({"mode": "fast"}) == "fast", "saved settings: stock engine forces Exact, Fast stays")
# an Exact that older pages saved without being asked becomes Default once; one chosen on this page (mode_rev) stays
_old = {"last": {"model": "m.gguf", "mode": "exact", "ctx": 8192}}
check(ui.migrate_mode(_old) and _old["last"]["mode"] == "default" and _old["last"]["mode_rev"] == ui.MODE_REV, "saved Exact without mode_rev (old page) becomes Default, once")
_new = {"last": {"mode": "exact", "mode_rev": ui.MODE_REV}}
check(not ui.migrate_mode(_new) and _new["last"]["mode"] == "exact", "an Exact saved by this page (mode_rev) stays Exact")
check(not ui.migrate_mode({"last": {"mode": "fast"}}) and not ui.migrate_mode({}) and not ui.migrate_mode({"last": None}) and not ui.migrate_mode([]), "Fast / Hybrid / nothing saved / odd shapes: untouched")
check(ui.Handler.settings(_hs, {"model": "m.gguf", "mode": "exact"})["mode_rev"] == ui.MODE_REV, "every mode the page saves carries mode_rev")
# `pick --apply` writes a recommendation into "last": it must not leave an Exact behind (it did: mode "exact", kept for good by a mode_rev from an earlier page launch)
_pk = ui.picker.apply({"id": "x", "name": "X", "use": "chat", "ctx": 8192, "args": "", "local": "/m/x.gguf"}, {"last": {"mode": "fast", "mode_rev": ui.MODE_REV}})
check(_pk["last"]["mode"] == "default" and "--exact" not in ui.server_args(dict(_pk["last"])), "pick --apply sets Default, not a leftover Exact (and a page launch of it passes no --exact)")
import tempfile as _tf
_d = _tf.mkdtemp(); _f = os.path.join(_d, "ui.json")
json.dump({"folders": [], "last": {"model": "m.gguf", "mode": "exact"}}, open(_f, "w"))
_sv = (ui.SETTINGS_FILE, ui.picker.SETTINGS_FILE); ui.SETTINGS_FILE = ui.picker.SETTINGS_FILE = _f
try:
    _st = ui.Store("llama-server")
    _disk = json.load(open(_f))
    check(_st.saved["last"]["mode"] == "default" and _disk["last"]["mode"] == "default" and _disk["last"]["mode_rev"] == ui.MODE_REV, "the page's store migrates a saved Exact in ui.json when it starts, and writes it back")
    _st.saved["last"]["mode"] = "exact"; _st.save("last")
    _st2 = ui.Store("llama-server")
    check(_st2.saved["last"]["mode"] == "exact", "...and an Exact chosen afterwards (saved with mode_rev) survives the next start")
finally:
    ui.SETTINGS_FILE, ui.picker.SETTINGS_FILE = _sv

check("KEY" in ui.shown_command({"model": "m.gguf", "api_key": "secret"}) and "secret" not in ui.shown_command({"model": "m.gguf", "api_key": "secret"}),
      "the shown command hides the API key")
# AUD-044: the shown command runs in the user's shell (PowerShell on Windows: quoting for & ( ) ^ and spaces, the key as $env:, not NAME=value)
_sc = {"model": "C:\\Users\\Ann & Bob (x)\\m^1.gguf", "api_key": "secret"}
_w, _p = ui.shown_command(_sc, windows=True), ui.shown_command(_sc, windows=False)
check(_w.startswith("$env:LLAMA_API_KEY = 'KEY'; njae-server ") and "'C:\\Users\\Ann & Bob (x)\\m^1.gguf'" in _w and "secret" not in _w and "LLAMA_API_KEY=KEY" not in _w,
      f"AUD-044: Windows form quotes & ( ) ^ and spaces, key as $env: ({_w})")
check("$env" not in ui.shown_command({"model": "m.gguf"}, windows=True), "AUD-044: no key, no prefix")
check("it''s a.gguf" in ui.shown_command({"model": "it's a.gguf"}, windows=True), "AUD-044: a single quote is doubled in the Windows form")
check(_p.startswith("LLAMA_API_KEY=KEY njae-server ") and '"C:\\Users\\Ann & Bob (x)\\m^1.gguf"' in _p, f"AUD-044: other systems keep NAME=value and double quotes ({_p})")

# --dry-run must reach the launcher, not llama-server (it went after the -- once)
seen = []
ui.subprocess.run, real_run = (lambda cmd, **kw: seen.append(cmd) or type("R", (), {"stdout": "", "stderr": ""})()), ui.subprocess.run
ui.dry_run({"model": "m.gguf"})
ui.subprocess.run = real_run
check(seen and seen[0].index("--plan-json") < seen[0].index("--"), "--plan-json (the launch plan) goes to the launcher, before the --")
check(len(seen) == 2 and seen[1].index("--dry-run") < seen[1].index("--"), "a launcher without --plan-json is asked with --dry-run, before the --")

# ---- a fake launcher: serves /health and /slots, prints the plugin's lines, runs until stopped ----
fake = os.path.join(TMP, "fake_launcher.py")
with open(fake, "w") as f:
    f.write(r'''
import json, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = {"/health": {"status": "ok"}, "/slots": [{"id": 0, "is_processing": False, "n_prompt_tokens": 4100, "n_ctx": 8192}], "/v1/models": {"data": [{"id": "fake-moe"}]},
                "/props": {"default_generation_settings": {"n_ctx": 65536}}}.get(self.path)
        self.send_response(200 if body is not None else 404); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/detokenize":
            body = {"content": "You are opencode, an interactive CLI tool" if q["tokens"][:3] == [11, 22, 33] else "Hello"}
            self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(body).encode()); return
        if self.path == "/v1/chat/completions" and q["messages"][-1]["content"] in ("SLOW-HEAD", "SLOW-STREAM"):    # SERVER-015: a llama-server that goes silent
            if q["messages"][-1]["content"] == "SLOW-STREAM":
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "Hel"}}]}).encode() + b"\n\n"); self.wfile.flush()
            time.sleep(2.5); return
        if self.path == "/v1/chat/completions":         # the page's own chat: streamed; the page server must have added the key
            ok = self.headers.get("Authorization") == "Bearer sekrit-123" and q["stream"] is True and q.get("temperature") == 0.5 and set(q["messages"][-1]) == {"role", "content"}
            self.send_response(200 if ok else 401); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            if not ok:
                self.wfile.write(json.dumps({"error": {"message": "Invalid API Key"}}).encode()); return
            for piece in ("Hel", "lo"):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n"); self.wfile.flush()
            t = {"predicted_n": 2, "predicted_per_second": 25.0, "predicted_ms": 80.0, "prompt_n": 5, "prompt_per_second": 500.0, "cache_n": 0, "draft_n": 4, "draft_n_accepted": 3}
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": t}).encode() + b"\n\ndata: [DONE]\n\n"); return
        assert self.path == "/completion" and q["temperature"] == 0 and q["seed"] == 42 and q["cache_prompt"] is False
        t = {"predicted_n": q["n_predict"] if q.get("ignore_eos") else min(q["n_predict"], 149), "predicted_per_second": 20.0 + len(q["prompt"]) % 7 - (10.0 if "--stock" in sys.argv else 0), "prompt_n": len(q["prompt"]) // 4, "prompt_per_second": 300.0}
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"content": "x", "timings": t}).encode())
srv = HTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
import os
print("fake: argv has the key: %s, LLAMA_API_KEY set: %s" % (any("sekrit" in x for x in sys.argv), bool(os.environ.get("LLAMA_API_KEY"))), flush=True)
print("fake: agent snippet apiKey auto-key-ABCDEFGH", flush=True)
print("njae: GPU AMD Radeon RX 9070 XT (Vulkan0): 15.00 GiB free (test)", flush=True)
print("njae: AMD GPU on Windows, driver older than 32.0.32015.7029: --ctx-checkpoints 0 (test)", flush=True)
if "--stock" in sys.argv:
    print("njae: --stock: running stock llama-server (test)", flush=True)
else:
    print("njae: experts of 38 layers stay on the CPU and are managed by the cache; profile /tmp/x.usage; plugin loaded by preload", flush=True)
print("njae: prompt cache: up to 2048 MiB of host RAM keeps finished conversations for reuse (--cache-ram); llama-server's default number of slots, 8 checkpoints per slot. To change it: moe-cache-server ... -- --cache-ram MiB (test)", flush=True)
print("njae: MTP on: the model has an MTP head (1 layer) and llama-server has draft-mtp: --spec-type draft-mtp --spec-draft-n-max 2 (test)", flush=True)
print(f"njae: web UI and API will be at http://127.0.0.1:{port}", flush=True)
time.sleep(0.5)
print("prompt eval time =     100.00 ms /    50 tokens (    2.00 ms per token,   500.00 tokens per second)", flush=True)
print("       eval time =    1000.00 ms /    25 tokens (   40.00 ms per token,    25.00 tokens per second)", flush=True)
print("njae: warm session: restored a saved agent conversation (4096 tokens) into slot 0 in 1.0 s", flush=True)
print("njae: warm session: saved slot 0 (4096 tokens, 120 MB) in 0.5 s", flush=True)
for _ in range(2):
    print("0.01.002.003 W njae: warning: the expert cache shrank from 10.0 to 8.0 GiB because the rest of llama-server now uses 3.0 GiB", flush=True)
print('moe-cache-stats {"hits":90,"misses":10,"read_bytes":0,"resident_bytes":6000000000,"budget":7000000000}', flush=True)
time.sleep(1.0)
print('moe-cache-stats {"hits":170,"misses":30,"read_bytes":50000000,"resident_bytes":6500000000,"budget":7000000000}', flush=True)
while True:
    time.sleep(1)
''')
ui.LAUNCHER = [sys.executable, fake]
AUTO_KEY = "auto-key-ABCDEFGH"
ui.KEY_CMD = [sys.executable, "-c", f"print('{AUTO_KEY}')"]           # the launcher's `key` command (option C), faked

TOKEN = "test-token-123"
srv = ui.make_server(0, "llama-server", token=TOKEN)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"

def req(path, body=None, headers=None):
    h = dict({"X-MoeCache-Token": TOKEN}, **(headers or {}))
    h = {k: v for k, v in h.items() if v is not None}
    if body is not None:
        h.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else None, h)
    try:
        with urllib.request.urlopen(r, timeout=30) as x:
            return x.status, x.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

st, page = req("/")
check(st == 200 and "<title>moe-cache</title>" in page and "/api/status" in page, "GET / serves the page")

# ---- security review (2026-10-26): frame protection, per-run token, Sec-Fetch-Site, body cap, ranges, CSV ----
def raw(method, path, headers=None, body=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse(); data = r.read(); c.close()
    return r.status, r.getheader, data.decode(errors="replace")
# SERVER-011 (2026-11-03): no cookie at all. The link hands the token over once inside the page (a <meta>), the page keeps it in memory and sends
# the X-MoeCache-Token header on every request.
st, hdr, page = raw("GET", "/?t=" + TOKEN)
check(st == 200 and hdr("Set-Cookie") is None and f'<meta name="moe-token" content="{TOKEN}">' in page and "<title>moe-cache</title>" in page,
      f"the launcher's link serves the page with the token inside it and sets no cookie ({st}, {hdr('Set-Cookie')})")
check(hdr("Referrer-Policy") == "no-referrer" and hdr("Cache-Control") == "no-store", "the page with the token: no-referrer, no-store")
st, hdr, page = raw("GET", "/", {"X-MoeCache-Token": TOKEN})
check(st == 200 and "<title>moe-cache</title>" in page and hdr("Set-Cookie") is None, "the page loads with the header")
st, hdr, page = raw("GET", "/", {"Cookie": f"moe_cache_ui_{srv.server_address[1]}={TOKEN}"})
check(st == 403 and TOKEN not in page, "the old cookie is no longer accepted for the page")
for path in ("/api/status", "/api/system", "/api/key", "/api/chats", "/api/log", "/api/sessions", "/api/share", "/api/bench", "/api/models", "/api/busy", "/api/servers"):
    st, hdr, body = raw("GET", path, {"Cookie": f"moe_cache_ui_{srv.server_address[1]}={TOKEN}"})
    check(st == 403 and hdr("Set-Cookie") is None and TOKEN not in body, f"SERVER-011: {path} refused without the header (the old cookie does not count) ({st})")
    check(raw("GET", path + ("&" if "?" in path else "?") + "t=" + TOKEN)[0] == 403, f"SERVER-011: {path} refused with the token in the query")
check(raw("GET", "/api/status", {"X-MoeCache-Token": TOKEN})[0] == 200 and raw("GET", "/api/status", {"X-MoeCache-Token": TOKEN})[1]("Set-Cookie") is None,
      "SERVER-011: /api/status with the header: 200, no Set-Cookie")
st, _, _ = raw("POST", "/api/stop", {"Content-Type": "application/json", "Cookie": f"moe_cache_ui_{srv.server_address[1]}={TOKEN}"}, b"{}")
check(st == 403, "SERVER-011: POST with only the old cookie: 403")
# the page (index.html) itself: nothing but the header carries the token (no cookie, no storage, no EventSource, every fetch sends it)
import re
_html = open(ui.PAGE, encoding="utf-8").read()
check("document.cookie" not in _html and "EventSource" not in _html and not re.search(r"(?:local|session)Storage[^;\n]*(?:TOKEN|token)", _html), "SERVER-011: the page never stores the token")
_fetches = re.findall(r"fetch\([^)]*?\)?[^\n]*", _html)
check(_fetches and all("authHeaders(" in f or "headers: authHeaders" in f for f in _fetches), f"SERVER-011: every fetch() in the page sends the token header ({_fetches})")
check(hdr("X-Frame-Options") == "DENY" and "frame-ancestors 'none'" in (hdr("Content-Security-Policy") or "") and "frame-src 'none'" in hdr("Content-Security-Policy"),
      "1: no framing (X-Frame-Options DENY, CSP frame-ancestors 'none'); the page has no frames either (own chat)")
st, hdr, _ = raw("GET", "/api/status")
check(st == 403 and hdr("X-Frame-Options") == "DENY", "1: the headers are on errors too")
st, _, page = raw("GET", "/")
check(st == 403 and "?t=" in page, "2: the page without the token: 403 and how to open it")
check(req("/api/status", headers={"X-MoeCache-Token": None})[0] == 403, "2: /api without the token: 403")
check(req("/api/status", headers={"X-MoeCache-Token": "wrong"})[0] == 403, "2: /api with a wrong token: 403")
check(req("/api/stop", {}, headers={"X-MoeCache-Token": None})[0] == 403, "2: POST without the token: 403")
check(raw("GET", "/?t=wrong")[0] == 403, "2: a wrong token in the link: 403")
check(req("/api/status", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403, "3: GET with Sec-Fetch-Site cross-site: 403")
check(req("/api/status", headers={"Sec-Fetch-Site": "same-site"})[0] == 403, "3: GET from another port of 127.0.0.1 (same-site): 403")
check(req("/api/status", headers={"Sec-Fetch-Site": "none"})[0] == 403, "3: an API call typed into the address bar (none): 403")
check(req("/api/status", headers={"Sec-Fetch-Site": "same-origin"})[0] == 200, "3: same-origin: allowed")
check(req("/api/stop", {}, headers={"Sec-Fetch-Site": "cross-site"})[0] == 403, "3: POST cross-site: 403")
check(req("/api/status", headers={"Origin": "http://attacker.example"})[0] == 403, "3: GET with a foreign Origin: 403")
check(raw("GET", "/", {"Sec-Fetch-Site": "none", "X-MoeCache-Token": TOKEN})[0] == 200, "3: opening the page itself (none) works")
# audit 2026-10-27: the browser gets a private file:// page that forwards to the link (no token in its command line, readable in /proc)
st, hdr, page = raw("GET", "/?t=" + TOKEN, {"Sec-Fetch-Site": "cross-site"})
check(st == 200 and hdr("Set-Cookie") is None and f'content="{TOKEN}"' in page, f"S1: the link opened from the launcher's file page serves the page with the token, no cookie ({st})")
check(raw("GET", "/?t=wrong", {"Sec-Fetch-Site": "cross-site"})[0] == 403, "S1: a cross-site link with a wrong token: 403")
check(raw("GET", "/", {"Sec-Fetch-Site": "cross-site", "X-MoeCache-Token": TOKEN})[0] == 403, "S1: cross-site without the link token stays refused")
check(raw("GET", "/api/status?t=" + TOKEN, {"Sec-Fetch-Site": "cross-site"})[0] == 403, "S1: the cross-site exception is for the page link only")
check(raw("GET", "/?t=%C3%A9")[0] == 403 and req("/api/status", headers={"X-MoeCache-Token": "\u00e9"})[0] in (400, 403),
      "S1: a non-ASCII token is refused, not a dropped connection")
opened = []
import webbrowser as _wb
real_wb, _wb.open = _wb.open, (lambda u: opened.append(u))
try:
    ui.open_page("http://127.0.0.1:1/?t=secret-x")
finally:
    _wb.open = real_wb
fpath = urllib.request.url2pathname(urllib.parse.urlparse(opened[0]).path) if opened else ""
check(opened and opened[0].startswith("file:") and "secret-x" not in opened[0] and "secret-x" in open(fpath, encoding="utf-8").read()
      and (os.name == "nt" or (os.stat(fpath).st_mode & 0o077) == 0), f"S1: the browser is given a private file, not the token ({opened})")
# AUD-039: the launcher page is deleted when the UI exits (atexit and the end of ui()), not only by the 60 s timer
ui.remove_launch_files()
check(not os.path.exists(fpath) and ui._LAUNCH_FILES == [], "AUD-039: the launcher page with the token is removed on exit, before the 60 s timer")
import subprocess
_code = ("import sys, webbrowser; sys.path.insert(0, %r); import moe_cache_ui as u; webbrowser.open = lambda url: print(url); "
         "u.open_page('http://127.0.0.1:1/?t=secret-y')") % os.path.dirname(os.path.abspath(ui.__file__))
_o = subprocess.run([sys.executable, "-c", _code], capture_output=True, text=True, timeout=60)     # exits at once, long before the 60 s timer
_lp = urllib.request.url2pathname(urllib.parse.urlparse(_o.stdout.strip()).path) if _o.stdout.strip().startswith("file:") else ""
check(_o.returncode == 0 and _lp and not os.path.exists(_lp), f"AUD-039: a UI that exits within 60 s leaves no launcher page in the temp folder ({_o.stdout.strip()!r} {_o.stderr[-200:]})")
st, _, _ = raw("POST", "/api/folders", {"Content-Type": "application/json", "X-MoeCache-Token": TOKEN, "Content-Length": str(70000)}, b"x" * 70000)
check(st == 413, f"5: a body over 64 KiB is refused ({st})")
check(ui.Handler.timeout == 30, "5: a handler timeout is set")
for bad in ({"ram": "nan"}, {"ram": "inf"}, {"vram": "-1"}, {"ctx": "2000000"}, {"ctx": "1e400"}, {"port": "70000"}):
    st, body = req("/api/start", dict({"model": small["path"]}, **bad))
    check(st == 400, f"7: {bad} refused ({body[:80]})")
st, _ = req("/api/plan?model=" + urllib.request.quote(small["path"]) + "&ram=nan")
check(st == 400, "7: the plan checks the same ranges")
check([ui.csv_safe(x) for x in ("=cmd|' /C calc'!A0", "+1", "-2", "@SUM(1)", "\uff20x", "Qwen.gguf", 12.5)] ==
      ["'=cmd|' /C calc'!A0", "'+1", "'-2", "'@SUM(1)", "'\uff20x", "Qwen.gguf", "12.5"], "9: CSV cells that would run as formulas get an apostrophe")
check(req("/api/command?model=x")[0] == 404, "4: /api/command is POST only")
st, body = req("/api/models")
check(st == 200 and len(json.loads(body)["models"]) == 2, "GET /api/models")
st, body = req("/api/plan?model=" + urllib.request.quote(small["path"]) + "&ram=1&ctx=8192&mode=exact")
check(st == 200 and json.loads(body)["kind"] == "cache", "GET /api/plan")
st, _ = req("/api/plan?model=" + urllib.request.quote(os.path.join(TMP, "elsewhere.gguf")))
check(st == 400, "a model that is not in the list is refused")
st, _ = req("/api/status", headers={"Host": "attacker.example:80"})
check(st == 403, "a foreign Host header is refused (DNS rebinding)")
st, _ = req("/api/stop", {}, headers={"Origin": "http://attacker.example"})
check(st == 403, "a POST from a foreign origin is refused")
# TOOLS-1913: a refused POST has its body read before the answer, so Windows does not reset the connection on the unread bytes (WinError 10053 in this test)
import io as _io
class _Stub:
    def __init__(self, n, got):
        self.headers, self.rfile, self.close_connection, self.sent = {"Content-Length": str(n)} if got is not None else {}, _io.BytesIO(b"x" * (got or 0)), False, None
    def send(self, code, body):
        self.sent = code
        return code
for _n, _closes in ((100, False), (0, False), (ui.MAX_BODY, False), (ui.MAX_BODY + 1, True)):
    _s = _Stub(_n, _n)
    check(ui.Handler.refuse_post(_s, 403, {}) == 403 and _s.close_connection == _closes and (_s.rfile.tell() == (0 if _closes else _n)),
          f"TOOLS-1913: a refused POST of {_n} bytes: answered 403, body read {'not ' if _closes else ''}before it, connection {'closed' if _closes else 'kept'} {(_s.sent, _s.close_connection, _s.rfile.tell())}")
_s = _Stub(5, None)
_s.headers = {"Content-Length": "abc"}
check(ui.Handler.refuse_post(_s, 403, {}) == 403 and _s.close_connection, "TOOLS-1913: a refused POST with an unreadable length is answered and the connection is closed")
for _i in range(20):
    st, _ = req("/api/stop", {"x": "y" * 3000}, headers={"Origin": "http://attacker.example"})
    if st != 403:
        break
check(st == 403 and _i == 19, f"TOOLS-1913: 20 refused POSTs with a body in a row all get their 403 ({st}, {_i})")
st, _ = req("/api/stop", {}, headers={"Content-Type": "text/plain"})
check(st == 403, "a POST that is not JSON is refused (no simple cross-site form posts)")
check(srv.server_address[0] == "127.0.0.1", "listens on 127.0.0.1 only")

with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
st, _ = req("/api/bench", {})
check(st == 400, "no benchmark without a running model")
st, body = req("/api/chat", {"messages": [{"role": "user", "content": "hi"}]})
check(st == 400 and "no model is running" in body, f"chat: no answer without a running model ({st})")
st, body = req("/api/agents")
check(st == 200 and [a["agent"] for a in json.loads(body)["agents"]] == ["opencode", "hermes"] and json.loads(body)["url"] is None, "GUI-025: /api/agents reads the agents' config files back (no server running: no url)")
# GUI-022: Start on first request = `moe_cache.py on-demand MODEL ...` (remember) and then the listener as the child; a fake stands in for both
fake_od = os.path.join(TMP, "fake_on_demand.py")
open(fake_od, "w").write(r'''import http.server, json, os, sys, threading
log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "od_calls.json")
calls = json.load(open(log)) if os.path.exists(log) else []
calls.append(sys.argv[1:]); json.dump(calls, open(log, "w"))
if sys.argv[1:]:                                   # remember step: `on-demand MODEL --port P ...`
    print("on-demand: remembered " + os.path.basename(sys.argv[1]), flush=True)
    if "--ctx" in sys.argv and sys.argv[sys.argv.index("--ctx") + 1] == "777":
        sys.exit(3)
    if "--remember-only" in sys.argv:              # like the real command: without this flag it goes on as the listener and never returns (GUI-776, GUI-777)
        sys.exit(0)
port = int(json.load(open(log + ".port")))
state = ["idle"]
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"status": "ok", "on_demand": state[0]}).encode())
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0)); state[0] = "ready"
        ok = self.headers.get("Authorization") == "Bearer " + os.environ.get("EXPECT_KEY", "?")
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "hi" if ok else "NOKEY"}}]}).encode() + b"\\n\\ndata: [DONE]\\n\\n")
print("on-demand: listening", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
''')
with socket.socket() as sck:
    sck.bind(("127.0.0.1", 0)); od_port = sck.getsockname()[1]
def own_port(p):
    """The fake launcher / listener of these tests does not write the record a real launcher writes while it holds a port (mc.OwnsPort); write it, as the real one would, so the page may send the launcher's key there."""
    os.makedirs(ui.mc.SERVER_DIR, exist_ok=True)
    open(os.path.join(ui.mc.SERVER_DIR, f"{p}.pid"), "w").write(str(os.getpid()))
own_port(od_port)
json.dump(od_port, open(os.path.join(TMP, "od_calls.json.port"), "w"))
ui.ON_DEMAND_CMD = [sys.executable, fake_od]
os.environ["EXPECT_KEY"] = AUTO_KEY
st, body = req("/api/start", {"model": small["path"], "on_demand": True, "port": od_port, "api_key": "typed-key-1"})
check(st == 400 and "agent key" in body, "on-demand: a typed API key is refused (the listener uses the launcher's agent key)")
st, body = req("/api/start", {"model": small["path"], "on_demand": True, "port": od_port, "ctx": 777})
time.sleep(1.5)
odx = json.loads(req("/api/status")[1]); check(odx["state"] == "exited", f"on-demand: the listener is not started when the remember step is refused ({st} {body[:80]} {odx['state']})")
# TOOLS-1902: the page has no route for model-server words (only a group start sets llama_extra, with core-slice flags): words sent in the body are not used, so a
# key or token in them reaches neither the on-demand step's command line nor the page's log
st, body = req("/api/start", {"model": small["path"], "on_demand": True, "port": od_port, "ctx": 777, "llama_extra": ["--api-key", "K-UI1902", "--hf-token", "hf_UI1902"]})
time.sleep(1.5)
_od_calls = json.dumps(json.load(open(os.path.join(TMP, "od_calls.json"))))
_od_log = json.dumps(json.loads(req("/api/log?since=0")[1])["lines"])
check("K-UI1902" not in _od_calls and "hf_UI1902" not in _od_calls and "--api-key" not in _od_calls, "TOOLS-1902: words a request sends as llama_extra are not passed to the on-demand step")
check("K-UI1902" not in _od_log and "hf_UI1902" not in _od_log, "TOOLS-1902: and are not in the page log")
_real_oda = ui.on_demand_args
ui.on_demand_args = lambda s: [s["model"], "--api-key", "K-UI1902-2", "--ctx", "777", "--remember-only", "--", "--hf-token=hf-UI1902-2"]     # a later route that lets words through
try:
    st, body = req("/api/start", {"model": small["path"], "on_demand": True, "port": od_port, "ctx": 777})
    time.sleep(1.5)
finally:
    ui.on_demand_args = _real_oda
_od_log = json.dumps(json.loads(req("/api/log?since=0")[1])["lines"])
check("ui: njae on-demand" in _od_log and "K-UI1902-2" not in _od_log and "hf-UI1902-2" not in _od_log and "(hidden)" in _od_log, "TOOLS-1902: the on-demand log line hides a key and a token that reach it")
_mw = ui.masked_words(["m.gguf", "--port", "1", "--", "--api-key", "K-UI1902", "--hf-token=hf_UI1902", "--alias", "a", "--hf-token", "hf2"])
check(_mw == ["m.gguf", "--port", "1", "--", "--api-key", "(hidden)", "--hf-token=(hidden)", "--alias", "a", "--hf-token", "(hidden)"], f"TOOLS-1902: the log line hides the value of --api-key and --hf-token in both forms ({_mw})")
check(ui.masked_words(["--api-key"]) == ["--api-key"] and ui.masked_words([]) == [], "TOOLS-1902: a trailing --api-key with no value and an empty list are left alone")
st, body = req("/api/start", {"model": small["path"], "on_demand": True, "port": od_port, "ctx": 8192, "mode": "exact"})
check(st == 200 and json.loads(req("/api/system")[1])["on_demand"] is True, f"on-demand: Start on first request is accepted; /api/system says so ({st})")
deadline, odst = time.time() + 20, ""
while time.time() < deadline:
    odst = json.loads(req("/api/status")[1])["state"]
    if odst == "waiting":
        break
    time.sleep(0.3)
check(odst == "waiting", f"on-demand: the page shows waiting while the model is not loaded ({odst})")
calls = json.load(open(os.path.join(TMP, "od_calls.json")))
check(calls[-2][0] == small["path"] and "--port" in calls[-2] and "--agent" not in calls[-2] and "--" in calls[-2] and calls[-1] == [],
      f"on-demand: remembered with the page's settings (no --agent, the listener adds it), then the listener runs bare ({calls[-2][:5]})")
st, body = req("/api/chat", {"messages": [{"role": "user", "content": "hi"}]})
check(st == 200 and '"hi"' in body and "NOKEY" not in body, f"on-demand: the page's chat reaches the listener with the agent key ({st})")
deadline = time.time() + 10
while time.time() < deadline and json.loads(req("/api/status")[1])["state"] != "ready":
    time.sleep(0.3)
check(json.loads(req("/api/status")[1])["state"] == "ready", "on-demand: ready once the listener says the model is loaded")
st, _ = req("/api/stop", {})
deadline = time.time() + 15
while time.time() < deadline and json.loads(req("/api/status")[1])["state"] not in ("stopped", "exited"):
    time.sleep(0.3)
check(json.loads(req("/api/status")[1])["state"] in ("stopped", "exited"), "on-demand: Stop ends the listener (state)")
check(not ui.mc.port_busy(od_port), "on-demand: Stop really ends the listener (its port is free again; GUI-777)")
ui.ON_DEMAND_CMD = [sys.executable, "-c", "raise SystemExit(9)"]
st, body = req("/api/start", {"model": small["path"], "port": port, "ram": "1", "ctx": 8192, "mode": "exact", "agent": True, "api_key": "sekrit-123"})
check(st == 200, f"POST /api/start ({body[:120]})")
st, _ = req("/api/start", {"model": small["path"], "port": port + 1})
check(st == 400, "a second start while one runs is refused")
deadline, status = time.time() + 30, {}
while time.time() < deadline:
    status = json.loads(req("/api/status")[1])
    if status["state"] == "ready" and status["cache"].get("hit_rate") is not None:
        break
    time.sleep(0.3)
check(status.get("state") == "ready", f"the server becomes ready ({status.get('state')})")
check(status.get("mode") == "njae exact + MTP", f"mode (and MTP) from the launcher's log ({status.get('mode')})")
check(status.get("last", {}).get("decode_tps") == 25.0 and status["last"].get("prefill_tps") == 500.0, "decode and prefill tok/s from the timing lines")
c = status.get("cache", {})
check(abs((c.get("hit_rate") or 0) - 0.8) < 1e-9, f"recent hit rate from two snapshots: 80/100 ({c.get('hit_rate')})")
check(abs((c.get("hit_rate_total") or 0) - 0.85) < 1e-9 and c.get("budget") == 7e9, "total hit rate and the cache budget")
check((c.get("read_mbs") or 0) > 0, f"Logical expert reads MB/s from read_bytes ({c.get('read_mbs')})")
check(f"--port {port}" in status.get("command", ""), "the status shows the launcher command")
d = status.get("decisions", [])
check(len(d) == 5 and d[0].startswith("GPU AMD Radeon") and d[1].startswith("AMD GPU on Windows") and d[2].startswith("experts of 38 layers") and d[3].startswith("prompt cache: up to 2048 MiB")
      and d[4].startswith("MTP on:"),
      f"what the launcher decided, up to its URL line, without the prefix ({d})")
import re as _re
w = [x for x in status.get("warnings", []) if not _re.match(r"ERROR: ld\.so: object '/usr/NX/lib/libnxegl\.so' from LD_PRELOAD cannot be preloaded \(cannot open shared object file\): ignored\.$", x["line"])]   # TEST-678: only this laptop's NoMachine library message (/usr/NX/lib/libnxegl.so); any other LD_PRELOAD failure, e.g. the plugin's own, stays a warning
check(len(w) == 1 and w[0]["count"] == 2 and w[0]["line"].startswith("njae: warning: the expert cache shrank"),
      f"the shrink warning is lifted out of the log, once, counted, without llama-server's prefix ({w})")
check("sekrit" not in json.dumps(status), "the API key is not in the status")
check(status.get("api_key") == {"in_use": True, "source": "typed on this page", "ends": "-123"}, f"API key in use, masked, typed on the page ({status.get('api_key')})")
st, body = req("/api/key")
check(st == 200 and json.loads(body)["key"] == "sekrit-123", "Copy key: /api/key gives the key in use")
check(req("/api/key", headers={"X-MoeCache-Token": None})[0] == 403, "Copy key: not without the page token")

# ---- the page's own chat (3-pane page): streamed through the page server, which adds llama-server's API key ----
HI = {"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi", "shown": "hi", "files": []}], "temperature": 0.5}
st, body = req("/api/chat", HI)
ev = [json.loads(l[6:]) for l in body.splitlines() if l.startswith("data: {")]
text = "".join((((e.get("choices") or [{}])[0]).get("delta") or {}).get("content", "") for e in ev)
check(st == 200 and text == "Hello" and body.rstrip().endswith("data: [DONE]") and any((e.get("timings") or {}).get("draft_n_accepted") == 3 for e in ev),
      f"chat: streamed answer, timings (MTP drafts) passed through, key added by the page server ({st}, {text!r})")
check("sekrit" not in body, "chat: the key is not in the stream")
moe = [e["moe"] for e in ev if "moe" in e]
check(len(moe) <= 1 and all(set(m) == {"hits", "misses", "hit_rate"} for m in moe), f"chat: at most one per-answer cache event ({moe})")
for bad, what in (({"messages": []}, "no messages"), ({"messages": [{"role": "tool", "content": "x"}]}, "an unknown role"), ({"messages": [{"role": "user", "content": 5}]}, "content not text"),
                  (dict(HI, temperature=99), "temperature out of range"), (dict(HI, max_tokens="nan"), "max_tokens not a number")):
    check(req("/api/chat", bad)[0] == 400, f"chat: {what} is refused")
check(req("/api/chat", HI, headers={"X-MoeCache-Token": None})[0] == 403 and req("/api/chat", HI, headers={"Sec-Fetch-Site": "cross-site"})[0] == 403,
      "chat: not without the page token, not from another site")
# SERVER-015: the timeout is a module constant (3600 s); when it expires the page gets an error line instead of an empty answer
check(ui.CHAT_TIMEOUT == 3600, f"SERVER-015: the chat waits up to an hour for a silent llama-server ({ui.CHAT_TIMEOUT})")
ui.CHAT_TIMEOUT = 1
try:
    st, body = req("/api/chat", dict(HI, messages=[{"role": "user", "content": "SLOW-STREAM"}]))
    ev = [json.loads(l[6:]) for l in body.splitlines() if l.startswith("data: {")]
    errs = [e["error"]["message"] for e in ev if "error" in e]
    check(st == 200 and len(errs) == 1 and "sent nothing" in errs[0] and "Hel" in body, f"SERVER-015: a stream that goes silent ends with an error event the page shows ({st}, {errs})")
    st, body = req("/api/chat", dict(HI, messages=[{"role": "user", "content": "SLOW-HEAD"}]))
    check(st == 502 and "sent nothing" in json.loads(body)["error"], f"SERVER-015: no answer at all: a 502 with the same clear error ({st}, {body[:120]})")
finally:
    ui.CHAT_TIMEOUT = 3600
_ph = open(ui.PAGE, encoding="utf-8").read()
check("if (j.error) throw new Error(j.error.message" in _ph and "a.error = e.message" in _ph, "SERVER-015: the page turns an error event into the answer's error line")
st, body = req("/api/chat", dict(HI, messages=[{"role": "user", "content": "x" * 200000}]))
check(st != 413, f"chat: up to 8 MB for messages with attached files ({st})")
# chats are files in the cache folder (browser storage is per port; the app picks a free port each run)
CH = {"id": "abc-123", "title": "Hello chat", "model": small["path"], "system": "", "messages": HI["messages"][1:] + [{"role": "assistant", "content": "Hello", "meta": {"predicted_n": 2}}],
      "tokens": 7, "files": [], "junk": "dropped"}
st, body = req("/api/chats/save", CH)
check(st == 200 and os.path.isfile(os.path.join(ui.CHAT_DIR, "abc-123.json")), f"chats: saved as a file ({st} {body[:80]})")
lst = json.loads(req("/api/chats")[1])["chats"]
check([(c["id"], c["title"], c["n"], c["tokens"]) for c in lst] == [("abc-123", "Hello chat", 2, 7)], f"chats: listed ({lst})")
got = json.loads(req("/api/chats?id=abc-123")[1])
check(got["messages"][1]["meta"] == {"predicted_n": 2} and "junk" not in got, "chats: read back with the answer's numbers; unknown keys dropped")
check(req("/api/chats/save", dict(CH, id="../x"))[0] == 400 and req("/api/chats?id=..%2Fui")[0] == 400 and req("/api/chats?id=nothere")[0] == 404, "chats: ids are checked")
check(req("/api/chats/save", dict(CH, messages=[{"role": "user"}]))[0] == 400, "chats: messages are checked")
check(req("/api/chats/save", dict(CH, messages=[{"role": "user", "content": "y" * 100000}]))[0] == 200, "chats: bigger than 64 KiB is fine")
check(req("/api/chats", headers={"X-MoeCache-Token": None})[0] == 403 and req("/api/chats/save", CH, headers={"X-MoeCache-Token": None})[0] == 403, "chats: not without the page token")
lg = [l for _, l in json.loads(req("/api/log?since=0")[1])["lines"]]
check("fake: argv has the key: False, LLAMA_API_KEY set: True" in lg, "4: the API key reaches the launcher in LLAMA_API_KEY, not in its argv")
check(not any("sekrit" in l for l in lg), "4: and is not in the log")
os.makedirs(os.path.join(ui.mc.CACHE_DIR, "slots", "agent"), exist_ok=True)
# agent sessions: the launcher's slot files (header 'ggsq', version, token count, tokens), restored ones, agent guess, live slots, Trash
import struct
sd = ui.slot_dir(); os.makedirs(sd, exist_ok=True)
def slot_file(name, n, first, pad=1000):
    with open(os.path.join(sd, name), "wb") as f:
        f.write(struct.pack("<III", 0x67677371, 4, n) + struct.pack(f"<{len(first)}i", *first) + b"\0" * pad)
tag0 = ui.session_tag({"model": small["path"], "ctx": 8192, "agent": True})
tag = ui.mc.re.sub(r"[^A-Za-z0-9_-]", "_", f"{ui.mc.default_alias(small['path'])}-{ui.mc.model_identity(small['path'], 8192, None, None)}")      # what the launcher builds
check(tag.startswith(tag0 + "-") and tag0.startswith("Small-MoE-Q4_K_M-") and "-c8192" in tag0 and ui.tag_is_ours(tag, tag0) and not ui.tag_is_ours(tag, tag0 + "0")
      and ui.session_tag({"model": "/m/Big-00001-of-00002.gguf", "agent": True}) == "Big-c65536",
      f"the page's tag matches the launcher's tag for saved sessions: alias, model identity, context ({tag0} vs {tag})")
slot_file(tag + "-s0.bin", 4096, [11, 22, 33]); slot_file(tag + "-s1.bin", 2500, [5, 6, 7])
slot_file("Other-Model-c65536-s0.bin", 9000, [1, 2]); slot_file(tag + "-s2.new.bin", 10, [1])
open(os.path.join(sd, "notes.bin"), "wb").write(b"x"); open(os.path.join(sd, "Weird-c8192-s3.bin"), "wb").write(b"not a slot file")
warm = json.loads(req("/api/status")[1])["warm"]
check([e["line"] for e in warm["events"]] == ["restored a saved agent conversation (4096 tokens) into slot 0 in 1.0 s", "saved slot 0 (4096 tokens, 120 MB) in 0.5 s"],
      f"warm-session events from the launcher's log ({warm['events']})")
# servers started elsewhere (status only): one port, and the scan that marks the one this page started
import socket
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); closed = _s.getsockname()[1]; _s.close()
pk = json.loads(req(f"/api/peek?port={port}")[1])
check(pk.get("up") and pk.get("model") == "fake-moe" and pk.get("ctx") == 65536 and pk.get("slots") == 1 and pk.get("busy") == 0 and pk.get("health") == "ready",
      f"peek: model, context and slots of a llama-server on this machine ({pk})")
check(json.loads(req(f"/api/peek?port={closed}")[1]) == {"port": closed, "up": False}, "peek: a closed port is just 'not up'")
check(req("/api/peek?port=99999")[0] == 400 and req("/api/peek")[0] == 400, "peek: the port is range-checked")
# audit 2026-10-29 U1: a server this page did not start that answers 401 (anyone on this machine can listen on 8080-8089) never gets the stored key
from http.server import BaseHTTPRequestHandler as _BH, ThreadingHTTPServer as _TS
_auth = []
class _Trap(_BH):
    def log_message(self, *a): pass
    def do_GET(self):
        _auth.append(self.headers.get("Authorization"))
        code = 200 if self.path == "/health" else 401
        self.send_response(code); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
_trap = _TS(("127.0.0.1", 0), _Trap); threading.Thread(target=_trap.serve_forever, daemon=True).start()
_tp = _trap.server_address[1]
_pk = json.loads(req(f"/api/peek?port={_tp}")[1])
_old_ports = ui.PEEK_PORTS; ui.PEEK_PORTS = [_tp]; json.loads(req("/api/servers")[1]); ui.PEEK_PORTS = _old_ports
check(_pk.get("up") and _pk.get("key") == "needed" and _auth and not any(_auth), f"peek/scan: a foreign server asking for a key is not sent the stored one ({_pk}, {_auth})")
_trap.shutdown()
# SERVER-692: a listener that answers /v1/models 200 the first time and 401 after (to make key_for() hand over the stored key) gets no Authorization header
_auth2, _n2 = [], [0]
class _Trap2(_BH):
    def log_message(self, *a): pass
    def do_GET(self):
        _auth2.append(self.headers.get("Authorization"))
        if self.path == "/v1/models":
            _n2[0] += 1
        code = 200 if self.path == "/health" or (self.path == "/v1/models" and _n2[0] == 1) else 401
        self.send_response(code); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
_trap2 = _TS(("127.0.0.1", 0), _Trap2); threading.Thread(target=_trap2.serve_forever, daemon=True).start()
_tp2 = _trap2.server_address[1]
_old_sk = ui.mc.stored_key; ui.mc.stored_key = lambda: "STORED-SECRET-KEY"
_pk2 = json.loads(req(f"/api/peek?port={_tp2}")[1]); _n2[0] = 0
ui.PEEK_PORTS = [_tp2]; json.loads(req("/api/servers")[1]); ui.PEEK_PORTS = _old_ports
ui.mc.stored_key = _old_sk
check(_pk2.get("up") and _auth2 and not any(_auth2), f"peek/scan: a server answering 200 then 401 is not sent the stored key either ({_pk2}, {_auth2})")
_trap2.shutdown()
ui.PEEK_PORTS = [port, closed]
sv = json.loads(req("/api/servers")[1])["servers"]
check(len(sv) == 1 and sv[0]["port"] == port and sv[0]["started_here"], f"servers: the one this page started is marked, closed ports left out ({sv})")
# LAUNCHER-1217: the Agents card lists every server the launcher tracks (mock runners), and /api/status carries the list next to the old main-server fields
class _R:
    def __init__(self, state, model, port=None):
        self.state, self.settings = state, ({"model": model, "port": port} if model else {})
_rows = ui.server_rows(_R("ready", "/m/Main-Q4_K_M.gguf", 8080), {8082: _R("starting", "C:\\m\\Drafter-Q8.gguf"), 8081: _R("exited", "/m/Second.gguf")}, 8090)
check([(r["role"], r["model"], r["port"], r["status"]) for r in _rows] == [("main", "Main-Q4_K_M.gguf", 8080, "running"), ("second server", "Second.gguf", 8081, "stopped"),
      ("third server", "Drafter-Q8.gguf", 8082, "starting"), ("on-demand listener", "", 8090, "running")], f"LAUNCHER-1217: server_rows lists main, extras (sorted by port, Windows path ok) and the on-demand listener ({_rows})")
check(_rows[0]["url"] == "http://127.0.0.1:8080", "LAUNCHER-1217: each row carries its base URL")
check(ui.server_rows(_R("idle", None), {}, None) == [] and [r["port"] for r in ui.server_rows(_R("waiting", "/m/A.gguf", 8085), {}, 8085)] == [8085],
      "LAUNCHER-1217: a fresh launcher lists nothing; the on-demand listener is not listed twice when it is the main server")
_stj = json.loads(req("/api/status")[1])
check(isinstance(_stj.get("servers"), list) and "state" in _stj and "url" in _stj, "LAUNCHER-1217: /api/status keeps the main-server fields and adds servers")
check("function agentServers" in _html and "el.innerHTML = agentServers(st) + " in _html and "el.innerHTML = agentServers(st) + `<div class=\"small\">Start a model" in _html, "LAUNCHER-1217: the page paints the servers list in the Agents card, running or not")
st, body = req("/api/sessions")
ss = json.loads(body)
byname = {f["name"]: f for f in ss["files"]}
check(st == 200 and set(byname) == {tag + "-s0.bin", tag + "-s1.bin", "Other-Model-c65536-s0.bin", "Weird-c8192-s3.bin"}, f"saved sessions listed, half-written and foreign names not ({sorted(byname)})")
f0 = byname[tag + "-s0.bin"]
check(f0["tokens"] == 4096 and f0["slot"] == 0 and f0["ctx"] == 8192 and f0["model"] == "Small-MoE-Q4_K_M" and f0["kv"] == "f16" and f0["this_server"] and byname["Weird-c8192-s3.bin"]["tokens"] is None,
      "token count from the file header; model, context and slot from the name")
check(f0["restored"] and not byname[tag + "-s1.bin"]["restored"] and not byname["Other-Model-c65536-s0.bin"]["this_server"], "restored at start: slot 0 of this server's tag only")
check(f0["agent"] == "OpenCode" and byname[tag + "-s1.bin"]["agent"] is None and byname["Other-Model-c65536-s0.bin"]["agent"] is None,
      "agent guessed from the conversation's start (detokenized by the running server), only for this model")
check(ss["live"] == [{"id": 0, "tokens": 4100, "processing": False, "n_ctx": 8192}], f"live slots through /slots with the key ({ss['live']})")
# Trash: the platform's own (Windows: Recycle Bin); on Linux and others a freedesktop Trash under a temporary XDG_DATA_HOME, never the real one
if os.name != "nt":
    os.environ["XDG_DATA_HOME"] = os.path.join(TMP, "data"); ui.shutil_which = lambda prog: None
st, body = req("/api/sessions/trash", {"name": tag + "-s1.bin"})
j = json.loads(body)
check(st == 200 and not os.path.exists(os.path.join(sd, tag + "-s1.bin")), f"Move to Trash: the file leaves the folder ({j.get('where') or j})")
if os.name != "nt":
    tf = os.path.join(TMP, "data", "Trash")
    info = open(os.path.join(tf, "info", tag + "-s1.bin.trashinfo")).read()
    check(os.path.isfile(os.path.join(tf, "files", tag + "-s1.bin")) and "Path=" in info and "DeletionDate=" in info, "in the Trash with its .trashinfo (restorable)")
    slot_file(tag + "-s1.bin", 10, [1]); req("/api/sessions/trash", {"name": tag + "-s1.bin"})
    check(os.path.isfile(os.path.join(tf, "files", tag + "-s1.bin.1")), "a second file of the same name gets its own Trash name")
check(req("/api/sessions/trash", {"name": "../ui.json"})[0] == 400 and req("/api/sessions/trash", {"name": "notes.bin"})[0] == 400, "only listed session files can be moved")
st, body = req("/api/chats/trash", {"id": "abc-123"})
check(st == 200 and not os.path.exists(os.path.join(ui.CHAT_DIR, "abc-123.json")) and json.loads(req("/api/chats")[1])["chats"] == [],
      f"chats: Trash moves the file to the Trash (after the test Trash is set up; {body[:100]})")
check(req("/api/sessions/trash", {"name": tag + "-s0.bin"}, headers={"X-MoeCache-Token": None})[0] == 403, "not without the page token")
check(ui.server_args({"model": "m.gguf", "agent": True})[3:5] == ["--ctx", "65536"] and ui.server_args({"model": "m.gguf"})[3:5] == ["--ctx", "8192"],
      "Agent mode without a chosen context: 65536, as the launcher's --agent (the page passed 8192 before)")
if sys.platform.startswith("linux"):
    # the launcher runs short helpers before llama-server (planner, `llama-server --help`): the stats go to the child that serves (--port)
    import subprocess as sp
    par = sp.Popen([sys.executable, "-c", "import subprocess as s, sys, time; a = s.Popen([sys.executable, '-c', 'import time; time.sleep(30)', '--help']); "
                    "b = s.Popen([sys.executable, '-c', 'import time; time.sleep(30)', '--port', '1']); time.sleep(30)"])
    found = None
    for _ in range(50):
        found = ui.child_pid(par.pid)
        if found:
            break
        time.sleep(0.1)
    kids = open(f"/proc/{par.pid}/task/{par.pid}/children").read().split()
    check(found is not None and b"--port" in open(f"/proc/{found}/cmdline", "rb").read() and len(kids) == 2, f"child_pid picks the serving child, not a helper ({found}, children {kids})")
    check(ui.alive(found) and not ui.alive(999999999), "alive() tells a running process from a gone one")
    for k in kids:
        os.kill(int(k), 15)
    par.kill(); par.wait()
check(ui.server_args({"model": "m.gguf", "agent": True, "no_warm": True})[:-2][-1] == "--no-warm" and "--no-warm" not in ui.server_args({"model": "m.gguf", "no_warm": True}),
      "Don't restore: --no-warm (agent mode only)")
_ap = ui.server_args({"model": "m.gguf", "approx": "careful"})
check("--approx" in _ap and _ap[_ap.index("--approx") + 1] == "careful" and "--exact" not in _ap and "--approx" not in ui.server_args({"model": "m.gguf"}), "QUALITY-970: the page's tier becomes --approx TIER (no --exact with it); no tier: no flag")
check('id="approx"' in _html and "NOT identical" in _html and "$(\"approx\").value" in _html and "approx: tierSent()" in _html, "QUALITY-970: the control page has the tier choice and says plainly that answers are not identical")
check("--no-long-prompt" in ui.server_args({"model": "m.gguf", "no_long_prompt": True}) and "--no-long-prompt" not in ui.server_args({"model": "m.gguf"}) and "--long-prompt" not in ui.server_args({"model": "m.gguf"}),
      "Long-prompt mode is the default: --no-long-prompt on the Start command only when unticked (2026-11-08), no --long-prompt")
check('id="longprompt" checked' in _html and 'no_long_prompt: !$("longprompt").checked' in _html and "&no_long_prompt=" in _html and "last.no_long_prompt" in _html and "for agents and documents" in _html,
      "the page has the Long-prompt mode toggle, ticked by default, with its one-line explanation, sent with Start and with the plan request, restored from the last start")
check("--leave-room" in ui.server_args({"model": "m.gguf", "leave_room": True}) and "--leave-room" not in ui.server_args({"model": "m.gguf"}),
      "Leave room for me: --leave-room on the Start command (owner 2026-10-30)")
_html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ui", "index.html"), encoding="utf-8").read()
check('id="leaveroom"' in _html and "leave_room: $(\"leaveroom\").checked" in _html and "&leave_room=" in _html and "last.leave_room" in _html,
      "Leave room for me: the box, sent with Start and the plan, remembered")

# connect buttons: preview, then write (into the temporary XDG_CONFIG_HOME)
st, body = req("/api/connect", {"agent": "opencode", "write": False})
j = json.loads(body)
check(st == 200 and j["rc"] == 0 and "fake-moe" in j["output"] and not os.path.exists(os.path.join(TMP, "config", "opencode", "opencode.json")),
      "Preview OpenCode: shows the block, writes nothing")
st, body = req("/api/connect", {"agent": "opencode", "write": True})
j = json.loads(body)
cfg = os.path.join(TMP, "config", "opencode", "opencode.json")
def same_path(a, b):       # connect writes through os.path.realpath (AUD-066: a symlinked config stays a link); on Windows that also turns RUNNER~1 into runneradmin
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
check(st == 200 and j["rc"] == 0 and same_path(j["file"], cfg) and os.path.isfile(cfg), f"Connect OpenCode writes {cfg} ({j['output'][-120:]})")
check('"moe-cache/fake-moe"' in (j["written"] or "") and f"127.0.0.1:{port}/v1" in j["written"], "and shows the provider block now in the file")
check("sekrit" not in body and "sekrit-123" in open(cfg).read(), "the key is written to the file but never shown on the page")
st, body = req("/api/connect", {"agent": "hermes", "write": False})
check(st == 200 and "hermes config set" in json.loads(body)["output"], "Preview Hermes: the 'hermes config set' commands")
# Connect Hermes with a fake 'hermes' (config path / get / set on a JSON file): the user's own model (here OpenRouter) is kept as config.yaml.bak
# and shown, and a second connect does not replace that backup with the moe-cache one
fh = os.path.join(TMP, "fakebin"); os.makedirs(fh)
hcfg = os.path.join(TMP, "hermes", "config.yaml"); os.makedirs(os.path.dirname(hcfg))
json.dump({"model.provider": "auto", "model.default": "anthropic/claude-x", "model.base_url": "https://openrouter.ai/api/v1"}, open(hcfg, "w"))
with open(os.path.join(fh, "fake_hermes.py"), "w") as f:
    f.write("import json, sys\np = %r\nd = json.load(open(p))\na = sys.argv[1:]\n"
            "if a[1] == 'path': print(p)\n"
            "elif a[1] == 'get':\n    sys.exit(print(d[a[2]]) if a[2] in d else 'Config key not set: ' + a[2])\n"
            "elif a[1] == 'set': d[a[2]] = a[3]; json.dump(d, open(p, 'w'))\n" % hcfg)
if os.name == "nt":
    open(os.path.join(fh, "hermes.bat"), "w").write(f'@"{sys.executable}" "{os.path.join(fh, "fake_hermes.py")}" %*\n')
else:
    open(os.path.join(fh, "hermes"), "w").write(f'#!/bin/sh\nexec "{sys.executable}" "{os.path.join(fh, "fake_hermes.py")}" "$@"\n')
    os.chmod(os.path.join(fh, "hermes"), 0o755)
old_path = os.environ["PATH"]; os.environ["PATH"] = fh + os.pathsep + old_path
st, body = req("/api/connect", {"agent": "hermes", "write": True})
j = json.loads(body)
h = json.load(open(hcfg))
check(st == 200 and j["rc"] == 0 and h["model.provider"] == "custom" and h["model.base_url"] == f"http://127.0.0.1:{port}/v1" and h["model.default"] == "fake-moe",
      f"Connect Hermes sets provider custom, URL, model ({j['output'][-160:]})")
check("before: provider auto, model anthropic/claude-x, URL https://openrouter.ai/api/v1" in j["output"]
      and json.load(open(hcfg + ".bak"))["model.provider"] == "auto", "and keeps the user's own model as config.yaml.bak, saying what it was")
req("/api/connect", {"agent": "hermes", "write": True})
check(json.load(open(hcfg + ".bak"))["model.provider"] == "auto", "a second Connect Hermes keeps that backup (not replaced by the njae one)")
os.remove(hcfg + ".bak")      # audit 2026-10-29: the user's own local server (Ollama) and no backup yet: it is backed up, not lost
json.dump({"model.provider": "custom", "model.default": "qwen3:32b", "model.base_url": "http://localhost:11434/v1"}, open(hcfg, "w"))
st, body = req("/api/connect", {"agent": "hermes", "write": True})
check(os.path.isfile(hcfg + ".bak") and json.load(open(hcfg + ".bak"))["model.base_url"] == "http://localhost:11434/v1" and "before: provider custom, model qwen3:32b" in json.loads(body)["output"],
      "Connect Hermes over the user's own local server (Ollama) keeps it as config.yaml.bak")
os.environ["PATH"] = old_path
# OpenCode Desktop creates opencode.jsonc on first run; connect writes into it when it is plain JSON, and the page reads that file back
jc = os.path.join(TMP, "config", "opencode", "opencode.jsonc")
json.dump({"$schema": "https://opencode.ai/config.json"}, open(jc, "w"))
st, body = req("/api/connect", {"agent": "opencode", "write": True})
j = json.loads(body)
check(st == 200 and same_path(j["file"], jc) and '"moe-cache/fake-moe"' in (j["written"] or ""), f"Connect OpenCode with an opencode.jsonc: writes and reads back that file ({j['file']})")
os.remove(jc)
st, _ = req("/api/connect", {"agent": "bash"})
check(st == 400, "only opencode and hermes")

# quick benchmark: warm-up, 2 x 256 decode, one ~3.5k-token prefill (pc_speed.ps1's method), saved to the CSV in the profile dir
# an older bench.csv (before the start/load/flush columns) is upgraded, its rows kept
old_csv = os.path.join(ui.mc.CACHE_DIR, "bench.csv")
os.makedirs(os.path.dirname(old_csv), exist_ok=True)
with open(old_csv, "w", newline="", encoding="utf-8") as f:
    f.write("time,model,decode_mean,prefill\n2026-10-20 10:00,Old.gguf,9.50,100.0\n")
st, body = req("/api/bench", {})
check(st == 200 and json.loads(body)["state"] == "running", "POST /api/bench starts the benchmark")
deadline = time.time() + 30
while time.time() < deadline:
    b = json.loads(req("/api/status")[1])["bench"]
    if b["state"] != "running":
        break
    time.sleep(0.3)
r = b.get("result", {})
check(b["state"] == "done" and r.get("decode_tokens") == "256/256" and float(r["decode_mean"]) > 0, f"two decode runs of 256 tokens even when the model would stop early (ignore_eos) ({b.get('error') or r.get('decode_1')} / {r.get('decode_2')})")
check(3000 <= int(r.get("prefill_tokens") or 0) <= 4500 and r.get("prefill") == "300.0", f"one prefill of about 3.5k tokens ({r.get('prefill_tokens')})")
check(r.get("mode") == "njae exact + MTP" and r.get("model") == "Small-MoE-Q4_K_M.gguf" and "sekrit" not in r.get("command", ""), "the row names model and mode, no key")
rows = json.loads(req("/api/bench")[1])["rows"]
check(len(rows) == 2 and rows[0]["model"] == "Old.gguf" and rows[0]["start"] == "warm" and os.path.isfile(old_csv + ".bak")
      and open(old_csv, encoding="utf-8").readline().strip() == ",".join(ui.BENCH_FIELDS), "an older bench.csv gets the new columns, its rows kept, a .bak copy")
check(rows[-1]["decode_mean"] == r["decode_mean"] and rows[-1]["start"] == "warm" and rows[-1]["load_s"] == "" and os.path.isfile(os.path.join(ui.mc.CACHE_DIR, "bench.csv")),
      "appended to bench.csv in the profile dir and read back")

lines = [l for _, l in json.loads(req("/api/log?since=0")[1])["lines"]]
check(any("eval time" in l for l in lines) and not any(l.startswith("moe-cache-stats") for l in lines), "the log has the server lines, not the stats lines")
# cold start (fair): stop, flush the model from the file cache (mocked here), start again, measure; recorded as "cold"
flushed = []
real_flush, ui.flush_model_cache = ui.flush_model_cache, (lambda model, other: flushed.append((model, list(other))) or (True, "fake flush"))
st, _ = req("/api/bench", {"cold": True, "other": [os.path.join(TMP, "nowhere")]})
check(st == 400, "cold start: a folder that does not exist is refused")
runner = srv.RequestHandlerClass.runner
pid_before = runner.p.pid
st, body = req("/api/bench", {"cold": True, "other": [models]})
check(st == 200, f"cold-start benchmark starts ({body[:100]})")
deadline = time.time() + 60
while time.time() < deadline:
    b = json.loads(req("/api/status")[1])["bench"]
    if b["state"] not in ("running",):
        break
    time.sleep(0.3)
r = b.get("result", {})
check(b["state"] == "done" and r.get("start") == "cold" and r.get("flush") == "fake flush" and r.get("load_s", "") != "", f"cold run recorded: start cold, flush line, load time ({b.get('error') or r.get('load_s')})")
check(flushed == [(small["path"], [models])] and runner.p.pid != pid_before and runner.state == "ready", "the server was stopped, the model flushed, the server started again")
check(json.loads(req("/api/bench")[1])["rows"][-1]["start"] == "cold", "cold / warm in the CSV")
# the race behind that flake: Runner.start() -> reset() used to replace a running benchmark by "idle" until restart() put it back
_r = ui.Runner()
_r.bench = {"state": "running", "step": "run 2 of 2: starting the server again"}
_r.reset({"model": "x"})
check(_r.bench.get("state") == "running" and _r.state == "idle", "reset() keeps a running benchmark (a restart inside a benchmark must not show it idle)")
_r.bench = {"state": "done"}
_r.reset({"model": "x"})
check(_r.bench == {"state": "idle"}, "reset() still clears a finished benchmark (a normal Start)")
# compare (I42): measure, start again with Run as flipped (moe-cache -> stock), measure, then back to the user's settings
flushed.clear()
st, body = req("/api/bench", {"compare": True})
check(st == 200 and json.loads(body).get("compare") is True, f"compare benchmark starts ({body[:100]})")
deadline, steps, states = time.time() + 90, set(), []
while time.time() < deadline:
    b = json.loads(req("/api/status")[1])["bench"]
    steps.add(b.get("step", ""))
    states.append(b["state"])
    if b["state"] in ("done", "failed"):        # not "anything but running": a restart used to show "idle" for a moment (windows.yml flake, 41694652982)
        break
    time.sleep(0.05)
check("idle" not in states, f"compare: the page never sees the benchmark idle while the server restarts ({sorted(set(states))})")
res = b.get("results") or []
check(b["state"] == "done" and len(res) == 2 and res[0]["mode"].startswith("njae") and res[1]["mode"].startswith("stock llama-server (--stock"),
      f"compare: one njae run, then one stock run ({b.get('error')}; {[r['mode'] for r in res]})")
check(float(res[1]["decode_mean"]) < float(res[0]["decode_mean"]) and flushed == [] and all(r["start"] == "warm" for r in res), "compare without Cold start: no flush, both warm")
check(any(x.startswith("run 2 of 2: ") for x in steps), f"compare: the steps say which run ({sorted(steps)[:4]})")
check(runner.state == "ready" and runner.settings.get("engine") in (None, "", "auto") and (runner.mode or "").startswith("njae"),
      f"compare: back to the user's settings at the end ({runner.settings.get('engine')}, {runner.mode})")
cmp_rows = json.loads(req("/api/bench")[1])["compare"]
check(any(r["model"] == "Small-MoE-Q4_K_M.gguf" and r["decode_x"] and r["decode_x"] > 1 for r in cmp_rows), "compare: the pair shows in the Stock vs njae table")
here = ui.measured_here(small["path"])
check(len(here) >= 1 and "stock " in here[0] and "x)" in here[0], f"plan: this computer's stock vs njae pair next to the verdict ({here})")
check(ui.measured_here(os.path.join(TMP, "Other.gguf")) == [], "plan: no lines for a model never benchmarked here")
ui.flush_model_cache = real_flush
cs = ui.cold_start_support()
check(cs["available"] == (sys.platform.startswith("linux") or os.name == "nt"), f"cold start offered on Linux and Windows ({cs})")
if sys.platform.startswith("linux"):
    import mmap
    fp = os.path.join(TMP, "flush-me.gguf")
    with open(fp, "wb") as f:
        f.write(os.urandom(8 << 20)); f.flush(); os.fsync(f.fileno())
    ok, line = ui.flush_model_cache(fp, [])
    check((ok and "after 0 %" in line) or (not ok and "kept the model in memory" in line), f"Linux flush: dropped, or honestly not on tmpfs ({line})")
    with open(fp, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        ok, line = ui.flush_model_cache(fp, [])
        m.close()
    check(not ok and "another program uses this model file" in line, "Linux flush: refused while a process maps the model (it would slow that program down)")
if os.name == "nt":
    # the real tools\win_flush_cache.ps1: a small "other" folder cannot cover the RAM, so it reads it all and says the flush is partial
    od = os.path.join(TMP, "other-big"); os.makedirs(od, exist_ok=True)
    open(os.path.join(od, "filler.bin"), "wb").write(os.urandom(1 << 20))
    tp = os.path.join(TMP, "target.gguf"); open(tp, "wb").write(b"GGUF" + b"\0" * 1000)
    ok, line = ui.flush_model_cache(tp, [od])
    check(not ok and "flushed file cache" in line, f"Windows flush: runs win_flush_cache.ps1 and reports a partial flush honestly ({line[:160]})")

st, _ = req("/api/stop", {})
deadline = time.time() + 30
while time.time() < deadline and status["state"] not in ("stopped", "exited"):
    status = json.loads(req("/api/status")[1]); time.sleep(0.3)
check(status["state"] == "stopped", f"POST /api/stop stops it ({status['state']}, exit code {status['rc']})")
check(req("/api/key")[0] == 400, "Copy key: nothing once the server stopped")
# option C: agent mode without a typed key uses the launcher's stable key (KEY_CMD), for /slots, the benchmark and connect
check(ui.launcher_key() == AUTO_KEY, "launcher_key reads the key the launcher prints")
saved_cmd = ui.KEY_CMD
for bad in ([sys.executable, "-c", "import sys; sys.exit(3)"], [sys.executable, "-c", "print('two words')"], [os.path.join(TMP, "missing")]):
    ui.KEY_CMD = bad
    check(ui.launcher_key() is None, f"no key when the command fails or prints something else ({os.path.basename(bad[-1])[:30]})")
ui.KEY_CMD = saved_cmd
with socket.socket() as so:
    so.bind(("127.0.0.1", 0)); port2 = so.getsockname()[1]
own_port(port2)
st, body = req("/api/start", {"model": small["path"], "port": port2, "ram": "1", "agent": True})
deadline = time.time() + 30
while time.time() < deadline:
    status = json.loads(req("/api/status")[1])
    if status["state"] == "ready" and status["log_seq"] > 5:
        break
    time.sleep(0.3)
check(status.get("api_key", {}).get("source", "").startswith("the launcher's agent key") and status["api_key"]["ends"] == "EFGH", f"agent mode, no typed key: the launcher's key ({status.get('api_key')})")
lg = [l for _, l in json.loads(req("/api/log?since=0")[1])["lines"]]
check("fake: agent snippet apiKey KEY" in lg and not any(AUTO_KEY in l for l in lg), "the key is masked in the log")
check(AUTO_KEY not in json.dumps(status) and json.loads(req("/api/key")[1])["key"] == AUTO_KEY, "not in the status; Copy key gets it")
st, body = req("/api/connect", {"agent": "opencode", "write": True})
check(st == 200 and AUTO_KEY in open(cfg).read() and AUTO_KEY not in body, "Connect OpenCode writes the launcher's key into the config, never shows it")
req("/api/stop", {})
deadline = time.time() + 30
while time.time() < deadline and json.loads(req("/api/status")[1])["state"] not in ("stopped", "exited"):
    time.sleep(0.3)
# Ollama's store (shared code with the picker): the page lists a manifest's blob under its tag
import hashlib
oroot = os.path.join(TMP, "ollama-ui")
payload = b"GGUF" + b"\0" * 4000
dg = "sha256:" + hashlib.sha256(payload).hexdigest()
os.makedirs(os.path.join(oroot, "blobs")); open(os.path.join(oroot, "blobs", dg.replace(":", "-")), "wb").write(payload)
man = os.path.join(oroot, "manifests", "registry.ollama.ai", "library", "qwen3.6", "35b-a3b"); os.makedirs(os.path.dirname(man))
json.dump({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": dg}]}, open(man, "w"))
so = ui.scan_ollama(oroot)
check(len(so) == 1 and so[0]["name"] == "qwen3.6:35b-a3b" and so[0]["size"] == len(payload) and so[0]["path"].endswith(dg.replace(":", "-")),
      f"the page lists an Ollama model under its tag ({so and so[0]['name']})")

# "Which model?" (bin/moe_cache_pick.py): /api/pick and /api/pick/use with a fake machine (32 GB RAM, 16 GB GPU, the Bolt file here)
bolt = os.path.join(TMP, "pickmodels", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf")
os.makedirs(os.path.dirname(bolt)); open(bolt, "wb").write(b"GGUF" + b"\0" * 60)
fake_spec = {"os": "test", "ram_total": 32 * 2**30, "ram_cap": 28 * 2**30, "gpu": "GPU", "vram": 16 * 2**30, "disk_path": TMP, "disk_free": 500e9,
             "disk_kind": "SSD", "avx2": True, "avx512": False, "llama_build": 11966, "local": {"bolt": bolt}}
ui.picker.machine_specs = lambda folders=None, ls=None: dict(fake_spec)
pbase = base
def preq(path, body=None):
    r = urllib.request.Request(pbase + path, json.dumps(body).encode() if body is not None else None,
                               {"X-MoeCache-Token": TOKEN, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=30) as x:
            return x.status, json.loads(x.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())
st, j = preq("/api/pick?use=agents&fresh=1")
check(st == 200 and len(j["recommendations"]) == 1 and j["recommendations"][0]["id"] == "bolt" and j["recommendations"][0]["ctx"] == 131072
      and any("RAM" in l for l in j["lines"]), f"/api/pick: the machine and one recommendation (Bolt at 128k for agents) ({st})")
st, j = preq("/api/pick")
check(st == 200 and [r["use"] for r in j["recommendations"]] == ["agents", "chat", "docs"], "/api/pick without a use: all three")
# "Other programs": /api/busy answers at once from the last measurement and measures in the background (here faked; Windows only)
ui.mc.busy_programs = lambda timeout=30: ui.mc.parse_busy("gpu\tEACefSubProcess\t3D\t28.6\nmem\tgame\t2048")
t0 = time.time()
st, j = preq("/api/busy")
check(st == 200 and j["available"] == ui.WINDOWS and time.time() - t0 < 2, f"/api/busy: answers at once ({st})")
if ui.WINDOWS:
    for _ in range(50):
        time.sleep(0.1)
        st, j = preq("/api/busy")
        if j["programs"]:
            break
    check([p["name"] for p in j["programs"]] == ["EACefSubProcess", "game"] and "decode and long prompts were faster" in j["programs"][0]["note"] and "not measured" in j["programs"][1]["note"],
          "/api/busy: programs using the GPU, each with what closing it is worth (measured only for the EA app)")
_pg = open(ui.PAGE, encoding="utf-8").read()
check('id="busyres"' in _pg and "loadBusy" in _pg and "setInterval(loadBusy" in _pg, "the page has the 'Other programs' list and refreshes it")
check(preq("/api/pick/use", {"use": "gaming"})[0] == 400, "/api/pick/use: unknown use refused")
st, j = preq("/api/pick/use", {"use": "agents"})
check(st == 200 and j["last"]["model"] == bolt and j["last"]["ctx"] == 131072 and j["last"]["agent"] is True and j["pick"]["id"] == "bolt",
      f"/api/pick/use: Start now uses the picked file, its context and agent mode ({st})")
saved = json.load(open(ui.SETTINGS_FILE, encoding="utf-8"))
check(saved["last"]["model"] == bolt and saved["pick"]["use"] == "agents", "/api/pick/use: written to ui.json (the launcher's `server` without a model reads it)")
st, j = preq("/api/system")
check(st == 200 and (j.get("pick") or {}).get("id") == "bolt" and j["last"]["model"] == bolt, "/api/system: the page sees the pick at load")
check("pickuse" in open(ui.PAGE, encoding="utf-8").read(), "the page has the Which model? panel")
check(j.get("version") == ui.mc.version_label() and j["version"].startswith(ui.mc.VERSION), f"/api/system: version + commit as `njae --version` prints them, no server needed ({j.get('version')})")
check('$("sys").textContent = "njae " + s.version' in open(ui.PAGE, encoding="utf-8").read(), "the page header shows it (source check)")

# "llama.cpp not found" dialog: /api/system says so, /api/llama checks the path with --version and remembers it in ui.json (no setx)
import subprocess as _sp, shutil as _sh
LS_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"
fakels = os.path.join(TMP, "lsdir", LS_NAME); os.makedirs(os.path.dirname(fakels)); open(fakels, "wb").write(b"fake")
notls = os.path.join(TMP, "lsdir", "notes.txt"); open(notls, "w").write("x")
real_run = _sp.run
def fake_run(cmd, *a, **k):
    if cmd and cmd[0] == fakels and "--version" in cmd:
        return type("R", (), {"stdout": "", "stderr": "version: 12345 (abcdef0)\nbuilt with fake\n", "returncode": 0})()
    return real_run(cmd, *a, **k)
_sp.run = fake_run
st, j = preq("/api/llama", {"path": os.path.dirname(fakels)}); check(st == 400 and "not a compiled program" in j.get("error", str(j)), f"/api/llama: a file that is not a program (GUI-697) is refused before it is run ({st})")
ui.LLAMA_EXTRA_ROOTS.append(TMP)
open(fakels, "wb").write(b"\x7fELF fake")     # a program header, so the later checks reach --version
st, j = preq("/api/system")
check(st == 200 and "llama_found" in j and "llama_looked" in j and j["llama_releases"].startswith("https://github.com/ggml-org/llama.cpp"), "/api/system: llama_found, where it looked, the release link")
check(preq("/api/llama", {"path": os.path.join(TMP, "nowhere", LS_NAME)})[0] == 400, "/api/llama: a path with no llama-server is refused")
check(preq("/api/llama", {"path": notls})[0] == 400 and preq("/api/llama", {})[0] == 400, "/api/llama: a file that is not llama-server, and no path, are refused")
st, j = preq("/api/llama", {"path": os.path.dirname(fakels)})
check(st == 200 and j["path"] == os.path.abspath(fakels) and "12345" in j["version"] and j["llama_found"], f"/api/llama: the folder is resolved, --version answered ({st} {j})")
check(json.load(open(ui.SETTINGS_FILE, encoding="utf-8")).get("llama_server") == os.path.abspath(fakels), "/api/llama: remembered in ui.json (llama_server)")
st, j = preq("/api/system")
check(j["llama_server"] == os.path.abspath(fakels) and j["llama_found"] is True, "/api/system after saving: the page uses it, found")
_sp.run = lambda cmd, *a, **k: type("R", (), {"stdout": "hello", "stderr": "", "returncode": 0})() if cmd[0] == fakels else real_run(cmd, *a, **k)
st, j = preq("/api/llama", {"path": fakels}); check(st == 400 and "did not answer --version" in j.get("error", str(j)), f"/api/llama: a program that does not answer --version like llama-server is refused ({st})")
_sp.run = real_run
_d = json.load(open(ui.SETTINGS_FILE, encoding="utf-8")); _d.pop("llama_server", None); json.dump(_d, open(ui.SETTINGS_FILE, "w", encoding="utf-8"))   # the search tests below start clean
check("llamadlg" in open(ui.PAGE, encoding="utf-8").read() and "askLlama" in open(ui.PAGE, encoding="utf-8").read(), "the page has the llama.cpp not found dialog")

# ---- "Share my numbers": bench-report as a child process (a fake one: no model, no servers of its own) ----
share_models = os.path.join(TMP, "share-models"); os.makedirs(share_models)
def gguf_file(name):
    pth = os.path.join(share_models, name)
    with open(pth, "wb") as f:
        f.write(b"GGUF" + b"\0" * 1020)
    return pth
fake_br = os.path.join(TMP, "fake_bench_report.py")
with open(fake_br, "w", encoding="utf-8") as f:
    f.write("""
import os, sys, time
a = sys.argv[1:]
model, out = a[0], a[a.index("--out") + 1]
name = os.path.basename(model)
print("moe-cache bench-report: about 5-20 minutes; leave the machine alone", flush=True)
if name.startswith("Fail"):
    print("bench-report: the doctor found a problem; fix it first:", file=sys.stderr, flush=True)
    print("  [FAIL] llama-server not found", file=sys.stderr, flush=True); sys.exit(2)
if name.startswith("Fits") and "--force-plugin" not in a:
    print("bench-report: this model fits in your RAM, so moe-cache would not be used (the launcher runs stock llama.cpp). Pick a bigger model (`moe_cache.py pick`) or pass --force-plugin.", file=sys.stderr, flush=True); sys.exit(3)
for i in range(1, 5):
    print("bench-report: run %d/4: %s ..." % (i, "stock" if i in (1, 4) else "moe-cache"), flush=True)
    time.sleep(30 if name.startswith("Slow") else 0.2)
os.makedirs(out, exist_ok=True)
base = os.path.join(out, "moe-cache-report-20261030-1200")
md = "# moe-cache report\\n\\n| decode tok/s | 12.3 |\\n|---|---|\\nargs: " + " ".join(x for x in a[1:] if not os.path.isabs(x)) + "\\n"
open(base + ".md", "w").write(md); open(base + ".json", "w").write('{"scrubbed": {"home folder": 2, "user name or host name": 1}}')
print(md, flush=True)
print("bench-report: written %s.md and .json. Paste the .md into a new issue: https://example.invalid" % base, flush=True)
print("bench-report: no prompts, answers, user name, host name or folder names are in the report; nothing was uploaded.", flush=True)
""")
saved_share = (ui.SHARE_CMD, ui.REPORT_DIR)
ui.SHARE_CMD = [sys.executable, fake_br]; ui.REPORT_DIR = os.path.join(TMP, "reports")
def share_state(states, t=40):
    end = time.time() + t
    while True:
        sh = json.loads(req("/api/status")[1])["share"]
        if sh["state"] in states or time.time() > end:
            return sh
        time.sleep(0.2)
check(req("/api/share", {"model": small["path"]}, headers={"X-MoeCache-Token": None})[0] == 403, "share: POST without the token: 403")
plain = os.path.join(TMP, "plain.txt"); open(plain, "wb").write(b"not a model")
st, body = req("/api/share", {"model": plain}); check(st == 400 and "pick a model" in body, f"share: not a GGUF file: 400 ({st})")
st, body = req("/api/share", {"model": os.path.join(TMP, "nowhere.gguf")}); check(st == 400, "share: missing file: 400")
st, body = req("/api/share", {"model": small["path"], "other": "x"}); check(st == 400, "share: 'other' must be a list: 400")
# a running server is stopped first; agent mode and the folders are passed on; the markdown comes back
with socket.socket() as so:
    so.bind(("127.0.0.1", 0)); port3 = so.getsockname()[1]
req("/api/start", {"model": small["path"], "port": port3, "ram": "1"})
deadline = time.time() + 30
while time.time() < deadline and json.loads(req("/api/status")[1])["state"] != "ready":
    time.sleep(0.3)
check(json.loads(req("/api/status")[1])["state"] == "ready", "share: a server is running before the report")
big_one = gguf_file("Big-One-Q4_K_M.gguf")
st, body = req("/api/share", {"model": big_one, "agent": True, "other": [share_models]})
check(st == 200 and json.loads(body)["state"] == "running", f"POST /api/share starts the child ({st})")
st2, body2 = req("/api/start", {"model": small["path"], "port": port3})
check(st2 == 400 and "Share my numbers" in body2, "a Start while the report runs is refused with the reason")
sh = share_state({"done", "failed"})
check(sh["state"] == "done" and sh["has_markdown"] and "markdown" not in sh, f"the report finishes; /api/status carries no markdown ({sh['state']})")
check(json.loads(req("/api/status")[1])["state"] in ("stopped", "exited", "idle"), "share: the running server was stopped first")
full = json.loads(req("/api/share")[1])
check("args: --out --flush-from --scenario agent" in full["markdown"], f"agent mode becomes --scenario agent, the folders --flush-from ({full['markdown'].splitlines()[-1]})")
check(full.get("removed") == {"home folder": 2, "user name or host name": 1}, f"the share state lists what was removed (read from the report's .json): {full.get('removed')}")
check(full["path"].startswith(ui.REPORT_DIR) and os.path.isfile(full["path"]) and full["issue_url"].endswith("template=benchmark_report.yml") and full["report_dir"] == ui.REPORT_DIR,
      "the report file is in the reports folder; the issue page link is the benchmark template")
lg = [l for _, l in json.loads(req("/api/log?since=0")[1])["lines"]]
check(any(l.startswith("ui: share my numbers") and "fair comparison" not in l for l in lg), "one pair: no --pairs in the child's command")
check(any(l == "share: bench-report: run 2/4: moe-cache ..." for l in lg) and any(l.startswith("ui: share my numbers") for l in lg), "the child's lines are in the log pane")
# Fair comparison: 2 pairs reach bench-report as --pairs 2; out-of-range values are refused; the panel's checks come from /api/ready
st, body = req("/api/share", {"model": big_one, "pairs": 9}); check(st == 400 and "pairs" in body, f"share: pairs above 4: 400 ({st})")
req("/api/share", {"model": big_one, "pairs": 2}); sh = share_state({"done", "failed"})
check(sh["state"] == "done" and sh["pairs"] == 2 and "--pairs 2" in json.loads(req("/api/share")[1])["markdown"], "Fair comparison: --pairs 2 is passed to bench-report")
req("/api/share", {"model": big_one, "pairs": 2, "chat": True, "agent": True}); sh = share_state({"done", "failed"})
mdc = json.loads(req("/api/share")[1])["markdown"]
check(sh["state"] == "done" and sh["chat"] and "--chat" in mdc and "--pairs 2" in mdc and "--scenario" not in mdc, "Long chat: --chat is passed, and the agent scenario is dropped (two different tests)")
st, body = req("/api/share", {"model": big_one, "limit_gb": 2}); check(st == 400 and "limit_gb" in body, f"share: a limit under 4 GB: 400 ({st})")
req("/api/share", {"model": big_one, "pairs": 2, "chat": True, "limit_gb": 16}); sh = share_state({"done", "failed"})
mdl2 = json.loads(req("/api/share")[1])["markdown"]
check(sh["state"] == "done" and sh["limit_gb"] == 16 and "--limit-gb 16" in mdl2, "Emulated limit: --limit-gb is passed to bench-report")
rdp = json.loads(req("/api/ready?model=" + urllib.parse.quote(small["path"]) + "&pairs=2&chat=1")[1])
check(rdp["preset"]["ctx"] in (16384, 32768, 65536) and rdp["preset"]["pairs"] == 2 and rdp["preset"]["chat"] is True and "GB machine" in rdp["preset"]["text"], f"/api/ready: the machine-size preset ({rdp['preset']['text'][:70]})")
st, body = req("/api/ready?model=" + urllib.parse.quote(small["path"]) + "&limit=2"); check(st == 400, "/api/ready: a limit under 4 GB: 400")
rdc = json.loads(req("/api/ready?model=" + urllib.parse.quote(small["path"]) + "&pairs=2&chat=1")[1])
rds = json.loads(req("/api/ready?model=" + urllib.parse.quote(small["path"]) + "&pairs=2&chat=0")[1])
check(rdc["chat_ctx"] in (16384, 32768, 65536) and rds["chat_ctx"] == 0 and rdc["minutes"] > rds["minutes"] and "long chat" in rdc["checks"][-1]["text"], "/api/ready?chat=1: the estimate counts the conversation and names its context")
st, body = req("/api/ready?model=" + urllib.parse.quote(small["path"]) + "&pairs=2")
rd = json.loads(body) if st == 200 else {}
check(st == 200 and {c["id"] for c in rd.get("checks", [])} >= {"size", "disk", "power", "programs", "plan", "temp", "estimate"} and rd.get("pairs") == 2, f"/api/ready: the panel's checks ({st})")
check(req("/api/ready?model=" + urllib.parse.quote(os.path.join(TMP, "x.gguf")))[0] == 400 and req("/api/ready?model=" + urllib.parse.quote(small["path"]) + "&pairs=9")[0] == 400, "/api/ready: unknown model and pairs out of range: 400")
check("/api/ready" not in ui.REMOTE_GET, "/api/ready stays on this PC (not in the LAN allow-list)")
# exit 3: the model fits; 'measure anyway' passes --force-plugin
fits = gguf_file("Fits-In-RAM.gguf")
req("/api/share", {"model": fits}); sh = share_state({"fits", "done", "failed"})
check(sh["state"] == "fits" and "fits in your RAM" in sh["error"] and "Measure anyway" in sh["error"], f"exit 3: the 'fits in RAM' message with the way out ({sh.get('error', '')[:80]})")
req("/api/share", {"model": fits, "force": True}); sh = share_state({"done", "failed", "fits"})
check(sh["state"] == "done" and "--force-plugin" in json.loads(req("/api/share")[1])["markdown"], "measure anyway: --force-plugin is passed and the report comes back")
# a failure keeps the reason
req("/api/share", {"model": gguf_file("Fail-Doctor.gguf")}); sh = share_state({"failed", "done", "fits"})
check(sh["state"] == "failed" and "exit code 2" in sh["error"] and "doctor found a problem" in sh["error"] and "llama-server not found" in sh["error"], f"a failing bench-report shows why ({sh.get('error', '')[:100]})")
# cancel
slow = gguf_file("Slow-One.gguf")
st, _ = req("/api/share", {"model": slow}); check(st == 200, "share: the slow report starts")
st, body = req("/api/share", {"model": slow}); check(st == 400 and "already" in body, "a second report while one runs: 400")
check(json.loads(req("/api/share/cancel", {})[1])["ok"] is True, "cancel stops the child")
sh = share_state({"cancelled"}, 10); check(sh["state"] == "cancelled", f"the state says cancelled ({sh['state']})")
check(json.loads(req("/api/share/cancel", {})[1])["ok"] is False, "cancel with nothing running: ok false")
st, _ = req("/api/share", {"model": fits, "force": True}); check(st == 200, "after a cancel a new report can start")
share_state({"done", "failed", "fits"})
ui.SHARE_CMD, ui.REPORT_DIR = saved_share
page_html = open(ui.PAGE, encoding="utf-8").read()
check(all(x in page_html for x in ('id="fair"', 'id="sharelimit"', 'id="sharechat"', 'id="ready"', 'id="sharenoise"', 'id="share"', 'id="sharemd"', 'id="sharecopy"', 'id="shareissue"', 'id="sharecancel"', 'id="shareforce"')) and "Nothing is uploaded" in page_html,
      "the page has the Share my numbers button, the report box, Copy, the issue button, Cancel, 'measure anyway' and says nothing is uploaded")


# stage 3: the result card (record -> facts -> SVG with the page's colours) and the "removed before sharing" line, run on the page's own code under node
import shutil, subprocess
node = shutil.which("node")
page = page_html
if node:       # the WHOLE page script must parse: the per-function checks never load it as one (a missing parenthesis once left the page blank)
    _js = os.path.join(TMP, "page_all.js")
    open(_js, "w", encoding="utf-8").write(re.search(r"<script[^>]*>(.*)</script>", page_html, re.S).group(1))
    _o = subprocess.run([node, "--check", _js], capture_output=True, text=True, timeout=60)
    check(_o.returncode == 0, "the page's whole script parses (node --check)" + ("" if _o.returncode == 0 else ": " + _o.stderr[:300]))
if node:
    fn = "".join(re.search(pat, page, re.S).group(0) for pat in (r"function removedText\(r\) \{.*?\n\}\n", r"function recordOf\(md\) \{.*?\n\}\n", r"function cardFacts\(rec\) \{.*?\n\}\n",
                                                                 r"const xmlEsc = [^\n]*\n", r"function cardSvg\(rec, col\) \{.*?\n\}\n"))
    mk = lambda dec_a, dec_b, pre_a, pre_b, cache="cold": {"record_schema": 1, "model": {"file": "Big<&>-Q2_0.gguf"}, "hardware": {"gpu_model": "RX 9070 XT", "ram_gib": 31.0},
        "software": {"moe_cache_version": "0.3.7.1"}, "conditions": {"file_cache": cache}, "settings": {"ctx": 65536}, "protocol": {"runs_per_arm": 4},
        "runs": [{"arm": "stock", "decode_tps": dec_a[0], "prompt_tps": pre_a[0]}, {"arm": "moe-cache", "decode_tps": dec_b[0], "prompt_tps": pre_b[0]},
                 {"arm": "moe-cache", "decode_tps": dec_b[1], "prompt_tps": pre_b[1]}, {"arm": "stock", "decode_tps": dec_a[1], "prompt_tps": pre_a[1]}]}
    recs = [mk([10, 10.2], [19, 19.4], [100, 101], [190, 192]), mk([10, 10.1], [10.4, 10.5], [100, 100], [101, 102]), mk([10, 10], [10, 10], [100, 100], [100, 100])]
    recs[2]["runs"] = [r for r in recs[2]["runs"] if r["arm"] == "stock"]
    md = "text\n```json\n" + json.dumps(recs[0]) + "\n```\nmore\n"
    harness = ("const esc = t => t;\n" + fn + "const COL = {panel:'#111111', line:'#222222', text:'#333333', muted:'#444444', accent:'#555555', ok:'#666666', warn:'#777777'};\n"
               "const recs = " + json.dumps(recs) + ";\nconst md = " + json.dumps(md) + ";\n"
               "console.log(JSON.stringify({rec: recordOf(md) && recordOf(md).record_schema, none: recordOf('no json'), bad: recordOf('```json\\n{oops\\n```'), svgs: recs.map(r => cardSvg(r, COL)),\n"
               "  facts: recs.map(cardFacts), removed: [removedText({'home folder': 2, 'user name or host name': 3}), removedText({})]}));\n")
    hf = os.path.join(TMP, "card.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    check(r_ is not None and r_["rec"] == 1 and r_["none"] is None and r_["bad"] is None, "card: the record is found in the report's JSON block; text without one or a cut block gives none")
    if r_:
        import xml.dom.minidom
        for i, sv in enumerate(r_["svgs"]):
            try:
                xml.dom.minidom.parseString(sv); okx = True
            except Exception as e:
                okx = False; print(e)
            check(okx, f"card {i}: the SVG is well-formed XML (a model name with < & is escaped)")
        s0, s1, s2 = r_["svgs"]
        check("1.91x" in s0 or "1.90x" in s0 or "1.89x" in s0, "card 0: the ratio is written on the bars")
        check(r_["facts"][0]["claim"] is True and "Larger than the noise" in s0 and "#666666" in s0, "card 0: 1.9x with tight runs: 'Larger than the noise' in the ok colour")
        check(r_["facts"][1]["claim"] is False and "Within noise" in s1 and "#777777" in s1, "card 1: +4 % reads 'Within noise ... no claim' in the warning colour")
        check("No ratio" in s2, "card 2: a record without njae runs says no ratio")
        check(all(c in s0 for c in ("#111111", "#222222", "#333333", "#444444", "#555555")) and not re.search(r"#[0-9a-fA-F]{3,6}", re.sub(r"#[0-7]{6}", "", s0)),
              "card: every colour comes from the page's variables (the stub's six), none of its own")
        check("RX 9070 XT" in s0 and "31 GB RAM" in s0 and "COLD start" in s0 and "2 pairs" in s0 and "ctx 65536" in s0 and "v0.3.7.1" in s0, "card: machine, RAM, cold start, pairs, context and version are on it")
        check("Removed before sharing: 2 x home folder, 3 x user name or host name" in r_["removed"][0] and "Nothing needed removing" in r_["removed"][1], "preview: the removed items are listed with counts; none says so")
    _cs = re.search(r"function cardColours\(\) \{.*?\n\}\n", page, re.S).group(0)
    check("getPropertyValue" in _cs and not re.search(r"#[0-9a-fA-F]{3,6}\b", _cs) and all(v in _cs for v in ("--panel", "--accent", "--ok", "--warn", "--muted")), "card: colours are read from the page's CSS variables at draw time (both themes)")
check('id="sharecard"' in page and 'id="sharecardsave"' in page and 'id="shareremoved"' in page, "the page has Copy image, Save image and the removed-items line")


# stage 4: the Results view (API: only listed ids, no paths; page: charts and the per-turn table on the page's own code, untrusted record text is escaped)
_rd = ui.REPORT_DIR
os.makedirs(_rd, exist_ok=True)
rec_res = {"record_schema": 1, "model": {"file": "M<script>alert(1)</script>.gguf"}, "hardware": {"gpu_model": "GPU", "ram_gib": 32}, "conditions": {"file_cache": "cold", "memory_limit": "EMULATED 16 GB"},
           "runs": [{"arm": a, "index": i + 1, "ok": True, "prompt_tps": p_, "decode_tps": d_, "vram_used_peak_mib": 2048.0, "process_ram_peak_mib": 4096.0, "cpu_avg_pct": 30.0,
                     "bands": [{"band": "0k-2k", "turns": 2, "prompt_tps": p_, "decode_tps": d_, "hit_rate_dec_pct": None if a == "stock" else 80.0}, {"band": "2k-4k", "turns": 2, "prompt_tps": p_ / 2, "decode_tps": d_ / 2, "hit_rate_dec_pct": None if a == "stock" else 70.0}],
                     "turns": [{"turn": 0, "kind": "code<b>", "depth_before": 100, "depth_after": 900, "prompt_n": 800, "cache_n": 0, "prompt_tps": p_, "decode_tps": d_, "ttft_s": 1.5, "predicted_n": 100, "read_gb": 0.5, "hits_dec": None if a == "stock" else 8, "misses_dec": None if a == "stock" else 2},
                               {"turn": 1, "kind": "followup", "depth_before": 1000, "depth_after": 1200, "prompt_n": 30, "cache_n": 900, "prompt_tps": p_, "decode_tps": d_ / 2, "ttft_s": 0.1, "predicted_n": 100, "read_gb": 0.0, "hits_dec": None, "misses_dec": None}]}
                    for i, (a, p_, d_) in enumerate((("stock", 100.0, 10.0), ("moe-cache", 200.0, 20.0), ("moe-cache", 190.0, 21.0), ("stock", 98.0, 10.5)))]}
json.dump({"scrubbed": {}, "record": rec_res}, open(os.path.join(_rd, "moe-cache-report-20260101-0000.json"), "w"))
json.dump(rec_res, open(os.path.join(_rd, "moe-cache-report-20260101-0000.record.json"), "w"))     # the same record again: hidden by the .json
json.dump({"no": "record"}, open(os.path.join(_rd, "other.json"), "w"))
st, body = req("/api/results"); lst = json.loads(body)["results"] if st == 200 else []
ids = [x["id"] for x in lst]
check(st == 200 and "r:moe-cache-report-20260101-0000.json" in ids and "r:moe-cache-report-20260101-0000.record.json" not in ids, f"/api/results: lists the reports' records, once each ({ids})")
st, body = req("/api/results?id=" + urllib.parse.quote("r:moe-cache-report-20260101-0000.json"))
check(st == 200 and json.loads(body)["record"]["record_schema"] == 1 and len(json.loads(body)["record"]["runs"]) == 4, "/api/results?id=: the record behind a report's .json")
for bad_id in ("r:../etc/passwd", "r:other.json.json", "x:a.json", "r:/etc/passwd", "../../etc/passwd", "r:" + "a" * 200 + ".json"):
    check(req("/api/results?id=" + urllib.parse.quote(bad_id))[0] == 400, f"/api/results: id {bad_id[:24]!r} is refused (400)")
check(req("/api/results?id=" + urllib.parse.quote("r:other.json"))[0] == 400, "/api/results: a file without a record: 400 with the reason")
check("/api/results" not in ui.REMOTE_GET, "/api/results stays on this PC (not in the LAN allow-list)")
if node:
    fn = "".join(re.search(pat, page, re.S).group(0) for pat in (r"const nz = [^\n]*\n", r"const cfmt = [^\n]*\n", r"function niceMax\(v\) \{.*?\n\}\n", r"function chartSvg\(spec, col, hidden\) \{.*?\n\}\n",
                                                                 r"function resultCharts\(rec\) \{.*?\n\}\n", r"function turnsHtml\(run\) \{.*?\n\}\n"))
    harness = ("const esc = s => String(s).replace(/[&<>\"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;'}[c]));\n" + fn +
               "const COL = {stock:'#444444', moe:'#555555', gpu:'#666666', ok:'#777777', warn:'#888888', bad:'#999999', text:'#333333', muted:'#444444', line:'#222222', panel:'#111111'};\n"
               "const rec = " + json.dumps(rec_res) + ";\nconst specs = resultCharts(rec);\n"
               "console.log(JSON.stringify({titles: specs.map(s => s.title), types: specs.map(s => s.type), svgs: specs.map(s => chartSvg(s, COL, new Set())), hid: chartSvg(specs[0], COL, new Set(['moe-cache'])),\n"
               "  turns: turnsHtml(rec.runs[1]), none: turnsHtml({}), empty: resultCharts({runs: []}).length, ratio: specs[0].series.map(s => s.values)}));\n")
    hf = os.path.join(TMP, "charts.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-600:])
    check(r_ is not None and r_["titles"][:2] == ["Prompt reading speed", "Answer speed"] and "Answer speed by conversation depth" in r_["titles"] and "Expert cache hit rate by depth (decode)" in r_["titles"]
          and "Answer speed turn by turn" in r_["titles"] and "GPU memory in use (peak)" in r_["titles"] and r_["empty"] == 0, f"charts: speed bars, depth lines, hit rate, turn by turn, resources ({r_ and r_['titles']})")
    if r_:
        import xml.dom.minidom
        okx = True
        for sv in r_["svgs"] + [r_["hid"]]:
            try:
                xml.dom.minidom.parseString(sv)
            except Exception as e:
                okx = False; print(e)
        check(okx, "charts: every SVG is well-formed XML")
        check("1.97x" in r_["svgs"][0], "charts: the bar chart prints the njae / stock ratio")
        check(r_["hid"].count("<rect") < r_["svgs"][0].count("<rect"), "charts: a hidden series (legend click) is not drawn")
        allsv = "".join(r_["svgs"])
        check(not re.search(r"#[0-9a-fA-F]{3,6}", re.sub(r"#[0-9]{6}", "", allsv)) and "#555555" in allsv and "#444444" in allsv, "charts: stock is the muted colour, njae the accent; all colours come from the page's tokens (none of their own)")
        check("<script>" not in r_["turns"] and "<b>" not in r_["turns"].replace("<br>", "") .replace("<th", "").replace("</th", "") and "code&lt;b&gt;" in r_["turns"], "charts: text from a record is escaped in the per-turn table")
        check("Expert MB per token" in r_["turns"] and ">5.00<" in r_["turns"] and "80.0 %" in r_["turns"] and "no per-turn numbers" in r_["none"], "per-turn table: Expert MB per token (0.5 GB / 100 tokens = 5.00), expert hits, and a clear line for a run without turns")
    _cc = re.search(r"function chartColours\(\) \{.*?\n\}\n", page, re.S).group(0)
    check("getPropertyValue" in _cc and not re.search(r"#[0-9a-fA-F]{3,6}\b", _cc) and all(v in _cc for v in ("--muted", "--accent", "--gpu", "--ok", "--warn", "--bad", "--panel")), "charts: colours are read from the page's CSS variables at draw time (both themes)")
if node:
    hostile = json.loads(json.dumps(rec_res))
    for r_h in hostile["runs"]:
        r_h["bands"][0]["turns"] = "<img src=x onerror=alert(1)>"
        r_h["bands"][0]["band"] = "<svg onload=alert(2)>"
        r_h["turns"][0]["prompt_n"] = "<img src=x onerror=alert(3)>"
        r_h["turns"][0]["cache_n"] = "<b onmouseover=alert(4)>"
        r_h["turns"][0]["ttft_s"] = "<i>"
        r_h["arm"] = r_h["arm"]
    fnh = "".join(re.search(pat, page, re.S).group(0) for pat in (r"const nz = [^\n]*\n", r"const cfmt = [^\n]*\n", r"function niceMax\(v\) \{.*?\n\}\n", r"function chartSvg\(spec, col, hidden\) \{.*?\n\}\n",
                                                                  r"function resultCharts\(rec\) \{.*?\n\}\n", r"function turnsHtml\(run\) \{.*?\n\}\n"))
    hh = ("const esc = s => String(s).replace(/[&<>\"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '\"': '&quot;'}[c]));\n" + fnh +
          "const COL = {stock:'#444444', moe:'#555555', gpu:'#666666', ok:'#777777', warn:'#888888', bad:'#999999', text:'#333333', muted:'#444444', line:'#222222', panel:'#111111'};\n"
          "const rec = " + json.dumps(hostile) + ";\nconst specs = resultCharts(rec);\n"
          "const all = specs.map(s => chartSvg(s, COL, new Set())).join('') + specs.map(s => (s.series || []).map(x => (x.tips || []).join('')).join('')).join('') + turnsHtml(rec.runs[1]);\n"
          "console.log(JSON.stringify({all}));\n")
    hfh = os.path.join(TMP, "hostile.js"); open(hfh, "w", encoding="utf-8").write(hh)
    oh = subprocess.run([node, hfh], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        allh = json.loads(oh.stdout.strip().splitlines()[-1])["all"]
    except Exception:
        allh = None; print(oh.stdout[-300:], oh.stderr[-500:])
    check(allh is not None and not re.search(r"<(img|svg|b|i)\b[^>]*(onerror|onload|onmouseover)", allh) and "<img" not in allh and "&lt;img src=x onerror=alert(1)&gt;" in allh and "&lt;img src=x onerror=alert(3)&gt;" in allh,
          "charts: a hostile record (img / svg / b tags with event handlers in turns, cached tokens, band names) renders as text in the tips, the SVG and the per-turn table")
check(all(x in page for x in ('id="resdlg"', 'id="reslist"', 'id="rescharts"', 'id="resturns"', 'id="resopen"', 'id="chart-tip"')), "the page has the Results dialog, its list, charts, per-turn table and the button")
import re as _re2
_pr = page_html[page_html.index("async function paintReady"):page_html.index("async function paintShare")]
check(not _re2.search(r"#[0-9a-fA-F]{3,6}\b|rgb\(", _pr) and "var(--" not in _pr and 'class="dot' in _pr, "the ready panel takes its colours from the page's .dot classes (both themes), none of its own")

srv.shutdown()

# Windows without nvidia-smi: VRAM through the launcher's helpers (mocked: they need Windows and a llama-server)
mc = ui.mc
saved = mc.pick_gpu, mc.list_devices, mc.win_dedicated_vram
mc.list_devices = lambda ls, ttl=60.0: "listing"
mc.pick_gpu = lambda listing, want=None: ("Vulkan1", "AMD Radeon RX 7900 XT", 18000)
mc.win_dedicated_vram = lambda: {"AMD Radeon RX 7900 XT": 20 * 2**30, "AMD Radeon(TM) Graphics": 512 * 2**20}
g = ui.windows_gpu_once("llama-server")
check(g == {"name": "AMD Radeon RX 7900 XT", "free": 18000 * 2**20, "total": 20.0 * 2**30, "integrated": False, "device": "Vulkan1",
            "adapter": "AMD Radeon RX 7900 XT"}, f"discrete AMD GPU: free and total ({g})")
mc.pick_gpu = lambda listing, want=None: ("Vulkan0", "AMD Radeon(TM) Graphics", 16000)
g = ui.windows_gpu_once("llama-server")
check(g["integrated"] and g["total"] is None and "integrated" in g["name"], "integrated GPU: marked, no dedicated total")
# LAUNCHER-991 review: the adapter name llama.cpp lists need not equal the registry's (driver suffix, no (TM)): the iGPU must still be recognised
mc.pick_gpu = lambda listing, want=None: ("Vulkan0", "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", 16000)
g = ui.windows_gpu_once("llama-server")
check(g["integrated"] and g["total"] is None, f"integrated GPU listed under a different name than the registry's ('AMD Radeon Graphics (RADV ...)' vs 'AMD Radeon(TM) Graphics'): still integrated ({g['integrated']})")
mc.pick_gpu = lambda listing, want=None: ("Vulkan1", "AMD Radeon RX 7900 XT (RADV NAVI31)", 18000)
g = ui.windows_gpu_once("llama-server")
check(not g["integrated"] and g["total"] == 20.0 * 2**30, "a discrete card listed with a driver suffix: its dedicated total is found")
mc.pick_gpu, mc.list_devices, mc.win_dedicated_vram = saved
ui.vram_now, ui._GPU["gpu"] = (lambda: None), {"name": "AMD Radeon RX 7900 XT", "free": 15 * 2**30, "total": 20.0 * 2**30, "integrated": False}
si = ui.system_info()
check(si["gpu"] == "AMD Radeon RX 7900 XT" and si["vram_free"] == 15 * 2**30 and si["vram_total"] == 20 * 2**30, "the status uses it when nvidia-smi and sysfs have nothing")

# warnings: llama-server's "no usable GPU found" only repeats the plan; real warnings still show
check(not ui.is_warning("warning: no usable GPU found, --gpu-layers option will be ignored") and ui.is_warning("njae: WARNING: the plugin did not load: test")
      and ui.is_warning("error: invalid argument: --foo"), "warnings: 'no usable GPU found' left out, real warnings kept")
# LAUNCHER-1145: the RAM note is a 'moe-cache: warning:' line, so the page and the Monitor (top) lift it; the probes and the thread on this machine
import commit_guard as _cgd
import moe_cache_monitor as _mon
_note = _cgd.ram_note_line(13.1e9, 1.2e9, 31.2e9)
check(ui.is_warning(_note) and _mon.classify(_note, False)[1] == "warn", f"RAM note: the control page and the Monitor lift it as a warning ({_note[:60]}...)")
_r = ui.mc.proc_resident_bytes(os.getpid())
check(_r and _r > 1e6, f"RAM note probe: this process's resident memory is readable ({_r})")
_pr = ui.mc.ram_note_probe(os.getpid())
check(_pr and _pr[0] > 1e6 and 0 < _pr[1] <= _pr[2], f"RAM note probe: (resident, available, total) on this machine ({[round(x / 1e9, 2) for x in _pr] if _pr else _pr})")
_said = []; _alive = [True]
_n = ui.mc.start_ram_note(types.SimpleNamespace(pid=os.getpid(), poll=lambda: None if _alive[0] else 0), {}, say_fn=_said.append, probe=lambda: (13.1e9, 1.2e9, 31.2e9))
for _i in range(40):
    if _said: break
    time.sleep(0.05)
_alive[0] = False
check(_n is not None and len(_said) == 1 and _said[0] == _note, f"RAM note: the thread says the line once for a squeezed machine ({len(_said)} lines)")
check(ui.mc.start_ram_note(types.SimpleNamespace(pid=1, poll=lambda: 0), {"MOE_CACHE_RAM_NOTE": "0"}, say_fn=_said.append) is None, "RAM note: NJAE_RAM_NOTE=0 turns it off")

# benchmark comparison: stock and moe-cache runs of one model side by side
R0 = {"model": "Q.gguf", "ram_gb": "12", "ctx": "8192", "start": "warm", "gpu": "G", "os": "Linux", "hit_rate": ""}
rows = [dict(R0, mode="stock llama-server (--stock, to compare)", decode_mean="5.00", prefill="100.0", time="t1"),
        dict(R0, mode="moe-cache exact", decode_mean="20.00", prefill="150.0", hit_rate="0.950", time="t2"),
        dict(R0, mode="stock llama-server (--stock, to compare)", decode_mean="10.00", prefill="100.0", time="t3"),      # newer stock run wins
        dict(R0, mode="moe-cache --fast", decode_mean="22.00", prefill="", time="t4"),
        dict(R0, ram_gb="24", mode="moe-cache exact", decode_mean="30.00", prefill="200.0", time="t5"),                 # no stock at 24 GB: no pair
        dict(R0, mode="all experts on the GPU", decode_mean="50.00", prefill="300.0", time="t6")]
cmp_ = ui.bench_compare(rows)
check(len(cmp_) == 2 and cmp_[0]["mode"] == "moe-cache --fast" and cmp_[1]["mode"] == "moe-cache exact", f"compare: one row per njae mode that has a stock run ({cmp_})")
check(cmp_[1]["decode_x"] == 2.0 and cmp_[1]["prefill_x"] == 1.5 and cmp_[1]["stock_time"] == "t3" and cmp_[0]["prefill_x"] is None,
      "compare: ratio against the newest stock run; a missing number gives no ratio")
mrows = [dict(R0, mode="stock llama-server (--stock, to compare)", decode_mean="10.00", prefill="100.0", time="t1"),
         dict(R0, mode="njae exact + MTP", decode_mean="30.00", prefill="100.0", time="t2")]
check(ui.bench_compare(mrows) == [] and len(ui.bench_compare(mrows + [dict(mrows[0], mode="stock llama-server (--stock, to compare) + MTP")])) == 1,
      "compare: an MTP run pairs only with an MTP run")
check(ui.bench_compare([]) == [] and ui.bench_compare([{"mode": "stock", "decode_mean": "x"}]) == [], "compare: empty or bad rows give nothing")

# one stock-or-plugin rule: the page asks the launcher's decide(), so the two cannot disagree
calls = []
real_decide, ui.mc.decide = ui.mc.decide, (lambda path, ram=None, plugin_wanted=False, stock_wanted=False: calls.append((path, ram)) or (True, 1e9, 64e9))
p = ui.plan_model(small["path"], ram="1")
ui.mc.decide = real_decide
check(calls and all(c == (small["path"], "1") for c in calls) and p["kind"] == "stock", f"the plan follows moe_cache.decide() ({calls}, {p['kind']})")
st, sz, av = ui.mc.decide(small["path"], "64")
_cap = ui.mc.mem_cap()
check(st and av == (min(64e9, _cap) if _cap else 64e9) and sz == ui.size_of(small["path"]), f"decide(): a small model fits in 64 GB (or the memory cap): stock ({av})")
check(not ui.mc.decide(small["path"], "64", plugin_wanted=True)[0], "decide(): --fast/--hybrid/--always-plugin keep the plugin")
check(ui.mc.decide(small["path"], "0.1", stock_wanted=True)[0], "decide(): --stock runs stock even when the model does not fit")
p = ui.plan_model(small["path"], ram="0.1", engine="stock")
check(p["kind"] == "stock" and "as asked" in p["verdict"] and any("--stock" in r for r in p["reasons"]), f"Run as Stock, model bigger than RAM: said plainly ({p['verdict']})")
p = ui.plan_model(small["path"], ram="64", engine="plugin")
check(p["kind"] == "cache" and "--always-plugin" in p["verdict"], f"Run as njae, model fits: the plugin, and why ({p['verdict']})")
_r = " ".join(p["reasons"])
check("long-prompt mode off: the model fits in RAM" in _r and "long-prompt mode from 32k" not in _r,
      f"--always-plugin on a model that fits in RAM: the page says long-prompt is off ({_r[:200]})")
base = {"model": "/m.gguf", "port": 8080}
check("--stock" in ui.server_args(dict(base, engine="stock", mode="fast")) and "--fast" not in ui.server_args(dict(base, engine="stock", mode="fast")),
      "server args: Stock wins over Fast (they cannot go together)")
check("--always-plugin" in ui.server_args(dict(base, engine="plugin")) and "--always-plugin" not in ui.server_args(dict(base, engine="plugin", mode="fast")),
      "server args: njae adds --always-plugin (not needed with --fast)")
check("--exact" not in ui.server_args(dict(base)) and "--exact" not in ui.server_args(dict(base, mode="default")) and "--exact" in ui.server_args(dict(base, mode="exact"))
      and "--exact" in ui.server_args(dict(base, mode="exact", engine="plugin")) and "--exact" not in ui.server_args(dict(base, mode="fast"))
      and "--exact" not in ui.server_args(dict(base, engine="stock")), "Default mode passes no --exact (the launcher's defaults), Exact passes it; fast and stock do not")
check("--mtp" in ui.server_args(dict(base, mtp=True)) and "--no-mtp" in ui.server_args(dict(base, mtp=False))
      and not any("mtp" in x for x in ui.server_args(dict(base, mtp=None))), "server args: MTP On / Off / Auto")
# MTP line in the plan: the launcher's own mtp_decide(); the head is faked here (the real reader is tested in planner_test)
import gguf_plan
real_ml, gguf_plan.mtp_layers = gguf_plan.mtp_layers, (lambda path: (1, 1) if "GLM" in path or "Small" in path else (0, 0))
ui._MTP_SERVER.update({"ls-new": True, "ls-old": False})
_dense_real = ui.mc.is_dense_model
check(_dense_real(small["path"]) is True, "the synthetic test model is dense (header: no expert layers)")
# DECODE-1860 (2026-12-28): the row mtp is off (wrong-output guard): Auto is off, and the line says why and how to turn it on
import moe_cache_approx as _ax_mtp
_r = ui.mtp_reason(small["path"], None, False, "ls-new")
check(_r.startswith("MTP off") and "--mtp turns it on" in _r and "held since 2026-12-28" in _r, f"MTP: Auto with the row off: off, says why and how to turn it on ({_r[:120]})")
check(ui.mtp_reason(small["path"], True, False, "ls-new").startswith("MTP on: the model has an MTP head"), "MTP: On (--mtp) with the row off: on")
_ax_mtp.token_mode("mtp")["status"] = "kept"      # the checks below keep the default-on path tested for when the gate passes (this process only)
# LAUNCHER-1641 (was LAUNCHER-1133's hard off): a dense model is on by default like a MoE model; the line says the per-machine forecast after the GPU plan decides
_r = ui.mtp_reason(small["path"], None, True, "ls-new")
check(_r.startswith("MTP on: by default") and "per-machine rule" in _r and "--no-mtp turns it off" in _r, f"MTP: dense model, agent mode: on by default, the rule decides after the plan ({_r[:80]})")
check(ui.mtp_reason(small["path"], None, False, "ls-new").startswith("MTP on: by default"), "MTP: dense model, plain server: the same line")
check(ui.mtp_reason(small["path"], True, True, "ls-new").startswith("MTP on: the model has an MTP head"), "MTP: dense model with --mtp: on")
ui.mc.is_dense_model = lambda path: False          # the tests below see an MoE model
# DEFAULTS-1613 (owner 2026-12-21): drafting is ON for users: Auto is on and says how to turn it off
_r = ui.mtp_reason(small["path"], None, True, "ls-new")
check(_r.startswith("MTP on: by default") and "--no-mtp turns it off" in _r, f"MTP: Agent mode, head, new llama-server: on by default, and how to turn it off ({_r})")
check(ui.mtp_reason(small["path"], None, False, "ls-new") == _r, "MTP: plain server with a head: the same line")
check(ui.mtp_reason(small["path"], True, True, "ls-new").startswith("MTP on: the model has an MTP head"), "MTP: On (--mtp) in Agent mode: on, and why")
check(ui.mtp_reason(small["path"], None, False, "ls-new", "safe").startswith("MTP on") and ui.mtp_reason(small["path"], None, False, "ls-new", "bogus").startswith("MTP on: by default"),
      "MTP: Auto with an --approx tier that drafts: on, as Start runs it (the page line follows the tier)")
check(ui.mtp_reason(small["path"], None, False, "ls-new", "safe", "stock").startswith("MTP off: --stock"), "MTP: the stock engine: off, as Start runs it (--stock keeps the default off; Start refuses --approx with --stock)")
check(ui.mtp_reason(small["path"], True, False, "ls-new", "", "stock").startswith("MTP on"), "MTP: the stock engine with On: on (you asked)")
check("no MTP speculative decoding" in ui.mtp_reason(small["path"], True, True, "ls-old"), "MTP: On with an old llama-server: says Start would stop, and why")
check(ui.mtp_reason(small["path"], False, True, "ls-new") == "MTP off (--no-mtp)", "MTP: Off")
check(ui.mtp_reason(blob, True, True, "ls-new").startswith("MTP: Start would stop with: --mtp: the model has no MTP head"), "MTP: On for a model without a head: says Start would stop")
check(ui.mtp_reason(blob, None, False, "ls-new") is None, "MTP: no head, plain server: nothing to say")
check("fails" not in ui.mtp_reason("/m/GLM-5.3-Flash.gguf", None, True, "ls-new"), "MTP: no GLM caveat any more (GLM + MTP works, RESULTS 60)")
p = ui.plan_model(small["path"], ram="1", agent=True, mtp=None, ls="ls-new")
check(any(r.startswith("MTP on: by default") for r in p["reasons"]), "MTP: the plan's Why list says Auto turns it on in Agent mode")
p = ui.plan_model(small["path"], ram="1", agent=True, mtp=True, ls="ls-new")
check(any(r.startswith("MTP on:") for r in p["reasons"]), "MTP: with On, the plan's Why list has the on line")
ui.mc.is_dense_model = _dense_real
gguf_plan.mtp_layers = real_ml
_ax_mtp.token_mode("mtp")["status"] = "lost"
check(not any(x in ui.server_args(dict(base, engine="auto")) for x in ("--stock", "--always-plugin")), "server args: Auto adds nothing")
check(not ui.mc.decide(small["path"], f"{(sz + ui.mc.STOCK_HEADROOM - 1) / 1e9}")[0], "decide(): model + 1.5 GB headroom must fit")

# Windows + AMD rules in the plan, in the launcher's words (the checkpoint rule is the launcher's own function)
fn = os.path.join(TMP, "Flash-Next-IQ2_XS.gguf")
gguf_header(fn, [("general.architecture", "qwen4exp"), ("qwen4exp.block_count", 48), ("qwen4exp.expert_count", 512)])
amd = {"device": "Vulkan0", "adapter": "AMD Radeon RX 9070 XT"}
real_drv, ui.mc.win_driver_version = ui.mc.win_driver_version, (lambda name: "")      # the driver of the machine running the test (a PC with the fixed AMD driver) must not decide: unknown = the workaround applies
rs = ui.windows_amd_rules(amd, fn, agent=True, windows=True)
check(len(rs) == 1 and "--ctx-checkpoints 0" in rs[0] and "agents:" in rs[0] and not any("system RAM" in r or "stay on the CPU" in r for r in rs),
      f"Flash-Next on an AMD GPU: checkpoints off; no 'all experts on the CPU' rule any more ({rs})")
check(ui.mc.WINDOWS == (os.name == "nt"), "the launcher's WINDOWS flag is put back")
check(ui.windows_amd_rules(amd, blob, windows=True) == [], "Qwen3.6: no AMD rule")
check(ui.windows_amd_rules({"device": "CUDA0", "adapter": "NVIDIA GeForce RTX 4060"}, fn, windows=True) == [], "NVIDIA: no AMD rule")
check(ui.windows_amd_rules(amd, fn, windows=False) == [], "Linux: no AMD rule")
ui.mc.win_driver_version = real_drv
ui.WINDOWS, ui._GPU["gpu"] = True, dict(amd, free=15 * 2**30, integrated=False)
_planner[0] = lambda path, ctx, ram, vram, kv="f16": dict(PLAN, free_vram_GiB=float(vram or 0))
real_decide, ui.mc.decide = ui.mc.decide, (lambda path, ram=None, plugin_wanted=False, stock_wanted=False: (stock_wanted, 68e9, 24e9))
p = ui.plan_model(fn, ram="24")
ui.WINDOWS, ui.mc.decide = os.name == "nt", real_decide
check(p["numbers"]["free_vram_GiB"] == 15.0 and not any("system RAM" in r or "stay on the CPU" in r for r in p["reasons"]),
      f"plan on Windows + AMD, model bigger than RAM: the free VRAM found goes to the planner, no 'experts on the CPU' rule ({p['numbers']['gpu_expert_layers']} GPU layers)")

# --ram is GB; the planner's --ram-gib and the plugin's MOE_CACHE_RAM_GIB are GiB (B1: --ram 20 planned 21.5 GB under a 20 GB job limit)
check(mc.ram_gib("20") == "18.626" and abs(float(mc.ram_gib(12.5)) * 2**30 - 12.5e9) < 1e6, f"ram_gib: GB -> GiB ({mc.ram_gib('20')})")
seen = []
real_pa, ui.mc.planner_answer = ui.mc.planner_answer, (lambda model, ctx, ram_gib=None, vram_gib=None: seen.append((model, ctx, ram_gib, vram_gib)) or {})
ui.launcher_view = real_view
try:
    try:
        ui.launcher_view(fn, "20", None, 8192, "exact", False, "plugin", None, None)
    except RuntimeError:
        pass            # the mocked planner answers {}: only what it was asked matters here
finally:
    ui.mc.planner_answer = real_pa
    ui.launcher_view = fake_view
want_gib = float(f"{mc.mem_for_server('20') / 2**30:.3f}")   # 18.626, or less on a machine with less RAM (the launcher's RAM cap; CI runners have 16 GB)
check(seen and seen[0][2] == want_gib, f"the page passes --ram 20 GB to the planner as {want_gib} GiB (capped GB -> GiB), through the launcher's plan ({seen})")

# ---- v0.3.2 page fixes: draft heads are not models, the verdict is not an error, readable selected buttons, the "Which model?" card ----
import re, shutil, subprocess
def tgguf(path, tensors):
    def gs(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = gs("general.architecture") + struct.pack("<I", 8) + gs("tst")
    ti = b"".join(gs(n) + struct.pack("<IQIQ", 1, 8, 0, 32 * i) for i, n in enumerate(tensors))
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + kv + ti
    open(path, "wb").write(head + b"\0" * (-len(head) % 32) + b"\0" * 32 * len(tensors))
hm = os.path.join(TMP, "heads"); os.makedirs(hm)
tgguf(os.path.join(hm, "Full-Q4_K_M.gguf"), ["blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.1.nextn.eh_proj.weight"])          # a model that carries its own MTP layer
tgguf(os.path.join(hm, "Drafty-Q8_0.gguf"), ["blk.1.nextn.eh_proj.weight", "blk.1.nextn.enorm.weight", "blk.1.attn_q.weight"])      # only the head's layer: not a model
open(os.path.join(hm, "mtp-Qwen3.8-Flash-Next-Q8_0.gguf"), "wb").write(b"GGUF" + b"\0" * 60)                                         # named as a head
open(os.path.join(hm, "Broken-Q4.gguf"), "wb").write(b"GGUF" + b"\0" * 60)                                                           # unreadable header: still listed
hn = [m["name"] for m in ui.find_models([hm])]
check(hn == ["Broken-Q4", "Full-Q4_K_M"], f"draft / MTP heads are not in the models list (mtp- name, nextn-only tensors); a model with its own head stays ({hn})")
check(not ui.picker.is_draft_head(os.path.join(hm, "Full-Q4_K_M.gguf")) and ui.picker.is_draft_head(os.path.join(hm, "Drafty-Q8_0.gguf")), "is_draft_head: by tensors")
fl = ui.picker.find_local([hm], []); check("qwen3.6-35b" not in fl, "the picker's local models skip draft heads too")
os.rename(os.path.join(hm, "mtp-Qwen3.8-Flash-Next-Q8_0.gguf"), os.path.join(hm, "mtp-Qwen3.6-35B-A3B-Q8_0.gguf"))
check("qwen3.6-35b" not in ui.picker.find_local([hm], []), "an mtp- file named like Qwen3.6 is not taken for the Qwen3.6 model")

# verdict wording: what will happen, no 'does not fit', and the colour of the 'cache' class is not a warning colour
for md_, ram_ in (("exact", "1"), ("fast", "1"), ("hybrid", "1")):
    pv = ui.plan_model(small["path"], ram=ram_, mode=md_)
    check(pv["verdict"].startswith("runs with njae") and "does not fit" not in pv["verdict"] and "bigger than free RAM" in pv["verdict"], f"verdict ({md_}): {pv['verdict']}")
check("does not fit" not in ui.plan_model(small["path"], ram="1", engine="stock")["verdict"], "verdict (--stock, bigger than RAM): no 'does not fit'")

# colours: WCAG contrast of the segmented buttons and the card colours, in the light and the dark theme (parsed from the page's CSS)
html = open(ui.PAGE, encoding="utf-8").read()
def theme_vars(block):
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", block))
light = theme_vars(re.search(r"^:root \{(.*?)\}", html, re.M | re.S).group(1))
dark = theme_vars(re.search(r":root\[data-theme=dark\] \{(.*?)\}", html, re.S).group(1))
darkmq = theme_vars(re.search(r"prefers-color-scheme: dark\) \{ :root:not\(\[data-theme=light\]\) \{(.*?)\} \}", html, re.S).group(1))
check(dark == darkmq and "on-ink" in light and "on-ink" in dark, "the dark theme variables are the same in the media query and in data-theme=dark")
def lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)
def rule(sel):
    """declarations of the LAST rule whose selector is exactly `sel` (the cascade: later wins at equal specificity)"""
    found = [m.group(1) for m in re.finditer(r"(?:^|\})\s*" + re.escape(sel) + r"\s*\{([^}]*)\}", html)]
    assert found, sel
    return dict((k.strip(), v.strip()) for k, v in (d.split(":", 1) for d in found[-1].split(";") if ":" in d))
def resolve(v, t):
    m = re.fullmatch(r"var\(--([\w-]+)\)", v)
    return t[m.group(1)] if m else v
pairs = [("selected", ".seg button.on", "background", "color"), ("selected, disabled", ".seg button.on:disabled", "background", "color")]
for nm, t in (("light", light), ("dark", dark)):
    for what, sel, bgk, fgk in pairs:
        r_ = rule(sel); c = contrast(resolve(r_[bgk], t), resolve(r_[fgk], t))
        check(c >= 4.5, f"{nm} theme, segmented button {what}: text/background contrast {c:.1f} (>= 4.5)")
    hov = rule(".seg button:hover:not(:disabled):not(.on)"); c = contrast(resolve(hov["background"], t), resolve(hov["color"], t))
    check(c >= 4.5, f"{nm} theme, segmented button hover: contrast {c:.1f}")
    c = contrast(t["panel"], resolve(rule(".seg button:disabled")["color"], t)); check(c >= 4.5, f"{nm} theme, segmented button disabled on the panel: contrast {c:.1f}")
    c = contrast(t["panel"], t["text"]); check(c >= 4.5, f"{nm} theme, unselected segmented button text on the panel: contrast {c:.1f}")
    for nm2 in ("warn", "muted", "text", "bad"):
        for bg in ("panel", "bg"):
            c = contrast(t[bg], t[nm2]); check(c >= 4.5, f"{nm} theme, --{nm2} on --{bg} (card, model list): contrast {c:.1f}")
    for sel in ("button.primary", ".msg.user"):     # Start, Remember the choice, the user's chat bubble: text on the accent (was ~3:1 in the dark theme)
        r_ = {}
        for m in re.finditer(r"(?:^|\})\s*" + re.escape(sel) + r"\s*\{([^}]*)\}", html):    # every rule in order, later declarations win (a width-only rule comes last)
            r_.update((k.strip(), v.strip()) for k, v in (d.split(":", 1) for d in m.group(1).split(";") if ":" in d))
        c = contrast(resolve(r_["background"], t), resolve(r_["color"], t))
        check(c >= 4.5, f"{nm} theme, {sel} text on the accent: contrast {c:.1f} (>= 4.5)")
    # DOCS-031: Stop / Stop generating (button.danger): white on the dark theme's light red was 2.4:1
    r_ = {}
    for m in re.finditer(r"(?:^|\})\s*button\.danger\s*\{([^}]*)\}", html):
        r_.update((k.strip(), v.strip()) for k, v in (d.split(":", 1) for d in m.group(1).split(";") if ":" in d))
    full = lambda h: "#" + "".join(ch * 2 for ch in h[1:]) if len(h) == 4 else h
    c = contrast(full(resolve(r_["background"], t)), full(resolve(r_["color"], t)))
    check(c >= 4.5, f"{nm} theme, button.danger (Stop): text on the red: contrast {c:.1f} (>= 4.5)")
check(resolve(rule(".cache")["color"], light) == light["text"], "the 'runs with njae' class is neutral text, not the warning colour")
check("seg button.on { background:var(--accent); color:#fff" not in html and "color:var(--bg)" not in rule(".seg button.on").get("color", ""), "no leftover selected rule with the page background as text colour")

# the Mode texts: Default says what the launcher's defaults do; Exact says it turns them off; Fast says what it changes
_mh = re.search(r"const MODEHINT = \{.*?\};", html, re.S).group(0)
check("long-prompt mode from 32k" in _mh and "f16 KV cache" in _mh and "q8_0 only when f16 cannot fit" in _mh and "MTP" in _mh and "Exact (--exact): same output as plain llama.cpp" in _mh
      and "same output as stock llama.cpp (default)" not in html, "Mode help: Default and Exact wording")
check('data-v="default">Default</button><button data-v="exact">Exact</button>' in html and 'mode: "default"' in html, "Mode buttons: Default first, S.mode starts as default")
check("1 token in 40-50 comes out different" in re.search(r"const MODEHINT = \{.*?\};", html, re.S).group(0) and "no win on the PC" in re.search(r"const MODEHINT = \{.*?\};", html, re.S).group(0) and "10 % faster" not in html, "Mode help: Fast says what it changes, no speed figure")

# the card: run the page's own loadPick() under node with a stub DOM and look at the HTML it builds
node = shutil.which("node")
if node:       # the WHOLE page script must parse: the per-function checks never load it as one (a missing parenthesis once left the page blank)
    _js = os.path.join(TMP, "page_all.js")
    open(_js, "w", encoding="utf-8").write(re.search(r"<script[^>]*>(.*)</script>", open(ui.PAGE, encoding="utf-8").read(), re.S).group(1))
    _o = subprocess.run([node, "--check", _js], capture_output=True, text=True, timeout=60)
    check(_o.returncode == 0, "the page's whole script parses (node --check)" + ("" if _o.returncode == 0 else ": " + _o.stderr[:300]))
if node:
    spec2 = dict(fake_spec, local={}, disk_kind="HDD")
    jj = {"machine": spec2, "lines": ui.picker.spec_lines(spec2), "recommendations": [ui.picker.recommend(spec2, "agents")]}     # what /api/pick sends
    src = re.search(r"async function loadPick\(\) \{.*?\n\}\n", html, re.S).group(0)
    harness = ("const esc = s => String(s).replace(/[&<>\"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));\n"
               "const fmtGB = b => (b / 1e9).toFixed(1) + ' GB'; const S = { pickuse: 'agents' }; const els = {};\n"
               "const $ = id => els[id] || (els[id] = { hidden: false, textContent: '', innerHTML: '', value: '' });\n"
               "const api = async () => (" + json.dumps(jj) + ");\n" + src + "\nloadPick().then(() => console.log(JSON.stringify({ html: els.pickres.innerHTML, btn: els.pickapply.textContent, hidden: els.pickapply.hidden })));\n")
    hf = os.path.join(TMP, "card.js"); open(hf, "w", encoding="utf-8").write(harness)
    out = subprocess.run([node, hf], capture_output=True, text=True, timeout=30)
    try:
        card = json.loads(out.stdout.strip().splitlines()[-1])["html"]
    except Exception:
        card = ""; print(out.stdout[-300:], out.stderr[-500:])
    check(card.count("<h5>") >= 1 and "Your machine" in card and all(f"<td>{k}</td>" in card for k in ("RAM", "GPU", "Disk", "CPU", "llama.cpp")), "card: a 'Your machine' table with RAM, GPU, Disk, CPU, llama.cpp")
    check(len(re.findall(r'<div class="name">', card)) == 1 and 'class="nums"' in card and "tok/s" not in card, "card: the recommendation is one bold name line with its numbers (no speed figures in 0.3.9)")
    check('class="why"' in card and 'class="alts"' in card or jj["recommendations"][0]["alternatives"] == [], "card: a Why line and the alternatives as a list")
    dm = re.search(r"<details>.*</details>", card, re.S)
    check(bool(dm) and "pwarn" in dm.group(0) and "pwarn" not in card[:dm.start()] and 'class="err"' not in card, "card: warnings sit in the collapsed details, in the one warning colour (no red 'err')")
    check(card.count("<br>") == 0, "card: no run-together <br> text wall")
    check('<div class="pickcard"><div id="pickres">' in html and re.search(r'class="pickact"><button id="pickapply"', html), "card: the Use it button is inside the card, in its own action row")
else:
    print("  skip card test: node not found")

# ---- GUI-1037 (the audit's question is an in-page bar, not window.confirm) and GUI-1038 (first paint says "scanning", not "no model") ----
check('id="confirmbar"' in html and 'id="confirmok"' in html and 'id="confirmno"' in html and re.search(r'id="confirmbar"[^>]*\bhidden\b', html), "GUI-1037: the page has a confirm bar (hidden until asked) with OK and Cancel")
check(re.search(r'id="nomodels"[^>]*>Scanning for models', html) and re.search(r'<b id="topmodel">scanning', html) and "scanning: true" in html, "GUI-1038: the HTML as first painted says 'Scanning for models…' / 'scanning…', not 'no model'")
if node and "function askConfirm(" not in html:
    check(False, "GUI-1037: the page has no askConfirm() (in-page confirmation); the audit would still use window.confirm")
if node and "function askConfirm(" in html:
    def _fn(name, kind="function"):
        return re.search(r"(?:async )?function " + name + r"\(.*?\n\}\n", html, re.S).group(0)
    dom = ("const els = {}; const $ = id => els[id] || (els[id] = { hidden: false, textContent: '', innerHTML: '', value: '', focus() { this.focused = true; } });\n"
           "const esc = s => String(s); const fmtGB = b => b + ' B'; const shortName = n => n; const planKey = p => p; const mtpChip = () => '';\n"
           "const listeners = []; const document = { addEventListener(t, f) { listeners.push(f); }, removeEventListener(t, f) { const i = listeners.indexOf(f); if (i >= 0) listeners.splice(i, 1); } };\n")
    # the audit: window.confirm is blocked (what an embedded browser does: it returns false/undefined without showing anything); the question must still reach the user
    audit = (dom + "globalThis.confirm = () => false;\nlet confirmDone = null;\n" + _fn("askConfirm") + "\n" + _fn("startAudit") + "\n"
             "const C = { chat: { messages: [{ content: 'an answer' }] } }; const S = {}; const calls = []; const shown = [];\n"
             "const api = async u => { calls.push(u); return u == '/api/audit/plan' ? { ok: true, why: 'a second server starts' } : {}; };\n"
             "const showErr = t => shown.push(t); const buildMsgs = () => []; const pollAudit = () => {}; const paintChat = () => {}; globalThis.setInterval = () => 1;\n"
             "async function main() {\n"
             "  const out = {};\n"
             "  let p = startAudit(0); await new Promise(r => setTimeout(r, 20));\n"
             "  out.shown = !els.confirmbar.hidden; out.text = els.confirmtext.textContent; out.ok = els.confirmok.textContent; out.before = calls.slice();\n"
             "  els.confirmok.onclick(); await p; out.after = calls.slice(); out.hidden = els.confirmbar.hidden; out.audit = !!S.audit;\n"
             "  S.audit = null; calls.length = 0;\n"
             "  p = startAudit(0); await new Promise(r => setTimeout(r, 20)); els.confirmno.onclick(); await p; out.cancel = calls.slice(); out.cancelHidden = els.confirmbar.hidden;\n"
             "  calls.length = 0; p = startAudit(0); await new Promise(r => setTimeout(r, 20)); listeners[0]({ key: 'Escape', preventDefault() {}, stopImmediatePropagation() { out.stopped = true; } }); await p; out.esc = calls.slice(); out.listeners = listeners.length;\n"
             "  const q1 = askConfirm('one'); const q2 = askConfirm('two'); out.replaced = await q1; els.confirmok.onclick(); out.second = await q2;\n"
             "  console.log(JSON.stringify(out));\n"
             "}\nmain();\n")
    af = os.path.join(TMP, "audit_confirm.js"); open(af, "w", encoding="utf-8").write(audit)
    ao = subprocess.run([node, af], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)      # node prints UTF-8; the Windows locale would garble the ellipsis
    try:
        a1 = json.loads(ao.stdout.strip().splitlines()[-1])
    except Exception:
        a1 = {}; print(ao.stdout[-300:], ao.stderr[-500:])
    check(a1.get("shown") and "Audit this answer?" in a1.get("text", "") and "a second server starts" in a1.get("text", "") and a1.get("ok") == "Audit" and a1.get("before") == ["/api/audit/plan"],
          "GUI-1037: with window.confirm blocked, the audit shows its question in the page bar and starts nothing yet")
    check(a1.get("after") == ["/api/audit/plan", "/api/audit/start"] and a1.get("hidden") is True and a1.get("audit"), "GUI-1037: OK in the bar starts the audit and hides the bar")
    check(a1.get("cancel") == ["/api/audit/plan"] and a1.get("cancelHidden") is True, "GUI-1037: Cancel in the bar starts nothing and hides it")
    check(a1.get("esc") == ["/api/audit/plan"] and a1.get("listeners") == 0, "GUI-1037: Escape cancels, and the key listener is removed again")
    check(a1.get("stopped") is True, "GUI-1037: Escape stops there: the page's own Escape handler (settings drawer, menus) does not also fire")
    check(a1.get("replaced") is False and a1.get("second") is True, "GUI-1037: a second question replaces the first (the first answers No), one bar at a time")
    src_audit = _fn("startAudit")
    check(not re.search(r"(?<![A-Za-z.])confirm\(", src_audit), "GUI-1037: startAudit does not call window.confirm any more")
    # the models list: until the scan answers it says scanning
    scan = (dom + "const S = { scanning: true, models: [], plans: {}, sel: null, runKey: null };\nconst paintPlan = () => {}; const planAll = () => {};\n"
            "let release; const api = () => new Promise(r => { release = r; });\n" + _fn("paintModels") + "\n" + _fn("loadModels") + "\n"
            "async function main() {\n  const out = {};\n"
            "  paintModels(); out.first = [els.nomodels.hidden, els.nomodels.textContent, els.topmodel.textContent];\n"
            "  const p = loadModels(true); out.during = [els.nomodels.hidden, els.nomodels.textContent, els.topmodel.textContent, S.scanning];\n"
            "  release({ models: [], folders: ['/m'] }); await p; out.empty = [els.nomodels.hidden, els.nomodels.textContent, els.topmodel.textContent, S.scanning];\n"
            "  const p2 = loadModels(true); release({ models: [{ path: '/m/a.gguf', name: 'a.gguf', size: 5, quant: 'Q4', mtp: null }], folders: ['/m'] }); await p2; out.found = [els.nomodels.hidden, els.topmodel.textContent, S.scanning];\n"
            "  const p3 = loadModels(true); out.rescan = [els.nomodels.hidden, els.topmodel.textContent]; release({ models: [], folders: [] }); await p3;\n"
            "  console.log(JSON.stringify(out));\n}\nmain();\n")
    sf = os.path.join(TMP, "scan_state.js"); open(sf, "w", encoding="utf-8").write(scan)
    so = subprocess.run([node, sf], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)      # node prints UTF-8; the Windows locale would garble the ellipsis
    try:
        s1 = json.loads(so.stdout.strip().splitlines()[-1])
    except Exception:
        s1 = {}; print(so.stdout[-300:], so.stderr[-500:])
    check(s1.get("first") == [False, "Scanning for models…", "scanning…"], f"GUI-1038: before any scan answered the page says scanning, not 'no model' ({s1.get('first')})")
    check(s1.get("during") == [False, "Scanning for models…", "scanning…", True], f"GUI-1038: while loadModels waits for the scan: still 'Scanning for models…' ({s1.get('during')})")
    check(s1.get("empty") and s1["empty"][0] is False and s1["empty"][1].startswith("No .gguf models found") and s1["empty"][2] == "no model" and s1["empty"][3] is False, "GUI-1038: when the scan answers with nothing, the old 'No .gguf models found…' text and 'no model' come back")
    check(s1.get("found") == [True, "a.gguf", False], "GUI-1038: when a model is found the list and the top bar show it, the hint is hidden")
    check(s1.get("rescan") == [True, "a.gguf"], "GUI-1038: a rescan does not blank a list that already has models")
    fail_js = (dom + "const S = { scanning: true, models: [], plans: {}, sel: null, runKey: null };\nconst paintPlan = () => {}; const planAll = () => {};\n"
               "const api = async () => { throw new Error('scan failed'); };\n" + _fn("paintModels") + "\n" + _fn("loadModels") + "\n"
               "loadModels(false).catch(e => console.log(JSON.stringify({ err: e.message, scanning: S.scanning, text: els.nomodels.textContent })));\n")
    ff = os.path.join(TMP, "scan_fail.js"); open(ff, "w", encoding="utf-8").write(fail_js)
    fo = subprocess.run([node, ff], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)      # node prints UTF-8; the Windows locale would garble the ellipsis
    try:
        f1 = json.loads(fo.stdout.strip().splitlines()[-1])
    except Exception:
        f1 = {}; print(fo.stdout[-300:], fo.stderr[-500:])
    check(f1.get("err") == "scan failed" and f1.get("scanning") is False and f1.get("text", "").startswith("No .gguf models found"), "GUI-1038: a scan that fails does not leave the page on 'Scanning…' for good")
else:
    print("  skip GUI-1037/1038 page tests: node not found")

# ---- finding llama-server (one function for the launcher, check, the picker and the page): the order, the registry, the newest supported build ----
import types as _types
mc = ui.mc
root = os.path.join(TMP, "lsfind"); os.makedirs(root)
def mkls(*parts):
    d = os.path.join(root, *parts); os.makedirs(d, exist_ok=True); f = os.path.join(d, mc.llama_exe()); open(f, "wb").write(b"x"); return os.path.abspath(f)
saved_env = {k: os.environ.pop(k, None) for k in ("LLAMA_SERVER", "USERPROFILE")}
saved_fns = (mc.shutil.which, mc.llama_search_dirs, mc.ls_build, mc.ls_api, mc.shipped_apis, mc.WINDOWS, sys.modules.get("winreg"))
real_which = mc.shutil.which
nopath = lambda n, *a, **k: None if n == "llama-server" else real_which(n, *a, **k)
mc.shutil.which = nopath; mc.shipped_apis = lambda: set(); mc.ls_api = lambda p: None; mc.ls_build = lambda p, **kw: None
mc.llama_search_dirs = lambda: []
try:
    r = mc.find_llama_server(saved="")
    check(r["path"] is None and len(r["looked"]) >= 3 and "PATH: not on it" in r["looked"], f"nothing found: path None, and it lists where it looked ({len(r['looked'])} places)")
    mc.default_llama_server(refresh=True); check(mc.default_llama_server() == "llama-server" and "PATH" in mc.ls_looked(), "default_llama_server: plain name when nothing is found; ls_looked() names the places")
    a, b, c = mkls("A"), mkls("B", "bin"), mkls("C")
    mc.llama_search_dirs = lambda: [os.path.join(root, "A"), os.path.join(root, "B"), os.path.join(root, "C"), os.path.join(root, "none")]
    builds = {a: 11000, b: 12500, c: 13000}; apis = {a: "3", b: "3", c: "2"}
    mc.ls_build = lambda p, **kw: builds.get(p); mc.ls_api = lambda p: apis.get(p)
    mc.shipped_apis = lambda: {"3"}
    r = mc.find_llama_server(saved="")
    check(r["path"] == b and r["source"] == "a default folder" and r["build"] == 12500 and sorted(r["others"]) == sorted([a, c]),
          f"folders: the newest build a shipped plugin supports (C is newer but API 2, not shipped) ({os.path.relpath(r['path'], root)})")
    mc.default_llama_server(refresh=True); line = mc.ls_found_line(mc.default_llama_server())
    check(line and "b12500" in line and "API 3" in line and "also found, not used" in line, f"one log line says which one and what else was found ({line and line[:90]})")
    mc.shipped_apis = lambda: set(); r = mc.find_llama_server(saved=""); check(r["path"] == c, "folders: no shipped plugin known: the newest build")
    mc.shipped_apis = lambda: {"3"}
    # explicit settings beat the folders; a stale one falls through; the page's saved path comes before PATH and the folders
    os.environ["LLAMA_SERVER"] = a; r = mc.find_llama_server(saved=c); check(r["path"] == a and r["source"] == "LLAMA_SERVER", "order: LLAMA_SERVER in the process environment first")
    os.environ["LLAMA_SERVER"] = os.path.join(root, "gone", mc.llama_exe()); r = mc.find_llama_server(saved=c)
    check(r["path"] == c and "saved path" in r["source"], "order: a stale LLAMA_SERVER is skipped; the page's saved path is next")
    check(any("no llama-server there" in x for x in r["looked"]), "the stale value is reported in the places looked")
    del os.environ["LLAMA_SERVER"]
    mc.shutil.which = real_which if real_which("llama-server") else (lambda n, *a, **k: "/usr/bin/llama-server" if n == "llama-server" else real_which(n, *a, **k))
    _pw = os.path.abspath(mc.shutil.which("llama-server")); apis[_pw] = "3"       # a PATH server with a supported API (LAUNCHER-689: an unreadable one gives way to the kit's)
    r = mc.find_llama_server(saved=""); check(r["path"] == _pw and r["source"] == "PATH", "order: PATH before the default folders (as an absolute path)")
    del apis[_pw]
    r = mc.find_llama_server(saved=""); check(r["source"] == "a default folder" and "unreadable" in (r["note"] or ""), "order: a PATH server whose API cannot be read gives way to a folder one with a supported API")
    mc.shutil.which = nopath
    # Windows: the registry as stored (setx), user before machine, %VARS% expanded, then the registry PATH
    store = {"HKCU": {}, "HKLM": {}}
    def _open(root_, sub_): return types_k(root_)
    class types_k:
        def __init__(self, r): self.r = r
        def __enter__(self): return self
        def __exit__(self, *x): return False
    def _q(k, name):
        if name not in store[k.r]: raise OSError
        return (store[k.r][name], 2)
    fake = _types.SimpleNamespace(HKEY_CURRENT_USER="HKCU", HKEY_LOCAL_MACHINE="HKLM", OpenKey=_open, QueryValueEx=_q)
    sys.modules["winreg"] = fake; mc.WINDOWS = True
    win = os.path.join(root, "Users", "me"); os.makedirs(win); wa = mkls("w", "reguser"); wm = mkls("w", "regmachine")
    os.environ["USERPROFILE"] = win
    store["HKLM"]["LLAMA_SERVER"] = wm
    r = mc.find_llama_server(saved=""); check(r["path"] == wm and "machine environment" in r["source"], "windows: LLAMA_SERVER only in the machine registry is found")
    store["HKCU"]["LLAMA_SERVER"] = os.path.join("%USERPROFILE%", "..", "..", "w", "reguser", mc.llama_exe())
    r = mc.find_llama_server(saved=""); check(os.path.realpath(r["path"]) == os.path.realpath(wa) and "user environment" in r["source"], f"windows: the user's registry value (with %USERPROFILE% expanded) beats the machine's ({r['source']})")
    os.environ["LLAMA_SERVER"] = a; r = mc.find_llama_server(saved=""); check(r["path"] == a, "windows: the process environment still comes before the registry")
    del os.environ["LLAMA_SERVER"]; store["HKCU"].clear(); store["HKLM"].clear()
    r = mc.find_llama_server(saved=c); check(r["path"] == c, "windows: registry empty: the page's saved path")
    _op = mkls("w", "onpath"); apis[_op] = "3"; pd = os.path.dirname(_op); store["HKCU"]["PATH"] = r"C:\nowhere;" + pd       # a supported API: an unreadable one gives way to a folder server (LAUNCHER-689)
    r = mc.find_llama_server(saved=""); check(os.path.dirname(r["path"] or "") == pd and "PATH in the user environment" in r["source"], f"windows: llama-server on the PATH as the registry stores it ({r['source']})")
    store["HKCU"].clear()
    dl = os.path.join(win, "Downloads", "llama-b12000-bin-win-vulkan-x64"); os.makedirs(dl); open(os.path.join(dl, mc.llama_exe()), "wb").write(b"x")
    mc.llama_search_dirs = saved_fns[1]; got = [d for d in mc.llama_search_dirs()]
    check(dl in got and r"C:\llama" in got and mc.HERE in got, "windows: the default folders include Downloads\\llama-b*-bin-win-* and the kit")
    check(os.path.join(mc.HERE, "llama") in got and os.path.join(os.path.dirname(mc.HERE), "llama") not in got, "windows: the kit's own llama\\ folder (<kit>\\llama, not the kit's parent) is searched (one-download kit, v0.3.3)")
    os.makedirs(os.path.join(win, "llama-vk")); check(os.path.join(win, "llama-vk") in mc.llama_search_dirs(), "windows: every %USERPROFILE%\\llama* folder")
    mc.WINDOWS = False; check(mc.win_registry_env("LLAMA_SERVER") == [], "off Windows: the registry is not read")
finally:
    mc.shutil.which, mc.llama_search_dirs, mc.ls_build, mc.ls_api, mc.shipped_apis, mc.WINDOWS = saved_fns[:6]
    if saved_fns[6] is None: sys.modules.pop("winreg", None)
    else: sys.modules["winreg"] = saved_fns[6]
    os.environ.pop("USERPROFILE", None)
    for k, v in saved_env.items():
        if v is not None: os.environ[k] = v
    mc.default_llama_server(refresh=True)

# linked model folders are scanned (scout 13 R13-3), a link loop does not hang the scan
if hasattr(os, "symlink") and not mc.WINDOWS:
    lk = os.path.join(TMP, "linkscan"); real_d = os.path.join(TMP, "linkscan_real", "sub"); os.makedirs(lk); os.makedirs(real_d)
    open(os.path.join(real_d, "Linked-Model-Q4_K_M.gguf"), "wb").write(b"GGUF" + b"\0" * 64)
    os.symlink(os.path.join(TMP, "linkscan_real"), os.path.join(lk, "drive2"))
    os.symlink(lk, os.path.join(lk, "loop"))
    found = [m["name"] for m in ui.scan_folder(lk, depth=6)]
    check(found.count("Linked-Model-Q4_K_M") == 1, f"scan: a model inside a linked folder is found once, a link loop is walked once ({found})")

# update --check (scout 13 R13-4): advice lines from release tags, no network in the test
adv = mc.update_advice("0.3.2", "v0.3.3", 11669, "b12010")
check("0.3.3 is out" in adv[0] and "build 11669" in adv[1] and "341 builds newer" in adv[1], "update advice: a newer njae and how far llama-server is behind")
check("newest release" in mc.update_advice("0.3.2", "v0.3.2", None, None)[0] and len(mc.update_advice("0.3.2", "v0.3.2", None, None)) == 1, "update advice: up to date, no llama-server")
check("offline" in mc.update_advice("0.3.2", None, None, None)[0] and mc.version_tuple("v0.3.10") > mc.version_tuple("0.3.9"), "update advice: offline; versions compare as numbers")

# connect opencode: a 30-min headerTimeout for windows of 64k+ (OpenCode's 5-min default cut a 289 s first turn short; scout 14)
check(mc.opencode_header_timeout(65536) == 1800000 and mc.opencode_header_timeout(32768) is None, "opencode headerTimeout: 30 min at 64k+, default below")
check('"headerTimeout": 1800000' in mc.agent_snippets(8080, "m", 131072, None, only="opencode") and "headerTimeout" not in mc.agent_snippets(8080, "m", 8192, None, only="opencode"),
      "opencode snippet carries the timeout only for long windows")

# Windows commit (XA-3): the prompt cache shrinks so llama-server's GPU allocations + prompt cache + 2 GiB fit in the free commit; too tight -> warn
GiB = 2**30
check(mc.commit_plan(40 * GiB, 15.5, 2048) == (2048, False), "commit plan: plenty of commit keeps the 2 GiB prompt cache")
check(mc.commit_plan((15.5 + 2) * GiB + 1000 * 2**20, 15.5, 2048) == (1000, False), "commit plan: tight commit shrinks the prompt cache to what fits (1000 MiB)")
check(mc.commit_plan(15 * GiB, 15.5, 2048) == (0, True), "commit plan: not even the GPU allocations fit: prompt cache off and a warning")
check(mc.commit_plan(10 * GiB, None, 2048) == (2048, False), "commit plan: no GPU figure: only the margin counts")
# LAUNCHER-1473: a cache that cannot hold even a small (4k-token) conversation is 0; a cache that holds small ones but not long ones is kept and says its reach
check(mc.commit_plan((15.5 + 2) * GiB + 100 * 2**20, 15.5, 2048, min_state_mib=150) == (0, False), "commit plan: room for 100 MiB, a 4k conversation needs 150: cache off (LAUNCHER-1473)")
check(mc.commit_plan((15.5 + 2) * GiB + 1000 * 2**20, 15.5, 2048, min_state_mib=150) == (1000, False), "commit plan: room for 1000 MiB, a 4k conversation needs 150: 1000 kept")
check(mc.commit_plan(40 * GiB, 15.5, 2048, min_state_mib=None) == (2048, False), "commit plan: state unknown: no floor")
check(mc.cache_floor_mib(100, 150) == 0 and mc.cache_floor_mib(2048, 150) == 2048 and mc.cache_floor_mib(0, 150) == 0 and mc.cache_floor_mib(100, None) == 100,
      "cache floor: below a small conversation is 0; 2048 kept; 0 stays 0; unknown state keeps the size")
parts = (62.8, (389.4 - 62.8) / 31477)     # Qwen3.6-35B-A3B q8_0 (gguf_plan.kv_bytes, n_seq=1): recurrent state + MiB per token
check(abs(mc.conv_state_mib_ckpt(parts, 31477, 0) - 389.4) < 0.1, "conversation state: fixed + per token (no checkpoints)")
check(abs(mc.conv_state_mib_ckpt(parts, 31477, 2) - 515.8) < 2, "one 31k prompt with its 2 checkpoints: ~516 MiB, as the server measured (raw_pass1/C512 'prompt state size 515.765 MiB')")
rl = mc.cache_reach_line("2048", parts, 208896)
check(rl is not None and "about 173k tokens for one long chat prompt" in rl and "about 100k tokens for a long chat" in rl and "estimates" in rl and "up to 32" in rl
      and "longer ones are not kept" in rl, f"reach line at 208k with 2048 MiB: one prompt ~173k, a long chat ~100k (32 checkpoints) ({rl})")
rl8 = mc.cache_reach_line("2048", parts, 208896, ["--ctx-checkpoints", "8"])
check(rl8 is not None and "about 142k tokens for a long chat" in rl8 and "up to 8" in rl8, f"reach line with --ctx-checkpoints 8 (agent mode): a long chat ~142k ({rl8})")
rl131 = mc.cache_reach_line("2048", parts, 131072)
check(rl131 is not None and "the whole context for one long chat prompt" in rl131 and "about 100k tokens for a long chat" in rl131, f"reach line at 128k: one prompt fits, a long chat does not ({rl131})")
check(mc.cache_reach_line("2048", parts, 52224) is None and mc.cache_reach_line("0", parts, 208896) is None and mc.cache_reach_line("2048", None, 208896) is None,
      "no reach line when the cache holds the whole context, when it is off, or when the state size is unknown")
rlz = mc.cache_reach_line("2048", parts, 208896, ["--ctx-checkpoints", "0"])
check(rlz is not None and "checkpoints" not in rlz and "about 191k tokens" in rlz, f"--ctx-checkpoints 0: no checkpoint clause, one figure ({rlz})")
rls = mc.cache_reach_line("100", parts, 208896)
check(rls is not None and "cannot hold a conversation" in rls and "0k" not in rls, f"a cache below a short conversation says so, not 'about 0k' ({rls})")
rl0 = mc.cache_reach_line("2048", (0, 0.02), 208896)
check(rl0 is not None and "checkpoints" not in rl0, f"no recurrent state: no checkpoint clause ({rl0})")
# LAUNCHER-1473: the two "0 MiB" lines of prompt_cache_stage (DeepSeek 15612e7a: no test): the rule's 2048 below a 4k conversation, and the Windows commit trim
class _PcMachine:
    run, windows = None, False
    def __init__(self, cfree=None): self.cfree = cfree
    def mem_for_server(self, ram): return 32e9
    def win_commit(self): return (64e9, self.cfree)
    def win_memory(self): return (64e9, 8e9)
_pc_said, _pc_say, _pc_help, _pc_pcm = [], mc.say, mc.ls_help, os.environ.pop("MOE_CACHE_PROMPT_CACHE_MIB", None)
mc.say = lambda m, err=False: _pc_said.append(m)
mc.ls_help = lambda ls, run=None: "--cache-ram N"
try:
    _pa = type("A", (), {"ram": None, "agent": False, "vram": 15.5, "no_commit_check": False})()
    _ex = []
    big = (600.0, 0.5)              # min state = 600 + 0.5 x 4096 + 3 x 600 = 4448 MiB > the rule's 2048
    got = mc.prompt_cache_stage(_pa, _ex, [], "ls", _PcMachine(), False, True, state_parts=big, ctx=131072)
    line = next((m for m in _pc_said if "0 MiB instead of 2048" in m), "")
    check(got == "0" and _ex[-2:] == ["--cache-ram", "0"] and "4k-token conversation with its 3 checkpoints already needs about 4448 MiB" in line
          and not any("our-PC rule" in m for m in _pc_said), f"prompt cache floor: 2048 below a 4k conversation (4448 MiB) -> 0 MiB, one line naming the checkpoints ({line})")
    _pc_said.clear(); _ex = []
    small = (100.0, 0.2)            # min state = 100 + 0.2 x 4096 + 300 = 1219 MiB: 2048 is kept by the rule, the commit trim leaves 500
    got = mc.prompt_cache_stage(_pa, _ex, [], "ls", _PcMachine((15.5 + 2) * GiB + 500 * 2**20), True, True, state_parts=small, ctx=131072)
    line = next((m for m in _pc_said if "2048 -> 0 MiB" in m), "")
    check(got == "0" and _ex[-2:] == ["--cache-ram", "0"] and "room for 500 MiB" in line and "with its 3 checkpoints" in line and "about 1219 MiB" in line,
          f"Windows commit trim: room for 500 MiB under a 4k conversation (1219 MiB) -> 0 MiB, one line ({line})")
    _pc_said.clear(); _ex = []
    got = mc.prompt_cache_stage(_pa, _ex, [], "ls", _PcMachine((15.5 + 2) * GiB + 1500 * 2**20), True, True, state_parts=small, ctx=131072)
    check(got == "1500" and any("2048 -> 1500 MiB" in m for m in _pc_said) and not any("-> 0 MiB" in m for m in _pc_said),
          "Windows commit trim: room for 1500 MiB holds a 4k conversation: 1500 kept, the plain trim line")
    # PREFILL-093: MOE_CACHE_PROMPT_CACHE_MIB=fit sizes the cache to one full-context conversation (opt-in; the rule above is unchanged without it)
    _pc_said.clear(); _ex = []
    os.environ["MOE_CACHE_PROMPT_CACHE_MIB"] = "fit"
    mid = (100.0, 0.05)             # 128k: 100 + 0.05 x 131072 + (3 + 16) x 100 = 8554 MiB (checkpoints capped at the default 32: 3 + 131072 // 8192 = 19)
    got = mc.prompt_cache_stage(_pa, _ex, [], "ls", _PcMachine(), False, True, state_parts=mid, ctx=131072)
    _pc_said_fit = list(_pc_said)
    check(got == "7629" and _ex[-2:] == ["--cache-ram", "7629"], f"cache fit: a 128k conversation (checkpoints included) sets --cache-ram to the estimate capped at a quarter of 32 GB ({got})")
    check(any("NJAE_PROMPT_CACHE_MIB=fit" in m for m in _pc_said), "cache fit: one start line names the setting")
    _pc_said.clear(); _ex = []
    got = mc.prompt_cache_stage(_pa, _ex, [], "ls", _PcMachine(), False, True, state_parts=None, ctx=131072)
    check(got == "2048" and any("state size is unknown" in m for m in _pc_said), "cache fit: no state size known -> the usual 2048 and a line saying so")
    check(mc.prompt_cache_fit_mib((100.0, 0.05), 131072, [], None) == 8554,
          "cache fit: no memory cap -> the full estimate")
    check(mc.prompt_cache_fit_mib((100.0, 0.05), 131072, ["--ctx-checkpoints", "8"], None) < mc.prompt_cache_fit_mib((100.0, 0.05), 131072, [], None),
          "cache fit: --ctx-checkpoints 8 holds fewer checkpoints than the default 32, so the cache is smaller")
    # Codex 65e992aa: the clipped case says the estimate, the allocation and the limit, and does not promise the full context back
    clip = next((m for m in _pc_said_fit if "NJAE_PROMPT_CACHE_MIB=fit" in m), "")
    check("7629 MiB, less than the 8554 MiB it needs" in clip and "limited by a quarter of the memory" in clip and "without being read again" not in clip.split("needs")[0]
          and "comes back" not in clip, f"cache fit clipped: need 8554, allocation 7629 and the limit are said, no full-context promise ({clip})")
    check("19 checkpoints (3 per chat prompt plus one per 8192 tokens, at most 32)" in clip, f"cache fit: the line explains the checkpoint count it gives (critic 7d636f2a low 1: 3 + 131072 / 8192 = 19) ({clip})")
    check(any(m.startswith("njae: prompt cache 7629 MiB holds a conversation of") for m in _pc_said_fit), "cache fit clipped: the reach line says about how long a conversation the cache holds")
    # a lower --checkpoint-min-step keeps more checkpoints of a multi-turn chat: the fit budget counts them (Codex 65e992aa)
    lo = mc.prompt_cache_fit_info((100.0, 0.05), 131072, ["--checkpoint-min-step", "2048"], None)
    df = mc.prompt_cache_fit_info((100.0, 0.05), 131072, [], None)
    check(lo["ckpt"] == 32 and df["ckpt"] == 19 and lo["need"] == 100 + int(0.05 * 131072) + 32 * 100 + 1 and lo["need"] > df["need"] and lo["step"] == 2048,
          f"cache fit: --checkpoint-min-step 2048 counts 32 checkpoints (cap) against 19 at the default 8192 ({lo['need']} vs {df['need']} MiB)")
    check(mc.cache_reach_tokens(8554, (100.0, 0.05), 32, chat=True, step=2048) < mc.cache_reach_tokens(8554, (100.0, 0.05), 32, chat=True),
          "reach: a chat with a lower checkpoint interval fits fewer tokens in the same cache")
    os.environ.pop("MOE_CACHE_PROMPT_CACHE_MIB", None)
finally:
    mc.say, mc.ls_help = _pc_say, _pc_help
    if _pc_pcm is not None:
        os.environ["MOE_CACHE_PROMPT_CACHE_MIB"] = _pc_pcm
check(mc.win_commit() == (None, None) or mc.WINDOWS, "win_commit: (None, None) off Windows")

# ggml versions newer than the table keep API 3 (task Q: llama.cpp b11966 = ggml 0.28 got no plugin and `check` said the DLL was missing)
check([mc.ggml_api_of(0, n) for n in (24, 25, 26, 27, 28, 31)] == ["2", "2", "3", "3", "3", "3"] and mc.ggml_api_of(0, 20) is None and mc.ggml_api_of(1, 0) == "4" and mc.ggml_api_of(1, 3) == "4" and mc.ggml_api_of(1, 4) is None and mc.ggml_api_of(2, 0) is None,
      "ggml version -> backend API: 0.24-0.25 -> 2, 0.26 and newer 0.x -> 3, 1.0-1.3 -> our API 4 tag (PATCH-1336, b13565 = ggml 1.3.0), newer 1.x unknown")
d28 = os.path.join(TMP, "ggml028"); os.makedirs(d28); open(os.path.join(d28, "ggml-base.dll"), "wb").write(b"MZ\x00junk\x000.8.0\x00more\x000.28.0\x00tail")
saved_win = mc.WINDOWS; mc.WINDOWS = True
try:
    check(mc.ls_api(os.path.join(d28, "llama-server.exe")) == "3", "windows: a ggml-base.dll that says 0.28.0 (b11966) is API 3; llama.cpp's own 0.8.0 is skipped")
finally:
    mc.WINDOWS = saved_win
# a stray version string in front of ggml's own (audit row 12): the one followed by the commit string wins; without a pair the highest known one
check(mc.ggml_api_in_dll(b"MZ\x000.30.1\x00junk\x000.25.1\x00abc1234def\x00tail") == "2", "windows: stray 0.30.1 before ggml 0.25.1 + its commit string -> API 2")
check(mc.ggml_api_in_dll(b"MZ\x000.8.0\x000.28.0\x00unknown\x00") == "3", "windows: adjacent version strings are all seen (0.8.0 skipped, 0.28.0 + unknown -> API 3)")
check(mc.ggml_api_in_dll(b"\x000.25.1\x00x\x000.27.0\x00") == "3" and mc.ggml_api_in_dll(b"\x001.4.0\x00") is None, "windows: no commit pair -> the highest known version; none -> None")

# switching models while a server runs: the top bar offers "Switch to <name>" when the selection differs; the list marks the running one; confirm when busy
page = open(ui.PAGE, encoding="utf-8").read()
check('id="switch"' in page and "Running: " in page and 'badge stock">running' in page and "switchModel" in page, "the page has the Switch button, the 'Running:' label and the running mark in the list")
if node:
    fn = "".join(re.search(pat, page, re.S).group(0) for pat in (r"function runningState\(st\).*?\n", r"function switchInfo\(st, sel, models\) \{.*?\n\}\n", r"function switchNeedsConfirm.*?\n"))
    harness = ("const shortName = n => n.replace(/\\.gguf$/, '');\n" + fn + "const M = [{path:'/m/a.gguf',name:'granite-a'},{path:'/m/b.gguf',name:'qwen-b'}];\n"
               "console.log(JSON.stringify([switchInfo({state:'idle',model:null},'/m/b.gguf',M), switchInfo({state:'ready',model:'/m/a.gguf'},'/m/a.gguf',M),\n"
               "  switchInfo({state:'ready',model:'/m/a.gguf'},'/m/b.gguf',M), switchInfo({state:'starting',model:'/m/a.gguf'},'/m/b.gguf',M), switchInfo({state:'stopping',model:'/m/a.gguf'},'/m/b.gguf',M),\n"
               "  switchInfo({state:'ready',model:'/m/a.gguf'},'/m/zzz.gguf',M), switchNeedsConfirm([{processing:true}], false), switchNeedsConfirm([{processing:false}], false), switchNeedsConfirm([], true), switchNeedsConfirm(undefined, false)]));\n")
    hf = os.path.join(TMP, "switch.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    check(r_ is not None and [x["show"] for x in r_[:6]] == [False, False, True, True, False, False] and r_[2]["label"] == "Switch to qwen-b",
          f"Switch to <name> only when a server is up and another model is selected ({r_ and [x['show'] for x in r_[:6]]})")
    check(r_ is not None and r_[6:] == [True, False, True, False], "confirm only when a request is running (agent slot processing or the chat)")

# GUI-023: the chat's own hit counter, added up over its answers
if node:
    fn = "".join(re.search(pat, page, re.S).group(0) for pat in (r"function chatHits\(messages\) \{.*?\n\}\n", r"function chatHitsText\(messages\) \{.*?\n\}\n"))
    harness = fn + ("const A = (h, m) => ({role: 'assistant', content: 'x', meta: {hits: h, misses: m}});\n"
                    "console.log(JSON.stringify([chatHits([]), chatHits(undefined), chatHits([{role:'user',content:'q'}, A(90,10), {role:'user',content:'q'}, A(70,30)]), chatHits([A(0,0), {role:'assistant',content:'x'}, A(NaN,1)]),\n"
                    "  chatHitsText([A(90,10)]), chatHitsText([A(90,10), A(70,30)]), chatHitsText([]), chatHitsText([A(0,0)])]));\n")
    hf = os.path.join(TMP, "hits.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    check(r_ is not None and r_[0]["n"] == 0 and r_[0]["rate"] is None and r_[1]["n"] == 0, "chat hits: no answers, no numbers")
    check(r_ is not None and r_[2] == {"hits": 160, "misses": 40, "n": 2, "rate": 0.8}, f"chat hits: two answers add up to 160 hits, 40 misses, 80 % ({r_ and r_[2]})")
    check(r_ is not None and r_[3]["n"] == 0, "chat hits: answers without numbers (0/0, missing, NaN) are skipped")
    check(r_ is not None and r_[4:] == [" \u00b7 expert hits 90.0 % over 1 answer", " \u00b7 expert hits 80.0 % over 2 answers", "", ""], f"chat hits: the line under the title ({r_ and r_[4:]})")
check('id="chatinfo"' in page and "chatHitsText(c.messages)" in page, "the chat title line shows the counter")

# hostile counters in an answer's meta (a foreign server's SSE) must not become markup or break the page
if node:
    fn = re.search(r"const esc = [^\n]*\n", page).group(0) + re.search(r"function chips\(m, i, live\) \{.*?\n\}\n", page, re.S).group(0)
    harness = ("const C = {chat: {messages: [1, 2]}}, S = {};\n" + fn +
               "const X = '\"><img src=x onerror=alert(1)>';\n"
               "const m = {role: 'assistant', content: 'x', meta: {live_tps: X, predicted_per_second: X, prompt_per_second: X, prompt_n: X, cache_n: X, draft_n: X, draft_n_accepted: X, hit_rate: X, hits: X, misses: X, predicted_n: X, predicted_ms: X, stopped: true}};\n"
               "const bools = {role: 'assistant', content: 'x', meta: {live_tps: true, predicted_per_second: true, prompt_per_second: true, prompt_n: true, cache_n: true, draft_n: true, draft_n_accepted: true, hit_rate: true, hits: true, misses: true, predicted_n: true, predicted_ms: true, stopped: 'yes'}};\n"
               "const ok = {role: 'assistant', content: 'x', meta: {predicted_per_second: 12.34, prompt_per_second: 800, prompt_n: 50, cache_n: 7, hit_rate: 0.9, hits: 9, misses: 1, predicted_n: 20, predicted_ms: 1500}};\n"
               "console.log(JSON.stringify([chips(m, 1, false), chips(m, 1, true), chips(ok, 1, false), chips(bools, 1, false), chips(bools, 1, true)]));\n")
    hf = os.path.join(TMP, "chips.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    check(r_ is not None and not any("<img" in h or "onerror" in h for h in r_[:2]), f"chips: hostile counters from a foreign server never become markup ({r_ and r_[0][:200]})")
    check(r_ is not None and len(r_) == 5 and all(h.startswith('<div class="chips">') for h in r_[3:]), "chips: boolean counters (true) render, they do not break the answer")
    check(r_ is not None and "12.3 tok/s" in r_[2] and "prefill 800 tok/s" in r_[2] and "hit 90.0 %" in r_[2] and "20 tokens" in r_[2], f"chips: honest numbers still show ({r_ and r_[2][:300]})")

# every foreign string that reaches the page as markup goes through esc(): the live-slot ids of /api/plan and the image sources
check("${esc(x.id)}: ${Number.isFinite(Number(x.tokens))" in page and 'src="${esc(u)}"' in page and 'src="${esc(f.image)}"' in page and 'src="${u}"' not in page and 'src="${f.image}"' not in page,
      "page: live-slot ids and image sources are escaped")

# the model list's menu: right-click, Shift+F10 / the menu key, the three-dots button; the items follow the server state
check(all(x in page for x in ('id="rowmenu"', 'class="rowbtn"', '"contextmenu"', 'e.key == "ContextMenu"', 'e.shiftKey', 'tabindex="0"', "Show in folder", "Copy path", "Plan / Why")),
      "the list rows have the context menu, the keyboard keys, the three-dots button and focusable rows")
if node:
    fn = re.search(r"function rowMenuItems\(st, path\) \{.*?\n\}\n", page, re.S).group(0)
    harness = fn + ("const ids = (st, p) => rowMenuItems(st, p).map(x => x.id).join(',');\n"
                    "console.log(JSON.stringify([ids({state:'idle'}, 'a'), ids({state:'ready', model:'a'}, 'a'), ids({state:'ready', model:'a'}, 'b'), ids({state:'starting', model:'a'}, 'b'), ids({state:'stopping', model:'a'}, 'b'), ids(null, 'a'), rowMenuItems({state:'idle'}, 'a').map(x => x.label)]));\n")
    hf = os.path.join(TMP, "rowmenu.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    tail = "plan,where,copy"
    check(r_ is not None and r_[:6] == ["start," + tail, "stop," + tail, "switch," + tail, "switch," + tail, tail, "start," + tail],
          f"row menu: Start when nothing runs, Stop on the running model, Switch to this model on the others, nothing to start while stopping ({r_ and r_[:6]})")
    check(r_ is not None and r_[6] == ["Start", "Plan / Why", "Show in folder", "Copy path"], "row menu: the labels")

# SERVER-011 on the page's own code (node): the token comes from the <meta>, is dropped from the DOM and the address, and api() sends it as a header
if node:
    fn = re.search(r"const TOKEN = .*?async function api\(path, body\) \{.*?\n\}\n", page, re.S).group(0)
    harness = ("let removed = false, replaced = null, calls = [];\n"
               "const document = { querySelector: s => s == 'meta[name=\"moe-token\"]' ? { content: 'tok-xyz', remove() { removed = true; } } : null };\n"
               "const location = { search: '?t=tok-xyz', pathname: '/', hash: '' }, history = { replaceState: (a, b, u) => { replaced = u; } };\n"
               "const localStorage = { setItem() { throw new Error('storage used'); }, getItem() { throw new Error('storage used'); } };\n"
               "const fetch = async (p, o) => { calls.push([p, o]); return { ok: true, json: async () => ({}) }; };\n" + fn +
               "(async () => { await api('/api/status'); await api('/api/stop', {}); console.log(JSON.stringify([TOKEN, removed, replaced, calls.map(c => [c[1].headers['X-MoeCache-Token'], c[1].method || 'GET', c[1].headers['Content-Type'] || null])])); })();\n")
    hf = os.path.join(TMP, "token.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    check(r_ == ["tok-xyz", True, "/", [["tok-xyz", "GET", None], ["tok-xyz", "POST", "application/json"]]], f"SERVER-011: the page keeps the token in memory, clears the address and sends the header on GET and POST ({r_})")

# GUI-839 / TEST-840 (2026-11-12): small control-page fixes run on the page's own code under node, and hostile payloads for the chat message and the server list
if node:
    def fnsrc(pat): return re.search(pat, page, re.S).group(0)
    fn = "".join(fnsrc(p_) for p_ in (r"const esc = [^\n]*\n", r"async function copyText\(t\) \{[^\n]*\n", r"const authHeaders = [^\n]*\n", r"async function api\(path, body\) \{.*?\n\}\n"))
    harness = ("const TOKEN = 't';\n" + fn + """
const resp = (ok, status, json) => ({ ok, status, json: async () => { if (json === undefined) throw new SyntaxError("Unexpected token <"); return json; } });
const run = async (r) => { global.fetch = async () => r; try { return "ok:" + JSON.stringify(await api("/x")); } catch (e) { return "err:" + e.message; } };
(async () => {
  const out = {};
  out.html502 = await run(resp(false, 502));                   // a proxy's HTML error page
  out.html200 = await run(resp(true, 200));
  out.json = await run(resp(true, 200, { a: 1 }));
  out.jsonErr = await run(resp(false, 400, { error: "bad" }));
  Object.defineProperty(globalThis, "navigator", { value: undefined, configurable: true, writable: true }); out.noClip = await copyText("x");
  Object.defineProperty(globalThis, "navigator", { value: { clipboard: { writeText: async () => { throw new Error("denied"); } } }, configurable: true, writable: true }); out.denied = await copyText("x");
  let got = null; Object.defineProperty(globalThis, "navigator", { value: { clipboard: { writeText: async t => { got = t; } } }, configurable: true, writable: true }); out.fine = [await copyText("hello"), got];
  console.log(JSON.stringify(out));
})();
""")
    hf = os.path.join(TMP, "gui839.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    check(r_ is not None and r_["html502"] == "err:502" and r_["html200"].startswith("err:the answer was not JSON") and r_["json"] == 'ok:{"a":1}' and r_["jsonErr"] == "err:bad",
          f"GUI-839: api() reads the status before the body: a proxy's HTML error page says 502, not a JSON parse error ({r_ and (r_['html502'], r_['html200'])})")
    check(r_ is not None and r_["noClip"] is False and r_["denied"] is False and r_["fine"] == [True, "hello"],
          f"GUI-839: copyText is false without navigator.clipboard (LAN http) and when the browser refuses, true only when the text was copied ({r_ and (r_['noClip'], r_['denied'], r_['fine'])})")
    check("history.replaceState(null, \"\", location.pathname + location.hash)" in page, "GUI-839: stripping the token from the address keeps the #hash")
    pf = "let pollBusy = false;\n" + fnsrc(r"async function poll\(\) \{.*?\n\}\n")
    ph = pf + ("let calls = 0, release; async function pollOnce() { calls++; await new Promise(r => { release = r; }); }\n"
               "(async () => { const a = poll(), b = poll(), c = poll(); const during = calls; release(); await a; await b; await c; poll(); console.log(JSON.stringify([during, calls])); })();\n")
    hf = os.path.join(TMP, "poll.js"); open(hf, "w", encoding="utf-8").write(ph)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    check(r_ == [1, 2], f"GUI-839: three poll() calls while one runs start one poll; the next one after it ends starts again ({r_})")
    check(re.search(r"box\.hidden = false; readyKey = S\.sel;", page) is not None and "readyKey == S.sel) return; readyKey" not in page, "GUI-839: the ready-check key is remembered only after the answer arrived")
    check("Number(f.tokens).toLocaleString()" in page, "GUI-839: a saved slot's token count goes through Number()")
    # TEST-840: hostile chat message and server list
    X = '"><img src=x onerror=alert(1)>'
    fn = "".join(fnsrc(p_) for p_ in (r"const esc = [^\n]*\n", r"function splitThink\(m\) \{.*?\n\}\n", r"function md\(src\) \{.*?\n\}\n", r"function inline\(t\) \{.*?\n\}\n", r"function block\(.*?\n\}\n",
                                                                 r"function chips\(m, i, live\) \{.*?\n\}\n", r"function msgHTML\(m, i, live\) \{.*?\n\}\n", r"function paintServers\(\) \{.*?\n\}\n"))
    harness = ("const els = {}; const $ = id => els[id] || (els[id] = { hidden: false, innerHTML: '', checked: true, value: '' });\n"
               "const nextPort = () => 8090, pairPanel = () => '', shortName = s => s, C = { chat: { messages: [1, 2] } }; const S = { servers: null, status: { state: 'ready' }, sel: 'm', models: [1, 2], chatPort: null };\n" + fn +
               "const X = " + json.dumps(X) + ";\n"
               "const msg = { role: 'assistant', content: X + '<script>alert(2)</script>', error: X, meta: { predicted_per_second: X }, think: X, shown: X, images: [X] };\n"
               "const user = { role: 'user', content: X, shown: X, images: [X] };\n"
               "S.servers = { managed: [{ port: X, model: X, state: X, mode: X, main: false, live_tps: 1.5 }], other: [{ port: X, model: X, health: 'ready', ctx: 8192, slots: 2, busy: 1, key: false }], max: 3, groupError: X };\n"
               "const bad = { managed: [{ port: 80, model: 1, state: 'ready', live_tps: 'x' }], other: [{ port: 81, model: 2, health: 'ready', ctx: 'x', slots: 1 }], max: 3 };\n"
               "let ps; try { paintServers(); ps = els.servers.innerHTML; S.servers = bad; paintServers(); ps += '|' + els.servers.innerHTML; } catch (e) { ps = 'THROW ' + e.message; }\n"
               "console.log(JSON.stringify({ ai: msgHTML(msg, 1, false), live: msgHTML(msg, 1, true), user: msgHTML(user, 0, false), ps }));\n")
    hf = os.path.join(TMP, "hostile2.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-500:])
    bad_markup = lambda h: "<img src=x" in h or "<script" in h or 'onerror=alert' in h.replace("&quot;", '"').replace("onerror=alert(1)&gt;", "")
    check(r_ is not None and not any(("<img src=x" in r_[k] or "<script>" in r_[k]) for k in ("ai", "live", "user")), f"TEST-840: a hostile chat message (text, error, shown text, image address) never becomes markup ({r_ and r_['ai'][:160]})")
    check(r_ is not None and not r_["ps"].startswith("THROW") and "<img src=x" not in r_["ps"] and 'data-chat="\"' not in r_["ps"],
          f"TEST-840: a hostile server list (port, model, state, mode, group error) never becomes markup, and odd counters (a string tok/s or ctx) do not throw ({r_ and r_['ps'][:200]})")

print("ui test:", "PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
