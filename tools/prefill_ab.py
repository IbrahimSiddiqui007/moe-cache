#!/usr/bin/env python3
"""PREFILL-1640: prompt reading and time to first token, plain llama.cpp (the launcher's --stock plan) against our default, drafting off in both arms.

  tools/prefill_ab.py MODEL --llama-server PATH --out DIR [--ctx 8192] [--prompts 130,2000] [--order ABBA] [--repeat 2] [--env-ours K=V] [--ours-extra FLAGS]
  order letters: A stock (--stock), B our default, C our default + --env-ours / --ours-extra (the idea), D the same with --env-ours2 / --ours-extra2

Each arm is one server start through `moe_cache.py server` (stock: --stock; ours: the default) with --no-mtp --no-ngram. Before each start the model's
pages are dropped from the file cache (posix_fadvise, the same as bench-report's cold start), unless --warm. Each prompt is sent --repeat times
(cache_prompt false, n_predict 8, greedy): repeat 1 is the first touch, later repeats show the steady speed. Per request the record keeps prompt_n,
prompt_ms (= the server's time to the first token), prompt tok/s, and the answer text; one --decode answer per repeat gives decode tok/s;
peak VRAM (whole card, nvidia-smi) and peak RSS of the server's processes are sampled each second; the server log is saved beside it. One JSON per run.

Windows (the PC, AMD): cold cache only with --flush-from FOLDERS (the repo's tools/win_flush_cache.ps1 reads other big files, as bench-report does);
without it every arm is labelled warm_file_cache true. VRAM: --vram-sampler PATH (chainkit's gpu_mem_sampler.ps1) runs once per arm into NN-arm.vram.csv
and is stopped by its PID; the record takes the peaks of adapter dedicated, llama-server dedicated and shared memory; without it VRAM is "not recorded".
RSS: psutil over the launcher's process tree when psutil is installed, else "not recorded". The server tree is stopped by its PID (CTRL_BREAK, then taskkill /T).
"""
import argparse, json, os, subprocess, sys, threading, time, random

WINDOWS = os.name == "nt"

HERE = os.path.dirname(os.path.abspath(__file__))
# --repo DIR (read before argparse: the launcher module is imported from it): the moe-cache checkout under test; default = this one
_REPO = next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--repo"), os.path.dirname(HERE))
BIN = os.path.join(os.path.abspath(_REPO), "bin")
sys.path.insert(0, BIN)
import moe_cache as mc            # noqa: E402

WORDS = ("river stone market winter engine garden letter window silver forest planet doctor bridge copper island violin harbor candle mountain "
         "meadow lantern pocket thunder orchard canvas marble feather compass ladder saddle quarry ribbon tunnel velvet walnut").split()


def prompt_text(n_tokens, seed):
    """Plain sentences of random common words, about n_tokens tokens (about 1.3 tokens per word here); each seed gives a different text."""
    r = random.Random(seed)
    words, out = int(n_tokens / 1.3), []
    while len(out) < words:
        s = [r.choice(WORDS) for _ in range(r.randint(6, 14))]
        out.extend(s[:-1] + [s[-1] + "."])
    return "Read the notes below and then say in one sentence what they are about.\n\n" + " ".join(out[:words]) + "\n\nAnswer:"


def flush(model, other=()):
    """True when the model left the file cache (cold start), False when this machine has no way here (the arm is then labelled warm)."""
    if WINDOWS:
        if not other:
            return False
        sys.path.insert(0, BIN)
        import moe_cache_ui as ui
        ok, why = ui.flush_model_cache(model, list(other))
        print(f"  flush: {why}", flush=True)
        return bool(ok)
    for p in mc.model_parts(model):
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return True


class Peaks:
    """Peak VRAM in use (nvidia-smi, whole card, MiB) and peak RSS of the launcher and all its descendants (MiB), sampled every second."""
    def __init__(self, pgid):
        self.pgid, self.vram, self.rss, self.stop = pgid, 0, 0, False
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        if WINDOWS:
            return self.loop_win()
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                self.vram = max(self.vram, max(int(x) for x in out.split()) if out.split() else 0)
            except Exception:
                pass
            # the whole process tree under the launcher (llama-server may start in a session of its own, so not by process group)
            par, rss = {}, {}
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    with open(f"/proc/{d}/status") as f:
                        st = {l.split(":")[0]: l.split()[1] if len(l.split()) > 1 else "" for l in f}
                    par[int(d)], rss[int(d)] = int(st.get("PPid", 0)), int(st.get("VmRSS", 0) or 0)
                except Exception:
                    pass
            tree, grew = {self.pgid}, True
            while grew:
                grew = False
                for c, pp in par.items():
                    if pp in tree and c not in tree:
                        tree.add(c); grew = True
            self.rss = max(self.rss, sum(rss.get(x, 0) for x in tree) // 1024)
            time.sleep(1)

    def loop_win(self):
        """RSS of the launcher's tree with psutil (None = not recorded); VRAM comes from the per-arm sampler CSV (win_vram_peaks)."""
        self.vram = None
        try:
            import psutil
        except ImportError:
            self.rss = None
            return
        while not self.stop:
            try:
                root = psutil.Process(self.pgid)
                procs = [root] + root.children(recursive=True)
                self.rss = max(self.rss or 0, sum(p_.memory_info().rss for p_ in procs if p_.is_running()) // 1048576)
            except Exception:
                pass
            time.sleep(1)


def win_vram_peaks(csv_path):
    """Peaks (GiB) from a gpu_mem_sampler.ps1 CSV: adapter dedicated, llama-server dedicated, llama-server shared. {} when the file is missing."""
    out = {}
    try:
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            head = f.readline().strip().split(",")
            for line in f:
                row = dict(zip(head, line.strip().split(",")))
                for k in ("adapter_dedicated_gb", "llama_dedicated_gb", "llama_shared_gb", "used_ram_gb"):
                    try:
                        out[k] = max(out.get(k, 0.0), float(row.get(k) or "nan"))
                    except ValueError:
                        pass
    except OSError:
        pass
    return {k: v for k, v in out.items() if v == v}


def stop_tree(p):
    """Stop the launcher and everything it started, by PID."""
    if not WINDOWS:
        try:
            os.killpg(p.pid, 15)
            p.wait(timeout=60)
        except Exception:
            try:
                os.killpg(p.pid, 9)
            except Exception:
                pass
        return
    import signal
    try:
        p.send_signal(signal.CTRL_BREAK_EVENT)        # the launcher stops its llama-server itself
        p.wait(timeout=60)
    except Exception:
        pass
    if p.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)


def run_arm(a, arm, idx):
    cmd = [sys.executable, os.path.join(BIN, "moe_cache.py"), "server", a.model, "--llama-server", a.llama_server, "--port", str(a.port), "--ctx", str(a.ctx),
           "--no-warm", "--no-mtp", "--no-ngram"] + (["--stock"] if arm == "stock" else a.ours_extra.split() if arm == "idea" else a.ours_extra2.split() if arm == "idea2" else [])
    if a.server_extra:
        cmd += ["--"] + a.server_extra.split()
    env = dict(os.environ, MOE_CACHE_NO_AUTOTUNE="1")
    for kv in (a.env_ours.split() if arm == "idea" else a.env_ours2.split() if arm == "idea2" else []):
        k, v = kv.split("=", 1)
        env[k] = v
    cold = False if a.warm else flush(a.model, [x for x in a.flush_from.split(",") if x])
    log_path = os.path.join(a.out, f"{idx:02d}-{arm}.server.log")
    lf = open(log_path, "wb")
    t0 = time.time()
    vcsv, vproc = os.path.join(a.out, f"{idx:02d}-{arm}.vram.csv"), None
    if WINDOWS and a.vram_sampler:
        vproc = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", a.vram_sampler, "-Out", vcsv, "-Seconds", "14400", "-Every", "2"])
    if WINDOWS:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, creationflags=0x00000200)     # CREATE_NEW_PROCESS_GROUP
    else:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    lines = []

    def pump():
        for raw in iter(p.stdout.readline, b""):
            lf.write(raw); lf.flush()
            lines.append(raw.decode(errors="replace").rstrip())
    threading.Thread(target=pump, daemon=True).start()
    peaks = Peaks(p.pid)
    res = {"arm": arm, "idx": idx, "repo": BIN, "repo_head": subprocess.run(["git", "-C", BIN, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "cmd": cmd, "env_ours": a.env_ours if arm == "idea" else a.env_ours2 if arm == "idea2" else "", "ours_extra": a.ours_extra if arm == "idea" else a.ours_extra2 if arm == "idea2" else "", "ctx": a.ctx, "warm_file_cache": not cold, "requests": []}
    try:
        while not mc.healthy(a.port):
            if p.poll() is not None or time.time() - t0 > a.load_timeout:
                res["error"] = "server did not come up: " + next((l for l in reversed(lines) if l.strip()), "")
                return res
            time.sleep(0.5)
        res["load_s"] = round(time.time() - t0, 1)
        url = f"http://127.0.0.1:{a.port}/completion"
        for rep in range(a.repeat):
            for n in [int(x) for x in a.prompts.split(",")]:
                body = {"prompt": prompt_text(n, seed=1000 * rep + n), "n_predict": 8, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False}
                tr = time.time()
                st, out = mc.http(url, body, timeout=7200)
                wall = time.time() - tr
                j = json.loads(out) if st == 200 else {}
                tm = j.get("timings", {})
                res["requests"].append({"rep": rep, "target_tokens": n, "status": st, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                                        "prompt_tps": tm.get("prompt_per_second"), "wall_s": round(wall, 2), "text": j.get("content", "")})
                print(f"  {arm} rep {rep} {n}: prompt_n {tm.get('prompt_n')} ttft {(tm.get('prompt_ms') or 0) / 1000:.2f} s  {tm.get('prompt_per_second') or 0:.1f} tok/s", flush=True)
            if a.decode:       # one greedy answer of --decode tokens on a short prompt: decode tok/s for the same server
                st, out = mc.http(url, {"prompt": prompt_text(60, seed=7 + rep), "n_predict": a.decode, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False,
                                        "ignore_eos": True}, timeout=7200)
                tm = json.loads(out).get("timings", {}) if st == 200 else {}
                res["requests"].append({"rep": rep, "decode": True, "status": st, "predicted_n": tm.get("predicted_n"), "decode_tps": tm.get("predicted_per_second")})
                print(f"  {arm} rep {rep} decode: {tm.get('predicted_per_second') or 0:.2f} tok/s over {tm.get('predicted_n')} tokens", flush=True)
        res["plan_lines"] = [l for l in lines if l.startswith("moe-cache:") and any(k in l for k in ("micro-batch", "experts of", "layers of experts", "context", "KV", "engine"))][:20]
        res["server_cmd"] = next((l for l in lines if "llama-server" in l and " -m " in l), "")
        res["plugin_lines"] = [l for l in lines if "long-prompt" in l or "CPU instead" in l or "expert reuse" in l][:40]
        return res
    finally:
        peaks.stop = True
        res["peak_vram_mib_card"] = peaks.vram if peaks.vram is not None else "not recorded"
        res["peak_rss_mib"] = peaks.rss if peaks.rss is not None else "not recorded"
        stop_tree(p)
        if vproc is not None:
            vproc.terminate()        # our own sampler, by its PID
            try:
                vproc.wait(timeout=30)
            except Exception:
                pass
            pk = win_vram_peaks(vcsv)
            res["peak_vram_gib_windows"] = pk or "not recorded"
            if pk.get("adapter_dedicated_gb") is not None:
                res["peak_vram_mib_card"] = round(pk["adapter_dedicated_gb"] * 1024)
        lf.close()
        for _ in range(60):
            if not mc.port_busy(a.port):
                break
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--llama-server", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--prompts", default="130,2000"); ap.add_argument("--order", default="ABBA")
    ap.add_argument("--repeat", type=int, default=2); ap.add_argument("--port", type=int, default=8291); ap.add_argument("--warm", action="store_true")
    ap.add_argument("--ours-extra", default="", help="launcher flags for the idea arm C")
    ap.add_argument("--env-ours", default="", help="KEY=VALUE ... for the idea arm C only")
    ap.add_argument("--ours-extra2", default="", help="launcher flags for the second idea arm D")
    ap.add_argument("--env-ours2", default="", help="KEY=VALUE ... for the second idea arm D only")
    ap.add_argument("--server-extra", default="", help="llama-server flags after -- for both arms")
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--repo", default=os.path.dirname(HERE), help="the moe-cache checkout whose launcher (bin/moe_cache.py) is measured")
    ap.add_argument("--flush-from", default="", help="Windows: folder(s) of other big files (comma-separated) read before each start for a cold file cache")
    ap.add_argument("--vram-sampler", default="", help="Windows: path of chainkit's gpu_mem_sampler.ps1, run once per arm")
    ap.add_argument("--decode", type=int, default=256, help="tokens of one greedy answer per repeat (0 = none)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    arms = {"A": "stock", "B": "ours", "C": "idea", "D": "idea2"}      # C = our default plus --ours-extra / --env-ours; D = the same with --ours-extra2 / --env-ours2
    for i, ch in enumerate(a.order):
        arm = arms[ch]
        print(f"run {i + 1}/{len(a.order)}: {arm}", flush=True)
        r = run_arm(a, arm, i + 1)
        with open(os.path.join(a.out, f"{i + 1:02d}-{arm}.json"), "w") as f:
            json.dump(r, f, indent=1)
        if r.get("error"):
            print("  ERROR", r["error"], flush=True)


if __name__ == "__main__":
    main()
