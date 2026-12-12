#!/usr/bin/env python3
"""Quality gate for the approximate mode (docs/reference/quality-gate.md): KL divergence and top-1 agreement against stock, plus the 202-task set.

Replaces token identity for the approximate levels. Standard library only (Linux and Windows).
  quality_gate.py --llama-server BIN --perplexity BIN --model GGUF --lib PLUGIN --level kv|fast|fewer|exact [--smoke]
  quality_gate.py ... --no-plugin --level exact --args "--moe-cache-mib 1024" --report-only     (a llama.cpp option alone against stock, R2-7)
                  [--n-cpu-moe N] [--ngl 99] [--ctx 4096] [--chunks 3] [--text FILE] [--tasks-file FILE] [--no-tasks] [--no-kl] [--out DIR]
                  [--env K=V ...] [--args "..."] [--common-args=ARGS] [--ram-env K=V ...]     (extra plugin environment / llama.cpp arguments for the candidate only, on top of the level)
Exit status: 0 = pass, 1 = a limit missed, 2 = the plugin was not active or a run failed.
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KV = ["-ctk", "q8_0", "-ctv", "q8_0"]
# level -> (candidate plugin env, candidate llama.cpp args, max mean KLD, min same-top %, tasks tolerance)   (docs/reference/quality-gate.md)
LEVELS = {
    "exact": ({}, [], 1e-5, 100.0, 0),
    "kv": ({}, KV, 0.015, 95.0, 2),
    "fast": ({"MOE_CACHE_ROUTE": "skip"}, KV, 0.040, 90.0, 4),
    "fewer": ({"MOE_CACHE_ROUTE": "skip", "MOE_CACHE_FEWER": "2"}, KV, 0.060, 88.0, 5),
}
SMOKE = {"exact": (1e-5, 100.0, 0), "kv": (0.25, 70.0, 10), "fast": (0.25, 70.0, 10), "fewer": (0.25, 70.0, 10)}
LOOP_EXTRA = 2


MEMORY_ENV = ("MOE_CACHE_RAM_GIB", "MOE_CACHE_MAX_RAM_GB")     # the plugin's memory settings: a given value is used by every plugin run of the gate


def machine_limit_gb(floor_gib=4.0):
    """LAUNCHER-1249: the launcher's whole-server memory limit for this machine (decimal GB), so the plugin's own cap (physical RAM minus 12.5 %) can never be above it:
    the smaller of its hard cap and (RAM available now minus the reserve for the user's programs), as the launcher's start computes it. None when the launcher
    module cannot be read or the figures are unknown (the RAM-based limit is never under max(4 GiB, floor_gib), the cache size the run announces: same floor as the launcher's start) (the plugin then keeps its default cap). Same code on Linux and Windows."""
    try:
        sys.path.insert(0, os.path.join(ROOT, "bin"))
        try:
            import moe_cache as mc
        finally:
            sys.path.pop(0)
        total, avail, cap = mc.mem_total(), mc._mem_for_server(None), mc.mem_cap()
        lim = max(avail - mc.ram_keep_bytes(total), max(4.0, float(floor_gib or 0)) * 2**30) if avail and total else None
        lims = [x for x in (cap, lim) if x and x > 0]
        return min(lims) / 1e9 if lims else None
    except Exception:
        return None


def plugin_env(server, lib):
    """Environment that makes this llama-server load the plugin (bin/_moe_cache_env.sh in Python)."""
    if os.name == "nt":
        return {"GGML_BACKEND_PATH": lib}
    try:
        ldd = subprocess.run(["ldd", shutil.which(server) or server], capture_output=True, text=True).stdout
    except OSError:
        ldd = ""
    return {"LD_PRELOAD": lib, "MOE_CACHE_PRELOAD": "1"} if "libggml-cpu" in ldd else {"GGML_BACKEND_PATH": lib}


def ppl_cmd(a, base_file, test, extra, ub=None):
    """The llama-perplexity command of one KL run. --window sets the length of each scored window (default 512, the gate's own protocol: -b 8 -ub 8). A longer window
    (QUALITY-014: the KV cache error adds up with context, a 512-token window cannot show it) uses a 512-token batch, because -b 8 would make a 32k window take hours.
    --batch N sets -b (and -ub) for every window length, so a comparison across windows changes only the window (the critic of kvwin_2026-11-20 found 512-token windows
    on -b 8 and longer ones on -b 512). ub: the micro-batch of the floor arm (half of -b)."""
    win = int(getattr(a, "window", 512) or 512)
    b = str(getattr(a, "batch", 0) or (8 if win == 512 else 512))
    return [a.perplexity, "-m", a.model, "-f", a.text, "-c", str(win), "--chunks", str(a.chunks), "-b", b, "-ub", str(ub or b), "-ngl", str(a.ngl), "-fa", "on",
            "--n-cpu-moe", str(a.n_cpu_moe), "--kl-divergence-base", base_file] + ppl_load_args(a) + a.common_args.split() + extra + (["--kl-divergence"] if test else [])


def ppl_load_args(a):
    """KV27B-2: windows of 16384+ load the model with --load-mode none (no mapped file pages): the mapped pages of the 12.5 GB model were counted as used RAM beside the logits and tripped the
    commit guard (n1212k16: mapped 8.2 GB, raw used 30.9 GB). --ppl-load-mode auto (default) = none from 16384, else llama.cpp's own; mmap / none / '' to set it. Your own --common-args --load-mode wins."""
    if "--load-mode" in a.common_args.split() or "-lm" in a.common_args.split():
        return []
    mode = getattr(a, "ppl_load_mode", "auto")
    if mode == "auto":
        mode = "none" if int(getattr(a, "window", 512) or 512) >= 16384 else ""
    return ["--load-mode", mode] if mode else []


def floor_ub(a):
    """Micro-batch of the floor arm: half of -b (the critic's floor: f16 KV, only -ub changed). None when -b is too small to halve."""
    win = int(getattr(a, "window", 512) or 512)
    b = int(getattr(a, "batch", 0) or (8 if win == 512 else 512))
    return b // 2 if b >= 2 else None


def judge(kld, top, floor_kld, floor_top, kld_max, top_min):
    """The verdict of one KL cell: the mode's excess over the floor when a floor arm ran (QUALITY-014: a KL that an f16 KV cache with only the micro-batch changed also reaches
    measures the model and text, not the KV type), else the absolute rule. -> (list of failures, absolute-rule failures for the continuity line)."""
    absolute = ([f"mean KLD {kld} > {kld_max}"] if kld > kld_max else []) + ([f"same top token {top} % < {top_min} %"] if top < top_min else [])
    if floor_kld is None or floor_top is None:
        return absolute, absolute
    f = []
    if kld - floor_kld > kld_max:
        f.append(f"mean KLD {kld} - floor {floor_kld} = {kld - floor_kld:.4f} > {kld_max}")
    if floor_top - top > 100.0 - top_min:
        f.append(f"same top token {top} % is {floor_top - top:.2f} points under the floor {floor_top} % (limit {100.0 - top_min})")
    return f, absolute


def kld_host_gib(vocab, window):
    """KV27B-2: host RAM (GiB) one llama-perplexity --kl-divergence chunk needs for its logits, from tools/perplexity/perplexity.cpp (b12969 kl_divergence): the logits of the scored second half
    (n_ctx - n_ctx/2 rows x n_vocab float32 = 2 bytes per vocab entry per window token) plus log_probs_uint16 ((n_ctx - 1 - n_ctx/2) rows x ~n_vocab uint16 = 1 byte per entry per window token)
    = about 3 bytes x vocab x window. Qwen3.8-27B (vocab 248320): 8k 6.1 GiB, 16k 12.1 GiB, 32k 24.2 GiB. This is what stopped the 12-12 runs (n1212k16 / n1212k32: commit guard, raw available RAM under 0.5 GB)."""
    return 3.0 * float(vocab) * float(window) / 2**30


def vocab_of(model):
    """Entries of the model's tokenizer (GGUF header, planner/gguf_plan.py head_shape); None when unreadable."""
    try:
        sys.path.insert(0, os.path.join(ROOT, "planner"))
        try:
            import gguf_plan as gp
        finally:
            sys.path.pop(0)
        return gp.head_shape(model).get("vocab")
    except Exception:
        return None


def ram_check(a, avail_gib=None, overhead_gib=2.5):
    """KV27B-2: stop BEFORE the first llama-perplexity run when the window's logits cannot fit in the RAM available now (the PC commit guard would otherwise stop a half-done run and the
    item is lost). -> (ok, line). avail_gib: for tests; else the launcher's own reading (moe_cache._mem_for_server). Unknown figures: ok, said."""
    v = vocab_of(a.model)
    if not v:
        return True, "RAM check: the model's vocabulary size could not be read: not checked"
    need = kld_host_gib(v, a.window) + overhead_gib
    if avail_gib is None:
        try:
            sys.path.insert(0, os.path.join(ROOT, "bin"))
            try:
                import moe_cache as mc
            finally:
                sys.path.pop(0)
            avail_gib = (mc._mem_for_server(None) or 0) / 2**30 or None
        except Exception:
            avail_gib = None
    if avail_gib is None:
        return True, f"RAM check: window {a.window} needs about {need:.1f} GiB of host RAM (logits of vocab {v}); available RAM unknown: not checked"
    ok = need <= avail_gib
    return ok, f"RAM check: window {a.window} needs about {need:.1f} GiB of host RAM ({kld_host_gib(v, a.window):.1f} GiB logits + {overhead_gib} GiB, vocab {v}); {avail_gib:.1f} GiB available now: " + ("fits" if ok else "DOES NOT FIT: use a smaller --window (or close programs)")


def run_ppl(a, base_file, test, env, extra, log, ub=None):
    cmd = ppl_cmd(a, base_file, test, extra, ub)
    e = dict(os.environ, **env)
    print("  $", " ".join(cmd), flush=True)
    t = time.time()
    p = subprocess.run(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    open(log, "w", encoding="utf-8").write(p.stdout)
    print(f"  done in {time.time() - t:.0f} s, exit {p.returncode}", flush=True)
    if p.returncode != 0:
        print("FAIL: llama-perplexity failed; log", log); print("\n".join(p.stdout.splitlines()[-25:])); sys.exit(2)
    return p.stdout


def num(text, pat):
    m = re.search(pat + r"\s*:\s*(-?[0-9.]+)(?:\s*±\s*([0-9.]+))?", text)
    return (float(m.group(1)), float(m.group(2)) if m.group(2) else None) if m else (None, None)


def serve_and_run_tasks(a, env, extra, tag, port):
    out = os.path.join(a.out, f"tasks_{tag}.json")
    cmd = [a.llama_server, "-m", a.model, "-ngl", str(a.ngl), "--n-cpu-moe", str(a.n_cpu_moe), "-c", str(a.ctx), "-np", "1", "-fa", "on",
           "--no-warmup", "--port", str(port), "--seed", "42"] + a.common_args.split() + extra
    logf = open(os.path.join(a.out, f"server_{tag}.log"), "w")
    e = dict(os.environ, MOE_CACHE_STATS="1"); e.update(env)
    srv = subprocess.Popen(cmd, env=e, stdout=logf, stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if srv.poll() is not None:
                print("FAIL: server exited early; log", logf.name); sys.exit(2)
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3).status == 200:
                    break
            except Exception:
                time.sleep(2)
        else:
            print("FAIL: server did not start"); sys.exit(2)
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "quality_yardstick.py"), "run", "--url", f"http://127.0.0.1:{port}", "--out", out,
                            "--label", tag, "--tasks", a.tasks_file, "--tasks-only", "--task-n-predict", "64"] + (["--no-think"] if a.no_think else []),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        print("  " + (r.stdout.strip().splitlines() or [""])[-1])
        if r.returncode != 0:
            print("FAIL: yardstick run failed:", r.stdout[-500:]); sys.exit(2)
    finally:
        srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()
    log = open(logf.name, errors="replace").read()
    return out, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-server", required=True); ap.add_argument("--perplexity", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default="", help="the plugin library (libggml-moe-cache.so / ggml-moe-cache.dll); not needed with --no-plugin")
    ap.add_argument("--no-plugin", action="store_true", help="candidate = stock llama.cpp with --args (e.g. upstream --moe-cache-mib 1024), no plugin: measures a llama.cpp option against stock")
    ap.add_argument("--level", required=True, choices=sorted(LEVELS)); ap.add_argument("--smoke", action="store_true", help="CI smoke limits (small model)")
    ap.add_argument("--n-cpu-moe", default="999"); ap.add_argument("--ngl", default="99"); ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=0, help="-b (and -ub) of every KL run; 0 = the old rule (8 at window 512, else 512). Give the same value to compare windows")
    ap.add_argument("--ppl-load-mode", default="auto", help="--load-mode of the llama-perplexity runs: auto (none from window 16384, else llama.cpp's default), or mmap / none / mlock")
    ap.add_argument("--no-ram-check", action="store_true", help="skip the host-RAM check of the window's logits before the first run")
    ap.add_argument("--no-floor", action="store_true", help="skip the floor arm (f16 KV, -ub halved): the verdict is then the old absolute rule")
    ap.add_argument("--window", type=int, default=512, help="tokens per scored KL window (default 512, the gate protocol; 32768 / 65536 to judge a KV cache at the context where it runs; the text needs chunks x window tokens)")
    ap.add_argument("--chunks", type=int, default=3); ap.add_argument("--text", help="text for the KL run (default: README + docs of this repo)")
    ap.add_argument("--tasks-file", default=os.path.join(HERE, "quality_tasks.json")); ap.add_argument("--no-tasks", action="store_true"); ap.add_argument("--no-kl", action="store_true")
    ap.add_argument("--no-think", action="store_true"); ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--no-kv", action="store_true", help="drop the q8_0 KV arguments of the level (CPU-only llama.cpp aborts with q8_0 KV at the CI pin, stock too)")
    ap.add_argument("--report-only", action="store_true", help="print the numbers, never fail on the limits (CI smoke)")
    ap.add_argument("--stock-only", action="store_true", help="only compute and cache the stock side (needs --cache-dir), then exit 0")
    ap.add_argument("--cache-dir", default="", help="keeps the stock base logits (base.kld) and the stock task run (tasks_stock.json) for the next level; one dir per model/settings")
    ap.add_argument("--out", default=""); ap.add_argument("--env", action="append", default=[]); ap.add_argument("--args", default="")
    ap.add_argument("--common-args", default="", help="llama.cpp arguments for stock AND candidate (e.g. --no-repack)")
    ap.add_argument("--ram-env", action="append", default=[], help="K=V for BOTH plugin runs (e.g. MOE_CACHE_SIZE_GIB=0.2)")
    a = ap.parse_args()
    if a.stock_only and not a.cache_dir:
        sys.exit("--stock-only needs --cache-dir")
    if not a.lib and not a.no_plugin:
        sys.exit("--lib is needed unless --no-plugin")
    a.out = a.out or tempfile.mkdtemp(prefix="qgate_")
    os.makedirs(a.out, exist_ok=True)
    if a.cache_dir:
        os.makedirs(a.cache_dir, exist_ok=True)
    lenv, largs, kld_max, top_min, tol = LEVELS[a.level]
    if a.smoke:
        kld_max, top_min, tol = SMOKE[a.level]
    cand_env = dict(lenv); cand_env.update(kv.split("=", 1) for kv in a.env)
    mem_env = {k: cand_env[k] for k in MEMORY_ENV if k in cand_env}    # LAUNCHER-1249: --env RAM settings belong to EVERY plugin run (floor arm too), not the candidate alone
    cand_args = ([] if a.no_kv else list(largs)) + a.args.split()
    both_env = dict(kv.split("=", 1) for kv in a.ram_env)
    if a.no_plugin:          # R2-7: a llama.cpp option alone against stock; nothing of moe-cache is loaded
        plug = {}
    else:
        load = plugin_env(a.llama_server, a.lib)
        plug = dict(load, MOE_CACHE_GGUF=a.model, MOE_CACHE_SIZE_GIB=both_env.pop("MOE_CACHE_SIZE_GIB", "auto"), MOE_CACHE_STATS="1")
        plug.update(mem_env)
        plug.update(both_env)
        if "MOE_CACHE_MAX_RAM_GB" not in plug and "MOE_CACHE_MAX_RAM_GB" not in os.environ:
            try:
                ann = float(plug.get("MOE_CACHE_RAM_GIB") or os.environ.get("MOE_CACHE_RAM_GIB") or 0)       # the cache size this run announces
            except ValueError:
                ann = 0.0
            lim = machine_limit_gb(ann)
            if lim is not None:
                plug["MOE_CACHE_MAX_RAM_GB"] = f"{lim:.3f}"
                print(f"memory: whole-server cap {lim:.1f} GB for the plugin runs (the launcher's limit; MOE_CACHE_MAX_RAM_GB or --ram-env changes it)")
    print(f"quality gate, level {a.level}{' (smoke limits)' if a.smoke else ''}: KLD <= {kld_max}, top-1 >= {top_min} %, tasks >= stock - {tol}; out {a.out}")
    print(f"candidate: env {cand_env}, args {cand_args}")
    res, fails = {"level": a.level, "smoke": a.smoke, "model": os.path.basename(a.model), "env": cand_env, "args": cand_args, "no_plugin": a.no_plugin, "window": a.window, "chunks": a.chunks}, []
    res["max_ram_gb"] = (plug.get("MOE_CACHE_MAX_RAM_GB") or os.environ.get("MOE_CACHE_MAX_RAM_GB") or "plugin default") if not a.no_plugin else None     # LAUNCHER-1249: the whole-server cap the plugin runs had (None: no plugin run)
    if not a.no_kl:
        if not a.text:
            a.text = os.path.join(a.out, "text.txt")
            with open(a.text, "w", encoding="utf-8") as f:
                for p in [os.path.join(ROOT, "README.md")] + sorted(os.path.join(ROOT, "docs", d, x) for d in ("", "guides", "reference", "results") for x in os.listdir(os.path.join(ROOT, "docs", d)) if x.endswith(".md")):
                    f.write(open(p, encoding="utf-8", errors="replace").read())
        base = os.path.join(a.cache_dir or a.out, "base.kld")
        if not a.no_ram_check:
            ok, line = ram_check(a); print(line)
            if not ok:
                print("FAIL: " + line); sys.exit(2)
        if os.path.isfile(base):
            print("1. KL: stock base logits reused from", base)
        else:
            print("1. KL: stock (f16 KV) writes the base logits")
            run_ppl(a, base, False, {}, [], os.path.join(a.out, "kl_stock.log"))
        if a.stock_only:
            print("stock KL base ready"); a.no_kl = True
    if not a.no_kl:
        print("2. KL: candidate")
        txt = run_ppl(a, base, True, dict(plug, **cand_env), cand_args, os.path.join(a.out, "kl_candidate.log"))
        if not a.no_plugin and not re.search(r"moe-cache: (cache mode|pass-through mode)", txt):
            print("FAIL: the plugin was not active in the candidate run"); sys.exit(2)
        kld, kerr = num(txt, r"Mean +KLD"); top, terr = num(txt, r"Same top p"); mx, _ = num(txt, r"Maximum KLD")
        ppl_q, _ = num(txt, r"Mean PPL\(Q\)\s"); ppl_b, _ = num(txt, r"Mean PPL\(base\)"); ppl_r, _ = num(txt, r"Mean PPL\(Q\)/PPL\(base\)")
        batch = str(getattr(a, "batch", 0) or (8 if a.window == 512 else 512))
        res.update(kld=kld, kld_err=kerr, top1=top, top1_err=terr, max_kld=mx, ppl_q=ppl_q, ppl_base=ppl_b, ppl_ratio=ppl_r, batch=batch)
        print(f"   mean KLD {kld} +- {kerr}, same top token {top} % +- {terr}, max KLD {mx}, PPL {ppl_q} vs base {ppl_b} (ratio {ppl_r}), -b {batch}")
        if kld is None or top is None:
            print("FAIL: could not read the KL result"); sys.exit(2)
        fkld = ftop = None
        fub = floor_ub(a)
        if not a.no_floor and fub:
            print(f"2b. KL: floor arm (f16 KV, -ub {fub} instead of {batch}, same base)")
            ftxt = run_ppl(a, base, True, dict(plug), [], os.path.join(a.out, "kl_floor.log"), ub=fub)
            fkld, _ = num(ftxt, r"Mean +KLD"); ftop, _ = num(ftxt, r"Same top p"); fppl, _ = num(ftxt, r"Mean PPL\(Q\)/PPL\(base\)")
            if fkld is None or ftop is None:
                print("FAIL: could not read the floor result"); sys.exit(2)
            res.update(floor_kld=fkld, floor_top1=ftop, floor_ppl_ratio=fppl, floor_ub=fub, kld_over_floor=round(kld - fkld, 6), top1_under_floor=round(ftop - top, 3))
            print(f"   floor: mean KLD {fkld}, same top token {ftop} %, PPL ratio {fppl}; the mode is {kld - fkld:+.4f} KLD and {top - ftop:+.2f} points of top token against it")
        fl, absolute = judge(kld, top, fkld, ftop, kld_max, top_min)
        if fkld is not None:
            print("   old absolute rule (kept for continuity): " + ("would fail: " + "; ".join(absolute) if absolute else "would pass"))
        fails.extend(fl)
    if not a.no_tasks:
        s_out = os.path.join(a.cache_dir, "tasks_stock.json") if a.cache_dir else ""
        if s_out and os.path.isfile(s_out):
            print("3. tasks: stock run reused from", s_out)
        else:
            print("3. tasks: stock server")
            s_out, _ = serve_and_run_tasks(a, {}, [], "stock", a.port)
            if a.cache_dir:
                shutil.copy(s_out, os.path.join(a.cache_dir, "tasks_stock.json"))
        if a.stock_only:
            print("stock task run ready"); sys.exit(0)
        print("4. tasks: candidate server")
        c_out, slog = serve_and_run_tasks(a, dict(plug, **cand_env), cand_args, "candidate", a.port)
        if not a.no_plugin and not re.search(r"moe-cache: (cache mode|pass-through mode)", slog):
            print("FAIL: the plugin was not active in the candidate server"); sys.exit(2)
        sys.path.insert(0, HERE)
        import quality_yardstick as qy
        rs, rc = qy.summary(json.load(open(s_out, encoding="utf-8"))), qy.summary(json.load(open(c_out, encoding="utf-8")))
        res.update(tasks_stock=rs["task_ok"], tasks_candidate=rc["task_ok"], tasks_n=rs["task_n"], loops_stock=rs["loops"], loops_candidate=rc["loops"])
        print(f"   tasks right: stock {rs['task_ok']}/{rs['task_n']}, candidate {rc['task_ok']}/{rc['task_n']}; looping answers: stock {rs['loops']}, candidate {rc['loops']}")
        if rc["task_ok"] < rs["task_ok"] - tol: fails.append(f"tasks {rc['task_ok']} < stock {rs['task_ok']} - {tol}")
        if rc["loops"] > rs["loops"] + LOOP_EXTRA: fails.append(f"loops {rc['loops']} > stock {rs['loops']} + {LOOP_EXTRA}")
    if a.stock_only:
        sys.exit(0)
    res["pass"] = not fails
    json.dump(res, open(os.path.join(a.out, "gate.json"), "w"), indent=1)
    print(json.dumps(res))
    if fails and a.report_only:
        print("REPORT ONLY, would fail (" + a.level + "): " + "; ".join(fails)); return
    if fails:
        print("GATE FAIL (" + a.level + "): " + "; ".join(fails)); sys.exit(1)
    print("GATE PASS (" + a.level + ")")


if __name__ == "__main__":
    main()
