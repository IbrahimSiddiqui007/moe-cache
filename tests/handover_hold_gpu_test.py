#!/usr/bin/env python3
"""ENGINE-1673 regression test (patch 0126): with the hand-over on, a start on NVIDIA's Linux Vulkan driver must not hang at a lazy pipeline compile.

The bug: gated GPU splits (patch 0099) sat in the driver queue behind a host-signalled semaphore while the next split was recorded; a pipeline compiled then
(lazily, on the thread that would signal the semaphore) could block inside vkCreateComputePipeline (RTX 4060 laptop, driver 620.85: compile #44
matmul_f16_f16acc_aligned_1 with 11 gated submits queued, 6 of 6 starts). 0126 holds gated submissions on the host until the split is recorded.
The hang showed at the launcher's start check, so that is what this test waits for.

Needs a Vulkan GPU, a patched llama-server (the kit's patch set, with PATCHES-moe-cache.txt beside it so the launcher accepts the hand-over) and a MoE model;
not in CI. Reproduced on the laptop with Qwen4-35B-A3B UD-IQ3_XXS at 64k and a seeded launcher cache (--seed-cache: a copy of a cache folder whose tuned plan
the failing runs used); a fresh cache may tune another plan and not reach the same compile. The model's pages are dropped from the page cache before each start
(the failing runs started cold). Ordinary launch path (bin/moe_cache.py server, drafting off) plus MOE_CACHE_HANDOVER=1 (the launcher keeps the hand-over off
on NVIDIA until this fix has its PC A/B) and MOE_CACHE_GPU_MIN_TOKENS=0 (the failing runs' state).

  python3 tests/handover_hold_gpu_test.py MODEL.gguf --llama-server PATCHED_LLAMA_SERVER [--seed-cache DIR] [--runs 3] [--ctx 65536] [--control]

Pass: every start answers a short request within --wait seconds after it is ready and says "hand-over ON". --control (GGML_VK_HANDOVER_HOLD=0, the old behaviour) passes when at
least one start hangs: it shows the setup reaches the hang on this machine. A control where every start answers exits 3 (this driver or plan does not hang;
the main runs are then a weak pass). Exit 0 pass, 1 fail, 2 setup error, 3 control did not reproduce.
"""
import argparse, glob, json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def drop_pages(model):
    # every shard of a split GGUF ("-00001-of-00002")
    pats = [model]
    if "-00001-of-" in model:
        pats = sorted(glob.glob(model.replace("-00001-of-", "-0000*-of-")))
    for p in pats:
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass


def one(a, n, out):
    cache = os.path.join(out, f"cache{n}")
    shutil.rmtree(cache, ignore_errors=True)
    if a.seed_cache:
        shutil.copytree(a.seed_cache, cache, symlinks=True)
    else:
        os.makedirs(cache)
    drop_pages(a.model)
    log = os.path.join(out, f"start{n}.log")
    env = dict(os.environ, XDG_CACHE_HOME=cache, MOE_CACHE_HANDOVER="1", MOE_CACHE_GPU_MIN_TOKENS="0")
    for k in ("GGML_VK_VISIBLE_DEVICES", "GGML_SCHED_HANDOVER"):
        env.pop(k, None)
    if a.control:
        env["GGML_VK_HANDOVER_HOLD"] = "0"
    else:
        env.pop("GGML_VK_HANDOVER_HOLD", None)
    cmd = [sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "server", a.model, "--llama-server", a.llama_server, "--ctx", str(a.ctx),
           "--port", str(a.port), "--no-mtp", "--no-ngram"]
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True)
    state = "hung"
    try:
        t0 = None
        for _ in range(600):
            if p.poll() is not None:
                state = "exited"; break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)
                t0 = time.time(); break
            except Exception:
                time.sleep(1)
        if t0 is not None:
            # our own short request (it queues behind the launcher's start check, which is where the hang showed; a remembered start check may be skipped)
            req = urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", json.dumps({"prompt": "The capital of France is", "n_predict": 8}).encode(),
                                         {"Content-Type": "application/json"})
            try:
                json.load(urllib.request.urlopen(req, timeout=a.wait))
                state = "answered"
            except Exception as e:
                state = "exited" if p.poll() is not None else "hung"
                print(f"start {n}: request: {e!r}", flush=True)
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=15)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            p.wait()
    txt = open(log, errors="replace").read()
    on = "hand-over ON" in txt
    print(f"start {n}: {state}; hand-over {'ON' if on else 'not on'}; log {log}", flush=True)
    return state, on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--seed-cache", default="")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--port", type=int, default=18398)
    ap.add_argument("--wait", type=int, default=240, help="seconds after ready for the short request (the failing runs never answered)")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--keep", default="")
    a = ap.parse_args()
    if os.name == "nt":   # the hang it tests is NVIDIA Linux only, and its teardown uses process groups (os.killpg), which Windows does not have
        print("SETUP: Linux only (the ENGINE-1673 hang is NVIDIA Linux; no process groups on Windows)"); return 2
    if not os.path.isfile(a.model) or not os.access(a.llama_server, os.X_OK):
        print("SETUP: model or llama-server missing"); return 2
    if not os.path.isfile(os.path.join(os.path.dirname(a.llama_server), "PATCHES-moe-cache.txt")):
        print("SETUP: no PATCHES-moe-cache.txt beside llama-server: the launcher would keep the hand-over off"); return 2
    out = a.keep or tempfile.mkdtemp(prefix="ho1673_")
    os.makedirs(out, exist_ok=True)
    res = []
    for n in range(1, a.runs + 1):
        res.append(one(a, n, out))
        time.sleep(10)
    if not all(on for _, on in res):
        print("SETUP: a start did not turn the hand-over on (VOID)"); return 2
    if any(s == "exited" for s, _ in res):
        print("FAIL: a server exited during its start"); return 1
    hung = sum(s == "hung" for s, _ in res)
    if a.control:
        if hung:
            print(f"PASS (control): {hung} of {len(res)} starts hung with GGML_VK_HANDOVER_HOLD=0"); return 0
        print("CONTROL DID NOT REPRODUCE: every start answered with the hold off (another driver, plan or stack); the main runs are a weak pass"); return 3
    if hung:
        print(f"FAIL: {hung} of {len(res)} starts hung with 0126 on"); return 1
    print(f"PASS handover_hold_gpu_test ({len(res)} of {len(res)} starts answered)"); return 0


if __name__ == "__main__":
    sys.exit(main())
