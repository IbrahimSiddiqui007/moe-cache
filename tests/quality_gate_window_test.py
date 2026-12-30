#!/usr/bin/env python3
"""tools/quality_gate.py --window (QUALITY-014): the default window stays 512 with -b 8 -ub 8 (the gate's protocol, unchanged); a longer window sets -c and a 512-token batch; the record says the window."""
import os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import quality_gate as qg      # noqa: E402

fails = 0
def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what); fails += not ok

a = types.SimpleNamespace(perplexity="ppl", model="m.gguf", text="t.txt", chunks=3, ngl="99", n_cpu_moe="999", common_args="")
c = qg.ppl_cmd(a, "base.kld", True, ["-ctk", "q8_0"])
check(c[c.index("-c") + 1] == "512" and c[c.index("-b") + 1] == "8" and c[c.index("-ub") + 1] == "8", "no --window: -c 512, -b 8, -ub 8 (the gate's own protocol, unchanged)")
check(c[-3:] == ["-ctk", "q8_0", "--kl-divergence"] and "--kl-divergence-base" in c, "the candidate command still carries its KV arguments and --kl-divergence")
a.window = 32768
c = qg.ppl_cmd(a, "base.kld", False, [])
check(c[c.index("-c") + 1] == "32768" and c[c.index("-b") + 1] == "512" and c[c.index("-ub") + 1] == "512" and "--kl-divergence" not in c, "--window 32768: -c 32768, -b / -ub 512, the stock side has no --kl-divergence")
a.window = 512
check(qg.ppl_cmd(a, "b", True, []) == qg.ppl_cmd(types.SimpleNamespace(**{k: v for k, v in vars(a).items() if k != "window"}), "b", True, []), "--window 512 equals the old default exactly")
import argparse, subprocess
h = subprocess.run([sys.executable, os.path.join(HERE, "tools", "quality_gate.py"), "--help"], capture_output=True, text=True).stdout
check("--window" in h, "--window is in --help")
# the floor arm (kvwin critic 2026-11-20): --batch gives every window the same -b, the floor halves -ub only, the verdict judges the excess over the floor
a.window = 32768; a.batch = 256
c = qg.ppl_cmd(a, "b", True, [])
check(c[c.index("-b") + 1] == "256" and c[c.index("-ub") + 1] == "256", "--batch 256: -b and -ub 256 at window 32768")
a.window = 512
c = qg.ppl_cmd(a, "b", True, [])
check(c[c.index("-b") + 1] == "256" and c[c.index("-ub") + 1] == "256", "--batch 256: the same -b at window 512")
c = qg.ppl_cmd(a, "b", True, [], ub=qg.floor_ub(a))
check(c[c.index("-b") + 1] == "256" and c[c.index("-ub") + 1] == "128" and "-ctk" not in c, "floor command: -b unchanged, -ub halved, no KV arguments")
a.batch = 0; a.window = 512
check(qg.floor_ub(a) == 4 and qg.ppl_cmd(a, "b", True, []) [qg.ppl_cmd(a, "b", True, []).index("-b") + 1] == "8", "default (no --batch): window 512 keeps -b 8, floor -ub 4")
f, ab = qg.judge(0.399, 91.1, 0.434, 90.3, 0.015, 95.0)
check(f == [] and len(ab) == 2, "judge: KL below the floor passes against the floor, the old absolute rule still fails (both printed)")
f, ab = qg.judge(0.60, 80.0, 0.434, 90.3, 0.015, 95.0)
check(len(f) == 2, "judge: KL 0.166 over the floor and 10 points of top token under it fail")
f, ab = qg.judge(0.012, 96.0, None, None, 0.015, 95.0)
check(f == ab == [], "judge: no floor arm -> the old absolute rule")
f, ab = qg.judge(0.02, 96.0, None, None, 0.015, 95.0)
check(len(f) == 1 and f == ab, "judge: no floor arm, KL over the limit -> fails as before")
# TOOLS-1756: level exact is judged by the absolute rule even with a floor arm (the Inkling 2 Mini numbers: plugin 0.004101 / 97.647 %, stock floor 0.004235 / 97.516 %)
f, ab = qg.judge(0.004101, 97.647, 0.004235, 97.516, 1e-5, 100.0, absolute_only=True)
check(len(f) == 2 and f == ab, "judge exact: KL 0.0041 under the floor still fails the 1e-5 limit and the 100 % top-1 (absolute rule)")
f, ab = qg.judge(0.004101, 97.647, 0.004235, 97.516, 1e-5, 100.0)
check(f == [], "judge without absolute_only (the lossy levels): the same numbers pass against the floor")
f, ab = qg.judge(0.000001, 100.0, 0.004235, 97.516, 1e-5, 100.0, absolute_only=True)
check(f == [], "judge exact: stock vs stock (1e-06, 100 %) passes")
h = subprocess.run([sys.executable, os.path.join(HERE, "tools", "quality_gate.py"), "--help"], capture_output=True, text=True).stdout
check("--no-floor" in h and "--batch" in h, "--batch and --no-floor are in --help")
# --- KV27B-2: the host RAM of a long KL window, and the load mode of the long-window runs ---
g = qg.kld_host_gib(248320, 16384)
check(11.0 < g < 11.8 and 22.0 < qg.kld_host_gib(248320, 32768) < 23.5 and qg.kld_host_gib(248320, 8192) < 6.0, f"kld_host_gib: Qwen3.8-27B vocab 248320: 16k {g:.1f} GiB, 32k {qg.kld_host_gib(248320, 32768):.1f}, 8k {qg.kld_host_gib(248320, 8192):.1f}")
b = types.SimpleNamespace(perplexity="ppl", model="m.gguf", text="t.txt", chunks=2, ngl="99", n_cpu_moe="999", common_args="", window=16384, ppl_load_mode="auto")
c = qg.ppl_cmd(b, "b", True, [])
check(c[c.index("--load-mode") + 1] == "none", "window 16384: --load-mode none (no mapped model pages beside the logits)")
b.window = 8192; check("--load-mode" not in qg.ppl_cmd(b, "b", True, []), "window 8192: llama.cpp's own load mode (the 8k runs worked)")
b.window = 16384; b.common_args = "--load-mode mmap"; check(qg.ppl_cmd(b, "b", True, []).count("--load-mode") == 1, "your own --load-mode in --common-args wins")
b.common_args = ""; b.ppl_load_mode = "mmap"; c = qg.ppl_cmd(b, "b", True, []); check(c[c.index("--load-mode") + 1] == "mmap", "--ppl-load-mode mmap sets it")
import tempfile, struct
class Q: pass
orig = qg.vocab_of
qg.vocab_of = lambda m: 248320
b.window = 32768; ok, line = qg.ram_check(b, avail_gib=22.0); check(not ok and "DOES NOT FIT" in line, "ram_check: 32k on 22 GiB available: refused before the first run")
b.window = 16384; ok, line = qg.ram_check(b, avail_gib=22.0); check(ok and "fits" in line, "ram_check: 16k on 22 GiB: fits")
qg.vocab_of = lambda m: None; ok, line = qg.ram_check(b, avail_gib=22.0); check(ok and "not checked" in line, "ram_check: vocabulary unreadable: said, not refused")
qg.vocab_of = orig
# ENGINE-1939: base_ties counts the positions of a base file whose stored top step is shared (the KL run takes the first such token as the base top token)
def kld_file(path, n_ctx, n_vocab, positions, file_chunks=None):
    """positions: one (scale, min, [steps]) per scored position, n_ctx - 1 - n_ctx//2 per chunk, in the layout of llama-perplexity --kl-divergence-base"""
    per = n_ctx - 1 - n_ctx // 2; nch = file_chunks or len(positions) // per
    with open(path, "wb") as f:
        f.write(b"_logits_" + struct.pack("<Iii", n_ctx, n_vocab, nch) + struct.pack(f"<{n_ctx * nch}i", *range(n_ctx * nch)))
        nv = 2 * ((n_vocab + 1) // 2) + 4
        for sc, mn, st in positions:
            f.write(struct.pack("<ff", sc, mn) + struct.pack(f"<{nv - 4}H", *(st + [0] * (nv - 4 - len(st)))))
td = tempfile.mkdtemp()
p = os.path.join(td, "b.kld")
pos = [(0.0002, -14.0, [10, 65535, 3, 7, 1])] * 3 + [(0.0002, -14.0, [65535, 65535, 3, 7, 1])]
kld_file(p, 10, 5, pos + [(0.0002, -14.0, [1, 2, 3, 4, 65535])] * 4)   # 2 chunks of 4 positions; one tie in chunk 1
check(qg.base_ties(p) == (1, 8), "base_ties: one tie among 8 positions of 2 chunks (odd vocab 5, padded to an even row)")
check(qg.base_ties(p, chunks=1) == (1, 4), "base_ties: --chunks 1 reads the first chunk only, as the KL run does")
kld_file(p, 10, 5, [(0.0002, -14.0, [10, 65535, 3, 7, 1])] * 4)
check(qg.base_ties(p) == (0, 4), "base_ties: no tie, none counted")
kld_file(p, 10, 4, [(0.0, -14.0, [0, 0, 0, 0])] * 4)
check(qg.base_ties(p) == (4, 4), "base_ties: scale 0 (every step 0) is a tie at every position")
kld_file(p, 10, 4, [(1e-12, -14.0, [65534, 65535, 0, 0])] * 4)
check(qg.base_ties(p) == (4, 4), "base_ties: two different steps that give the same float32 log-prob are a tie")
kld_file(p, 10, 5, pos)
with open(p, "r+b") as f: f.truncate(os.path.getsize(p) - 3)
check(qg.base_ties(p) is None, "base_ties: a short file is unreadable (None), not a count")
open(p, "wb").write(b"not a kld file at all")
check(qg.base_ties(p) is None and qg.base_ties(os.path.join(td, "missing.kld")) is None, "base_ties: a wrong magic or a missing file gives None")
check(qg.top1_misses(255, 99.608) == 1 and qg.top1_misses(255, 100.0) == 0, "top1_misses: 99.608 % of 255 is 1 miss, 100 % is 0")
check(round(400000 * (100 - 99.999) / 100) == 4 and qg.top1_misses(400000, 99.999) >= 5, "top1_misses: 5 misses of 400000 (99.99875 %, printed 99.999): round() says 4, top1_misses counts at least 5")
print("PASS (0 failed)" if not fails else f"FAIL ({fails} failed)")
sys.exit(1 if fails else 0)
