#!/usr/bin/env python3
"""LAUNCHER-1716: the pinned host memory lines a spill check subtracts.

Windows counts memory of the GPU device's host buffer type (pinned host memory) as the process's "Shared GPU memory". chainkit's spill tool
(TOOLS-1721) subtracts two printed figures from that counter:
  1. the launcher, once at ready: "moe-cache: pinned host buffers (llama.cpp): <total> MiB (...)", the sum of llama.cpp's <dev>_Host buffer lines;
  2. the plugin, at each pinned allocation: "moe-cache: pinned host buffer: +<n> MiB for <what>, plugin total <t> MiB".
The texts are fixed: the tool's regexes match them.
"""
import os
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "planner"))
import load_record as lr  # noqa: E402

fails = []


def check(name, ok, got=None):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}"))
    if not ok:
        fails.append(name)


CHAIN_RE = re.compile(r"pinned host buffers \(llama\.cpp\): ([0-9.]+) MiB")          # the regex given to chainkit (TOOLS-1721)
PLUGIN_RE = re.compile(r"plugin total ([0-9.]+) MiB")

# 1. a stock log from our test PC (RX 9070 XT, -ub 4096, 2026-12-25): Vulkan_Host compute 673.19 + output 3.79 = the 678 MiB shared peak
pc = ["0.01.546.566 I load_tensors:      Vulkan0 model buffer size =  8522.81 MiB",
      "0.19.194.712 I llama_context: Vulkan_Host  output buffer size =     3.79 MiB",
      "0.19.376.262 I llama_kv_cache:    Vulkan0 KV buffer size =  1280.00 MiB",
      "0.19.656.581 I sched_reserve:    Vulkan0 compute buffer size =  1182.13 MiB",
      "0.19.656.586 I sched_reserve: Vulkan_Host compute buffer size =   673.19 MiB"]
ln = lr.host_pinned_line(pc)
check("PC log: the line has the agreed text", ln == "moe-cache: pinned host buffers (llama.cpp): 676.98 MiB (Vulkan_Host compute 673.19 + output 3.79)", ln)
m = CHAIN_RE.search(ln or "")
check("PC log: chainkit's regex reads 676.98", bool(m) and float(m.group(1)) == 676.98, ln)
check("device buffers (Vulkan0) are not counted", "8522" not in (ln or "") and "1182" not in (ln or ""), ln)

# 2. bytes lines, a model host buffer, two lines of one kind (summed), a CUDA build
cu = [b"I load_tensors:   CUDA_Host model buffer size =   120.50 MiB", b"I llama_context:  CUDA_Host  output buffer size =     0.95 MiB",
      b"I sched_reserve:  CUDA_Host compute buffer size =    30.00 MiB", b"I sched_reserve:  CUDA_Host compute buffer size =    10.00 MiB"]
ln = lr.host_pinned_line(cu)
check("CUDA bytes log: summed by kind", ln == "moe-cache: pinned host buffers (llama.cpp): 161.45 MiB (CUDA_Host compute 40.00 + output 0.95 + model 120.50)", ln)

# 3. no buffer lines (a log below verbosity 4): no line, so the tool says unknown instead of 0
check("no buffer lines: None", lr.host_pinned_line(["I srv load_model: initializing", "model loaded"]) is None)
check("the plugin's own MOE_CACHE buffer is not a host buffer", lr.host_pinned_line(["I sched_reserve:  MOE_CACHE compute buffer size =   242.06 MiB"]) is None)

# 4. the plugin's line: every pinned allocation is noted and every free goes through pinned_free (source check; the C++ is built and run elsewhere)
src = {n: open(os.path.join(ROOT, "src", n)).read() for n in ("mc_buffer.inl", "mc_backend.inl")}
alloc = re.compile(r"(\w[\w>.-]*)\s*=\s*\w+\s*\?\s*ggml_backend_buft_alloc_buffer\((?:hb|hbt),")
sites = [(n, m.group(1), s[m.end():m.end() + 1500]) for n, s in src.items() for m in alloc.finditer(s)]
check("four pinned allocation sites found (hand-over compute, read-back, staging x2)", len(sites) == 4, [x[:2] for x in sites])
for n, var, after in sites:
    nxt = after.find("ggml_backend_buft_alloc_buffer(")          # the note comes before the next allocation (the hand-over's after its failure branch)
    check(f"{n}: {var} is noted after its allocation", ("pinned_note(" + var + ",") in (after if nxt < 0 else after[:nxt]), after[:120])
for n, s in src.items():
    for var in ("c->rb_buf", "c->up_buf", "c->alt.rb_buf", "c->alt.up_buf", "c->pin"):
        check(f"{n}: {var} is never freed past the counter", "ggml_backend_buffer_free(" + var + ")" not in s)
fmt = 'moe-cache: pinned host buffer: +%.2f MiB for %s, plugin total %.2f MiB'
check("the plugin's line has the agreed text", fmt in src["mc_buffer.inl"])
check("chainkit's plugin regex reads the line", PLUGIN_RE.search(fmt.replace("%.2f", "12.00").replace("%s", "x")) is not None)

# 5. the launcher says one line at ready, always (critic 28d12a42 N1: a missing line is never read as 0)
mc = launcher_src.read_launcher_src()
i = mc.find("host_pinned_ready_line(")
check("the launcher calls host_pinned_ready_line at model loaded", i > 0 and 'b"model loaded" in line and not seen.get("host_said")' in mc[i - 600:i], i)
ln = lr.host_pinned_ready_line([], True)
check("N1: other buffer lines but no _Host: 0.00 MiB, read as 0 by chainkit", ln == lr.HOST_NONE_LINE and float(CHAIN_RE.search(ln).group(1)) == 0.0, ln)
ln = lr.host_pinned_ready_line([], False)
check("N1: no buffer lines at all (log level): 'not known', chainkit's number regex finds nothing", ln == lr.HOST_UNKNOWN_LINE and CHAIN_RE.search(ln) is None, ln)
ln = lr.host_pinned_ready_line(pc, True)
check("N1: with _Host lines the sum is said as before", ln.startswith("moe-cache: pinned host buffers (llama.cpp): 676.98 MiB"), ln)

print(f"pinned_host_test: {len(fails)} FAIL" if fails else "pinned_host_test: all passed")
sys.exit(1 if fails else 0)
