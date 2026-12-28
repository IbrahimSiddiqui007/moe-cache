#!/usr/bin/env python3
"""PLUGIN-1869: the plugin's own GPU block graphs take their buffer type from block_buft() (src/mc_backend.inl): the VRAM-only one a patched llama.cpp
offers by name (ggml_backend_vk_device_local_buffer_type), else the GPU's default one; MOE_CACHE_GPU_DEVICE_LOCAL=0 turns the lookup off. Source check of src/.
   python3 tests/block_buft_wiring_test.py"""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

def rd(name):
    return open(os.path.join(SRC, name), encoding="utf-8").read()

def code(text):                                   # comments off, so a call left in a comment cannot stand in for a live one
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", " ", text, flags=re.S))

srcs = {f: code(rd(f)) for f in sorted(os.listdir(SRC)) if f.endswith((".inl", ".cpp"))}
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def calls(text, name):                            # the argument text of every name( ... ) call
    out = []
    for m in re.finditer(r"(?<![\w])" + re.escape(name) + r"\s*\(", text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        out.append(text[m.end():i - 1])
    return out

# (a) no allocator of ours is built straight from the default buffer type
direct = [f"{f}: {n}({a.strip()[:70]})" for f, t in srcs.items() for n in ("ggml_gallocr_new", "replace_after_failed_alloc")
          for a in calls(t, n) if "ggml_backend_get_default_buffer_type" in a]
check(not direct, "no ggml_gallocr_new / replace_after_failed_alloc call in src/*.inl, src/*.cpp takes ggml_backend_get_default_buffer_type directly: " + str(direct))
# (b) the block graphs go through block_buft()
uses = sum(t.count("block_buft(c->gpu)") for t in srcs.values())
check(uses >= 8, f"block_buft(c->gpu) is used ({uses} uses)")
# (c) block_buft_for_dev: the one name it looks up, and nothing when the switch is off
be = rd("mc_backend.inl")
i = be.find("static ggml_backend_buffer_type_t block_buft_for_dev(")
body = be[i:be.index("\n}\n", i)] if i >= 0 else ""
names = re.findall(r'ggml_backend_reg_get_proc_address\([^,]+,\s*"([^"]+)"\s*\)', body)
check(names == ["ggml_backend_vk_device_local_buffer_type"], f"block_buft_for_dev looks up exactly that one name: {names}")
check(bool(re.search(r"if \(!S\(\)\.gpu_device_local[^)]*\)\s*\{\s*return nullptr;", body)), "block_buft_for_dev returns nullptr when S().gpu_device_local is false")
# (d) the off switch is read through the plugin's one switch parser
check(bool(re.search(r'mcenv::env_flag\("MOE_CACHE_GPU_DEVICE_LOCAL",\s*true\)', rd("mc_state.inl"))), "MOE_CACHE_GPU_DEVICE_LOCAL is read with mcenv::env_flag(..., true)")
# (e) the start line says which buffer type the blocks got
ex = rd("mc_exec.inl")
for word in (" gpu_block_buffer=device_local(VRAM only, not host-visible: Windows cannot move it to shared memory; MOE_CACHE_GPU_DEVICE_LOCAL=0 turns it off)",
             " gpu_block_buffer=default(MOE_CACHE_GPU_DEVICE_LOCAL=0)",
             " gpu_block_buffer=default(no VRAM-only buffer type offered: a llama.cpp without patch 0131, not Vulkan, or GGML_VK_DISABLE_DEVICE_LOCAL_BUFT set)"):
    check(word in ex, f"start line word: {word.strip()[:70]}")
# (f) llama.cpp's own buffer check in be_cpy_tensor_async is untouched
check(bool(re.search(r"ggml_backend_buffer_get_type\(src->buffer\)\s*!=\s*ggml_backend_get_default_buffer_type\(backend_src\)", rd("mc_compute.inl"))),
      "be_cpy_tensor_async still compares with ggml_backend_get_default_buffer_type(backend_src)")
# (g) PLUGIN-1869: the placement line the spill watch reads (agreed with codexfix-1 12-28; planner/vram_watch.py parses exactly this text)
fmt = '"moe-cache: GPU block buffer: %.1f MiB in %s memory (%s)\\n"'
check(fmt in be, "placement line format is exactly the agreed text")
WATCH_RE = re.compile(r"moe-cache: GPU block buffer: ([\d.]+) MiB in (device_local|host_visible|host|unknown) memory \(([^)]*)\)")
for w in ("device_local", "host_visible", "host", "unknown"):
    line = "moe-cache: GPU block buffer: 1186.0 MiB in %s memory (Vulkan0_DeviceLocal)" % w
    check(bool(WATCH_RE.fullmatch(line)) and WATCH_RE.fullmatch(line).group(2) == w, f"the watch's regex reads the word {w}")
    check(f'"{w}"' in be, f"block_placement_word can return {w}")
pw = be[be.find("static const char * block_placement_word("):]
pw = pw[:pw.index("\n}\n")]
check('"ggml_backend_vk_buffer_memory_flags"' in pw, "the placement word comes from the allocated buffer's real memory flags (0131 query)")
check("!(f & DEVICE_LOCAL) ? \"host\" : (f & HOST_VISIBLE) ? \"host_visible\" : \"device_local\"" in pw, "flag mapping: no DEVICE_LOCAL = host, HOST_VISIBLE = host_visible, else device_local")
ga = be[be.find("static bool galloc_alloc_graph("):]
ga = ga[:ga.index("\n}\n")]
check(bool(re.search(r"if \(ok\) \{\s*say_block_placement\(c, g\);", ga)), "the line is said after every successful block allocation")
print(f"block_buft_wiring_test: {'FAIL' if fails else 'PASS'} ({len(fails)} failure(s))")
sys.exit(1 if fails else 0)
