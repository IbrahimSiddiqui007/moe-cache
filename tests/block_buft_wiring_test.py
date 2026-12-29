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
# (c2) PLUGIN-1869 fit check (rule 6, PC 12-29): after the fit check said no, block_buft_for_dev gives nothing (unless forced); the check runs once at the first
# block on the first card with the driver's own free figure and other programs' use, and a not-yet-used allocator is made again with the default type
check(bool(re.search(r"if \(!offered_only && !S\(\)\.gpu_dl_forced && \(fit == 0 \|\| \(fit < 0 && !dl_others_known\(\)\)\)\)\s*\{\s*return nullptr;", code(body))),
      "block_buft_for_dev returns nullptr after a failed fit check, and before it on Windows with others not known (not forced; critic-2 F5)")
bc = code(be)
j = bc.find("gdev == s.gpu_dev && !s.gpu_dl_forced && s.gpu_dl_fit.load() < 0 && block_buft_for_dev(gdev, true)")
fit = bc[j:bc.find("size_t n_chunk = 1;", j)] if j >= 0 else ""
check(j >= 0, "the fit check runs at a block on the first card, once (gpu_dl_fit < 0), not when forced, only where a VRAM-only type is offered")
check("mcdl::device_local_fit(gpu_free_raw, gpu_tot, s.gpu_others_mib << 20" in fit, "it uses the driver's raw free figure, the card size and MOE_CACHE_GPU_OTHERS_MIB")
check("const bool oth_known = dl_others_known();" in fit and "need > held ? need - held : 0, oth_known)" in fit and "mcdl::others_known(S().gpu_others_set, true)" in bc,
      "on Windows with MOE_CACHE_GPU_OTHERS_MIB unset the check fails safe (main 12-29)")
check("s.gpu_dl_fit = f.ok ? 1 : 0;" in fit, "its result is kept for the process")
check(bool(re.search(r"if \(!f\.ok && c->galloc && held == 0\)\s*\{\s*ggml_gallocr_free\(c->galloc\);\s*c->galloc = ggml_gallocr_new\(block_buft\(c->gpu\)\);", fit)),
      "a failed check makes an unused allocator again with the default type")
check('"moe-cache: GPU block buffer type: %s:' in fit, "one line says which type and why")
check("other programs' GPU use is not known, so the check fails safe whatever the room" in fit and 'f.left >= f.margin ? "at least" : "under"' in fit,
      "with others not known the line names that as the reason and states the room against the margin truly, not 'would not fit' (conf_fn 12-29: 5643 MiB left)")
check(bool(re.search(r': !oth_known \? "Without a measured figure for other programs the default buffer is kept; MOE_CACHE_GPU_OTHERS_MIB=<MiB> lets the check run\."\s*: "On a nearly full card', fit)),
      "the others-not-known branch ends with its own sentence; only the others-known failure keeps the nearly-full sentence")
check('gpu_tot == 0 ? "the GPU\'s default buffer type (the card\'s size is not known)"' in fit and "others not known, so counted as 0 in the room above" in fit,
      "an unknown card size is named as such, and the room says others were counted as 0 when not known")
i_raw, i_sh = bc.find("const size_t gpu_free_raw = gpu_free;"), bc.find("gpu_free = mcshared::free_for_block(gpu_free, held, shp.cap);")
check(0 <= i_raw < i_sh, "gpu_free_raw is taken before the shared-memory and cap limits")
st = rd("mc_state.inl")
check('gpu_dl_forced = gpu_device_local && mcenv::is_set(getenv("MOE_CACHE_GPU_DEVICE_LOCAL"));' in st, "MOE_CACHE_GPU_DEVICE_LOCAL=1 (set on) forces VRAM-only")
check('getenv("MOE_CACHE_GPU_OTHERS_MIB")' in st, "MOE_CACHE_GPU_OTHERS_MIB is read")
# main 12-29 (3): a failed allocation from the VRAM-only type sends the next blocks to the default type, says so, and the allocator is replaced from block_buft() after that
ga = bc[bc.find("static bool galloc_alloc_graph("):]
ga = ga[:ga.find("\n}\n")]
i_fit, i_rep = ga.find("dl_alloc_failed(c);"), ga.find("mcalloc::replace_after_failed_alloc(c->galloc, block_buft(c->gpu)")
check(0 <= i_fit < i_rep, "galloc_alloc_graph: the failed-allocation fallback comes before the allocator is replaced from block_buft()")
df = bc[bc.find("static void dl_alloc_failed("):]
df = df[:df.find("\n}\n")]
check("mcdl::fit_after_failed_alloc(fit_now, S().gpu_dl_forced, was_dl)" in df and "S().gpu_dl_fit = fit_new;" in df, "dl_alloc_failed applies fit_after_failed_alloc")
check('"moe-cache: GPU block buffer type: a block buffer allocation failed (out of GPU memory, after the VRAM-only type had already tried the default memory too): ' in df, "the fallback says what happened (critic-2 F3)")
check("if (block_buft_for_dev(s.gpu_dev, true) && !s.gpu_dl_forced && !s.gpu_others_set)" in code(rd("mc_exec.inl")) and " gpu_block_buffer_others=not-known(MOE_CACHE_GPU_OTHERS_MIB unset on Windows: the driver's free figure there can leave other programs' GPU use in, so the fit check fails safe" in rd("mc_exec.inl"),
      "the start line says when other programs' GPU use is not known")
# (d) the off switch is read through the plugin's one switch parser
check(bool(re.search(r'mcenv::env_flag\("MOE_CACHE_GPU_DEVICE_LOCAL",\s*true\)', rd("mc_state.inl"))), "MOE_CACHE_GPU_DEVICE_LOCAL is read with mcenv::env_flag(..., true)")
# (e) the start line says which buffer type the blocks got
ex = rd("mc_exec.inl")
for word in (" gpu_block_buffer=device_local-if-it-fits(VRAM only, not host-visible, where the card keeps max(2048 MiB, 15 % of it) free after the first block and other programs' use, else the default buffer: Windows cannot move a VRAM-only buffer to shared memory, so on a full card it moves other GPU memory instead; one line at the first block says which; MOE_CACHE_GPU_DEVICE_LOCAL=0 turns it off, =1 skips the check)",
             " gpu_block_buffer=device_local(MOE_CACHE_GPU_DEVICE_LOCAL=1: VRAM only, no fit check)",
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
