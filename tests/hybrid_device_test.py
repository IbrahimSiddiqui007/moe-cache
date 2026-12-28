#!/usr/bin/env python3
"""--hybrid gets a GPU device even when the long-prompt GPU block is off, and nothing of the block turns on with it (rule 8).

Laptop 12-26 (RTX 4060, Inkling-2-Mini UD-IQ4_XS, MOE_CACHE_HYBRID=1024): the looped-model rule passes --no-op-offload, so gpu_min_tokens is 0, and the
plugin picked its GPU device only for the block: no device, no bank. This checks the source: the three device loops pick a device for hybrid too, a
--split-mode none start with no usable GPU at --main-gpu still gets none, and the block's own uses stay gated by gpu_min_tokens > 0 (the active line's
long_prompt_gpu / check / giveback words and the expert-sum claim), so a device picked only for hybrid changes no graph and claims no block.
"""
import os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
src = lambda f: open(os.path.join(here, "..", "src", f), encoding="utf-8").read()
st, ex, dv = src("mc_state.inl"), src("mc_exec.inl"), src("mc_device.inl")
fails = []
if 'const bool hybrid_dev = mcenv::hybrid_mib(njae_getenv("MOE_CACHE_HYBRID")) > 0;' not in st:
    fails.append("device selection does not read whether hybrid is asked")
if "auto want_dev = [&] { return gpu_min_tokens > 0 || (hybrid_dev && gpu_pick_why.empty()); };" not in st:
    fails.append("want_dev is not 'block on, or hybrid and no --split-mode none decision'")
for pat, what in ((r'if \(sa\.split_mode == "none" && want_dev\(\) && !sa\.device_none\)', "the --split-mode none pick"),
                  (r"for \(size_t k = 0; k < sa\.devices\.size\(\) && want_dev\(\) && !gpu_dev; k\+\+\)", "the --device list loop"),
                  (r"for \(size_t i = 0; i < ggml_backend_dev_count\(\) && want_dev\(\) && !sa\.device_none && sa\.devices\.empty\(\) && gpu_pick_why\.empty\(\); i\+\+\)", "the default loop")):
    if not re.search(pat, st):
        fails.append(what + " does not use want_dev()")
if re.search(r"gpu_min_tokens > 0 && !gpu_dev; k\+\+|ggml_backend_dev_count\(\) && gpu_min_tokens > 0", st):
    fails.append("a device loop still picks a device only for the block")
if "if (s.gpu_dev && s.gpu_min_tokens > 0) {          // LAUNCHER-1806" not in ex:
    fails.append("the active line's long_prompt_gpu=on no longer needs the block on")
if "if (s.gpu_dev && s.gpu_min_tokens > 0) {        // LAUNCHER-1462" not in ex:
    fails.append("the active line's block check / giveback words no longer need the block on")
if "S().gpu_dev != nullptr && S().gpu_min_tokens > 0," not in dv:
    fails.append("the expert-sum claim (PATCH-127) no longer needs the block on")
if "if (s.gpu_dev && s.gpu_min_tokens > 0) {          // critic 6389dfa9 F2" not in ex:
    fails.append("the gpu_memory=shared block-copy word no longer needs the block on")
if 'mcenv::is_on(v) && gpu_dev && gpu_min_tokens > 0) {' not in st:
    fails.append("the second card (NJAE_GPU_DEV2) is picked without the block")
if "auto igpu_ok = [&] { return gpu_min_tokens > 0; };" not in st or st.count("igpu_ok()") < 3:
    fails.append("an integrated GPU can be picked for the bank alone (block off)")
for f in fails:
    print("FAIL:", f)
print("ok" if not fails else "FAILED", len(fails))
sys.exit(1 if fails else 0)
