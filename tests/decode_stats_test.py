#!/usr/bin/env python3
"""DECODE-830: the decode time split. The accounting lives in a new file of llama.cpp patch 0098; take it out of the patch, compile it with
tests/dstats_check.cpp (fake clock) and the plugin's src/mc_decode_stats.h, and run it. Needs g++ (skipped without it, except in CI)."""
import os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATCH = os.path.join(ROOT, "patches", "llama.cpp", "0098-decode-time-stats.patch")


def new_file(patch, name):
    out, inside = [], False
    for line in open(patch, encoding="utf-8"):
        if line.startswith("diff --git "):
            inside = line.rstrip().endswith("b/" + name)
        elif inside and line.startswith("+") and not line.startswith("+++"):
            out.append(line[1:])
    return "".join(out)


def main():
    header = new_file(PATCH, "ggml/src/ggml-dstats.h")
    assert "namespace ggml_dstats_ns" in header, "ggml-dstats.h not found in the patch"
    # every engine hook the numbers depend on is still in the patch
    text = open(PATCH, encoding="utf-8").read()
    for need in ("ggml_dstats_step(ubatch.n_seq_tokens == 1)", "mc_ds_ring.collect(ctx->device)", "mc_ds_scope mc_ds(ggml_dstats_ns::WAIT)", "MOE_CACHE_DECODE_STATS"):
        assert need in text, "patch 0098 lost: " + need
    if not shutil.which("g++") or os.name == "nt":
        assert not os.environ.get("CI") or os.name == "nt", "CI needs g++"
        print("decode_stats_test: skipped (no g++ here)")
        return 0
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "ggml-dstats.h"), "w", encoding="utf-8") as f:
            f.write(header)
        exe = os.path.join(d, "dstats_check")
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", d, "-I", os.path.join(ROOT, "src"), os.path.join(ROOT, "tests", "dstats_check.cpp"), "-o", exe, "-ldl"], check=True)
        subprocess.run([exe], check=True)
    print("decode_stats_test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
