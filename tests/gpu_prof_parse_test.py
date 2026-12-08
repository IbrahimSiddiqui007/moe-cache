#!/usr/bin/env python3
"""tools/gpu_prof_parse.py on a hand-written log (concurrent perf logger with patch 0099)."""
import contextlib
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import gpu_prof_parse as p  # noqa: E402

MM = "MUL_MAT_VEC q4_K m=8 n=1 k=8"
ATTN = "FLASH_ATTN_EXT dst(8,1,1,1),  q(8,1,1,1),  k(8,16,1,1),  v(8,16,1,1),  m(16,1,1,1)"


def block(graphs, outputs, rows, gpu, idle, entries, end=True):
    out = f"----------------\nVulkan Timings:\nGraphs: {graphs}, with logits: {outputs}, rows: {rows}, GPU time: {gpu} us, "
    out += f"GPU idle between graphs: {idle} us\n"
    out += "".join(f"{n}: {c} x {us / c} us = {us} us{' (12.5 GFLOPS/s)' if n.startswith('MUL') else ''}\n" for n, c, us in entries)
    return out + ("Total time: 1 us.\n" if end else "")


LOG = (
    "llama_model_loader: unrelated line: 3 x things\n"
    + block(1, 1, 512, 9000, 0, [(MM, 1, 9000)])
    + block(4, 2, 1, 2000, 100, [(f"{MM}, {MM}", 4, 800), (ATTN, 2, 400), ("ADD (8,1,1,1), MUL (8,1,1,1)", 2, 600),
                                 ("(between command buffers)", 2, 200)])
    + block(4, 2, 1, 2000, 100, [(f"{MM}, {MM}", 4, 2000)])
    + block(4, 2, 1, 5000, 0, [(MM, 1, 5000)], end=False)
)


def run(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = p.main(list(args))
    return rc, out.getvalue()


def main():
    assert p.group_class(f"{MM}, {MM}") == "MUL_MAT_VEC"
    assert p.group_class(ATTN) == "FLASH_ATTN_EXT"          # its commas do not make it mixed
    assert p.group_class("ADD (8,1,1,1), MUL (8,1,1,1)") == "mixed: ADD+MUL"
    assert p.group_class("RMS_NORM(8,1,1,1), SILU") == "mixed: RMS_NORM+SILU"
    assert p.group_class("MUL_MAT_ID_ADD_ID MUL_MAT_ID_VEC q4_K m=8 n=1 k=8 n_expert=4") == "MUL_MAT_ID_ADD_ID"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "server.log")
        with open(path, "w") as f:
            f.write(LOG)
        rc, out = run(path)
        assert rc == 0, out
        assert "1 block(s) without an end line" in out, out
        assert "decode blocks: 2; graphs: 8; with logits: 4" in out, out
        assert "GPU time per token: 1.000 ms" in out, out
        assert "more than one op type: 15.0 %" in out, out     # 600 of 4000
        rc, out = run(path, "--prompt")
        assert rc == 0 and "prompt blocks: 1;" in out, out
        rc, out = run(path, "--skip", "2")
        assert rc == 1 and "no decode blocks" in out, out
    print("OK gpu_prof_parse_test")


if __name__ == "__main__":
    main()
