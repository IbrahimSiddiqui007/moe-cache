"""The current-folder guard for llama.cpp children (Codex review cfc5c2fa #3, critics F2 / N1 / N3).

A GGML_BACKEND_DL build of llama.cpp scans its own folder AND, when that holds none, the current folder for ggml backend libraries and loads
every match; a library's start-up code then runs. A child started from a folder that ships such a library (a downloaded model folder can) would
run it. ggml loads only files named <prefix><backend>[-<variant>]<ext> with prefix `ggml-` on Windows and `libggml-` elsewhere, ext exactly
.dll / .so, backend one of BACKENDS (ggml-backend-reg.cpp, ggml_backend_load_best). Our own plugin (ggml-moe-cache*.dll, libggml-moe-cache.so)
and ggml-base are never loaded from there, so a Windows kit folder or a build folder is not refused.
"""
import os
import re
import sys

BACKENDS = ("blas", "zendnn", "cann", "cuda", "hip", "metal", "rpc", "sycl", "vulkan", "virtgpu", "opencl", "hexagon", "musa", "openvino", "cpu")


def _pattern(windows):
    pre, ext = (r"ggml-", r"\.dll") if windows else (r"libggml-", r"\.so")
    return re.compile(pre + "(?:" + "|".join(BACKENDS) + r")(?:-[^/\\]*)?" + ext + "$", re.I if windows else 0)


def cwd_backend_libs(server, cwd=None, windows=None):
    """The files of the current folder that ggml would load as backends, [] when it is the server's own folder."""
    win = (os.name == "nt") if windows is None else windows
    try:
        here = cwd or os.getcwd()
        if os.path.normcase(os.path.realpath(here)) == os.path.normcase(os.path.realpath(os.path.dirname(os.path.abspath(server)))):
            return []
        pat = _pattern(win)
        return sorted(n for n in os.listdir(here) if pat.match(n))
    except OSError:
        return []


def refuse_cwd_backends(server, cwd=None, windows=None):
    """Stop, in one plain line, a start from a folder that ships ggml backend libraries."""
    bad = cwd_backend_libs(server, cwd, windows)
    if bad:
        raise SystemExit(f"moe-cache: the current folder {cwd or os.getcwd()} holds ggml backend libraries ({', '.join(bad[:4])}), which llama.cpp loads from the current folder and "
                         "runs; nothing was started. Start moe-cache from another folder (cd out of this one)")


def tool_dir(tool):
    """The folder a no-path probe (--version, --help, --list-devices) starts in: the tool's own."""
    return os.path.dirname(os.path.abspath(tool))
