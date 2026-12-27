"""The current-folder guard for llama.cpp children (Codex review cfc5c2fa #3, critics F2 / N1 / N3).

A GGML_BACKEND_DL build of llama.cpp scans BOTH its own folder and the current folder for ggml backend libraries (<prefix><backend>-*<ext>, every
time; only the plain <prefix><backend><ext> fallback is "when none was found") and loads every match; a library's start-up code then runs. A child started from a folder that ships such a library (a downloaded model folder can) would
run it. ggml loads only files named <prefix><backend>[-<variant>]<ext> with prefix `ggml-` on Windows and `libggml-` elsewhere, ext exactly
.dll / .so, backend one of BACKENDS (ggml_backend_load_all_from_path in ggml-backend-reg.cpp; the list is that of the pin 223a76a1f, b13565, and tests/cwd_guard_test.py
checks it against the pinned tree in CI: LLAMA_SRC=llama.cpp). Our own plugin (ggml-moe-cache*.dll, libggml-moe-cache.so)
and ggml-base are never loaded from there, so a Windows kit folder or a build folder is not refused.
"""
import os
import re
import shutil
import sys

BACKENDS = ("blas", "zendnn", "zdnn", "cann", "cuda", "hip", "hrx", "metal", "rpc", "sycl", "vulkan", "virtgpu", "opencl", "hexagon", "musa", "openvino", "cpu")


def _pattern(windows):
    pre, ext = (r"ggml-", r"\.dll") if windows else (r"libggml-", r"\.so")
    return re.compile(pre + "(?:" + "|".join(BACKENDS) + r")(?:-[^/\\]*)?" + ext + "$", re.I if windows else 0)


def resolve_program(server):
    """The file the OS will start for this name: a bare name is looked up on the PATH (never in the current folder), a path is made absolute. None when it cannot be found."""
    if os.sep in server or (os.altsep and os.altsep in server):
        return os.path.abspath(server)
    return shutil.which(server)


def cwd_backend_libs(server, cwd=None, windows=None):
    """The files of the current folder that ggml would load as backends, [] when it is the server's own folder (the folder of the program as given, or of what a link resolves to:
    ggml reads its own folder from the real executable). A program that cannot be found is not exempt."""
    win = (os.name == "nt") if windows is None else windows
    try:
        here = os.path.normcase(os.path.realpath(cwd or os.getcwd()))
        exe = resolve_program(server)
        if exe and here in {os.path.normcase(os.path.realpath(os.path.dirname(exe))), os.path.normcase(os.path.dirname(os.path.realpath(exe)))}:
            return []
        pat = _pattern(win)
        return sorted(n for n in os.listdir(cwd or os.getcwd()) if pat.match(n))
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
    return os.path.dirname(resolve_program(tool) or os.path.abspath(tool))


def probe_prog(tool):
    """The program a no-path probe starts: the resolved file, because a probe runs in the tool's own folder and a relative path would then be looked up there (critic P2)."""
    return resolve_program(tool) or tool
