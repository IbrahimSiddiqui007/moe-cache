"""Self-contained probe, compatibility, and hardware diagnostic helpers used by bin/moe_cache.py.

Kept free of bin/moe_cache.py imports so unit tests and tools can import it directly without pulling the whole launcher."""

import glob
import os
import re

PROBE_CACHE_NAME = "probe-cache.json"
PROBE_CACHE_KEEP = 8
PROBE_HELP_MIN_LEN = 200
DESKTOP_VRAM_WARN_MIB = 768

_BIN_MAGIC = (b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe")
_STATIC_MIN_BYTES = 512 * 1024
_MODEL_COMPAT_CACHE = {}

VK_DEVICE_RE = re.compile(r"ggml_vulkan: (\d+) = (.+?) \(")
_LDD_LIBLLAMA_RE = re.compile(r"^\s*libllama(?:\.so(?:\.\d+)*)?\s*=>\s*(\S+)", re.M)


def help_cacheable(text):
    """LAUNCHER-1615: real `llama-server --help` output is long and includes core flags like --ctx-size;
    tiny stub strings (e.g. '--fit-target ') must never be cached or trusted."""
    return isinstance(text, str) and len(text) >= PROBE_HELP_MIN_LEN and ("--ctx-size" in text or "-c, --ctx-size" in text)


class FailedHelp(str):
    """The partial output of a `--help` run that exited nonzero: usable as text, never trusted for a decision:
    it contains no flag name (critic 86226883 L1)."""
    def __contains__(self, item):
        return False


def server_ggml_dir(deps):
    """Directory (real path) of the libggml-base that ldd output `deps` says llama-server uses; None when ldd shows none."""
    for line in deps.splitlines():
        if "libggml-base" in line and "=>" in line:
            parts = line.split("=>")[1].split()
            if parts and parts[0].startswith("/"):
                return os.path.dirname(os.path.realpath(parts[0]))
    return None


def note_backend_line(text, seen):
    """A server log line: the Vulkan devices it lists (seen["vk_devs"], seen["vk_by_idx"]) and whether the CUDA backend started (seen["cuda"])."""
    m = VK_DEVICE_RE.search(text)
    if m:
        seen.setdefault("vk_devs", []).append(m.group(2))
        seen.setdefault("vk_by_idx", {})[int(m.group(1))] = m.group(2)
    elif "ggml_cuda_init" in text:
        seen["cuda"] = True


def _selected_vk_devs(seen):
    """LAUNCHER-1630 (critic_a2967d15397e M1): when the server ran with --device VulkanN, judge by that selected device rather than every enumerated Vulkan device."""
    devs = seen.get("vk_devs") or []
    sel = (seen.get("vk_device") or "").strip()
    by_idx = seen.get("vk_by_idx") or {}
    if sel and by_idx:
        picked = []
        for tok in sel.split(","):
            m = re.fullmatch(r"Vulkan(\d+)", tok.strip(), re.I)
            if not m or int(m.group(1)) not in by_idx:
                return devs
            picked.append(by_idx[int(m.group(1))])
        if picked:
            return picked
    return devs


def nvidia_exit_crash_line(seen, driver):
    """LAUNCHER-1630: the one line for the NVIDIA Linux driver's crash at exit, or None. It is said only for what was seen (ASan, 12-22): driver 620.x, the Vulkan backend,
    with the running Vulkan device(s) NVIDIA (an AMD or Intel card running, CUDA or a CPU-only run: the crash is reported as before). It also says whether the plugin's profile was written."""
    devs = _selected_vk_devs(seen)
    if not (driver and driver.startswith("620.") and devs and not seen.get("cuda") and all("nvidia" in d.lower() for d in devs)):
        return None
    prof = seen.get("profile")
    tail = (" The cache profile was saved." if prof[1] is not None and prof[1] != prof[0] else
            " The cache profile was NOT saved (the driver crash came first); the cache learns again from the next start.") if prof else ""
    return (f"moe-cache: llama-server crashed while shutting down after your stop. This is the known crash of the NVIDIA Linux driver at exit (seen with 620.85.02 on Vulkan; yours is {driver}): "
            f"it is in the driver, not in moe-cache or llama.cpp, and the answers were not affected.{tail} If you see this on another driver, please report it.")


def nvidia_driver_version(path="/proc/driver/nvidia/version"):
    """The NVIDIA kernel driver's version on Linux ("620.85.02"), or None (no NVIDIA driver, or unreadable)."""
    try:
        m = re.search(r"\b(\d{3}\.\d+(?:\.\d+)?)\b", open(path, encoding="utf-8", errors="replace").read())
        return m.group(1) if m else None
    except OSError:
        return None


def desktop_vram_warning(name, free_mib, total_mib):
    """MULTIGPU-1120: actionable notice when other apps (browser/desktop/compositor) hold >= 768 MiB of the GPU's VRAM.
    Returns a plain notice string or None when free/total are missing or usage is small."""
    if not (name and total_mib and free_mib is not None and 0 < free_mib <= total_mib):
        return None
    used_mib = total_mib - free_mib
    if used_mib < DESKTOP_VRAM_WARN_MIB:
        return None
    return (f"{used_mib / 1024:.2f} GiB of {name}'s {total_mib / 1024:.2f} GiB VRAM is held by other apps (browser/desktop); "
            f"closing GPU-accelerated apps or moving browsers to the iGPU frees that room for model layers or KV cache")


def _is_compiled_binary(path):
    try:
        with open(path, "rb") as f:
            head = f.read(4)
        return any(head.startswith(m) for m in _BIN_MAGIC)
    except OSError:
        return False


def llama_vocab_binaries(ls, ldd_text=""):
    """Compiled binary paths holding llama.cpp's architecture and pre-tokenizer tables for `ls`
    (libllama.so / llama.dll / libllama*.dylib, or a statically linked llama-server >= 512 KiB).
    Returns [] for scripts or unreadable paths so fake test servers are never rejected."""
    if not ls or not os.path.isfile(ls):
        return []
    out = []
    for m in _LDD_LIBLLAMA_RE.finditer(ldd_text or ""):
        p = m.group(1)
        if os.path.isfile(p):
            rp = os.path.realpath(p)
            if rp not in out and _is_compiled_binary(rp):
                out.append(rp)
    try:
        rls = os.path.realpath(ls)
        d = os.path.dirname(rls)
        for pat in ("llama.dll", "libllama.so*", "libllama*.dylib"):
            for cand in sorted(glob.glob(os.path.join(d, pat))):
                base = os.path.basename(cand)
                if base.startswith(("libllama-common", "libllama-server")):
                    continue
                if os.path.isfile(cand):
                    rp = os.path.realpath(cand)
                    if rp not in out and _is_compiled_binary(rp):
                        out.append(rp)
        if not out and _is_compiled_binary(rls) and os.path.getsize(rls) >= _STATIC_MIN_BYTES:
            out.append(rls)
    except OSError:
        pass
    return out


def server_missing_model_features(ls, arch, pretok, ldd_fn=None):
    """LAUNCHER-1618: check whether `ls` (via its libllama binary) contains the C string literals for
    the model's `general.architecture` (`arch`) and `tokenizer.ggml.pre` (`pretok`).
    Uses a tail-merge-safe necessary condition (`tok + NUL` in .rodata, anchored by `b"llama\\x00"`):
    returns None when `ls` cannot be inspected (scripts, stubs, packed binaries), [] when supported,
    or a list of missing feature descriptions (e.g. ["pre-tokenizer 'qwen4'"])."""
    arch = (arch or "").strip()
    pretok = (pretok or "").strip()
    if pretok == "default":
        pretok = ""
    if not arch and not pretok:
        return []
    bins = llama_vocab_binaries(ls, ldd_fn(ls) if ldd_fn else "")
    if not bins:
        return None

    def identity(path):
        st = os.stat(path)
        return os.path.realpath(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    markers = [("llama", None), (arch, f"architecture '{arch}'"), (pretok, f"pre-tokenizer '{pretok}'")]
    try:
        key = (identity(ls), tuple(map(identity, bins)), arch, pretok)
        pending = [(value.encode("ascii") + b"\0", label) for value, label in markers if value]
    except (OSError, UnicodeEncodeError):
        return None
    cached = _MODEL_COMPAT_CACHE.get(key)
    if cached is not None:
        return list(cached)
    overlap = max(len(token) for token, _ in pending) - 1
    for path in bins:
        tail = b""
        try:
            with open(path, "rb") as f:
                while pending:
                    chunk = f.read(256 * 1024)
                    if not chunk:
                        break
                    block = tail + chunk
                    pending = [(token, label) for token, label in pending if token not in block]
                    tail = block[-overlap:]
        except OSError:
            return None
        if not pending:
            break
    missing = [label for _, label in pending]
    if None in missing:
        return None
    if len(_MODEL_COMPAT_CACHE) >= 128:
        _MODEL_COMPAT_CACHE.clear()
    _MODEL_COMPAT_CACHE[key] = tuple(missing)
    return missing
