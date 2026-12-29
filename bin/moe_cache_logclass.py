"""What a server log line is, for the control page and its Monitor view (TOOLS-1419: they had a rule each, and a line the page raised as a warning could be
plain "info" in the Monitor). No imports from the rest of njae, so both can use it.

  is_warning(line)           the page lifts this line out of the log
  classify(line, starting)   (source, level) for the Monitor; a lifted line is never "info"
  the PHRASE_* texts         parts of the launcher's own lines that the page and the Monitor read; tests/slow_path_test.py checks the launcher still prints them
"""
import re

# lines the page lifts out of the log: the launcher's and the plugin's warnings (e.g. the cache shrank because llama-server grew), the plugin
# disabling itself, and why llama-server stopped
PAGE_WARN_RE = re.compile(r"(?i)(?:moe-cache|njae): (warning|.*plugin disabled|.*refus|llama-server (exited|was stopped))|^WARNING|^error: |\binvalid argument\b")
# llama-server's own warnings that only repeat what the plan already says (a CPU-only machine: "no usable GPU found, --gpu-layers ... ignored")
NOT_WARN_RE = re.compile(r"(?i)no usable GPU found")

LLAMA_RE = re.compile(r"^(?:[\d.]+ [A-Z] |srv |slot |llama_|load_tensors|print_info|main:|common_|ggml_|sched|clip_|build:|system info|init:|prompt eval|eval time|total time|request:|que |set_|update_slots|Device |[a-z_]+: )")
LEVEL_RE = re.compile(r"^[\d.]+ ([A-Z]) ")
ERR_RE = re.compile(r"(?i)\b(error|failed|exception|fatal|abort|cannot|bad alloc)")
WARN_WORDS_RE = re.compile(r"(?i)\b(warn|warning|refus|disabled|fallback|stall|slow|low memory|out of memory)\b")

STATS_PREFIX = "moe-cache-stats "                       # the plugin's one-line JSON counters
PHRASE_READY_URL = "web UI and API will be at"          # the launcher's last line before llama-server: planning is over
PHRASE_WARM = "njae: warm session:"
PHRASE_STOCK_ASKED = "--stock: running stock llama-server"
PHRASE_STOCK = "running stock llama-server"
PHRASE_FITS_PARTIAL = "the model fits in memory but some layers keep their experts on the CPU"
PHRASE_CACHED_LAYERS = "stay on the CPU and are managed by the cache"
PHRASE_ALL_GPU = "all experts fit in your GPU memory"
PHRASE_PLACED_CPU = "the experts placed on the CPU side by -ot are managed by the cache"      # the same line with an -ot rule (yours or the launcher's own)
PHRASE_MTP = "njae: MTP on:"


def is_warning(line):
    return bool(PAGE_WARN_RE.search(line)) and not NOT_WARN_RE.search(line)


OLD = "moe-cache"      # RELEASE-1853: the plugin prefix of kits before v0.4.0 (a bare word, so the rename tool leaves it)


def classify(line, starting):
    """(source, level) of a log line. starting: the launcher is still deciding (before its PHRASE_READY_URL line)."""
    if line.startswith("ui:"):
        src = "ui"
    elif line.startswith((OLD + ":", OLD + " ", "njae:", "njae ")):
        src = "launcher" if starting else "plugin"
    elif LLAMA_RE.match(line):
        src = "llama"
    else:
        src = "llama" if not starting else "launcher"
    level = "error" if ERR_RE.search(line) and not line.startswith((OLD + ": ", "njae: ")) else "warn" if WARN_WORDS_RE.search(line) else "info"
    if line.startswith((OLD + ": warning", "njae: warning")) or line.startswith("WARNING"):
        level = "warn"
    m = LEVEL_RE.match(line)            # llama-server's own level letter after its clock: W / E
    if m and m.group(1) == "E" or line.startswith("error:"):
        level = "error"
    elif m and m.group(1) == "W":
        level = "warn"
    if level == "info" and is_warning(line):
        level = "warn"
    return src, level
