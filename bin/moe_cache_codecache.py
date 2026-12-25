# moe_cache_codecache: the code object of a launcher source file, with Python's own .pyc cache (CLEANUP-1697 includes, LAUNCHER-1696 entry runner).
import importlib.machinery, os, sys


def _pycache_writable(path):
    d = os.path.join(os.path.dirname(path), "__pycache__")
    try:
        os.makedirs(d, exist_ok=True)
        return os.access(d, os.W_OK)
    except OSError:
        return False


def _code_of(path, stem):
    """The compiled code of the file at the absolute path, cached as __pycache__/<stem>.cpython-XY.pyc (Python validates it);
    when bin/__pycache__ is not writable, sys.pycache_prefix is set to the user cache folder first. That setting is process-wide: every later import
    of the process caches its .pyc there too (critic N1 on 015ca60f). co_filename is the real path."""
    path = os.path.abspath(path)
    if sys.pycache_prefix is None and not sys.dont_write_bytecode and not _pycache_writable(path):
        base = os.environ.get("XDG_CACHE_HOME") or (os.environ.get("LOCALAPPDATA") if os.name == "nt" else None) or os.path.join(os.path.expanduser("~"), ".cache")
        sys.pycache_prefix = os.path.join(base, "moe-cache", "pycache")
    return importlib.machinery.SourceFileLoader(stem, path).get_code(stem)
