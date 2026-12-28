"""moe_cache_syspath (LAUNCHER-1906): the one way our code puts one of its folders (bin/, planner/, tools/) on sys.path inside a function.

path_first(folder) puts the folder FIRST and keeps one entry of it. Two old forms are both wrong when they run more than once or under a host that
has its current folder ahead of ours (sys.path = ['', bin, ...], as `python -c` gives):
  sys.path.insert(0, X) on every call      a long-lived launcher's sys.path grows one entry per call (compact-1 note on LAUNCHER-1903)
  insert(0, X) only when X is absent      X present but behind the cwd stays behind it, so a same-named module planted in the cwd wins (LAUNCHER-1903)
Module-level code that must reach this file first (a module's own folder at import time) keeps a plain sys.path.insert(0, X): it runs once per
process. planner/ code cannot import this file before bin/ is on the path, so its few function-level sites carry the same line inline, each marked
"syspath-raw:". tests/security_test.py section 7 holds all of it."""
import sys


def path_first(folder):
    """Put folder first on sys.path with no other entry of it; returns folder."""
    sys.path[:] = [folder] + [e for e in sys.path if e != folder]
    return folder
