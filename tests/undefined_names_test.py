#!/usr/bin/env python3
"""A name used inside a function of bin/moe_cache.py that is neither local, nor a parameter, nor defined at module level, nor a builtin would raise NameError only
on the path that reaches it. ENGINE-029 moves code into stage functions; this finds a variable that was left behind in the old function, on every path, without
running them. No pyflakes needed: the compiler's symbol table tells which names a function takes from outside.   python3 tests/undefined_names_test.py"""
import builtins, os, symtable, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bad = []
for rel in ("bin/moe_cache.py", "bin/moe_cache_connect.py", "bin/moe_cache_subcmds.py", "bin/moe_cache_draft.py", "bin/moe_cache_probe_util.py", "bin/moe_cache_ui.py", "bin/moe_cache_on_demand.py", "bin/moe_cache_launch.py"):
    path = os.path.join(HERE, rel)
    # CLEANUP-1697, CLEANUP-1709: moe_cache.py and a split module run their include files in their globals: check the spliced whole as one namespace
    sys.path.insert(0, os.path.join(HERE, "tests"))
    import launcher_src
    src = launcher_src.read_bin(os.path.basename(rel))
    top = symtable.symtable(src, path, "exec")
    module_names = set(top.get_identifiers()) | set(dir(builtins)) | {"__file__", "__name__", "__doc__"}
    def walk(t):
        for c in t.get_children():
            if c.get_type() == "function" or c.get_type() == "class":
                if c.get_type() == "function":
                    for s in c.get_symbols():
                        if s.is_global() and s.is_referenced() and s.get_name() not in module_names:
                            bad.append(f"{rel}: {c.get_name()}() uses '{s.get_name()}', which is not defined anywhere it can see")
                walk(c)
    walk(top)
# CLEANUP-812: the extracted modules read launcher names as _mc.NAME (attribute access, which the symbol table cannot see): each one must exist in moe_cache
import ast  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as _mc  # noqa: E402
_mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
for rel in ("bin/moe_cache_subcmds.py", "bin/moe_cache_connect.py", "bin/moe_cache_draft.py"):
    tree = ast.parse(launcher_src.read_bin(os.path.basename(rel)))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "_mc" and isinstance(n.ctx, ast.Load) and not hasattr(_mc, n.attr):
            bad.append(f"{rel}:{n.lineno}: _mc.{n.attr} does not exist in moe_cache")
for b in bad:
    print("  FAIL " + b)
print(("  ok   " if not bad else "  FAIL ") + "no function uses a name that does not exist (bin/moe_cache*.py), and every _mc.NAME of the extracted modules exists")
sys.exit(1 if bad else 0)
