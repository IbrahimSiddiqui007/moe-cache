#!/usr/bin/env python3
"""DOCS-031 (bugrows, 2026-12-13): moe_cache.win_registry_env, the registry lookup of LLAMA_SERVER on Windows (user environment first, then the machine's, REG_EXPAND_SZ
expanded). llama_search_test replaces the function; this one runs the real function against a fake winreg module, so it also runs on Linux (WINDOWS is set for the test)."""
import os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1; print("FAIL:", what)

STORE = {}
class K:
    def __init__(self, v): self.v = v
    def __enter__(self): return self
    def __exit__(self, *a): return False
fake = types.ModuleType("winreg"); fake.HKEY_CURRENT_USER = "HKCU"; fake.HKEY_LOCAL_MACHINE = "HKLM"
def OpenKey(root, sub):
    if (root, sub) not in STORE:
        raise OSError("no key")
    return K(STORE[(root, sub)])
def QueryValueEx(k, name):
    if name not in k.v:
        raise FileNotFoundError(name)
    return (k.v[name], 1)
fake.OpenKey, fake.QueryValueEx = OpenKey, QueryValueEx
sys.modules["winreg"] = fake
USER = ("HKCU", "Environment"); MACH = ("HKLM", r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")

mc.WINDOWS = False
check(mc.win_registry_env("LLAMA_SERVER") == [], "off Windows: nothing")
mc.WINDOWS = True
os.environ["SYSTEMDRIVE_FOR_TEST"] = "C:"
STORE[USER] = {"LLAMA_SERVER": r"%SYSTEMDRIVE_FOR_TEST%\llama\llama-server.exe"}
STORE[MACH] = {"LLAMA_SERVER": r"D:\machine\llama-server.exe", "EMPTY": "   "}
r = mc.win_registry_env("LLAMA_SERVER")
check([w for w, _ in r] == ["the user environment (registry)", "the machine environment (registry)"], f"user first, then machine: {r}")
check(r[0][1] == r"C:\llama\llama-server.exe", f"REG_EXPAND_SZ expanded from the process environment: {r[0][1]}")
check(mc.win_registry_env("EMPTY") == [] and mc.win_registry_env("NOT_THERE") == [], "a blank value and a missing name give nothing")
del STORE[USER]
check(mc.win_registry_env("LLAMA_SERVER") == [("the machine environment (registry)", r"D:\machine\llama-server.exe")], "a missing user key (OSError) is skipped, the machine's still read")
check(mc.expand_win_vars(r"%NOPE_NOT_SET%\x") == r"%NOPE_NOT_SET%\x", "an unknown %NAME% stays as it is")
del sys.modules["winreg"]
real_import = __builtins__.__import__ if hasattr(__builtins__, "__import__") else None
print("registry_env_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
