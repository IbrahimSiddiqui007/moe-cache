#!/usr/bin/env python3
"""TEST-698 (bugrows, 2026-12-13): wiring test for the off-by-default switches that had no test at all, and for the Windows crash reporter.
Like tests/guard_wiring_test.py it reads the real sources, so it cannot run the Windows handler or a GPU fault; what it proves is that
  1. each of these 16 switches is read through mcenv::env_on(), the plugin's one switch parser (unset, blank, 0 / off / false / no = off; LAUNCHER-1464), never through a bare
     getenv(...) != nullptr, which would turn MOE_CACHE_X=0 ON, and that configuration.md lists it as off by default;
  2. MOE_CACHE_TRACE_IDS (a file path: read only through plat::env_utf8, off when unset) and MOE_CACHE_FAULT_EVERY only fires for N > 0 (atoi; unset, 0 and text are off) and the injected failure sits at the read path's one job point;
  3. the Windows crash reporter is installed only when the cache is on, passes every exception on unchanged (the vectored handler returns EXCEPTION_CONTINUE_SEARCH, the unhandled
     filter chains the previous filter), is taken down with the state (WINDOWS-081), writes with WriteFile (no stdio in a crashing thread) and reports only the first crash;
  4. MOE_CACHE_POLICY=classlru is read once, defaults to the plain LRU and the class lists are used only when it is on.
Each check is proved able to fail: the same deletion is applied to an in-memory copy and must be reported.
   python3 tests/switch_wiring_test.py"""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def read(rel):
    return open(os.path.join(HERE, rel), encoding="utf-8").read()
def code(t):
    return re.sub(r"//[^\n]*", "", t)

SWITCHES = ["E1_TIMES", "EXEC_FUSE_ANY", "EXEC_TIMES", "GPU_BALANCE", "GPU_ENSURE_STATS", "GPU_EVENTS", "GPU_INTERLEAVE", "GPU_OVERLAP", "GPU_RB_ROWS", "GPU_RES_FIRST",
            "GPU_SHARE_UP", "GPU_SPLIT_ADAPT", "HYBRID_COMPACT", "TRACE", "TRACE_PROMPT", "VRAM_LINE"]

def src_all():
    out = {}
    for d in ("src",):
        for f in sorted(os.listdir(os.path.join(HERE, d))):
            if f.endswith((".inl", ".h", ".cpp")):
                out[f"{d}/{f}"] = code(read(f"{d}/{f}"))
    return out

def check_switches(srcs, doc):
    p = []
    for n in SWITCHES:
        name = f"MOE_CACHE_{n}"
        reads = [(f, m.start()) for f, t in srcs.items() for m in re.finditer(r'"%s"' % name, t)]
        if not reads:
            p.append(f"{name} is not read anywhere any more")
            continue
        for f, i in reads:
            line = srcs[f][srcs[f].rfind("\n", 0, i) + 1: srcs[f].find("\n", i)]
            if "env_on(" not in line and "{ \"%s\"" % name not in line:          # the table row in mc_exec.inl lists the name with its default (false)
                p.append(f"{name} in {f} is not read through mcenv::env_on: {line.strip()[:100]}")
        if not re.search(r"\|\s*`%s(=[^`]*)?`[^|]*\|[^|]*\|\s*(off|0)\b" % name.replace("MOE_CACHE_", "NJAE_"), doc):      # the doc names it NJAE_X (RELEASE-1853); the code still reads MOE_CACHE_X
            p.append(f"{name}: docs/reference/configuration.md does not list it as off by default")
    return p

def check_fault_every(state, io):
    p = []
    if not re.search(r'if \(plat::env_utf8\("MOE_CACHE_TRACE_IDS", trace_path\)\)', state):
        p.append("NJAE_TRACE_IDS is no longer read only when set (plat::env_utf8)")
    if not re.search(r'getenv\("MOE_CACHE_FAULT_EVERY"\)\)\s*\{\s*fault_every = atoi\(v\);', state):
        p.append("NJAE_FAULT_EVERY is no longer read as fault_every = atoi(v)")
    if "fault_every > 0 &&" not in io or "% (uint64_t) fault_every" not in io:
        p.append("the read path no longer fires only for fault_every > 0, every Nth read")
    return p

def check_crash(state):
    p = []
    c = code(state)
    if not re.search(r"if \(cache_on\) \{\s*install_crash_report\(this\);", c):
        p.append("install_crash_report is no longer called only when the cache is on")
    veh = re.search(r"LONG WINAPI crash_veh\(.*?\n\}", c, re.S)
    if not veh or "crash_report(ep, true)" not in veh.group(0) or "return EXCEPTION_CONTINUE_SEARCH;" not in veh.group(0):
        p.append("the vectored handler no longer reports (experts only) and passes the exception on")
    flt = re.search(r"LONG WINAPI crash_filter\(.*?\n\}", c, re.S)
    if not flt or "crash_report(ep, false)" not in flt.group(0) or "g_prev_filter(ep)" not in flt.group(0):
        p.append("the unhandled-exception filter no longer chains the previous filter")
    rem = re.search(r"void remove_crash_report\(\) \{.*?\n\}", c, re.S)
    if not rem or "g_crash_state = nullptr" not in rem.group(0) or "RemoveVectoredExceptionHandler" not in rem.group(0) or "SetUnhandledExceptionFilter(g_prev_filter)" not in rem.group(0):
        p.append("remove_crash_report no longer takes the handlers down with the state (WINDOWS-081)")
    rep = re.search(r"bool crash_report\(.*?\n\}", c, re.S)
    if not rep or "g_crash_said.exchange(1)" not in rep.group(0) or "WriteFile(GetStdHandle(STD_ERROR_HANDLE)" not in rep.group(0) or "njae: crash: access violation" not in rep.group(0):
        p.append("crash_report no longer says only the first crash, with WriteFile, in the documented words")
    if "remove_crash_report();" not in c:
        p.append("remove_crash_report is never called")
    return p

def check_classlru(state_all):
    p = []
    pol, lru = state_all["src/mc_state_policy.h"], state_all["src/mc_state_lru.inl"]
    if not re.search(r"bool\s+classlru\s*=\s*false;", pol):
        p.append("classlru no longer defaults to false (the plain LRU)")
    if "if (classlru) {" not in lru:
        p.append("the class lists are no longer used only when classlru is on")
    if not any('"MOE_CACHE_POLICY"' in t for t in state_all.values()):
        p.append("NJAE_POLICY is not read any more")
    return p

srcs = src_all()
doc = read("docs/reference/configuration.md")
fails = 0
def expect_ok(name, problems):
    global fails
    if problems:
        fails += 1
        print("FAIL:", name, problems)
    else:
        print("  ok  ", name)
def expect_fail(name, problems):
    global fails
    if not problems:
        fails += 1
        print("FAIL (the check cannot fail):", name)
    else:
        print("  ok  ", name, "- fails when broken")

expect_ok("15 switches: read through env_on and documented off", check_switches(srcs, doc))
expect_ok("MOE_CACHE_FAULT_EVERY", check_fault_every(srcs["src/mc_state.inl"], srcs["src/mc_state_io.inl"]))
expect_ok("Windows crash reporter", check_crash(read("src/mc_state.inl")))
expect_ok("MOE_CACHE_POLICY=classlru", check_classlru(srcs))

# the same checks on broken copies must complain
bad = dict(srcs); bad["src/mc_backend.inl"] = srcs["src/mc_backend.inl"].replace('mcenv::env_on("MOE_CACHE_GPU_BALANCE")', 'getenv("MOE_CACHE_GPU_BALANCE") != nullptr')
expect_fail("GPU_BALANCE read by a bare getenv", check_switches(bad, doc))
expect_fail("a switch documented as on", check_switches(srcs, doc.replace("`MOE_CACHE_GPU_EVENTS`", "`MOE_CACHE_GPU_EVENTS_X`")))
expect_fail("FAULT_EVERY fires for any value", check_fault_every(srcs["src/mc_state.inl"], srcs["src/mc_state_io.inl"].replace("fault_every > 0 &&", "")))
st = read("src/mc_state.inl")
expect_fail("crash veh swallows the exception", check_crash(st.replace("crash_report(ep, true);\n    return EXCEPTION_CONTINUE_SEARCH;", "crash_report(ep, true);\n    return EXCEPTION_CONTINUE_EXECUTION;")))
expect_fail("crash filter drops the previous filter", check_crash(st.replace("return g_prev_filter ? g_prev_filter(ep) : EXCEPTION_CONTINUE_SEARCH;", "return EXCEPTION_CONTINUE_SEARCH;")))
expect_fail("crash handlers stay after unload", check_crash(st.replace("RemoveVectoredExceptionHandler(g_crash_veh);", "")))
expect_fail("crash reporter installed without the cache", check_crash(st.replace("if (cache_on) {\n            install_crash_report(this);", "if (true) {\n            install_crash_report(this);")))
bad2 = dict(srcs); bad2["src/mc_state_policy.h"] = srcs["src/mc_state_policy.h"].replace("bool   classlru = false;", "bool   classlru = true;")
expect_fail("classlru on by default", check_classlru(bad2))

print("switch_wiring_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
