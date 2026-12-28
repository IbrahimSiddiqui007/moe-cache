#!/usr/bin/env python3
"""DECODE-1402 counters (source-level, model-free): the sync / flush counters are counted only when a stats switch is on, the exit line needs MOE_CACHE_STATS, and the
stats JSON still carries every counter. The plugin cannot be run here (it needs ggml and a GPU), so this reads the sources: it fails when a gate is removed or a key is lost."""
import os
import re
import sys

HERE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
fails = 0


def check(ok, msg):
    global fails
    print(("  ok   " if ok else "  FAIL ") + msg)
    fails += 0 if ok else 1


def src(n):
    return open(os.path.join(HERE, "src", n), encoding="utf-8").read()


compute, exec_, io = src("mc_compute.inl"), src("mc_exec.inl"), src("mc_state_io.inl")
check(re.search(r"if \(S\(\)\.stats \|\| g_cnt_seg_times\) \{[^}]*S\(\)\.ext_sync_drains\.fetch_add", compute) is not None, "ext_sync_drains is counted only with MOE_CACHE_STATS or MOE_CACHE_SEG_TIMES")
check(re.search(r"if \(S\(\)\.stats\) \{[^}]*S\(\)\.flush_attempts\.fetch_add", exec_) is not None, "flush_attempts is counted only with MOE_CACHE_STATS")
check(len(re.findall(r"(?<![\w])ext_sync_drains\.fetch_add", compute)) == 1 and len(re.findall(r"(?<![\w])flush_attempts\.fetch_add", exec_)) == 1, "no second, ungated increment of either counter")
check("if (stats && (async_in || ext_sync_drains || flush_attempts || split_inputs_read))" in io, "the 'sync counters' exit line needs MOE_CACHE_STATS")
check("moe-cache: sync counters:" in io and "not counted (set MOE_CACHE_SEG_TIMES=1)" in io, "the exit line says what is and is not counted")
for key in ("ext_sync_drains", "ns_ext_sync_drains", "flush_attempts", "ns_flush_attempts_whole", "split_inputs_read", "sync_counters_timed", "ns_gpu_seg"):
    check('\\"%s\\"' % key in io, f"the stats JSON carries {key}")
check('(stats || g_cnt_seg_times ? std::to_string(ext_sync_drains.load()) : std::string("null"))' in io and '(stats ? std::to_string(flush_attempts.load()) : std::string("null"))' in io, "R17: an uncounted counter prints null in the stats JSON, not 0")
check('(g_cnt_seg_times ? std::to_string(ns_ext_sync_drains.load()) : std::string("null"))' in io and '(g_cnt_seg_times ? std::to_string(ns_flush_attempts.load()) : std::string("null"))' in io, "R17: the timed counters print null without MOE_CACHE_SEG_TIMES")
sys.exit(1 if fails else 0)
