#!/usr/bin/env python3
"""moe_cache_record.py: the one benchmark record (docs/reference/benchmark-template.md, docs/reference/bench-record.schema.json). Linux and Windows; standard library only.

  collect   machine, software and model facts as JSON (no run)               python3 bin/moe_cache_record.py collect --model M.gguf --llama-server LS
  monitor   watch a running llama-server (--pid N) or run a command (-- CMD) and sample VRAM, process RAM, available RAM (MemAvailable / ullAvailPhys, not MemFree) and CPU until it ends
  assemble  build the full record from the facts, the runs a harness measured and the protocol
  validate  check a record against the schema (required fields present, every value a number / text or "not recorded")
  ingest, claim, board, lint, replay   runs, claims and the board of benchmarks/ (bin/moe_cache_claims.py)
  card      print the record as the benchmark card's four detail lines, a table row, a RESULTS section or an issue body (--as env: the working-desktop line)
  env-from-gtm   the environment block (RAM and VRAM of the whole machine) from a bench run's .gtm.jsonl

A value that could not be read is written "not recorded" (NR), never guessed. bench-report (bin/moe_cache_bench.py) uses the Sampler and the record
builder, so its report carries the same fields. The OS-specific readers are small probes (LinuxProbe, WindowsProbe) that tests drive with fake files
and fake command output (tests/bench_record_test.py)."""
import argparse, csv, datetime, decimal, glob, hashlib, io, json, os, platform, re, shutil, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))) if sys.path[:1] != [os.path.dirname(os.path.abspath(__file__))] else None   # loaded by path from any folder (critic N2 on 495f88be); its own folder FIRST, even when a host has the cwd ahead (critic N1 on a57ac98b)
from moe_cache_codecache import _code_of  # noqa: E402  (CLEANUP-1709: include files bin/mcmod_record_<area>.py run into these globals)
from moe_cache_syspath import path_first  # noqa: E402  (LAUNCHER-1906: used by the includes)
_INC_DIR = os.path.dirname(os.path.realpath(__file__))   # realpath: a module reached through a file symlink finds its includes

NR = "not recorded"
exec(_code_of(os.path.join(_INC_DIR, "mcmod_record_probe.py"), "mcmod_record_probe"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcmod_record_build.py"), "mcmod_record_build"), globals())


if __name__ == "__main__":
    sys.exit(main())
