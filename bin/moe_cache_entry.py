#!/usr/bin/env python3
"""Bytecode-cached entry point for moe-cache CLI wrappers.

Running bin/moe_cache.py directly as __main__ skips __pycache__/.pyc and forces
Python to re-parse all 13k+ lines on every invocation. Importing moe_cache from
this tiny wrapper loads cached bytecode (~3x faster CLI startup) while keeping
signal exit codes identical via moe_cache.exit_status()."""
import os
import sys

_BIN = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [_BIN] + [_e for _e in sys.path if _e != _BIN]  # own folder FIRST, no duplicate (LAUNCHER-1903: a host with the cwd ahead must not reach a planted sibling)

import moe_cache  # noqa: E402

if __name__ == "__main__":
    sys.exit(moe_cache.run_cli())
