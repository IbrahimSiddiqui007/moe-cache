#!/usr/bin/env python3
"""Bytecode-cached entry point for moe-cache CLI wrappers.

Running bin/moe_cache.py directly as __main__ skips __pycache__/.pyc and forces
Python to re-parse all 13k+ lines on every invocation. Importing moe_cache from
this tiny wrapper loads cached bytecode (~3x faster CLI startup) while keeping
signal exit codes identical via moe_cache.exit_status()."""
import os
import sys

_BIN = os.path.dirname(os.path.abspath(__file__))
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

import moe_cache  # noqa: E402

if __name__ == "__main__":
    sys.exit(moe_cache.exit_status(moe_cache.main()))
