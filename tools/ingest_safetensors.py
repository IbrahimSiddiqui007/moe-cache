#!/usr/bin/env python3
"""TOOLS-1769: standalone entry for the safetensors ingest (the code is bin/moe_cache_ingest.py; `moe_cache.py ingest` does the same)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
import moe_cache_ingest  # noqa: E402
sys.exit(moe_cache_ingest.main(sys.argv[1:]))
