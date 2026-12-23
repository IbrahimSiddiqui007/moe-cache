#!/usr/bin/env python3
"""The real-model golden file (tests/launch_plan_golden.json, recorded from Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf's header) compared on its header twin
(tests/twin35b.py: every tensor's name and size and the header keys the launcher reads, no weights), so CI checks the real-header plans too
(critic d76e9601 N5: they were compared only where the 13 GB model file exists). CPU only.   python3 tests/launch_plan_twin_test.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.exit(subprocess.run([sys.executable, os.path.join(HERE, "tests", "launch_plan_test.py"), "--twin35b"]).returncode)
