"""Agent connector commands and config writers extracted from bin/moe_cache.py.

Covers Hermes Agent, OpenCode, Claude Code, Codex CLI, Pi, OpenClaw, Aider, and Qwen Code
(`moe_cache.py connect ...`). Shared launcher hooks are read through `moe_cache` so existing
monkeypatches in tests stay 100% compatible."""

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

import moe_cache as _mc
from moe_cache_codecache import _code_of  # noqa: E402  (CLEANUP-1709: include files bin/mcmod_connect_<area>.py run into these globals)
_INC_DIR = os.path.dirname(os.path.realpath(__file__))   # realpath: a module reached through a file symlink finds its includes


exec(_code_of(os.path.join(_INC_DIR, "mcmod_connect_write.py"), "mcmod_connect_write"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcmod_connect_cmd.py"), "mcmod_connect_cmd"), globals())


