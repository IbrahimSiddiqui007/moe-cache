#!/usr/bin/env python3
"""moe-cache model picker (Linux and Windows; Python 3.8+, standard library only): `moe_cache.py pick` and the control page's "Which model?".

Reads this machine (RAM and the server's hard cap, dedicated VRAM, free disk, SSD or HDD, AVX2 / AVX-512, llama-server's build), asks what the
model is for (agents and coding at 64k+ context, plain chat, long documents) and recommends one model, file, context and launcher options.
Every rule below comes from a measurement in the old Windows results diary (docs/results/archive/results-windows-desktop.md, in git history at 2ebe88b5); where nothing was measured on that class of machine the result says so
("untested on this class of machine"). It never downloads anything by itself: it prints the command (size and source), and the launcher asks
before running it. `--apply` (or the page's "Use it") writes the choice into the settings the launcher and the control page keep (ui.json):
`moe_cache.py server` and `on-demand` without a model then use it, and `connect hermes|opencode` reads it from that server.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_cache as mc  # noqa: E402
from moe_cache_wintool import win_tool  # noqa: E402

WINDOWS = mc.WINDOWS
GIB = 2**30
SETTINGS_FILE = os.path.join(mc.CACHE_DIR, "ui.json")      # the control page's settings (moe_cache_ui.SETTINGS_FILE): "last" = what Start uses
GPU_MARGIN_GIB = 0.5 * 1e9 / GIB      # the launcher's --gpu-margin default (the tuner's 0.5 GB): VRAM it leaves free next to everything it places
USES = {"agents": "agents and coding (Hermes, OpenCode) at 64k-256k context", "chat": "plain chat", "docs": "long documents (64k-128k prompts)"}
USE_SHORT = {"agents": "coding agents", "chat": "chat", "docs": "long documents"}      # for the fit reasons
BOLT_BUILD = 11966          # Nemotron needs llama.cpp b11966 or newer (tokenizer fix #30960, RESULTS 65)
DSV4_BUILD = 11870          # DeepSeek-V4.1-Flash needs llama.cpp b11870 or newer (the release of 25 Oct with "model: DSV4.1 flash (#31086)"; the card says so)
PC = "our test PC, 32 GB RAM + 16 GB GPU (Windows desktop; not your speed)"
LAPTOP = "our test laptop, 31 GB RAM limited to 24 GB + 8 GB GPU (Linux laptop; not your speed)"
NOTHING_FITS_BELOW_CAP_GB = 11     # GUI-1155: the smallest server memory any candidate was ever run with (12 GB RAM laptop, RESULTS 53): below it nothing is recommended

# The candidates are in models.json (bin/moe_cache_catalogue.py); MODELS is the picker's view of them: name, size = bytes of all shards, pattern finds a
# copy in the model folders, repo + include = where it comes from (+ sha256, min_free, link, ollama). CAT has the whole entries (fit block, measured numbers).
import moe_cache_catalogue as cat  # noqa: E402
from moe_cache_codecache import _code_of  # noqa: E402  (CLEANUP-1709: include files bin/mcmod_pick_<area>.py run into these globals)
_INC_DIR = os.path.dirname(os.path.realpath(__file__))   # realpath: a module reached through a file symlink finds its includes
CATALOGUE = cat.load()
CAT = cat.models_dict(CATALOGUE)
exec(_code_of(os.path.join(_INC_DIR, "mcmod_pick_find.py"), "mcmod_pick_find"), globals())


exec(_code_of(os.path.join(_INC_DIR, "mcmod_pick_fit.py"), "mcmod_pick_fit"), globals())


if __name__ == "__main__":
    sys.exit(pick(sys.argv[1:]))
