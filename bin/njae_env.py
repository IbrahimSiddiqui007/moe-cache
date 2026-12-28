#!/usr/bin/env python3
"""NJAE_* <-> MOE_CACHE_* environment aliases (RELEASE-1853). Users set NJAE_X; inside the launcher and the plugin the setting is still called MOE_CACHE_X, and every
MOE_CACHE_X a user already has keeps working. apply_aliases() runs once at start-up (bin/moe_cache.py): each NJAE_X is moved to MOE_CACHE_X (NJAE wins when both are set),
so the rest of the code, the patched llama-server and the plugin see ONE name and a later os.environ.pop("MOE_CACHE_X") really removes the setting.
Standard library only."""
import os
import re

NEW = "NJAE_"
OLD = "MOE_CACHE_"
# No name needs a special case: every NJAE_ name maps to its MOE_CACHE_ twin the same way.


def legacy_name(name):
    """NJAE_X -> MOE_CACHE_X (any other name unchanged)."""
    return OLD + name[len(NEW):] if name.startswith(NEW) else name


def canonical_name(name):
    """MOE_CACHE_X -> NJAE_X (the name users see; any other name unchanged)."""
    return NEW + name[len(OLD):] if name.startswith(OLD) else name


def apply_aliases(environ=None):
    """Move every NJAE_X to MOE_CACHE_X in `environ` (default os.environ); NJAE wins. -> sorted list of the names moved."""
    env = os.environ if environ is None else environ
    moved = []
    for k in sorted(k for k in list(env) if k.startswith(NEW)):
        env[legacy_name(k)] = env.pop(k)
        moved.append(k)
    return moved


def getenv(name, default=None, environ=None):
    """The value of a setting by either name: NJAE_X first, then MOE_CACHE_X (name may be given in either spelling)."""
    env = os.environ if environ is None else environ
    new, old = canonical_name(name), legacy_name(name)
    if new in env:
        return env[new]
    return env.get(old, default)


# the names the patched llama-server reads itself (patches/ keep the old spelling): a message that tells the user to set one of these says the old name
PATCH_READ = ("BORROW_LIMITED", "DECODE_STATS", "GPU_CACHE", "GPU_DEVICE_LOCAL", "GPU_FREE_AFTER_PROMPT", "GPU_MIN_TOKENS", "HANDOVER", "HYBRID", "PREFETCH_EXPERTS", "SCALE_COUNT", "SEG_TIMES", "WARM_PROFILE", "WARMUP")
_MSG_NAME = re.compile(r"(?<![A-Za-z0-9_])MOE_CACHE_(?!(?:%s)(?![A-Z0-9_]))" % "|".join(PATCH_READ))


def message_names(text):
    """A launcher message ('njae: ...') names a setting by the name users know: MOE_CACHE_X -> NJAE_X (the code keeps the old name inside; both are read)."""
    t = text.lstrip()
    return _MSG_NAME.sub(NEW, text) if t.startswith("njae:") else text
