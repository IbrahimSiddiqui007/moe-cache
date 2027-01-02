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


def apply_aliases(environ=None, canonical=OLD):
    """Make `environ` (default os.environ) name every setting ONE way, NJAE winning when both spellings are set. -> sorted list of the names moved.
    canonical=OLD (today): every NJAE_X is moved to MOE_CACHE_X. canonical=NEW (RELEASE-2063 R1-P2 switches the launcher to it): every MOE_CACHE_X is moved to NJAE_X,
    except the patch-read names, which stay under the old spelling because the patched llama-server reads only that one (an NJAE_ spelling of those is moved to the old one)."""
    env = os.environ if environ is None else environ
    moved = []
    if canonical == OLD:
        for k in sorted(k for k in list(env) if k.startswith(NEW)):
            env[legacy_name(k)] = env.pop(k)
            moved.append(k)
        return moved
    for k in sorted(k for k in list(env) if k.startswith(OLD) or k.startswith(NEW)):
        if is_patch_read(k):
            if k.startswith(NEW):
                env[legacy_name(k)] = env.pop(k)
                moved.append(k)
            continue
        if k.startswith(OLD):
            n = canonical_name(k)
            old_val = env.pop(k)
            if n not in env:
                env[n] = old_val
            moved.append(k)
    return moved


def is_patch_read(name):
    """True for a setting the patched llama-server reads under the old spelling only (either spelling of the name given)."""
    return any(legacy_name(canonical_name(name)) == OLD + p for p in PATCH_READ)


def setenv(name, value, environ=None, canonical=OLD):
    """Write a setting under its canonical name only (the name given in either spelling), removing the other spelling, so the single-name view stays single."""
    env = os.environ if environ is None else environ
    keep = canonical_name(name) if (canonical == NEW and not is_patch_read(name)) else legacy_name(name)
    drop = legacy_name(name) if keep != legacy_name(name) else canonical_name(name)
    env.pop(drop, None)
    env[keep] = value


def pop(name, default=None, environ=None):
    """Remove a setting under either spelling. -> the value NJAE_X had if it was set, else MOE_CACHE_X's, else default."""
    env = os.environ if environ is None else environ
    new, old = canonical_name(name), legacy_name(name)
    a, b = env.pop(new, None), env.pop(old, None)
    return a if a is not None else (b if b is not None else default)


def child_env(environ=None):
    """A copy of `environ` (default os.environ) for a child process that carries EVERY setting under both spellings (one release span: an old plugin, a kept kit.prev, a wrapper
    still read the old name; the new plugin reads NJAE_X first). The patch-read names stay old-only. NJAE wins when both are set."""
    env = dict(os.environ if environ is None else environ)
    for k in sorted(k for k in list(env) if k.startswith(OLD) or k.startswith(NEW)):
        if is_patch_read(k):
            if k.startswith(NEW):
                env[legacy_name(k)] = env.pop(k)
            continue
        v = env.get(canonical_name(k), env[k]) if k.startswith(OLD) else env[k]
        env[canonical_name(k)] = v
        env[legacy_name(k)] = v
    return env


def items(environ=None):
    """{NJAE_X: value} for every setting set under either spelling (NJAE wins): what a recorder or a probe lists, so it lists each setting once and under the name users know.
    The patch-read names are listed under their old spelling (their only one)."""
    env = os.environ if environ is None else environ
    out = {}
    for k in sorted(k for k in env if k.startswith(OLD) or k.startswith(NEW)):
        n = legacy_name(k) if is_patch_read(k) else canonical_name(k)
        if n not in out or k.startswith(NEW):
            out[n] = env[k]
    return out


def getenv(name, default=None, environ=None):
    """The value of a setting by either name: NJAE_X first, then MOE_CACHE_X (name may be given in either spelling)."""
    env = os.environ if environ is None else environ
    new, old = canonical_name(name), legacy_name(name)
    if new in env:
        return env[new]
    return env.get(old, default)


# the MOE_CACHE_ names the patched llama-server reads itself (patches/ keep the old spelling): a message that tells the user to set one of these says the old name.
# Only DECODE_STATS (patches/llama.cpp/0098): the other patch switches are LLAMA_MOE_CACHE_* (llama.cpp's own names, never renamed) (RELEASE-2063 C-bugs)
PATCH_READ = ("DECODE_STATS",)
_MSG_NAME = re.compile(r"(?<![A-Za-z0-9_])MOE_CACHE_(?!(?:%s)(?![A-Z0-9_]))" % "|".join(PATCH_READ))


def message_names(text):
    """A launcher message ('njae: ...') names a setting by the name users know: MOE_CACHE_X -> NJAE_X (the code keeps the old name inside; both are read)."""
    t = text.lstrip()
    return _MSG_NAME.sub(NEW, text) if t.startswith("njae:") else text
