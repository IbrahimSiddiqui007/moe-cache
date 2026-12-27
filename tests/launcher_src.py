# launcher_src: the whole launcher source as ONE text (CLEANUP-1697). bin/moe_cache.py runs its include files bin/mcinc_<area>.py into its own globals;
# splice() puts each include back at its include line, so a test that reads the launcher as text, or the symbol-table check, sees the code as one file.
import os, re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(HERE, "bin")
INC_RE = re.compile(r'^exec\(_code_of\(os\.path\.join\(_INC_DIR, "(mcinc_\w+)\.py"\), "\1"\), globals\(\)\)(?:[ \t]+#.*)?$')
HEADER_RE = re.compile(r"^# mcinc_\w+: part of bin/moe_cache\.py")


def includes(text):
    """[(line number from 1, include stem)] of the include lines of moe_cache.py's text, in file order."""
    return [(i + 1, m.group(1)) for i, line in enumerate(text.split("\n")) for m in [INC_RE.match(line)] if m]


def splice(text=None, bin_dir=BIN):
    """moe_cache.py's text with every include line replaced by its include file without the one header line."""
    if text is None:
        text = open(os.path.join(bin_dir, "moe_cache.py"), encoding="utf-8").read()
    out = []
    for line in text.split("\n"):
        m = INC_RE.match(line)
        if not m:
            out.append(line)
            continue
        body = open(os.path.join(bin_dir, m.group(1) + ".py"), encoding="utf-8").read()
        first, _, rest = body.partition("\n")
        if not HEADER_RE.match(first):
            raise ValueError(f"{m.group(1)}.py: the first line must be the '# {m.group(1)}: part of bin/moe_cache.py' header")
        out.append(rest[:-1] if rest.endswith("\n") else rest)
    return "\n".join(out)


def read_launcher_src():
    """What a test that greps bin/moe_cache.py should read: the launcher as one text."""
    return splice()


# CLEANUP-1709: a launcher module over 1,000 lines (bin/moe_cache_<mod>.py) runs its include files bin/mcmod_<mod>_<area>.py into its own globals
# the same way. module_splice() puts them back, so a test that reads such a module as text sees the code as one file.
MOD_INC_RE = re.compile(r'^exec\(_code_of\(os\.path\.join\(_INC_DIR, "(mcmod_\w+)\.py"\), "\1"\), globals\(\)\)(?:[ \t]+#.*)?$')


def module_includes(text):
    """[(line number from 1, include stem)] of a module's include lines, in file order."""
    return [(i + 1, m.group(1)) for i, line in enumerate(text.split("\n")) for m in [MOD_INC_RE.match(line)] if m]


def module_splice(mod, text=None, bin_dir=BIN):
    """bin/<mod>.py's text (mod e.g. 'moe_cache_record') with every include line replaced by its include file without its header line."""
    if text is None:
        text = open(os.path.join(bin_dir, mod + ".py"), encoding="utf-8").read()
    head = re.compile(r"^# mcmod_\w+: part of bin/" + re.escape(mod) + r"\.py")
    out = []
    for line in text.split("\n"):
        m = MOD_INC_RE.match(line)
        if not m:
            out.append(line)
            continue
        body = open(os.path.join(bin_dir, m.group(1) + ".py"), encoding="utf-8").read()
        first, _, rest = body.partition("\n")
        if not head.match(first):
            raise ValueError(f"{m.group(1)}.py: the first line must be the '# {m.group(1)}: part of bin/{mod}.py' header")
        out.append(rest[:-1] if rest.endswith("\n") else rest)
    return "\n".join(out)


def split_modules(bin_dir=BIN):
    """The modules of bin/ that have include lines (bin/moe_cache.py itself is not one: it uses mcinc_ files)."""
    out = []
    for p in sorted(os.listdir(bin_dir)):
        if p.endswith(".py") and p != "moe_cache.py" and not p.startswith(("mcinc_", "mcmod_")):
            if module_includes(open(os.path.join(bin_dir, p), encoding="utf-8").read()):
                out.append(p[:-3])
    return out


def read_module_src(mod):
    """What a test that greps bin/<mod>.py should read: the module as one text."""
    return module_splice(mod)


def read_bin(name, bin_dir=BIN):
    """The text of bin/<name> (e.g. 'moe_cache_pick.py') as one file: spliced for moe_cache.py and for a split module, as is otherwise."""
    stem = name[:-3] if name.endswith(".py") else name
    if stem == "moe_cache":
        return splice(bin_dir=bin_dir)
    text = open(os.path.join(bin_dir, stem + ".py"), encoding="utf-8").read()
    return module_splice(stem, text, bin_dir) if module_includes(text) else text
