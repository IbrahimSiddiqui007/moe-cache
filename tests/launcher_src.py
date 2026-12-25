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
