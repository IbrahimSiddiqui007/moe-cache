#!/usr/bin/env python3
"""Write build/compile_commands.json so clangd understands the plugin sources.

The plugin is one translation unit: src/moe_cache_plugin.cpp includes the .inl and .h parts, and many parts do not compile on
their own. For each part this writes build/clangd/<part>.pre.h, the text the translation unit has in front of the part's
#include line, and an entry that force-includes it. clangd then reads the part in the same context the compiler does.

Run it again after adding, moving or reordering a part (or after editing the declarations above an #include line).
build/ is ignored by git, and clangd looks there on its own.

    python3 tools/gen_compile_commands.py            # ggml 1.x headers (build.sh GGML_API=4)
    python3 tools/gen_compile_commands.py --api 3    # or 2
"""
import argparse
import json
import re
from pathlib import Path

HEADERS = {2: "third_party/ggml", 3: "third_party/ggml-v3", 4: "third_party/ggml-v4"}
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')
IF = re.compile(r"^\s*#\s*if")
ELSE = re.compile(r"^\s*#\s*(elif|else)")
ENDIF = re.compile(r"^\s*#\s*endif")


def balance(lines):
    """Drop the directives of conditionals still open at the cut: a force-included file must close every #if it opens."""
    open_ifs = []                                   # one list of line numbers per open conditional
    for i, line in enumerate(lines):
        if IF.match(line):
            open_ifs.append([i])
        elif ELSE.match(line) and open_ifs:
            open_ifs[-1].append(i)
        elif ENDIF.match(line) and open_ifs:
            open_ifs.pop()
    drop = set()
    for marks in open_ifs:
        drop.update(marks)
        if len(marks) > 1:                          # the cut is in an #else branch: the earlier branches are not active
            drop.update(range(marks[0], marks[-1]))
    return [line for i, line in enumerate(lines) if i not in drop]


def walk(src, path, before, found):
    """Record for every part of src/ the lines in front of its first #include, following includes in order."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        m = INCLUDE.match(line)
        if not m:
            continue
        part = src / m.group(1)
        if not part.is_file() or part.name in found:
            continue
        prefix = before + balance(lines[:i])
        found[part.name] = prefix
        walk(src, part, prefix, found)


def main():
    ap = argparse.ArgumentParser(description="Write build/compile_commands.json for clangd.")
    ap.add_argument("--api", type=int, choices=sorted(HEADERS), default=4, help="ggml header set (default 4)")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent, help="checkout to write for")
    args = ap.parse_args()
    root = args.root.resolve()
    src, out = root / "src", root / "build" / "clangd"
    out.mkdir(parents=True, exist_ok=True)

    def flags(api):
        hdr = root / HEADERS[api]
        tag = ["-DMC_API_TAG=4"] if api == 4 else []
        return ["g++", "-std=c++17", "-Wall", "-Wno-unused-function", "-Wno-unused-parameter", *tag,
                f"-I{hdr / 'include'}", f"-I{hdr / 'src'}", f"-I{src}"]

    def entry(file, api, extra=()):
        return {"directory": str(root), "file": str(file), "arguments": [*flags(api), *extra, "-c", str(file)]}

    plugin = src / "moe_cache_plugin.cpp"
    db = [entry(plugin, args.api)]
    parts = {}
    walk(src, plugin, [], parts)
    for name, prefix in sorted(parts.items()):
        pre = out / (name + ".pre.h")
        pre.write_text("\n".join(prefix) + "\n", encoding="utf-8")
        # -iquote src: the quoted includes copied into the prefix must resolve from build/clangd as they do from src/
        db.append(entry(src / name, args.api, ["-iquote", str(src), "-include", str(pre), "-x", "c++"]))
    for f in sorted(src.glob("*.h")):
        if f.name not in parts:                     # a header the plugin does not include reads on its own
            db.append(entry(f, args.api, ["-x", "c++"]))
    for f in sorted(src.glob("*.cpp")):             # a translation unit of its own (ENGINE-1863 round 3: src/moe_cache_exit.cpp, the exit library) compiles as it is
        if f != plugin:
            db.append(entry(f, args.api))
    # CI builds the C++ tests against the API 3 headers (.github/workflows/quick.yml), so their entries do too
    tests = sorted((root / "tests").glob("*.cpp"))
    db += [entry(f, 3) for f in tests]
    (root / "build" / "compile_commands.json").write_text(json.dumps(db, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {root / 'build' / 'compile_commands.json'}: plugin + {len(parts)} parts (ggml API {args.api}), {len(tests)} tests")


if __name__ == "__main__":
    main()
