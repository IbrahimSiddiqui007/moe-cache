#!/usr/bin/env python3
"""List every place in a llama.cpp tree that names an existing architecture, so a new one modelled on it touches them all.

  touch_points.py --llama-src SRC --like qwen3 [--new myarch] [--md]

Read-only: it edits nothing. It finds the enum (LLM_ARCH_<X>), the C++ class (llama_model_<like>), the gguf-py
MODEL_ARCH.<X>, the converter classes whose model_arch is it, and the Hugging Face architecture names those classes register,
then greps src/, common/, tools/, tests/, examples/, conversion/, gguf-py/ and convert_hf_to_gguf.py for each. Every hit is put in
one group:
  MUST   a site a new architecture always needs (enum, name table, factory, class, model file, gguf name/tensors, converter)
  DECIDE a per-architecture list the new one may or may not belong to (rope type, PRISM, rerank, tests, mtmd, ...)
  CHILD  another architecture built on <like>'s class or converter (inherits its quirks: read it, do not copy blindly)
Exit 1 when a MUST group is empty (the tree's layout changed: the kit's doc needs updating; tests/arch_kit_test.py catches it).
"""
from __future__ import annotations

import argparse
import os
import re
import sys

SCAN_DIRS = ["src", "common", "tools", "tests", "examples", "conversion", "gguf-py"]
SCAN_FILES = ["convert_hf_to_gguf.py"]
EXTS = (".cpp", ".h", ".hpp", ".c", ".py")

MUST_SITES = [
    # (label, file suffix, regex template; {ENUM} {like} {CLASS} {GG})
    ("enum value", "src/llama-arch.h", r"\b{ENUM},"),
    ("name table", "src/llama-arch.cpp", r"\{{\s*{ENUM},\s*\"{like}\""),
    ("factory (new llama_model_<arch>)", "src/llama-model.cpp", r"return new {CLASS}\("),
    ("class declaration", "src/models/models.h", r"struct {CLASS} : "),
    ("model file (hparams, tensors, graph)", "src/models/", r"{CLASS}::(load_arch_hparams|load_arch_tensors|build_arch_graph|graph::)"),
    ("gguf-py arch name", "gguf-py/gguf/constants.py", r"MODEL_ARCH\.{GG}:\s*\""),
    ("gguf-py tensor list", "gguf-py/gguf/constants.py", r"MODEL_ARCH\.{GG}:\s*\["),
    ("gguf-py enum", "gguf-py/gguf/constants.py", r"^\s*{GG}\s*=\s*auto\(\)"),
    ("converter class", "conversion/", r"model_arch = gguf\.MODEL_ARCH\.{GG}\b"),
]


def walk(src: str):
    for d in SCAN_DIRS:
        root = os.path.join(src, d)
        for dp, dns, fns in os.walk(root):
            dns[:] = [x for x in dns if not x.startswith(("build", ".")) and x != "node_modules"]
            for fn in fns:
                if fn.endswith(EXTS):
                    yield os.path.join(dp, fn)
    for f in SCAN_FILES:
        p = os.path.join(src, f)
        if os.path.exists(p):
            yield p


def find_enum(src: str, like: str) -> str | None:
    with open(os.path.join(src, "src", "llama-arch.cpp"), encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r'\s*\{\s*(LLM_ARCH_\w+),\s*"([^"]+)"\s*\}', line)
            if m and m.group(2) == like:
                return m.group(1)
    return None


def scan(src: str, like: str) -> dict:
    enum = find_enum(src, like)
    if not enum:
        raise SystemExit(f"touch_points: no architecture named {like!r} in {src}/src/llama-arch.cpp")
    gg = enum[len("LLM_ARCH_"):]
    cls = f"llama_model_{like.replace('-', '_')}"
    pats = {
        "enum": re.compile(rf"\b{enum}\b"),
        "class": re.compile(rf"\b{cls}\b"),
        "gguf": re.compile(rf"\bMODEL_ARCH\.{gg}\b"),
        "ggenum": re.compile(rf"^\s+{gg}\s*=\s*auto\(\)"),
    }
    hits: list[tuple[str, int, str, str]] = []   # (relpath, line, kind, text)
    conv_classes: list[tuple[str, str]] = []      # (relpath, class name)
    for p in walk(src):
        rel = os.path.relpath(p, src).replace(os.sep, "/")   # "/" on Windows too
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except OSError:
            continue
        cur_class = None
        for i, line in enumerate(lines, 1):
            mc = re.match(r"class (\w+)\(", line)
            if mc:
                cur_class = mc.group(1)
            for kind, rx in pats.items():
                if kind == "ggenum" and not rel.endswith("gguf/constants.py"):
                    continue
                if kind == "ggenum" and cur_class != "MODEL_ARCH":
                    continue
                if rx.search(line):
                    hits.append((rel, i, kind, line.rstrip()))
                    if kind == "gguf" and rel.startswith("conversion/") and "model_arch" in line and cur_class:
                        conv_classes.append((rel, cur_class))
    # HF architecture names registered by the converter classes (decorator lines above "class X(")
    hf_names: list[tuple[str, str, str]] = []
    for rel, cname in conv_classes:
        with open(os.path.join(src, rel), encoding="utf-8", errors="replace") as f:
            text = f.read()
        m = re.search(rf"((?:(?:@ModelBase\.\w+\([^)]*\)|#[^\n]*)\s*)+)class {cname}\(", text, re.S)
        if m:
            for name in re.findall(r'"(\w+)"', m.group(1)):
                if not name.startswith(("Qwen/", "meta-")) and "/" not in name:
                    hf_names.append((rel, cname, name))
    key = re.sub(r"[^a-z0-9]", "", like.lower())
    primary = next((c for c in conv_classes if any(n.lower().startswith(key) for r, cn, n in hf_names if cn == c[1])),
                   conv_classes[0] if conv_classes else None)
    hf_names = [h for h in hf_names if primary and h[1] == primary[1]]
    lazy = []
    init = os.path.join(src, "conversion", "__init__.py")
    if os.path.exists(init) and primary:
        module = os.path.splitext(os.path.basename(primary[0]))[0]
        in_text = False
        with open(init, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f, 1):
                if line.startswith("TEXT_MODEL_MAP"):
                    in_text = True
                elif in_text and line.startswith("}"):
                    in_text = False
                if not in_text:
                    continue
                for _, _, n in hf_names:
                    if re.search(rf'"{n}"\s*:\s*"{module}"', line):
                        lazy.append(("conversion/__init__.py", i, n, line.rstrip()))
    return {"enum": enum, "gg": gg, "class": cls, "hits": hits, "conv_classes": conv_classes, "hf_names": hf_names, "lazy": lazy, "primary": primary}


def _class_at(src: str, rel: str, line_no: int) -> str | None:
    with open(os.path.join(src, rel), encoding="utf-8", errors="replace") as f:
        lines = f.readlines()[:line_no]
    for line in reversed(lines):
        m = re.match(r"class (\w+)\(", line)
        if m:
            return m.group(1)
    return None


def classify(src: str, like: str, s: dict) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"MUST": [], "DECIDE": [], "CHILD": []}
    used = set()
    for label, suffix, tmpl in MUST_SITES:
        rx = re.compile(tmpl.format(ENUM=s["enum"], like=re.escape(like), CLASS=s["class"], GG=s["gg"]), re.M)
        found = [h for h in s["hits"] if h[0].startswith(suffix) and rx.search(h[3])]
        if suffix == "src/models/":
            found = [h for h in found if h[0] != "src/models/models.h"][:1]
        if suffix == "conversion/":
            p = s["primary"]
            found = [h for h in found if p and h[0] == p[0] and h[3].strip().startswith("model_arch")
                     and _class_at(src, h[0], h[1]) == p[1]][:1]  # the primary; other classes are CHILD
        if not found:
            groups["MUST"].append(f"- [ ] **{label}**: NOT FOUND (tree layout changed? update ADD_ARCH.md)")
            continue
        for h in found:
            used.add((h[0], h[1]))
            if label.startswith("factory"):
                used.add((h[0], h[1] - 1))   # its "case LLM_ARCH_<X>:" line
            groups["MUST"].append(f"- [ ] **{label}**: `{h[0]}:{h[1]}`  `{h[3].strip()[:110]}`")
    for rel, i, n, line in s["lazy"]:
        used.add((rel, i))
        groups["MUST"].append(f"- [ ] **converter lazy map** (HF name -> module): `{rel}:{i}`  `{line.strip()[:110]}`")
    if s["hf_names"]:
        names = ", ".join(sorted({n for _, _, n in s["hf_names"]}))
        groups["MUST"].append(f"- [ ] **HF architecture names** {s['primary'][1]} registers (a new model needs its own): {names}")
    for rel, i, kind, line in s["hits"]:
        if (rel, i) in used:
            continue
        t = line.strip()
        child = (kind == "class" and (": " + s["class"] + "(params)" in t or "public " + s["class"] in t or s["class"] + "::" in t and not rel.endswith(f"/{like}.cpp"))) \
            or (kind == "gguf" and rel.startswith("conversion/") and "model_arch" in t)
        if kind == "class" and rel.endswith(f"models/{like.replace('_', '-')}.cpp"):
            continue  # the like's own model file: already the MUST "model file" line
        if kind == "class" and rel == "src/models/models.h" and s["class"] + "(const" in t:
            continue  # its constructor line
        groups["CHILD" if child else "DECIDE"].append(f"- [ ] `{rel}:{i}`  `{t[:120]}`")
    return groups


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-src", required=True)
    ap.add_argument("--like", required=True, help="llama.cpp name of the closest existing architecture (e.g. qwen3)")
    ap.add_argument("--new", help="the new architecture's name (only printed in the checklist)")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # source lines are UTF-8; a Windows console is not
    s = scan(a.llama_src, a.like)
    g = classify(a.llama_src, a.like, s)
    new = a.new or "<new>"
    print(f"# Touch points for a new architecture `{new}` modelled on `{a.like}` ({s['enum']}, {s['class']}, MODEL_ARCH.{s['gg']})")
    print(f"tree: {os.path.abspath(a.llama_src)}\n")
    print("## MUST (copy each for the new architecture)")
    print("\n".join(g["MUST"]))
    print(f"\n## DECIDE (per-architecture lists naming {s['enum']} / {s['class']} / MODEL_ARCH.{s['gg']}: does `{new}` belong in each?)")
    print("\n".join(g["DECIDE"]) or "- none")
    print(f"\n## CHILD (other architectures built on {a.like}: they show its quirks, do not copy them blindly)")
    print("\n".join(g["CHILD"]) or "- none")
    missing = [x for x in g["MUST"] if "NOT FOUND" in x]
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
