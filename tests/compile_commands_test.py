#!/usr/bin/env python3
"""tools/gen_compile_commands.py (the clangd database): every part gets an entry whose prefix gives it the context the plugin does."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        shutil.copytree(os.path.join(ROOT, "src"), os.path.join(d, "src"))
        os.makedirs(os.path.join(d, "tests"))
        shutil.copy(os.path.join(ROOT, "tests", "args_test.cpp"), os.path.join(d, "tests"))
        shutil.copytree(os.path.join(ROOT, "third_party", "ggml-v4"), os.path.join(d, "third_party", "ggml-v4"))
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "gen_compile_commands.py"), "--root", d], check=True)
        with open(os.path.join(d, "build", "compile_commands.json")) as f:
            db = {os.path.relpath(e["file"], d).replace(os.sep, "/"): e["arguments"] for e in json.load(f)}

        for name in os.listdir(os.path.join(d, "src")):
            if name.endswith((".inl", ".h", ".cpp")):
                assert "src/" + name in db, "no entry for src/" + name
        assert "tests/args_test.cpp" in db

        def prefix(part):
            args = db["src/" + part]
            with open(args[args.index("-include") + 1]) as f:
                return f.read()

        text = prefix("mc_compute.inl")
        assert '#include "mc_state.inl"' in text and '#include "mc_compute.inl"' not in text
        assert "struct state_t" in prefix("mc_state_io.inl")          # a part included inside the class body
        for name in os.listdir(os.path.join(d, "build", "clangd")):
            depth = 0
            with open(os.path.join(d, "build", "clangd", name)) as f:
                for line in f:
                    s = line.lstrip().replace("# ", "#", 1)
                    depth += 1 if s.startswith("#if") else -1 if s.startswith("#endif") else 0
            assert depth == 0, name + ": unbalanced #if"

        if shutil.which("g++") and sys.platform.startswith("linux"):     # a part really compiles in the context written for it
            args = [a for a in db["src/mc_compute.inl"] if a != "-c"]
            subprocess.run(args[:-1] + ["-fsyntax-only", args[-1]], check=True, cwd=d)
    print("compile_commands_test: ok")


if __name__ == "__main__":
    main()
