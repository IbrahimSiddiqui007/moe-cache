#!/usr/bin/env python3
"""Ask clangd about one place in the sources, from a shell. Works on .inl parts too, which editor plugins often skip.

    python3 tools/clangd_query.py def  src/mc_compute.inl:27 ggml_gallocr_new     # where is it defined
    python3 tools/clangd_query.py refs src/mc_state.inl:23 block_device_ok        # who uses it (waits for the index)
    python3 tools/clangd_query.py hover src/mc_state.inl:23 block_device_ok       # type and comment
    python3 tools/clangd_query.py diag src/mc_compute.inl                         # clangd's errors and warnings

Needs build/compile_commands.json: python3 tools/gen_compile_commands.py
"""
import json
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

TIMEOUT_S = 180


class Clangd:
    def __init__(self, root):
        self.p = subprocess.Popen(["clangd", "--background-index", "--log=error", f"--compile-commands-dir={root / 'build'}"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=root)
        self.inbox = queue.Queue()
        self.seq = 0
        self.diags = {}
        self.reply = None
        self.indexing = None                    # None = not started, True = running, False = done
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        out = self.p.stdout
        assert out
        while True:
            size = 0
            while True:
                line = out.readline()
                if not line:
                    self.inbox.put(None)
                    return
                if line.lower().startswith(b"content-length:"):
                    size = int(line.split(b":")[1])
                if line == b"\r\n":
                    break
            self.inbox.put(json.loads(out.read(size)))

    def send(self, msg):
        data = json.dumps({"jsonrpc": "2.0", **msg}).encode()
        assert self.p.stdin
        self.p.stdin.write(b"Content-Length: %d\r\n\r\n" % len(data) + data)
        self.p.stdin.flush()

    def pump(self, until):
        end = time.time() + TIMEOUT_S
        while not until():
            try:
                m = self.inbox.get(timeout=max(0.1, end - time.time()))
            except queue.Empty:
                sys.exit(f"clangd did not answer within {TIMEOUT_S} s")
            if m is None:
                sys.exit("clangd ended unexpectedly")
            method = m.get("method")
            if method == "textDocument/publishDiagnostics":
                self.diags[m["params"]["uri"]] = m["params"]["diagnostics"]
            elif method == "$/progress" and m["params"].get("token") == "backgroundIndexProgress":
                kind = m["params"]["value"].get("kind")
                self.indexing = kind != "end"
            elif method and "id" in m:
                self.send({"id": m["id"], "result": None})
            elif "id" in m:
                self.reply = m

    def call(self, method, params):
        self.seq += 1
        self.reply = None
        self.send({"id": self.seq, "method": method, "params": params})
        self.pump(lambda: self.reply is not None and self.reply.get("id") == self.seq)
        return (self.reply or {}).get("result")


def show(root, loc):
    path = Path(loc["uri"].removeprefix("file://"))
    line = loc["range"]["start"]["line"]
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()[line].strip()
    rel = path.relative_to(root) if path.is_relative_to(root) else path
    print(f"{rel}:{line + 1}: {text[:160]}")


def references(c, root, path, params, word):
    """clangd keeps no cross-file index for names in an unnamed namespace (most of the plugin), so ask once in every file that
    names the word and join the answers. Returns (confirmed locations, source lines that name the word but clangd did not confirm)."""
    pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(word) + r"(?![A-Za-z0-9_])")
    c.pump(lambda: c.indexing is False)
    target = c.call("textDocument/definition", params) or []
    found, hits = {}, {}

    def key(loc):
        return Path(loc["uri"].removeprefix("file://")), loc["range"]["start"]["line"]

    def add(locs):
        for loc in locs or []:
            if "/build/clangd/" not in loc["uri"]:
                found[key(loc)] = loc

    add(c.call("textDocument/references", {**params, "context": {"includeDeclaration": True}}))
    for f in sorted([*(root / "src").iterdir(), *(root / "tests").glob("*.cpp")]):
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        here = [(n, m.start()) for n, ln in enumerate(lines) if (m := pat.search(ln))]
        if not here:
            continue
        hits[f] = (lines, [n for n, _ in here])
        code = [(n, col) for n, col in here if "//" not in lines[n][:col]]
        if not code or all((f, n) in found for n, _ in code):
            continue
        uri = f.as_uri()
        if f != path:
            c.send({"method": "textDocument/didOpen", "params": {"textDocument": {"uri": uri, "languageId": "cpp", "version": 1,
                                                                                "text": "\n".join(lines) + "\n"}}})
            c.pump(lambda: uri in c.diags)
        for n, col in code[:5]:                         # same word, maybe another symbol: keep only the same definition
            at = {"textDocument": {"uri": uri}, "position": {"line": n, "character": col}}
            there = c.call("textDocument/definition", at) or []
            if {key(x) for x in there} & {key(x) for x in target}:
                add(c.call("textDocument/references", {**at, "context": {"includeDeclaration": True}}))
                break
    other = [(f, n, lines[n].strip()) for f, (lines, ns) in hits.items() for n in ns if (f, n) not in found]
    return [found[k] for k in sorted(found)], other


def main():
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ("def", "refs", "hover", "diag") or (a[0] != "diag" and (len(a) != 3 or not a[1].rpartition(":")[2].isdigit())):
        sys.exit(__doc__ or "usage: def|refs|hover|diag file[:line] [name]")
    op, where = a[0], a[1]
    name, _, line = where.partition(":")
    path = Path(name).resolve()
    root = next((d for d in path.parents if (d / "build" / "compile_commands.json").is_file()), None)
    if root is None:
        sys.exit("no build/compile_commands.json above that file: python3 tools/gen_compile_commands.py")
    text = path.read_text(encoding="utf-8", errors="replace")
    uri = path.as_uri()
    c = Clangd(root)
    c.call("initialize", {"processId": None, "rootUri": root.as_uri(), "capabilities": {"window": {"workDoneProgress": True}}})
    c.send({"method": "initialized", "params": {}})
    c.send({"method": "textDocument/didOpen", "params": {"textDocument": {"uri": uri, "languageId": "cpp", "version": 1, "text": text}}})
    c.pump(lambda: uri in c.diags)                      # the file is parsed
    if op == "diag":
        for d in c.diags[uri]:
            print(f"{name}:{d['range']['start']['line'] + 1}: {('', 'error', 'warning', 'info', 'hint')[d.get('severity', 0)]}: {d['message'].splitlines()[0]}")
        print(f"{len(c.diags[uri])} diagnostics")
    else:
        ln = int(line) - 1
        m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(a[2]) + r"(?![A-Za-z0-9_])", text.splitlines()[ln])
        if not m:
            sys.exit(f"'{a[2]}' is not on line {line}")
        params = {"textDocument": {"uri": uri}, "position": {"line": ln, "character": m.start()}}
        if op == "hover":
            r = c.call("textDocument/hover", params)
            print(r["contents"]["value"] if r else "no answer")
        elif op == "def":
            r = c.call("textDocument/definition", params) or []
            for loc in r:
                show(root, loc)
            print(f"{len(r)} result(s)")
        else:
            r, other = references(c, root, path, params, a[2])
            for loc in r:
                show(root, loc)
            print(f"{len(r)} confirmed by clangd")
            if other:
                print(f"{len(other)} more line(s) name '{a[2]}' (comments, another symbol, or a part clangd cannot read):")
                for f, n, text in other:
                    print(f"  {f.relative_to(root)}:{n + 1}: {text[:120]}")
    c.p.kill()


if __name__ == "__main__":
    main()
