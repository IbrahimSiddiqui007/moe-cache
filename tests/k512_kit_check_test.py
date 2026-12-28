#!/usr/bin/env python3
"""tools/k512_kit_check.py (ENGINE-1879): reads the exports of Windows and Linux CPU libraries and judges a kit.

Synthetic PE32+ DLLs (built here byte by byte, so the test needs no compiler) and, when the compilers are on the machine, real
ones: a mingw DLL with __declspec(dllexport) and a gcc .so. The cases: a patched kit passes; a kit whose VNNI variants lack the
symbol (an official build: what kit 847ceea8 was) fails; a non-VNNI variant with it fails; --expect none on an official kit
passes and on a patched kit fails; a kit with no VNNI variant fails; a variant the check does not know fails; no CPU library, a non-folder and a broken file exit 2.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import k512_kit_check as kc  # noqa: E402


def make_pe(names):
    """A minimal PE32+ DLL whose export directory names `names` (no code: only the headers and one .edata section)."""
    sec_rva, sec_raw, align = 0x1000, 0x200, 0x200
    names = sorted(names)
    # export section layout: directory (40) | address table | name pointers | ordinals | dll name | names
    dll = b"x.dll\0"
    n = len(names)
    eat = 40
    npt = eat + 4 * n
    ords = npt + 4 * n
    dname = ords + 2 * n
    strs = dname + len(dll)
    blob = bytearray(strs)
    pos = strs
    name_rvas = []
    for s in names:
        name_rvas.append(sec_rva + pos)
        blob += s.encode() + b"\0"
        pos += len(s) + 1
    struct.pack_into("<IIHHIIIIIII", blob, 0, 0, 0, 0, 0, sec_rva + dname, 1, n, n, sec_rva + eat, sec_rva + npt, sec_rva + ords)
    for i in range(n):
        struct.pack_into("<I", blob, eat + 4 * i, sec_rva)          # every export points at the section start: never run
        struct.pack_into("<I", blob, npt + 4 * i, name_rvas[i])
        struct.pack_into("<H", blob, ords + 2 * i, i)
    raw_size = (len(blob) + align - 1) // align * align
    blob += b"\0" * (raw_size - len(blob))
    dos = bytearray(0x40)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    opt = bytearray(240)                                             # PE32+ optional header, 16 data directories
    struct.pack_into("<H", opt, 0, 0x20B)
    struct.pack_into("<I", opt, 108, 16)
    struct.pack_into("<II", opt, 112, sec_rva if n else 0, len(blob) if n else 0)
    coff = struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, len(opt), 0x2022)
    sect = b".edata\0\0" + struct.pack("<IIIIIIHHI", len(blob), sec_rva, raw_size, sec_raw, 0, 0, 0, 0, 0x40000040)
    head = bytes(dos) + b"PE\0\0" + coff + bytes(opt) + sect
    return head + b"\0" * (sec_raw - len(head)) + bytes(blob)


VNNI = sorted(kc.VNNI_VARIANTS)
WIN_VARIANTS = ["x64", "sse42", "sandybridge", "haswell", "skylakex", "cannonlake", "cascadelake", "icelake", "cooperlake", "zen4", "alderlake", "sapphirerapids"]


class K512KitCheck(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="k512kit_")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def kit(self, with_symbol, variants=WIN_VARIANTS):
        for v in variants:
            names = {"ggml_backend_init", "ggml_backend_score"}
            if v in with_symbol:
                names.add(kc.SYMBOL)
            with open(os.path.join(self.d, "ggml-cpu-%s.dll" % v), "wb") as f:
                f.write(make_pe(names))
        with open(os.path.join(self.d, "ggml-base.dll"), "wb") as f:   # not a CPU variant: not judged
            f.write(make_pe({"ggml_init"}))

    def run_check(self, *args):
        return kc.main(list(args) + [self.d])

    def test_pe_reader(self):
        p = os.path.join(self.d, "a.dll")
        with open(p, "wb") as f:
            f.write(make_pe({"alpha", kc.SYMBOL, "zeta"}))
        self.assertEqual(kc.exports(p), {"alpha", kc.SYMBOL, "zeta"})
        with open(p, "wb") as f:
            f.write(make_pe(set()))
        self.assertEqual(kc.exports(p), set())

    def test_patched_kit_passes(self):
        self.kit(set(VNNI))
        self.assertEqual(self.run_check(), 0)

    def test_official_kit_fails(self):
        # kit 847ceea8 (windows.yml's CI kit bundles the official release): no variant exports it
        self.kit(set())
        self.assertEqual(self.run_check(), 1)
        self.assertEqual(self.run_check("--expect", "none"), 0)

    def test_one_vnni_variant_missing_fails(self):
        self.kit(set(VNNI) - {"zen4"})
        self.assertEqual(self.run_check(), 1)

    def test_symbol_in_a_non_vnni_variant_fails(self):
        self.kit(set(VNNI) | {"skylakex"})
        self.assertEqual(self.run_check(), 1)

    def test_expect_none_on_patched_fails(self):
        self.kit(set(VNNI))
        self.assertEqual(self.run_check("--expect", "none"), 1)

    def test_no_vnni_variant_fails(self):
        self.kit(set(), variants=["x64", "haswell", "skylakex"])
        self.assertEqual(self.run_check(), 1)

    def test_unknown_variant_fails_loudly(self):
        # rule 8: a variant the lists do not name fails, with or without the symbol (it may be a new AVX-512 VNNI one)
        self.kit(set(VNNI) | {"zen6"}, variants=WIN_VARIANTS + ["zen6"])
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(self.run_check(), 1)
        out = buf.getvalue()
        # its own summary (critic f4210065 N1): the only failure is the unknown variant, so no "lack patch 0118" line
        self.assertIn("CPU variant(s) this check does not know: ggml-cpu-zen6.dll", out)
        self.assertNotIn("lack patch 0118", out)
        self.tearDown(); self.setUp()
        self.kit(set(VNNI), variants=WIN_VARIANTS + ["zen6"])
        self.assertEqual(self.run_check(), 1)
        self.assertEqual(self.run_check("--expect", "none"), 1)

    def test_no_library_and_bad_input(self):
        self.assertEqual(self.run_check(), 2)
        self.assertEqual(kc.main([os.path.join(self.d, "nope")]), 2)
        with open(os.path.join(self.d, "ggml-cpu-zen4.dll"), "wb") as f:
            f.write(b"MZ" + b"\0" * 10)
        self.assertEqual(self.run_check(), 2)

    @unittest.skipUnless(shutil.which("x86_64-w64-mingw32-gcc"), "no mingw on this machine")
    def test_real_mingw_dll(self):
        src = os.path.join(self.d, "s.c")
        with open(src, "w") as f:
            f.write("__declspec(dllexport) int %s(int t) { return t; }\n__declspec(dllexport) int other(void) { return 1; }\n" % kc.SYMBOL)
        out = os.path.join(self.d, "ggml-cpu-zen4.dll")
        subprocess.run(["x86_64-w64-mingw32-gcc", "-shared", "-o", out, src], check=True)
        self.assertIn(kc.SYMBOL, kc.exports(out))
        self.assertIn("other", kc.exports(out))

    @unittest.skipUnless(shutil.which("cc"), "no C compiler on this machine")
    def test_real_elf_so(self):
        src = os.path.join(self.d, "s.c")
        with open(src, "w") as f:
            f.write("int %s(int t) { return t; }\nstatic int hidden(void) { return 2; }\nint use(void) { return hidden(); }\n" % kc.SYMBOL)
        for v, flags in (("zen4", []), ("haswell", ["-DNONE"])):
            out = os.path.join(self.d, "libggml-cpu-%s.so" % v)
            code = src if v == "zen4" else os.path.join(self.d, "h.c")
            if v == "haswell":
                with open(code, "w") as f:
                    f.write("int use(void) { return 1; }\n")
            subprocess.run(["cc", "-shared", "-fPIC", "-o", out, code] + flags, check=True)
        self.assertIn(kc.SYMBOL, kc.exports(os.path.join(self.d, "libggml-cpu-zen4.so")))
        self.assertNotIn("hidden", kc.exports(os.path.join(self.d, "libggml-cpu-zen4.so")))
        self.assertEqual(self.run_check(), 0)
        os.symlink("libggml-cpu-zen4.so", os.path.join(self.d, "libggml-cpu-zen4.so.0"))   # not a match of the name pattern: ignored
        self.assertEqual(self.run_check(), 0)


if __name__ == "__main__":
    unittest.main()
