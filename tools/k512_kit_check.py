#!/usr/bin/env python3
"""Does a llama.cpp build carry patch 0118's AVX-512 kernels in its CPU libraries? (ENGINE-1879)

Patch 0118 compiles its AVX-512 Q4_K / Q6_K / IQ4_XS / MXFP4 kernels only into the CPU variants built with AVX-512 F/BW/VL/VNNI,
and each such library exports ggml_cpu_k512_state. This reads the export table of every ggml-cpu-*.dll (Windows PE) or
libggml-cpu-*.so (Linux ELF) in DIR, with no tool beyond Python, and checks:

  --expect patched (default): every VNNI variant present exports the symbol, every other variant does not, and at least one
                              VNNI variant is there (a build without one cannot carry the kernels at all);
  --expect none:              no CPU library exports it (an official or unpatched build: the negative control).

The PC check of 2026-12-28 (n1228kv0118) found no kernels in kit 847ceea8: that kit came from windows.yml, whose CI kit bundles
the official llama.cpp release on purpose. A kit with our build (release.yml, kit_patched.yml) must pass --expect patched.

Exit 0 = as expected; 1 = not; 2 = no CPU library found or a file that cannot be read.
"""
import argparse
import os
import re
import struct
import sys

SYMBOL = "ggml_cpu_k512_state"
# the x86 variants of ggml/src/CMakeLists.txt at the pin (b13565) built with AVX512 and AVX512_VNNI: the ones 0118's #if enables
VNNI_VARIANTS = {"cascadelake", "icelake", "cooperlake", "zen4", "sapphirerapids"}
OTHER_VARIANTS = {"x64", "sse42", "sandybridge", "ivybridge", "piledriver", "haswell", "skylakex", "cannonlake", "alderlake"}
LIB_RE = re.compile(r"^(?:lib)?ggml-cpu-([a-z0-9_.]+?)\.(dll|so)$")


class Unreadable(Exception):
    pass


def pe_exports(data):
    """Names in a PE (32 or 64 bit) export directory."""
    if data[:2] != b"MZ":
        raise Unreadable("not a PE file (no MZ)")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise Unreadable("no PE signature")
    nsec, = struct.unpack_from("<H", data, pe + 6)
    opt_size, = struct.unpack_from("<H", data, pe + 20)
    opt = pe + 24
    magic, = struct.unpack_from("<H", data, opt)
    dd = opt + (112 if magic == 0x20B else 96)          # data directories: PE32+ or PE32
    exp_rva, exp_size = struct.unpack_from("<II", data, dd)
    if exp_rva == 0:
        return set()
    secs = []
    for i in range(nsec):
        s = opt + opt_size + 40 * i
        vsize, va, rsize, raw = struct.unpack_from("<IIII", data, s + 8)
        secs.append((va, max(vsize, rsize), raw))

    def off(rva):
        for va, size, raw in secs:
            if va <= rva < va + size:
                return raw + rva - va
        raise Unreadable("RVA 0x%x is in no section" % rva)

    e = off(exp_rva)
    n_names, = struct.unpack_from("<I", data, e + 24)
    names_rva, = struct.unpack_from("<I", data, e + 32)
    out = set()
    n0 = off(names_rva)
    for i in range(n_names):
        p = off(struct.unpack_from("<I", data, n0 + 4 * i)[0])
        out.add(data[p:data.index(b"\0", p)].decode("ascii", "replace"))
    return out


def elf_exports(data):
    """Defined, global or weak names in an ELF64 little-endian .dynsym."""
    if data[:4] != b"\x7fELF":
        raise Unreadable("not an ELF file")
    if data[4] != 2 or data[5] != 1:
        raise Unreadable("only ELF64 little-endian is read")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sh = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    out = set()
    for name, typ, flags, addr, offset, size, link, info, align, entsize in sh:
        if typ != 11:                                     # SHT_DYNSYM
            continue
        stroff = sh[link][4]
        for j in range(size // (entsize or 24)):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", data, offset + j * (entsize or 24))
            bind = st_info >> 4
            if st_shndx == 0 or bind not in (1, 2):         # undefined, or local
                continue
            out.add(data[stroff + st_name:data.index(b"\0", stroff + st_name)].decode("ascii", "replace"))
    return out


def exports(path):
    with open(path, "rb") as f:
        data = f.read()
    try:
        return pe_exports(data) if data[:2] == b"MZ" else elf_exports(data)
    except (struct.error, ValueError, IndexError) as ex:
        raise Unreadable("malformed: %s" % ex)


def check(folder, expect):
    seen = {}
    for fn in sorted(os.listdir(folder)):
        m = LIB_RE.match(fn)
        if m:
            seen.setdefault(m.group(1), fn)               # a symlink is read through to its library
    if not seen:
        print("k512 kit check: FAIL: no ggml-cpu-*.dll / libggml-cpu-*.so in %s" % folder)
        return 2
    bad = 0
    unknown = []
    n_vnni = 0
    for variant, fn in sorted(seen.items()):
        try:
            has = SYMBOL in exports(os.path.join(folder, fn))
        except (OSError, Unreadable) as ex:
            print("k512 kit check: FAIL: %s cannot be read: %s" % (fn, ex))
            return 2
        if variant in VNNI_VARIANTS:
            n_vnni += 1
            want = expect == "patched"
        elif variant in OTHER_VARIANTS:
            want = False
        else:
            # rule 8, no silent skip: a variant upstream added (or renamed) may be an AVX-512 VNNI one that should carry the kernels; list it above
            print("k512 kit check: FAIL %s is a CPU variant this check does not know (export %s: %s): add it to VNNI_VARIANTS or OTHER_VARIANTS" % (fn, SYMBOL, "yes" if has else "no"))
            unknown.append(fn)
            continue
        ok = has == want
        bad += not ok
        print("k512 kit check: %-4s %s exports %s: %s (expected %s)" % ("ok" if ok else "FAIL", fn, SYMBOL, "yes" if has else "no", "yes" if want else "no"))
    if expect == "patched" and n_vnni == 0:
        print("k512 kit check: FAIL: no AVX-512 VNNI CPU variant (%s) in %s: the build cannot carry patch 0118's kernels" % (", ".join(sorted(VNNI_VARIANTS)), folder))
        bad += 1
    if unknown:      # its own summary (critic f4210065 N1): an unknown variant is a gap in this check's lists, not proof the kernels are missing
        print("k512 kit check: FAIL (%d): CPU variant(s) this check does not know: %s; add each to VNNI_VARIANTS or OTHER_VARIANTS" % (len(unknown), ", ".join(unknown)))
    if bad:
        print("k512 kit check: FAIL (%d): %s" % (bad, "the CPU libraries lack patch 0118's AVX-512 kernels (an official build, or 0118 not applied)" if expect == "patched" else "an unpatched build exports the 0118 symbol"))
    if bad or unknown:
        return 1
    print("k512 kit check: PASS (%d CPU libraries, expect %s)" % (len(seen), expect))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Does a llama.cpp build carry patch 0118's AVX-512 kernels in its CPU libraries?")
    ap.add_argument("folder", help="the folder with the CPU libraries (a kit's llama\\ or llama/, or build/bin)")
    ap.add_argument("--expect", choices=("patched", "none"), default="patched")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.folder):
        print("k512 kit check: FAIL: %s is not a folder" % a.folder)
        return 2
    return check(a.folder, a.expect)


if __name__ == "__main__":
    sys.exit(main())
