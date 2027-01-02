#!/usr/bin/env python3
"""Unit test of `njae pack` on a synthetic GGUF: layout, byte-identical slices, --verify, refusal of a changed model, resume.
   python3 tests/pack_test.py            (standard library only; runs in a second)
   python3 tests/pack_test.py --make-gguf OUT.gguf   write the synthetic model only (CI uses it next to the real tiny model)"""
import os, struct, sys, tempfile, unittest, zlib, random
import sparsefile                       # big fake files stay sparse on Windows too (CI disk)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache_pack as mp          # noqa: E402


def make_gguf(path, n_layers=3, n_expert=5, ne0=64, ne1=8, seed=1, tensors=("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")):
    """F32 expert tensors [ne0, ne1, n_expert] per layer + one small norm; alignment 32."""
    rnd = random.Random(seed)
    infos, blobs, off = [], [], 0
    def add(name, dims, ty, data):
        nonlocal off
        infos.append((name, dims, ty, off))
        pad = (-len(data)) % 32
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    for l in range(n_layers):
        add(f"blk.{l}.attn_norm.weight", [ne0], 0, bytes(rnd.randrange(256) for _ in range(ne0 * 4)))
        for t in tensors:
            n = ne0 * ne1 * n_expert * 4
            add(f"blk.{l}.{t}.weight", [ne0, ne1, n_expert], 0, bytes(rnd.randrange(256) for _ in range(n)))
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), 1) + s("general.architecture") + struct.pack("<I", 8) + s("synthetic")
    for name, dims, ty, o in infos:
        head += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head + b"".join(blobs))


class PackTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.m = os.path.join(self.d, "m.gguf")
        make_gguf(self.m)

    def test_layout_and_bytes(self):
        self.assertEqual(mp.pack_main([self.m]), 0)
        out = os.path.join(self.d, "m.njaepack")
        data = open(out, "rb").read()
        self.assertEqual(data[:8], b"MOEPACK1")
        version, n_rec, n_files, hb, crc = struct.unpack_from("<IIIII", data, 8)
        self.assertEqual((version, n_rec, n_files), (2, 3, 1))
        self.assertEqual(struct.unpack_from("<Q", data, 96)[0], os.stat(self.m).st_mtime_ns)          # ENGINE-2024: the model file's time, for the plugin's check
        self.assertEqual(data[160:160 + 7], b"m.gguf\0")
        self.assertEqual(crc, mp.source_crc([self.m]))
        self.assertEqual(struct.unpack_from("<Q", data, 32)[0], os.path.getsize(self.m))
        src = open(self.m, "rb").read()
        files, layers = mp.plan(self.m)
        for r in range(n_rec):
            o = 256 + r * 512
            layer, n_exp, nt, _, base, stride = struct.unpack_from("<IIIIQQ", data, o)
            self.assertEqual((n_exp, nt, base % 4096, stride % 4096), (5, 3, 0, 0))
            for k in range(nt):
                name, nb2, in_off, src_off = struct.unpack_from("<96sQQQ", data, o + 32 + k * 120)
                name = name.rstrip(b"\0").decode()
                for e in range(n_exp):
                    a = data[base + e * stride + in_off: base + e * stride + in_off + nb2]
                    b = src[src_off + e * nb2: src_off + (e + 1) * nb2]
                    self.assertEqual(a, b, (name, e))
        self.assertEqual(os.path.getsize(out), max(struct.unpack_from("<Q", data, 256 + r * 512 + 16)[0] + 5 * struct.unpack_from("<Q", data, 256 + r * 512 + 24)[0] for r in range(n_rec)))
        self.assertEqual(mp.pack_main([self.m, "--verify"]), 0)
        self.assertEqual(mp.pack_main([self.m]), 0)       # complete already: says so

    def test_existing_moepack_is_kept_in_use(self):
        # ENGINE-2062 B3: a pack made before the .njaepack rename is verified and not written again
        old = os.path.join(self.d, "m.moepack")
        self.assertEqual(mp.pack_main([self.m, "--out", old]), 0)
        self.assertEqual(mp.default_out(self.m), old)
        self.assertEqual(mp.pack_main([self.m, "--verify"]), 0)
        self.assertEqual(mp.pack_main([self.m]), 0)
        self.assertFalse(os.path.exists(os.path.join(self.d, "m.njaepack")))
        os.remove(old)
        self.assertEqual(mp.default_out(self.m), os.path.join(self.d, "m.njaepack"))

    def test_force_never_overwrites_the_source(self):
        """agy 29960530: --out pointing at the model (itself, a symlink to it, a hard link) is refused, with or without --force, and the model is untouched."""
        before = open(self.m, "rb").read()
        link, hard = os.path.join(self.d, "sym.njaepack"), os.path.join(self.d, "hard.njaepack")
        os.symlink(self.m, link)
        os.link(self.m, hard)
        for out in (self.m, link, hard):
            for extra in ([], ["--force"]):
                with self.assertRaises(SystemExit) as cm:
                    mp.pack_main([self.m, "--out", out] + extra)
                self.assertIn("refusing to overwrite source model file", str(cm.exception), (out, extra))
                self.assertEqual(open(self.m, "rb").read(), before, (out, extra))

    def test_hash(self):
        self.assertEqual(mp.pack_main([self.m, "--hash"]), 0)
        out = os.path.join(self.d, "m.njaepack")
        data = open(out, "rb").read()
        self.assertEqual(struct.unpack_from("<I", data, 28)[0], mp.HASH_FLAG)
        files, layers = mp.plan(self.m)
        lay, _ = mp.layout(layers, mp.round_up(256 + 512 * len(layers)))
        for r in range(len(layers)):
            layer, n_exp, nt, rec_crc, base, stride = struct.unpack_from("<IIIIQQ", data, 256 + r * 512)
            payload = data[base: base + stride * n_exp]
            self.assertEqual(rec_crc, zlib.crc32(payload) & 0xffffffff, f"layer {layer}")
        self.assertEqual(mp.pack_main([self.m, "--verify"]), 0)
        self.assertEqual(mp.pack_main([self.m, "--hash"]), 0)       # complete already: says so

    def test_no_hash_fields_are_zero(self):
        mp.pack_main([self.m])
        data = open(os.path.join(self.d, "m.njaepack"), "rb").read()
        self.assertEqual(data[28:32], b"\0\0\0\0")
        for r in range(3):
            self.assertEqual(struct.unpack_from("<I", data, 256 + r * 512 + 12)[0], 0, f"record {r}")

    def test_hash_catches_a_flipped_byte(self):
        self.assertEqual(mp.pack_main([self.m, "--hash"]), 0)
        out = os.path.join(self.d, "m.njaepack")
        with open(out, "r+b") as f:
            f.seek(os.path.getsize(out) - 4096 + 3)       # inside the last expert's block of the last layer
            b = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([b[0] ^ 1]))
        data = open(out, "rb").read()
        files, layers = mp.plan(self.m)
        lay, _ = mp.layout(layers, mp.round_up(256 + 512 * len(layers)))
        last = max(layers)
        for l in sorted(layers):
            base, stride, _ = lay[l]
            fresh = zlib.crc32(data[base: base + stride * layers[l]["n_expert"]]) & 0xffffffff
            stored = struct.unpack_from("<I", data, 256 + sorted(layers).index(l) * 512 + 12)[0]
            if l == last:
                self.assertNotEqual(stored, fresh, f"layer {l}")
            else:
                self.assertEqual(stored, fresh, f"layer {l}")
        with self.assertRaises(SystemExit):
            mp.pack_main([self.m, "--verify"])

    def test_hash_on_an_unhashed_pack_is_not_silently_skipped(self):
        mp.pack_main([self.m])
        with self.assertRaises(SystemExit) as cm:
            mp.pack_main([self.m, "--hash"])              # must not say "already complete" and leave the pack without a hash
        self.assertIn("no payload hash", str(cm.exception))
        self.assertEqual(mp.pack_main([self.m, "--hash", "--force"]), 0)
        self.assertEqual(struct.unpack_from("<I", open(os.path.join(self.d, "m.njaepack"), "rb").read(), 28)[0], mp.HASH_FLAG)

    def test_hash_covers_padding_bytes(self):
        # a damaged byte between the slices of a block (no model data there) is invisible to the slice compare but is payload: only the hash sees it
        self.assertEqual(mp.pack_main([self.m, "--hash"]), 0)
        out = os.path.join(self.d, "m.njaepack")
        files, layers = mp.plan(self.m)
        lay, _ = mp.layout(layers, mp.round_up(256 + 512 * len(layers)))
        base, stride, offs = lay[0]
        used = offs[-1] + layers[0]["tensors"][-1][3]
        self.assertLess(used, stride)
        with open(out, "r+b") as f:
            f.seek(base + used)
            f.write(b"\x55")
        with self.assertRaises(SystemExit) as cm:
            mp.pack_main([self.m, "--verify"])
        self.assertIn("payload hash differs", str(cm.exception))

    def test_verify_catches_a_flipped_byte(self):
        mp.pack_main([self.m])
        out = os.path.join(self.d, "m.njaepack")
        with open(out, "r+b") as f:
            f.seek(os.path.getsize(out) - 4096 + 3)       # inside the last expert's block of the last layer
            b = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([b[0] ^ 1]))
        with self.assertRaises(SystemExit):
            mp.pack_main([self.m, "--verify"])

    def test_other_model_is_refused(self):
        mp.pack_main([self.m])
        make_gguf(self.m, seed=2)                         # same layout, other bytes
        with self.assertRaises(SystemExit):
            mp.pack_main([self.m])                        # pack exists for another file: refuses to overwrite
        self.assertNotEqual(mp.source_crc([self.m]), struct.unpack_from("<I", open(os.path.join(self.d, "m.njaepack"), "rb").read(32), 24)[0])

    def test_model_time_changed_after_pack_is_not_complete(self):
        """ENGINE-2024: format 2 records the model file's time; a model rewritten after the pack was made (same bytes, new time) is not "already complete":
        the packer refuses to keep it without --force, and --force writes the new time"""
        mp.pack_main([self.m])
        out = os.path.join(self.d, "m.njaepack")
        st = os.stat(self.m)
        os.utime(self.m, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
        with self.assertRaises(SystemExit) as cm:
            mp.pack_main([self.m])
        self.assertIn("belongs to another file", str(cm.exception))
        mp.pack_main([self.m, "--force"])
        self.assertEqual(struct.unpack_from("<Q", open(out, "rb").read(104), 96)[0], st.st_mtime_ns + 1000)

    def test_symlinked_model_records_the_target(self):
        """critic-2 c103ba7 N1: a model reached through a symlink (download cache snapshots) is packed with the TARGET's size and time, the values the
        plugin reads from its open handle; the link's own time would make the plugin refuse the pack on every start"""
        link = os.path.join(self.d, "linked.gguf")
        try:
            os.symlink(self.m, link)
        except (OSError, NotImplementedError) as e:
            self.skipTest("no symlinks here: %s" % e)
        if os.utime in os.supports_follow_symlinks:
            os.utime(link, ns=(1, 1), follow_symlinks=False)                                     # the link's own time differs from the target's
        out = os.path.join(self.d, "linked.njaepack")
        self.assertEqual(mp.pack_main([link, "--out", out]), 0)
        data = open(out, "rb").read(104)
        st = os.stat(self.m)
        self.assertEqual(struct.unpack_from("<Q", data, 32)[0], st.st_size)
        self.assertEqual(struct.unpack_from("<Q", data, 96)[0], st.st_mtime_ns)
        self.assertEqual(mp.pack_main([link, "--out", out]), 0)                                   # and it is complete when asked again

    def _partial(self, journal_layers, damage=None):
        """A finished pack turned into a stopped one: the partial file with every layer's bytes, a journal (LAUNCHER-1980: "layer crc") for JOURNAL_LAYERS; returns
        (the finished bytes, out path, layer table). DAMAGE(f, lay, layers) may break the partial before the journal is written."""
        mp.pack_main([self.m])
        out = os.path.join(self.d, "m.njaepack")
        want = open(out, "rb").read()
        files, layers = mp.plan(self.m)
        lay, total = mp.layout(layers, mp.round_up(256 + 512 * len(layers)))
        os.replace(out, out + ".partial")
        crc = mp.source_crc([self.m])
        lines = [mp.journal_sig(crc, total, mp.build_header(files, layers, lay, total, crc, self.m), mp.source_stamps(files))]
        for l in journal_layers:
            base, stride, _ = lay[l]
            lines.append(f"{l} {mp.range_crc(out + '.partial', base, layers[l]['n_expert'] * stride)}")
        with open(out + ".partial", "r+b") as f:
            for l in sorted(layers):
                if l not in journal_layers:                     # not done: garbage, as a stop in the middle of the layer leaves it
                    base, stride, _ = lay[l]
                    f.seek(base); f.write(b"\xaa" * (stride * 2))
            f.seek(0); f.write(b"\0" * mp.round_up(256 + 512 * len(layers)))
            if damage:
                damage(f, lay, layers)
        open(out + ".partial.progress", "w").write("\n".join(lines) + "\n")
        return want, out, layers

    def test_resume(self):
        want, out, layers = self._partial([0])
        mp.pack_main([self.m])
        self.assertEqual(open(out, "rb").read(), want)
        self.assertFalse(os.path.exists(out + ".partial.progress"))

    def test_resume_keeps_a_checked_layer(self):
        want, out, layers = self._partial([0, 1])
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mp.pack_main([self.m])
        self.assertIn("2 of 3 layers already written and checked", buf.getvalue())
        self.assertEqual(open(out, "rb").read(), want)

    def test_resume_truncated_partial_is_written_again(self):
        """a journal that lists a layer whose bytes are no longer in the partial file (cut short): it is written again, never zero-filled by the final truncate"""
        def cut(f, lay, layers):
            base, stride, _ = lay[1]
            f.truncate(base + stride)                           # layer 1 ends inside its range
        want, out, layers = self._partial([0, 1], damage=cut)
        mp.pack_main([self.m])
        self.assertEqual(open(out, "rb").read(), want)
        mp.pack_main([self.m, "--verify"])

    def test_resume_changed_bytes_are_written_again(self):
        def flip(f, lay, layers):
            base, stride, _ = lay[0]
            f.seek(base + 5); b = f.read(1); f.seek(base + 5); f.write(bytes([b[0] ^ 0xff]))
        want, out, layers = self._partial([0, 1], damage=flip)
        mp.pack_main([self.m])
        self.assertEqual(open(out, "rb").read(), want)

    def test_resume_old_journal_is_not_trusted(self):
        want, out, layers = self._partial([0])
        files, layers = mp.plan(self.m)
        lay, total = mp.layout(layers, mp.round_up(256 + 512 * len(layers)))
        open(out + ".partial.progress", "w").write(f"{mp.VERSION} {mp.source_crc([self.m])} {total} {len(layers)}\n0\n")      # the old format: layer numbers only
        mp.pack_main([self.m])
        self.assertEqual(open(out, "rb").read(), want)

    def test_resume_torn_journal_line(self):
        """a journal whose last line was cut by a crash ("1 123" -> "1 1", then no newline): that layer is written again, the others are kept"""
        want, out, layers = self._partial([0, 1])
        prog = out + ".partial.progress"
        txt = open(prog).read().rstrip("\n")
        open(prog, "w").write(txt[:-3])                         # cut inside the last line
        mp.pack_main([self.m])
        self.assertEqual(open(out, "rb").read(), want)
        mp.pack_main([self.m, "--verify"])

    def test_resume_unsampled_source_change_is_not_mixed(self):
        """ENGINE-2024 (Codex b501df42 #1): a model file rewritten with other bytes OUTSIDE the 16 sampled pages (same size and layout, so the sampled CRC
        and the layout match) after layers 0 and 1 were written: the resume must not keep their old bytes beside layer 2's new ones; the result equals a fresh pack"""
        make_gguf(self.m, ne1=32)                          # big enough that 64 samples leave pages unsampled
        want_old, out, layers = self._partial([0, 1])
        files, _ = mp.plan(self.m)
        crc0 = mp.source_crc(files)
        samples = set(mp.sample_offsets(os.path.getsize(self.m)))
        name, fi, src_off, nb2, _ = layers[0]["tensors"][0]
        off = next(o for o in range(src_off, src_off + nb2 * layers[0]["n_expert"]) if o // 4096 * 4096 not in samples)
        with open(self.m, "r+b") as f:                     # rewrite in place, one byte of layer 0, outside every sampled page
            f.seek(off); b = f.read(1); f.seek(off); f.write(bytes([b[0] ^ 0x55]))
        self.assertEqual(mp.source_crc(files), crc0, "the change must be invisible to the sampled check, or this test proves nothing")
        mp.pack_main([self.m])
        got = open(out, "rb").read()
        self.assertNotEqual(got, want_old)
        mp.pack_main([self.m, "--verify"])                 # every slice equals the CURRENT model's bytes
        fresh = os.path.join(self.d, "fresh.njaepack")
        mp.pack_main([self.m, "--out", fresh])
        self.assertEqual(got, open(fresh, "rb").read())

    def test_resume_journal_of_another_generation_is_not_trusted(self):
        """ENGINE-2024: the journal names each model file's generation; a file replaced by a copy of the same bytes (another file id) starts the pack again"""
        want, out, layers = self._partial([0, 1])
        tmp = self.m + ".new"
        with open(self.m, "rb") as f, open(tmp, "wb") as g:
            g.write(f.read())
        os.replace(tmp, self.m)
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mp.pack_main([self.m])
        self.assertNotIn("already written and checked", buf.getvalue())
        got = open(out, "rb").read()
        self.assertEqual(got[256:], want[256:])                                                          # the same bytes; only the header's file time is new
        self.assertEqual(struct.unpack_from("<Q", got, 96)[0], os.stat(self.m).st_mtime_ns)
        mp.pack_main([self.m, "--verify"])

    def test_source_changed_while_packing_is_not_published(self):
        """ENGINE-2024: a model file rewritten while the layers are copied: nothing is published, the journal is dropped"""
        out = os.path.join(self.d, "m.njaepack")
        real = mp.source_stamps
        calls = {"n": 0}
        def stamps(paths, fds=None):
            calls["n"] += 1
            v = real(paths, fds)
            return v + ("x" if calls["n"] > 4 else "")      # the stamps before the layout, after it, after the lock and of the open handles agree; the checks before publishing see a change
        mp.source_stamps = stamps
        try:
            with self.assertRaises(SystemExit) as cm:
                mp.pack_main([self.m])
        finally:
            mp.source_stamps = real
        self.assertIn("changed while the pack was written", str(cm.exception))
        self.assertFalse(os.path.exists(out))
        self.assertFalse(os.path.exists(out + ".partial.progress"))

    def _replace_model(self):
        tmp = self.m + ".new"
        with open(self.m, "rb") as f, open(tmp, "wb") as g:
            g.write(f.read())
        os.replace(tmp, self.m)                            # the same bytes under a new file: another generation

    def test_model_replaced_while_waiting_for_the_lock_is_refused(self):
        """critic-2 bf4df568 N1: the generation is taken before the layout is read; a model replaced while the packer waits for the lock is refused, not recorded
        with its new generation against the old layout"""
        real = mp._lock_file
        def slow_lock(path, out):
            self._replace_model()
            return real(path, out)
        mp._lock_file = slow_lock
        try:
            with self.assertRaises(SystemExit) as cm:
                mp.pack_main([self.m])
        finally:
            mp._lock_file = real
        self.assertIn("while this packer waited for the lock", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.d, "m.njaepack")))

    def test_model_replaced_while_its_layout_is_read_is_refused(self):
        real = mp.plan
        def plan_then_replace(model):
            r = real(model)
            self._replace_model()
            return r
        mp.plan = plan_then_replace
        try:
            with self.assertRaises(SystemExit) as cm:
                mp.pack_main([self.m])
        finally:
            mp.plan = real
        self.assertIn("while its layout was read", str(cm.exception))

    def test_non_ascii_digits_in_the_journal_are_ignored(self):
        """critic-2 bf4df568 N3: '²'.isdigit() is True but int('²') raises: a damaged journal line with such a character is skipped, never a crash"""
        want, out, layers = self._partial([0, 1])
        prog = out + ".partial.progress"
        lines = open(prog, encoding="utf-8").read().rstrip("\n").split("\n")
        with open(prog, "w", encoding="utf-8") as f:
            f.write("\n".join(lines + ["2 1²3", "²", "١ 5", "2\u00b2 7"]) + "\n")
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mp.pack_main([self.m])
        self.assertIn("2 of 3 layers already written and checked", buf.getvalue())
        self.assertEqual(open(out, "rb").read(), want)

    def _linked_fixture(self, which):
        """a finished pack plus a scratch file (partial or journal) that is a hard link to it"""
        mp.pack_main([self.m])
        out = os.path.join(self.d, "m.njaepack")
        good = open(out, "rb").read()
        os.link(out, out + which)
        return out, good

    def test_hard_linked_partial_never_truncates_the_pack(self):
        """ENGINE-2024 (Codex b501df42 #4): a partial file that is a hard link to the published pack: --force is refused, the pack keeps every byte"""
        if not hasattr(os, "link"):
            self.skipTest("no hard links here")
        out, good = self._linked_fixture(".partial")
        with self.assertRaises(SystemExit) as cm:
            mp.pack_main([self.m, "--force"])
        self.assertIn("hard link", str(cm.exception))
        self.assertEqual(open(out, "rb").read(), good)

    def test_hard_linked_journal_never_truncates_the_pack(self):
        if not hasattr(os, "link"):
            self.skipTest("no hard links here")
        out, good = self._linked_fixture(".partial.progress")
        with self.assertRaises(SystemExit) as cm:
            mp.pack_main([self.m, "--force"])
        self.assertIn("hard link", str(cm.exception))
        self.assertEqual(open(out, "rb").read(), good)

    def test_symlinked_partial_is_refused(self):
        mp.pack_main([self.m])
        out = os.path.join(self.d, "m.njaepack")
        good = open(out, "rb").read()
        try:
            os.symlink(out, out + ".partial")
        except (OSError, NotImplementedError):
            self.skipTest("no symbolic links here")
        with self.assertRaises(SystemExit) as cm:
            mp.pack_main([self.m, "--force"])
        self.assertIn("is a link", str(cm.exception))
        self.assertEqual(open(out, "rb").read(), good)

    def test_duplicate_journal_records_read_each_layer_once(self):
        """ENGINE-2024 (Codex b501df42 #14): a journal that repeats a layer's record many times: that layer is read once; two different CRCs for one layer: written again"""
        want, out, layers = self._partial([0, 1])
        prog = out + ".partial.progress"
        lines = open(prog).read().rstrip("\n").split("\n")
        rec0 = next(l for l in lines[1:] if l.startswith("0 "))
        open(prog, "w").write("\n".join([lines[0]] + [rec0] * 50 + lines[1:] + ["1 12345"]) + "\n")     # layer 0 fifty times, layer 1 with a clash
        real = mp.range_crc
        reads = []
        def counting(path, base, size, block=16 << 20):
            reads.append(base)
            return real(path, base, size, block)
        mp.range_crc = counting
        try:
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mp.pack_main([self.m])
        finally:
            mp.range_crc = real
        files, layers = mp.plan(self.m)
        lay, _ = mp.layout(layers, mp.round_up(256 + 512 * len(layers)))
        self.assertEqual(reads.count(lay[0][0]), 1)
        self.assertEqual(reads.count(lay[1][0]), 0, "a layer with two different records is written again, not read")
        self.assertIn("1 of 3 layers already written and checked", buf.getvalue())
        self.assertEqual(open(out, "rb").read(), want)

    def test_oversized_journal_is_not_read(self):
        want, out, layers = self._partial([0, 1])
        prog = out + ".partial.progress"
        with open(prog, "a") as f:
            f.truncate(mp.JOURNAL_MAX + 1)
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mp.pack_main([self.m])
        self.assertNotIn("already written and checked", buf.getvalue())
        self.assertEqual(open(out, "rb").read(), want)

    def test_stale_lock_file_is_not_a_lock(self):
        """a killed packer leaves its lock file behind; the kernel dropped the lock with the process: the next run goes ahead"""
        out = os.path.join(self.d, "m.njaepack")
        open(out + ".lock", "w").write("")
        mp.pack_main([self.m])
        self.assertTrue(os.path.exists(out))

    def test_two_packers_racing_second_is_refused(self):
        """another process holds the lock for the whole run: this one is refused and writes nothing; once it ends, the pack goes ahead"""
        import subprocess
        out = os.path.join(self.d, "m.njaepack")
        code = ("import sys, time; sys.path.insert(0, %r); import moe_cache_pack as mp; f = mp._lock_file(%r, %r); print('held', flush=True); time.sleep(30)"
                % (os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"), out + ".lock", out))
        holder = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(holder.stdout.readline().strip(), "held")
            with self.assertRaises(SystemExit) as cm:
                mp.pack_main([self.m])
            self.assertIn("another njae pack is already writing", str(cm.exception))
            self.assertFalse(os.path.exists(out) or os.path.exists(out + ".partial"))
        finally:
            holder.kill()
            holder.wait()
        mp.pack_main([self.m])
        self.assertTrue(os.path.exists(out))

    def test_lock_file_is_kept_and_a_late_waiter_cannot_share_the_lock(self):
        """the lock file is never removed: a packer that opened it before the holder finished, and a third packer that starts after, reach the same file, so only one of the two gets the lock"""
        out = os.path.join(self.d, "m.njaepack")
        holder = mp._lock_file(out + ".lock", out)
        waiter = open(out + ".lock", "a+b")              # opened while the holder is still running (it has not tried the lock yet)
        mp._release_lock(holder)                          # the holder is done
        self.assertTrue(os.path.exists(out + ".lock"), "the lock file stays")
        self.assertEqual(os.path.getsize(out + ".lock"), 0)
        third = mp._lock_file(out + ".lock", out)         # a third packer starts and takes the lock
        try:
            if os.name == "nt":
                import msvcrt
                waiter.seek(0)
                with self.assertRaises(OSError):
                    msvcrt.locking(waiter.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                with self.assertRaises(OSError):
                    fcntl.flock(waiter, fcntl.LOCK_EX | fcntl.LOCK_NB)      # the old waiter is refused: it is the same file
        finally:
            waiter.close()
            mp._release_lock(third)
        mp.pack_main([self.m])
        self.assertTrue(os.path.exists(out))
        self.assertTrue(os.path.exists(out + ".lock"), "a finished pack leaves the lock file")

    def test_second_packer_is_refused(self):
        out = os.path.join(self.d, "m.njaepack")
        held = mp._lock_file(out + ".lock", out)
        try:
            with self.assertRaises(SystemExit) as cm:
                mp.pack_main([self.m])
            self.assertIn("another njae pack is already writing", str(cm.exception))
            self.assertFalse(os.path.exists(out) or os.path.exists(out + ".partial"))
        finally:
            held.close()
        mp.pack_main([self.m])
        self.assertTrue(os.path.exists(out))

    def test_disk_too_small(self):
        import shutil
        real = shutil.disk_usage
        shutil.disk_usage = lambda p: shutil._ntuple_diskusage(100, 99, 1)
        try:
            with self.assertRaises(SystemExit):
                mp.pack_main([self.m])
        finally:
            shutil.disk_usage = real
        self.assertFalse(os.path.exists(os.path.join(self.d, "m.njaepack")))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--make-gguf":
        make_gguf(sys.argv[2])
        sys.exit(0)
    unittest.main()
