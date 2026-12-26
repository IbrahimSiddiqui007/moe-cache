#!/usr/bin/env python3
"""LAUNCHER-1813 (rule 8): a switch given both on and off (--ngram ... --no-ngram, --mtp ... --no-mtp) is kept by argparse as the last one, silently.
The launcher now says which one wins. A test spec appended --no-ngram after --ngram and two PC arms ran with n-gram off (DEFAULTS-1761 VOID, 12-26).
   python3 tests/switch_conflict_test.py"""
import contextlib, io, os, sys, tempfile
import launcher_src  # noqa: E402  (CLEANUP-1697)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "tests"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

c = mc.switch_conflicts
check(c(["m.gguf", "--ngram", "--no-ngram"]) == ["moe-cache: both --ngram and --no-ngram given: the last one (--no-ngram) wins, so n-gram drafting is off"], "--ngram then --no-ngram: off wins, said")
check(c(["--no-ngram", "m.gguf", "--ngram"]) == ["moe-cache: both --ngram and --no-ngram given: the last one (--ngram) wins, so n-gram drafting is on"], "--no-ngram then --ngram: on wins, said")
check(c(["--mtp", "--no-mtp"]) == ["moe-cache: both --mtp and --no-mtp given: the last one (--no-mtp) wins, so MTP drafting is off"], "--mtp then --no-mtp: said")
check(len(c(["--mtp", "--no-mtp", "--no-ngram", "--ngram"])) == 2, "both pairs: two lines")
check(c(["--no-mtp", "--no-ngram", "--no-mtp"]) == [], "no conflict (an off switch twice): no line")
check(c(["--ngram"]) == [] and c([]) == [], "one switch: no line")

# the real parse path: the line is printed, and the parsed value follows the last switch
d = tempfile.mkdtemp()
model = os.path.join(d, "m.gguf"); open(model, "wb").write(b"GGUF")
for order, want in ((["--ngram", "--no-ngram"], False), (["--no-ngram", "--ngram"], True)):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a, ex, argv = mc.parse_server([model, "--llama-server", os.path.join(d, "llama-server")] + order)
    check(a.ngram is want, "parse_server %s: ngram=%s" % (" ".join(order), want))
    check("both --ngram and --no-ngram given: the last one (%s) wins" % order[-1] in err.getvalue(), "parse_server %s: the line is printed" % " ".join(order))
err = io.StringIO()
with contextlib.redirect_stderr(err):
    mc.parse_server([model, "--llama-server", os.path.join(d, "llama-server"), "--ngram", "--", "--no-ngram"])
check("both --ngram" not in err.getvalue(), "a llama-server argument after -- is not counted")
print("switch conflict test: %d problem(s)" % len(fails))
sys.exit(1 if fails else 0)
