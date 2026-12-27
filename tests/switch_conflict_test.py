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

# the real parse path: the value follows the last switch, parse_server prints nothing itself (critic 2baa32c4 F1/F2: the re-plans parse again), and
# a.switch_conflicts holds the line that server() prints once for the user's own command line
d = tempfile.mkdtemp()
model = os.path.join(d, "m.gguf"); open(model, "wb").write(b"GGUF")
LS = ["--llama-server", os.path.join(d, "llama-server")]
def parsed(args):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a, ex, argv = mc.parse_server(args)
    return a, err.getvalue()
for order, want in ((["--ngram", "--no-ngram"], False), (["--no-ngram", "--ngram"], True)):
    a, err = parsed([model] + LS + order)
    check(a.ngram is want, "parse_server %s: ngram=%s" % (" ".join(order), want))
    check(any("the last one (%s) wins" % order[-1] in x for x in a.switch_conflicts), "parse_server %s: the line is in a.switch_conflicts" % " ".join(order))
    check("both --" not in err, "parse_server %s: prints nothing itself (two parses never print twice)" % " ".join(order))
a, err = parsed([model] + LS + ["--ngram", "--", "--no-ngram"])
check(a.switch_conflicts == [], "a llama-server argument after -- is not counted")
a, err = parsed(mc._with_no_mtp([model] + LS + ["--mtp"]))
check("both --mtp" not in err, "the MTP re-plan (_with_no_mtp adds --no-mtp) prints nothing for a user who gave only --mtp")
a, err = parsed([model] + LS + ["--mtp"])
check(a.switch_conflicts == [], "--mtp alone: no line")
a, err = parsed([model] + LS + ["--ngr", "--no-ngram"])      # N1: an abbreviation, as argparse reads it
check(a.ngram is False and any("both --ngram and --no-ngram" in x for x in a.switch_conflicts), "--ngr (abbreviated) with --no-ngram: the line too")
# N2: pairs with separate dests and a fixed rule: the line names the rule, whatever the order
check(c(["--no-auto-fit", "--auto-fit"]) == ["moe-cache: both --auto-fit and --no-auto-fit given: --auto-fit wins (whatever the order), so auto-fit for a dense model is on"], "--auto-fit pair: rule named")
check(c(["--no-long-prompt", "--long-prompt"]) == ["moe-cache: both --long-prompt and --no-long-prompt given: --no-long-prompt wins (whatever the order), so long-prompt mode is off"], "--long-prompt pair: rule named")
check(c(["--no-share-ram", "--share-ram"]) == ["moe-cache: both --share-ram and --no-share-ram given: --no-share-ram wins (whatever the order), so the other-servers RAM check is off"], "--share-ram pair: rule named")
# server() prints a.switch_conflicts right after its first parse, and parse_server itself never prints them
src = launcher_src.read_launcher_src()
i = src.index("def server(argv):")
check('for line in getattr(a, "switch_conflicts", []):' in src[i:i + 400], "server() prints the lines after its first parse")
j = src.index("def parse_server(argv):"); k = src.index("\ndef ", j + 10)
check("print(line" not in src[j:k], "parse_server prints no conflict line")
print("switch conflict test: %d problem(s)" % len(fails))
sys.exit(1 if fails else 0)
