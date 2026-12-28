#!/usr/bin/env python3
"""moe_cache.py update --apply (bin/moe_cache_update.py): a fake release folder served through file://, the real install.sh. Checks: a copy the
installer did not put there is refused, same version is a no-op, --dry-run downloads nothing, a good update installs the new version and keeps
the previous one in versions/, a damaged package makes the installer refuse and leaves the old install working. Linux only.
   python3 tests/update_apply_test.py"""
import hashlib, io, os, re, shutil, subprocess, sys, tarfile, tempfile
if not sys.platform.startswith("linux"):
    print("update --apply test: Linux only, skipped"); sys.exit(0)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_update as up
T = tempfile.mkdtemp(prefix="moe-update-apply-")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def release(ver, tamper=False, modules=True):
    d = os.path.join(T, "rel-" + ver + ("-bad" if tamper else "") + ("" if modules else "-nomod")); os.makedirs(d, exist_ok=True)
    n = f"moe-cache-v{ver}-ggml0.26-linux-x86_64"
    py = f'import sys\nprint("moe-cache {ver}" if sys.argv[1:2] == ["--version"] else "args")\n'.encode()
    with tarfile.open(os.path.join(d, n + ".tar.gz"), "w:gz") as tf:
        ti = tarfile.TarInfo(n + "/bin/moe_cache.py"); ti.size = len(py); ti.mode = 0o755; tf.addfile(ti, io.BytesIO(py))
        for m in (up.KIT_MODULES.split(", ")[1:] if modules else []):      # stand-ins for the launcher modules the check imports
            ti = tarfile.TarInfo(f"{n}/bin/{m}.py"); ti.size = 5; tf.addfile(ti, io.BytesIO(b"pass\n"))
    h = hashlib.sha256(open(os.path.join(d, n + ".tar.gz"), "rb").read()).hexdigest()
    open(os.path.join(d, "SHA256SUMS"), "w").write(("0" * 64 if tamper else h) + f"  {n}.tar.gz\n")
    open(os.path.join(d, "install.sh"), "w").write(open(os.path.join(HERE, "install.sh")).read())
    return d

prefix, bindir, home = os.path.join(T, "data", "moe-cache"), os.path.join(T, "home", "bin"), os.path.join(T, "home")
os.makedirs(bindir)
# RELEASE-686: a fake `gh` first on PATH (FAKE_GH_AUTH / FAKE_GH_VERIFY = exit codes), and a PATH without any gh
FAKEBIN = os.path.join(T, "fakebin"); os.makedirs(FAKEBIN)
open(os.path.join(FAKEBIN, "gh"), "w").write('''#!/bin/sh
case "$1 $2" in
  "auth status") exit ${FAKE_GH_AUTH_STATUS:-0};;   # exits 1 when ANY saved account is bad, whatever the active one can do: never the gate
  "attestation verify") echo "$@" >> "${FAKE_GH_LOG:-/dev/null}"
    [ -z "${FAKE_GH_OLD:-}" ] || { echo 'unknown command "attestation" for "gh"' >&2; exit 1; }   # an old gh
    [ "${FAKE_GH_AUTH:-0}" = 0 ] || { echo "To get started with GitHub CLI, please run:  gh auth login" >&2; exit 4; }   # no working login
    case "$*" in *"${FAKE_GH_NET_FOR:-@@none@@}"*) echo 'Error: Get "https://api.github.com/x": dial tcp: lookup api.github.com: no such host' >&2; exit 1;; esac      # one file cannot be checked (F5d)
    echo "Loaded digest sha256:abc for file (progress text on stderr, as the real gh prints)" >&2
    [ -z "${FAKE_GH_MSG:-}" ] || echo "$FAKE_GH_MSG" >&2; exit ${FAKE_GH_VERIFY:-0};;
esac
exit 1
'''); os.chmod(os.path.join(FAKEBIN, "gh"), 0o755)
NOGH = os.path.join(T, "nogh"); os.makedirs(NOGH)
for tool in "bash sh python3 tar gzip sha256sum awk sed grep cut head tail tr cat ls mkdir mktemp rm mv cp ln chmod readlink dirname basename uname id sort curl wget ldconfig rmdir nproc env printf test find xargs date".split():
    w = shutil.which(tool)
    if w and not os.path.exists(os.path.join(NOGH, tool)):
        os.symlink(w, os.path.join(NOGH, tool))
GH_LOG = os.path.join(T, "gh.log")
env = dict(os.environ, HOME=home, PATH=FAKEBIN + ":" + os.environ["PATH"], FAKE_GH_LOG=GH_LOG)
def say_to_str(fn):
    buf, old = io.StringIO(), up.say
    up.say = lambda m: buf.write(m + "\n")
    try:
        rc = fn()
    finally:
        up.say = old
    return rc, buf.getvalue()

# a checkout is not an installed copy
rc, out = say_to_str(lambda: up.apply("9.9.1", HERE, tag="v9.9.2", yes=True, env=env))
check(rc == 1 and "not put here by the moe-cache installer" in out, "a checkout / unpacked copy is refused")

# install 9.9.1 with the installer, as a user would
r1 = release("9.9.1")
subprocess.run(["bash", os.path.join(r1, "install.sh"), "--prefix", prefix, "--bin-dir", bindir, "--no-apt"], env=dict(env, MOE_CACHE_BASE_URL="file://" + r1, MOE_CACHE_REF="v9.9.1"),
               capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120, check=True)
here1 = os.path.join(prefix, "versions", "moe-cache-v9.9.1-ggml0.26-linux-x86_64")
lay = up.installed_layout(here1, False, env)
check(lay and lay["kind"] == "linux" and lay["prefix"] == prefix and lay["command"] == os.path.join(bindir, "moe-cache"), f"the installed layout is read from .installed ({lay})")

rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.1", yes=True, env=env))
check(rc == 0 and "already the newest" in out, "same version: nothing to do")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", dry=True, env=env, base_url="file://" + release("9.9.2")))
check(rc == 0 and "nothing was downloaded" in out and os.listdir(os.path.join(prefix, "versions")) == [os.path.basename(here1)], "--dry-run changes nothing")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=False, env=env, tty=False, base_url="file://" + release("9.9.2")))
check(rc == 1 and "--yes" in out, "without a terminal and without --yes it stops")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="1.2.3; rm -rf", yes=True, env=env))
check(rc == 1 and "does not look like a release tag" in out, "a strange tag is refused")

# a damaged package: the installer refuses, the old install keeps working
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=env, base_url="file://" + release("9.9.2", tamper=True)))
check(rc != 0 and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.1", "a damaged package is refused and 9.9.1 still runs")

# RELEASE-686: no silent skip of the attestation: gh missing / not logged in / verify failing stop the update before the installer runs,
# unless --yes-unverified (unverified=True) or MOE_CACHE_ALLOW_UNVERIFIED=1; the installer's sha256 check is never skipped
r2 = release("9.9.2"); vers_before = sorted(os.listdir(os.path.join(prefix, "versions")))
def still_9_9_1():
    return sorted(os.listdir(os.path.join(prefix, "versions"))) == vers_before and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.1"
# PACKAGING-1627 (owner box E-242): a check that could not run no longer refuses; --require-attestation (require_attestation=True / MOE_CACHE_REQUIRE_ATTESTATION=1) is the strict mode; a FAILED verification always refuses
for label, extra, why, strict in (("gh not installed", dict(PATH=NOGH), "is not installed", True), ("gh not logged in", dict(FAKE_GH_AUTH="1"), "not logged in", True), ("gh verify fails", dict(FAKE_GH_VERIFY="1"), "verify FAILED", False)):
    rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, require_attestation=strict, env=dict(env, **extra), base_url="file://" + r2))
    check(rc == 1 and "REFUSED" in out and "NOT checked" in out and why in out and still_9_9_1(), f"{label}{' (strict)' if strict else ''}: update refused, says what was not checked, nothing changed")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, PATH=NOGH, MOE_CACHE_REQUIRE_ATTESTATION="1"), base_url="file://" + r2))
check(rc == 1 and "REFUSED" in out and "--require-attestation" in out and still_9_9_1(), "MOE_CACHE_REQUIRE_ATTESTATION=1 is the strict mode too")
# the PC bug (2026-11-06): `gh auth status` fails for a bad second account, the active login works: the update goes on (verify decides)
st, note = up.attestation(os.path.join(r2, [f for f in os.listdir(r2) if f.endswith(".tar.gz")][0]), env=dict(env, FAKE_GH_AUTH_STATUS="1"))
check(st == "verified", f"update check: gh auth status failing does not skip the attestation ({st}: {note})")
open(GH_LOG, "w").close()
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", dry=True, env=dict(env, PATH=NOGH), base_url="file://" + r2))
check(rc == 0 and "nothing was downloaded" in out, "--dry-run does not need gh")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, PATH=NOGH), base_url="file://" + release("9.9.2", tamper=True), unverified=True))
check(rc != 0 and "the installer stopped" in out and "WARNING: going on without" in out and still_9_9_1(), "--yes-unverified never skips sha256: a damaged package is still refused by the installer")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, FAKE_GH_VERIFY="1", MOE_CACHE_ALLOW_UNVERIFIED="1"), base_url="file://" + r2))
check(rc == 1 and "REFUSED" in out and "FAILED" in out and "nothing overrides it" in out and still_9_9_1(), "MOE_CACHE_ALLOW_UNVERIFIED=1 does NOT override a verification that ran and FAILED")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, unverified=True, env=dict(env, FAKE_GH_VERIFY="1"), base_url="file://" + r2))
check(rc == 1 and "nothing overrides it" in out and still_9_9_1(), "--yes-unverified does NOT override a failed verification either")
net = dict(env, FAKE_GH_VERIFY="1", FAKE_GH_MSG="dial tcp: lookup api.github.com: no such host")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, require_attestation=True, env=net, base_url="file://" + r2))
check(rc == 1 and "REFUSED" in out and "could not reach GitHub" in out and still_9_9_1(), "GitHub unreachable (the check could not run), strict: refused")
open(GH_LOG, "w").close()
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, unverified=True, env=net, base_url="file://" + r2))
check(rc == 0 and "WARNING" in out and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.2", "a verify that could not run (GitHub unreachable) + --yes-unverified: updates, with a warning")
check("--signer-workflow IbrahimSiddiqui007/moe-cache/.github/workflows/release.yml" in open(GH_LOG).read(), "gh attestation verify is called with the pinned --signer-workflow")
# put 9.9.1 back for the rest of the test
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
shutil.rmtree(os.path.join(prefix, "versions", "moe-cache-v9.9.2-ggml0.26-linux-x86_64"), ignore_errors=True)
# PACKAGING-1627: GitHub unreachable and NO flag: the update goes on on the sha256 check alone and says so
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=net, base_url="file://" + r2))
check(rc == 0 and "the build is NOT checked" in out and "NOT checked" in out and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.2", "PACKAGING-1627: a check that could not run, no flag: updates on the sha256 check alone, with the words")
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
shutil.rmtree(os.path.join(prefix, "versions", "moe-cache-v9.9.2-ggml0.26-linux-x86_64"), ignore_errors=True)
vers_before = sorted(os.listdir(os.path.join(prefix, "versions")))
# a cut-off installer script (Content-Length says more than arrived) is refused, never run
import http.server, threading
class Cut(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"#!/bin/sh\n" + b"echo hi\n" * 100
        self.send_response(200); self.send_header("Content-Length", str(len(body) + 5000)); self.end_headers(); self.wfile.write(body); self.wfile.flush()
        self.close_connection = True
    def log_message(self, *a): pass
srv = http.server.HTTPServer(("127.0.0.1", 0), Cut); threading.Thread(target=srv.serve_forever, daemon=True).start()
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=env, base_url=f"http://127.0.0.1:{srv.server_port}"))
srv.shutdown()
check(rc == 1 and "incompletely" in out and still_9_9_1(), "an installer script cut off by the connection (Content-Length not reached) is refused, nothing changed")
# a mirror folder with a working gh: the installer script is verified (not skipped because of the mirror)
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=env, base_url="file://" + r2, dry=False))
check(rc == 0 and "build attestation of the installer verified" in out and "install.sh" in open(GH_LOG).read(), "a mirror with a working gh: verified, not skipped")
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
shutil.rmtree(os.path.join(prefix, "versions", "moe-cache-v9.9.2-ggml0.26-linux-x86_64"), ignore_errors=True)
# RELEASE-686 (2026-11-12): an old gh (no `attestation` command) is a skipped check with its own words, not a failed one; a build of a release compares as that release;
# an unparseable running version fails closed for an explicit --tag; a mirror over plain http is refused
st, note = up.attestation(os.path.join(r2, [f for f in os.listdir(r2) if f.endswith(".tar.gz")][0]), env=dict(env, FAKE_GH_OLD="1"))
check(st == "skipped" and "too old" in note, f"an old gh without `attestation` is skipped with 'too old', not 'FAILED' ({st}: {note})")
check(up.version_key("0.3.6+dirty") == up.version_key("0.3.6") and up.version_key("0.3.6-5-gabc1234-dirty") is None and up.version_key("0.3.6-beta2") != up.version_key("0.3.6"),
      "a +dirty build compares as its release; a git-describe form (commits after the release) stays unparseable; a real pre-release is not the release")
rc, out = say_to_str(lambda: up.apply("local-build", here1, tag="v9.9.0", yes=True, dry=True, env=env, base_url="file://" + release("9.9.0")))
check(rc == 1 and "not a release number" in out and "--allow-downgrade" in out, "a running version that is no release number refuses an explicit --tag (fails closed)")
rc, out = say_to_str(lambda: up.apply("local-build", here1, tag="v9.9.0", yes=True, dry=True, allow_downgrade=True, env=env, base_url="file://" + release("9.9.0")))
check(rc == 0 and "nothing was downloaded" in out, "--allow-downgrade lets it through")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, MOE_CACHE_BASE_URL="http://example.invalid/mirror")))
check(rc == 1 and "not https" in out, "a plain-http MOE_CACHE_BASE_URL is refused")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, MOE_CACHE_BASE_URL="http://localhost:80@example.invalid/m")))
check(rc == 1 and "not https" in out, "...also with a user part that makes localhost look like the host")
# RELEASE-691: a downgrade needs --allow-downgrade; roll_back never points `current` at a folder that is not there
k = up.version_key
check(k("v0.3.6") > k("0.3.6-beta2") > k("0.3.6-beta1") and k("0.3.10") > k("0.3.9") and k("0.3.6-beta10") > k("0.3.6-beta2") and k("1.0") == k("1.0.0") and k("junk") is None and k("0.3.7-beta1") > k("0.3.6"),
      "version order: final after its pre-releases, 0.3.10 after 0.3.9, beta10 after beta2")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.0", yes=True, env=env, base_url="file://" + release("9.9.0")))
check(rc == 1 and "downgrade" in out and "--allow-downgrade" in out and os.listdir(os.path.join(prefix, "versions")) == [os.path.basename(here1)], "a downgrade (v9.9.0 over 9.9.1) is refused, nothing downloaded or changed")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.0", yes=True, dry=True, env=env, allow_downgrade=True, base_url="file://" + release("9.9.0")))
check(rc == 0 and "nothing was downloaded" in out and "downgrade" not in out, "--allow-downgrade lets it through (dry run)")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.1-beta1", yes=True, env=env))
check(rc == 1 and "downgrade" in out, "the final release over its own pre-release tag is a downgrade too")
rc, out = say_to_str(lambda: up.apply("9.9.1-beta1", here1, tag="v9.9.1", yes=True, dry=True, env=env, base_url="file://" + release("9.9.1")))
check(rc == 0 and "downgrade" not in out, "a pre-release over to its final release is an upgrade")

rb = os.path.join(T, "rb"); os.makedirs(os.path.join(rb, "versions", "new")); os.makedirs(os.path.join(rb, "versions", "old"))
os.symlink(os.path.join("versions", "new"), os.path.join(rb, "current"))
err = up.roll_back({"kind": "linux", "prefix": rb, "previous": "gone"})
check(err and "does not exist" in err and os.readlink(os.path.join(rb, "current")) == "versions/new" and not os.path.lexists(os.path.join(rb, ".current.back")),
      "roll_back to a missing folder: refused, `current` untouched, no stray link")
err = up.roll_back({"kind": "linux", "prefix": rb, "previous": "old"})
check(err == "" and os.readlink(os.path.join(rb, "current")) == "versions/old", "roll_back to an existing folder switches `current`")
# the Windows branch (plain renames; runs on Linux too): the root is never left without a kit
rw = os.path.join(T, "rw"); os.makedirs(os.path.join(rw, "kit")); os.makedirs(os.path.join(rw, "kit.prev"))
open(os.path.join(rw, "kit", "id"), "w").write("new"); open(os.path.join(rw, "kit.prev", "id"), "w").write("old")
real, calls = os.rename, []
def flaky(a, b):
    calls.append(a)
    if len(calls) == 2:
        raise OSError("simulated: the second rename is refused")
    return real(a, b)
os.rename = flaky
try:
    err = up.roll_back({"kind": "windows", "root": rw})
finally:
    os.rename = real
check(err and open(os.path.join(rw, "kit", "id")).read() == "new" and os.path.isdir(os.path.join(rw, "kit.prev")) and not os.path.exists(os.path.join(rw, "kit.failed")),
      "windows roll_back: when the second rename fails the first is undone (kit is still there)")
err = up.roll_back({"kind": "windows", "root": rw})
check(err == "" and open(os.path.join(rw, "kit", "id")).read() == "old" and open(os.path.join(rw, "kit.failed", "id")).read() == "new", "windows roll_back: kit and kit.prev trade places, the failed kit is kept")

# a package that unpacks but whose launcher modules do not import: the check after the swap puts the old version back
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.3", yes=True, env=env, base_url="file://" + release("9.9.3", modules=False)))
check(rc == 1 and "failed its check" in out and "went back to 9.9.1" in out and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.1", f"a version that fails the check is rolled back ({out.strip()[-160:]})")

# the real update
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=env, base_url="file://" + release("9.9.2")))
check(rc == 0 and subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.2", f"update to 9.9.2 ({out.strip()[-120:]})")
check(sorted(os.listdir(os.path.join(prefix, "versions"))) == ["moe-cache-v9.9.1-ggml0.26-linux-x86_64", "moe-cache-v9.9.2-ggml0.26-linux-x86_64"], "...the previous version is kept in versions/")
check("ln -sfn versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64" in out, "...and the roll-back command is printed")
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
check(subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True).stdout.strip() == "moe-cache 9.9.1", "...and that command really rolls back")

# RELEASE-1381: the release's REAL launcher (its --version print, with a BUILD_COMMIT as a release kit has) passes the check after the swap. Updaters
# installed with 0.3.8 - 0.3.9.2 compare line 1 of --version with 'moe-cache X.Y.Z' exactly, so line 1 must stay bare; the commit goes on line 2.
def real_release(ver, commit="abc123456"):
    d = os.path.join(T, "rel-real-" + ver); os.makedirs(d, exist_ok=True)
    n = f"moe-cache-v{ver}-ggml0.26-linux-x86_64"
    with tarfile.open(os.path.join(d, n + ".tar.gz"), "w:gz") as tf:
        def put(name, data, mode=0o644):
            ti = tarfile.TarInfo(f"{n}/{name}"); ti.size = len(data); ti.mode = mode; tf.addfile(ti, io.BytesIO(data))
        for f in sorted(os.listdir(os.path.join(HERE, "bin"))):
            if f.endswith(".py"):
                data = open(os.path.join(HERE, "bin", f), "rb").read()
                if f == "moe_cache.py":
                    data, hit = re.subn(rb'(?m)^VERSION = "[^"]*"', b'VERSION = "' + ver.encode() + b'"', data)
                    assert hit == 1
                put("bin/" + f, data, 0o755)
        for f in sorted(os.listdir(os.path.join(HERE, "planner"))):
            if f.endswith(".py"):
                put("planner/" + f, open(os.path.join(HERE, "planner", f), "rb").read())
        put("BUILD_COMMIT", (commit + "\n").encode())
        put("models.json", open(os.path.join(HERE, "models.json"), "rb").read())      # the launcher reads it at import
    h = hashlib.sha256(open(os.path.join(d, n + ".tar.gz"), "rb").read()).hexdigest()
    open(os.path.join(d, "SHA256SUMS"), "w").write(h + f"  {n}.tar.gz\n")
    open(os.path.join(d, "install.sh"), "w").write(open(os.path.join(HERE, "install.sh")).read())
    return d
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.3", yes=True, env=env, base_url="file://" + real_release("9.9.3")))
check(rc == 0, f"a release with the real launcher and a commit label passes the check ({out.strip()[-200:]})")
shown = subprocess.run([os.path.join(bindir, "moe-cache"), "--version"], capture_output=True, text=True, env=env).stdout.splitlines()
check(shown == ["moe-cache 9.9.3", "commit abc123456"], f"...its --version: line 1 bare (what installed updaters compare), line 2 the commit ({shown})")
subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)

# ...and the check itself accepts what published releases print: bare (up to 0.3.7), labelled (0.3.8 - 0.3.9.2) and two lines; nothing else
class R:
    def __init__(self, out): self.returncode, self.stdout, self.stderr = 0, out, ""
for printed, ok in (("moe-cache 9.9.2\n", True), ("moe-cache 9.9.2 (commit abc123456)\n", True), ("moe-cache 9.9.2 (commit abc123456-dirty)\n", True),
                    ("moe-cache 9.9.2\ncommit abc123456\n", True), ("moe-cache 9.9.20\n", False), ("moe-cache 9.9.1 (commit abc123456)\n", False),
                    ("moe-cache 9.9.2 (something else)\n", False), ("", False)):
    bad = up.verify_new({"kind": "linux", "prefix": prefix}, "v9.9.2", "x", run=lambda cmd, **k: R(printed if cmd[-1] == "--version" else ""))
    check((bad == "") == ok, f"after the swap, {printed!r} is {'accepted' if ok else 'refused'}")

# ---- PACKAGING-1627 review (plan_0400_review.md) F2, F3, F5, F7, F8, F9
def back_to_991():
    subprocess.run(["ln", "-sfn", "versions/moe-cache-v9.9.1-ggml0.26-linux-x86_64", os.path.join(prefix, "current")], check=True)
    for v in ("9.9.2", "9.9.5", "9.9.6"):
        shutil.rmtree(os.path.join(prefix, "versions", f"moe-cache-v{v}-ggml0.26-linux-x86_64"), ignore_errors=True)
def listed(ver, bad=False):
    d = release(ver)
    h = hashlib.sha256(open(os.path.join(d, "install.sh"), "rb").read()).hexdigest()
    open(os.path.join(d, "SHA256SUMS"), "a").write(("0" * 64 if bad else h) + "  install.sh\n")
    return d
# F3: classification with REAL gh 2.107 strings (captured 12-21 on the laptop: scratchpad gh_*.txt), and the failed text wins when it shares a word with a "could not run" one
tar2 = os.path.join(r2, [f for f in os.listdir(r2) if f.endswith(".tar.gz")][0])
REAL = {
    "no attestation (HTTP 404)": ('Error: HTTP 404: Not Found (https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891?per_page=30&predicate_type=x)', "failed"),
    "offline (proxy)": ('Error: Get "https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891": proxyconnect tcp: dial tcp 127.0.0.1:9: connect: connection refused', "skipped"),
    "bad token (401)": ('Error: HTTP 401: Bad credentials (https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/attestations/sha256:5891)', "skipped"),
    "no login": ('To get started with GitHub CLI, please run:  gh auth login\nAlternatively, populate the GH_TOKEN environment variable with a GitHub API authentication token.', "skipped"),
    "old gh": ('unknown command "attestation verify x -R y" for "gh"', "skipped"),
    "old gh without --source-ref": ('unknown flag: --source-ref', "skipped"),
    "wrong tag (real gh 2.107, captured by the critic)": ('Error: expected SourceRepositoryRef to be refs/tags/v0.4.0, got refs/tags/v0.3.10.2', "failed"),
    "wrong workflow (real gh 2.107, captured by the critic)": ('Error: verifying with issuer "sigstore.dev"', "failed"),
    "failed text that also has a network word": ('Error: HTTP 404: Not Found; the request timed out once before', "failed"),
    "explicit verification failure": ('Error: verification failed: the attestation does not match the file', "failed"),
}
for label, (msg, want) in REAL.items():
    st, note = up.attestation(tar2, env=dict(env, FAKE_GH_VERIFY="1", FAKE_GH_MSG=msg))
    check(st == want, f"F3: real gh text '{label}' is {want} ({st}: {note[:90]})")
st, note = up.attestation(tar2, env=dict(env, FAKE_GH_VERIFY="1", FAKE_GH_MSG="unknown flag: --source-ref"))
check("too old for --source-ref" in note and "no `attestation` command" not in note, "L3: a gh with the attestation command but without --source-ref gets its own wording")
# F7: the tag is pinned
open(GH_LOG, "w").close()
up.attestation(tar2, env=env, tag="v9.9.2")
check("--source-ref refs/tags/v9.9.2" in open(GH_LOG).read(), "F7: gh attestation verify is called with --source-ref refs/tags/<tag>")
# F5a: gh NOT installed and no flag: update goes through (installer script not listed: older release), with the words
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, PATH=NOGH), base_url="file://" + r2))
check(rc == 0 and "NOT checked: install.sh itself" in out and "SHA256SUMS has no line for install.sh" in out and "a release changed by someone with access" in out and "--require-attestation" in out, f"F5a/F2: no gh, no flag: updates, says the installer script and the build were not checked ({out.strip()[-160:]})")
check("trusted" in out, "F8: a mirror (base_url given) is named as trusted")
back_to_991()
# F2: the installer script is listed in SHA256SUMS: checked; a wrong hash is refused and nothing runs
r5 = listed("9.9.5")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.5", yes=True, env=dict(env, PATH=NOGH), base_url="file://" + r5))
check(rc == 0 and "install.sh matches the release's SHA256SUMS" in out and "NOT checked: who built install.sh" in out, f"F2: no gh, the script is listed: checked against SHA256SUMS ({out.strip()[-200:]})")
back_to_991()
r6 = listed("9.9.6", bad=True)
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.6", yes=True, env=dict(env, PATH=NOGH), base_url="file://" + r6))
check(rc == 1 and "REFUSED" in out and "is not the one in SHA256SUMS" in out and still_9_9_1(), "F2: the script does not match its SHA256SUMS line: refused before it runs, nothing changed")
# F5b: a gh that is too old, end to end: default updates, strict refuses
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, require_attestation=True, env=dict(env, FAKE_GH_OLD="1"), base_url="file://" + r2))
check(rc == 1 and "REFUSED" in out and "too old" in out and still_9_9_1(), "F5b: gh too old, strict: refused, nothing changed")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, FAKE_GH_OLD="1"), base_url="file://" + r2))
check(rc == 0 and "too old" in out, "F5b: gh too old, default: updates on the sha256 checks, says why")
back_to_991()
# F5d: strict reaches the installer: the script verifies, the package cannot be checked (offline for the tarball only): the installer refuses, the old version stays
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, require_attestation=True, env=dict(env, FAKE_GH_NET_FOR=".tar.gz"), base_url="file://" + r2))
check(rc != 0 and "the installer stopped" in out and still_9_9_1(), "F5d: --require-attestation is passed to the installer: a verified script and an unverifiable package is refused")
rc, out = say_to_str(lambda: up.apply("9.9.1", here1, tag="v9.9.2", yes=True, env=dict(env, FAKE_GH_NET_FOR=".tar.gz"), base_url="file://" + r2))
check(rc == 0, "F5d: the same without strict: the update goes on")
back_to_991()
# F5c: the CLI flag exists and reaches apply (bin/moe_cache.py update --apply --require-attestation)
mc_py = os.path.join(HERE, "bin", "moe_cache.py")
r = subprocess.run([sys.executable, mc_py, "update", "--help"], capture_output=True, text=True, env=env)
check("--require-attestation" in r.stdout and "unattended" in r.stdout and "kept for old command lines" in r.stdout, "F5c/F9: the update help names --require-attestation (for unattended runs) and says --yes-unverified is kept for old command lines")

print("FAIL: " + "; ".join(fails) if fails else "update --apply: all checks passed")
sys.exit(1 if fails else 0)
