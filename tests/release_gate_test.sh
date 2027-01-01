#!/bin/bash
# tools/release_gate.sh with a fake gh (RELEASE-687): a run counts only when its artifact `tested-sha` equals the commit being released.
#   tests/release_gate_test.sh
cd "$(dirname "$0")/.." || exit 1
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fails=0
ok() { echo "  ok   $1"; }
bad() { echo "  FAIL $1"; fails=$((fails+1)); }
chk() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }
A=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa; B=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
mkdir -p "$T/bin" "$T/data"
# data/<workflow>.runs = run ids, newest first; data/<id>.sha = the tested-sha artifact of that run (no file = the run has no artifact)
cat > "$T/bin/gh" <<'GH'
#!/bin/bash
D="${FAKE_DATA:?}"
case "$1 $2" in
  "run list") w=""; while [ $# -gt 0 ]; do [ "$1" = -w ] && w="$2"; shift; done; [ -f "$D/$w.runs" ] && tr ' ' '\n' < "$D/$w.runs" | grep . ; exit 0;;
  "run download") id="$3"; dest=""; while [ $# -gt 0 ]; do [ "$1" = -D ] && dest="$2"; shift; done
                  [ -f "$D/$id.sha" ] || { echo "no artifact" >&2; exit 1; }; mkdir -p "$dest"; cp "$D/$id.sha" "$dest/tested-sha.txt"; exit 0;;
esac
exit 1
GH
chmod +x "$T/bin/gh"
run() { GATE_SKIP_LOST_WORK=1 FAKE_DATA="$T/data" PATH="$T/bin:$PATH" tools/release_gate.sh "$@" 2>&1; }
setup() { rm -rf "$T/data"; mkdir -p "$T/data"; }

setup; for w in identity windows quick; do echo "1 2" > "$T/data/$w.yml.runs"; done; echo $A > "$T/data/1.sha"; echo $A > "$T/data/2.sha"
out="$(run $A owner/repo)"; rc=$?
chk "all three workflows tested the commit: gate passes" "[ $rc = 0 ] && echo '$out' | grep -c 'tested $A' | grep -qx 3"

setup; for w in identity windows quick; do echo "1" > "$T/data/$w.yml.runs"; done; echo $A > "$T/data/1.sha"
out="$(run $B owner/repo)"; rc=$?
chk "runs that tested another commit do not count (the run's own head sha is not looked at)" "[ $rc != 0 ] && echo '$out' | grep -q 'no successful run tested $B' && echo '$out' | grep -q 'aaaaaaaa'"

setup; echo "1" > "$T/data/identity.yml.runs"; echo "2" > "$T/data/windows.yml.runs"; echo "3" > "$T/data/quick.yml.runs"; echo $A > "$T/data/1.sha"; echo $A > "$T/data/3.sha"
out="$(run $A owner/repo)"; rc=$?
chk "one workflow without a matching run (windows has none) stops the gate and names it" "[ $rc != 0 ] && echo '$out' | grep -q '^windows.yml: no successful run tested' && echo '$out' | grep -q '^identity.yml: run 1 tested'"

setup; for w in identity windows quick; do echo "5 4" > "$T/data/$w.yml.runs"; done; for i in 4; do echo $A > "$T/data/$i.sha"; done
out="$(run $A owner/repo)"; rc=$?
chk "a newer run without the artifact (older than this change) is skipped, an older one that has it counts" "[ $rc = 0 ]"

setup; for w in identity windows quick; do echo "1" > "$T/data/$w.yml.runs"; done
out="$(run $A owner/repo)"; rc=$?
chk "runs without the artifact never count" "[ $rc != 0 ] && echo '$out' | grep -q 'found: none'"

out="$(run abc123 owner/repo)"; rc=$?
chk "a short or odd commit is refused" "[ $rc != 0 ] && echo '$out' | grep -q 'not a full commit sha'"

# TOOLS-1300: the gate also runs tools/lost_work_check.py (as release.yml does), so an unaccepted in-flight branch fails BEFORE the tag.
# Real script and real check in a throw-away git repo: origin/experimental plus one claude/* branch with a commit that is not in it.
setup; for w in identity windows quick; do echo "1" > "$T/data/$w.yml.runs"; done; echo $A > "$T/data/1.sha"
L="$T/lw"; mkdir -p "$L/tools" "$L/docs/reference"; cp tools/release_gate.sh tools/lost_work_check.py "$L/tools/"; : > "$L/tools/lost_work_accepted.tsv"; : > "$L/docs/reference/archive-index.md"
( cd "$L" && git init -q -b experimental . && git config user.email t@t && git config user.name t && git add -A && git commit -qm base \
  && git update-ref refs/remotes/origin/experimental HEAD && git checkout -q -b claude/inflight && echo "work that is not in the release line yet" > newwork.txt && git add newwork.txt && git commit -qm "in-flight work" ) >/dev/null 2>&1
lw() { ( cd "$L" && FAKE_DATA="$T/data" PATH="$T/bin:$PATH" tools/release_gate.sh "$@" 2>&1 ); }
out="$(lw $A owner/repo)"; rc=$?
chk "an unaccepted in-flight claude/* branch fails the gate (runs are fine) and the output names it" "[ $rc != 0 ] && echo '$out' | grep -q 'lost-work check: FAILED' && echo '$out' | grep -q 'claude/inflight' && echo '$out' | grep -q 'identity.yml: run 1 tested'"
printf 'claude/inflight\tparked\tin-flight until the next release\n' > "$L/tools/lost_work_accepted.tsv"
out="$(lw $A owner/repo)"; rc=$?
chk "the same branch listed in the accept file passes the gate" "[ $rc = 0 ] && echo '$out' | grep -q 'lost-work check: ok'"
# a shallow checkout (no origin/experimental, as in the release.yml build job) must not fail the gate
S="$T/shallow"; mkdir -p "$S/tools"; cp tools/release_gate.sh tools/lost_work_check.py "$S/tools/"; ( cd "$S" && git init -q -b main . ) >/dev/null 2>&1
out="$( cd "$S" && FAKE_DATA="$T/data" PATH="$T/bin:$PATH" tools/release_gate.sh $A owner/repo 2>&1 )"; rc=$?
chk "no origin/experimental (shallow CI checkout): the lost-work step is skipped with a reason, the gate still passes" "[ $rc = 0 ] && echo '$out' | grep -q 'lost-work check: skipped here' && ! echo '$out' | grep -q FAILED"
out="$(run $A owner/repo)"
chk "GATE_SKIP_LOST_WORK=1 (tests only) says it skipped, never 'ok'" "echo '$out' | grep -q 'lost-work check: SKIPPED' && ! echo '$out' | grep -q 'lost-work check: ok'"
chk "release.yml no longer runs the lost-work check (TOOLS-1305: it stays in the gate, before the tag)" "! grep -q 'python3 tools/lost_work_check' .github/workflows/release.yml && ! grep -q 'lost-work-gate:' .github/workflows/release.yml"

# TOOLS-1305: a commit that changes only text files reuses the parent's identity and windows runs; quick must still have run on the commit itself.
# Real throw-away repo: C1 (code) <- T1 (docs/x.md) <- T2 (README.md + tools/lost_work_accepted.tsv); C2 (code) on top of T2; a merge M of C2 and a side commit.
R="$T/txt"; mkdir -p "$R/tools" "$R/docs"; cp tools/release_gate.sh "$R/tools/"
( cd "$R" && git init -q -b experimental . && git config user.email t@t && git config user.name t \
  && echo code1 > src.c && git add -A && git commit -qm C1 && git rev-parse HEAD > ../C1 \
  && echo t > docs/x.md && git add -A && git commit -qm T1 && git rev-parse HEAD > ../T1 \
  && echo r > README.md && echo b > tools/lost_work_accepted.tsv && git add -A && git commit -qm T2 && git rev-parse HEAD > ../T2 \
  && echo code2 > src.c && git add -A && git commit -qm C2 && git rev-parse HEAD > ../C2 ) >/dev/null 2>&1
C1="$(cat "$T/C1")"; T1="$(cat "$T/T1")"; T2="$(cat "$T/T2")"; C2="$(cat "$T/C2")"
tx() { ( cd "$R" && GATE_SKIP_LOST_WORK=1 FAKE_DATA="$T/data" PATH="$T/bin:$PATH" tools/release_gate.sh "$@" 2>&1 ); }
setup; echo 1 > "$T/data/identity.yml.runs"; echo 2 > "$T/data/windows.yml.runs"; echo 3 > "$T/data/quick.yml.runs"; echo $C1 > "$T/data/1.sha"; echo $C1 > "$T/data/2.sha"; echo $T2 > "$T/data/3.sha"
out="$(tx $T2 owner/repo)"; rc=$?
chk "text-only commits (docs, README, accept file) after C1: identity and windows of C1 count, quick ran on the commit itself" "[ $rc = 0 ] && echo '$out' | grep -q '^identity.yml: run 1 tested $C1, an ancestor' && echo '$out' | grep -q '^windows.yml: run 2 tested $C1' && echo '$out' | grep -q '^quick.yml: run 3 tested $T2'"
echo $C1 > "$T/data/3.sha"
out="$(tx $T2 owner/repo)"; rc=$?
chk "quick never reuses the parent's run: a parent's quick run does not pass the gate" "[ $rc != 0 ] && echo '$out' | grep -q '^quick.yml: no successful run tested' && echo '$out' | grep -q '^identity.yml: run 1'"
setup; for w in identity windows quick; do echo 1 > "$T/data/$w.yml.runs"; done; echo $T2 > "$T/data/1.sha"
out="$(tx $C2 owner/repo)"; rc=$?
chk "a code commit (C2 changes src.c) does not reuse the parent's identity/windows runs" "[ $rc != 0 ] && echo '$out' | grep -q '^identity.yml: no successful run tested $C2'"
setup; for w in identity windows quick; do echo 1 > "$T/data/$w.yml.runs"; done; echo $C1 > "$T/data/1.sha"
out="$(tx $C2 owner/repo)"; rc=$?
chk "C2 (code) on top of text commits: even C1's run does not count" "[ $rc != 0 ] && echo '$out' | grep -q '^identity.yml: no successful run tested $C2'"
# a non-text file in docs (a png the kit might bundle) is not text-only
( cd "$R" && echo x > docs/pic.png && git add -A && git commit -qm P1 && git rev-parse HEAD > ../P1 ) >/dev/null 2>&1; P1="$(cat "$T/P1")"
setup; for w in identity windows quick; do echo 1 > "$T/data/$w.yml.runs"; done; echo $C2 > "$T/data/1.sha"
out="$(tx $P1 owner/repo)"; rc=$?
chk "a docs/*.png change is not text-only: the parent's runs do not count" "[ $rc != 0 ] && echo '$out' | grep -q '^identity.yml: no successful run tested $P1'"
setup; for w in identity windows quick; do echo 1 > "$T/data/$w.yml.runs"; done; echo $T1 > "$T/data/1.sha"
out="$(tx $T2 owner/repo)"; rc=$?
chk "a text-only commit may reuse a run of its text-only parent too (T1 is a parent of T2)" "[ $rc != 0 ] && echo '$out' | grep -q '^quick.yml: no successful run' && echo '$out' | grep -q '^identity.yml: run 1 tested $T1'"

# the workflows really write what the gate reads
chk "quick, windows and identity each end with a record job that uploads tested-sha" "[ \$(grep -c 'name: tested-sha' .github/workflows/quick.yml .github/workflows/windows.yml .github/workflows/identity.yml | grep -c ':1\$') = 3 ]"
chk "release.yml calls the gate script and no longer matches runs by head sha" "grep -q 'tools/release_gate.sh' .github/workflows/release.yml && ! grep -q -- '-c \"\$GITHUB_SHA\"' .github/workflows/release.yml"

# tools/release_smoke.sh + publish_release.sh (TOOLS-2021 A07): a draft is published only after its files passed the smoke, with a stamp that matches this draft
SM="$T/smoke"; mkdir -p "$SM/bin" "$SM/assets/pkg/bin" "$SM/repo"; ( cd "$SM/repo" && git init -q ) >/dev/null 2>&1
printf 'import sys\nsys.exit(0)\n' > "$SM/assets/pkg/bin/moe_cache.py"
( cd "$SM/assets" && tar -czf moe-cache-v9.9.9-linux-x86_64.tar.gz pkg && echo x > install.sh && sha256sum moe-cache-v9.9.9-linux-x86_64.tar.gz install.sh > SHA256SUMS && echo w > win.zip && sha256sum win.zip > SHA256SUMS-windows && rm -rf pkg )
cat > "$SM/bin/gh" <<'GH'
#!/bin/bash
A="${FAKE_ASSETS:?}"
case "$1 $2" in
  "release download") dest=""; pat=""; while [ $# -gt 0 ]; do [ "$1" = -D ] && dest="$2"; [ "$1" = -p ] && pat="$2"; shift; done
                      mkdir -p "$dest"; if [ -n "$pat" ]; then cp "$A/$pat" "$dest/"; else cp "$A"/* "$dest/"; fi; [ -n "${FAKE_NODL:-}" ] && exit 1; exit 0;;
  "attestation verify") [ -z "${FAKE_BAD_ATTEST:-}" ] && exit 0 || exit 1;;
  "release view") echo true; exit 0;;
esac
exit 0
GH
chmod +x "$SM/bin/gh"
smoke() { ( cd "$SM/repo" && FAKE_ASSETS="$SM/assets" PATH="$SM/bin:$PATH" "$OLDPWD/tools/release_smoke.sh" "$@" 2>&1 ); }
publish() { ( cd "$SM/repo" && FAKE_ASSETS="$SM/assets" PATH="$SM/bin:$PATH" "$OLDPWD/tools/publish_release.sh" "$@" 2>&1 ); }
out="$(smoke v9.9.9)"; rc=$?
chk "smoke: good assets pass and stamp the draft" "[ $rc = 0 ] && echo '$out' | grep -q 'smoke: PASS' && [ -f '$SM/repo/.git/release_smoke_v9.9.9' ]"
out="$(publish v9.9.9)"; chk "publish: with the matching stamp the smoke gate lets it on to the asset check" "! echo '$out' | grep -q 'no passing smoke'"
rm -f "$SM/repo/.git/release_smoke_v9.9.9"; out="$(publish v9.9.9)"; rc=$?
chk "publish: no stamp = refused before publishing" "[ $rc != 0 ] && echo '$out' | grep -q 'no passing smoke'"
smoke v9.9.9 >/dev/null; echo y >> "$SM/assets/SHA256SUMS"; out="$(publish v9.9.9)"; rc=$?
chk "publish: a stamp for other SHA256SUMS content is refused" "[ $rc != 0 ] && echo '$out' | grep -q 'no passing smoke'"
echo y > /dev/null; ( cd "$SM/assets" && sha256sum moe-cache-v9.9.9-linux-x86_64.tar.gz install.sh > SHA256SUMS )
out="$(FAKE_BAD_ATTEST=1 smoke v9.9.9)"; rc=$?
chk "smoke: a failing attestation fails and leaves no stamp" "[ $rc = 1 ] && echo '$out' | grep -q 'FAIL attestation' && [ ! -f '$SM/repo/.git/release_smoke_v9.9.9' ]"
echo broken >> "$SM/assets/install.sh"; out="$(smoke v9.9.9)"; rc=$?
chk "smoke: a file that does not match SHA256SUMS fails" "[ $rc = 1 ] && echo '$out' | grep -q 'FAIL SHA256SUMS does not match'"
bash -n tools/release_gate.sh || bad "release_gate.sh parses"
[ $fails = 0 ] && echo "release_gate_test: all passed" || { echo "release_gate_test: $fails failed"; exit 1; }
