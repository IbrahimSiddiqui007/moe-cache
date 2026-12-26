#!/usr/bin/env python3
"""Model downloads for the control page (GUI-008). Standard library only.

One download at a time, file by file, only for the files the owner confirmed. Each file is written to <name>.part and renamed when its size is
right and its checksum matches. Interrupted transfers keep the partial file. A bad shard is kept as .bad for inspection.

The catalogue is models.json (bin/moe_cache_pick.py CAT); the source is huggingface.co/<repo>/resolve/<revision>/<path>. Tests point BASE at a local
fake server and replace catalogue() with a one-file model; no real model is ever fetched by a test."""
import os, re, shutil, threading, time, urllib.error, urllib.request

import moe_cache_pick as pk
import moe_cache_fetch as transfer

BASE = os.environ.get("MOE_CACHE_HF_BASE") or "https://huggingface.co"      # the variable is for tests
SPARE = 2 * 10**9          # free disk kept after a download (the picker's rule: size + 2 GB)
RETRIES = 5                # a lost connection is retried this many times in a row, each time from the bytes on disk
BACKOFF = 2.0              # seconds before a retry (tests shorten it)
CHUNK = 64 * 1024         # a read waits for this many bytes: small enough for a live progress bar and a quick cancel
TIMEOUT = 30               # seconds without a byte before a connection counts as lost


def gb(x):
    return f"{x / 1e9:.1f} GB" if x >= 1e8 else f"{x / 1e6:.1f} MB"


def catalogue():
    return pk.CAT


def safe_rel(p):
    """The catalogue path as a list of parts; refuses anything that would leave the model folder."""
    parts = str(p).replace("\\", "/").split("/")
    if not p or p.startswith("/") or ":" in parts[0] or any(x in ("", ".", "..") for x in parts):
        raise ValueError(f"unsafe file path in the catalogue: {p!r}")
    return parts


def file_path(folder, rel):
    return os.path.join(folder, *safe_rel(rel))


def free_disk(folder):
    """Free bytes where `folder` is or would be made (the nearest folder that exists)."""
    p = os.path.abspath(folder)
    while p and not os.path.isdir(p):
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def entry_files(entry):
    return [{"path": f["path"], "name": f.get("name") or os.path.basename(f["path"]), "bytes": int(f["bytes"]), "sha256": (f.get("sha256") or "").lower()}
            for f in entry["files"]]


def state_of(entry, folder, k=None):
    """What is on disk for one catalogue entry: per file complete / partial bytes, and what is still to fetch."""
    files = []
    for f in entry_files(entry):
        p = file_path(folder, f["path"])
        part = 0
        done = os.path.isfile(p) and os.path.getsize(p) == f["bytes"]
        as_is = False
        if (not done and k in pk.MODELS and os.path.isfile(p) and abs(os.path.getsize(p) - f["bytes"]) <= pk.SIZE_TOLERANCE * f["bytes"]      # each file against its OWN catalogue size, not only the set's total
                and pk.file_state(p, pk.MODELS[k], k)[0] == "ok"):
            done = as_is = True          # critic n3: a file at its catalogue path within the size tolerance is used by the launcher as it is: the page shows it as here, not as to fetch
        if not done and os.path.isfile(p + ".part"):
            part = min(os.path.getsize(p + ".part"), f["bytes"])
        files.append(dict(f, complete=done, as_is=as_is, part=part, have=f["bytes"] if done else part))
    total = sum(f["bytes"] for f in files)
    have = sum(f["have"] for f in files)
    return {"files": files, "bytes": total, "have": have, "missing": total - have, "complete": all(f["complete"] for f in files)}


def need_free(entry, folder, spare=None):
    """Free disk the download needs: the bytes still to fetch plus the spare; the model's own minimum (DeepSeek's 240 GB) counts when nothing is here yet."""
    st = state_of(entry, folder)
    spare = SPARE if spare is None else spare
    need = st["missing"] + spare
    mf = float((entry.get("fit") or {}).get("min_free_disk_bytes") or 0)
    return max(need, mf) if st["have"] == 0 else need


def describe(k, entry, folder):
    st = state_of(entry, folder, k)
    for f in st["files"]:
        if f.get("as_is"):      # critic 7abfde22: a file used as it is shows its not-byte-equal note on the page, not only after a Download click
            pth_ = file_path(folder, f["path"])
            f["note"] = pk.local_note(k, pth_)
            if not f["note"]:      # local_note has nothing to say (the size could not be read, or it is 0): say what happened, not "not byte-equal"
                try:
                    sz_ = os.path.getsize(pth_)
                    f["note"] = "the file has 0 bytes" if sz_ == 0 else "not byte-equal to the catalogue; the first load will tell"
                except OSError as e_:
                    f["note"] = f"the file could not be read ({e_.strerror or e_})"
    free = free_disk(folder)
    need = need_free(entry, folder)
    return {"id": k, "name": entry.get("name", k), "license": entry.get("license"), "repo": (entry.get("hf") or {}).get("repo"),
            "revision": (entry.get("hf") or {}).get("revision"), "mtp": entry.get("mtp"), "uses": entry.get("uses"),
            "bytes": st["bytes"], "have": st["have"], "missing": st["missing"], "complete": st["complete"], "files": st["files"],
            "folder": folder, "free": free, "need_free": need, "fits_disk": free is None or free >= need,
            "has_checksums": all(f["sha256"] for f in st["files"])}


class Job:
    """The one running or last download. status: downloading | verifying | done | failed | cancelled."""
    def __init__(self, k, entry, folder, files):
        self.k, self.entry, self.folder = k, entry, folder
        self.files = files                                   # catalogue paths the owner confirmed
        self.status, self.message = "downloading", ""
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.cur, self.cur_done, self.cur_total = None, 0, 0
        self.total = sum(f["bytes"] for f in entry_files(entry) if f["path"] in files)
        self.base_done = 0                                   # bytes of finished files in this job
        self.t0, self.speed_at, self.speed_bytes, self.speed = time.time(), time.time(), 0, 0.0
        self.problems = []
        self.thread = None

    def public(self):
        with self.lock:
            done = self.base_done + self.cur_done
            return {"id": self.k, "name": self.entry.get("name", self.k), "status": self.status, "message": self.message, "file": self.cur,
                    "file_done": self.cur_done, "file_total": self.cur_total, "done": done, "total": self.total,
                    "speed": self.speed, "eta": (self.total - done) / self.speed if self.speed > 1 and self.status == "downloading" else None,
                    "problems": list(self.problems), "files": list(self.files), "folder": self.folder,
                    "running": self.status in ("downloading", "verifying")}

    def check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled()

    def tick(self, n):
        with self.lock:
            self.cur_done += n
            now = time.time()
            if now - self.speed_at >= 1.0:
                inst = (self.cur_done + self.base_done - self.speed_bytes) / (now - self.speed_at)
                self.speed = inst if self.speed == 0 else 0.7 * self.speed + 0.3 * inst
                self.speed_at, self.speed_bytes = now, self.cur_done + self.base_done


class Downloads:
    def __init__(self):
        self.job = None
        self.lock = threading.Lock()
        self.on_change = None            # called after a finished download (the page's model list refreshes)

    def status(self):
        j = self.job
        return j.public() if j else {"status": "idle", "running": False}

    def start(self, k, folder, confirmed):
        """Starts the download of catalogue model k into `folder`. `confirmed` = the file paths the owner ticked: they must be exactly the files that
        are still missing (all of them, nothing else), so one OK never covers a file the page did not show."""
        cat = catalogue()
        if k not in cat:
            raise ValueError(f"unknown model '{k}'")
        entry = cat[k]
        with self.lock:
            if self.job and self.job.status in ("downloading", "verifying"):
                raise ValueError(f"a download is already running ({self.job.entry.get('name', self.job.k)}); cancel it first")
            st = state_of(entry, folder, k)
            todo = [f["path"] for f in st["files"] if not f["complete"]]
            if not todo:
                asx = [f for f in st["files"] if f.get("as_is")]
                raise ValueError("every file of this model is already here" + "".join(
                    f"; {file_path(folder, f['path'])} is not byte-equal to the catalogue and the launcher uses it as it is (within 10 % of the catalogue's size). "
                    + (pk.local_note(k, file_path(folder, f["path"])) or "The first load will tell.").rstrip().rstrip(".") + ". Nothing is downloaded; move the file away if you want the catalogue's file."
                    for f in asx))
            if sorted(confirmed or []) != sorted(todo):
                raise ValueError("the confirmed files are not the files still to fetch: " + ", ".join(todo))
            asis_ = {file_path(folder, f['path']) for f in st['files'] if f.get('as_is')}
            conf = [c for c in pk.download_conflicts(k, folder) if c[0] not in asis_]          # n3: an as-is file is not a conflict: it is kept and not fetched; the hard rule: a final-name file that is not byte-exact is never replaced (the page shows this text)
            if conf:
                raise ValueError(pk.conflict_text(conf, folder))
            free, need = free_disk(folder), need_free(entry, folder)
            if free is not None and free < need:
                raise ValueError(f"not enough free disk: {gb(free)} free, {gb(need)} needed ({gb(st['missing'])} to fetch + {gb(SPARE)} spare)")
            os.makedirs(folder, exist_ok=True)
            j = self.job = Job(k, entry, folder, todo)
            j.thread = threading.Thread(target=self.run, args=(j,), daemon=True)
            j.thread.start()
        return j.public()

    def cancel(self):
        j = self.job
        if not j or j.status not in ("downloading", "verifying"):
            raise ValueError("no download is running")
        j.cancel.set()
        return j.public()

    def run(self, j):
        try:
            # Older versions could publish an unverified shard before cancellation.
            for f in entry_files(j.entry):
                j.check_cancel()
                if f["path"] not in j.files:
                    path = file_path(j.folder, f["path"])
                    if os.path.getsize(path) == f["bytes"] and f["sha256"]:
                        with j.lock:
                            j.message = f"Checking existing shard {f['path']}"
                        if not transfer.sha256_matches(path, f["sha256"], cancel=j.check_cancel):
                            raise RuntimeError(f"{path}: existing file has the wrong sha256 and is not replaced")
                        with j.lock:
                            j.message = ""
                    continue
                self.fetch(j, f)
                with j.lock:
                    j.base_done += f["bytes"]
                    j.cur_done = 0
            self.verify(j)
        except Cancelled:
            with j.lock:
                j.status, j.message = "cancelled", "cancelled; the part already on disk is kept and the next start continues from it"
        except Exception as e:
            with j.lock:
                j.status, j.message = "failed", str(e)
        if self.on_change:
            try:
                self.on_change(j)
            except Exception:
                pass

    def url(self, entry, rel):
        hf = entry.get("hf") or {}
        return f"{BASE}/{hf['repo']}/resolve/{hf.get('revision') or 'main'}/{rel}"

    def fetch(self, j, f):
        dest = file_path(j.folder, f["path"])
        part = dest + ".part"
        root = os.path.realpath(j.folder)
        if os.path.commonpath([root, os.path.realpath(dest)]) != root:
            raise RuntimeError(f"{dest} is outside the download directory")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with transfer.destination_lock(dest):
            self.fetch_locked(j, f, dest, part)

    def fetch_locked(self, j, f, dest, part):
        with j.lock:
            j.cur, j.cur_total, j.cur_done = f["path"], f["bytes"], 0
        if os.path.lexists(dest):
            raise RuntimeError(f"{dest} already exists and is not replaced. Move it away and press Download again")
        with transfer._safe_open(part) as stream:
            if not transfer._lock(stream):
                raise RuntimeError(f"{part} is in use by another download")
            try:
                writer = transfer.BoundedWriter(stream, f["bytes"], f["sha256"], j.check_cancel)
                self.transfer(j, f, writer)
                stream.flush()
                identity = os.fstat(stream.fileno())
                j.check_cancel()
            finally:
                transfer._unlock(stream)
        transfer.check_identity(part, identity)
        if identity.st_size != f["bytes"]:
            raise RuntimeError(f"{part} changed size during download")
        if writer.digest and writer.digest.hexdigest() != f["sha256"]:
            bad, n = dest + ".bad", 1
            while os.path.lexists(bad):
                n += 1
                bad = f"{dest}.bad{n}"
            transfer.publish(part, bad, identity)
            raise RuntimeError(f"{f['path']}: sha256 mismatch, kept as {bad}")
        if os.path.lexists(dest):
            raise RuntimeError(f"{dest} appeared while downloading and is not replaced")
        transfer.publish(part, dest, identity)
        if writer.digest:
            transfer.note_verified(dest, f["sha256"])

    def transfer(self, j, f, writer):
        fails = 0
        while True:
            have = writer.have
            with j.lock:
                j.cur_done = have
            if have == f["bytes"]:
                break
            try:
                self.get(j, self.url(j.entry, f["path"]), writer, have, f["bytes"])
                fails = 0
            except Cancelled:
                raise
            except (urllib.error.URLError, OSError, ConnectionError, TimeoutError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code not in (500, 502, 503, 504, 429):
                    raise RuntimeError(f"{f['path']}: the server answered {e.code} {e.reason}")
                if isinstance(e, OSError) and e.errno == 28:
                    raise RuntimeError(f"{f['path']}: the disk is full")
                fails += 1
                if fails > RETRIES:
                    raise RuntimeError(f"{f['path']}: the connection kept failing ({e}); press Download again to continue from the bytes already here")
                with j.lock:
                    j.message = f"connection lost ({e}); retrying {fails}/{RETRIES}"
                end = time.time() + BACKOFF
                while time.time() < end:
                    if j.cancel.is_set():
                        raise Cancelled()
                    time.sleep(min(0.1, BACKOFF))

    def get(self, j, url, writer, have, want):
        while True:
            req = urllib.request.Request(url, headers={"User-Agent": "moe-cache-page", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                if have and r.status != 206:               # the server ignored Range: ask again, from 0
                    have = 0
                    continue
                if have:                                   # a 206 must confirm where it starts — a proxy answering from 0 would append a second copy and only sha256 would catch it
                    cr = (r.headers.get("Content-Range") or "").split("/")[0].strip()
                    m = re.match(r"bytes\s+(\d+)-", cr)
                    if not m or int(m.group(1)) != have:
                        have = 0                           # no usable or from-elsewhere Content-Range — never append; ask again from 0 (the retry lands on 0 or a correct resume), not a raise
                        continue
                if not have:
                    writer.restart()
                with j.lock:
                    j.cur_done, j.message = have, ""
                while True:
                    j.check_cancel()
                    b = r.read(CHUNK)
                    if not b:
                        break
                    writer.write(b)
                    j.tick(len(b))
                if writer.have < want:
                    raise ConnectionError(f"the connection closed after {writer.have} of {want} bytes")
                return

    def verify(self, j):
        entry = j.entry
        j.check_cancel()
        with j.lock:
            j.status, j.cur = "verifying", None
        problems = []
        checked = sum(bool(f["sha256"]) for f in entry_files(entry) if f["path"] in j.files)
        link = entry.get("link")
        if not problems and isinstance(link, dict):
            a, b = file_path(j.folder, link["file"]), file_path(j.folder, link["target"])
            try:
                if not os.path.exists(a) and os.path.exists(b):
                    os.link(b, a)
            except OSError as e:
                problems.append(f"the download is done, but linking {link['file']} failed ({e})")
        with j.lock:
            j.problems = problems
            if problems:
                j.status, j.message = "failed", ("checksum or link problem: " + "; ".join(problems) + ("; the bad file was kept as .bad, press Download to fetch it again" if any("sha256" in x for x in problems) else ""))
            else:
                j.status = "done"
                j.message = f"done: {checked} file(s) checked against the catalogue's sha256" if checked else "done (the catalogue lists no checksum for these files; not checked)"


class Cancelled(Exception):
    pass
