#!/usr/bin/env python3
"""Resumable download for `launch --download` (LAUNCHER-007): a free-disk check before the first byte, HTTP Range resume of a cut download
(the .part file is kept), a sha256 / size check at the end, and only then the rename to the final name. Standard library only; no model is
needed to test it (tests/fetch_test.py serves a small file from a local HTTP server).

  free_check(folder, need_bytes, margin)    -> None, or one sentence with both numbers (needed, free)
  fetch(url, dest, size, sha256, ...)       -> None, or one sentence saying what went wrong; a cut connection is resumed, not restarted
"""
import contextlib, hashlib, http.client, json, os, shutil, stat, sys, time
import urllib.error, urllib.request

MARGIN = 2e9           # free disk kept beyond the download itself (same margin as moe_cache_pick.need_free)
RETRIES = 5            # resumes after a cut connection before giving up (the .part stays; the next run continues)
CHUNK = 1 << 20


def gb(n):
    return f"{n / 1e9:.1f} GB"


def _existing_dir(path):
    """The nearest folder that exists at or above `path` (the download folder may not be created yet)."""
    p = os.path.abspath(path)
    while p and not os.path.isdir(p):
        up = os.path.dirname(p)
        if up == p:
            break
        p = up
    return p


def free_check(folder, need, margin=MARGIN):
    """None when `folder`'s drive has need + margin bytes free, else a sentence with both numbers. A drive that cannot be asked is not an error."""
    try:
        free = shutil.disk_usage(_existing_dir(folder)).free
    except OSError:
        return None
    if free >= need + margin:
        return None
    return (f"not enough free disk at {folder}: the download needs {gb(need)} plus {gb(margin)} of margin = {gb(need + margin)}, "
            f"but only {gb(free)} is free ({gb(need + margin - free)} missing). Nothing was downloaded. Free that space or use --models-dir on a bigger drive.")


def _lock(f):
    """Exclusive, non-blocking lock on the open .part file so two launches do not write one file. False when someone else holds it."""
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(f):
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _safe_open(path):
    # Never follow a link or truncate a pre-existing file before taking the lock.
    if os.path.islink(path):
        raise OSError(f"refusing linked download file {path}")
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not os.path.samestat(st, os.lstat(path)):
            raise OSError(f"unsafe download file {path}")
        return os.fdopen(fd, "a+b")
    except BaseException:
        os.close(fd)
        raise


def cache_dir():
    """moe-cache's cache folder: the running launcher's CACHE_DIR (an install under its own --prefix / -Root keeps <prefix>/cache), else
    XDG_CACHE_HOME/moe-cache or ~/.cache/moe-cache."""
    for name in ("moe_cache", "__main__"):
        m = sys.modules.get(name)
        d = getattr(m, "CACHE_DIR", None) if m is not None and callable(getattr(m, "own_cache_base", None)) else None
        if isinstance(d, str) and d:
            return d
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "moe-cache")


def lock_path(dest):
    """CLEANUP-1736 critic F11: the download lock of dest lives in the cache folder (one file per destination, named by a hash of its full
    path), not as a permanent <name>.part.lock beside the model. Falls back to the old place when the cache folder cannot be made."""
    key = hashlib.sha256(os.path.realpath(os.path.abspath(dest)).encode("utf-8", "surrogateescape")).hexdigest()[:32]
    d = os.path.join(cache_dir(), "download-locks")
    try:
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, key + ".lock")
    except OSError:
        return dest + ".part.lock"


@contextlib.contextmanager
def destination_lock(dest):
    # A stable inode covers the close-before-rename interval on Windows too.
    # Unlinking this file would let concurrent clients lock different inodes (so it stays, in the cache folder).
    with _safe_open(lock_path(dest)) as guard:
        if not _lock(guard):
            raise OSError(f"{dest} is in use by another download")
        try:
            yield
        finally:
            _unlock(guard)


def check_identity(part, identity):
    now = os.lstat(part)
    if (not os.path.samestat(now, identity) or now.st_nlink != 1 or now.st_size != identity.st_size
            or (os.name != "nt" and now.st_mtime_ns != identity.st_mtime_ns)):
        raise OSError(f"{part} changed while downloading")


def publish(part, dest, identity, sleep=time.sleep):
    check_identity(part, identity)
    if os.name == "nt":
        # On Windows rename refuses an existing target. Retry transient scanner locks.
        err = _replace(part, dest, sleep=sleep, rename=os.rename)
        if err:
            raise OSError(err)
    else:
        # POSIX rename can overwrite a file created after an existence check, so a hard link (which refuses an existing target) comes first.
        try:
            os.link(part, dest, follow_symlinks=False)
        except FileExistsError:
            raise
        except OSError:
            # CLEANUP-1736 (critic F2): a file system without hard links (exFAT, FAT32, some network or FUSE mounts) refuses link() after the
            # whole file was downloaded and checked; fall back to the rename it used before, after checking again that nothing took the name.
            if os.path.lexists(dest):
                raise FileExistsError(f"{dest} appeared while downloading")
            os.rename(part, dest)
            return
        os.unlink(part)


class BoundedWriter:
    """Hash a resumed prefix once, then account for every byte accepted from the server."""
    def __init__(self, stream, size, checksum, cancel=None):
        self.stream, self.size, self.checksum = stream, size, checksum
        stream.seek(0, os.SEEK_END)
        self.have = stream.tell()
        self.digest = hashlib.sha256() if checksum else None
        if self.have > size:
            self.restart()
        if self.digest and self.have:
            stream.seek(0)
            for block in iter(lambda: stream.read(CHUNK), b""):
                if cancel:
                    cancel()
                self.digest.update(block)
        stream.seek(0, os.SEEK_END)

    def restart(self):
        self.stream.seek(0)
        self.stream.truncate()
        self.have = 0
        if self.checksum:
            self.digest = hashlib.sha256()

    def write(self, block):
        if len(block) > self.size - self.have:
            raise ValueError(f"server sent more than the expected {self.size} bytes")
        if self.stream.write(block) != len(block):
            raise OSError("short write")
        if self.digest:
            self.digest.update(block)
        self.have += len(block)


_VERIFIED_NAME = "verified_sha256_v1.json"


def _file_key(path):
    st = os.stat(path)
    return f"{os.path.realpath(path)}|{st.st_size}|{st.st_mtime_ns}"


def _verified_load():
    try:
        with open(os.path.join(cache_dir(), _VERIFIED_NAME), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def note_verified(path, sha256):
    """Remember that path (at its current size and modification time) has this sha256, so the next Download press does not hash it again."""
    try:
        d = _verified_load()
        d[_file_key(path)] = sha256.lower()
        if len(d) > 512:
            d = dict(list(d.items())[-512:])
        os.makedirs(cache_dir(), exist_ok=True)
        tmp = os.path.join(cache_dir(), _VERIFIED_NAME + f".{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, os.path.join(cache_dir(), _VERIFIED_NAME))
    except OSError:
        pass


def sha256_matches(path, sha256, cancel=None):
    """CLEANUP-1736 critic F11: True when path has this sha256. A file already checked at the same size and modification time is not hashed
    again (a complete shard used to be re-hashed, minutes for tens of GB, on every Download press); any change of size or time hashes it."""
    want = sha256.lower()
    try:
        if _verified_load().get(_file_key(path)) == want:
            return True
    except OSError:
        pass
    ok = sha256_of(path, cancel=cancel) == want
    if ok:
        note_verified(path, want)
    return ok


def sha256_of(path, chunk=8 * CHUNK, cancel=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            if cancel:
                cancel()
            h.update(b)
    return h.hexdigest()


def _replace(src, dst, tries=5, sleep=time.sleep, rename=None):
    """os.replace with retries: on Windows a virus scanner or indexer can hold the new file for a moment (PermissionError)."""
    for i in range(tries):
        try:
            (rename or os.replace)(src, dst)
            return None
        except PermissionError as e:
            if i == tries - 1:
                return f"could not rename {src} to {dst}: {e} (is another program holding the file open? The download is kept; run again)"
            sleep(1.0 + i)
        except OSError as e:
            return f"could not rename {src} to {dst}: {e}"


def fetch(url, dest, size, sha256=None, say=print, headers=None, retries=RETRIES, sleep=time.sleep, margin=MARGIN, timeout=60):
    """Download url to dest (size bytes, sha256 hex or None). Resumes dest + '.part' with a Range request. Returns None on success, else a sentence."""
    part = dest + ".part"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    except OSError as e:
        return f"cannot create the folder for {dest}: {e}"
    try:
        with destination_lock(dest):
            return _fetch(url, dest, size, sha256, say, headers, retries, sleep, margin, timeout)
    except OSError as e:
        return f"cannot complete {dest}: {e}"


def _fetch(url, dest, size, sha256, say, headers, retries, sleep, margin, timeout):
    part = dest + ".part"
    if os.path.isfile(dest) and os.path.getsize(dest) == size:
        if sha256 and not sha256_matches(dest, sha256):
            return f"{dest} has the wrong sha256 and is not replaced"
        say(f"     {os.path.basename(dest)} is already here ({gb(size)}); not downloaded again")
        return None
    if os.path.lexists(dest):          # the hard rule: only .part files are resumed; a final-name file that is not the expected one is never replaced
        return (f"{dest} already exists and is not the expected file (expected {size:,} bytes); it is not replaced. Move it away and run again, or use it as it is with --model PATH")
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    if have > size:
        say(f"     the old partial file is bigger than the expected {size} bytes; starting again")
        have = 0
    err = free_check(os.path.dirname(os.path.abspath(dest)), size - have, margin)
    if err:
        return err
    try:
        f = _safe_open(part)
    except OSError as e:
        return f"cannot open {part}: {e}"
    try:
        if not _lock(f):
            return f"{part} is in use by another download (or another program holds it open); wait for it or close it, then run again"
        writer = BoundedWriter(f, size, sha256)
        if have:
            say(f"     resuming {os.path.basename(dest)} at {gb(have)} of {gb(size)}")
        fails = 0
        while True:
            f.seek(0, os.SEEK_END)
            have = f.tell()
            if have >= size:
                break
            try:
                req = urllib.request.Request(url, headers={**(headers or {}), "Range": f"bytes={have}-"} if have else dict(headers or {}))
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if have and r.status != 206:           # the server ignored the Range: the body is the whole file
                        writer.restart()
                        have = 0
                    elif have:
                        cr = r.headers.get("Content-Range") or ""
                        if not cr.startswith(f"bytes {have}-"):
                            return f"the server answered the resume at byte {have} with Content-Range '{cr}'; delete {part} and run again"
                    last = -1
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        writer.write(b)
                        have += len(b)
                        pct = have * 100 // max(size, 1) // 10 * 10
                        if pct != last:
                            last = pct
                            say(f"     downloading {os.path.basename(dest)}: {pct} %")
                    f.flush()
                if have < size:
                    raise ConnectionError(f"connection closed at {have} of {size} bytes")
            except ValueError as e:
                return str(e)
            except urllib.error.HTTPError as e:
                if e.code == 416:      # Range not satisfiable: the .part is not a prefix of what the server has -> start over
                    writer.restart()
                    fails += 1
                    if fails > retries:
                        return f"the server refuses to resume {url} (HTTP 416)"
                    continue
                return f"download of {url} failed: HTTP {e.code} {e.reason}"
            except (OSError, http.client.HTTPException) as e:
                net = isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException))
                if not net:
                    return f"writing {part} failed: {e}"       # disk full, permission: resuming cannot help
                fails += 1
                if fails > retries:
                    return f"the download was cut {fails} times ({e}); {gb(os.path.getsize(part))} of {gb(size)} is kept in {part}, run the same command again to continue"
                say(f"     connection lost ({e}); resuming (try {fails} of {retries})")
                f.flush()
                sleep(min(2.0 * fails, 10.0))
        f.flush()
        identity = os.fstat(f.fileno())
    finally:
        _unlock(f)
        f.close()
    check_identity(part, identity)
    got = identity.st_size
    if got != size:
        os.remove(part)
        return f"{os.path.basename(dest)} is {got} bytes but {size} were expected; the partial file was deleted, run again"
    if sha256:
        say(f"     checking {os.path.basename(dest)} ...")
        h = writer.digest.hexdigest()
        if h != sha256.lower():
            os.remove(part)         # a resumed corrupt prefix would stay corrupt: start clean next time
            return f"{os.path.basename(dest)}: sha256 {h} but the catalogue says {sha256}; the partial file was deleted, run again"
    if os.path.lexists(dest):          # re-checked right before the rename (critic m4): a file that appeared meanwhile is never replaced; the .part is kept
        return f"{dest} appeared while downloading and is not replaced; the .part file is kept. Move that file away and run again"
    publish(part, dest, identity, sleep=sleep)
    if sha256:
        note_verified(dest, sha256)
    return None
