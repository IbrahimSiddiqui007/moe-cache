#!/usr/bin/env python3
"""moe-cache model picker (Linux and Windows; Python 3.8+, standard library only): `moe_cache.py pick` and the control page's "Which model?".

Reads this machine (RAM and the server's hard cap, dedicated VRAM, free disk, SSD or HDD, AVX2 / AVX-512, llama-server's build), asks what the
model is for (agents and coding at 64k+ context, plain chat, long documents) and recommends one model, file, context and launcher options.
Every rule below comes from a measurement in the old Windows results diary (docs/results/archive/results-windows-desktop.md, in git history at 2ebe88b5); where nothing was measured on that class of machine the result says so
("untested on this class of machine"). It never downloads anything by itself: it prints the command (size and source), and the launcher asks
before running it. `--apply` (or the page's "Use it") writes the choice into the settings the launcher and the control page keep (ui.json):
`moe_cache.py server` and `on-demand` without a model then use it, and `connect hermes|opencode` reads it from that server.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_cache as mc  # noqa: E402
from moe_cache_wintool import win_tool  # noqa: E402

WINDOWS = mc.WINDOWS
GIB = 2**30
SETTINGS_FILE = os.path.join(mc.CACHE_DIR, "ui.json")      # the control page's settings (moe_cache_ui.SETTINGS_FILE): "last" = what Start uses
GPU_MARGIN_GIB = 0.5 * 1e9 / GIB      # the launcher's --gpu-margin default (the tuner's 0.5 GB): VRAM it leaves free next to everything it places
USES = {"agents": "agents and coding (Hermes, OpenCode) at 64k-256k context", "chat": "plain chat", "docs": "long documents (64k-128k prompts)"}
USE_SHORT = {"agents": "coding agents", "chat": "chat", "docs": "long documents"}      # for the fit reasons
BOLT_BUILD = 11966          # Nemotron needs llama.cpp b11966 or newer (tokenizer fix #30960, RESULTS 65)
DSV4_BUILD = 11870          # DeepSeek-V4.1-Flash needs llama.cpp b11870 or newer (the release of 25 Oct with "model: DSV4.1 flash (#31086)"; the card says so)
PC = "our test PC, 32 GB RAM + 16 GB GPU (Windows desktop; not your speed)"
LAPTOP = "our test laptop, 31 GB RAM limited to 24 GB + 8 GB GPU (Linux laptop; not your speed)"
NOTHING_FITS_BELOW_CAP_GB = 11     # GUI-1155: the smallest server memory any candidate was ever run with (12 GB RAM laptop, RESULTS 53): below it nothing is recommended

# The candidates are in models.json (bin/moe_cache_catalogue.py); MODELS is the picker's view of them: name, size = bytes of all shards, pattern finds a
# copy in the model folders, repo + include = where it comes from (+ sha256, min_free, link, ollama). CAT has the whole entries (fit block, measured numbers).
import moe_cache_catalogue as cat  # noqa: E402
from moe_cache_codecache import _code_of  # noqa: E402  (CLEANUP-1709: include files bin/mcmod_pick_<area>.py run into these globals)
_INC_DIR = os.path.dirname(os.path.realpath(__file__))   # realpath: a module reached through a file symlink finds its includes
CATALOGUE = cat.load()
CAT = cat.models_dict(CATALOGUE)
MODELS = {k: cat.legacy(m) for k, m in CAT.items()}

SIBLINGS = {"flash-next-q2_0": "flash-next-iq3_xxs", "flash-next-iq3_xxs": "flash-next-q2_0"}
# Q2_0 against IQ3_XXS, recorded numbers only: the v0.3.7 65k conversation on the PC (whole run, new prompt tokens: faster with moe-cache, figures follow in a later release; the decode numbers of
# those runs rest on short answers from turn 11, so no decode figure is quoted here) and the 2026-11-05 quality check (top-1 agreement with IQ3_S, record not published;
# IQ3_S is itself a 3-bit file: no Flash-Next file was measured against full precision)
Q2_FAST = "smaller; measured comparison follows in a later release"
Q2_LESS = ("a little less exact (same top token as the 3-bit IQ3_S file, not full precision: 73.3 % against 76.5 % for IQ3_XXS; one run 2026-11-05, record not published), "
           "191/202 tasks against 193")
SIBLINGS_WHY = {"flash-next-iq3_xxs": "the default Flash-Next file 3-bit, the most tasks right (193/202), same top token as the 3-bit IQ3_S file (not full precision) 76.5 % against 73.3 % for Q2_0 (one run 2026-11-05, record not published); speed figures follow in a later release",
                "flash-next-q2_0": f"the smaller option, 9 GB smaller than IQ3_XXS, {Q2_FAST}; {Q2_LESS}"}


# ---- this machine ----

def cpu_flags():
    """(avx2, avx512f): True / False, None when unknown."""
    if WINDOWS:
        try:
            import ctypes
            f = ctypes.windll.kernel32.IsProcessorFeaturePresent
            return bool(f(40)), bool(f(41))         # PF_AVX2_INSTRUCTIONS_AVAILABLE, PF_AVX512F_INSTRUCTIONS_AVAILABLE
        except Exception:
            return None, None
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("flags"):
                fl = line.split(":", 1)[1].split()
                return "avx2" in fl, "avx512f" in fl
    except OSError:
        pass
    return None, None


def snap_gib(v):
    """DOCS-774: a '6 GB' card reports 5.9 GiB and a '12 GB' card 11.9: a size within 0.2 GiB under a whole number counts as that number, so the thresholds
    (6, 12, 16, 24 GiB ...) do not switch on a rounding of the driver's figure."""
    r = round(v)
    return float(r) if 0 < r - v <= 0.2 else v


GPU_EXIT = [0]
GPU_PROBLEM = [""]      # what nvidia-smi said when it is installed but failed (a driver / library mismatch): named in the "no GPU" warning, not hidden


def dedicated_vram():
    """(name, bytes) of the biggest GPU with its own memory: nvidia-smi, AMD sysfs on Linux, the registry on Windows; (None, None) when none."""
    GPU_PROBLEM[0] = ""
    GPU_EXIT[0] = 0
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=10)
        if r.returncode != 0:
            lines_ = [x.strip() for x in (r.stderr or "").splitlines() if x.strip()] or [x.strip() for x in (r.stdout or "").splitlines() if x.strip()]      # what nvidia-smi said, verbatim: stderr's first line, else stdout's
            GPU_PROBLEM[0] = lines_[0][:160] if lines_ else ""
            GPU_EXIT[0] = r.returncode
        if r.returncode == 0 and r.stdout.strip():
            best = max((l.rsplit(",", 1) for l in r.stdout.strip().splitlines()), key=lambda x: float(x[1]))
            return best[0].strip(), float(best[1]) * 2**20
    except Exception:
        pass
    if WINDOWS:
        ded = {k: v for k, v in mc.win_dedicated_vram().items() if v >= GIB}      # under 1 GiB: an integrated GPU (shares RAM)
        if ded:
            name = max(ded, key=ded.get)
            return name, float(ded[name])
        return None, None
    best = (None, None)
    for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
        try:
            tot = int(open(d + "/mem_info_vram_total", encoding="utf-8").read())
        except (OSError, ValueError):
            continue
        if tot >= GIB and (best[1] is None or tot > best[1]):
            vendor = {"0x1002": "AMD", "0x8086": "Intel"}.get(open(d + "/vendor", encoding="utf-8").read().strip(), "GPU")
            best = (vendor + " GPU", float(tot))
    return best


def mount_source(path, mounts_text, dev_only=False):
    """(source, mount point) of the longest mount holding `path`, from /proc/mounts text; ("", "") when none. With dev_only only mounts whose source is a /dev block device count
    (the old rule, for stacked file systems such as ecryptfs, overlay or ZFS that sit on a local drive)."""
    real, best = os.path.realpath(path), ("", "")
    for line in mounts_text.splitlines():
        f = line.split()
        if len(f) < 3 or (dev_only and not f[0].startswith("/dev/")):
            continue
        mnt = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), f[1])
        if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best[1]):
            best = (f[0], mnt, f[2])
    return best[:2] if best[1] else ("", "")


def _mount_fstype(path, mounts_text):
    real, best = os.path.realpath(path), ("", "")
    for line in mounts_text.splitlines():
        f = line.split()
        if len(f) < 3:
            continue
        mnt = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), f[1])
        if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best[0]):
            best = (mnt, f[2])
    return best[1] or ""


def device_for(path, mounts_text):
    """The /dev block device behind `path`: its own mount's source when that is one; a network or memory mount has none (None: an NFS file is not on the root drive,
    LAUNCHER-1758); any other stacked file system falls back to the longest mount that is a /dev device (the rule before LAUNCHER-1758)."""
    src, _ = mount_source(path, mounts_text)
    if src.startswith("/dev/"):
        return src
    if _mount_fstype(path, mounts_text) in mc.NOT_A_DRIVE_FS:
        return None
    return mount_source(path, mounts_text, dev_only=True)[0] or None


def disk_kind(path):
    """'SSD', 'HDD' or None for the drive holding path (Linux: the block device's rotational flag; Windows: Get-PhysicalDisk's MediaType)."""
    try:
        if WINDOWS:
            letter = os.path.splitdrive(os.path.abspath(path))[0].rstrip(":")
            if not re.fullmatch(r"[A-Za-z]", letter or ""):
                return None
            ps = (f"$n=(Get-Partition -DriveLetter {letter} -ErrorAction Stop).DiskNumber; "
                  "(Get-PhysicalDisk | Where-Object { $_.DeviceId -eq \"$n\" }).MediaType")
            r = subprocess.run([win_tool("powershell"), "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=20)
            t = r.stdout.strip().upper()
            return "SSD" if "SSD" in t else "HDD" if "HDD" in t else None
        st = os.stat(path)
        p = os.path.realpath(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
        if not os.path.exists(p):           # btrfs, overlay: st_dev is not a block device; the mount's source is
            dev = device_for(path, open("/proc/mounts", encoding="utf-8").read())
            p = os.path.realpath(os.path.join("/sys/class/block", os.path.basename(os.path.realpath(dev)))) if dev else ""
            if not p:
                return None                  # a share or memory: no block device (critic 2febfc85 I1: never look for queue/ in the current folder)
        for _ in range(4):                       # a partition's queue is on its parent disk; dm / md devices: their first slave
            q = os.path.join(p, "queue", "rotational")
            if os.path.isfile(q):
                return "HDD" if open(q, encoding="utf-8").read().strip() == "1" else "SSD"
            slaves = glob.glob(os.path.join(p, "slaves", "*"))
            p = os.path.realpath(slaves[0]) if slaves else os.path.dirname(p)
    except Exception:
        pass
    return None


def llama_build(ls):
    """llama-server's build number, None when unknown (moe_cache.ls_build)."""
    return mc.ls_build(ls)


def fixed_drives():
    """Letters of the fixed (internal) drives on Windows, e.g. ["C", "D"]; [] elsewhere. GetLogicalDrives + GetDriveTypeW == DRIVE_FIXED (3): removable sticks, network
    shares and optical drives are left out. If Windows cannot be asked, C and D (the two the page and the picker used to list)."""
    if not WINDOWS:
        return []
    try:
        import ctypes
        k = ctypes.windll.kernel32
        mask = k.GetLogicalDrives()
        got = [chr(65 + i) for i in range(26) if mask >> i & 1 and k.GetDriveTypeW(chr(65 + i) + ":\\") == 3]
        if got:
            return got
    except Exception:
        pass
    mc.say_once("fixed_drives", "moe-cache: Windows could not list the fixed drives: only C: and D: are searched for models (--model-dir or a full path reaches other drives)")
    return ["C", "D"]


def default_folders(windows=None, drives=None):
    """The folders models are looked for in without any setting: ~/models and, on Windows, <drive>:\\models on every fixed drive (GUI-1052: the owner moved the models
    from C:\\models to D:\\models; a list with only C and D would miss E: and later). One implementation for the page and the picker. `windows` / `drives` are for tests."""
    out = [os.path.join(os.path.expanduser("~"), "models")]
    if WINDOWS if windows is None else windows:
        out += [f"{d}:\\models" for d in (fixed_drives() if drives is None else drives)]
    return out


def model_folders(extra=None):
    out = default_folders()
    try:
        out += json.load(open(SETTINGS_FILE, encoding="utf-8")).get("folders", [])
    except Exception:
        pass
    return [f for f in dict.fromkeys((extra or []) + out) if f]


def ollama_roots():
    """Ollama's model stores that exist here: $OLLAMA_MODELS, ~/.ollama/models (Linux; Windows: %USERPROFILE%\\.ollama\\models) and the Linux service's folders."""
    c = [os.environ.get("OLLAMA_MODELS"), os.path.join(os.path.expanduser("~"), ".ollama", "models")] + OLLAMA_SYSTEM_ROOTS
    return [p for p in dict.fromkeys(x for x in c if x) if os.path.isdir(os.path.join(p, "manifests"))]


OLLAMA_SYSTEM_ROOTS = ["/usr/share/ollama/.ollama/models", "/var/lib/ollama/.ollama/models"]      # the Linux service's stores (tests empty this)


def ollama_manifests(root):
    """[(name, blob path)] of the models in one Ollama store: manifests/<registry>/<namespace>/<model>/<tag> names the model layer's blob
    (blobs/sha256-<hex>, a plain GGUF file without an extension that llama-server reads). name = 'library/qwen3.6:35b-a3b' style, registry left out."""
    out = []
    for man in glob.glob(os.path.join(glob.escape(root), "manifests", "*", "*", "*", "*")) + glob.glob(os.path.join(glob.escape(root), "manifests", "*", "*", "*", "*", "*")):
        try:
            layers = json.load(open(man, encoding="utf-8")).get("layers", [])
        except Exception:
            continue
        for l in layers if isinstance(layers, list) else []:
            if isinstance(l, dict) and l.get("mediaType") == "application/vnd.ollama.image.model":
                dg = str(l.get("digest", ""))
                if not re.fullmatch(r"sha256:[0-9a-f]{64}", dg):
                    continue
                blob = os.path.join(root, "blobs", dg.replace(":", "-"))
                if os.path.isfile(blob):
                    parts = os.path.relpath(man, os.path.join(root, "manifests")).replace(os.sep, "/").split("/")[1:]
                    out.append(("/".join(parts[:-1]) + ":" + parts[-1], blob))
    return out


def ollama_name(blob):
    """The Ollama tag of a blob path ('qwen3.6:35b-a3b'), None when it is not in a store here."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(blob)))
    for name, b in ollama_manifests(root):
        if os.path.abspath(b) == os.path.abspath(blob):
            return name.split("/")[-1] if name.startswith("library/") else name
    return None


# which Ollama tags are which candidate (matched on the whole tag, lower case)
OLLAMA_TAGS = {k: m["ollama"]["tag_regex"] for k, m in CAT.items() if m.get("ollama")}


def find_ollama(found=None, roots=None):
    """Candidates that Ollama has already downloaded: {model id: blob path} (added to `found`; files in the model folders win)."""
    found = {} if found is None else found
    for root in ollama_roots() if roots is None else roots:
        for name, blob in ollama_manifests(root):
            for k, rx in OLLAMA_TAGS.items():
                if k not in found and re.search(rx, name.lower()):
                    found[k] = blob
    return found


_HEADS = {}


def is_draft_head(path):
    """True for a GGUF that is only a draft / MTP head, not a model: its name starts with `mtp-`, or every layer that has ordinary tensors also has
    blk.N.nextn.* ones (and at least one does). Reads the tensor names from the header (kept per file, size and time); False when unreadable."""
    if os.path.basename(path).lower().startswith("mtp-"):
        return True
    try:
        st = os.stat(path)
        k = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
        if k not in _HEADS:
            mc.planner_path()
            from gguf_plan import read_tensors
            heads, plain = set(), set()
            for name, _ in read_tensors(path):
                m = re.match(r"blk\.(\d+)\.(nextn\.)?", name)
                if m:
                    (heads if m.group(2) else plain).add(m.group(1))
            _HEADS[k] = bool(heads) and plain <= heads
        return _HEADS[k]
    except Exception:
        return False


SIZE_TOLERANCE = 0.10      # critic m3: a file named like a catalogue row but 10 % off its size is another build (a finetune, another quant file), not that row


def shard_set(path):
    """(present, total) for a file named ...-0000k-of-0000n.gguf (how many of the n shard files exist next to it); None for a single file."""
    mm = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not mm:
        return None
    n, base = int(mm.group(2)), path[:mm.start()]
    return sum(os.path.exists(f"{base}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)), n


def file_state(path, m, k=None):
    """(state, why) of a file named like catalogue entry m: "exact" (every part is there with exactly the catalogue's bytes, by file name), "ok" (the total is within
    SIZE_TOLERANCE), "off" (the size differs by more: another quant, a finetune), "incomplete" (a shard set with a shard missing, or a shard cut short: a partial download;
    critic m8 / mi1 / mi5 / mi6). why: words for the start lines. The size cannot be read: "ok" (the name decides). k: the catalogue id (found from m when left out)."""
    k = k or next((k_ for k_, v in MODELS.items() if v is m), None)
    by_name = {f["name"]: f["bytes"] for f in catalogue_files(k) if f.get("bytes")} if k else {}
    ss = shard_set(path)
    if ss and ss[0] < ss[1]:
        return "incomplete", f"incomplete: {ss[0]} of {ss[1]} shards present (a partial download)"
    try:
        parts = mc.model_parts(path)
        sizes = [(os.path.basename(q), os.path.getsize(q)) for q in parts]
    except OSError:
        return "ok", ""
    got, want = float(sum(x[1] for x in sizes)), m.get("size")
    if not want:
        return "ok", ""
    dev = abs(got - want) / want
    if ss and dev > SIZE_TOLERANCE:
        return "incomplete", f"incomplete: the {len(sizes)} shards add up to {got / 1e9:.1f} GB, not within 10 % of the catalogue's {want / 1e9:.1f} GB (a partial download or another quant)"
    if dev > SIZE_TOLERANCE:
        return "off", f"its size {got / 1e9:.1f} GB is not within 10 % of the catalogue's {want / 1e9:.1f} GB (another quant, a partial download or a finetune)"
    note = ""
    if ss and by_name:      # all shards are here and the total is close: other bytes per file are another revision of the model, NOT a partial download (critic MA1)
        diffs = [f"{n_} has {sz_:,} bytes, the catalogue's file {by_name[n_]:,} ({nbytes(abs(sz_ - by_name[n_]))} {'less' if sz_ < by_name[n_] else 'more'})"
                 for n_, sz_ in sizes if n_ in by_name and sz_ != by_name[n_]]
        if diffs:
            note = "not byte-equal to the catalogue (another revision of the files, or a damaged one; the first load will tell): " + "; ".join(diffs)
    exact = bool(by_name) and len(sizes) == len(by_name) and sorted(x[1] for x in sizes) == sorted(by_name.values())       # per-file byte equality with the catalogue, whatever the files are called (critic mi6)
    if not exact and not note and by_name:      # critic MA1: a single file, or a renamed set, within tolerance but not byte-equal: said by total (the names do not match the catalogue's)
        cat_total = sum(by_name.values())
        if cat_total == got:      # n1: the total is equal but the per-file sizes are not (renamed or re-split shards): still not byte-equal, said plainly
            note = ("not byte-equal to the catalogue (the files are named differently or split differently, and their sizes do not match the catalogue's one by one; "
                    "the total is the same, " + f"{int(got):,} bytes; the first load will tell)")
        else:
            note = (f"not byte-equal to the catalogue (another revision of the file, or a damaged one; the first load will tell): {int(got):,} bytes here, the catalogue's "
                    f"{cat_total:,} ({nbytes(abs(int(got) - cat_total))} {'less' if got < cat_total else 'more'})")
    return ("exact" if exact else "ok"), note


def nbytes(n):
    """'1 byte' / '2,048 bytes' (n2: no '1 bytes')."""
    return f"{n:,} byte" + ("" if n == 1 else "s")


def local_note(k, path):
    """The file_state note of the file we would use for catalogue model k ('' when it is byte-equal or the size could not be read): printed by launch / pick and shown by the
    page whenever a not-byte-equal file is used (critic M1, R22: no silent use of a different build)."""
    try:
        st, why = file_state(path, MODELS[k], k)
    except Exception:
        return ""
    return why if st == "ok" and why else ""


def size_matches(path, m):
    """True when the file (all shards present) is within SIZE_TOLERANCE of the catalogue entry's size."""
    return file_state(path, m)[0] in ("ok", "exact")


def not_a_model_file(path):
    """True for a GGUF that is not a model to run: a draft / MTP head, or general.type imatrix / adapter / mmproj / lora (critic m4: find_local and catalogue_skips agree)."""
    if is_draft_head(path):
        return True
    try:
        mc.planner_path()
        from gguf_plan import read_meta, shards
        return str(read_meta(shards(path)[0]).get("general.type") or "").lower() in NOT_A_MODEL_TYPES
    except Exception:
        return False


def catalogue_skips(folders):
    """critic m-e: [(path, id, got_bytes, want_bytes, why)] for files named like a catalogue row that find_local does NOT take (size off by over 10 %, shards missing or cut
    short (also when shard 1 is the one missing, critic mi1), or a finetune by its name/header). One entry per shard set."""
    out, seen = [], set()
    for f in folders:
        for p in sorted(glob.glob(os.path.join(glob.escape(f), "*.gguf")) + glob.glob(os.path.join(glob.escape(f), "*", "*.gguf"))):          # sorted: the same answer whatever order the folder is listed in (critic MA3)
            b = os.path.basename(p)
            if b.lower().startswith("mmproj") or not any(re.search(m["pattern"], b) for m in MODELS.values()):
                continue
            mm = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", b)
            key = None
            if mm:
                key = re.sub(r"-\d{5}-of-", "-of-", os.path.realpath(p))
                if key in seen:
                    continue
                first = p[:-len(mm.group(0))] + f"-00001-of-{mm.group(2)}.gguf"
                if mm.group(1) != "00001" and os.path.exists(first):
                    continue          # the first shard speaks for the set: it is judged when its own turn comes (not marked as seen here)
            if key:
                seen.add(key)          # marked only now: this member judges the whole set
            if not_a_model_file(p):
                continue
            for k, m in MODELS.items():
                if re.search(m["pattern"], b):
                    try:
                        got = float(sum(os.path.getsize(q) for q in mc.model_parts(p)))
                    except OSError:
                        continue
                    st, why = file_state(p, m, k)
                    if st in ("off", "incomplete"):
                        out.append((os.path.abspath(p), k, got, m["size"], why))
                    else:
                        ft = finetune_hint(p, b, header_only=(st == "exact"))
                        if ft:
                            out.append((os.path.abspath(p), k, got, m["size"], f"its {ft[1]} says '{ft[0]}': a finetune, not the catalogue's file"))
    return out


def find_local(folders, ollama_stores=None):
    """{model id: path of the first file} for the candidates found in the folders (depth 2) and in Ollama's stores."""
    found = {}
    for f in folders:
        for p in glob.glob(os.path.join(glob.escape(f), "*.gguf")) + glob.glob(os.path.join(glob.escape(f), "*", "*.gguf")):
            b = os.path.basename(p)
            if re.search(r"-\d{5}-of-\d{5}\.gguf$", b) and not re.search(r"-00001-of-\d{5}\.gguf$", b):
                continue
            if is_draft_head(p):
                continue
            for k, m in MODELS.items():
                if k not in found and re.search(m["pattern"], b) and not not_a_model_file(p):
                    st = file_state(p, m, k)[0]
                    if st in ("ok", "exact") and not finetune_hint(p, b, header_only=(st == "exact")):
                        found[k] = os.path.abspath(p)
    return find_ollama(found, ollama_stores)


NOT_A_MODEL_TYPES = ("imatrix", "adapter", "mmproj", "lora")           # general.type values of GGUF files that are not a model to run
DRAFT_ARCHS = ("dflash", "eagle", "medusa")                               # architectures that are draft heads: they run beside a model, not on their own


DENSE_GPU_MARGIN = (0.5 + 0.3) * GIB      # critic m-h: the plan's 0.5 GiB margin plus the driver context and compute buffer (gguf_plan.DENSE_FIXED_GIB 0.3 GiB, measured on one laptop)


def dense_fit_words(size, ram_cap, vram=None, kv=None, vram_free=False):
    """(key, words) for a dense file of `size` bytes: where it fits. key: gpu | spill (fits RAM, not the GPU, a GPU is there) | ram | split | drive | unknown. ram_cap: bytes the server may use; vram: GPU bytes (None = no GPU
    or unknown, 0 = a GPU with nothing free), FREE bytes when vram_free else the card's TOTAL (the picker does not read free memory: the words say which). The GPU fit is an
    ESTIMATE: f16 KV cache for kv bytes plus DENSE_GPU_MARGIN (critic m-b, m-g, m-h). A dense model bigger than RAM alone is not 'read from the drive' while RAM and the GPU together hold it (critic M2)."""
    if not ram_cap:
        return "unknown", ""
    need = size + mc.STOCK_HEADROOM
    which = "free GPU memory" if vram_free else "the card's total GPU memory (its free memory is not read here)"
    # critic m1: the KV cache of the context counts (kv bytes; None = not known, then only the weights are judged and the words say so)
    if vram and size + (kv or 0) + DENSE_GPU_MARGIN <= vram:
        return "gpu", (f"estimate: weights and f16 KV cache fit in {which}" if kv else f"estimate: weights fit in {which} (the KV cache for your context is not counted)")
    if need <= ram_cap:
        if vram_free and vram == 0:        # LAUNCHER-1514 C1: nothing free on the card right now: all layers, not "part of them", and no quant fits a full card
            return "spill", ("fits in RAM, but there is no free GPU memory right now: the launcher leaves the placement to llama.cpp's --fit, which can then put few or no layers on the GPU, so (forecast, not measured) expect it to run mostly on the CPU or in shared memory, which is much slower; "
                             "free GPU memory (close the programs that hold it) and check again")
        if vram or (vram_free and vram == 0):       # MODELS-731 (R22): a GPU is there (LAUNCHER-1514 N2: free memory 0 = a GPU with nothing free; the picker's total 0 = no GPU) and the file does not fit it: llama.cpp keeps the rest of the layers on the CPU / in shared memory, which is slow
            return "spill", (f"fits in RAM but not in {which}" + (" with the KV cache" if kv else " (the KV cache is not counted)") + ": part of the layers run on the CPU or in shared memory, which is much slower "
                             "(measured once on our test PC with an older launcher, 27B dense, 16 GB card, after 20k tokens: a 16.5 GB file 16.9 tok/s, a 14.3 GB file 28.8, a 13.2 GB file 35.0; a forecast); "
                             "a smaller quant that fits the card is faster")
        return "ram", "fits in RAM"
    if vram and need <= ram_cap + vram:          # critic m2: the same headroom as the RAM step
        return "split", f"bigger than RAM alone, fits RAM and {which} together: part of the layers run on the CPU (slower)"
    where = (" (no GPU memory found)" if vram is None else " (no free GPU memory right now)" if vram_free and vram == 0 else f" and {which} together")
    return "drive", f"bigger than RAM{where}: the part that does not fit is read from the drive for each token (slow)"


# whole words only (critic MJ1: "Flora", "endpoint", "Emergent" are not hits), and no "merge": llama-gguf-split --merge writes "...-merged.gguf" of the SAME model
FINETUNE_WORDS = re.compile(r"(?<![A-Za-z0-9])(?:abliterat(?:ed|ion)?|uncensor(?:ed)?|heretic|fine-?tun(?:e|ed)|distill(?:ed)?|roleplay|rp|dpo|sft|lora|nsfw)(?![A-Za-z0-9])", re.I)


def finetune_hint(path, name=None, header_only=False):
    """critic m-d: the word that says a file is a finetune / merge of a catalogue model, from its file name, GGUF general.name / basename / finetune; None when nothing says so.
    This catches finetunes that SAY they are one; a same-size finetune that says neither is not detected (only the catalogue's sha256 would).
    header_only: byte-for-byte catalogue files win over a word in the FILE NAME (critic MJ1); only the header's general.name / basename / finetune can still reject them.
    Returns (word, "name" | "header") or None."""
    names = [] if header_only else [("name", name or os.path.basename(path))]
    try:
        mc.planner_path()
        from gguf_plan import read_meta, shards
        meta = read_meta(shards(path)[0])
        names += [("header", str(meta.get(k) or "")) for k in ("general.name", "general.basename", "general.finetune")]
    except Exception:
        pass
    for where, n in names:
        m = FINETUNE_WORDS.search(n)
        if m:
            return m.group(0).lower(), where          # (word, "name" | "header"): what was actually read (critic mi7)
    return None


def other_local(folders, known=(), ram_cap=None, vram=None):
    """AUDIT-PUBLIC 3 (a): every other model file in the folders (depth 2) that the catalogue does not name, so a dense model or a quant we have no row for is listed
    instead of being invisible. -> [{"path", "name", "arch", "kind": "dense" | "moe" | "unreadable", "size", "verdict"}], biggest first. Skips the catalogue's own files (known),
    vision projectors (mmproj*), draft / MTP heads and every shard but the first. ram_cap: bytes the server may use (the fit verdict); None = not judged."""
    known = {os.path.realpath(p) for p in known}          # critic m8: a symlinked copy is the same file
    out, seen = [], set()
    for f in folders:
        for p in glob.glob(os.path.join(glob.escape(f), "*.gguf")) + glob.glob(os.path.join(glob.escape(f), "*", "*.gguf")):
            ap_, b = os.path.abspath(p), os.path.basename(p)
            rp_ = os.path.realpath(p)
            if rp_ in known or rp_ in seen or b.lower().startswith("mmproj"):
                continue
            seen.add(rp_)
            if re.search(r"-\d{5}-of-\d{5}\.gguf$", b) and not re.search(r"-00001-of-\d{5}\.gguf$", b):
                continue
            if is_draft_head(p):
                continue
            e = {"path": ap_, "name": b, "arch": None, "kind": "unreadable", "size": None, "verdict": "header not readable: not judged"}
            try:
                e["size"] = float(sum(os.path.getsize(q) for q in mc.model_parts(p)))
                mc.planner_path()
                from gguf_plan import read_meta, shards
                meta = read_meta(shards(p)[0])
                e["arch"] = meta.get("general.architecture")
                gtype = str(meta.get("general.type") or "").lower()
                if gtype in NOT_A_MODEL_TYPES or not e["arch"] or str(e["arch"]).lower().startswith(DRAFT_ARCHS) or re.search(r"dflash|imatrix", b, re.I):
                    continue          # critic M1: an importance matrix, adapter, projector or draft head is not a model to run
                moe = any(k.endswith(".expert_count") and isinstance(v, int) and v > 0 for k, v in meta.items())
                e["kind"] = "moe" if moe else "dense"
                sib = next((k for k, m_ in MODELS.items() if re.search(m_["pattern"], b)), None)      # critic m3: named like a catalogue row, but not its file
                e["note"] = ""
                if sib:
                    st, st_why = file_state(p, MODELS[sib], sib)
                    ft = finetune_hint(p, b, header_only=(st == "exact"))
                    if st == "incomplete":
                        e["note"] = f"named like {MODELS[sib]['name']} but {st_why}; `moe_cache.py launch` continues the download when the files are at their catalogue path in a model folder"
                    elif ft:
                        e["note"] = f"named like {MODELS[sib]['name']} but its {ft[1]} says '{ft[0]}': a finetune, no measured plan for it"
                    elif st == "off":
                        e["note"] = f"a different build of {MODELS[sib]['name']} (its size is not the catalogue's within 10 %: another quant, a partial download or a finetune), no measured plan for it"
                    else:
                        e["note"] = f"a second copy of the catalogue file of {MODELS[sib]['name']} (same size; the first one found is the one used)"
                fits = None if not ram_cap else e["size"] + mc.STOCK_HEADROOM <= ram_cap
                if e["kind"] == "dense":
                    try:
                        from gguf_plan import kv_bytes
                        kvb = kv_bytes(shards(p)[0], 8192)
                    except Exception:
                        kvb = None
                    key, words = dense_fit_words(e["size"], ram_cap, vram, kvb)
                    words = words + (" (at 8192 tokens of context)" if kvb and key == "gpu" else "")
                    e["verdict"] = ("dense: no experts for moe-cache to manage; the launcher runs plain llama-server and llama.cpp's --fit places the layers"
                                    + ("" if not words else "; " + words))
                else:
                    e["verdict"] = ("MoE: not in our catalogue (no measured plan for this file)"
                                    + ("" if fits is None else ("; fits in RAM: the launcher runs stock llama-server unless some expert layers stay on the CPU (then the plugin)" if fits
                                                                else "; bigger than RAM: the launcher runs it with the expert cache")))
            except Exception as ex:
                e["verdict"] = f"header not readable ({type(ex).__name__}): not judged"
            out.append(e)
    return sorted(out, key=lambda e: -(e["size"] or 0))


def other_local_lines(rows):
    """The picker's text for other_local() rows (empty list: no lines)."""
    if not rows:
        return []
    return ["other model files here (not in the catalogue; moe_cache.py server MODEL.gguf runs any of them):"] + [
        f"  {e['name']}  {(e['size'] or 0) / 1e9:.1f} GB  {e['arch'] or '?'}  {e['verdict']}" + (f"; {e['note']}" if e.get("note") else "") for e in rows]


def machine_specs(folders=None, ls=None):
    """Everything the rules read, in plain units (bytes, booleans, None when unknown)."""
    folders = model_folders(folders)
    disk_at = next((f for f in folders if os.path.isdir(f)), os.path.expanduser("~"))
    name, vram = dedicated_vram()
    avx2, avx512 = cpu_flags()
    try:
        free = float(shutil.disk_usage(disk_at).free)
    except OSError:
        free = None
    partial = find_partial(folders + [default_download_folder()])
    dl = default_download_folder()
    while dl and not os.path.exists(dl) and os.path.dirname(dl) != dl:
        dl = os.path.dirname(dl)
    try:
        dfree = float(shutil.disk_usage(dl).free)
    except OSError:
        dfree = None
    pfree = {}
    for k_, b_ in partial.items():
        try:
            pfree[k_] = float(shutil.disk_usage(b_).free)
        except OSError:
            pass
    return {"os": "Windows" if WINDOWS else sys.platform, "ram_total": mc.mem_total(), "ram_cap": mc.mem_cap() or mc.mem_total(),      # LAUNCHER-1429 #11: MOE_CACHE_MAX_RAM_GB=0 means no cap (mem_cap() is None): the picker used 0 GB and offered nothing; no cap = all RAM
    "gpu": name, "vram": vram,
            "disk_path": disk_at, "disk_free": free, "disk_kind": disk_kind(disk_at), "avx2": avx2, "avx512": avx512,
            "llama_build": llama_build(ls or mc.default_llama_server()), "local": find_local(folders),
            "partial": partial, "partial_free": pfree, "download_free": dfree, "download_path": default_download_folder(),
            "gpu_problem": GPU_PROBLEM[0], "gpu_exit": GPU_EXIT[0]}      # read in the same call as `name, vram` above (the warning takes them from the spec, not from a module global)


# ---- the rules (pure: unit-tested with fake specs, tests/picker_test.py) ----

def size_of(k, local):
    """Bytes of model k: the file's own size when it is here as one file (Ollama's Q4_K_M is not the unsloth one we measured), else the candidate's."""
    p = (local or {}).get(k)
    try:
        if p and not re.search(r"-\d{5}-of-\d{5}\.gguf$", p):
            return os.path.getsize(p)
    except OSError:
        pass
    return MODELS[k]["size"]


def catalogue_files(k):
    """The catalogue's file list of model k: [{name, path, bytes, sha256}] (empty when the row lists none)."""
    return (CAT.get(k) or {}).get("files") or []


def own_fetch(k):
    """True when moe-cache downloads model k itself (resumable, sha256-checked, no `hf` needed): every catalogue file has bytes and sha256."""
    files = catalogue_files(k)
    return bool(files) and all(f.get("sha256") and f.get("bytes") for f in files)


def default_download_folder():
    return os.path.join(os.path.expanduser("~"), "models")


def remaining_bytes(k, base=None):
    """Bytes of model k still to fetch into `base` (default ~/models): the catalogue files that are not there at their catalogue path with exactly their bytes, minus what a
    .part file already holds (the same rule as fetch_catalogue_files; critic MA1). The whole model when the row lists no files."""
    files = catalogue_files(k)
    if not files:
        return float(MODELS[k]["size"])
    base = base or default_download_folder()
    need = 0.0
    for f in files:
        path = os.path.join(base, *f["path"].split("/"))
        try:
            if os.path.isfile(path) and os.path.getsize(path) == f["bytes"]:
                continue
            part = path + ".part"
            need += f["bytes"] - (min(os.path.getsize(part), f["bytes"]) if os.path.isfile(part) else 0)
        except OSError:
            need += f["bytes"]
    return need


def need_free(k, base=None):
    """Free disk a download of model k needs: what is still to fetch into `base` + 2 GB, or the model's own minimum (DeepSeek: 240 GB, the Engram file is read from the drive)."""
    m = MODELS[k]
    rem = remaining_bytes(k, base)
    mf = m.get("min_free", 0.0)
    if mf:          # the model's own minimum counts the whole model: what is already on the disk is not needed again (critic: DeepSeek 240 GB)
        mf = max(0.0, mf - max(0.0, m["size"] - rem))
    return max(rem + 2e9, mf)


def find_partial(folders):
    """{model id: folder} for a catalogue model whose files (or .part files) are partly there at their catalogue path under one of the folders: the download continues in
    that folder (critic MA1 / mi2). A partial set anywhere else is not found here (catalogue_skips names it)."""
    out = {}
    for k in MODELS:
        files = catalogue_files(k)
        if not files:
            continue
        for f in folders:
            got = [(os.path.join(f, *x["path"].split("/")), x) for x in files]
            here = [(p_, x) for p_, x in got if os.path.isfile(p_) or os.path.isfile(p_ + ".part")]
            if here and not all(os.path.isfile(p_) and os.path.getsize(p_) == x["bytes"] for p_, x in got):
                if k in find_local([f], []):
                    continue          # critic m6: find_local already takes this set (all shards, within tolerance): it is not a partial download
                out[k] = f
                break
    return out


def download_conflicts(k, folder):
    """[(path, size_or_-1, catalogue_bytes)] for catalogue files that already exist at their final name under `folder` and are NOT byte-exact: a download never replaces or deletes
    such a file (only .part files are resumed); it is refused with a printed reason (critic MA2, the hard rule)."""
    out = []
    for fe in catalogue_files(k):
        p_ = os.path.join(folder, *fe["path"].split("/"))
        if not os.path.lexists(p_):
            continue
        try:
            sz = os.path.getsize(p_) if os.path.isfile(p_) else -1
        except OSError:
            sz = -1
        if sz != fe["bytes"]:
            out.append((p_, sz, fe["bytes"]))
    return out


def conflict_text(conflicts, folder):
    """The refusal sentence for download_conflicts() (same words in `launch` and `pick`), with the way forward."""
    p_, sz, b = conflicts[0]
    what = ("is not a file" if sz < 0 else f"has {sz:,} bytes, the catalogue's file has {b:,} ({nbytes(abs(sz - b))} {'less' if sz < b else 'more'}: another build, a cut-off or damaged download, or a finetune)")
    return (f"Not downloading: {p_} already exists in {folder} and {what}. A download never replaces or deletes a file of yours. "
            f"Move it away and run this again, or use that file as it is with --model PATH.")


def download_precheck(k, folder, model_folders_=()):
    """(lines, refusal) before any download of model k into `folder`: why files of the user's with the catalogue's names were skipped, a partial set that is not at the catalogue
    path (the download starts from zero in `folder` and leaves it alone), and the refusal sentence (or None) when a final-name file there is not the catalogue's (the hard rule)."""
    lines = []
    want = {os.path.normcase(os.path.abspath(os.path.join(folder, *fe["path"].split("/")))) for fe in catalogue_files(k)}
    for path_, id_, got_, want_, why_ in catalogue_skips(list(model_folders_)):
        if id_ != k:
            continue
        continuing = why_.startswith("incomplete") and os.path.normcase(os.path.abspath(path_)) in want        # a partial set at the catalogue path is being continued: no "use it anyway" advice
        lines.append(f"Skipped your file {path_}: {why_}." + ("" if continuing else " To use it anyway: --model PATH."))
        if why_.startswith("incomplete") and os.path.normcase(os.path.abspath(path_)) not in want:      # judged by the catalogue path, not a folder prefix (critic)
            lines.append(f"Your partial download {path_} is not at {folder}/<catalogue path>, so this download goes to {folder} from zero and leaves those files where they are. "
                         f"To continue it instead, keep the files at their catalogue path ({catalogue_files(k)[0]['path']}) in a model folder and pass that folder with --models-dir.")
    conf = download_conflicts(k, folder)
    return lines, (conflict_text(conf, folder) if conf else None)


def fetch_catalogue_files(k, folder, say=print, fetched=None):
    """Download the catalogue files of model k straight from Hugging Face (HF_ENDPOINT overrides the host): the free disk of what is still missing is checked before the first
    byte, a cut download resumes from its .part file, each file is checked against its sha256 before it gets its final name. None, or an error sentence. (One path for `launch` and
    `pick`; critic pe1.)"""
    import moe_cache_fetch as fx
    files = catalogue_files(k)
    conf = download_conflicts(k, folder)
    if conf:          # the hard rule: a final-name file that is not byte-exact is never replaced (fx.fetch would os.replace over it)
        return conflict_text(conf, folder)
    hf = (CAT.get(k) or {}).get("hf") or {}
    base = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    todo = [f for f in files if not (os.path.isfile(os.path.join(folder, *f["path"].split("/"))) and os.path.getsize(os.path.join(folder, *f["path"].split("/"))) == f["bytes"])]
    need = 0
    for f in todo:
        part = os.path.join(folder, *f["path"].split("/")) + ".part"
        need += f["bytes"] - (min(os.path.getsize(part), f["bytes"]) if os.path.isfile(part) else 0)
    err = fx.free_check(folder, need) if need else None
    if err:
        return err
    for f in todo:
        url = f"{base}/{hf.get('repo') or MODELS[k]['repo']}/resolve/{hf.get('revision') or 'main'}/{f['path']}"
        err = fx.fetch(url, os.path.join(folder, *f["path"].split("/")), f["bytes"], f["sha256"], say)
        if err:
            return "the download failed: " + err
        if fetched is not None:
            fetched.append(f["path"])          # fetch checked its sha256 while writing: no second full read needed (critic)
    return None


def includes(m):
    """The --include patterns of a model as a list (one string or a list)."""
    return [m["include"]] if isinstance(m["include"], str) else list(m["include"])


def sha256_file(path, progress=None, chunk=8 * 1024 * 1024):
    """sha256 hex digest of a file, read in chunks (a model is tens of GB); progress(done_bytes, total_bytes) is called after each chunk."""
    import hashlib
    h, done, total = hashlib.sha256(), 0, os.path.getsize(path)
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            done += len(b)
            if progress:
                progress(done, total)
    return h.hexdigest()


def verify_download(k, folder, say=None, files=None):
    """Check the downloaded files of catalogue model k against the sha256 in models.json (AUD-030). The files are at folder/<their catalogue path>.
    Returns (problems, checked): problems = lines for a file that is missing or whose hash differs; checked = how many files had a hash and were read.
    A file with no sha256 in the catalogue is skipped. files overrides the catalogue's list (tests)."""
    say = say or mc.say
    problems, checked = [], 0
    for fe in files if files is not None else CAT[k]["files"]:
        want = (fe.get("sha256") or "").lower()
        if not want:
            continue
        path = os.path.join(folder, *fe["path"].split("/"))
        if not os.path.isfile(path):
            problems.append(f"{fe['path']}: not found in {folder} (the download did not produce it)")
            continue
        step = {"n": -1}

        def prog(done, total, name=fe["name"]):
            pct = int(done * 100 / max(total, 1)) // 10 * 10
            if pct != step["n"]:
                step["n"] = pct
                say(f"moe-cache: verifying {name}: {pct} %")
        got = sha256_file(path, prog)
        checked += 1
        if got != want:
            problems.append(f"{fe['path']}: sha256 {got} but the catalogue says {want} (corrupt or changed on Hugging Face)")
    return problems, checked


def measured_for(k, vram_gib, cap_gb):
    """The catalogue's measured numbers for model k from the best machine this PC is at least as strong as (90 % tolerance on RAM cap and VRAM, since a
    16 GB card reports 15.9): [(record, machine entry)], strongest machine first; [] when nothing was measured on a PC this small."""
    ms = CATALOGUE["machines"]
    out = [(r, ms[r["machine"]]) for r in CAT[k]["measured"]
           if cap_gb >= 0.9 * ms[r["machine"]]["cap_gb"] and vram_gib >= 0.9 * ms[r["machine"]]["vram_gib"]]
    return sorted(out, key=lambda x: (-x[1]["cap_gb"], -x[1]["vram_gib"], x[0]["metric"] != "decode_tps", x[0].get("ctx") or 0))


def fit(spec, k, ctx, use, local=None):
    """THE fit rule: does model k run on this machine at context `ctx` for `use` (agents | chat | docs)? -> {"verdict": "fits" | "tight" | "no",
    "reason": text, "reasons": [text]}. Built from the launcher's own numbers, not new arithmetic: the memory the server may use (spec["ram_cap"] =
    mem_cap(): RAM minus max(4 GiB, 12.5 %)), the stock-or-plugin rule (moe_cache.decide: file + STOCK_HEADROOM fits the cap = stock llama-server),
    the planner's KV size (kv_estimate -> gguf_plan.kv_bytes) and the VRAM margin of the tuner. The thresholds come from the catalogue's "fit" block.
      no    it will not run or not usefully: llama-server too old, bigger than the memory and below the model's floor (RAM, VRAM), on a hard disk, the
            KV cache alone does not fit, or the model is marked not for this use
      tight it runs, but outside what we measured: the PC is smaller than every machine measured, the context is longer than the longest measured,
            this use or the drive type is untested, or model + KV is more than RAM cap + VRAM
      fits  none of the above."""
    e = CAT[k]
    f = e["fit"]
    local = spec.get("local") if local is None else local
    cap = (spec.get("ram_cap") or 0) / 1e9
    vram = (spec.get("vram") or 0) / GIB
    size = size_of(k, local or {})
    stock = size + mc.STOCK_HEADROOM <= cap * 1e9
    no, tight = [], []
    if use in e["avoid_uses"]:
        no.append(f"not for {USE_SHORT[use]}: {e['name'].split(' ')[0]} is for {' and '.join(e['uses'])} only")
    elif use not in e["uses"]:
        tight.append(f"not tested for {USE_SHORT[use]}")
    build, mb = spec.get("llama_build"), f.get("min_build")
    if mb and build is not None and build < mb:
        no.append(f"your llama-server is b{build}, this model needs b{mb} or newer")
    elif mb and build is None:
        tight.append(f"your llama-server's build could not be read (this model needs b{mb} or newer)")
    if not stock:
        sc = f.get("small_ctx_floor")
        if f.get("stock_only"):
            no.append(f"{size / 1e9:.0f} GB does not fit in the {cap:.0f} GB the server may use, and this model is only suggested where it fits")
        elif spec.get("disk_kind") == "HDD":
            no.append(f"{size / 1e9:.0f} GB is bigger than the {cap:.0f} GB the server may use and the models are on a hard disk (experts are read from the drive all the time)")
        elif cap < f.get("min_cap_gb", 0):
            if sc and ctx <= sc["ctx"] and cap >= sc["min_cap_gb"]:
                tight.append(f"only {cap:.0f} GB for the server: works for context up to {sc['ctx']} and {sc['note']}")
            else:
                no.append(f"needs a server memory of {f['min_cap_gb']} GB or more, you have {cap:.0f} GB")
        elif f.get("needs_ssd") and spec.get("disk_kind") != "SSD":
            tight.append("could not tell whether the models' drive is an SSD; this model reads most of itself from the drive")
        elif f.get("needs_ssd_if_oversize") and spec.get("disk_kind") is None:
            tight.append("could not tell whether the models' drive is an SSD (bigger than memory: experts are read from it)")
        if vram < f.get("min_vram_gib", 0):
            no.append(f"needs a GPU with {f['min_vram_gib']} GiB or more, you have {vram:.0f} GiB")
    kv = kv_estimate(k, ctx, (local or {}).get(k))["bytes"]
    margin = float(spec["gpu_margin"]) if spec.get("gpu_margin") is not None else GPU_MARGIN_GIB
    avail = cap * 1e9 + (max(0.0, vram - margin) * GIB if vram else 0.0)
    if kv > avail:
        no.append(f"the KV cache alone at context {ctx} ({kv / 1e9:.1f} GB) is more than the {avail / 1e9:.0f} GB of RAM cap + VRAM")
    elif stock and size + kv > avail:
        tight.append(f"model {size / 1e9:.1f} GB + KV cache {kv / 1e9:.1f} GB at context {ctx} is more than RAM cap + VRAM ({avail / 1e9:.0f} GB)")
    tested = f.get("ctx_tested_max", 0)
    if ctx > tested:
        tight.append(f"context {ctx} is longer than any we ran it at ({tested})" if tested else "we have never run it")
    if not no:
        done = [x for x in measured_for(k, vram, cap) if x[0].get("covers_fit", True)]      # --fast numbers (approximate) do not make a machine class tested
        if not e["measured"]:
            tight.append("no measurement of it at all")
        elif not done:
            tight.append("measured only on bigger machines than yours (" + ", ".join(sorted({CATALOGUE['machines'][r['machine']]['name'].split(':')[0] + ' ' + str(CATALOGUE['machines'][r['machine']]['vram_gib']) + ' GiB GPU' for r in e['measured']})) + "): untested on this class of machine")
    verdict = "no" if no else "tight" if tight else "fits"
    reasons = no or tight or [("stock llama.cpp: " if stock else "through moe-cache: ") + f"model {size / 1e9:.1f} GB + KV cache {kv / 1e9:.1f} GB at context {ctx}, RAM cap {cap:.0f} GB + VRAM {vram:.0f} GiB; measured on a machine like this one"]
    return {"verdict": verdict, "reason": "; ".join(reasons), "reasons": reasons}


def recommend(spec, use, model=None):
    """One recommendation for `use` (agents | chat | docs) on the machine `spec` (machine_specs()). Returns
    {id, name, file, ctx, args, measured, untested, why[], warnings[], alternatives[{id, name, why}], local, download, memory}.
    model: a candidate id the user chose instead: it is used as asked and only warned about (too big for the memory or the disk, old llama.cpp,
    hard disk), never refused."""
    if use not in USES:
        raise ValueError(f"use: one of {', '.join(USES)}")
    cap = (spec.get("ram_cap") or 0) / 1e9                       # what the whole server may use (RAM minus max(4 GiB, 12.5 %)), GB
    vram = snap_gib((spec.get("vram") or 0) / GIB)
    local = spec.get("local") or {}
    hdd = spec.get("disk_kind") == "HDD"
    build = spec.get("llama_build")
    free = spec.get("disk_free")
    warn = []

    def fits(k):           # the launcher's own rule (moe_cache.decide): stock llama-server when model + 1.5 GB fits, else the plugin
        return size_of(k, local) + mc.STOCK_HEADROOM <= cap * 1e9

    partial = spec.get("partial") or {}

    def free_for(k):       # free disk where the download of k goes: the disk of its partial set's folder when the spec read it (critic MA1), else the model folder's disk
        f_ = (spec.get("partial_free") or {}).get(k)
        if f_ is None and not partial.get(k):
            f_ = spec.get("download_free")          # free disk where a fresh download really goes (~/models), which can be another drive than the first model folder (critic)
        return f_ if f_ is not None else free

    def where(k):      # the folder whose free disk free_for(k) measured
        return partial.get(k) or spec.get("download_path") or spec.get("disk_path")

    def placeable(k):      # already here, or enough free disk for what is still to fetch (2 GB to spare, or the model's own minimum); unknown free disk does not block
        f_ = free_for(k)
        return k in local or f_ is None or f_ >= need_free(k, partial.get(k))

    def drive_ok(k):       # a model bigger than memory reads experts from the drive all the time: not from an HDD
        return fits(k) or not hdd

    def ds_ok():           # DeepSeek-V4.1-Flash: llama.cpp b11870+, 240 GB free (or already here) and a drive known to be an SSD (110 GB of it is read from the drive)
        return (build is None or build >= DSV4_BUILD) and placeable("deepseek-v41-flash") and spec.get("disk_kind") == "SSD"

    def bolt_ok():
        return build is None or build >= BOLT_BUILD

    R = []     # candidate rules in order: (id, condition, ctx, measured text or None = untested here, why)
    if use == "agents":
        R += [("bolt", fits("bolt") and vram >= 12 and bolt_ok(), 131072,
               f"{PC}: an OpenCode session measured (speed figures follow in a later release), 190/202 tasks",
               "fits in your RAM, so llama.cpp runs it stock"),
              ("bolt", fits("bolt") and vram >= 6 and bolt_ok(), 65536, None,
               "fits in your RAM (stock llama.cpp); measured only with a 16 GB GPU: with less VRAM long prompts are slower"),
              ("qwen3.6-35b", True, 65536,
               f"{LAPTOP} and {PC}: measured, speed figures follow in a later release" if vram >= 6 else
               "no GPU, 12 GB RAM: measured with moe-cache on a laptop and a Ryzen mini PC, short prompts; speed figures follow in a later release",
               "the smallest candidate (3B active): the one that still runs agents at 64k on this machine")]
    elif use == "chat":
        R += [("glm-5.3", fits("glm-5.3"), 32768, None, "fits in your RAM: the biggest candidate, stock llama.cpp"),
              # IQ3_XXS is the default Flash-Next file again (owner 2026-11-07: most people use it, and the measured quality loss of Q2_0 is small but the name puts people off);
              # Q2_0 is the smaller option (earlier default: IQ3_XXS 2026-10-30, Q2_0 2026-11-05)
              ("flash-next-iq3_xxs", cap >= 24 and vram >= 12 and drive_ok("flash-next-iq3_xxs"), 32768,
               f"{PC}: 193/202 tasks (the most); speed figures follow in a later release",
               "the default Flash-Next file: 3-bit, reads best and the most tasks right (top-1 agreement with IQ3_S 76.5 % against 73.3 % for Q2_0, measured 2026-11-05, record pending); "
               "bigger than your RAM, moe-cache keeps the hot experts in RAM. Q2_0 is the smaller option (9 GB smaller, " + Q2_FAST + ")"),
              ("flash-next-q2_0", cap >= 24 and vram >= 12 and drive_ok("flash-next-q2_0"), 32768,
               f"{PC}: 191/202 tasks (2026-10-28); speed figures follow in a later release",
               "the smaller option: 9 GB smaller than IQ3_XXS, " + Q2_FAST + "; " + Q2_LESS),
              ("flash-next-q2_0", cap >= 24 and vram >= 6 and drive_ok("flash-next-q2_0"), 32768, None,
               f"the documented default; measured on {LAPTOP} only with the IQ2_XS file of the same size (speed figure follows in a later release)"),
              ("qwen3.5-122b", cap >= 24 and vram >= 6 and drive_ok("qwen3.5-122b"), 32768,
               f"{PC} and {LAPTOP}: measured, speed figures follow in a later release" if vram >= 12 else f"{LAPTOP}: measured, speed figure follows in a later release",
               "36.6 GB on disk instead of Flash-Next's 66 GB"),
              ("bolt", fits("bolt") and vram >= 6 and bolt_ok(), 32768, f"{PC}: measured, speed figure follows in a later release" if vram >= 12 else None,
               "fits in your RAM (stock llama.cpp)"),
              ("qwen3.6-35b", True, 32768,
               f"{LAPTOP}: measured stock and with moe-cache at 12 GB RAM; speed figures follow in a later release" if vram >= 6 else
               "no GPU, 12 GB RAM: measured with moe-cache; speed figures follow in a later release",
               "the smallest candidate (21.7 GB, 3B active)"),
              ("flash-next-q2_0", cap >= 11 and vram >= 6 and drive_ok("flash-next-q2_0"), 16384,
               None,       # the only laptop figures were measured with --fast / --fast=2, which are off (measured as no win) and not what --apply sets
               "a much bigger model through moe-cache; with this little RAM most experts are read from the drive, so it is slow (no speed measured in the default mode)"),
              # never the automatic pick (the rows above always match first): offered as alternatives, or chosen with --model; untested here, so no speed is quoted
              ("gpt-oss-120b", cap >= 24 and vram >= 6 and drive_ok("gpt-oss-120b"), 32768, None,
               "OpenAI's gpt-oss-120b (63.4 GB): general chat and short answers. A reasoning model: if answers come back empty, give it room or lower its effort "
               "(--reasoning-budget); sampling temperature 1.0, top-p 1.0; coding agents at 64k are not tested"),
              ("deepseek-v41-flash", cap >= 24 and vram >= 12 and ds_ok(), 8192, None,
               "DeepSeek-V4.1-Flash-1017 IQ1_M (231 GB, of which 111 GB is the Engram lookup table read from the SSD): chat and short answers only; "
               "long prompts are slow (a llama.cpp user reported very slow prompt reading); needs 240 GB free and a fast drive")]
    else:
        R += [("bolt", fits("bolt") and vram >= 12 and bolt_ok(), 131072,
               f"{PC}: measured at 57k and 114k tokens; speed figures follow in a later release",
               "fits in your RAM (stock llama.cpp)"),
              ("bolt", fits("bolt") and vram >= 6 and bolt_ok(), 65536, None, "fits in your RAM (stock llama.cpp); measured only with a 16 GB GPU"),
              ("qwen3.6-35b", True, 131072 if fits("qwen3.6-35b") and vram >= 12 else 65536,
               f"{PC}: measured at 128k; speed figures follow in a later release" if fits("qwen3.6-35b") and vram >= 12 else None,
               "the smallest candidate; long prompts on a small GPU or none are slow")]

    def placed(k):
        if k in local:
            return True
        if not placeable(k):
            msg_ = (f"{MODELS[k]['name']} needs {need_free(k, partial.get(k)) / 1e9:.1f} GB of free disk ({remaining_bytes(k, partial.get(k)) / 1e9:.1f} GB still to fetch + 2 GB margin; "
                    f"{(free_for(k) or 0) / 1e9:.1f} GB free at {where(k)}): not suggested")
            if msg_ not in warn:
                warn.append(msg_)
            return False
        return True

    if model is not None and model not in MODELS:
        raise ValueError("model: one of " + ", ".join(MODELS))
    chosen = None
    if model:      # the user's own choice: the rule's context and numbers when it has a rule, else a plain default; warnings only
        rule = next((r for r in R if r[0] == model), None)
        placed(model)
        chosen = (model, True, rule[2] if rule else {"chat": 32768}.get(use, 65536), rule[3] if rule else None,
                  "chosen by you" + ("" if rule else f" (not one of the picks for {USES[use]} on this machine)"))
    chosen = chosen or next((r for r in R if r[1] and placed(r[0])), None)
    if not chosen:      # no candidate that suits the machine is here or fits the disk: still the one that suits the machine (warn, never block), said plainly below
        chosen = next(r for r in R if r[1])
    k, _, ctx, measured, why = chosen
    nothing = bool(not model and cap < NOTHING_FITS_BELOW_CAP_GB and not (k in local))     # GUI-1155: the last rule always matched, so an 8 GB machine was told to use a 22 GB model
    hdd_nothing = bool(not model and not nothing and not drive_ok(k))     # DOCS-1546 (R22): the last rule always matched, so an HDD with a small RAM cap was told to use a model that reads experts from the disk
    nothing = nothing or hdd_nothing
    sib = SIBLINGS.get(k)
    if sib and not model and k not in local and sib in local and drive_ok(sib):     # the other Flash-Next file is already here: no 66-76 GB download
        why = f"{MODELS[sib]['name']} is already on this machine (same model, {SIBLINGS_WHY[sib]}); otherwise: {why}"
        k = sib
        chosen = (k, True, ctx, measured, why)
    m = MODELS[k]
    need_disk = need_free(k, partial.get(k))
    free_k = free_for(k)
    fits_disk = k in local or free_k is None or free_k >= need_disk
    missing = 0.0 if fits_disk else need_disk - free_k
    if not fits_disk:
        why = (f"This is the model that suits your machine, but it is not downloaded and the disk is too small: "
               + (f"{need_disk / 1e9:.0f} GB free needed ({m['size'] / 1e9:.1f} GB of files)" if "min_free" in m else f"{(need_disk - 2e9) / 1e9:.1f} GB still to fetch (+2 GB to spare) needed")
               + f", "
               f"{free_k / 1e9:.1f} GB free at {where(k)}, {missing / 1e9:.1f} GB missing. Nothing is downloaded. Free that space or add a model folder on a "
               f"bigger drive; the numbers below are for this model once it is there. " + why)
        warn.append(f"{m['name']}: {missing / 1e9:.1f} GB of disk missing at {where(k)}")
    if k == "bolt" and build is None:
        warn.append(f"Nemotron needs llama.cpp b{BOLT_BUILD} or newer; your llama-server's build could not be read (`llama-server --version`)")
    if k == "deepseek-v41-flash":
        if build is None:
            warn.append(f"DeepSeek-V4.1-Flash needs llama.cpp b{DSV4_BUILD} or newer; your llama-server's build could not be read (`llama-server --version`)")
        elif build < DSV4_BUILD:
            warn.append(f"your llama-server is b{build}: DeepSeek-V4.1-Flash needs b{DSV4_BUILD} or newer (update llama.cpp first, the older ones cannot load it)")
        if hdd:
            warn.append("DeepSeek-V4.1-Flash on a hard disk: 111 GB of it (the Engram table) is read from the drive; it needs a fast SSD")
        elif spec.get("disk_kind") != "SSD":
            warn.append("could not tell whether the models' drive is an SSD: DeepSeek-V4.1-Flash reads its 111 GB Engram table from the drive and needs a fast one")
        if use in ("agents", "docs"):
            warn.append("DeepSeek-V4.1-Flash is for chat and short answers only: long prompts are slow (very slow in a llama.cpp user's report) and "
                        "saved prompt state is unreliable until llama.cpp #31292; do not use it with --agent")
    if k == "gpt-oss-120b" and use in ("agents", "docs"):
        warn.append("gpt-oss-120b with coding agents or 64k prompts is not tested here (a reasoning model: check that the agent handles its reasoning_content)")
    if build is not None and build < BOLT_BUILD and use in ("agents", "docs") and fits("bolt"):
        warn.append(f"your llama-server is b{build}: Nemotron 3.5 Bolt (the pick here) needs b{BOLT_BUILD} or newer")
    if vram and spec.get("gpu_margin") is not None and float(spec["gpu_margin"]) > GPU_MARGIN_GIB + 0.01:
        warn.append(f"counting {float(spec['gpu_margin']):.1f} GiB of VRAM as left free (--gpu-margin), the launcher's default is {GPU_MARGIN_GIB:.1f}")
    elif vram and use in ("agents", "docs") and ctx >= 131072:
        warn.append(f"VRAM is counted minus {GPU_MARGIN_GIB:.1f} GiB, as the launcher does; if this GPU also draws your screen and answers slow down sharply, "
                    "start with --gpu-margin 2")
    if hdd:
        warn.append("the models are on a hard disk: only models that fit in RAM are suggested (moe-cache reads experts from the drive; "
                    "moe_cache.py check times it)")
    if spec.get("avx2") is False:
        warn.append("this CPU has no AVX2: llama.cpp's CPU kernels are much slower; untested")
    if not spec.get("vram"):
        warn.append("no GPU with its own memory found: everything runs on the CPU (set --vram if the GPU was not detected)"
                    + (f"; nvidia-smi is installed but failed and said: \"{spec['gpu_problem']}\"" if spec.get("gpu_problem") else f"; nvidia-smi is installed but failed (exit {spec['gpu_exit']}, no message)" if spec.get("gpu_exit") else ""))
    if use == "agents" and not spec.get("vram"):
        warn.append("agents send 5-20k-token prompts; without a GPU the first answer can take minutes (untested at 64k on such a machine)")
    kv = kv_estimate(k, ctx, local.get(k))
    need = m["size"] + kv["bytes"]
    margin = spec.get("gpu_margin")
    margin = GPU_MARGIN_GIB if margin is None else float(margin)
    usable_vram = max(0.0, (spec.get("vram") or 0) / GIB - margin) * GIB if vram else 0.0          # the same margin the launcher's tuner keeps (--gpu-margin)
    memory = {"model": m["size"], "kv": kv["bytes"], "kv_how": kv["how"], "total": need, "available": cap * 1e9 + usable_vram, "gpu_margin_gib": margin}
    if need > memory["available"] and fits(k):
        warn.append(f"model {m['size'] / 1e9:.1f} GB + KV cache {kv['bytes'] / 1e9:.1f} GB at context {ctx} ({kv['how']}) is more than RAM cap + VRAM "
                    f"({memory['available'] / 1e9:.1f} GB): a smaller context may be needed")
    engine = "stock llama.cpp (fits in RAM)" if fits(k) else "moe-cache (bigger than the memory the server may use)"
    args = (["--agent"] if use == "agents" else []) + ["--ctx", str(ctx)]
    alts = []
    for r in R:
        if r is not chosen and r[1] and r[0] != k and r[0] not in (a["id"] for a in alts) and placeable(r[0]) and drive_ok(r[0]):     # on a hard disk only models that fit in RAM (Codex 11c56798)
            alts.append({"id": r[0], "name": MODELS[r[0]]["name"], "why": r[4] + ("" if r[3] else " (untested on this class of machine)"),
                         "fit": fit(spec, r[0], r[2], use, local)})
    for lk in local:      # a model that is already here is worth knowing about even when it is not the best fit (not on a hard disk when it is bigger than RAM)
        if lk != k and lk not in (a["id"] for a in alts) and len(alts) < 2 and drive_ok(lk):
            alts.append({"id": lk, "name": MODELS[lk]["name"], "why": "already on this machine (not the best fit for it)",
                         "fit": fit(spec, lk, {"chat": 32768}.get(use, 65536), use, local)})
    if use == "agents" and k != "flash-next-iq3_xxs" and cap >= 24 and vram >= 12 and drive_ok("flash-next-iq3_xxs") and placeable("flash-next-iq3_xxs"):
        alts.append({"id": "flash-next-iq3_xxs", "name": MODELS["flash-next-iq3_xxs"]["name"],
                     "why": f"the default Flash-Next file (3-bit, 193/202 tasks), moe-cache; long context measured with Q2_0 on {PC}: "
                            "speed figures follow in a later release (2026-10-28); Q2_0 is the smaller option (" + Q2_FAST + ")",
                     "fit": fit(spec, "flash-next-iq3_xxs", 65536, use, local)})
    if hdd_nothing:
        msg = (f"Nothing fits this machine well: the models are on a hard disk and the server may use {cap:.0f} GB of RAM; even the smallest candidate ({m['name']}, "
               f"{m['size'] / 1e9:.0f} GB) is bigger than that, so its experts would be read from the hard disk while it answers. No recommendation. Put the models "
               f"on an SSD (--models-dir), or choose a model yourself (--model); we have no speed to quote for a hard disk.")
        warn.insert(0, msg); why = msg; measured = None; alts = []
    elif nothing:
        msg = (f"Nothing fits this machine well: the server may use {cap:.0f} GB of RAM and {vram:.0f} GiB of VRAM, and the smallest model we ever ran ({m['name']}, "
               f"{m['size'] / 1e9:.0f} GB) was tried with 12 GB of RAM or more. No recommendation. You can still choose a model yourself (--model), but we have no speed to quote for it.")
        warn.insert(0, msg); why = msg; measured = None; alts = []
    ln = local_note(k, local[k]) if local.get(k) and not nothing else ""
    if ln:
        warn.append(f"{local[k]}: {ln}")
    out = {"id": k, "name": m["name"], "use": use, "local_note": ln, "size": size_of(k, local), "ctx": ctx, "args": args, "engine": engine,
           "measured": measured or "untested on this class of machine", "untested": not measured, "key": key_numbers(measured), "why": [why], "warnings": warn,
           "alternatives": alts[:2], "fit": fit(spec, k, ctx, use, local), "memory": memory, "local": local.get(k), "fits_disk": fits_disk, "disk_missing": missing,
           "download": None if (k in local or not fits_disk or nothing) else download_cmd(k, partial.get(k)), "nothing_fits": nothing}
    return out


def key_numbers(measured):
    """[(label, value)] for the card's one-line summary, from the first machine in the measured text: decode and prompt speed (tok/s), tasks passed."""
    num = r"(\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?)"
    out = []
    for label, rxs in (("decode", (r"decode " + num + r"(?: tok/s| at)", num + " tok/s decode", r"(?<![\w/])" + num + r" tok/s(?! (?:prompts|at 64k))(?!.*decode)")),
                       ("prompt", (r"prompts? " + num + " tok/s", num + " tok/s prompts"))):
        for rx in rxs:
            m = re.search(rx, measured or "")
            if m:
                out.append((label, m.group(1) + " tok/s")); break
    m = re.search(r"(\d+/\d+) tasks", measured or "")
    if m:
        out.append(("tasks", m.group(1)))
    return out


def kv_estimate(k, ctx, path=None):
    """Bytes of KV cache + recurrent state at `ctx` (f16): from the model's header when the file is here (planner/gguf_plan.kv_bytes, the planner's
    own numbers), else Flash-Next from the PC's measured 256k buffers (KV 6144 + indexer 1536 + state 450 MiB), else the planner's flat 40 KB
    per token (an over-estimate for hybrid models)."""
    if path:
        try:
            mc.planner_path()
            import gguf_plan
            v = gguf_plan.kv_bytes(path, ctx)
            if v:
                return {"bytes": float(v), "how": "from the model's header"}
        except Exception:
            pass
    if k.startswith("flash-next"):
        return {"bytes": (6144 + 1536) * 2**20 * ctx / 262144 + 450 * 2**20, "how": "measured on the PC at 256k, scaled"}
    return {"bytes": 40_000.0 * ctx, "how": "flat 40 KB per token, an over-estimate"}


def download_cmd(k, folder=None):
    """What to run to get model k (printed or asked for; never run without the user's yes). "command" is every step, one per line; "steps" the same as a
    list. A model made of several files that must be linked (DeepSeek: the Engram file is also shard 6) gets the linking step after the download."""
    m = MODELS[k]
    d = folder or default_download_folder()
    files = catalogue_files(k)
    inc = [f["path"] for f in files] or includes(m)          # critic pe2: exactly the catalogue files, not a wider glob
    steps = [f'hf download {m["repo"]} ' + " ".join(f'--include "{x}"' for x in inc) + f' --local-dir "{d}"']
    if m.get("link"):
        shard, target = m["link"]
        a, b = os.path.join(d, shard), os.path.join(d, target)
        steps.append(f'mklink /H "{a}" "{b}"' if WINDOWS else f'ln "{b}" "{a}"')
    out = {"size": m["size"], "source": f"https://huggingface.co/{m['repo']}", "folder": d, "steps": steps, "command": "\n".join(steps),
           "own_fetch": own_fetch(k), "files": [(f["path"], f["bytes"]) for f in files], "remaining": remaining_bytes(k, d)}
    if m.get("link"):
        out["note"] = ("the second step makes the Engram file also answer to the name of shard 6 of 6 (a hard link: same drive, no extra disk); "
                       "llama-server is started with the first shard and opens the rest")
    if m.get("sha256"):
        out["sha256"] = m["sha256"]
    if m.get("ollama"):          # TEST-146: no pull command of another tool (its file is another quant than the one measured here); a copy already in its store is used as it is
        out["ollama"] = f"if you already have it in Ollama's model store ({m['ollama']}), that copy is found and used instead, without these numbers (another quant than the measured file)"
    return out


# ---- the settings the launcher and the control page keep ----

def load_settings():
    try:
        d = json.load(open(SETTINGS_FILE, encoding="utf-8"))
    except Exception:
        return {}
    return d if isinstance(d, dict) else {}       # valid JSON that is not an object (a list, null) would break every .get() (AUD-036)


def _backup_damaged():
    """ui.json exists but is not a JSON object: keep it as ui.json.bad before it is replaced (AUD-036), so folders and settings are not lost silently."""
    try:
        d = json.load(open(SETTINGS_FILE, encoding="utf-8"))
        if isinstance(d, dict):
            return
    except FileNotFoundError:
        return
    except Exception:
        pass
    try:
        shutil.copyfile(SETTINGS_FILE, SETTINGS_FILE + ".bad")
        mc.say(f"moe-cache: {SETTINGS_FILE} was damaged: a copy is kept as {SETTINGS_FILE}.bad")
    except OSError:
        pass


class _settings_lock:
    """An exclusive lock on ui.json.lock (fcntl on Linux, msvcrt on Windows): the control page and `pick --apply` take turns."""
    def __enter__(self):
        os.makedirs(mc.CACHE_DIR, exist_ok=True)
        self.f = open(SETTINGS_FILE + ".lock", "a+b")
        if WINDOWS:
            import msvcrt
            self.f.seek(0)
            for _ in range(200):                       # LK_LOCK itself retries for 10 s only
                try:
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            else:                                      # never go on without the lock: a lost update is worse than a refused one (AUD-035)
                self.f.close()
                raise OSError("could not lock " + SETTINGS_FILE + " (another moe-cache is writing it); try again")
        else:
            import fcntl
            fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        try:
            if WINDOWS:
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        self.f.close()


def update_settings(change):
    """Read ui.json, let change(dict) edit it and write it back, under the lock and atomically (a temporary file, then replace), private to this
    user (0600). Each writer changes only its own keys: `pick --apply` and the open control page no longer lose each other's settings, and a
    reader never sees a half-written file (audit 2026-10-29: the page wrote in place; a pick reading it then wrote back only its own keys).
    Returns the new settings."""
    with _settings_lock():
        _backup_damaged()
        s = load_settings()
        change(s)
        tmp = f"{SETTINGS_FILE}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
        os.replace(tmp, SETTINGS_FILE)
    return s


def apply(rec, settings=None):
    """Put the recommendation into the settings: "pick" (what was chosen and why) and, when the file is here, "last" (what Start, `server` and
    `on-demand` without a model use). settings=None: written to ui.json (update_settings). A dict: changed in place only (the control page saves
    the two keys itself). Returns the settings. A result that recommends nothing (nothing_fits) is never saved: ValueError, settings untouched."""
    if rec.get("nothing_fits"):          # DOCS-1546 (Codex 2d40ec48 M): "no recommendation" must not become the launcher's default model
        raise ValueError("nothing fits this machine well, so there is no recommendation to save; choose a model yourself with --model")
    if settings is None:
        return update_settings(lambda s: apply(rec, s))
    s = settings
    s["pick"] = {"id": rec["id"], "name": rec["name"], "use": rec["use"], "ctx": rec["ctx"], "args": rec["args"], "model": rec["local"],
                 "time": time.strftime("%Y-%m-%d %H:%M")}
    if rec["local"]:
        last = dict(s.get("last") or {})
        last.update({"model": rec["local"], "ctx": rec["ctx"], "agent": rec["use"] == "agents", "mode": "default", "engine": "auto"})
        s["last"] = last
    return s


def picked():
    """(model path, ctx, agent) of the applied pick, or None (no pick, or its file is gone)."""
    p = load_settings().get("pick") or {}
    path = p.get("model")
    if not path or not os.path.isfile(path):
        return None
    return path, int(p.get("ctx") or 65536), p.get("use") == "agents"


def pick_missing():
    """A line for `server` / `on-demand` without a model when a model was picked but its file is not here (not downloaded yet, or moved),
    else "" (audit 2026-10-29 P1: they said "none picked" right after a pick)."""
    p = load_settings().get("pick") or {}
    if not p.get("id") or picked():
        return ""
    return (f"you picked {p.get('name') or p['id']} ({p.get('use')}), but its file is not here yet: `moe_cache.py pick --use {p.get('use')}` "
            "offers the download (or put the .gguf in a model folder), then `moe_cache.py pick --use " + str(p.get("use")) + " --apply` again")


# ---- output ----

def gb(b):
    return "?" if b is None else f"{b / 1e9:.1f} GB"


def spec_lines(spec):
    return [f"RAM {gb(spec['ram_total'])}, the server may use at most {gb(spec['ram_cap'])} (RAM minus max(4 GiB, 12.5 %))",
            f"GPU {spec['gpu'] or 'none with its own memory'}" + (f", {spec['vram'] / GIB:.1f} GiB VRAM" if spec.get("vram") else ""),
            f"disk {gb(spec['disk_free'])} free at {spec['disk_path']} ({spec['disk_kind'] or 'SSD/HDD unknown'})",
            "CPU " + ", ".join(f"{n} {'yes' if v else 'no' if v is False else '?'}" for n, v in (("AVX2", spec["avx2"]), ("AVX-512", spec["avx512"]))),
            f"llama-server build {spec['llama_build'] or '? (not found or no --version)'}",
            "models here: " + (", ".join(MODELS[k]["name"] for k in spec["local"]) or "none of the candidates")]


def rec_lines(r):
    if r.get("nothing_fits"):          # GUI-1155: no model, no speed, no download
        return [f"{USES[r['use']]}: {r['why'][0]}"]
    out = [f"{USES[r['use']]}: {r['name']}  ({r['size'] / 1e9:.1f} GB, {r['engine']})",
           f"  context {r['ctx']}, options: {' '.join(r['args'])}",
           f"  memory: model {r['memory']['model'] / 1e9:.1f} GB + KV cache {r['memory']['kv'] / 1e9:.1f} GB ({r['memory']['kv_how']}) = {r['memory']['total'] / 1e9:.1f} GB; "
           f"this machine: RAM cap + VRAM (minus {r['memory']['gpu_margin_gib']:.1f} GiB margin) = {r['memory']['available'] / 1e9:.1f} GB",
           f"  measured: {r['measured']}"] + [f"  why: {w}" for w in r["why"]]
    out += [f"  or: {a['name']}: {a['why']}" for a in r["alternatives"]]
    out += [f"  note: {w}" for w in r["warnings"]]
    if r["local"]:
        out.append(f"  file: {r['local']}")
    elif not r["fits_disk"]:
        out.append(f"  not on this machine and {r['disk_missing'] / 1e9:.1f} GB of disk missing: no download is offered")
    else:
        d = r["download"]
        left = d.get("remaining")
        out.append(f"  not on this machine: {d['size'] / 1e9:.1f} GB from {d['source']}" + (f" ({left / 1e9:.1f} GB still to fetch: the rest is already in {d['folder']})" if left is not None and d.get("own_fetch") and left < d["size"] - 1e6 else ""))
        first, *more = d["steps"]
        out.append((f"  download (answer yes below: moe-cache fetches the files itself, resumable and sha256-checked, no hf needed; or by hand): {first}" if d.get("own_fetch")
                    else f"  download (you run it, or answer yes below): {first}"))
        out += [f"  then: {step}" for step in more]
        if d.get("ollama"):
            out.append(f"  ({d['ollama']})")
        if d.get("note"):
            out.append(f"  ({d['note']})")
        if d.get("sha256"):
            out.append(f"  sha256 of the file: {d['sha256']}")
    return out


DOWNLOAD_HINT = ("Run the same command again to continue: `hf download` normally keeps the files that finished (we have not tested that it also resumes a half-written one). "
                 "If it fails again, a proxy or VPN may be in the way: set HTTPS_PROXY for your proxy, or switch the VPN off, and retry.")


def ask(q, default=""):
    try:
        return input(q).strip().lower() or default
    except EOFError:
        return default


def pick(argv):
    ap = argparse.ArgumentParser(prog="moe_cache.py pick", description="recommend a model for this machine and what it is for; --apply uses it")
    ap.add_argument("--use", choices=list(USES), help="agents (coding agents, 64k-256k context), chat, docs (long documents); asked when left out")
    ap.add_argument("--model", choices=list(MODELS), help="use this candidate instead of the recommendation (only warned about, never refused)")
    ap.add_argument("--gpu-margin", type=float, help="GiB of VRAM counted as left free (the launcher's --gpu-margin; default 0.5)")
    ap.add_argument("--apply", action="store_true", help="write the choice into the launcher's settings (server / on-demand without a model use it)")
    ap.add_argument("--models-dir", action="append", default=[], help="another folder with .gguf files (repeatable)")
    ap.add_argument("--llama-server", default=mc.default_llama_server())     # as server / check: LLAMA_SERVER, PATH, C:\\llama or install.sh's folder
    ap.add_argument("--no-verify", action="store_true", help="after a download, do not check the files against the catalogue's sha256")
    ap.add_argument("--json", action="store_true", help="print the machine and the recommendations as JSON")
    a = ap.parse_args(argv)
    spec = machine_specs(a.models_dir, a.llama_server)
    if a.gpu_margin is not None:
        spec["gpu_margin"] = a.gpu_margin
    tty = sys.stdin.isatty() and not a.json
    use = a.use
    if not use and tty:
        mc.say("\n".join(["moe-cache: this machine"] + ["  " + l for l in spec_lines(spec)]))
        mc.say("What is it for?  1) agents / coding (Hermes, OpenCode)  2) plain chat  3) long documents")
        use = {"1": "agents", "2": "chat", "3": "docs"}.get(ask("choose 1-3 [1]: ", "1"), "agents")
    uses = [use] if use else list(USES)
    recs = [recommend(spec, u, a.model) for u in uses]
    others = other_local(model_folders(a.models_dir), spec.get("local", {}).values(), spec.get("ram_cap"), spec.get("vram"))
    if a.json:
        print(json.dumps({"machine": spec, "recommendations": recs, "other_local": others}, indent=1))
    else:
        if not tty:
            mc.say("\n".join(["moe-cache: this machine"] + ["  " + l for l in spec_lines(spec)]))
        for r in recs:
            mc.say("\n".join(rec_lines(r)))
        if others:
            mc.say("\n".join(other_local_lines(others)))
    if len(recs) != 1:
        if a.apply:
            raise SystemExit("--apply needs --use agents|chat|docs")
        if not a.json:
            mc.say("pick one and use it: moe_cache.py pick --use agents|chat|docs --apply")
        return 0
    r = recs[0]
    if not r["local"] and tty and r["download"] and (own_fetch(r["id"]) or shutil.which("hf")):
        d = r["download"]
        notes, refusal = download_precheck(r["id"], d["folder"], model_folders(a.models_dir))          # the same guard and words as `launch`
        for n_ in notes:
            mc.say("moe-cache: " + n_)
        if refusal:
            raise SystemExit(refusal)
        left_ = d.get("remaining") if d.get("own_fetch") else None
        if ask(f"download {((left_ if left_ is not None else d['size']) / 1e9):.1f} GB" + (f" (of {d['size'] / 1e9:.1f} GB; the rest is already there)" if left_ is not None and left_ < d["size"] - 1e6 else "")
               + f" from {d['source']} into {d['folder']} now? [y/N] ", "n") == "y":
            os.makedirs(d["folder"], exist_ok=True)
            m_ = MODELS[r["id"]]
            fetched = []
            if own_fetch(r["id"]):          # critic pe1: the same resumable, sha256-checked fetch as `launch`, no `hf` needed
                err = fetch_catalogue_files(r["id"], d["folder"], mc.say, fetched)
                if err:
                    raise SystemExit(f"{err}\nNothing was started. Run the same command again: the download continues from the .part file(s) already here. If it fails again, a proxy or VPN may be in the way: set HTTPS_PROXY, or switch the VPN off.")
            else:
                conf_ = download_conflicts(r["id"], d["folder"])          # the hard rule holds for the hf branch too (critic m7)
                if conf_:
                    raise SystemExit(conflict_text(conf_, d["folder"]))
                rc = subprocess.call(["hf", "download", m_["repo"], "--include", *([fe["path"] for fe in catalogue_files(r["id"])] or includes(m_)), "--local-dir", d["folder"]])          # critic m5: the exact catalogue files, no glob
                if rc:
                    raise SystemExit(f"download failed (exit {rc}); nothing was changed. {DOWNLOAD_HINT}")
            if not a.no_verify:
                bad, n = verify_download(r["id"], d["folder"], files=[fe for fe in CAT[r["id"]]["files"] if fe["path"] not in fetched])          # fetched files were sha256-checked while written
                if bad:
                    raise SystemExit("the file(s) at the catalogue path do not match the catalogue's sha256 (a file that was already there, or a download that went wrong), so they are NOT used:\n  " + "\n  ".join(bad)
                                     + "\nMove the file(s) away and run pick again (or pass --no-verify to skip the check).")
                mc.say(f"moe-cache: sha256 of {n + len(fetched)} file(s) matches the catalogue" if n + len(fetched) else "moe-cache: no sha256 in the catalogue for this model: not verified")
            if m_.get("link"):          # the Engram file is shard 6 as well: a hard link (same drive, no extra disk)
                shard, target = (os.path.join(d["folder"], x) for x in m_["link"])
                try:
                    if not os.path.exists(shard):
                        os.link(target, shard)
                    mc.say(f"moe-cache: linked {os.path.basename(shard)} -> {os.path.basename(target)}")
                except OSError as e:
                    raise SystemExit(f"the download is done, but the link failed ({e}); run: {d['steps'][1]}")
            r = recommend(dict(spec, local=find_local(model_folders(a.models_dir))), r["use"], a.model)
    elif not r["local"] and tty and r["download"]:
        mc.say("  (the hf command comes with: pip install -U huggingface_hub)")
    if r.get("nothing_fits"):          # no recommendation: nothing to use or save, and no default-yes question
        if a.apply:
            raise SystemExit("moe-cache: nothing fits this machine well, so nothing was saved; choose a model yourself: moe_cache.py pick --use " + r["use"] + " --model NAME --apply")
        return 0
    do = a.apply or (tty and not a.json and ask("use it (the launcher and the control page start this model by default)? [Y/n] ", "y") == "y")
    if do:
        apply(r)
        if r["local"]:
            mc.say(f"moe-cache: saved in {SETTINGS_FILE}. Start it: moe_cache.py server" + (" --agent" if r["use"] == "agents" else "")
                   + (f" (or: moe_cache.py on-demand --install-autostart), then: moe_cache.py connect opencode --write" if r["use"] == "agents" else ""))
        else:
            mc.say(f"moe-cache: choice saved in {SETTINGS_FILE}; after the download run `moe_cache.py pick --use {r['use']} --apply` again to point the launcher at the file")
    return 0


if __name__ == "__main__":
    sys.exit(pick(sys.argv[1:]))
