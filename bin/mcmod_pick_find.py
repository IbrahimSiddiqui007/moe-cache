# mcmod_pick_find: part of bin/moe_cache_pick.py (machine specs, model folders, local and Ollama models, downloads and checks; CLEANUP-1709 P1), run into its globals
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
    mc.say_once("fixed_drives", "njae: Windows could not list the fixed drives: only C: and D: are searched for models (--model-dir or a full path reaches other drives)")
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
        from gguf_plan import read_meta, shards_found as shards      # a listing: a model with a part missing is still listed (LAUNCHER-1984)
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
        from gguf_plan import read_meta, shards_found as shards      # a listing: a model with a part missing is still listed (LAUNCHER-1984)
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
                from gguf_plan import read_meta, shards_found as shards      # a listing: a model with a part missing is still listed (LAUNCHER-1984)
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
                        e["note"] = f"named like {MODELS[sib]['name']} but {st_why}; `njae launch` continues the download when the files are at their catalogue path in a model folder"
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
                    e["verdict"] = ("dense: no experts for njae to manage; the launcher runs plain llama-server and llama.cpp's --fit places the layers"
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
    return ["other model files here (not in the catalogue; njae server MODEL.gguf runs any of them):"] + [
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
    """True when njae downloads model k itself (resumable, sha256-checked, no `hf` needed): every catalogue file has bytes and sha256."""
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
                say(f"njae: verifying {name}: {pct} %")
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
