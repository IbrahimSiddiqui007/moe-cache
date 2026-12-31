# mcmod_ingest_make: part of bin/moe_cache_ingest.py (the ingest run, its cache look-up and the command line; CLEANUP-1709 P2), run into its globals
def _ingest(folder, quant=None, cache_dir=None, force=False, verify=False, dry_run=False, python=None, lookup_only=False, imatrix=None, any_made=False, remade=False):
    """Returns the path of the quantized GGUF for the safetensors folder (converting on the first run; lookup_only: never hash, never convert, refuse when it is not
    cached yet; dry_run: print what would happen, read and write nothing big, and return the path only when it is already cached, else None; any_made: when no quant and no
    --imatrix was asked for, a file already made for this folder with another quant is used instead of making the default one). Raises Refuse."""
    folder = os.path.abspath(folder)
    files = check_folder(folder)
    cfg = read_config(folder)
    archs = cfg.get("architectures") or []
    arch = archs[0] if archs else None
    if not arch:
        raise Refuse(f"{folder}/config.json has no \"architectures\" entry, so the architecture cannot be detected")
    method = quantization_method(cfg)
    native = method == "mxfp4"
    params, nbytes = count_params(folder, files, method, quantization_bits(cfg))
    imx = find_imatrix(folder)
    mode = imatrix or os.environ.get("MOE_CACHE_INGEST_IMATRIX")
    if mode not in (None, "", "build"):
        raise Refuse("--imatrix takes only `build` (build an importance matrix with llama-imatrix); a matrix the folder ships (imatrix.dat) is used by itself")
    build = mode == "build" and not imx
    explicit = quant or os.environ.get("MOE_CACHE_INGEST_QUANT")
    reuse_any = lookup_only or (any_made and not explicit and not mode)       # nothing asked for: a file made earlier with another quant or a built matrix is the one to use
    if native:
        q, why = "MXFP4", "the source is already MXFP4: kept as its native MXFP4 file (no requantization)"
        if explicit:
            say(f"njae ingest: --quant {explicit} ignored: an MXFP4 source is kept as its native MXFP4 file")
        if build:
            say("njae ingest: --imatrix build ignored: an MXFP4 source is kept as its native file and is not requantized")
            build = False
    else:
        q, why = pick_quant(params, quant, os.environ.get("MOE_CACHE_INGEST_QUANT"), cfg, None if explicit else gpu_bytes(), imx, build)
        if build and q not in IMATRIX_TYPES and q not in MATRIX_OPTIONAL:
            say(f"njae ingest: --imatrix build ignored: {q} needs no importance matrix")
            build = False
        if q in IMATRIX_TYPES and not imx and not build:
            raise Refuse(f"{q} is a type llama.cpp makes only with an importance matrix, and {folder} ships none (imatrix.dat or *.imatrix); choose another quant "
                         "(--quant Q3_K_S, Q3_K_M, IQ4_XS, ...), put the matrix in the folder, or let this tool build one (--imatrix build)")
    mat = q in IMATRIX_TYPES      # a type llama.cpp makes only with a matrix: its NextN layers are kept at a no-matrix type and every layer must have matrix data
    if q not in BPW and q not in {"F16", "BF16", "Q8_0", "MXFP4"}:
        say(f"njae ingest: note: quant {q} is not in the size table; the disk estimate uses 8.5 bits per weight")
    cache = os.path.abspath(cache_dir or default_cache_dir())
    models = os.path.join(cache, "models")
    if remade:
        why = f"the quant the stale file was made with ({q}, from its record)" + (q2_warning(imx, build) if q == "Q2_K" else "")
    else:
        say(f"njae ingest: {os.path.basename(folder)}: architecture {arch}, {params / 1e9:.2f}B parameters" + (" (estimated from packed weights)" if method in PACKED_METHODS else "")
            + f", {nbytes / GIB:.1f} GiB of safetensors")
    say(f"njae ingest: quant {q}: {why}")
    if mat:
        say(f"njae ingest: if the model has NextN/MTP layers they are kept at {NEXTN_TYPE} (a type that needs no importance matrix; a little larger than the rest, and counted in the disk check once the converted file shows how many)")
    stem = f"{model_stem(cfg, folder)}-{q}"
    conv = find_tool("MOE_CACHE_CONVERT", "convert_hf_to_gguf.py")
    qz = None if native else find_tool("MOE_CACHE_QUANTIZE", "llama-quantize" + (".exe" if os.name == "nt" else ""), "llama-quantize")
    tools = {}
    if conv:
        tools["converter_sha256"] = converter_sha256(conv)
    if qz:
        tools["quantize_sha256"] = sha256_file(qz)
    im_tool = None
    if build:          # LAUNCHER-1989: found and hashed BEFORE the cache is asked, so a cached file made by another llama-imatrix is not reused for this one (the hash is of one binary: cheap)
        exe = "llama-imatrix" + (".exe" if os.name == "nt" else "")
        sib = os.path.join(os.path.dirname(qz), exe) if qz and not os.environ.get("MOE_CACHE_IMATRIX") else None      # the same build as the quantize tool
        im_tool = sib if sib and os.path.isfile(sib) else find_tool("MOE_CACHE_IMATRIX", exe, "llama-imatrix")
        if im_tool:
            tools["imatrix_tool_sha256"] = sha256_file(im_tool)
    if imx:
        tools["imatrix_sha256"] = None            # filled below once the matrix is hashed with the other inputs
    calib = None
    if build:
        calib = os.environ.get("MOE_CACHE_INGEST_CALIBRATION")
        if calib and not os.path.isfile(calib):
            raise Refuse(f"NJAE_INGEST_CALIBRATION={calib} is not a file")
        text = _read_text(calib) if calib else calibration_text()
        if len(text) < CALIB_MIN_CHARS:
            raise Refuse(f"the calibration text{' ' + calib if calib else ''} is only {len(text)} characters (about {len(text) // 4} tokens); llama-imatrix needs at least "
                         f"{IMATRIX_MIN_TOKENS} tokens (two chunks of {IMATRIX_CTX}) and refuses less, so it would fail after the whole conversion. Use a longer text")
        tools["calibration_sha256"] = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
    said = set()

    def reuse(key, want):
        """The made file for these inputs (the default one, or with reuse_any the newest made one), or None. Says which one is used and why."""
        out_fn, meta_fn = find_cached(os.path.join(models, key), stem, reuse_any)
        meta, reason = check_cached(out_fn, meta_fn, verify, want)
        if not meta and reason == "none yet" and not explicit and imx and q in IMATRIX_TYPES:          # a default 3-bit pick whose matrix has gaps was made as the fallback quant: that file is the answer
            fb = os.path.join(models, key, f"{model_stem(cfg, folder)}-{FALLBACK_QUANT}")
            try:
                fell = _jload(fb + ".ingest.json").get("fallback_from") == q
            except (OSError, ValueError):
                fell = False
            if fell:
                m2, r2 = check_cached(fb + ".gguf", fb + ".ingest.json", verify, want)
                if m2:
                    say(f"njae ingest: the folder's importance matrix has gaps, so the file made earlier is {FALLBACK_QUANT}, not {q}: used")
                    out_fn, meta, reason = fb + ".gguf", m2, None
                else:
                    reason = r2
        if meta:
            say(f"njae ingest: reusing the cached GGUF (inputs {key[:12]}, output sha256 {meta['sha256'][:12]}): {out_fn}")
            if meta.get("quant") == "IQ3_S" and not meta.get("imatrix_passed"):
                say("njae ingest: note: this file is IQ3_S made without an importance matrix, which gave unusable output in our test on a small model "
                    "(a big MoE is not measured); --ingest-quant Q3_K_S (--quant on ingest) makes a file of the same size that did not")
            if os.path.basename(out_fn) != stem + ".gguf" and meta.get("fallback_from") != q:
                say(f"njae ingest: this is the file made earlier for this folder ({meta.get('quant')}"
                    + (", importance matrix built here" if str(meta.get('imatrix') or '').startswith("built") else "")
                    + f"), used because no quant was asked for; pass --ingest-quant TYPE (or --quant on ingest) to make another")
            return out_fn
        if reason != "none yet":
            STALE[0] = reason
            if reuse_any and not lookup_only and os.path.basename(out_fn) != stem + ".gguf":           # a file made earlier with another quant: that quant is made again, not the default pick
                try:
                    rec = _jload(meta_fn)
                except (OSError, ValueError):
                    rec = {}
                if rec.get("quant"):
                    raise _Remake(os.path.basename(out_fn), rec["quant"], str(rec.get("imatrix") or "").startswith("built"), reason)
            if reason not in said and not remade and not lookup_only:          # remade: the stale-file line already said why; check / doctor never convert
                said.add(reason)
                say(f"njae ingest: the cached GGUF is not used: {reason}; converting again")
        return None

    def early_want():
        """LAUNCHER-1989: the tools that ARE found are compared with the cached file's record, each on its own (a missing quantize tool no longer switches the converter's and the
        matrix tool's comparison off); a tool that is not found is said, never skipped in silence (a moved llama.cpp must not lose a made GGUF)."""
        return {k: v for k, v in tools.items() if v is not None}

    def early_said(got):
        missing = [w for w, ok in (("the converter", bool(conv)), ("llama-quantize", bool(native or qz)), ("llama-imatrix", bool(im_tool) or not build)) if not ok]
        if missing:
            say(f"njae ingest: {', '.join(missing)} not found, so the tool(s) that made the cached file could not be compared with the installed ones; reusing {got}")
        if build and im_tool:
            say(f"njae ingest: the matrix tool compared with the cached file's record: {im_tool} (sha256 {tools['imatrix_tool_sha256'][:12]}); only this binary is hashed, not a wrapper script or the "
                "shared libraries it loads")

    # the cache first: nothing is hashed or checked for tools when the hashes are remembered and the GGUF is there (a moved llama.cpp must not lose a made GGUF)
    known = None if force else hash_inputs(folder, models, memo_only=True)
    if known:
        got = reuse(known[1], early_want())
        if got:
            early_said(got)
            return got
    if lookup_only and STALE[0]:
        raise Refuse(f"{folder} is made but stale ({STALE[0]}): a `server` start (or `njae ingest {folder}`) makes it again; check and doctor never convert")
    if lookup_only:
        raise Refuse(f"{folder} is not ingested yet (a first run hashes {nbytes / GIB:.0f} GiB of inputs, converts and quantizes, which takes long): run `njae ingest {folder}` first")
    if not known and not force and not dry_run and glob.glob(os.path.join(glob.escape(models), "*", glob.escape(model_stem(cfg, folder)) + "-*.ingest.json")):
        say("njae ingest: a file made from a folder with this name exists in the cache; hashing the inputs to look for it before anything else is checked")
        hashes, key = hash_inputs(folder, models)
        got = reuse(key, early_want())
        if got:
            early_said(got)
            return got
    if not conv:
        raise Refuse("no converter found. It is llama.cpp's convert_hf_to_gguf.py: set NJAE_CONVERT=/path/convert_hf_to_gguf.py, or keep a llama.cpp "
                     "checkout in ~/llama.cpp (it needs python3 with numpy, torch, transformers and gguf; the checkout's requirements.txt lists them)")
    kn = converter_architectures(conv)
    if not kn:
        raise Refuse(f"could not read the list of architectures from the converter {conv} (no @ModelBase.register lines in it or in its conversion/ folder); "
                     "it may be a different llama.cpp version than this tool expects, so the model was not judged")
    if arch not in kn:
        raise Refuse(f"the architecture {arch} (from config.json) is not supported by the converter {conv} yet, so this model cannot be converted. "
                     "Update llama.cpp (a newer convert_hf_to_gguf.py may know it) and run again; until llama.cpp supports it there is no way to load this model")
    if method and not native:
        km = converter_quant_methods(conv) - {"mxfp4"}
        if method not in km:
            raise Refuse(f"the weights are already quantized by the source ({method}), and the converter {conv} does not unpack that "
                         + (f"(it unpacks: {', '.join(sorted(km))}). " if km else "(it unpacks no quantized source). ")
                         + "Use the unquantized weights (bf16, f16, f32) or a source in a form it unpacks, or a GGUF of this model")
    if not native and not qz:
        raise Refuse("llama-quantize not found: set NJAE_QUANTIZE=/path/llama-quantize, or put it next to llama-server or on the PATH")
    if build:
        if not im_tool:
            raise Refuse("--imatrix build needs llama-imatrix: set NJAE_IMATRIX=/path/llama-imatrix, or put it next to llama-quantize or on the PATH")
        eta = max(1, round(5 + params / 1e9 * 0.5))
        say(f"njae ingest: --imatrix build: llama-imatrix will run on a calibration text ({'your file ' + calib if calib else 'the bundled one: about 30,000 tokens of our own prose, code, tables and a few languages, of which at most 20,480 are used'}; "
            f"{IMATRIX_CHUNKS} chunks of {IMATRIX_CTX} tokens at most) over the bf16 GGUF before the quantize step. This is LONG: a guess of about {eta} min extra for {params / 1e9:.0f}B parameters on a CPU, "
            f"much longer when the bf16 file does not fit in RAM. A matrix from so little text is a small calibration set, not a full one, and its quality against {'a plain Q2_K' if q in MATRIX_OPTIONAL else 'Q3_K_S'} has not been judged")
    py = python or os.environ.get("MOE_CACHE_INGEST_PYTHON") or sys.executable
    if os.sep in py or (os.altsep and os.altsep in py):
        py = os.path.abspath(py)          # a relative interpreter path is resolved against the caller's folder once, before the child starts in another (critic N2)
    else:
        py = shutil.which(py) or py
    need, inter, final = disk_need(params, q, nbytes if native else None)
    free = free_bytes(models)
    say(f"njae ingest: disk: needs about {need / GIB:.1f} GiB ({inter / GIB:.1f} temporary bf16 + {final / GIB:.1f} {q} + margin), {free / GIB:.1f} GiB free where {models} is")
    if free < need:
        raise Refuse(f"not enough disk: {need / GIB:.1f} GiB needed (a temporary {inter / GIB:.1f} GiB bf16 GGUF, deleted after the quant, + the {final / GIB:.1f} GiB {q} file + "
                     f"{DISK_MARGIN_GIB:.0f} GiB margin) and {free / GIB:.1f} GiB free on the disk of {models}. Free the space or set --cache-dir / XDG_CACHE_HOME to a bigger disk")
    if dry_run:
        say(f"njae ingest: --dry-run: would check that {py} can run the converter, hash {nbytes / GIB:.0f} GiB of inputs (unless remembered), convert with {conv}"
            + (f", quantize with {qz}" + (f" (--imatrix {os.path.basename(imx)})" if imx and q not in NO_MATRIX_TYPES else "") if qz else "")
            + (f", build an importance matrix with {im_tool}" if build else "")
            + f", and write <cache>/models/<sha256 of the inputs>/{stem}.gguf under {cache}; nothing was read or written")
        return None
    check_python(py, conv)
    hashes, key = hash_inputs(folder, models)
    dest = os.path.join(models, key)
    out_fn, meta_fn = os.path.join(dest, stem + ".gguf"), os.path.join(dest, stem + ".ingest.json")
    if imx:
        tools["imatrix_sha256"] = hashes.get(os.path.basename(imx))
        if not tools["imatrix_sha256"]:
            raise Refuse(f"the importance matrix {os.path.basename(imx)} is not among the hashed inputs, so a cached file could not be told from one made with an older matrix; not continuing")
    tools = {k: v for k, v in tools.items() if v is not None}
    if not force:
        got = reuse(key, tools)
        if got:
            return got
    env = converter_env(conv)
    os.makedirs(dest, exist_ok=True)
    lk = lock(os.path.join(dest, ".lock"))
    tmpd = os.path.abspath(os.path.join(dest, f".tmp-{os.getpid()}"))
    try:
        if not force:                            # a run that held the lock before us may have made the file while we waited: check again, with the lock
            got = reuse(key, tools)
            if got:
                return got
        sweep_tmp(dest, os.getpid())
        os.makedirs(tmpd)
        bf = os.path.join(tmpd, "bf16.gguf")
        t0 = time.time()
        run([py, conv, os.path.abspath(folder), "--outfile", bf, "--outtype", "bf16"], env, cwd=_tool_dir(conv))
        if not os.path.isfile(bf):
            raise Refuse("the converter finished without writing its file")
        use_imx = imx
        nx = nextn_layers(bf) if (not native and mat) else []
        if nx:
            per_layer = os.path.getsize(bf) / (nx[-1] + 1)                       # the bf16 file split evenly over its blocks: rough
            extra = len(nx) * per_layer * max(0.0, NEXTN_BPW - BPW.get(q, 8.5)) / 16
            free_now = free_bytes(models)
            say(f"njae ingest: the model has {len(nx)} NextN/MTP layer(s) (blocks {nx[0]}-{nx[-1]}): llama-imatrix collects data for one such layer at most, so they are kept at {NEXTN_TYPE}, "
                f"a type that needs no importance matrix (MTP stays usable); about {extra / GIB:.1f} GiB more than {q} would give (a rough estimate); {free_now / GIB:.1f} GiB free")
            if free_now < (final + extra) * 1.02 + DISK_MARGIN_GIB * GIB:
                raise Refuse(f"not enough disk for the quantized file with its NextN layers: about {(final + extra) / GIB:.1f} GiB + {DISK_MARGIN_GIB:.0f} GiB margin needed, {free_now / GIB:.1f} GiB free on the disk of {models}")
        pass_imx, fb_from = None, None
        if native:
            qtmp = bf
        else:
            if build:
                cal = calib
                if not cal:
                    cal = os.path.join(tmpd, "calibration.txt")
                    _write_text(cal, calibration_text())
                use_imx = os.path.join(tmpd, "imatrix.gguf")
                say(f"njae ingest: building the importance matrix now with {im_tool} (long; see the time guess above)")
                run([os.path.abspath(im_tool), "-m", bf, "-f", os.path.abspath(cal), "-o", use_imx, "-c", str(IMATRIX_CTX), "--chunks", str(IMATRIX_CHUNKS)], env, cwd=_tool_dir(im_tool))
                if not os.path.isfile(use_imx) or os.path.getsize(use_imx) == 0:
                    raise Refuse("llama-imatrix finished without writing the importance matrix")
            keep = []
            if use_imx and mat:
                try:
                    check_matrix_covers(bf, use_imx, nx)
                except Refuse as e:
                    if explicit or build:                  # asked for this type, or the matrix was built here: stop
                        raise
                    fb_from = q
                    q, mat, use_imx, nx = FALLBACK_QUANT, False, None, []       # the default pick, and a folder matrix with gaps: a type that needs none beats a stop
                    why = (f"model size rule: the folder's importance matrix {os.path.basename(imx)} has gaps, so Q3_K_S (a K-quant, needs no matrix) is made instead of IQ3_XXS "
                           "(--quant IQ3_XXS stops instead; put a complete matrix in the folder or use --imatrix build for IQ3_XXS)")
                    say(str(e).split(". The model was not made")[0] + ".")
                    say(f"njae ingest: quant {q}: {why}")
                    stem = f"{model_stem(cfg, folder)}-{q}"
                    out_fn, meta_fn = os.path.join(dest, stem + ".gguf"), os.path.join(dest, stem + ".ingest.json")
                    final = disk_need(params, q)[2]
                    free_now = free_bytes(models)
                    if free_now < final * 1.02 + DISK_MARGIN_GIB * GIB:
                        raise Refuse(f"not enough disk for the {q} file: about {final / GIB:.1f} GiB + {DISK_MARGIN_GIB:.0f} GiB margin needed, {free_now / GIB:.1f} GiB free on the disk of {models}")
                else:
                    keep = [a for n in nx for a in ("--tensor-type", f"blk\\.{n}\\.={NEXTN_TYPE}")]
            qtmp = os.path.join(tmpd, stem + ".gguf")
            pass_imx = use_imx if (use_imx and q not in NO_MATRIX_TYPES) else None
            try:
                run([os.path.abspath(qz)] + (["--imatrix", os.path.abspath(pass_imx)] if pass_imx else []) + keep + [bf, qtmp, q], env, tail=True, cwd=_tool_dir(qz))
            except Refuse as e:
                which_imx = "the importance matrix built here" if build else "the folder's importance matrix"
                if pass_imx and mat and not explicit and matrix_failure(e):      # a default 3-bit pick: the matrix does not fit this model; say how to avoid it
                    raise Refuse(str(e)[len("njae ingest: "):] + f". llama-quantize stopped on {which_imx}, which does not fit this model; {FALLBACK_QUANT} needs no matrix: pass --quant {FALLBACK_QUANT} (--ingest-quant on server, learn and pack)")
                if not pass_imx or mat or not matrix_failure(e):      # a type that needs the matrix cannot be made without it; any other failure (disk, memory) is not the matrix
                    raise
                say(f"njae ingest: llama-quantize stopped with the importance matrix and named it; {q} does not need one, so it is made again once without it, which takes about as long again (the matrix may be wrong for this model: wrong size, NaN or unreadable)")
                pass_imx = None
                if q in MATRIX_OPTIONAL:                     # the start line said the matrix was used: say what is true now
                    why = why.replace(q2_warning(imx, build), q2_warning(None, False))
                    if q2_warning(None, False) not in why:
                        why += q2_warning(None, False)
                    say(f"njae ingest: quant {q}, now without the importance matrix: {why}")
                if os.path.exists(qtmp):
                    os.unlink(qtmp)
                run([os.path.abspath(qz)] + keep + [bf, qtmp, q], env, cwd=_tool_dir(qz))
            os.unlink(bf)                        # one copy of the weights: the temporary bf16 goes before the result is hashed and moved
        if not os.path.isfile(qtmp) or os.path.getsize(qtmp) == 0:
            raise Refuse(("llama-quantize" if not native else "the converter") + " finished without writing its file")
        say("njae ingest: hashing the quantized GGUF")
        osha = sha256_file(qtmp)
        os.replace(qtmp, out_fn)
        st = os.stat(out_fn)
        meta = dict({"inputs": hashes, "key": key, "architecture": arch, "params": params, "quant": q, "quant_source": why, "sha256": osha, "size": st.st_size,
                     "mtime_ns": st.st_mtime_ns, "converter": conv, "quantize": qz, "python": py, "imatrix": (None if native or not pass_imx else ("built here (small calibration set)" if build else os.path.basename(imx))), "imatrix_passed": bool(not native and pass_imx), **({"fallback_from": fb_from} if fb_from else {}),
                     "seconds": round(time.time() - t0, 1)}, **tools)
        _jdump(meta, meta_fn + ".tmp", indent=1)
        os.replace(meta_fn + ".tmp", meta_fn)
        say(f"njae ingest: done in {time.time() - t0:.0f} s: {out_fn} ({st.st_size / GIB:.2f} GiB, sha256 {osha[:12]})")
        return out_fn
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
        unlock(lk)


def ingest(folder, quant=None, cache_dir=None, force=False, verify=False, dry_run=False, python=None, lookup_only=False, imatrix=None, any_made=False):
    """See _ingest. When the file a start found (any_made) is stale (a llama.cpp update), it is made again with the quant and matrix choice it was made with, once, and the reason is said once."""
    STALE[0] = None
    try:
        return _ingest(folder, quant, cache_dir, force, verify, dry_run, python, lookup_only, imatrix, any_made)
    except _Remake as r:
        say(f"njae ingest: the made file {r.name} is stale ({r.reason}); making it again with the quant it had ({r.quant}"
            + (", importance matrix built here" if r.built else "") + "); pass --ingest-quant TYPE to make another instead")
        return _ingest(folder, r.quant, cache_dir, force, verify, dry_run, python, lookup_only, "build" if r.built else imatrix, False, True)


def parse_args(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="njae ingest", description="Convert and quantize a Hugging Face safetensors folder into the cache (or reuse the cached GGUF).")
    ap.add_argument("folder", help="the folder with config.json and *.safetensors")
    ap.add_argument("--quant", help="the llama-quantize type (default: by model size)")
    ap.add_argument("--python", help="the python that runs the converter (needs numpy, torch, transformers, gguf); default NJAE_INGEST_PYTHON, else this one")
    ap.add_argument("--imatrix", help="`build`: for a 3-bit pick that needs an importance matrix (IQ3_XXS), or a 2-bit Q2_K pick (which then uses it), and a folder that ships none, build one with llama-imatrix on a small calibration text first (long)")
    ap.add_argument("--cache-dir", help="the njae folder (default: the launcher's)")
    ap.add_argument("--force", action="store_true", help="convert again even when a cached GGUF exists")
    ap.add_argument("--verify", action="store_true", help="rehash a cached GGUF before reusing it (without it: size, time and the tools that made it are checked)")
    ap.add_argument("--dry-run", action="store_true", help="detect, pick and check the disk; hash and convert nothing")
    ap.add_argument("--print-path", action="store_true", help="progress goes to stderr; stdout carries only the GGUF path")
    return ap.parse_args(argv)


def main(argv):
    a = parse_args(argv)
    QUIET[0] = a.print_path
    p = ingest(a.folder, a.quant, a.cache_dir, a.force, a.verify, a.dry_run, a.python, imatrix=a.imatrix)
    if p:
        print(p)
    return 0


def rewrite_argv(argv, convert=True):
    """The launcher's one entry hook: an argument that is a safetensors folder is replaced by its ingested GGUF; everything else is left alone. --ingest-quant TYPE and
    --ingest-python PATH are read here (the launcher does not know them). convert=False (check, doctor): only a folder that is already ingested is accepted. With
    --dry-run or --plan-json nothing is converted: the ingest plan is printed (a refusal a real run would hit is printed as a line, rc 0, with --dry-run), and a folder that is not cached yet ends there (the launcher's plan needs the file). -h / --help leave everything alone."""
    out, quant, py, imx_mode, i = [], None, None, None, 0
    argv = list(argv)
    while i < len(argv):
        x = argv[i]
        if x in ("--ingest-quant", "--ingest-python", "--ingest-imatrix") and i + 1 < len(argv):
            v, i = argv[i + 1], i + 2
        elif x.startswith(("--ingest-quant=", "--ingest-python=", "--ingest-imatrix=")):
            x, v = x.split("=", 1)
            i += 1
        else:
            v = None
        if v is not None:
            if x == "--ingest-quant":
                quant = v
            elif x == "--ingest-python":
                py = v
            else:
                imx_mode = v
            continue
        out.append(x)
        i += 1
    if any(x in ("-h", "--help") for x in out):
        return out                                 # the launcher prints its help: no folder is looked at, nothing is refused
    if "--plan-json" in out:
        QUIET[0] = True                            # stdout is the launcher's JSON: the ingest lines go to stderr
    show_only = any(x in ("--dry-run", "--plan-json") for x in out)
    for j, x in enumerate(out):
        if not x.startswith("-") and is_safetensors_dir(x):
            try:
                r = ingest(x, quant=quant, lookup_only=not convert, dry_run=show_only and convert, python=py, imatrix=imx_mode, any_made=True)
            except Refuse as e:
                if "--dry-run" not in out:
                    raise
                say(f"njae ingest: --dry-run: a real run would stop here: {e.code}")          # a plan shows what would refuse, it does not fail
                raise SystemExit(0)
            if r is None:
                say("njae ingest: the made file is stale (" + STALE[0] + "); a real start makes it again, so there is no launcher plan to show: run `njae ingest " + x + "` first"
                    if STALE[0] else "njae ingest: this folder is not ingested yet, so there is no launcher plan to show: run `njae ingest " + x + "` first")
                raise SystemExit(0)
            out[j] = r
    return out
