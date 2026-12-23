"""Draft-model and MTP-head helpers extracted from bin/moe_cache.py (CLEANUP-812 part 1): config.ini spec options, the Hugging Face draft-file pick,
the draft model and --spec-type the command asks for, MTP-in-args, whether the MTP head is loaded, and whether the draft shares the target's compute
buffers. Every launcher name is read through `moe_cache` (`_mc.NAME`), moved names included, so a test that monkeypatches moe_cache.X still reaches
this code; moe_cache re-exports these names lazily (PEP 562 __getattr__) and keeps thin wrappers for the moved functions it calls itself."""

import os, re, sys  # noqa: F401  (plain imports of moe_cache; the rest is read through _mc)

import moe_cache as _mc


def config_ini_spec_options(env):
    """What the config files give the speculative options, in the order the server applies them (system file, then user file; in each the `*` section, then `default`):
    {"spec-type": [every value, they add up], "model": last, "hf": last}. The server holds one value per option in a section (two keys of one option: the one that sorts last)."""
    types, last = [], {}
    for path in _mc.llama_config_ini_paths(env):
        try:
            ini = _mc.parse_llama_ini(open(path, encoding="utf-8", errors="replace").read())
        except OSError:
            continue
        for sec in ("*", "default"):
            kv = ini.get(sec) or {}
            for opt, keys in _mc._SPEC_OPT_KEYS.items():
                ks = sorted(k for k in kv if k in keys)
                v = kv[ks[-1]] if ks else ""
                if not v:
                    continue
                if opt == "spec-type":
                    types.append(v)
                else:
                    last[opt] = v
    return {"spec-type": types, **last}


def config_ini_spec_types(env):
    """Values of spec-type in the config files (the server appends them like CLI values, critic 86226883 M2)."""
    return _mc.config_ini_spec_options(env)["spec-type"]


def hf_pick_draft_file(files, tag, md, types):
    """(repo path, kind) of the file llama-server loads for a draft repo (`-hfd REPO[:TAG]`) out of `files` (the repo paths of its GGUFs, '/'-separated), or (None, None).
    A port of common/download.cpp (b12969) find_best_model / find_best_sibling / get_hf_plan and arg.cpp's sidecar handling, critic 1b730f7e M1:
      - `-md NAME` beside -hfd: the file with exactly that repo path (nothing else, no sidecars);
      - else the model: the TAG as a whole token (`(^|[-./])TAG[.-]`, any case), without a tag Q4_K_M, then Q8_0, then the first model file; imatrix files and files named
        mmproj- / mtp- / dflash- / eagle3- / dspark- are not models; of a split model only part 1;
      - then the draft sidecars the speculative types ask for (all four when no type is given): the server resolves the repo to the sidecar instead of the model, mtp before
        dspark before dflash before eagle3. kind is that sidecar's name, or "" for a model file. `types`: the --spec-type values (any source), [] when none."""
    import re as _re
    kws = ("mmproj", "mtp-", "dflash-", "eagle3-", "dspark-")
    def split_info(path):
        pre = path[:-5] if path.endswith(".gguf") else path
        idx = cnt = 1
        m = _re.match(r"^(.+)-([0-9]{5})-of-([0-9]{5})$", pre, _re.I)
        if m:
            idx, cnt, pre = int(m.group(2)), int(m.group(3)), m.group(1)
        t = _re.search(r"[-.]([A-Z0-9_]+)$", pre, _re.I)
        return (t.group(1).upper() if t else ""), idx, cnt
    def bits(path):
        t = split_info(path)[0]
        m = _re.search(r"[0-9]", t)
        if not m:
            return 0
        n = _re.match(r"[0-9]+", t[m.start():])
        return int(n.group(0))
    def is_model(path):
        base = path.rsplit("/", 1)[-1]
        return path.endswith(".gguf") and "imatrix" not in base and not any(k in base for k in kws)
    def first_part(path):
        _, i, c = split_info(path)
        return not (c > 1 and i != 1)
    files = sorted(set(files))
    primary = None
    if md:
        if md in files:
            return md, ""
        return None, None
    for t in ([tag] if tag else ["Q4_K_M", "Q8_0"]):
        pat = _re.compile("(^|[-./])" + _re.escape(t) + "[.-]", _re.I)
        primary = next((f for f in files if is_model(f) and pat.search(f) and first_part(f)), None)
        if primary:
            break
    if not primary and not tag:
        primary = next((f for f in files if is_model(f) and first_part(f)), None)
    def sibling(model, kw):
        tag_up = tag.upper()
        m = _re.search(r"[0-9]", tag_up)
        model_bits = (int(_re.match(r"[0-9]+", tag_up[m.start():]).group(0)) if m else 0) if tag_up else bits(model)
        mdirs = model.split("/")[:-1]
        best = None; best_depth = 0; best_diff = 0; best_exact = False
        for f in files:
            if kw not in f:
                continue
            sd = f.split("/")[:-1]
            if len(sd) > len(mdirs) or mdirs[:len(sd)] != sd:
                continue
            depth, diff = len(sd), abs(bits(f) - model_bits)
            exact = bool(tag_up) and ("-" + tag_up + ".") in f.upper()
            if best is None or depth > best_depth or (depth == best_depth and exact and not best_exact) or (depth == best_depth and exact == best_exact and diff < best_diff):
                best, best_depth, best_diff, best_exact = f, depth, diff, exact
        return best
    asked = {"mtp": "draft-mtp" in types, "dspark": "draft-dspark" in types, "dflash": any(t in types for t in ("draft-dflash", "draft-dflash2", "draft-lilicorr")),
             "eagle3": "draft-eagle3" in types}
    # LAUNCHER-1497 L2: with explicit types the server runs its sidecar tasks in the order mtp, dflash, eagle3, dspark and the first sets the draft path;
    # with none it infers one from the repo's files (mtp > dspark > dflash > eagle3)
    for kind, kw in ((("mtp", "mtp-"), ("dflash", "dflash-"), ("eagle3", "eagle3-"), ("dspark", "dspark-")) if types else
                     (("mtp", "mtp-"), ("dspark", "dspark-"), ("dflash", "dflash-"), ("eagle3", "eagle3-"))):
        if asked[kind] or not types:
            sib = sibling(primary or "", kw)
            if sib:
                return sib, kind
    return (primary, "") if primary else (None, None)


def hf_draft_cached(spec, env, md=None, types=()):
    """(absolute path, kind) of the cached GGUF llama-server loads for `-hfd user/model[:tag]` (the server's HF cache layout; the first run has none), by hf_pick_draft_file; (None, None)
    when the repo or that file is not in the cache."""
    repo, _, tag = spec.partition(":")
    base = _mc.hf_cache_base(env) if "/" in repo else None
    if not base:
        return None, None
    import glob
    root = os.path.join(base, "models--" + repo.replace("/", "--"), "snapshots")
    found = {}
    for f in sorted(glob.glob(os.path.join(_mc.hf_snapshot_dir(root), "**", "*.gguf"), recursive=True)):
        rel = os.path.relpath(f, root).replace("\\", "/").split("/", 1)[-1]      # the repo path: without the snapshot folder
        found.setdefault(rel, f)
    rel, kind = _mc.hf_pick_draft_file(list(found), tag, md, list(types))
    return (found[rel], kind) if rel else (None, None)


def draft_repo_missing_line(hfd, md):
    """The one line (per repo and file) that says a draft repo is not in the cache, so the memory plan counts neither its size nor its MTP head."""
    if (hfd, md) in _mc._MTP_NOTE_SHOWN:
        return
    _mc._MTP_NOTE_SHOWN.add((hfd, md))
    what = f"file {md} of draft repo {hfd} is not in the cache" if md else (f"draft repo {hfd} has no file for that tag in the cache (not downloaded yet)" if ":" in hfd else f"draft repo {hfd} is not downloaded yet")
    print(f"moe-cache: {what}, so the memory plan counts neither the draft model's size nor whether it carries an MTP head; add --spec-type draft-mtp if it does", file=sys.stderr)


_MTP_NOTE_SHOWN = set()


def resolve_draft_model(args, env):
    """(md, hfd): the draft model file and the draft HF repo llama-server ends up with: config.ini first, then the environment (LLAMA_ARG_SPEC_DRAFT_MODEL /
    _HF_REPO), then the command line; each later source replaces the earlier one (arg.cpp: config applied first, then env, then CLI). One resolver for the MTP decision
    (mtp_in_args) and for the draft model's own memory (user_draft_spec), critic c4ea6270 M2."""
    args = [str(x) for x in args]
    cfg = _mc.config_ini_spec_options(env)
    md = cfg.get("model") or None
    hfd = cfg.get("hf") or None
    if "LLAMA_ARG_SPEC_DRAFT_MODEL" in env:          # set but empty still replaces the config.ini value (arg.cpp: getenv non-null runs the handler)
        md = env["LLAMA_ARG_SPEC_DRAFT_MODEL"] or None
    if "LLAMA_ARG_SPEC_DRAFT_HF_REPO" in env:
        hfd = env["LLAMA_ARG_SPEC_DRAFT_HF_REPO"] or None
    for i, x in enumerate(args):
        if x in ("-md", "--model-draft", "--spec-draft-model") and i + 1 < len(args):
            md = args[i + 1]
        elif x.startswith(("-md=", "--model-draft=", "--spec-draft-model=")):
            md = x.split("=", 1)[1]
        elif x in ("-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf") and i + 1 < len(args):
            hfd = args[i + 1]
        elif x.startswith(("-hfd=", "-hfrd=", "--hf-repo-draft=", "--spec-draft-hf=")):
            hfd = x.split("=", 1)[1]
    return md, hfd


def spec_type_values(args, env):
    """Every --spec-type value the server will see: the command line (also --spec_type and '='), LLAMA_ARG_SPEC_TYPE and the config files; they add up."""
    args = [str(x) for x in args]
    vals = []
    for i, x in enumerate(args):
        if x in ("--spec-type", "--spec_type") and i + 1 < len(args):
            vals.append(args[i + 1])
        elif x.startswith(("--spec-type=", "--spec_type=")):
            vals.append(x.split("=", 1)[1])
    if env.get("LLAMA_ARG_SPEC_TYPE"):
        vals.append(env["LLAMA_ARG_SPEC_TYPE"])
    vals.extend(_mc.config_ini_spec_types(env))
    return [t.strip() for v in vals for t in v.split(",") if t.strip()]


def mtp_in_args(args, env=None):
    """True when the launch will load the MTP head, as the pinned llama-server decides it: `draft-mtp` is one of the comma-separated values of --spec-type (also `--spec-type=...`
    and the underscore spelling --spec_type), of LLAMA_ARG_SPEC_TYPE, or of spec-type in a config.ini preset: all go through the same append handler, so they add up
    (critic 6404c994, 0c0c8e32, 86226883). With no type at all the server infers MTP from the draft: a repo that ships an `mtp-` sidecar, or the draft model's GGUF
    (blk.N-1.nextn.eh_proj.weight): a local file given by -md / --model-draft / --spec-draft-model, or the file llama-server picks from the cached -hfd repo (hf_pick_draft_file),
    is read here. A -hfd draft not downloaded yet cannot be read: one line says so."""
    args = [str(x) for x in args]
    e = os.environ if env is None else env
    types = _mc.spec_type_values(args, e)
    md, hfd = _mc.resolve_draft_model(args, e)
    if types:
        if hfd and not _mc.hf_draft_cached(hfd, e, md, types)[0]:
            _mc.draft_repo_missing_line(hfd, md)           # critic 1b730f7e L1: a draft that cannot be sized is said, also when a type is given
        return "draft-mtp" in types
    path = kind = None
    if hfd:
        path, kind = _mc.hf_draft_cached(hfd, e, md, types)
        if not path:
            _mc.draft_repo_missing_line(hfd, md)
        elif kind == "mtp":
            return True                                # the repo ships an mtp- sidecar: the server infers draft-mtp
        elif kind:
            return False                               # another sidecar (dspark, dflash, eagle3)
    elif md and os.path.isfile(md):
        path = md
    if path:
        try:
            from gguf_plan import draft_gguf_is_mtp
            return bool(draft_gguf_is_mtp(path))
        except Exception:
            return False
    return False


def mtp_head_unchecked(args, env=None):
    """The -hfd repo (text) when no spec-type is given and that repo has no GGUF in the launcher's HF cache at all: whether its draft is an MTP head cannot be read (mtp_in_args says False then). None otherwise.
    A repo that IS cached but where hf_pick_draft_file picks no file (for example only a sidecar in a subfolder: find_best_sibling in common/download.cpp, b12969, skips a sibling whose directory is not
    on the model's path, and with no model the prefix is empty, so only a root-level sidecar is taken) is silent: the server would not load that file either. The served-OOM line then says the draft
    model ran out of memory, with no MTP claim."""
    try:
        args = [str(x) for x in args]
        e = os.environ if env is None else env
        types = _mc.spec_type_values(args, e)
        md, hfd = _mc.resolve_draft_model(args, e)
        if hfd and not types and not _mc.hf_repo_in_cache(hfd, e):
            return hfd
    except Exception:
        pass
    return None


def mtp_head_loaded_lazy(ls, machine):
    """The question of mtp_head_always_loaded as a function that asks once and only when the plan needs the answer (a model with an MTP head and MTP off): no extra
    `llama-server --help` for any other launch."""
    memo = {}

    def ask():
        if "v" not in memo:
            memo["v"] = _mc.mtp_head_always_loaded(ls, machine)
        return memo["v"]
    return ask


DRAFT_SHARE_MARK = b"sharing the compute buffers of the parent context"


_draft_share_memo = {}


def _share_env_off(env=None):
    """LAUNCHER-1635 (critic 94a80126 F1): llama.cpp reads LLAMA_SHARE_COMPUTE_BUFFERS with atoi(): a value that reads as 0 turns the sharing off."""
    v = (os.environ if env is None else env).get("LLAMA_SHARE_COMPUTE_BUFFERS")
    if v is None:
        return False
    m = re.match(r"\s*[+-]?\d+", v)
    return int(m.group(0)) == 0 if m else True          # atoi of a non-number is 0


def draft_compute_shared(ls, extra=(), n_devices=1, env=None):
    """LAUNCHER-1635: True when this llama.cpp build lets the MTP draft context use the target's compute buffers (newer llama.cpp, src/llama-context.cpp sched_shared_parent;
    found by the log line it prints, in the llama library next to llama-server or in the server program itself) and the command has no GPU expert cache (--moe-cache-mib:
    the cache's borrow turns the sharing off). The planner then counts the draft as KV + h_nextn, not as a context with its own compute buffer (laptop, Qwen4-35B-A3B
    UD-IQ3_XXS, 8k, b13565: 870 MiB planned against 84 MiB used). Unreadable files = False: the old, larger reserve (the safe side)."""
    # the cases where b13565 does not share (src/llama-context.cpp sched_shareable / sched_shared_parent; critic 94a80126 F1): the GPU expert cache's borrow,
    # LLAMA_SHARE_COMPUTE_BUFFERS=0, pipeline parallelism (more than one device; every multi-GPU plan counts, the safe side) and split-mode tensor
    args = [str(x) for x in (extra or ())]
    if any(x.startswith("--moe-cache-mib") for x in args) or _mc._share_env_off(env) or int(n_devices or 1) > 1:
        return False
    for i, x in enumerate(args):
        val = x.split("=", 1)[1] if "=" in x else (args[i + 1] if i + 1 < len(args) else "")
        if x.split("=", 1)[0] in ("-sm", "--split-mode") and val.strip().lower() == "tensor":
            return False
        if x.split("=", 1)[0] in ("-dev", "--device") and "," in val:
            return False
    try:
        d = os.path.dirname(os.path.abspath(ls))
        cands = [ls] + [os.path.join(dd, f) for dd in (d, os.path.join(os.path.dirname(d), "lib")) if os.path.isdir(dd) for f in sorted(os.listdir(dd))
                        if f.startswith(("libllama", "llama.dll")) and (".so" in f or f.endswith((".dll", ".dylib")))]
        key = tuple((c, os.path.getmtime(c)) for c in cands if os.path.isfile(c))
        if key in _mc._draft_share_memo:
            return _mc._draft_share_memo[key]
        hit = False
        for c, _t in key:
            with open(c, "rb") as f:
                tail = b""
                while not hit:
                    blk = f.read(1 << 22)
                    if not blk:
                        break
                    hit = _mc.DRAFT_SHARE_MARK in tail + blk
                    tail = blk[-len(_mc.DRAFT_SHARE_MARK):]
            if hit:
                break
        _mc._draft_share_memo[key] = hit
        return hit
    except Exception:
        return False


def mtp_head_always_loaded(ls, machine):
    """True when this llama-server does not know MTP drafting (`draft-mtp` not in its --help): older builds load the NextN layers with the model, so the plan must count them
    (the same guard mtp_layer_skipped uses for the dense fit). Unreadable help counts as 'loaded' too: the safe side."""
    try:
        h = _mc.ls_help(ls, machine.run)
        return True if isinstance(h, _mc.FailedHelp) else "draft-mtp" not in h
    except Exception:
        return True


def mtp_layer_skipped(ls, extra, machine):
    """True when llama-server will NOT load the model's MTP layer: MTP drafting is off (no --spec-type draft-mtp in the command) and this llama-server knows MTP drafting at all
    (draft-mtp in its --help: builds with it load the NextN layers only when MTP is on, `load_mtp`; older builds load them with the model, so nothing is skipped there). Checked
    by loading Qwen3.8-27B with and without MTP on the pinned build (model buffer size) (one model, one build: not measured on the PC fit boundary)."""
    try:
        h = _mc.ls_help(ls, machine.run)
        return not isinstance(h, _mc.FailedHelp) and not _mc.mtp_in_args(extra) and "draft-mtp" in h
    except Exception:
        return False
