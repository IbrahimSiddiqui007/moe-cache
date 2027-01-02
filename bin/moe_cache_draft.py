"""Draft-model and MTP-head helpers extracted from bin/moe_cache.py (CLEANUP-812 parts 1-2): config.ini spec options, the Hugging Face draft-file pick,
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
    print(f"njae: {what}, so the memory plan counts neither the draft model's size nor whether it carries an MTP head; add --spec-type draft-mtp if it does", file=sys.stderr)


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


# ---- MTP decisions (CLEANUP-812 part 2) ----

def draft_ub_of(args, ls=None):
    """LAUNCHER-813: the draft micro-batch given with --spec-draft-n-ubatch (`N` or `=N`), else None (the server then drafts at the target's -ub)."""
    v = _mc.arg_after(args, "--spec-draft-n-ubatch")
    for x in args:
        if x.startswith("--spec-draft-n-ubatch="):
            v = x.split("=", 1)[1]
    try:
        if v is not None:
            return int(v) if int(v) > 0 else None
    except ValueError:
        return None
    if ls is None or not _mc.server_has_draft_ub(ls):
        return None                     # P1: a server without the flag ignores the environment value and drafts at the target's -ub; no server given: the command line only
    try:
        return _mc.draft_ub_env(ls)           # N2: your environment value counts when the flag is not on the command (your own --spec-type, or the launcher added none) on a server that has the flag
    except SystemExit:
        return None


def draft_memory_line(tuned):
    """LAUNCHER-813 / R22: say at start how much GPU memory the plan keeps for drafting (MTP's draft context, a draft model you gave) and where the figure comes from."""
    for r in (tuned or {}).get("inputs") or []:
        if r.get("setting") in ("mtp_draft_mib", "draft_model_mib"):
            _mc.say(f"njae: draft memory planned: {r['value']} MiB ({r['source']}): {r['why']}")


def user_draft_spec(a, extra, model, ls=None):
    """LAUNCHER-813: the draft model you gave with -md / --model-draft / --spec-draft-model (gguf_plan.user_draft_mib's spec), or None. The separate MTP head file the
    launcher itself adds with --mtp is not yours: its bytes are counted with the projector (mtp_sidecar_planned)."""
    md, hfd = _mc.resolve_draft_model(extra, os.environ)          # config.ini, environment and command line, as llama-server resolves them
    if hfd:
        md, _ = _mc.hf_draft_cached(hfd, os.environ, md, _mc.spec_type_values(extra, os.environ))     # the file llama-server picks from the cached repo
        if not md:
            _mc.draft_repo_missing_line(hfd, _mc.resolve_draft_model(extra, os.environ)[0])      # not downloaded: cannot be sized, and it is said
    if not md:
        return None
    try:
        side = _mc.mtp_sidecar(model) if getattr(a, "mtp", None) else None
        if side and os.path.abspath(side[0]) == os.path.abspath(md):
            return None
    except Exception:
        pass
    ngl = _mc.arg_after(extra, "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", "--spec-draft-ngl")
    devd = _mc.arg_after(extra, "-devd", "--device-draft", "--spec-draft-device")
    n = 0 if devd == "none" else (-1 if ngl in (None, "auto") else -2 if ngl == "all" else int(ngl) if str(ngl).lstrip("-").isdigit() else -1)
    k, v = (t or "f16" for t in _mc.kv_given(extra, draft=True))          # flags, else LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K / _V (DeepSeek e4692071 note 8)
    return {"path": md, "ngl": n, "kv": (k, v) if (k, v) != ("f16", "f16") else False, "ub": _mc.draft_ub_of(extra, ls), "weights_only": _mc.mtp_in_args(extra)}


# LAUNCHER-1641 (owner 12-22: MTP on wherever it is faster, dense included, never a loss): the MTP default per machine. The forecast weighs the whole conversation on fixed
# work (rule 7: the standard 6-turn test, prompt tokens about 0.9 x the context, 1600 generated tokens) with MTP on against off, on THIS machine's plan: the GPU expert layers
# (MoE) or the GiB of weights (dense) the draft pushes off the GPU, read from the planner for both plans. MTP stays on when the forecast is not longer (ratio >= 1).
# Constants (each a measurement, none from this machine; the start line says so):
MTP_FC_K_MOE = 1.43         # decode with MTP / without at the SAME placement, MoE: PC RX 9070 XT, Qwen3.6-35B-A3B Q4_K_M 64k, --n-cpu-moe 21 both arms, n=2 each (PC records 12-14):


                            # 76.4 vs 53.6 tok/s; PC Qwen4-35B-A3B UD-Q4_K_M 64k 52.7 vs 36.8 with 2 more CPU layers (PC pair 12-04, n=2). The outside tester's RTX 3070 Laptop
                            # (Vulkan, 8k, 128-token answers, n=1 warm per arm) gave less: Qwen4 1.13 and Qwen3.6 1.25 with 2 more CPU layers each (outside tester's records 12-21)
MTP_FC_K_DENSE_GPU = 0.96   # dense, all on the GPU: PC Qwen3.8-27B 64k 26.8 vs 27.8 tok/s (LAUNCHER-1133, 11-12, one run each, b12207, before the Vulkan flash-attention verify fold)


MTP_FC_K_DENSE_RAM = 1.50   # dense, layers partly in system RAM: outside tester RTX 3070 Laptop 8 GB, Qwen3.8-27B UD-Q4_K_M 8k, prose 3.08 vs 2.05, code 3.79 vs 2.07 (n=2 each, outside tester's records 12-21)


MTP_FC_PREFILL = 0.87       # prompt speed with MTP / without at the same placement: PC Qwen3.6-35B-A3B 64k 1486 vs 1709 tok/s (PC records 12-14); 3070 dense 27B 0.78-0.90


MTP_FC_LAYER = 0.02         # decode and prompt cost of one more CPU expert layer: PC Qwen3.6-35B-A3B 64k, MTP plan 23 vs 21 layers, 73.6 vs 76.4 tok/s (PC records 12-14; our laptop's


                            # auto-tune walks on Qwen4-35B-A3B 8k gave 4-5 % per layer, single short probes)
MTP_FC_RAM_SLOW = 8.0       # dense: one GiB of weights read from system RAM costs this many GiB read on the GPU (GPU bandwidth / effective RAM bandwidth; a guess from the laptop's


                            # RTX 4060 272 GB/s against about 35 GB/s from DDR5, not measured)
MTP_FC_PP_PER_DEC = 32.0    # prompt speed / decode speed of the plan without MTP (PC Qwen3.6-35B-A3B 64k: 1709 / 53.6; our laptop Qwen4-35B-A3B 8k about 680 / 15 = 45)


MTP_FC_DECODE_TOKENS = 1600  # the standard conversation's generated tokens (moe_cache_autotune.CONV_DECODE_TOKENS)


def mtp_forecast(ctx, dense=False, layers_lost=0, ram_gib_off=0.0, ram_gib_on=0.0, weights_gib=0.0):
    """LAUNCHER-1641: the forecast of MTP on vs off on this machine's plan. -> dict(on, ratio, decode, prefill, parts): ratio = the fixed-work conversation time without MTP / with it
    (above 1 = MTP shorter), decode / prefill = the speed factors with MTP (vs off). MoE: layers_lost = the expert layers the MTP plan puts on the CPU beyond the plan without it.
    Dense: ram_gib_off / ram_gib_on = the GiB of the model that run from system RAM without / with MTP (its head and draft context counted), weights_gib = model + KV on the GPU side."""
    if dense:
        w = max(float(weights_gib or 0.0), 0.1)
        t = lambda c: (w - min(c, w) + _mc.MTP_FC_RAM_SLOW * min(c, w)) / w          # decode time per token, relative to all on the GPU
        tau = (_mc.MTP_FC_RAM_SLOW * min(ram_gib_on, w)) / (w * t(ram_gib_on))         # the share of the MTP plan's token time spent on weights in system RAM
        k = _mc.MTP_FC_K_DENSE_GPU + (_mc.MTP_FC_K_DENSE_RAM - _mc.MTP_FC_K_DENSE_GPU) * tau
        loss = t(ram_gib_on) / t(ram_gib_off)
        dec, pp = k / loss, _mc.MTP_FC_PREFILL / loss
        parts = ("the model fits the GPU with and without MTP" if ram_gib_on < 0.05 and ram_gib_off < 0.05 else
                 f"the model fits the GPU without MTP; with it {ram_gib_on:.1f} GiB runs from system RAM" if ram_gib_off < 0.05 else
                 f"{ram_gib_off:.1f} GiB of the model runs from system RAM without MTP, {ram_gib_on:.1f} GiB with it")
    else:
        n = max(int(layers_lost or 0), 0)
        dec = _mc.MTP_FC_K_MOE / (1 + _mc.MTP_FC_LAYER * n)
        pp = _mc.MTP_FC_PREFILL * max(1 - _mc.MTP_FC_LAYER * n, 0.1)
        parts = (f"the MTP plan puts {n} more expert layer{'' if n == 1 else 's'} on the CPU" if n else "the MTP plan places the same expert layers")
    x = (0.9 * int(ctx or 0) / _mc.MTP_FC_DECODE_TOKENS) / _mc.MTP_FC_PP_PER_DEC          # prompt time / decode time of the standard conversation without MTP
    ratio = (x + 1) / (x / pp + 1 / dec)
    return {"on": ratio >= 1.0, "ratio": ratio, "decode": dec, "prefill": pp, "parts": parts}


MTP_FC_UB_EXP = 0.15         # prompt speed ~ micro-batch ** this (our laptop auto-tune, Qwen3.6-35B-A3B: -ub 1024 vs 512 prompt +9 %, one probe each; a guess beyond that)


def mtp_forecast_moe(ctx, t_on, t_off):
    """mtp_forecast for a MoE plan: t_on = the MTP plan, t_off = the plan without MTP (tune dicts; None = unknown, the layers the draft costs are then counted as none). Adds the
    micro-batch: a smaller -ub on the MTP plan reads prompts slower (MTP_FC_UB_EXP)."""
    if not t_off or t_on.get("gpu_cache_mib") or t_off.get("gpu_cache_mib"):
        fc = _mc.mtp_forecast(ctx, dense=False, layers_lost=0)
        fc["parts"] = ("the plan without MTP could not be made, so the layers the draft costs are not known (counted as none)" if not t_off else
                       "a plan uses a GPU expert cache, so the layers the draft costs are not known (counted as none)")
        return fc
    lost = max(int(t_on.get("n_cpu_moe", 0)) - int(t_off.get("n_cpu_moe", 0)), 0)
    fc = _mc.mtp_forecast(ctx, dense=False, layers_lost=lost)
    u_on, u_off = int(t_on.get("ub") or 0), int(t_off.get("ub") or 0)
    if u_on and u_off and u_on < u_off:
        f = (u_on / u_off) ** _mc.MTP_FC_UB_EXP
        x = (0.9 * int(ctx or 0) / _mc.MTP_FC_DECODE_TOKENS) / _mc.MTP_FC_PP_PER_DEC
        fc["prefill"] *= f
        fc["ratio"] = (x + 1) / (x / fc["prefill"] + 1 / fc["decode"])
        fc["on"] = fc["ratio"] >= 1.0
        fc["parts"] += f" and reads prompts at -ub {u_on} instead of {u_off}"
    fc["parts"] = fc["parts"].replace("the MTP plan puts", f"the MTP plan (--n-cpu-moe {t_on.get('n_cpu_moe')}) puts", 1) if lost else fc["parts"]
    return fc


def mtp_forecast_line(fc, ctx, dense):
    """The start line of the LAUNCHER-1641 forecast (R19: the source of the pick and its constants)."""
    pct = (1 / fc["ratio"] - 1) * 100
    src = ("dense constants: PC Qwen3.8-27B all on the GPU, outside tester's RTX 3070 Laptop with layers in RAM; RAM/GPU bandwidth ratio a guess" if dense else
           "MoE constants: PC RX 9070 XT, Qwen3.6-35B-A3B and Qwen4-35B-A3B at 64k")
    verdict = ("MTP on" if fc["on"] else "MTP off")
    return (f"njae: {verdict} by the per-machine forecast: {fc['parts']}; at {ctx // 1024}k a standard conversation on fixed work would take "
            f"{abs(pct):.0f} % {'less' if pct <= 0 else 'more'} time with MTP (decode x{fc['decode']:.2f}, prompt x{fc['prefill']:.2f}; forecast from {src}, not measured on this machine); "
            + ("--no-mtp turns it off" if fc["on"] else "--mtp turns it on"))


# MODELS-1364 (12-04) held MTP back on qwen4exp (Qwen4) for two laptop findings at 32k: greedy answers differed with MTP, and some MTP runs ran out of GPU memory. DEFAULTS-1613 (owner
# 2026-12-21: drafting is ON for users) drops the hold: the out-of-memory runs came before the MTP draft got its own GPU budget (LAUNCHER-813, 12-10) and the served-OOM edge
# (LAUNCHER-1433); the PC run n1211 fk_mtp_q4 (Qwen4-35B-A3B UD-Q4_K_M --mtp, 64k, 6 turns, forecast) had no OOM and no empty answer; a load or a start check that still fails with
# MTP on restarts once without it (mtp_strip / run_child). Greedy answers that differ with MTP are not Qwen4's alone (DECODE-1427: Qwen4 and Qwen3.6 lines both differ on 2 of 3
# prompts; the target verifies every token, only the rounding of the batched check differs); the start line says the output can differ.
MTP_QWEN4_WHY = None


def mtp_decide(want, agent, head, declared, server_has, user_spec, dense=False, held=None, loud=None):
    """Multi-token prediction (I43): the model's own draft head (blk.N.nextn.*) guesses the next 2 tokens, the model checks them in one step; the
    output can differ slightly for some models (GLM-5.3 code text did). want: True (--mtp), False (--no-mtp), None (default). agent: the default is on
    (DEFAULTS-1613, owner 2026-12-21: drafting is ON for users, OFF only in our own speed tests, which pass --no-mtp; mtp_choice() reads the TOKEN_MODES row mtp, or an --approx
    tier asked for it); a `held` reason still keeps it off by default, said. A dense model is on here too (LAUNCHER-1641): the per-machine forecast after the GPU fit (mtp_dense_stage)
    keeps it or takes it off, as mtp_fit_stage does for a MoE model. loud: agent mode (also says when a model has no head); None = the same as agent. -> (on, one-line reason or None)."""
    loud = agent if loud is None else loud
    if user_spec:
        return False, "njae: MTP: speculative decoding set by your own arguments (--spec-type / --model-draft): left as given"
    if want is False:
        return False, ("njae: MTP off (--no-mtp)" if head else None)
    if not head:
        why = (f"the header declares {declared} MTP layer(s) but this file has no blk.N.nextn.* tensors (the quant dropped them)" if declared
               else "the model has no MTP head (no blk.N.nextn.* tensors)")
        if want:
            raise SystemExit(f"--mtp: {why}")
        return False, (f"njae: MTP off: {why}" if declared or loud else None)          # a model with no head at all: nothing changes, nothing said (c18ce8a2 golden plans)
    if not server_has:
        if want:
            raise SystemExit("--mtp: this llama-server has no MTP speculative decoding (no draft-mtp in its --help for --spec-type); a newer llama.cpp has it")
        return False, (f"njae: MTP off: the model has an MTP head but this llama-server lacks --spec-type draft-mtp (a newer llama.cpp has it; {_mc.MTP_GAIN})"
                       if (agent or loud) else None)
    if held and not want:
        return False, (f"njae: MTP off: {held}; --mtp turns it on" if (agent or loud) else None)
    if want or agent:
        return True, (f"njae: MTP on:{'' if want else ' by default,'} the model has an MTP head ({head} layer) and llama-server has draft-mtp: {' '.join(_mc.MTP_ARGS)} "
                      f"(the output can differ slightly for some models; {_mc.MTP_GAIN}){'' if want else '; the per-machine rule after the GPU plan keeps it or takes it off; --no-mtp turns it off'}")
    return False, ("njae: MTP off by default (the MTP row of the mode table is off in this build: held since 2026-12-28, a wrong-output guard: in a check, answers with "
                   "MTP on differed and one got stuck where MTP off answered; held until that is fixed): this model has an MTP head; --mtp turns it on, knowing that")


_HEAD_WORDS = ("draft", "head", "nextn", "mtp")


def _name_tokens(filename):
    """The model part of a GGUF file name as lower-case tokens: no shard suffix, no `mtp-` prefix, nothing from the quant on."""
    s = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(filename).lower())
    out = []
    for t in re.split(r"[-_. ]+", re.sub(r"^mtp-", "", s)):
        if _mc._QUANT_TOKEN.fullmatch(t):
            break
        out.append(t)
    return out


def mtp_sidecar(model):
    """A separate MTP head file for `model` (MODELS-1364: Qwen4 publishers ship mtp-*.gguf too): `mtp-<model name>[-quant].gguf` next to the model, or in
    an MTP/ folder beside it or one level up (the Hugging Face layout), with the same architecture, embedding width (and hyper-connection count and vocabulary
    size where both files give them; llama-server asserts on a width mismatch) and blk.N.nextn.* tensors. Its name part must begin the model's own file
    name. Several fit: the smallest. -> (path, head layers, bytes) or None."""
    here = os.path.dirname(os.path.abspath(model))
    try:
        _mc.planner_path()
        from gguf_plan import mtp_layers, sampling_meta, shards_found as shards, head_shape      # sizes for a listing (LAUNCHER-1984)
        mine, arch = _mc._name_tokens(model), sampling_meta(model).get("arch")
        shape = head_shape(model)
    except Exception:
        return None
    found = []
    for d in (here, os.path.join(here, "MTP"), os.path.join(os.path.dirname(here), "MTP")):
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for f in names:
            low = f.lower()
            if not (low.startswith("mtp-") and low.endswith(".gguf")) or re.search(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", low):
                continue
            theirs = _mc._name_tokens(f)
            while theirs and theirs[-1] in _mc._HEAD_WORDS:      # DEFAULTS-1613: a head published as mtp-<model>-draft.gguf (no quant in its name) is still that model's head
                theirs.pop()
            if not theirs or mine[:len(theirs)] != theirs:
                continue
            p = os.path.join(d, f)
            try:
                head = mtp_layers(p)[0]
                theirs_shape = head_shape(p)
                same = bool(shape.get("width")) and shape.get("width") == theirs_shape.get("width") \
                    and all(shape[k] == theirs_shape[k] for k in ("hc", "vocab") if k in shape and k in theirs_shape)
                if head and arch and same and sampling_meta(p).get("arch") == arch:
                    found.append((sum(os.path.getsize(x) for x in shards(p)), p, head))
            except Exception:       # not a readable GGUF: not a head we can use
                continue
    if not found:
        return None
    size, p, head = min(found)
    return p, head, size


def mtp_sidecar_planned(want, model, extra, exact):
    """The separate head file this start will load with the model (so the memory plan can count it), else None. Only an explicit --mtp takes a separate
    file (never a default: a separate head measured much slower on a model bigger than RAM, DECODE-170, and the owner dropped it); llama-server's own
    support is not checked here (a server without draft-mtp only makes the plan leave room it does not need)."""
    if exact or not want or _mc.arg_after(extra, "--spec-type", "--model-draft", "-md") is not None:
        return None
    try:
        _mc.planner_path()
        from gguf_plan import mtp_layers
        if mtp_layers(model)[0]:
            return None                     # the head inside the model file is used
    except Exception:
        return None
    return _mc.mtp_sidecar(model)


def mtp_held(model):
    """The reason this model's own MTP head is not on by default, or None. None for every model since DEFAULTS-1613 (the qwen4exp hold is dropped, see MTP_QWEN4_WHY); kept as the
    one place a measured per-model hold would go."""
    return _mc.MTP_QWEN4_WHY


def mtp_choice(want, agent, model, head, declared, server_has, user_spec, dense, tier=False):
    """The one MTP rule of the launcher and the control page: mtp_decide() plus a separate head file (MODELS-1364). `head`/`declared` from the model's own
    file; server_has() -> llama-server has draft-mtp (asked only when it matters). A separate file counts as the head only on an explicit --mtp (want True,
    DECODE-170); in agent mode the line says it is there. -> (on, one-line reason or None, the separate head used (path, layers, bytes) or None).
    Raises SystemExit like mtp_decide(). tier: an --approx tier with the model's own drafting (spec-exact) asked for it: you chose that tier, so it is not a default
    and the table does not gate it (it is treated as agent mode was before: on where the model and server allow it, else off with the reason)."""
    import moe_cache_approx as ax
    agent_mode = agent
    agent = ax.default_on("mtp") or bool(tier)          # DEFAULTS-1613: the default-on follows the table (row mtp "kept", owner 2026-12-21) in every mode, not only --agent; --mtp or a tier asks for it
    side = found = None
    if not head and want is not False and not user_spec and (want or agent or agent_mode):        # agent mode still says a separate head file is there
        found = _mc.mtp_sidecar(model)
        if found and want:
            side, head = found, found[1]
    held = _mc.mtp_held(model)
    on, why = _mc.mtp_decide(want, agent, head, declared, bool(head and want is not False and not user_spec and server_has()), user_spec, dense=dense, held=held, loud=bool(tier))
    if not on and not why and held and head and agent_mode and want is None and not user_spec:
        why = f"njae: MTP off: {held}; --mtp turns it on"        # agent mode still says why a held-back head is not used
    if found and not side:
        why = (why + "; " if why else "njae: MTP off: ") + (f"a separate MTP head file {os.path.basename(found[0])} is next to the model: --mtp uses it "
                                                                  "(a separate head measured slower on our test machines with a model bigger than RAM)")
    if why and side:
        why += f" (the head is the separate file {os.path.basename(side[0])}{', loaded with -md' if on else ''})"
    return on, why, side


def mtp_will_run(a, ls, model, extra, dense=False):
    """DEFAULTS-1613: True when mtp_args will put MTP on for this start (your --mtp, or the default for a model with a head and a llama-server with draft-mtp), for the rules
    decided before it that were measured with MTP off (LAUNCHER-1477's -ub 4096 for Qwen3.6-35B-A3B). Quiet; False on any doubt."""
    if getattr(a, "mtp", None) is True:
        return True
    if getattr(a, "mtp", None) is False or getattr(a, "exact", False) or getattr(a, "stock", False) or dense:
        return False
    if _mc.arg_after(extra, "--spec-type", "--model-draft", "-md") is not None:
        return False
    try:
        import moe_cache_approx as ax
        if not ax.default_on("mtp") or _mc.mtp_held(model):
            return False
        _mc.planner_path()
        from gguf_plan import mtp_layers
        if not mtp_layers(model)[0]:
            return False
        return "draft-mtp" in _mc.ls_help(ls)
    except Exception:
        return False


def mtp_off_advice(cmd, env=None, launcher_added=False):
    """What stops MTP at the next start, for the served-OOM line (critic 8c86cfaa): --no-mtp removes only the flags the launcher added; MTP from your own --spec-type, LLAMA_ARG_SPEC_TYPE or a
    config.ini stays on until you remove it there, so name each source that is set."""
    env = os.environ if env is None else env
    added = bool(launcher_added)         # the plan's own answer (mtp_args(...).added), passed by every caller
    srcs = []
    if "draft-mtp" in [t.strip() for t in str(env.get("LLAMA_ARG_SPEC_TYPE", "")).split(",")]:       # one source each: spec_type_values would add the config.ini to every call
        srcs.append("LLAMA_ARG_SPEC_TYPE in the environment")
    try:
        if "draft-mtp" in [t.strip() for v in _mc.config_ini_spec_types(env) for t in v.split(",")]:
            srcs.append("spec-type in the llama.cpp config.ini")
    except Exception:
        pass
    _argv = [str(x) for x in cmd]
    _cli = [v for k, x in enumerate(_argv) for v in ([_argv[k + 1]] if x in ("--spec-type", "--spec_type") and k + 1 < len(_argv) else [x.split("=", 1)[1]] if x.startswith(("--spec-type=", "--spec_type=")) else [])]
    if not added and "draft-mtp" in [t.strip() for v in _cli for t in v.split(",")]:
        srcs.append("the --spec-type on your command line")
    try:
        md, hfd = _mc.resolve_draft_model([str(x) for x in cmd], env)       # MTP the server infers from a draft model (-md, a -hfd repo's sidecar) with no spec-type anywhere
    except Exception:
        md = hfd = None
    if (md or hfd) and not added and not any("spec-type" in x or "SPEC_TYPE" in x for x in srcs) and _mc.mtp_in_args([str(x) for x in cmd], env):      # L: only a draft that is an MTP head (as mtp_in_args reads it) is named
        srcs.append(f"your draft model ({md or hfd}; set by -md/-hfd, its environment variable or the config.ini)")
    _unk = None if (srcs or added) else _mc.mtp_head_unchecked([str(x) for x in cmd], env)
    if _unk:
        return f"Your draft model (-hfd {_unk}) was not checked for an MTP head (it is not in the launcher's HF cache); if it is one, remove it or its spec-type to stop MTP, --no-mtp does not"
    if not srcs:
        if added:
            return "Restart with --no-mtp"
        return "Restart without the MTP settings you gave (a draft model, --spec-type, LLAMA_ARG_SPEC_TYPE or a config.ini); --no-mtp only removes the flags the launcher adds"
    return ("Restart with --no-mtp" if added else "Restart") + f"; MTP is also set by {', '.join(srcs)}: remove it there, --no-mtp does not"


def draft_n_max_env():
    """LAUNCHER-1565: your LLAMA_ARG_SPEC_DRAFT_N_MAX (a positive number), else None. The server reads it, but a flag the launcher adds wins over it, so the launcher adds none then."""
    v = os.environ.get("LLAMA_ARG_SPEC_DRAFT_N_MAX", "").strip()
    return v if v.isdigit() and int(v) > 0 else None


def mtp_kv_q8_on(environ=None):
    """NJAE_MTP_KV_Q8 (old spelling MOE_CACHE_MTP_KV_Q8) asks for q8_0 draft KV: read through the shared alias reader (NJAE_ wins, even when set empty),
    with the plugin's on words (ENGINE-2062 B12)."""
    return (_mc.njae_env.getenv("MOE_CACHE_MTP_KV_Q8", "", environ) or "").strip().lower() in ("1", "on", "true", "yes")


def mtp_args(want, agent, ls, model, extra, exact=False, dense=None, tier=False, stock=False):
    """The --spec-* arguments for the model's MTP head (see mtp_decide), and says why in one line. Reads the GGUF header and, only when the model
    has a head, llama-server --help. stock: --stock (the comparison arm) keeps the default off; --mtp still turns it on (DEFAULTS-1613)."""
    user_spec = _mc.arg_after(extra, "--spec-type", "--model-draft", "-md") is not None
    if not user_spec:
        # DEFAULTS-1613: with MTP on by default, speculation you set anywhere the server reads it (a --spec-type= / -hfd argument, LLAMA_ARG_SPEC_TYPE, a draft model's variable,
        # a config.ini preset) is yours: the launcher adds nothing on top (the same readers as mtp_in_args)
        try:
            user_spec = bool(_mc.spec_type_values([str(x) for x in extra], os.environ)) or any(_mc.resolve_draft_model([str(x) for x in extra], os.environ))
        except Exception:
            user_spec = False
    if exact:                       # LAUNCHER-984: --exact turns every token-changing mode off (an explicit --mtp is refused in approx_stage)
        return []
    if stock and want is None:
        return []                   # DEFAULTS-1613: --stock is the plain llama.cpp comparison arm: no drafting unless you ask (--mtp)
    try:
        _mc.planner_path()
        from gguf_plan import mtp_layers
        head, declared = mtp_layers(model)
    except Exception as e:
        if want:
            raise SystemExit(f"--mtp: could not read the model header ({e})")
        return []
    def server_has():
        try:
            return "draft-mtp" in _mc.ls_help(ls)
        except Exception:
            return False
    on, why, side = _mc.mtp_choice(want, agent, model, head, declared, server_has, user_spec, _mc.is_dense_model(model) if dense is None else dense, tier=tier)
    dub = _mc.mtp_draft_ub_args(ls, extra) if on else []
    # DECODE-1520 (opt-in NJAE_MTP_KV_Q8=1): quantize MTP draft KV to q8_0 when user did not set -ctkd/-ctvd
    dkv = []
    if on and mtp_kv_q8_on():
        _dk, _dv = _mc.kv_given(extra, draft=True)
        if not _dk and not _dv:
            try:
                _help = _mc.ls_help(ls)
                if "-ctkd" in _help or "--cache-type-k-draft" in _help:
                    dkv = ["-ctkd", "q8_0", "-ctvd", "q8_0"]
                else:
                    _mc.say("njae: NJAE_MTP_KV_Q8=1: ignored (llama-server build does not support -ctkd)")
            except Exception as _e:
                _mc.say(f"njae: NJAE_MTP_KV_Q8=1: could not probe llama-server flags ({_e})")
    if why and on:
        # LAUNCHER-1565: the line names the draft length that runs: your own (flag, `=` form after --, or LLAMA_ARG_SPEC_DRAFT_N_MAX), not the default 2
        mine = _mc.arg_after(extra, "--spec-draft-n-max") or _mc.draft_n_max_env()
        if mine is None:
            mine = next((str(x).split("=", 1)[1] for x in extra if str(x).startswith("--spec-draft-n-max=")), None)
        if mine is not None:
            why = why.replace(" ".join(_mc.MTP_ARGS), f"--spec-type draft-mtp --spec-draft-n-max {mine} (yours)")
    if why:
        # the MTP-on line names MTP_ARGS; the draft micro-batch is added after it, so say it too (the line must match what runs; critic b0566eb2 #4)
        _mc.say(why
                + (f"; plus {' '.join(dub)} (the draft context's micro-batch{': less GPU memory' if dub[1] == str(_mc.MTP_DRAFT_UB) else ''})" if dub else "")
                + (f"; plus {' '.join(dkv)} (NJAE_MTP_KV_Q8=1: half draft KV VRAM)" if dkv else ""))
    if not on:
        return []
    has_n_max = _mc.arg_after(extra, "--spec-draft-n-max") is not None or _mc.draft_n_max_env() or any(str(x).startswith("--spec-draft-n-max=") for x in extra)
    r = _mc.MtpArgs(_mc.MTP_ARGS[:2] + ([] if has_n_max else _mc.MTP_ARGS[2:])
            + dub
            + dkv
            + (["-md", side[0]] if side else []))
    r.added = True
    return r


def server_has_draft_ub(ls):
    try:
        return "--spec-draft-n-ubatch" in _mc.ls_help(ls)
    except Exception:
        return False


def draft_ub_env(ls=None):
    """The draft micro-batch you set outside the command line, as llama-server resolves it (critic 58d40489 F1/F2): LLAMA_ARG_SPEC_DRAFT_N_UBATCH, else `spec-draft-n-ubatch` in a config.ini;
    the command-line flag beats both (the callers look at it first). None when neither is set, when the server has no such flag (it ignores them), and for 0 (the server then uses the
    target's -ub). A value that is not a whole number >= 0 is refused, but only on a server that has the flag (an older one ignores it)."""
    raw = os.environ.get("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "").strip()
    src = "LLAMA_ARG_SPEC_DRAFT_N_UBATCH"
    if "LLAMA_ARG_SPEC_DRAFT_N_UBATCH" in os.environ and not raw:
        if ls is not None and not _mc.server_has_draft_ub(ls):
            return None
        raise SystemExit("LLAMA_ARG_SPEC_DRAFT_N_UBATCH is set but empty: llama-server refuses to start with that. Unset it or give a number (the MTP draft's micro-batch; 0 = the target's -ub)")
    if not raw:
        try:
            raw = str(_mc.config_ini_spec_options(os.environ).get("draft_ub") or "").strip()
        except Exception:
            raw = ""
        src = "spec-draft-n-ubatch in the llama.cpp config.ini"
    if not raw or (ls is not None and not _mc.server_has_draft_ub(ls)):
        return None
    if not raw.isdigit():
        raise SystemExit(f"{src}={raw!r} is not a whole number of tokens: unset it or give a number (the MTP draft's micro-batch; 0 = the target's -ub)")      # stricter than the server's std::stoi, which also takes "512abc" and "+512": a start the launcher refuses is not one the server would have refused
    return int(raw) or None


def _is_zero(v):
    """One numeric reader for the draft micro-batch's three sources: a whole number that is 0 ("0", "00", " 0 ")."""
    v = str(v if v is not None else "").strip()
    return v.isdigit() and int(v) == 0


def draft_ub_zero_source(extra=()):
    """Where a draft micro-batch of 0 comes from (the target's -ub is then the draft's), else None, in the server's order: the command line (flag or `=` form; the last one wins), the
    variable, then a config.ini. One numeric reader for all three (critic 6ab969f4: "00" and a command-line 0 count)."""
    extra = [str(x) for x in extra]
    cli = None
    for k, x in enumerate(extra):
        if x == "--spec-draft-n-ubatch" and k + 1 < len(extra):
            cli = extra[k + 1]
        elif x.startswith("--spec-draft-n-ubatch="):
            cli = x.split("=", 1)[1]
    if cli is not None:
        return f"--spec-draft-n-ubatch {cli.strip()} on the command line" if _mc._is_zero(cli) else None
    raw = os.environ.get("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "").strip()
    if raw:
        return f"LLAMA_ARG_SPEC_DRAFT_N_UBATCH={raw}" if _mc._is_zero(raw) else None
    try:
        v = _mc.config_ini_spec_options(os.environ).get("draft_ub")
    except Exception:
        v = None
    return f"spec-draft-n-ubatch = {str(v).strip()} in the llama.cpp config.ini" if v is not None and _mc._is_zero(v) else None


def mtp_draft_ub_args(ls, extra):
    """["--spec-draft-n-ubatch", "512"] when llama-server has the flag and the user gave neither it nor its `=` form, nor an environment / config.ini value, else []. Your own value (the
    variable LLAMA_ARG_SPEC_DRAFT_N_UBATCH, or spec-draft-n-ubatch in a config.ini) is kept and given as the flag when it is a number above 0 (so the plan sizes the draft at it); 0 means the
    target's -ub and adds nothing. A server without the flag ignores them (said), and the draft runs at the target's -ub."""
    if _mc.arg_after(extra, "--spec-draft-n-ubatch") is not None or any(str(x).startswith("--spec-draft-n-ubatch=") for x in extra):
        return []
    has = _mc.server_has_draft_ub(ls)
    raw = os.environ.get("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "").strip()
    try:
        cfg = str(_mc.config_ini_spec_options(os.environ).get("draft_ub") or "").strip()
    except Exception:
        cfg = ""
    mine = raw or cfg
    where = "LLAMA_ARG_SPEC_DRAFT_N_UBATCH" if raw else "spec-draft-n-ubatch in the llama.cpp config.ini"
    if mine and not has:
        _mc.say(f"njae: {where}={mine} is set but this llama-server has no --spec-draft-n-ubatch: it ignores it and drafts at the target's -ub (the plan counts that)")
        return []
    if mine or (has and "LLAMA_ARG_SPEC_DRAFT_N_UBATCH" in os.environ):
        env = _mc.draft_ub_env(ls)            # refuses a value that is not a number
        if env is None:
            _mc.say(f"njae: {where}={mine}: the MTP draft runs at the target's -ub (the launcher's own {_mc.MTP_DRAFT_UB} is not added; the plan counts that)")
            return []
        # LAUNCHER-1433 (R22): your value is yours: not replaced by 512
        _mc.say(f"njae: {where}={env} is set: the MTP draft's micro-batch stays {env} (the launcher's own {_mc.MTP_DRAFT_UB} is not added); the plan counts the draft at {env}")
        return ["--spec-draft-n-ubatch", str(env)]
    return ["--spec-draft-n-ubatch", str(_mc.MTP_DRAFT_UB)] if has else []
