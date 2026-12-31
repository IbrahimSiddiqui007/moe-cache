# mcinc_planobj: part of bin/moe_cache.py (server help, planner shims, Machine, LaunchPlan, parse_server; CLEANUP-1697 P5), run into its globals
# ---- server ----

SERVER_HELP = """\
--fast     DEPRECATED alias (still works; forces the mode on): approximate routing (NJAE_ROUTE=skip): a low-ranked expert that is not in RAM is skipped instead of read from the SSD;
           also a q8_0 KV cache (half the KV memory; KL on its own: 0.0120 on our test PC's Vulkan GPU, 0.0045 on our test laptop's CUDA GPU).
           Faster only in a laptop test with memory far below the model; no win on the PC. About 1 top token in 40-50 differs from stock (KL 0.005-0.012 on our test laptop).
--fast=kv  only the q8_0 KV cache of --fast (no skipped experts): at 128k+ it frees VRAM for more GPU layers and a bigger micro-batch (docs/reference/quality-gate.md, level kv). OPT-IN since 2026-12-03 (the KV cache is f16 by default); users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next. The launcher also picks it by itself when the f16 cache cannot fit the GPU at all
--exact    (NOT "plain llama-server": the launcher still sets -fa on, a -fitt margin for a dense model, --load-mode mmap, --no-warmup, -ub and --cache-ram, and one start line names them; it also turns off every speed feature of the default plan (MTP and n-gram drafting, the hand-over, the looped-model compact bias, the dense spill margin, the floor, the long-prompt mode, the auto-tune, pinning to the performance cores and the efficiency cores of the expert executor), so it is slower on a hybrid CPU (intended: rule 6, --exact turns every speed feature off); pass your own value after -- to replace one) turn EVERY mode off that changes tokens (the 8-bit KV cache of --fast=kv, the long-prompt mode, MTP drafting; the table is TOKEN_MODES in bin/moe_cache_approx.py): the answers are the same as plain
           llama.cpp's (docs/reference/exactness.md). It also turns off the model-card sampling defaults and the chat-template fix (--no-sampling-defaults / --chat-template-file after -- are the single switches). Without --exact the default is faster and NOT token-identical: it switches on the long-prompt mode from 32k (-ub 4096 with the f16 KV cache: quality not measured) and drafting (prompt n-gram for any dense, non-recurrent model, measured only on Qwen3-4B wholly on the GPU); the KV cache stays f16 unless it cannot fit the GPU at all
--retune   auto-tune: on the first real start for a model + machine + context the launcher tries 2-4 plans (n-cpu-moe, a bigger -ub from a small plan, RAM_LOCK, -np; only what you did not set; never the KV type; one more expert layer on the GPU per load, 2 while far from a known fit limit; not for a model bigger than the memory the server may use; a first load over 60 s stops it), for at most 180 s in
           all, measures prompt and decode speed on each (a 1.5k-token prompt and 512 generated tokens; a shorter decode says "short probe"), keeps the fastest (it must beat the plan by 5 %, and its second run, the confirm run, must win too) and stores
           it under <cache>/autotune/. Later starts use the stored pick. --retune measures again. --exact and every flag of yours win (a dimension you set is left alone); --dry-run and --plan-json only show the stored pick
--plan-file PATH  write the launch plan as JSON there: every setting the launcher decided, its value, where it came from (probe / measured / constant / user / llama) and a plain reason. A real start writes it to <cache>/plans/port-PORT.json and prints a short summary; --plan-json shows the same under "settings"
--long-prompt  the long-prompt mode: a prompt chunk of 4096 tokens (-ub 4096) with the f16 KV cache, only when the memory plan of this card leaves room for it (otherwise nothing
           changes). It is ON BY DEFAULT from 32k up to 128k context (--long-prompt asks for it at any context). With the f16 KV cache its speed was measured on one model only and its quality is NOT MEASURED (answers may be slower). Answers
           differ from plain llama.cpp's only through the bigger batch (docs/reference/exactness.md). Not with --exact, --stock or your own --ub
--kv-4bit        dense models: when the q8_0 KV cache would still spill the GPU, also try K q8_0 / V q4_0 and then q4_0 / q4_0 before moving layers to system RAM. Off by default (a quality cost, README); your own -ctk/-ctv win
--no-start-check  skip the start check (also --no-probe, NJAE_START_CHECK=0): after llama-server answers /health, one greedy 8-token request (a count that must continue with 41)
            with the real settings. A wrong answer in the long-prompt mode (-ub 4096, the launcher's choice) restarts the server once at -ub 2048 and compares: right there = the mode is broken
            on this file (the start stays at 2048, one line says so); the same wrong answer at both = the model's own answer. Garbage at both stops the start (exit 3) with what to try.
            A pass is remembered per model file, server and plugin build and settings, so a repeated start adds no request
--no-long-prompt  turn the long-prompt mode off: -ub 2048 and the f16 KV cache, as before v0.3.8 (also switches the plugin's 64-token GPU threshold off)
--fast=fewer  --fast, and the 2 lowest-ranked experts of every token are dropped on the CPU-held layers even when they are in RAM (NJAE_FEWER=2; opt-in, new)
--fast=2   stronger level for memory much smaller than the model: up to 4 low-ranked picks may be skipped (at least half are kept).
           Tested on a laptop only (not yet measured on the PC); no gain at 24 GB. Speed figures follow in a later release.
--hybrid   opt-in, experimental: a bank of your most used experts (from the usage profile) lives in free GPU memory; the GPU computes the picks it holds
           while the CPU computes the rest at the same time (laptop test on 8 GB; speed figures follow in a later release). Not identical to stock (GPU float order, like
           --gpu-cache); replaces --gpu-cache and keeps all experts on the CPU side. NJAE_HYBRID=MIB sets the bank size (default: all free VRAM)
--approx safe|careful|aggressive  DEPRECATED alias (still works; forces the modes of the tier on; the default launch enables the modes measured as a win by itself). Speed tiers that CHANGE THE ANSWERS (none is identical to stock; `exact` = off). safe: 8-bit KV cache + the model's own MTP drafting if it has the
           head (every expert is computed). careful: --fast (rarely picked experts not in RAM are skipped, about 1 token in 40-50 differs) + the same. aggressive: --fast=2 (up to 4 low-ranked experts skipped, about 1 token
           in 28 differs). Each mode has a quality gate (docs/reference/quality-gate.md, docs/reference/configuration.md) and runs only for models with a gate record, else --approx-unverified. Your own --fast wins and is reported.
           At the start a short canary (about 256 scored tokens, against the exact setting of the same model) re-measures the tier and steps it down when the KL divergence is past its gate
           (--no-approx-canary skips it; it guards, it never proves). Not with --exact or --stock. --approx-off MODE removes one mode (kv8, spec-exact, fast1, fast2)
--profile NAME  use (and keep learning) a separate usage profile for one kind of work, e.g. coding, thinking, research; default: one shared profile
--project NAME  its own profile plus a saved prompt state (KV cache) restored at start; save it with: njae project save NAME
--gpu-cache off|auto|MIB  (Linux, preload method only) llama.cpp's GPU expert cache (--moe-cache-mib) on top of this cache. auto = all free VRAM the tuner sees minus --gpu-margin GiB.
           Default: auto on Linux with a CUDA llama-server for a MoE model that fits in RAM (stock engine, experts on the CPU side); off everywhere else. --gpu-cache off, --exact, --stock, --hybrid, your own --n-cpu-moe / --moe-cache-mib / -ot / -md turn it off.
           Not bit-identical to CPU-computed experts (GPU float order), identical to llama.cpp's own cache. Needs llama.cpp 23b0202a1 or newer (API 3 plugin build).
--leave-room  I use this PC while the model runs: RAM for the server = total minus max(8 GiB, 25 %) instead of max(4 GiB, 12.5 %), at least 2 GB of
           GPU memory kept free for the desktop (not with --gpu-margin), 2 CPU cores left free (not with pinned hybrid cores or your own -t), lower priority; the start-up
           lines say which of these were applied. Smoother PC, slower model. NJAE_LEAVE_ROOM=1 turns it on for good
--gpu-margin GiB  VRAM the tuner leaves free next to everything it places (default about 0.47 GiB = 0.5 GB; raise it if the GPU runs out of memory with a large -ub)
--ub auto|N  micro-batch size (a bigger micro-batch reads prompts faster). auto = the largest that fits next to the KV cache of --ctx
--ram GB   memory the cache and the layer plan are sized to (default: the cgroup limit or free RAM). A sizing hint, NOT a RAM cap: the launcher sets no
           limit on Linux (only a cgroup you set yourself is a hard limit). On Windows a job memory limit is set only for the plugin, only with --ram and
           only with NJAE_WIN_VIEW set to an off word (0, off, false, no); the default file-view cache, the on-demand listener and stock llama-server get none (a job limit counts GPU
           memory too and broke Vulkan), so the server can use more RAM than --ram says
--max-ram GB  hard cap on the whole server's memory (default: physical RAM minus max(4 GiB, 12.5 %), = 28 GiB on a 32 GiB machine; 0 = none).
           Same rule on Linux and Windows; --ram and the free-memory logic stay below it (NJAE_MAX_RAM_GB does the same)
           The cap is kept by planning (cache budget, layer plan), never by stopping a running server (owner's rule)
--vram GiB GPU memory to plan with (default: what the GPU reports free)
--n-cpu-moe N  layers whose experts stay on the CPU (default: chosen by the planner from free VRAM)
--no-ecores  do not let the expert executor use efficiency cores (hybrid Intel CPUs: up to 4 are used by default)
--always-plugin  use the plugin even where the launcher would run stock llama-server (a model that fits in the memory the server may use and whose experts
           all fit the GPU, or that only nearly fits the GPU; a model that fits but keeps expert layers on the CPU already runs the plugin)
--stock    run stock llama-server without the plugin whatever the model's size (to compare stock and njae on the same model)
--no-deep-checkpoints  keep llama-server's own context-checkpoint spacing (at most one per 8192 tokens) instead of up to 32 checkpoints with
           --checkpoint-min-step 0, sized to half the RAM left beside the model ("context checkpoints:" line at start); the same as NJAE_DEEP_CKPT=0; --exact turns it off too
--cache-policy lru|classlru  the plugin's RAM expert cache eviction rule (default lru: the least recently used goes). classlru keeps experts used often as well as
           recently (8 classes; the same as NJAE_POLICY=classlru NJAE_CLASSES=8): residency only (bit-identity check pending); opt-in until a paired PC test
           decides ("RAM expert cache:" line at start). Not with --stock or --exact
--no-ckpt-reserve  in --agent mode, do not keep host RAM free for llama-server's context checkpoints (the launcher's 8 x one checkpoint at --ctx);
           the old 1 GiB stays ("context checkpoints:" line at start); the same as NJAE_CKPT_RESERVE=0. --exact leaves the reserve on: it is a
           memory safety margin (the checkpoints grow inside the same memory limit as the expert cache), not a speed feature
--no-floor  do not hold the plan to plain llama.cpp's own plan. By default the launcher also plans the model the way --stock would and never keeps more expert layers
           on the CPU, a bigger -ub (without a measured win) or a smaller KV type (without a reason) than that plan: the plugin then takes llama.cpp's placement and keeps
           running ("floor:" line at start; built, not measured). Not with --stock or --exact
--no-vram-watch  Windows: no GPU spill watch (by default llama-server's shared GPU memory beyond its compute and output host buffers (and the plugin's pinned buffers when it is on) is read every 2 s and a move of
           +128 MiB with the card near full is said, a rule of ours; warn only; NJAE_VRAM_WATCH=0 does the same)
--no-loop-compact  looped models: the dense relative-position bias instead of the compact one (the same as NJAE_LOOP_UB=dense)
--no-dense-margin  dense models: no spill margin (-np 1 and a fit margin) when the plan is a little over the GPU room (the same as NJAE_DENSE_SPILL_MARGIN=0)
--no-autotune  do not tune -ub / placement at the first start, and do not use a stored pick (the same as NJAE_NO_AUTOTUNE=1)
--no-handover  the hand-over off (the next GPU split is no longer submitted before the CPU split runs; on by default where its check holds); the same as NJAE_HANDOVER=0 and wins over NJAE_HANDOVER=1
--no-stall-watch  no stall heartbeat (by default /slots is read every 2 s during a request and no progress for 10 s decoding / 30 s on the prompt, or more on
           a slow machine, is said, and a GPU device lost; it never stops the server; NJAE_STALL_WATCH=0 does the same)
--allow-sleep  let the machine sleep while the server runs (by default it is kept awake without changing a power setting: Windows power request,
           Linux systemd-inhibit; NJAE_ALLOW_SLEEP=1 does the same)
--no-pin     do not pin llama-server's threads (hybrid Intel CPUs: one thread per performance core by default; faster decode on such CPUs)
--agent    for coding agents (Hermes Agent, OpenCode, ...): context 65536 unless --ctx is given (Hermes refuses less than 64000), tool calls on (--jinja), a stable model name
           (--alias, the file name) and, once the server is ready, the base URL and config snippets for Hermes and OpenCode. Prompt reuse across
           turns is llama-server's own: each slot keeps its conversation, and models with recurrent layers (Qwen3-Next, Qwen3.5/3.6) roll back to a
           checkpoint made at the last user message and just before the end of each prompt (at most 8 per slot here; 1 GiB kept free for them and for restored conversations).
           njae connect hermes|opencode [--write] sets the agent up for a running server
           Warm sessions: every idle conversation of 2k+ tokens (with its checkpoints) is saved to disk 20 s after it changes,
           one file per slot, and the two longest are restored at the next start (each agent finds its own), so the agent's 5-20k-token preamble is not processed again after a restart (a session that finds the preamble cached starts with only the new tokens). --no-warm to turn it off
--cpu-only    run on the CPU only: llama-server gets --device none and -ngl 0 (also chosen by itself when --list-devices shows no GPU)
--no-ffn-ram  dense model bigger than the GPU: by default attention, the KV cache and most weights stay on the GPU and the FFN weights of the last layers stay in RAM (-ot), which keeps long chats usable (Qwen3-14B on an 8 GB card at 32k tokens: a plain layer split is slower there); this brings llama.cpp's --fit layer split back
--gpu-plan  print the planned GPU memory per part in the plan (weights, KV cache, compute buffers, others, and the pinned host reserve beside them), from the GGUF header and our tables; a plan, not a measurement
--kv-pool GIB  a hard floor for the KV cache: a plan that keeps less than GIB GiB of it at its final -c and KV type is refused (--dry-run says so and exits 1); nothing is shrunk silently
--no-head-cpu  dense model bigger than the GPU: by default its output head (output.weight, or a tied model's token embedding copy) stays in host RAM, memory-mapped, before any layer or FFN weight leaves the GPU (where the launcher moves FFN weights, only when they are at least the head's size); this keeps the head on the GPU. --head-cpu moves it whenever the plan does not fit. NJAE_HEAD_CPU=0 / 1 does the same
--cpu-gpu-split [auto|FRACTION]  dense model with FFN weights in RAM (see --no-ffn-ram), CUDA or Vulkan GPU, patched llama.cpp with patch 0091: the GPU computes part of the rows of those weights while the CPU computes the rest (CUDA copies them over PCIe by DMA from page-locked RAM; Vulkan imports the host rows and reads them in place); auto follows the measured wait, a number (0.05-0.6) fixes the GPU's share. Opt-in until the PC run decides. Loads the model without mmap and without repacking (needed to page-lock or import it); laptop RTX 4060 + Qwen3-14B: no clear gain when the machine is quiet, a gain only with a busy CPU core (speed figures follow in a later release)
--no-commit-check  Windows: do not refuse a start whose estimated commit (GPU memory counts as commit on some drivers) leaves under max(6 GB, 12.5 % of the commit limit) free, and do not shrink the layout for it. The run-time guard stays (NJAE_COMMIT_GUARD=warn|off changes that)
--no-auto-fit  dense model: pass -ngl 99 again (a file bigger than the GPU then aborts at load)
--no-starter  do not start from the shipped usage profile for this model family when you have no profile yet (the shipped agent one profiles/<arch>-<layers>x<experts>.agent.usage if shipped, else profiles/<arch>-<layers>x<experts>.usage)
--mtp / --no-mtp  multi-token prediction with the model's own draft head (blk.N.nextn.*, e.g. Qwen3.6, GLM-5.3): --spec-type draft-mtp --spec-draft-n-max 2.
           Output can differ slightly for some models (GLM-5.3 code text did); Qwen3.6 on the PC: faster decode, slower prompt processing (speed figures follow in a later release; one contended laptop run with experts on the CPU took 18 % longer, not a speed figure). OFF BY DEFAULT
           since 2026-12-28 (a wrong-output guard: in a check, answers with MTP on differed and one got stuck where MTP off answered; held until that is fixed); --mtp turns it on for a
           model with the head inside its file (a separate head file next to it is used too); --stock and --exact keep it off,
           and it goes off when the plan cannot fit the GPU with the draft; a start check that fails with MTP on, or a load out of GPU memory, restarts once without it. One line says why it is on or off
--ngram / --no-ngram  prompt n-gram drafting (--spec-type ngram-simple, no draft model, no extra weights): copies a run of tokens already in the prompt or the answer and lets the model check it,
           so answers that repeat the prompt (rewrite, fix, summarise-with-quotes) decode several times faster and others are unchanged. ON BY DEFAULT for any dense, non-recurrent model (measured only on Qwen3-4B wholly on the GPU; the start line says what is not measured); --no-ngram, NJAE_NGRAM=0 and --exact turn it off;
           drafting in your own --spec-type / -md / --draft* arguments wins
--no-sampling-defaults  do not pass the model card's sampling settings. By default, for Qwen3 / 3.5 / 3.6 / 3.8 / Qwen3-Next (MoE and dense) and GLM models,
           top-k and min-p follow the official card; temperature and top-p only when the server fixes the mode (--reasoning on|off,
           --reasoning-budget, enable_thinking in --chat-template-kwargs, or an Instruct model), since a request can switch thinking itself
           (--agent with a fixed mode: the card's coding values where it has them), skipping any you pass after -- and any the GGUF carries;
           low-bit quants loop less with them. These are server defaults, so a request that leaves a field out gets answers that differ from
           plain llama.cpp's. --exact and --stock set none of them.
           Requests that send their own values (agents send a temperature) still win. The card's presence penalty is not set as a server
           default: llama-server would apply it to every request that leaves the field out, a temperature-0 one included. The start line
           names the card's value; send it in the request (presence_penalty) or pass --presence-penalty N after -- if long answers loop
--api-key KEY  require this key on the API (passed to llama-server; better: LLAMA_API_KEY, not visible in the process list); needed when other machines can reach the server
NJAE_PYTHON  python with the gguf package for the planner (default: this python)"""


DENSE_FIT_TARGET_MIB = 256     # dense models: GPU memory --fit leaves free (llama.cpp default 1024: 6.3 tok/s vs 8.2 at 256 on a 14B that spills, laptop 8 GB)
PLUGIN_EXECUTOR_BEST_GAIN = 1.29    # LAUNCHER-1236: the best decode gain of the plugin's expert executor over stock for a model that fits in RAM (v0.3.8 laptop band, +29 %; release-code audit: -4 %)
LP35_MIN_CTX, LP35_MAX_CTX = 65536, 131072     # LAUNCHER-1477: the contexts the Qwen3.6-35B-A3B -ub 4096 default was measured at (64k, 128k); 256k went over the RAM budget


# LAUNCHER-1477 M1/M2: used RAM of the Qwen3.6-35B-A3B Q4_K_M runs on our test PC (--ram 24, Windows, Vulkan; n1219gain / l1477_ub_q36 records, PC 12-19, one run each = forecast): -ub 2048 against
# -ub 4096 at 64k 11414 -> 12239 MiB (+825) and at 128k 12987 -> 15132 MiB (+2145); between the two contexts the figures are interpolated. The check keeps 2 GiB of margin.
LP35_RAM_POINTS = ((65536, 11414, 825), (131072, 12987, 2145))      # (ctx, used RAM MiB at -ub 2048, what -ub 4096 adds MiB)
LP35_RAM_MARGIN_MIB = 2048


def lp35_ram_need_mib(ctx):
    """(peak MiB with -ub 4096, added MiB) for this context on our test PC's measurements, interpolated between 64k and 128k (clamped outside)."""
    (c0, b0, d0), (c1, b1, d1) = LP35_RAM_POINTS
    f = min(max((int(ctx or c0) - c0) / (c1 - c0), 0.0), 1.0)
    base, add = b0 + (b1 - b0) * f, d0 + (d1 - d0) * f
    return base + add, add


def lp35_ram_ok(a, machine, ctx=65536):
    """(ok, line): the Qwen3.6-35B -ub 4096 default adds host RAM (825 MiB at 64k, 2145 MiB at 128k on our test PC); it is taken only when the memory this server may use (--ram, the cgroup limit
    or the machine's own cap, mem_for_server) holds that run's peak at this context plus 2 GiB. The line says the figures and where they come from, both when it passes and when it does not.
    Unknown budget: not taken (nothing to check it against)."""
    try:
        got = machine.mem_for_server(a.ram)
    except Exception:
        got = None
    if not got:
        return False, "RAM check for -ub 4096: the memory budget for this server is unknown"
    peak, add = lp35_ram_need_mib(ctx)
    need = (peak + LP35_RAM_MARGIN_MIB) * 1048576
    line = (f"RAM check for -ub 4096 at {int(ctx) // 1024}k{' (below 64k: the 64k figure)' if int(ctx) < 65536 else ''}: this server may use {got / 2**30:.1f} GiB; on our test PC (Qwen3.6-35B-A3B Q4_K_M, --ram 24) the run peaked at {peak / 1024:.1f} GiB used "
            f"(-ub 4096 adds {add / 1024:.1f} GiB over -ub 2048) and {need / 2**30:.1f} GiB with a {LP35_RAM_MARGIN_MIB // 1024} GiB margin are needed")
    return got >= need, line + (": enough" if got >= need else ": not enough")


def gguf_plan_qwen35b(model):
    """True for a file with the Qwen3.6-35B-A3B shape the -ub 4096 default was measured on (planner/gguf_plan.qwen35b_dims_ok); False when unreadable."""
    try:
        planner_path()
        import gguf_plan
        return bool(gguf_plan.qwen35b_dims_ok(model))
    except Exception:
        return False


LONG_PROMPT_MIN_CTX = 32768     # the long-prompt mode is the default from this context up (--long-prompt: any context)
STOCK_HEADROOM = 1.5e9     # stock when model + this fits in the memory the server may use
STOCK_OFFLOAD_MIN_BATCH = 512     # stock runs with CPU expert layers: batches below this stay on the CPU (llama.cpp: 32; T5, RESULTS 68)


def decide(model, ram_gb=None, plugin_wanted=False, stock_wanted=False, machine=None):
    """Stock llama-server or the plugin for this model: (stock, size bytes, memory the server may use). The one rule server() and the control page
    (moe_cache_ui.plan_model) both use. When the model fits, stock is faster (its page cache holds the whole file and stays warm across restarts;
    Qwen3.6-35B at 24 GB: stock 42.9 vs plugin 36.6 warm / 33.4 cold, RESULTS 44). --fast, --hybrid and --always-plugin need the plugin;
    --stock runs stock whatever the size (to compare the two)."""
    try:
        size = sum(os.path.getsize(p) for p in model_parts(model))
    except OSError:
        size = None
    avail = machine.mem_for_server(ram_gb) if machine else mem_for_server(ram_gb)
    cap = None
    if not ram_gb:
        try:
            cap = machine.mem_cap() if machine else mem_cap()
        except Exception:
            cap = None
    return bool(stock_wanted or (size and avail and fits_ram_stable(model, size, avail, ram_gb, cap=cap) and not plugin_wanted)), size, avail


ENGINE_FIT_MARGIN = 1.5e9      # ENGINE-1644: the band around the fit line (model + STOCK_HEADROOM against the free memory) in which the last answer is kept (our rule, not measured)


def fits_ram_stable(model, size, avail, ram_gb=None, cap=None):
    """ENGINE-1644 (rule 8: the default engine flipped between two dry runs minutes apart near the line, Inkling 2 Mini 8k on the PC): "the model fits the memory the server may
    use" with hysteresis. Outside +-ENGINE_FIT_MARGIN of the line the plain test decides and is stored (CACHE_DIR/engine_fit.json, per model file and RAM size); inside the band the
    stored answer stands, and with none stored the answer is "does not fit" (the side that keeps memory headroom). Your --ram is a fixed figure: the plain test, nothing stored."""
    if not size or not avail:
        return False
    plain = size + STOCK_HEADROOM <= avail
    if ram_gb:
        return plain
    try:
        cap = float(cap or 0)               # THIS machine's mem_cap() (physical RAM minus max(4 GiB, 12.5 %)), from the caller
    except Exception:
        cap = 0.0
    if cap > 0:
        # critic d76e9601 B3 (main 12-23): the figure is the memory the server may use (the cgroup limit, else the RAM available now: mem_for_server), never more than the cap.
        # It used to be the cap itself, which ignored a cgroup limit under the model size and RAM other programs hold for hours. The bench's file-cache flush just before a
        # start (ENGINE-1644) moves the free figure by up to the band below, where the stored answer stands; it no longer replaces the reading.
        avail = min(avail, cap)
        plain = size + STOCK_HEADROOM <= avail
    gap = avail - (size + STOCK_HEADROOM)
    path = os.path.join(CACHE_DIR, "engine_fit.json")
    try:
        key = f"{os.path.realpath(model)}|{int(size)}|{int(mem_total() or 0) >> 30}"
    except Exception:
        return plain
    try:
        with open(path, encoding="utf-8") as f:
            store = json.load(f)
        if not isinstance(store, dict):
            store = {}
    except (OSError, ValueError):
        store = {}
    if abs(gap) < ENGINE_FIT_MARGIN:
        got = store.get(key)
        return bool(got) if isinstance(got, bool) else False
    if store.get(key) is not plain:
        store[key] = plain
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = path + f".{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(store, f)
            os.replace(tmp, path)
        except OSError:
            pass                    # no cache folder: the plain test next time too (nothing worse than before)
    return plain


def prompt_cache_note(cram, extra, agent):
    """One plain line for the log (and so the control page's "What the launcher decided"): how much host RAM llama-server keeps for finished
    conversations (--cache-ram), how many conversations (slots) it serves at once and how many checkpoints each keeps. Two agents on one server
    reuse each other's shared prompt only while the prompt cache holds it (another project sizes its cache from free memory; ours: 2048 MiB, or off below
    16 GB of server memory where the RAM is worth more to the expert cache, RESULTS 44). Change it with: -- --cache-ram MiB."""
    if cram is None:
        mem = "this llama-server has no --cache-ram: its own prompt-cache default"
    elif re.fullmatch(r"-?\d+", str(cram)) and int(cram) == 0:
        mem = "off (--cache-ram 0): a conversation that is replaced is processed again when it comes back"
    elif re.fullmatch(r"-?\d+", str(cram)) and int(cram) < 0:
        mem = "no size limit (--cache-ram -1)"
    else:
        mem = f"up to {cram} MiB of host RAM keeps finished conversations for reuse (--cache-ram)"
    np_ = arg_after(extra, "-np", "--parallel")
    slots = f"{np_} slot{'s' if str(np_) != '1' else ''} (-np)" if np_ else "llama-server's default number of slots"
    cp = arg_after(extra, "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    cps = f", {cp} checkpoint{'s' if str(cp) != '1' else ''} per slot" if cp is not None and agent else ""
    pool = ""
    if re.fullmatch(r"-?\d+", str(cram)) and int(cram) == 0 and str(np_) != "1":
        # LAUNCHER-1462 side bug 3: without a prompt cache llama-server does not clear idle slots, and its slots share the one --ctx pool
        pool = ("; the slots share the one --ctx pool and idle conversations are not cleared, so a second conversation can fill it, and llama-server then "
                "drops the idle one (it prints 'failed to find a memory slot', its normal recovery)")
    return f"njae: prompt cache: {mem}; {slots}{cps}{pool}. To change it: njae-server ... -- --cache-ram MiB"


def default_alias(model):
    """The model name agent mode gives llama-server: the file name without .gguf and the shard suffix; for an Ollama blob (sha256-<hex>, no
    extension) the Ollama tag with ':' and '/' turned into '-' ('qwen3.6-35b-a3b'), so agents and saved conversations get a readable name."""
    base = os.path.basename(model)
    if re.fullmatch(r"sha256-[0-9a-f]{64}", base):
        try:
            from moe_cache_pick import ollama_name
            n = ollama_name(model)
        except Exception:
            n = None
        if n:
            return re.sub(r"[^A-Za-z0-9._-]", "-", n)
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", base)


class Machine:
    """The facts about this computer that launch decisions use (XA-2): memory and commit, the GPU list, drivers, CPU cores, which llama-server and plugin
    build are here, and the child processes the planning runs (the planner, `llama-server --help`). Every method asks the real system through the module's
    small probes (so a test can replace a probe, or pass a Machine subclass with fixed answers to launch_plan). Cheap probes are not cached: a launch
    asks each once or twice."""
    @property
    def windows(self):
        return WINDOWS

    def which(self, prog): return shutil.which(prog)
    def ldd(self, path): return ldd(path)
    def gpu_driver(self, name): return gpu_driver(name)
    def mem_total(self): return mem_total()
    def physical_cores(self): return physical_cores()
    def mem_cap(self): return mem_cap()
    def mem_for_server(self, ram_gb): return mem_for_server(ram_gb)
    def cgroup_limit(self): return cgroup_mem_limit()
    def mem_free(self): return mem_available_now()           # the system's free RAM, whatever the cgroup limit says (LAUNCHER-1382)
    def mem_available(self): return _mem_for_server(None)      # the RAM available now, not clipped at mem_cap() (the reserve is taken once, in ram_cap_decision)
    def win_memory(self): return win_memory()
    def win_commit(self): return win_commit()
    def win_dedicated_vram(self): return win_dedicated_vram()
    def win_driver_version(self, name): return win_driver_version(name)
    def win_cores(self): return win_cores()
    def win_core_groups(self): return getattr(win_cores, "groups", 1)      # set by win_cores() on its last call
    def list_devices(self, ls): return list_devices(ls)
    def list_devices_stdout(self, ls):
        """the device rows alone (stdout of the probe); the whole text when this text did not come from a probe that kept the two apart"""
        text = self.list_devices(ls)
        full, out = _LIST_DEVICES_STDOUT.get(ls, (None, None))
        return out if full == text and out is not None else text
    def list_devices_env(self, ls, env): return list_devices_env(ls, env)
    def pick_gpu(self, listing): return pick_gpu(listing)
    def pick_gpu_full(self, listing): return pick_gpu_full(listing)
    def nvidia_reports(self): return nvidia_reports()
    def nvidia_driver(self): return nvidia_driver_present()      # ENGINE-1863: the exit library is preloaded only with the NVIDIA proprietary driver
    def ls_api(self, ls): return ls_api(ls)
    def lib_api(self, lib): return lib_api(lib)
    def pick_lib(self, ls): return pick_lib(ls)
    def ls_found_line(self, ls): return ls_found_line(ls)
    def ls_looked(self): return ls_looked()
    def load_env(self, ls, lib, method="auto"): return load_env(ls, lib, method)
    def vk_cache_cap(self, ls, model, listing=None): return vk_cache_cap(ls, model, listing)
    def run(self, cmd, **kw): return subprocess.run(cmd, **kw)
    def planner_answer(self, model, ctx, ram_gib, vram_gib): return planner_answer(model, ctx, ram_gib, vram_gib)
    def lib_exists(self, lib): return os.path.isfile(lib)
    def lib_has_block_cap(self, lib): return lib_has_block_cap(lib)
    def llama_candidates(self): return llama_candidates()

    def other_llama_servers(self): return other_llama_servers()
    def other_servers_vram(self, pids): return other_servers_vram(pids)

    def gpu_process_text(self): return win_gpu_process_text()       # LAUNCHER-1133

    def dxgi_adapters(self):
        """ENGINE-1876 (review item 11): the DXGI adapter list (name, LUID, dedicated bytes, software), so the room stage can tell which adapter the card is; [] on failure."""
        try:
            import moe_cache_hw
            return moe_cache_hw.dxgi_adapters() or []
        except Exception:
            return []

    def free_vram_bytes(self):
        planner_path()
        from gguf_plan import free_vram_bytes
        return free_vram_bytes()

    def free_vram_source(self):
        """Where free_vram_bytes' last figure came from: "nvidia-smi-free" (memory.free), "nvidia-smi" (total - used), "amd-sysfs" or None."""
        planner_path()
        import gguf_plan
        return gguf_plan.LAST_FREE_SOURCE[0]

    def gpu_identity(self):
        planner_path()
        from gguf_plan import gpu_identity
        return gpu_identity()

    def gpu_total_free_bytes(self):
        planner_path()
        from gguf_plan import gpu_total_free_bytes
        return gpu_total_free_bytes()

    def has_cpu_atom(self): return os.access("/sys/devices/cpu_atom/cpus", os.R_OK)
    def has_cpu_core(self): return os.access("/sys/devices/cpu_core/cpus", os.R_OK)

    def cpu_atom_count(self):
        """Efficiency cores of a hybrid Intel CPU on Linux (0 when unreadable)."""
        try:
            return len(parse_cpus(open("/sys/devices/cpu_atom/cpus", encoding="utf-8").read()))
        except Exception:
            return 0

    def perf_core_mask(self):
        """Hex mask of one hardware thread per performance core (Linux hybrid CPUs); None when unreadable."""
        try:
            cores = parse_cpus(open("/sys/devices/cpu_core/cpus", encoding="utf-8").read())
            prim = [c for c in cores if min(parse_cpus(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list", encoding="utf-8").read())) == c]
            return hex(sum(1 << c for c in prim))
        except Exception:
            return None


    def dense_core_mask(self):
        """(hex mask, thread count) for a dense model that runs partly on the CPU next to a GPU: BOTH hardware threads of all performance cores but two (Linux hybrid CPUs),
        so the GPU driver's threads have cores of their own. Laptop i7-13620H (6 P-cores), Qwen3-14B, FFN in RAM: 8 threads on 4 cores 8.7 tok/s, 12 threads 7.3, the old
        6 single threads (one per core) 5.1; layer split 8.3 vs 5.9-6.8; RAM only +8 %; a MoE does not gain (17.3 with 6 singles, 12-14 with 8 threads). None when unreadable."""
        try:
            cores = parse_cpus(open("/sys/devices/cpu_core/cpus", encoding="utf-8").read())
            prim = sorted(c for c in cores if min(parse_cpus(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list", encoding="utf-8").read())) == c)
            use = prim[:max(1, len(prim) - 2)]
            cpus = sorted({t for c in use for t in parse_cpus(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list", encoding="utf-8").read())})
            return hex(sum(1 << c for c in cpus)), len(cpus)
        except Exception:
            return None


class LaunchPlan:
    """What server() will do: the decisions (engine stock/plugin, GPU layers, micro-batch, KV type, prompt cache), the environment and the llama-server
    command line, and every line the launcher said while deciding (notes: (text, is_error)). Built by launch_plan(); run_launch_plan() runs it."""
    notes = ()
    autotune = None              # LAUNCHER-994: the auto-tune result (bin/moe_cache_autotune.py) or None
    tune_fallback = None         # LAUNCHER-1045: callable -> (cmd, env) of the plan without the stored pick, or None
    commit_refusal = None        # LAUNCHER-991: why this plan must not be started (Windows commit too small even for the smallest layout), or None

    @property
    def reasons(self):
        return [t for t, e in self.notes if not e]

    @property
    def warnings(self):
        return [t for t, e in self.notes if e]

    @property
    def kv(self):
        return "q8_0" if self.kv_q8 else "f16"

    def numbers(self):
        """ENGINE-029: the figures the control page shows, from this plan alone (the model's layers and sizes from the planner's answer, the placement the launcher
        chose: n_cpu_moe, micro-batch, KV type). None when the planner gave no answer. The page used to combine planner_info, tuned and these fields itself."""
        pl, tuned = self.planner_info, self.tuned
        if not pl:
            return None
        ncmoe = int(self.n_cpu_moe) if str(self.n_cpu_moe).isdigit() else pl["n_cpu_moe"]
        layers = pl["layers"]
        import moe_cache_planfile
        return {"layers": layers, "gpu_expert_layers": max(0, layers - min(ncmoe, layers)), "n_cpu_moe": ncmoe, "cache_GiB": pl["cache_GiB"],
                "cpu_experts_GiB": pl["cpu_experts_GiB"], "free_vram_GiB": moe_cache_planfile.planned_free_gib(self) or pl["free_vram_GiB"],   # LAUNCHER-1152
                "ub": int(self.ub) if str(self.ub).isdigit() else (tuned["ub"] if tuned else None), "kv_cache": self.kv,
                "experts": pl["experts"], "used": pl["used"], "arch": pl["arch"]}

    def command_line(self, windows=None):
        """The line --dry-run prints: environment settings, then the command (PowerShell form on Windows); the API key is never shown."""
        shown = [(k, "(hidden)" if k == "LLAMA_API_KEY" else v) for k, v in self.env + self.key_env]
        if self.machine.windows if windows is None else windows:
            return "".join(f'$env:{k}="{v}"; ' for k, v in shown) + "& " + " ".join(f'"{c}"' if " " in c else c for c in self.cmd)
        # LAUNCHER-1429 #15: an argument or an environment value with a space is quoted (single quotes, shell-safe), as the Windows form quotes it, so the printed line can be pasted;
        # every other argument is printed as it is (the -ot patterns keep their ( | \\ characters: the goldens and the tools that read the plan line depend on them)
        q = lambda x: shlex.quote(x) if " " in x else x
        return ("env " + " ".join(f"{k}={q(str(v))}" for k, v in shown) + " " if shown else "") + " ".join(q(str(c)) for c in self.cmd)

    def job_limit_note(self):
        return f"njae: (would set a Windows job memory limit of {self.win_limit / 1e9:.1f} GB on llama-server)" if self.win_limit else None

    def dry_run_lines(self):
        """What --dry-run shows, as one list: the reasons (stdout), the job-limit note, the command, then the warnings (stderr)."""
        out = [t for t, e in self.notes if not e]
        if self.job_limit_note():
            out.append(self.job_limit_note())
        out.append(self.command_line())
        out += [t for t, e in self.notes if e]
        return [l for l in "\n".join(out).splitlines() if l.strip()]

    def autotune_dict(self):
        t = self.autotune
        return None if not t else {k: t.get(k) for k in ("state", "picked", "changed", "why", "rows", "total_s", "budget_s", "tuned_at", "locked", "lines", "prompt_tokens", "decode_tokens")}

    def settings(self):
        """The plan file's content: every setting decided, with value, source (probe / measured / constant / user / llama) and a plain reason (bin/moe_cache_planfile.py)."""
        import moe_cache_planfile
        return moe_cache_planfile.build(self)

    def settings_safe(self):
        try:
            return self.settings()
        except Exception:                          # the plan file never breaks --plan-json (the control page reads it)
            return None

    def to_dict(self):
        return {"engine": self.engine, "method": self.method, "model": self.model, "llama_server": self.ls, "ctx": self.ctx, "port": self.port,
                "n_cpu_moe": self.n_cpu_moe, "micro_batch": self.ub, "kv_cache": self.kv, "prompt_cache_mib": self.cache_ram,
                "model_bytes": self.size, "memory_bytes": self.avail, "profile": self.profile, "alias": self.alias,
                "windows_job_limit_bytes": self.win_limit, "argv": list(self.cmd),
                "env": [[k, "(hidden)" if k == "LLAMA_API_KEY" else v] for k, v in self.env + self.key_env],
                "command_line": self.command_line(), "reasons": self.reasons, "warnings": self.warnings,
                "notes": [[t, e] for t, e in self.notes], "dry_run_lines": self.dry_run_lines(), "autotune": self.autotune_dict(), "settings": self.settings_safe(),
                **({"approx": getattr(self.a, "approx_info")} if getattr(self.a, "approx_info", None) else {}),
                **({"floor": self.floor} if getattr(self, "floor", None) else {})}


def server_parser():
    """The launcher's argument parser (parse_server uses it; on-demand reads its option names to resolve shortened flags the way argparse does)."""
    ap = argparse.ArgumentParser(prog="njae server", description="run llama-server with the expert-cache plugin",
                                 epilog=SERVER_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="the .gguf file (leave out to use the one `njae pick --apply` chose)")
    ap.add_argument("--project"); ap.add_argument("--profile"); ap.add_argument("--ram", type=gb_arg); ap.add_argument("--vram", type=gb_arg)
    ap.add_argument("--max-ram", type=max_ram_arg)    # 0 = no cap (the help says so; gb_arg refused it)
    ap.add_argument("--ctx", type=int); ap.add_argument("--n-cpu-moe"); ap.add_argument("--port", type=port_arg, default=8080)
    ap.add_argument("--llama-server", default=default_llama_server())
    ap.add_argument("--load-method", default="auto", choices=["auto", "preload", "path"])
    ap.add_argument("--gpu-cache", default=""); ap.add_argument("--gpu-margin", type=float); ap.add_argument("--ub", default="auto")
    ap.add_argument("--fast", nargs="?", const="1", choices=["1", "2", "kv", "fewer"]); ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--leave-room", action="store_true", default=os.environ.get("MOE_CACHE_LEAVE_ROOM", "0") not in ("", "0"))   # I use this PC too
    ap.add_argument("--long-prompt", action="store_true")      # long-prompt mode (v0.3.8): -ub 4096 + --fast=kv when the memory plan allows; since 2026-11-08 also the DEFAULT (see kv_stage); the flag asks for it at any context
    ap.add_argument("--kv-4bit", dest="kv_4bit", action="store_true")      # opt in to the 4-bit KV steps (K q8_0 / V q4_0, then q4_0 / q4_0) of the dense ladder; off by default since 2026-11-20 (owner)
    ap.add_argument("--no-start-check", "--no-probe", dest="no_probe", action="store_true")           # ENGINE-1617: no start check (one greedy 8-token request after /health; --no-probe is the first name)
    ap.add_argument("--no-long-prompt", action="store_true")   # opt out of the default long-prompt mode: -ub 2048 and the f16 KV cache, as before v0.3.8
    ap.add_argument("--retune", action="store_true")    # LAUNCHER-994: measure the candidate plans again and replace the stored auto-tune pick (bin/moe_cache_autotune.py)
    ap.add_argument("--exact", action="store_true")     # keep the f16 KV cache at 128k+ (default there is --fast=kv, owner 2026-10-30)
    ap.add_argument("--no-ecores", action="store_true"); ap.add_argument("--no-pin", action="store_true"); ap.add_argument("--allow-sleep", action="store_true")
    ap.add_argument("--open", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpu-plan", action="store_true")      # LAUNCHER-1954: print the planned GPU memory per part (weights, KV, compute buffers, pinned, others) with the plan
    ap.add_argument("--kv-pool", type=gb_arg, metavar="GIB")      # LAUNCHER-1954: hard floor for the KV cache in GiB: a plan that keeps less is refused (--dry-run exits 1)
    ap.add_argument("--always-plugin", action="store_true")
    ap.add_argument("--mmproj", metavar="auto|FILE")        # PROTOTYPE (MM6): pass a vision projector and count it in the plan; default off
    ap.add_argument("--cpu-only", action="store_true", help="run on the CPU only: --device none and -ngl 0 (also chosen by itself when llama-server lists no GPU)")
    ap.add_argument("--auto-fit", action="store_true")      # MM6: a dense model gets no -ngl 99, so llama.cpp's --fit places the layers; since the dense route (LAUNCHER-732) this is the default for dense models
    ap.add_argument("--cpu-gpu-split", nargs="?", const="auto", default=None, metavar="auto|FRACTION")   # DECODE-917 (patch 0091): the GPU also computes part of the rows of the RAM-held FFN weights (opt-in, CUDA or Vulkan)
    # ENGINE-1873 P9a: the L3 engine paths, opt-in and not measured (each stays off until its PC A B B A passes, owner E-499). Hidden from the usage text
    # (argparse.SUPPRESS) so the plan goldens stay byte-identical; docs/reference/configuration.md lists them. --exact refuses them (l3_engine_env).
    for _f, _d in (("--l3-hot", "l3_hot"), ("--l3-nta", "l3_nta"), ("--l3-pf", "l3_pf"), ("--l3-cat", "l3_cat"), ("--large-pages", "large_pages"), ("--ccd-wa", "ccd_wa")):
        ap.add_argument(_f, dest=_d, action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--head-cpu", action="store_true")       # LAUNCHER-1067 / 1889: on by default; asked = the head moves whenever a dense plan does not fit (MOE_CACHE_HEAD_CPU=1)
    ap.add_argument("--no-head-cpu", action="store_true")    # LAUNCHER-1067: wins over --head-cpu and MOE_CACHE_HEAD_CPU
    ap.add_argument("--no-ffn-ram", action="store_true")    # dense models bigger than the GPU: no FFN-weights-in-RAM plan (-ot), llama.cpp's --fit layer split instead
    ap.add_argument("--no-auto-fit", action="store_true")   # dense models: go back to the blind -ngl 99
    ap.add_argument("--no-commit-check", action="store_true")    # LAUNCHER-991: start although the estimate says Windows' free commit is too small (see commit_stage)
    ap.add_argument("--share-ram", action="store_true")     # MULTIMODEL-003: the check below is on by default now; the flag only adds the "none running" line
    ap.add_argument("--no-share-ram", action="store_true")  # MULTIMODEL-003: do not count the RAM other llama-servers hold (this server keeps its full budget)
    ap.add_argument("--peers", action="store_true")         # PROTOTYPE (N2/MM2): servers started with this share one memory cap at run time through a folder of small files; default off
    ap.add_argument("--multi-gpu", action="store_true")     # PROTOTYPE: plan for 2+ GPUs (planner/multigpu.py); default off
    ap.add_argument("--no-mg-drop", action="store_true", help="with --multi-gpu: use every card (the default also leaves out a much slower card when the bandwidth model says it slows decode; --exact keeps every card too)")
    ap.add_argument("--lan", action="store_true")           # SERVER-016: listen on this PC's home-network address, API key forced (bin/moe_cache_lan.py, docs/guides/lan-access.md)
    ap.add_argument("--lan-address", default=None)          # with --lan: which private address of this PC (default: the first one found)
    ap.add_argument("--allow-public", action="store_true")  # lets --host / --lan listen on a public (internet) address; off by default
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--no-deep-checkpoints", dest="no_deep_ckpt", action="store_true")     # SERVER-1743: llama-server's own checkpoint spacing
    ap.add_argument("--no-ckpt-reserve", dest="no_ckpt_reserve", action="store_true")      # LAUNCHER-1650: agent mode keeps 1 GiB, not the checkpoints' size
    ap.add_argument("--cache-policy", dest="cache_policy", choices=["lru", "classlru"], default=None)      # CACHE-1874: the plugin RAM cache's eviction rule (opt-in classlru)
    for _fl, (_dest, _env, _val) in FEATURE_OFF_FLAGS.items():          # rule 6: every speed feature has its own off flag (the old environment switch still works)
        ap.add_argument(_fl, dest=_dest, action="store_true")
    ap.add_argument("--no-floor", dest="no_floor", action="store_true")      # LAUNCHER-1646: do not hold the plan to plain llama.cpp's own plan
    ap.add_argument("--agent", action="store_true"); ap.add_argument("--no-warm", action="store_true"); ap.add_argument("--no-starter", action="store_true"); ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"))
    ap.add_argument("--mtp", action="store_true", default=None); ap.add_argument("--no-mtp", dest="mtp", action="store_false")
    ap.add_argument("--ngram", action="store_true", default=None); ap.add_argument("--no-ngram", dest="ngram", action="store_false")      # DECODE-1612: prompt n-gram drafting
    ap.add_argument("--no-sampling-defaults", action="store_true")
    ap.add_argument("--no-vram-watch", action="store_true"); ap.add_argument("--no-stall-watch", action="store_true")      # LAUNCHER-1744: the GPU spill watch (Windows) and the stall heartbeat, both warn only
    ap.add_argument("--no-handover", action="store_true")      # DEFAULTS-1613 rule 6: the hand-over's own off flag (same as MOE_CACHE_HANDOVER=0)
    ap.add_argument("--no-vk-pipeline-cache", action="store_true")      # PATCH-1648: keep the Vulkan pipeline cache (patch 0110, on by default where the kit has it) off
    ap.add_argument("--preset", choices=["exact", "fast", "max"], default=None)      # LAUNCHER-1770: exact = --exact, fast = the default, max = every gated accelerator (bin/moe_cache_preset.py)
    ap.add_argument("--approx", choices=["exact", "safe", "careful", "aggressive"], default=None)      # QUALITY-970: opt-in tiers that change answers (bin/moe_cache_approx.py); off by default
    ap.add_argument("--approx-off", action="append", default=[], metavar="MODE"); ap.add_argument("--approx-unverified", action="store_true"); ap.add_argument("--no-approx-canary", action="store_true")
    ap.add_argument("--spec-draft-n-max", type=int, default=None, metavar="N")        # LAUNCHER-1565: the MTP / draft length, a launcher flag too (it used to need `-- --spec-draft-n-max N`); merged into the llama-server flags below
    ap.add_argument("--print-systemd", action="store_true")  # SERVER-005: print docs/reference/moe-cache-server.service filled with this command line and the memory limits, and exit
    ap.add_argument("--plan-file", metavar="PATH", help=argparse.SUPPRESS)           # write the plan file (every setting, its source and reason) there; a real start writes it to <cache>/plans/port-PORT.json
    ap.add_argument("--plan-json", action="store_true")      # print the launch plan as JSON (argv, environment, reasons, warnings) and exit; nothing is started
    return ap


def parse_server(argv):
    """-> (options, arguments for llama-server after --, the launcher's own argument list): the command line of `njae server`."""
    ap = server_parser()
    extra = []
    if "--" in argv:
        i = argv.index("--"); argv, extra = argv[:i], split_equals_flags(argv[i + 1:])
    # critic R1 on 56784b9e: argparse reads a short flag glued to -h (llama-server's -hf / -hfr / -hff) as "-h -f": the launcher printed its own
    # help and exited 0, and the flag never reached the hint below. Such a word is not a launcher option: it is refused with the hint like any other
    for i, x in enumerate(argv):
        if re.match(r"^-h[A-Za-z]", x) and x.split("=", 1)[0] not in ap._option_string_actions:
            bad = [x] + ([argv[i + 1]] if i + 1 < len(argv) and not argv[i + 1].startswith("-") else [])
            ap.error(unknown_args_message(bad, options=ap._option_string_actions, tool_flags=binary_flags(_arg_value(argv, "--llama-server") or default_llama_server())))
    a, unknown = ap.parse_known_args(fast_levels_only(argv))
    WATCH_OFF[:] = [f for f, on in (("--no-vram-watch", a.no_vram_watch), ("--no-stall-watch", a.no_stall_watch)) if on]       # LAUNCHER-1744
    # LAUNCHER-1813 (rule 8): a switch given both on and off; the lines are printed once, by server(), for the user's own command line (critic 2baa32c4 F1/F2:
    # the re-plans parse again, some with a switch the launcher added); abbreviations are resolved as argparse resolved them (N1)
    a.switch_conflicts = switch_conflicts([_resolve_opt(t, ap._option_string_actions) for t in fast_levels_only(argv)])
    if unknown:
        ap.error(unknown_args_message(unknown, options=ap._option_string_actions,
                                      tool_flags=binary_flags(a.llama_server) if any(str(x).startswith("-") for x in unknown) else None))
    if a.spec_draft_n_max is not None:
        if a.spec_draft_n_max < 1:
            raise SystemExit("--spec-draft-n-max needs a number of 1 or more (the draft length, tokens guessed per step)")
        if arg_after(extra, "--spec-draft-n-max") is None and not any(str(x).startswith("--spec-draft-n-max=") for x in extra):
            extra = extra + ["--spec-draft-n-max", str(a.spec_draft_n_max)]
        elif arg_after(extra, "--spec-draft-n-max") != str(a.spec_draft_n_max):
            raise SystemExit(f"--spec-draft-n-max {a.spec_draft_n_max} and the one after -- differ: give one")
    if a.preset:          # LAUNCHER-1770: one preset, no silent winner over the switches it stands for
        if a.approx or a.approx_off or a.approx_unverified or (a.exact and a.preset != "exact"):
            raise SystemExit(f"--preset {a.preset} does not go with " + ("--exact" if a.exact else "--approx / --approx-off / --approx-unverified") + ": the preset sets those itself; give one")
        if a.preset == "max" and a.stock:      # critic a184d6ea N4: said --approx, which the user never typed
            raise SystemExit("--preset max does not go with --stock: its speed-ups need the plugin (--preset exact gives plain llama.cpp's output)")
        if a.preset == "exact":
            a.exact = True
    for _fl, (_dest, _env, _val) in FEATURE_OFF_FLAGS.items():
        if getattr(a, _dest, False):
            os.environ[_env] = _val          # the flag is the environment switch the feature already reads (one code path for both)
    HANDOVER_FLAG_OFF[0] = bool(getattr(a, "no_handover", False))      # DEFAULTS-1613: read by handover_switch (phase A and B)
    return a, extra, argv


# (on, off, what, winner): winner "last" = one argparse dest, the last one typed wins; else the switch the launcher's own rule keeps (critic 2baa32c4 N2:
# --auto-fit is read first (moe_cache.py auto-fit stage), --no-long-prompt and --no-share-ram are each checked before their on switch)
SWITCH_PAIRS = (("--mtp", "--no-mtp", "MTP drafting", "last"), ("--ngram", "--no-ngram", "n-gram drafting", "last"),
                ("--auto-fit", "--no-auto-fit", "auto-fit for a dense model", "--auto-fit"),
                ("--long-prompt", "--no-long-prompt", "long-prompt mode", "--no-long-prompt"),
                ("--share-ram", "--no-share-ram", "the other-servers RAM check", "--no-share-ram"),
                ("--head-cpu", "--no-head-cpu", "the output head in host RAM", "--no-head-cpu"))


def _resolve_opt(t, options):
    """An abbreviated option (--ngr) as argparse reads it: the one option it is a unique prefix of; else the token itself."""
    if not t.startswith("--") or t in options:
        return t
    hits = [o for o in options if o.startswith(t.split("=", 1)[0])]
    return hits[0] if len(hits) == 1 else t


def switch_conflicts(argv):
    """LAUNCHER-1813: one line per switch given both on and off (--ngram ... --no-ngram), naming the one that wins and the rule: the last typed for a pair that
    shares one argparse dest, else the launcher's fixed rule. Only the launcher's own arguments count (argv is what comes before `--`); found by a test spec
    that appended --no-ngram after --ngram (DEFAULTS-1761 PC VOID)."""
    out = []
    for on, off, what, rule in SWITCH_PAIRS:
        seen = [t for t in argv if t in (on, off)]
        if on in seen and off in seen:
            win = seen[-1] if rule == "last" else rule
            why = f"the last one ({win}) wins" if rule == "last" else f"{win} wins (whatever the order)"
            out.append(f"njae: both {on} and {off} given: {why}, so {what} is {'on' if win == on else 'off'}")
    return out


# Rule 6 (owner 12-21 "Yes, all ON"): every built speed feature is ON for users where its own check passes, prints one line at start and has its own off flag;
# --exact turns all of them off. tests/default_plan_features_test.py reads this list: a *_DEFAULT_ON constant that is not here, a feature without a CLI off
# flag or without its start line in this file, or a plan that prints a feature's ON line under its off flag or --exact, fails CI.
#   name: what it is; const: its *_DEFAULT_ON switch (None: decided per model or machine); flag: its own off flag; on: the start line when it is on (regex
#   on one "moe-cache: ..." line); env: the old environment switch the flag sets (None: the flag is read directly)
FEATURE_OFF_FLAGS = {          # flag -> (argparse dest, the environment switch the feature reads, its off value)
    "--no-loop-compact": ("no_loop_compact", "MOE_CACHE_LOOP_UB", "dense"),
    "--no-dense-margin": ("no_dense_margin", "MOE_CACHE_DENSE_SPILL_MARGIN", "0"),
    "--no-autotune": ("no_autotune", "MOE_CACHE_NO_AUTOTUNE", "1"),
}
SPEED_FEATURES = (
    {"name": "MTP drafting", "const": None, "flag": "--no-mtp", "on": r"^njae: MTP on:"},      # the decision line; "MTP on by the per-machine forecast" / "MTP on (dense): ..." are notes beside it
    {"name": "n-gram drafting", "const": "NGRAM_DEFAULT_ON", "flag": "--no-ngram", "on": r"^njae: n-gram drafting on\b"},
    {"name": "hand-over (decode graphs handed to the plugin)", "const": "HANDOVER_DEFAULT_ON", "flag": "--no-handover", "on": r"^njae: hand-over ON\b"},
    {"name": "looped-model compact bias", "const": "LOOP_COMPACT_DEFAULT_ON", "flag": "--no-loop-compact", "on": r"^njae: micro-batch -ub \d+ for the looped model \(source: (?:compact-bias default|the compact-bias micro-batch|MOE_CACHE_LOOP_UB=compact)"},
    {"name": "dense spill margin", "const": "DENSE_MARGIN_DEFAULT_ON", "flag": "--no-dense-margin", "on": r"^njae: dense model at \d+k: the plan needs .* so llama\.cpp would place everything"},
    {"name": "never-slower floor", "const": "FLOOR_DEFAULT_ON", "flag": "--no-floor", "on": r"^njae: floor: placement, -ub and KV at least llama\.cpp's own plan"},
    {"name": "long-prompt mode (-ub 4096)", "const": None, "flag": "--no-long-prompt", "on": r"^njae: long-prompt mode \(the default"},
    {"name": "auto-tune", "const": None, "flag": "--no-autotune", "on": r"^njae: auto-tune: (?:first start for this model|--retune: measuring again|cached result\b)"},
    {"name": "pinning to the performance cores", "const": None, "flag": "--no-pin", "on": r"^njae: hybrid CPU(?:, dense model)?: (?:pinning llama-server threads|\d+ decode threads)"},
    {"name": "expert executor on efficiency cores", "const": None, "flag": "--no-ecores", "on": r"^njae: expert executor will also use \d+ efficiency cores"},
)


FAST_LEVELS = ("1", "2", "kv", "fewer")


def fast_levels_only(argv):
    """LAUNCHER-004: a bare `--fast` followed by anything that is not a level (1, 2, kv, fewer) means level 1: `--fast model.gguf` must not read the path as the level."""
    return ["--fast=1" if t == "--fast" and (i + 1 >= len(argv) or argv[i + 1] not in FAST_LEVELS) else t for i, t in enumerate(argv)]


SYSTEMD_TEMPLATE = os.path.join(HERE, "docs", "reference", "moe-cache-server.service")


def unit_word(w):
    """One word of a systemd ExecStart= line: double-quoted when it has a space or a quote, \\ and \" escaped, % and $ doubled (systemd expands both)."""
    w = str(w).replace("%", "%%").replace("$", "$$")
    return '"' + w.replace("\\", "\\\\").replace('"', '\\"') + '"' if re.search(r"[\s\"'\\;]", w) else w


def systemd_unit(a, extra, argv, template=None):
    """SERVER-005: the text of docs/reference/moe-cache-server.service with this launcher's paths and this command line in ExecStart (absolute model, llama-server and
    launcher paths, because a user unit has no shell PATH), and MemoryMax / MemoryHigh from --ram, else the launcher's own memory cap (MemoryHigh 8 % below
    it). The API key never goes into the unit (a unit file is readable); returns (text, notes)."""
    notes = []
    text = template if template is not None else open(SYSTEMD_TEMPLATE, encoding="utf-8").read()
    args, i = [], 0
    while i < len(argv):
        t = argv[i]
        if t == "--print-systemd":
            pass
        elif t == "--api-key":
            i += 1
            notes.append("--api-key left out of the unit (it would be readable there): put LLAMA_API_KEY=... in a file and add EnvironmentFile=%h/.config/moe-cache/key.env, "
                         "or use the stored key (python3 bin/moe_cache.py key)")
        elif t.startswith("--api-key="):
            notes.append("--api-key left out of the unit (it would be readable there): use EnvironmentFile= or the stored key (python3 bin/moe_cache.py key)")
        else:
            args.append(os.path.abspath(t) if (a.model and t == a.model) else t)
        i += 1
    if extra and "--" not in args:
        args += ["--"] + extra
    if not any(x == "--llama-server" or x.startswith("--llama-server=") for x in args):
        ls = shutil.which(a.llama_server) or a.llama_server
        if os.path.isabs(ls):
            args = args[:1] + ["--llama-server", ls] + args[1:] if args and not args[0].startswith("-") else ["--llama-server", ls] + args
        else:
            notes.append("llama-server was not found: add --llama-server /full/path to the ExecStart line")
    exe = os.path.join(HERE, "bin", "moe-cache-server")
    lines = ["ExecStart=" + " ".join(unit_word(x) for x in [exe] + args)]
    cap = float(a.ram) * 1e9 if a.ram else mem_cap()
    if cap:
        gib = cap / 2**30
        mx = max(1, int(gib + 0.999))
        hi = max(1, int(gib * 0.92))
        lines += [f"MemoryHigh={min(hi, mx)}G", f"MemoryMax={mx}G"]
        notes.append(f"MemoryMax={mx}G is " + (f"--ram {a.ram} GB" if a.ram else "the launcher's memory cap for this machine") + f"; MemoryHigh={min(hi, mx)}G makes the kernel reclaim first; "
                     "njae sizes its cache below the smaller of the two")
    out = []
    for l in text.splitlines():
        if l.startswith("ExecStart="):
            out.append(lines[0])
        elif l.startswith("MemoryHigh=") and len(lines) == 3:
            out.append(lines[1])
        elif l.startswith("MemoryMax=") and len(lines) == 3:
            out.append(lines[2])
        elif l.startswith("# EDIT 1:"):
            out.append("# Generated by njae-server --print-systemd from your command line: the paths are absolute. Check the model and options.")
        elif l.startswith("# EDIT 2:") and len(lines) == 3:
            out.append("# The memory the server may use in total (see the note printed with this unit). MemoryMax is the hard stop, MemoryHigh makes the kernel reclaim first")
        else:
            out.append(l)
    return "\n".join(out) + "\n", notes


def my_child_pids():
    """Linux: the pids whose parent is this process (read from /proc). Windows and other systems: []."""
    out = []
    if not sys.platform.startswith("linux"):
        return out
    me = os.getpid()
    try:
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat", "rb") as f:
                    st = f.read()
                if int(st[st.rindex(b")") + 2:].split()[1]) == me:       # field 4 after the command name = ppid
                    out.append(int(d))
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        pass
    return out


def kill_my_children(grace=2.0):
    """SERVER-1375 / TEST-1439 (R22): a SIGTERM while the launcher is still in its setup used to end it at once and leave the probe it was waiting on (llama-server --version
    / --list-devices) running to its own time limit. The launcher's own children (and their groups) get SIGTERM first (critic 644ebfd7 L4: a server that was just started can
    shut down cleanly and write what it learned), and SIGKILL after `grace` seconds for any that is still there. Linux only: Windows has no /proc; there the launcher is tied to
    its children with a job object instead (tie_setup_children_to_launcher_windows). Returns the pids it signalled."""
    pids = my_child_pids()
    mine = os.getpgid(os.getpid())
    groups = {}
    for pid in pids:
        try:
            groups[pid] = os.getpgid(pid)
        except OSError:
            pass
    def send(pid, sig):
        try:
            g = groups.get(pid)
            os.killpg(g, sig) if g is not None and g != mine else os.kill(pid, sig)
        except (OSError, ProcessLookupError):
            pass
    for pid in pids:
        send(pid, signal.SIGTERM)
    end = time.time() + grace
    left = set(pids)
    while left and time.time() < end:
        for pid in list(left):
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
                if done:
                    left.discard(pid)
            except OSError:
                left.discard(pid)          # reaped elsewhere (the Popen object): gone
        if left:
            time.sleep(0.05)
    for pid in left:
        send(pid, signal.SIGKILL)
    for g in {g for g in groups.values() if g != mine}:       # critic 2aed5a88 L-e: members of a child's group that ignored TERM are killed even when the leader is already gone
        try:
            os.killpg(g, signal.SIGKILL)
        except OSError:
            pass
    return pids


_SETUP_JOB = None
_SETUP_JOB_STATE = {}


def tie_setup_children_to_launcher_windows(k32=None):
    """SERVER-1375 / TEST-1439, the Windows half (R22): the probes of the setup stages (llama-server --version / --list-devices) are children of the launcher; when the
    launcher is killed (task manager, a closed window, a script's TerminateProcess) they used to run on to their own time limit. The launcher puts ITSELF into a job object
    with KILL_ON_JOB_CLOSE: every child it starts afterwards is born inside that job, and when the launcher ends by any means the last handle closes and Windows kills them.
    The flag is cleared again when setup ends (release_setup_job_windows): a browser started by --open must outlive the launcher. A launcher already inside another job
    (Windows 8 and later nest jobs) keeps that job too. Not Windows: returns False silently. When Windows refuses (a parent job that forbids nesting or breakaway, no
    rights) it prints ONE line and returns False, the launch goes on (the probes then keep their time limit, as before). `k32` = a stand-in for ctypes.windll.kernel32 (tests).
    Every handle goes through wintypes.HANDLE with argtypes set: a bare Python int is converted to a 32-bit C long on Windows and the pseudo-handle -1 of GetCurrentProcess
    overflows it (critic 644ebfd7 H2)."""
    global _SETUP_JOB
    if _SETUP_JOB is not None:
        return True
    if k32 is None and sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
        class IOC(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class EXT(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("Io", IOC), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        k32 = k32 or ctypes.windll.kernel32
        H = wintypes.HANDLE
        k32.CreateJobObjectW.restype = H
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.GetCurrentProcess.restype = H
        k32.GetCurrentProcess.argtypes = []
        k32.SetInformationJobObject.argtypes = [H, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [H, H]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [H]
        job = k32.CreateJobObjectW(None, None)
        info = EXT()
        info.Basic.LimitFlags = 0x2000           # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if job and k32.SetInformationJobObject(H(job), 9, ctypes.byref(info), ctypes.sizeof(info)) and \
                k32.AssignProcessToJobObject(H(job), H(k32.GetCurrentProcess())):
            _SETUP_JOB = job            # kept open for the launcher's life (the handle closes when it ends)
            _SETUP_JOB_STATE.update(k32=k32, info=info, H=H, ctypes=ctypes)
            return True
        if job:
            k32.CloseHandle(H(job))
        why = "Windows refused the job object"
    except Exception as e:
        why = f"{type(e).__name__}: {e}"
    say(f"njae: note: the launcher could not tie its setup checks to itself ({why}); if it is killed during setup, a llama-server check may run on to its own time limit", err=True)
    return False


def release_setup_job_windows():
    """Setup is over: the launcher's own job no longer kills on close (a browser opened by --open, or anything else the launcher starts later, outlives it; llama-server has its
    own job from _kill_with_parent_windows). Returns True when the flag was cleared, False when there was nothing to clear. When the launcher is tied but Windows refuses to
    clear the flag it prints ONE line (a browser opened by --open would then end with the launcher) and returns False."""
    st = _SETUP_JOB_STATE
    if _SETUP_JOB is None or not st:
        return False
    try:
        st["info"].Basic.LimitFlags = 0
        if st["k32"].SetInformationJobObject(st["H"](_SETUP_JOB), 9, st["ctypes"].byref(st["info"]), st["ctypes"].sizeof(st["info"])):
            return True
        why = "Windows refused"
    except Exception as e:
        why = f"{type(e).__name__}: {e}"
    say(f"njae: note: the launcher could not release its setup job ({why}): a browser opened by --open will end with the launcher", err=True)
    return False


def install_setup_sigterm(a=None):
    """The SIGTERM handler for the launcher's setup stages (before the server is started and run_child installs its own): kill the probe children, then end by the signal
    as before (default action, return code -15). Windows: no signal; on a real start the launcher is tied to its children with a job object instead (not for --dry-run,
    --plan-json or --print-systemd, which start nothing)."""
    if WINDOWS:
        if a is None or a.dry_run or a.plan_json or a.print_systemd:
            return False
        return tie_setup_children_to_launcher_windows()
    if threading.current_thread() is not threading.main_thread():
        return False
    def on_term(signum, frame):
        kill_my_children()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
    signal.signal(signal.SIGTERM, on_term)
    return True


def server(argv):
    full_argv = list(argv)
    a, extra, argv = parse_server(argv)
    for line in getattr(a, "switch_conflicts", []):       # LAUNCHER-1813: the user's own command line, once (never from a re-plan's parse)
        print(line, file=sys.stderr)
    install_setup_sigterm(a)         # SERVER-1375 / TEST-1439: a SIGTERM during setup also ends the probe child; run_child replaces it once the server runs
    if a.print_systemd:
        if not a.model:
            raise SystemExit("--print-systemd needs the model: njae-server /path/MODEL.gguf --agent --print-systemd")
        try:
            unit, notes = systemd_unit(a, extra, argv)
        except OSError as e:
            raise SystemExit(f"--print-systemd: the template {SYSTEMD_TEMPLATE} cannot be read ({e})")
        sys.stdout.write(unit)
        for n in notes:
            say("njae: " + n, err=True)
        return 0
    ex_ = [str(x) for x in (extra or [])]
    for i_, x_ in enumerate(ex_):          # LAUNCHER-1521 L2 (R22): llama.cpp's -fa takes on|off|auto; a bare -fa makes llama-server refuse to start, and said nothing here before
        if x_ in ("-fa", "--flash-attn") and (i_ + 1 >= len(ex_) or ex_[i_ + 1].startswith("-")):
            say("njae: warning: your -fa has no value (on, off or auto): llama-server will refuse to start with it", err=True)
            break
    a.autotune_probe = not (a.dry_run or a.plan_json)       # LAUNCHER-994: only a real start measures; everything that just describes the launch reads the stored pick
    plan = launch_plan(a, extra, argv, quiet=a.plan_json)
    if a.autotune_probe:
        plan = settle_first_start(plan, lambda: _replan_from_stored(full_argv, plan.machine))        # LAUNCHER-1323
    if plan.commit_refusal and not a.dry_run and not a.plan_json:
        raise SystemExit(plan.commit_refusal)       # LAUNCHER-991: before anything loads a model, the --approx canary included
    if a.max_ram and not a.plan_json:
        os.environ["MOE_CACHE_MAX_RAM_GB"] = a.max_ram     # this process is the launch: its later memory decisions (OOM retry, warm-keeper threads) keep the cap
    if (a.dry_run or a.plan_json) and getattr(a, "preset", None):       # LAUNCHER-1770: the knob diff against the stock plan, only with --preset (a plain dry run says what it always said)
        import moe_cache_preset as mp
        for line in mp.stock_diff(a.preset, plan, full_argv, parse_server, launch_plan):
            plan.notes.append((line, False))          # in the plan's dry_run_lines too: --plan-json shows what --dry-run says
            if a.dry_run:
                say(line)
    if a.dry_run or a.plan_json:
        plan_file_stage(a, plan)
    if a.plan_json:
        print(json.dumps(plan.to_dict(), indent=1))
        return 0
    if WINDOWS and not a.dry_run:
        win_console_no_quickedit()                    # WINDOWS-023: a stray click in this window must not freeze the server pipe
    argv_final = list(full_argv)           # the arguments the final plan is made from (the start check's -ub 2048 re-plan starts from them)
    if getattr(a, "approx_info", None) and not a.dry_run:
        final = approx_canary(plan)
        if final and final != a.approx:
            argv_full = list(full_argv)
            import moe_cache_preset as mp_
            i = mp_.approx_index(argv_full)        # Codex cfc5c2fa #10: the launcher's own --approx, never a word forwarded after "--"
            if i is None and getattr(a, "preset", None) == "max":      # LAUNCHER-1770: --preset max has no --approx to step down; the stepped-down tier replaces the preset
                import moe_cache_approx as ax_
                argv_full = mp_.canary_argv(argv_full, final, a.approx_off or [], ax_.TIERS); i = mp_.approx_index(argv_full)   # its --approx=TIER sits before any "--"
            if i is not None:
                argv_full[i:i + (1 if "=" in argv_full[i] else 2)] = [f"--approx={final}"]
                a2, extra2, argv2 = parse_server(argv_full)
                a2.autotune_probe = getattr(a, "autotune_probe", False)       # LAUNCHER-1234 row 19: the stepped-down plan is tuned like the first one
                plan = launch_plan(a2, extra2, argv2)
                argv_final = argv_full
                if getattr(a2, "approx_info", None):
                    a2.approx_info["canary"] = f"stepped down from {a.approx} to {final}"
    try:
        if start_check_known_bad(a, plan):         # ENGINE-1617 N4: an earlier start with this plan answered with garbage: plan it again as --ub 2048 (the launcher's own plan for 2048)
            a2, extra2, argv2 = parse_server(_with_ub_2048(argv_final))
            a2.autotune_probe = getattr(a, "autotune_probe", False)
            say("njae: start check: an earlier start with these settings (-ub 4096, the long-prompt mode) answered a plain request with garbage: planning this start at -ub 2048 (a changed model file, server build or plugin is checked at 4096 again)")
            plan = launch_plan(a2, extra2, argv2)
            a2._ub2048_replan = True
            a = a2
    except SystemExit:
        raise
    except Exception as e:           # never block a start by the check's own re-plan: the 4096 plan stays and the check runs as usual
        say(f"njae: start check: could not plan at -ub 2048 ({type(e).__name__}: {e}); the plan stays", err=True)
    try:
        if start_check_mtp_bad(a, plan):         # DEFAULTS-1613: an earlier start with this plan answered wrongly with MTP on and right without it: plan it again without MTP
            argv_m = _with_no_mtp(_with_ub_2048(argv_final) if getattr(a, "_ub2048_replan", False) else argv_final)
            a2, extra2, argv2 = parse_server(argv_m)
            a2.autotune_probe = getattr(a, "autotune_probe", False)
            say("njae: start check: an earlier start with these settings answered a plain request wrongly with MTP on and rightly without it: this start runs without MTP "
                "(a changed model file, server build or plugin is checked with MTP again; --mtp turns it on anyway)")
            plan = launch_plan(a2, extra2, argv2)
            a = a2
            argv_final = argv_m              # the -ub 2048 restart keeps MTP off too
    except SystemExit:
        raise
    except Exception as e:
        say(f"njae: start check: could not plan without MTP ({type(e).__name__}: {e}); the plan stays", err=True)
    if not a.dry_run:
        plan_file_stage(a, plan)                      # the final plan (after the canary), and not over the file of a server that already holds the port
    plan.a.start_check_replan = make_replan_2048(argv_final, plan)
    return run_launch_plan(plan)


def make_replan_2048(full_argv, plan):
    """ENGINE-1617: the start check's one restart at -ub 2048 plans again (placement for the smaller compute buffer), without measuring (stored picks).
    ENGINE-1617c L3: --retune is dropped and the first plan's fit-probe budget is shared (no fresh budget). Returns None / (cmd, env) like the hook the start check calls."""
    _fa = list(full_argv)
    def _replan_2048():
        a3, e3, v3 = parse_server(_with_ub_2048(_fa))
        a3.autotune_probe = False
        a3.retune = False
        a3.fit_budget = fit_budget_for(plan.a)
        p3 = launch_plan(a3, e3, v3, machine=plan.machine, quiet=True)
        if p3.commit_refusal:
            return None
        return p3.cmd, child_environ(p3.env + p3.key_env)
    return _replan_2048


def _replan_from_stored(full_argv, machine=None):
    """LAUNCHER-1323: the plan the NEXT start would make: the same arguments planned again from scratch (fresh options, so no state of the first plan leaks), without measuring
    (the auto-tune reads the pick it just stored; --retune is dropped here, it only said "measure", which was just done), quiet (nothing printed twice). machine: the first plan's
    own Machine object (its 60 s device-listing memo may still hold; its free-memory and RAM readings are LIVE and are read again, seconds after the probe servers stopped: why
    settle_first_start ignores the RAM-derived settings and takes a stricter plan only on a bigger measured buffer)."""
    a2, extra2, argv2 = parse_server(list(full_argv))
    a2.autotune_probe = False
    a2.retune = False
    return launch_plan(a2, extra2, argv2, machine=machine, quiet=True)


SETTLE_FLAGS = (("-ub", ("-ub", "--ubatch-size")), ("--n-cpu-moe", ("--n-cpu-moe", "-ncmoe")), ("-np", ("-np", "--parallel")), ("-ctk", ("-ctk", "--cache-type-k")),
                ("-ctv", ("-ctv", "--cache-type-v")), ("--moe-cache-mib", ("--moe-cache-mib",)))


SETTLE_LIVE_ENV = ("MOE_CACHE_RAM_GIB", "MOE_CACHE_MAX_RAM_GB", "MOE_CACHE_PEER_CAP_GIB", "MOE_CACHE_HOST_RESERVE_MIB")      # worked out from the RAM / commit available NOW: they drift between two plans made seconds apart


def _settle_view(cmd, env):
    """(command without the port and the live --cache-ram value, environment without the live RAM readings): what a re-plan has to change to count as a different plan."""
    c, mask = [], False
    for t in cmd:
        c.append("<live>" if mask else t)
        mask = t in ("--port", "--cache-ram")
    return c, sorted((k, v) for k, v in env if k not in SETTLE_LIVE_ENV)


def settle_line(engine, n1, n2):
    """LAUNCHER-1521 (R22; critic 3e6f02eb M1): what runs after a first-start settle changed --n-cpu-moe from n1 to n2 (None = no flag: all experts on the GPU); None when it did not change.
    Only the plugin engine printed "experts of N layers stay on the CPU and are managed by the cache" for the first plan, so only there is a number to correct; the stock engine says it once."""
    if (n1 or 0) == (n2 or 0):
        return None
    what = f"experts of {n2} layers stay on the CPU" if n2 else "all experts fit on the GPU"
    if engine == "plugin":
        return (f"njae: {what}" + (" and are managed by the cache" if n2 else "")
                + (f" (not the {n1} named above: the auto-tune's loads measured this machine)" if n1 else " (the auto-tune's loads measured this machine)"))
    return f"njae: after measuring, {what}" + (f" (the plan first said {n1})" if n1 else "")
