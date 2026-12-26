# The launch plan file: what the launcher decided, and where each value came from

A real start writes `<cache dir>/plans/port-<PORT>.json` and prints a short summary (`--plan-file PATH` writes it elsewhere; `--plan-json` shows the same under `settings`). Every setting the launcher decides has a value, a **source** and one plain line of why. The file only describes the plan; it changes no decision and no command. The file is removed when the launcher ends by a normal stop (Ctrl-C, SIGTERM, or on Windows the control page's or on-demand listener's stop). A launcher that was killed (SIGKILL, or the Windows fallback after 45 s) cannot remove it: the next real start removes any plan file whose launcher no longer runs (the file's `launcher_pid` key; files without it are left alone).

## What the sources mean

| Source | Meaning | Measured on this machine? |
|---|---|---|
| `probe` | read from this machine at start (free GPU memory, the llama-server's help text, the model header) | yes, at start |
| `measured` | a real load or the auto-tune on this machine picked it | yes |
| `constant` | a rule or number of ours, **not** read from your machine; it was measured on our test PCs or laptops only, within the scope the start line names | no: treat it as unmeasured here |
| `user` | your own flag or environment value; it wins over the launcher | not judged |
| `llama` | llama.cpp's own default; the launcher passes nothing | not judged |

A `constant` row is the launcher's answer to "was this measured on a machine like yours?": **no**. The launcher does not refuse such a start (your flags and `--exact` win, and a plan that cannot load fails with its own message); it prints the row so the value is never silent. Refusing unmeasured settings would be a change of defaults, so it is not done.

## The settings

| Setting | What it is |
|---|---|
| `engine` | stock llama-server or the plugin build |
| `context` | the context length (`--ctx`) |
| `kv_type` | KV cache types (K/V) |
| `n_cpu_moe` | expert layers kept on the CPU (MoE models) |
| `ub` | the micro-batch (`-ub`) |
| `ub_runs` | the micro-batch llama.cpp really runs with (the smallest of `-ub` and `-b`, default 512) |
| `b` | the logical batch (`-b`) |
| `slots` | parallel slots (`-np`) |
| `fit_target_mib` | what llama.cpp's `--fit` keeps free on the GPU (`-fitt`, MiB) and where the number came from (yours, `--gpu-margin`, the launcher's default, or the dense spill margin option) |
| `handover` | the scheduler hand-over (`GGML_SCHED_HANDOVER`): `on` with the reason, `off` with the first condition that failed, or yours |
| `handover_cap` | `GGML_SCHED_HANDOVER_MAX_NODES` the hand-over runs with (400 is ours, from two models on our PC) |
| `ngram_spec` | prompt n-gram drafting (`--spec-type ngram-simple`): `on` with the buffers counted in the GPU plan, `off` with the reason, or `user` when your own `--spec-type` decides |
| `threads` | CPU threads and the CPU mask |
| `load_mode` | how the model file is loaded (`--load-mode`) |
| `cache_ram_mib` | llama-server's prompt cache size (`--cache-ram`) |
| `deep_ckpt` | Deep context checkpoints: how many llama-server keeps with `--checkpoint-min-step 0` (0 = off or not applied, and why); only for models with recurrent or window layers. `probe` = fitted to the RAM measured at start, `user` = turned off (`--no-deep-checkpoints`, `MOE_CACHE_DEEP_CKPT=0`, `--exact`) |
| `ckpt_reserve_mib` | RAM kept free for llama-server's context checkpoints (agent mode, and every mode with the deep checkpoints; `--no-ckpt-reserve` or `MOE_CACHE_CKPT_RESERVE=0` turns it off, `--exact` keeps it: a memory safety margin) |
| `mtp` | MTP drafting on or off |
| `offload_min_batch` | stock run with CPU expert layers: batches below this stay on the CPU (`GGML_OP_OFFLOAD_MIN_BATCH`; never set for a dense model) |
| `ram_lock` | the plugin's RAM lock |
| `ram_for_server_gib` | the RAM the server may use (RAM minus a reserve, or `--ram`) |
| `free_gpu_gib` | the free GPU memory the plan was made for |
| `load_record` | whether a stored load record was used |
