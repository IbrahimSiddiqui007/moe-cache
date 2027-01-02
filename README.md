<h1 align="center">njae</h1>
<p align="center"><b>Run Mixture-of-Experts models bigger than your RAM with llama.cpp.</b><br>The experts you use stay in RAM; the rest is read from your SSD.</p>
<p align="center"><sub>njae was called moe-cache before v0.4.0: the <code>moe-cache</code> command and every <code>MOE_CACHE_*</code> setting still work.</sub></p>
<p align="center">
<img alt="status" src="https://img.shields.io/badge/status-v0.4.2-blue">
<img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
<img alt="platform" src="https://img.shields.io/badge/platform-Linux%20%2B%20Windows-lightgrey">
<img alt="llama.cpp" src="https://img.shields.io/badge/llama.cpp-b13565%20(ggml%201.3)%20bundled%2C%20CI%20checked-green">
<a href="https://ko-fi.com/ibrumm"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20this%20project-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

<p align="center"><a href="docs/results/results-current.md"><b>Benchmark card and current results</b></a><br>
<sub>The speed figure shown here for v0.4.1 is Inkling 2 Mini at 64k on our test PC (the <a href="docs/releases/RELEASE_NOTES_v0.4.1.md">release notes</a> list three more models) (Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB RAM, Windows, Vulkan), two runs of one setting, drafting off. Method and caveats: <a href="docs/results/results-current.md">current results</a>.</sub></p>

## How it works

```mermaid
flowchart LR
    SSD[("Model file on your SSD<br/>60-120 GB")] -- "experts the model uses often" --> RAM["RAM cache<br/>(njae)"]
    SSD -. "rare experts, read when needed" .-> LS
    RAM --> LS["llama-server<br/>(plain llama.cpp + GPU)"]
    LS --> YOU["Chat page, OpenAI API,<br/>coding agents"]
```

A MoE model uses only a few experts per token. Plain llama.cpp leaves a file bigger than RAM to the operating system, which keeps dropping weights and reading them again; njae keeps the used experts in RAM and reads only the rest.

## Quick start

**Windows 11** (PowerShell, Python 3.8+, no admin rights):

```powershell
irm https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.ps1 | iex
njae launch    # new terminal: checks this PC, offers a model, starts it
```

**Linux** (Python 3.8+, no root):

```bash
curl -fsSL https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.sh -o install.sh && sh install.sh
njae launch    # new terminal: checks this PC, offers a model, starts it
```

`launch` downloads a model only after you say yes. Then chat at **http://localhost:8080**. For a coding agent: `njae launch --agent`, then `njae connect opencode --write`.

- **Checked download**: the installers always check the SHA256 file; they also check the build attestation when the GitHub CLI `gh` is there and working, and say which check ran. Without `gh` they install on the SHA256 check alone (it finds a damaged download; a release changed by someone with access to it would not be caught, and the output says so); `--require-attestation` (`-RequireAttestation` on Windows) refuses unless the attestation was verified. A check that ran and failed always stops the install.
- **More**: [every install option](docs/guides/install.md) · [agents](docs/guides/agents.md) · desktop flickers during a long prompt? `--gpu-margin GiB` or **Leave room for me** on the control page.

## Is it for you?

| You have | njae? |
|---|---|
| ✅ A MoE model **bigger than your RAM** (e.g. a 76 GB file, 32 GB RAM) and an SSD | **Yes**, this is what it is for |
| ➖ A MoE model that fits in RAM and on your graphics card | Plain llama.cpp is as good or better; the launcher runs it for you |
| ➖ A dense (non-MoE) model | Nothing to cache: the launcher starts plain llama-server |
| ⚠️ Models on a hard disk | Not recommended (not measured on a hard disk) |
| ❌ A Mac | Not supported ([why](docs/guides/faq.md#does-it-run-on-a-mac)) |

## What you get

- 🧠 **A plugin for llama.cpp's `llama-server`**, no fork: the kits bundle the official llama.cpp b13565 plus a small patch set, off unless switched on ([how it is checked](docs/reference/exactness.md#the-kits-patched-llamacpp)).
- 🖥️ **A launcher that plans from your machine**: RAM, GPU and disk measured at start; `--dry-run` prints every pick and where it came from.
- 🎯 **Same math, honest defaults**: with the same settings the plugin answers as plain llama.cpp, with one exception ([known issues](docs/reference/known-issues.md)): Inkling 2 Mini, same meaning, not bit-exact. (On NVIDIA cards with the CUDA backend, the first token's probabilities of a long prompt could differ from plain llama.cpp's in v0.3.10.2; whether the text changed was not checked. Fixed in v0.4.0: checked on one laptop with an NVIDIA card, one run; Vulkan not checked.) Against plain llama.cpp at the same settings the mean KL is 0.0041 (UD-Q2_K_XL, the expert executor on) and 0.0036 (UD-IQ4_XS, which the executor does not run); plain llama.cpp against itself gives 0.000001, and 0.0042-0.0045 when only `-ub` changes (on our test laptop: RTX 4060 Laptop GPU 8 GB, Linux, Vulkan, llama.cpp b13565, quality-gate KL run of 3 windows of 512 tokens at `-b 8 -ub 8`, all experts on the CPU, the long-prompt GPU block off; [details](docs/reference/exactness.md#what-the-same-means)). `--exact` turns our answer-changing defaults off; for a strict match also turn MTP off, set the KV type and fix the layer split and `-ub` on both sides ([exactness](docs/reference/exactness.md)). The defaults are not token-identical (long-prompt mode, model-card sampling, the Inkling plan): [what changes answers](docs/reference/configuration.md#modes-that-change-tokens-on-by-default-when-measured-as-a-win---exact-turns-all-off).
- 💬 **Chat page, OpenAI-compatible API, coding agents** on Windows 11 and Linux. MIT, no account, no telemetry ([privacy](docs/reference/security.md#privacy-what-njae-sends-and-stores)).

<p align="center"><img alt="The control page: chats and the model list with the launcher's reason on the left, a chat in the middle, live numbers and the server command on the right" src="docs/img/gui-3pane-desktop.png" width="860"><br>
<sub>The control page (<code>njae</code>, then <a href="docs/guides/gui.md">the GUI guide</a>). Screenshot of a 1B test model (Granite 3.1 1B-A400M) on a laptop, speed figures blurred: not a speed claim.</sub></p>

## What's new in v0.4.1

- 🧱 **The long-prompt GPU block stays on** where matching plain llama.cpp's placement left it under its minimum room: the planner gives back the fewest GPU expert layers it needs (on our test PC, Inkling 2 Mini UD-IQ4_XS, 64k, drafting off: prompt reading 593 tok/s <!-- claim:2027-01-01_pc_5f737d -->, against 368 on the release kit before this fix, record only).
- 🪟 **Windows fixes**: a dense model's plan far over the GPU room is no longer only warned about, the GPU memory lookup no longer takes another card's figures, and the long-prompt GPU buffer can stay in VRAM where its check passes.
- 🧩 **Split model files** are found and checked part by part; a missing part stops the launch with its name.
- 🔎 **A clearer hand-over message** when the plugin's buffers are on another GPU than llama.cpp's.
- 🛠️ New: `njae migrate` for the rename, `njae bench-pack` for testers, `--gpu-plan` and `--kv-pool`. The full list is in the [release notes](docs/releases/RELEASE_NOTES_v0.4.1.md).

## What's new in v0.4.0

- 🧭 **The floor**: the launcher holds the plugin's plan to plain llama.cpp's placement (plus the room the plugin's long-prompt GPU block needs); `--no-floor` turns it off. Not measured against plain llama.cpp yet: no speed claim rests on it.
- 🛑 **MTP drafting is off by default** (since 2026-12-28, a wrong-output guard: different or stuck answers in our check); `--mtp` turns it on. The scheduler hand-over is on by default only on an AMD RX 9000 series card (RDNA4) on Windows with the normal KV cache.
- 🧩 **Long prompts on a nearly full card** run in token slices when a long-prompt GPU block does not fit its room. The output head of a dense model that does not fit the GPU stays in RAM by default (`--head-cpu`). A far edit in a long conversation is no longer read again from the start on models with recurrent or window layers.
- 🪟 **Windows**: the kit carries its own Python (tested in Windows CI with no Python on the PATH); the launcher stops on Ctrl+Break like on Ctrl+C.
- 📦 **`njae ingest DIR`** converts and quantizes a Hugging Face safetensors folder on the first run and reuses the result.
- 🔧 **Bug fixes**: the first-token probabilities of long prompts on CUDA, per-expert scales (also in v0.3.10.3), the control page, on-demand, the spill watch on machines with more than one GPU, the Windows kit and more. Every row, with its scope, is in the [CHANGELOG](CHANGELOG.md); what is still open is in [known issues](docs/reference/known-issues.md).

This release includes v0.3.10.3 to v0.3.10.6 (v0.3.10.5 was tagged but never published; its change is in the v0.3.10.6 notes): [release notes v0.3.10.6](docs/releases/RELEASE_NOTES_v0.3.10.6.md), [v0.3.10.4](docs/releases/RELEASE_NOTES_v0.3.10.4.md), [v0.3.10.3](docs/releases/RELEASE_NOTES_v0.3.10.3.md) · [CHANGELOG](CHANGELOG.md)

## Results

| Inkling 2 Mini UD-IQ4_XS, 64k, long conversation script (46 turns), drafting off | v0.4.1 kit 4748678e | |
|---|---|---|
| Prompt reading | 593 tok/s | on our test PC, mean of two runs (605 and 581) <!-- claim:2027-01-01_pc_5f737d --> |
| Answering (decode) | 43.0 tok/s | on our test PC, the same two runs (43.4 and 42.6), first token of each answer left out <!-- claim:2027-01-01_pc_5f737d --> |
| Peak RAM / GPU memory | 9.9 / 13.0 GiB | same runs: process RAM peaks of 10106 and 10099 MiB, GPU memory peaks of 13284 and 13292 MiB (record only, no claim cell) |

These figures are with drafting off: our own speed tests run without it. Where drafting is on for you, it adds more on top. In v0.4.1 it is on by default only for dense, non-recurrent models (prompt n-gram drafting). MTP drafting stays off by default (a wrong-output guard), so a MoE model such as Inkling 2 Mini runs without drafting unless you pass `--ngram` or `--mtp`; neither was measured in these runs. No figure against the release before or against plain llama.cpp is claimed in this table; the [release notes](docs/releases/RELEASE_NOTES_v0.4.1.md) have three more models and a same-night check against v0.4.0 (the same speed on Inkling; on Qwen4 faster at 27 CPU layers, with a known issue at 26). On another night the same v0.4.1 kit read Inkling prompts faster than this table shows, with v0.4.0 at the same speed beside it, so these figures move between nights on our test PC. Method and quality: [current results](docs/results/results-current.md) · where it does not help: [known issues](docs/reference/known-issues.md).

## Documentation

| Start here | Reference | When something is off |
|---|---|---|
| [Install](docs/guides/install.md) · [Build from source](docs/guides/build-from-source.md) · [AI-agent setup](docs/guides/ai-setup.md) | [Models](docs/reference/models.md) · [Configuration](docs/reference/configuration.md) · [How it works](docs/reference/how-it-works.md) | [Troubleshooting](docs/guides/troubleshooting.md) · [Known issues](docs/reference/known-issues.md) · [FAQ](docs/guides/faq.md) |
| [Coding agents](docs/guides/agents.md) · [Control page](docs/guides/gui.md) | [Exactness](docs/reference/exactness.md) · [Hardware and limits](docs/reference/platforms.md) · [Results](docs/results/results-current.md) | [Security and privacy](docs/reference/security.md) · [Older releases](https://github.com/IbrahimSiddiqui007/moe-cache/releases) · [All docs](docs/README.md) |

## Support, credits, license

- Built and tested in my spare time on my own machines. If it saves you a RAM upgrade: [Ko-fi](https://ko-fi.com/ibrumm).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml (MIT, Copyright The ggml authors): njae is a plugin for their backend interface and runs their CPU kernels unchanged. `third_party/ggml/` holds their interface headers with their license.
- njae is [MIT](LICENSE). It includes no model weights; models keep their own licenses. Product and model names belong to their holders and are used only to say what was tested.
