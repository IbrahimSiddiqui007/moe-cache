<h1 align="center">njae</h1>
<p align="center"><b>Run Mixture-of-Experts models bigger than your RAM with llama.cpp.</b><br>The experts you use stay in RAM; the rest is read from your SSD.</p>
<p align="center"><sub>njae was called moe-cache before v0.4.0: the <code>moe-cache</code> command and every <code>MOE_CACHE_*</code> setting still work.</sub></p>
<p align="center">
<img alt="status" src="https://img.shields.io/badge/status-v0.3.10.6-blue">
<img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
<img alt="platform" src="https://img.shields.io/badge/platform-Linux%20%2B%20Windows-lightgrey">
<img alt="llama.cpp" src="https://img.shields.io/badge/llama.cpp-b13565%20(ggml%201.3)%20bundled%2C%20CI%20checked-green">
<a href="https://ko-fi.com/ibrumm"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20this%20project-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

<p align="center"><a href="docs/results/results-current.md"><picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/results/benchmark-card-dark.png">
<img alt="Benchmark card: Inkling 2 Mini prompt and decode speed at 64k, v0.3.9.2 against the v0.3.10 release candidate 2ba11ca9, on our test PC; catalogue models with no speed figure claimed" src="docs/results/benchmark-card.png" width="860">
</picture></a><br>
<sub>All figures on our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB RAM, Windows, Vulkan), two runs per arm, a forecast. Method and caveats: <a href="docs/results/results-current.md">current results</a>.</sub></p>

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
- 🎯 **Same math, honest defaults**: with the same settings the plugin answers as plain llama.cpp, with two exceptions ([known issues](docs/reference/known-issues.md)): long prompts on NVIDIA cards in v0.3.10.2, also with `--exact`; and Inkling 2 Mini: same meaning, not bit-exact. Against plain llama.cpp at the same settings the mean KL is 0.0041 (UD-Q2_K_XL, the expert executor on) and 0.0036 (UD-IQ4_XS, which the executor does not run); plain llama.cpp against itself gives 0.000001, and 0.0042-0.0045 when only `-ub` changes (on our test laptop: RTX 4060 Laptop GPU 8 GB, Linux, Vulkan, llama.cpp b13565, quality-gate KL run of 3 windows of 512 tokens at `-b 8 -ub 8`, all experts on the CPU, the long-prompt GPU block off; [details](docs/reference/exactness.md#what-the-same-means); the mean KL 0.0042 in the Inkling table below is another setup, on our test PC at 64k). `--exact` turns our answer-changing defaults off; for a strict match also turn MTP off, set the KV type and fix the layer split and `-ub` on both sides ([exactness](docs/reference/exactness.md)). The defaults are not token-identical (long-prompt mode, model-card sampling, the Inkling plan): [what changes answers](docs/reference/configuration.md#modes-that-change-tokens-on-by-default-when-measured-as-a-win---exact-turns-all-off).
- 💬 **Chat page, OpenAI-compatible API, coding agents** on Windows 11 and Linux. MIT, no account, no telemetry ([privacy](docs/reference/security.md#privacy-what-njae-sends-and-stores)).

<p align="center"><img alt="The control page: chats and the model list with the launcher's reason on the left, a chat in the middle, live numbers and the server command on the right" src="docs/img/gui-3pane-desktop.png" width="860"><br>
<sub>The control page (<code>njae</code>, then <a href="docs/guides/gui.md">the GUI guide</a>). Screenshot of a 1B test model (Granite 3.1 1B-A400M) on a laptop, speed figures blurred: not a speed claim.</sub></p>

## What's new in v0.3.10.x

- 🚀 **Inkling 2 runs on plain llama-server** up to 128k where the plan fits: Inkling 2 Mini read prompts **2.5× faster** at 64k than the release before (drafting off), at a small cost: about 0.26 GiB more peak RAM and 0.7 GiB more GPU memory in the same runs, and answers are not exact (on our test PC, a forecast) <!-- claim:v0310-inkling-mini-64k -->
- 🪟 **Windows**: a lower RAM peak while a model bigger than RAM loads (load only, on our test PC: [figures](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10/docs/releases/RELEASE_NOTES_v0.3.10.md)).
- 🔁 **`update --apply` works again** (tested on Linux; not run on Windows).
- 🔧 **v0.3.10.1 and v0.3.10.2**: fix releases (downloads never replace your files, `--mmproj` checked, plugin GPU-block fixes).
- 🛡️ **v0.3.10.3**: a point fix for wrong answers on models whose experts carry a per-expert scale (for example Inkling 2 Mini). Nothing else changes.

Details: [release notes v0.3.10.3](docs/releases/RELEASE_NOTES_v0.3.10.3.md), [v0.3.10.2](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.2/docs/releases/RELEASE_NOTES_v0.3.10.2.md), [v0.3.10.1](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10.1/docs/releases/RELEASE_NOTES_v0.3.10.1.md), [v0.3.10](https://github.com/IbrahimSiddiqui007/moe-cache/blob/v0.3.10/docs/releases/RELEASE_NOTES_v0.3.10.md) · [CHANGELOG](CHANGELOG.md)

## Results

| Inkling 2 Mini UD-IQ4_XS, 64k, drafting off | previous release (v0.3.9.2) | v0.3.10 (release candidate 2ba11ca9) | |
|---|---|---|---|
| Prompt reading | 305 tok/s | 775 tok/s | on our test PC, A B B A, two runs per arm <!-- claim:v0310-inkling-mini-64k --> |
| Answering (decode) | 35.5 tok/s | 36.0 tok/s | on our test PC, same runs: about the same (+1 %) <!-- claim:v0310-inkling-mini-64k --> |
| Peak RAM / GPU memory | 15.9 / 11.6 GiB | 16.1 / 12.3 GiB | same runs: the cost of the faster prompts; answers are not exact (mean KL 0.0042) <!-- claim:v0310-inkling-mini-64k --> |

These figures are with drafting off: our own speed tests run without it. For users, drafting (MTP and prompt n-gram) is on by default where its check passes, and where it runs it adds more on top of these numbers (not measured in these runs). No other speed figure, and no figure against plain llama.cpp, is claimed in this release. Method and quality (Inkling answers are not exact): [current results](docs/results/results-current.md) · where it does not help: [known issues](docs/reference/known-issues.md).

## Documentation

| Start here | Reference | When something is off |
|---|---|---|
| [Install](docs/guides/install.md) · [Build from source](docs/guides/build-from-source.md) · [AI-agent setup](docs/guides/ai-setup.md) | [Models](docs/reference/models.md) · [Configuration](docs/reference/configuration.md) · [How it works](docs/reference/how-it-works.md) | [Troubleshooting](docs/guides/troubleshooting.md) · [Known issues](docs/reference/known-issues.md) · [FAQ](docs/guides/faq.md) |
| [Coding agents](docs/guides/agents.md) · [Control page](docs/guides/gui.md) | [Exactness](docs/reference/exactness.md) · [Hardware and limits](docs/reference/platforms.md) · [Results](docs/results/results-current.md) | [Security and privacy](docs/reference/security.md) · [Older releases](https://github.com/IbrahimSiddiqui007/moe-cache/releases) · [All docs](docs/README.md) |

## Support, credits, license

- Built and tested in my spare time on my own machines. If it saves you a RAM upgrade: [Ko-fi](https://ko-fi.com/ibrumm).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml (MIT, Copyright The ggml authors): njae is a plugin for their backend interface and runs their CPU kernels unchanged. `third_party/ggml/` holds their interface headers with their license.
- njae is [MIT](LICENSE). It includes no model weights; models keep their own licenses. Product and model names belong to their holders and are used only to say what was tested.
