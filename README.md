<h1 align="center">moe-cache</h1>
<p align="center"><b>Run Mixture-of-Experts models bigger than your RAM with llama.cpp: the experts you use stay in RAM, the rest is read from your SSD.</b></p>
<p align="center">
<img alt="status" src="https://img.shields.io/badge/status-v0.3.10.3-blue">
<img alt="license" src="https://img.shields.io/badge/license-MIT-blue">
<img alt="platform" src="https://img.shields.io/badge/platform-Linux%20%2B%20Windows%20(experimental)-lightgrey">
<img alt="llama.cpp" src="https://img.shields.io/badge/llama.cpp-b12969%20(ggml%201.1)%20bundled%2C%20CI%20tested-green">
<a href="https://ko-fi.com/ibrumm"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20this%20project-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

<p align="center"><a href="docs/results/results-current.md"><picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/results/benchmark-card-dark.png">
<img alt="Benchmark card: Inkling 2 Mini prompt and decode speed at 64k, v0.3.9.2 against the v0.3.10 release candidate 2ba11ca9, on our test PC; catalogue models with no speed figure claimed" src="docs/results/benchmark-card.png" width="860">
</picture></a><br>
<sub>All figures on our test PC (Ryzen 9 7950X, RX 9070 XT 16 GB, 32 GB RAM, Windows, Vulkan), two runs per arm, a forecast. Method and caveats: <a href="docs/results/results-current.md">current results</a>.</sub></p>

## Quick start

**Windows 11** (PowerShell; needs Python 3.8 or newer, no admin rights):

```powershell
# 1. Install
irm https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.ps1 | iex
# 2. In a new terminal: checks this PC, suggests a model that fits, downloads it after you say yes, starts the server
moe-cache launch
# 3. Chat at http://localhost:8080 (launch starts in chat mode). For coding agents start it with  moe-cache launch --agent  instead:
#    it offers to connect the agents it finds; or connect one yourself while that server runs:
moe-cache connect opencode --write
```

**Linux** (needs Python 3.8 or newer, no root):

```bash
# 1. Install
curl -fsSL https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.sh -o install.sh && sh install.sh
# 2. In a new terminal: checks this PC, suggests a model that fits, downloads it after you say yes, starts the server
moe-cache launch
# 3. Chat at http://localhost:8080 (launch starts in chat mode). For coding agents start it with  moe-cache launch --agent  instead:
#    it offers to connect the agents it finds; or connect one yourself while that server runs:
moe-cache connect opencode --write
```

- **Checked download:** the installers check the release's SHA256 file and its build attestation with the GitHub CLI (`gh`); without a working `gh` they stop and say what was not checked.
- **Other ways:** the zip / tarball by hand, the control page, your own llama.cpp (CUDA, ROCm), and uninstalling: [install guide](docs/guides/install.md).
- **Agents** (Hermes, OpenCode, Claude Code, Codex CLI, Aider and more): [agents guide](docs/guides/agents.md); `connect codex --write` needs Python 3.11 or newer.
- **Desktop flickers** while a long prompt runs? Reserve GPU memory with `--gpu-margin GiB` on `moe-cache server` (or `pick`; `launch` does not take it), or tick **Leave room for me** on the control page.

## What it is

- **A plugin for llama.cpp's `llama-server`.** MoE models use only a few experts per token. When the file is bigger than your RAM, plain llama.cpp leaves it to the operating system, which keeps dropping weights and reading them from the disk again; moe-cache keeps the experts the model actually uses in RAM and reads only the rest.
- **For 60-120 GB models on a normal PC**: 32 GB RAM, a fast SSD, a graphics card optional (AMD, NVIDIA or Intel).
- **A launcher that plans from your machine**: it measures RAM, GPU and disk at start, picks the placement, context and batch, and prints where each pick came from (`moe-cache launch --dry-run` shows its steps, and the server command when the model is already on this PC; `moe-cache server --dry-run` shows the placement plan).
- **Plain llama.cpp when that is better**: a model that fits in RAM with its experts on the card, one that nearly fits the GPU, or a dense model runs on plain llama-server.
- **No fork**: the kits bundle llama.cpp b12969 built from the official source plus a small patch set (`patches/llama.cpp`), two error-path fixes with no switch (0093, 0094: they change only what happens when the GPU runs out of memory) and the rest off until their switch is set (the Windows launcher sets one by default, patch 0097); with no switch set it answers as the official build ([how that is checked](docs/reference/exactness.md#the-kits-patched-llamacpp)), and moe-cache also works with the official build.
- **Same math, honest defaults**: with the same settings the plugin answers as plain llama.cpp (two exceptions in v0.3.10.2: long prompts on NVIDIA cards, also with `--exact`, and models whose experts carry per-expert scales, for example Inkling 2 Mini, where v0.3.10.3 turns the affected paths off: [known issues](docs/reference/known-issues.md)). `--exact` turns our answer-changing defaults off; for a strict match also turn MTP off, set the KV type and fix the layer split and `-ub` on both sides ([exactness](docs/reference/exactness.md)). The defaults are not token-identical (long-prompt mode, model-card sampling, the Inkling plan): [what changes answers](docs/reference/configuration.md#modes-that-change-tokens-on-by-default-when-measured-as-a-win---exact-turns-all-off).
- **Chat page, OpenAI-compatible API, coding agents.** Windows 11 and Linux. Free (MIT), no account, no telemetry ([privacy](docs/reference/security.md#privacy-what-moe-cache-sends-and-stores)).

## Is it for you?

| You have | moe-cache? |
|---|---|
| A MoE model bigger than your RAM (e.g. a 76 GB file, 32 GB RAM) and an SSD | **Yes**, this is what it is for |
| A MoE model that fits in RAM and on your graphics card | Plain llama.cpp is as good or better; the launcher runs it for you |
| A dense (non-MoE) model | Nothing to cache: the launcher starts plain llama-server |
| Models on a hard disk, not an SSD | Not recommended: experts are read from the drive while it answers (`pick` warns and prefers models that fit in RAM there; not measured on a hard disk) |
| A Mac | Not supported ([why](docs/guides/faq.md#does-it-run-on-a-mac)) |

More: [FAQ](docs/guides/faq.md), [which model for your PC](docs/reference/models.md).

## What's new in v0.3.10.x

- **Inkling 2 runs on plain llama-server** up to 128k where the plan fits: Inkling 2 Mini read prompts 2.5× faster at 64k than on v0.3.9.2 (on our test PC, measured on release candidate 2ba11ca9, a forecast), uses a little more memory (peak RAM 15.9 → 16.1 GiB, +263 MiB; GPU 11.6 → 12.3 GiB, +729 MiB; same runs), and answers can differ. <!-- claim:v0310-inkling-mini-64k -->
- **Windows: a lower RAM peak while loading** a model bigger than RAM, and `update --apply` works again (Linux checked; Windows not run).
- **v0.3.10.1 and v0.3.10.2 are fix releases** (unit tests only, no speed claim): downloads never replace a file of yours, `launch` / `pick` fetch catalogue files themselves, `--mmproj` is checked, plugin GPU-block fixes.

Details: [release notes v0.3.10.2](docs/releases/RELEASE_NOTES_v0.3.10.2.md), [v0.3.10.1](docs/releases/RELEASE_NOTES_v0.3.10.1.md), [v0.3.10](docs/releases/RELEASE_NOTES_v0.3.10.md). Every change and earlier version: [CHANGELOG](CHANGELOG.md).

## Results

| What | v0.3.9.2 | v0.3.10 (release candidate 2ba11ca9) | Note |
|---|---|---|---|
| Inkling 2 Mini UD-IQ4_XS, 64k, prompt | 305 tok/s | 775 tok/s | on our test PC, A B B A, two runs per arm <!-- claim:v0310-inkling-mini-64k --> |
| Inkling 2 Mini UD-IQ4_XS, 64k, decode | 35.5 tok/s | 36.0 tok/s | on our test PC, same runs: about the same (+1 %) <!-- claim:v0310-inkling-mini-64k --> |
| Inkling 2 Mini at 128k | | | in the [release notes v0.3.10](docs/releases/RELEASE_NOTES_v0.3.10.md), not paired |
| Every other model | | | no speed figure claimed in this release |
| Against plain llama.cpp | | | no claim in this release |

Method, quality (Inkling answers are not exact) and the older tables: [current results](docs/results/results-current.md). Where it does not help and every known issue: [known issues](docs/reference/known-issues.md).

## Documentation

| Page | What is in it |
|---|---|
| [Install](docs/guides/install.md), [Windows](docs/guides/windows.md), [set up with an AI agent](docs/guides/ai-setup.md) | every install option, the kit, the page file |
| [Models](docs/reference/models.md) | which model and file for your machine |
| [Coding agents](docs/guides/agents.md), [control page](docs/guides/gui.md) | agents, on-demand start, the browser app |
| [Configuration](docs/reference/configuration.md) | options, environment variables, what the defaults change, auto-tune |
| [How it works](docs/reference/how-it-works.md), [exactness](docs/reference/exactness.md) | the cache and the plugin; how "same tokens as stock" is checked |
| [Known issues](docs/reference/known-issues.md), [hardware and limits](docs/reference/platforms.md), [troubleshooting](docs/guides/troubleshooting.md), [FAQ](docs/guides/faq.md) | what is tested where, and what to do when something is off |
| [Current results](docs/results/results-current.md), [conversation benchmark](docs/reference/conversation-bench.md) | this release's figures and how they are measured |
| [Older results](docs/results/archive/results-windows-desktop.md) (Windows desktop), [old Linux laptop results](docs/results/archive/results-old-laptop.md) | earlier builds, not v0.3.10 numbers |
| [CHANGELOG](CHANGELOG.md), [release paragraphs moved from this page](docs/releases/whats-new-history.md), [roadmap](docs/reference/roadmap.md), [security and privacy](docs/reference/security.md) | history and plans |

## Support

moe-cache is built and tested in my spare time on my own machines. If it saves you a RAM upgrade, you can support it on [Ko-fi](https://ko-fi.com/ibrumm).

## Acknowledgements

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml (MIT, Copyright The ggml authors): moe-cache is a plugin for their backend interface, and it runs their CPU kernels unchanged.

## License

- moe-cache is MIT-licensed, see [LICENSE](LICENSE).
- `third_party/ggml/` contains interface headers copied from ggml / llama.cpp (MIT, Copyright The ggml authors). Their license text is kept in `third_party/ggml/LICENSE`.
- moe-cache does not include any model weights. Models you run with it keep their own licenses.
- Product and model names (Qwen, gpt-oss, DeepSeek, Granite, Hunyuan, KAT-Coder and others) belong to their respective holders and are used only to say what was tested.
