# Documentation map

One naming rule: files are `lowercase-kebab-case.md`; `README.md` and the release notes (`releases/RELEASE_NOTES_vX.Y.Z.md`, named by the tag) are the only exceptions. One page per topic.

## Guides: how to do something

| Page | For |
|---|---|
| [install](guides/install.md) | install the release on Windows 11 or Linux, first run, every install option |
| [build from source](guides/build-from-source.md) | build llama.cpp and the plugin yourself (NVIDIA, AMD, Intel, Vulkan; the Windows DLL) |
| [AI-agent setup](guides/ai-setup.md) | steps for a coding agent that installs moe-cache for you |
| [coding agents](guides/agents.md) | connect Hermes, OpenCode, Claude Code and others |
| [control page](guides/gui.md) | the browser app: models, chat, live speed, settings |
| [LAN access](guides/lan-access.md) | use the server from another machine |
| [FAQ](guides/faq.md) | short answers, and when to use something else |
| [troubleshooting](guides/troubleshooting.md) | slow runs, wrong-looking answers, start problems |
| [share your numbers](guides/share-your-numbers.md) | measure your machine and send a report |

## Reference: what it is and how it is set

| Page | For |
|---|---|
| [configuration](reference/configuration.md) | every environment variable |
| [models](reference/models.md) | the model catalogue |
| [stitched GGUF](reference/stitched-gguf.md) | `tools/stitch_gguf.py`: one file from two quantisations of a model |
| [platforms](reference/platforms.md) | hardware, operating systems, limits, Windows in detail |
| [known issues](reference/known-issues.md) | what is wrong or untested in the current release |
| [how it works](reference/how-it-works.md), [techniques](reference/techniques.md) | the design and every technique with its default |
| [exactness](reference/exactness.md), [quality gate](reference/quality-gate.md) | when the output equals stock llama.cpp, and how changes are checked |
| [launch plan](reference/launch_plan.md) | the launcher's plan file |
| [security](reference/security.md) | privacy and what the server exposes |
| [benchmark template](reference/benchmark-template.md), [conversation bench](reference/conversation-bench.md), [bench-record schema](reference/bench-record.schema.json) | how numbers are measured and recorded |
| [systemd unit](reference/moe-cache-server.service) | run the server as a user service on Linux |
| [llama.cpp patches](../patches/llama.cpp/README.md) | every patch in the bundled llama.cpp, its switch and whether it is on by default |
| [arch kit](../patches/arch_kit/README.md) | add a model architecture that llama.cpp does not have yet to the bundled llama.cpp |
| [launch-plan contract](../rust/moe-cache-cli/CONTRACT.md) | what a launcher run takes in and gives out, which the Rust launcher must match |

## Results and releases

| Where | What |
|---|---|
| [results/results-current.md](results/results-current.md), [benchmark card](results/benchmark-card.html) | the current numbers; older measurements are linked from there and open in git history |
| [releases/](releases/) | the notes of the current release (the release workflow publishes the file of the tag); older notes are on the [releases page](https://github.com/IbrahimSiddiqui007/moe-cache/releases) |

`python3 tools/check_doc_links.py` checks that every relative link and every repository path in a code span points at something that exists (the quick tests run it).
