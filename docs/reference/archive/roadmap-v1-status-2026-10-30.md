# Roadmap: v1.0 status as of 2026-10-30 (version 0.3.3)

Moved out of [roadmap.md](../roadmap.md) on 2026-12-14; text unchanged (only relative links re-based). Old material: later releases are in the [changelog](../../../CHANGELOG.md).

## Status against the v1.0 list (as of 2026-10-30, version 0.3.3; v0.3.4 and v0.3.5 (2026-11-03) were released after it: see CHANGELOG.md)

| v1.0 requirement | State |
|---|---|
| Linux + Windows | Linux tested. Windows: identity 4/4 on real hardware (MSI Claw bugs fixed; Windows 11 desktop Ryzen 9 7950X + RX 9070 XT, RESULTS 54) and in CI. Clean cold speed runs on the desktop (RESULTS 59-61): speed figures follow in a later release. **Open: MSI Claw round 3, NVIDIA and Intel GPUs on Windows.** |
| NVIDIA, AMD and Intel GPUs each tested | NVIDIA (CUDA, Vulkan), Intel iGPU (Vulkan), AMD iGPU (Vega 8, Linux) and AMD discrete (RX 9070 XT: a user on Linux, issue #1; the developer on Windows, RESULTS 54) tested. |
| Compatibility list checked automatically per model | list exists (docs/reference/platforms.md); an automatic per-model check is not built yet (the old `bench/run_matrix.py` lives in the unmaintained [moe-cache-benchmark](https://github.com/IbrahimSiddiqui007/moe-cache-benchmark) repository); not run by CI (needs models). |
| Versioned releases tracking llama.cpp | releases are tagged and built by CI with attestation; CI tests llama.cpp b12969 (ggml 1.1, API 4 tag, the current pin), b12651 (ggml 1.0, API 4) and b12207 (API 3), each with its own plugin build; API 2 is no longer claimed. **Open: re-run the full identity matrix on 23b0202a1 (5 models done), run GLM-5.3-Flash on it (needs a model file), automate both builds in CI.** |
| Continuous tests (identity + speed regression guard) | CI builds, runs unit tests and the kernel bit-exactness check on every push (`quick`), and runs identity on small models on CPU runners daily (`identity`, five llama.cpp rows including master), Windows nightly and sanitizers weekly (table in [EXACTNESS.md](../exactness.md)). **Open: identity on big models and a GPU, and any speed regression guard.** |
| Documentation for contributors | CONTRIBUTING.md, TECHNIQUES.md, SECURITY.md exist. |
| Safety: automatic fallback on a fault | read faults fall back to buffered reads; a wrong model file disables caching instead of aborting; an unrecoverable read still stops the server (never serves wrong data). |
| Sanitizer runs | whole plugin under ASan + UBSan with the executor, forced evictions and byte checking: clean. |

Summary: not v1.0. The remaining gaps are Windows on more than one machine, a Linux run on the AMD desktop, a moving llama.cpp pin, and CI that can run models. Version 0.3.0 was feature-complete for the Linux NVIDIA/CPU case; the Windows work since then is in CHANGELOG.md.
