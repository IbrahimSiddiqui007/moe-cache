# Documentation map

One naming rule: files are `lowercase-kebab-case.md`; `README.md` and the release notes (`releases/RELEASE_NOTES_vX.Y.Z.md`, named by the tag) are the only exceptions. One page per topic.

| Folder | What is in it | For |
|---|---|---|
| [`guides/`](guides/) | how to do something: install, quick start, Windows, coding agents, the control page, LAN access, FAQ, troubleshooting, sharing your numbers | people who use moe-cache |
| [`reference/`](reference/) | what it is and how it is set: configuration, models, backends, platforms and compatibility, quality gate, exactness, how it works, techniques, security, the benchmark record | people who look something up |
| [`results/`](results/) | the current numbers ([results-current.md](results/results-current.md), [benchmark-card.html](results/benchmark-card.html)) (older measurements: the links in results-current.md open them in git history) | people who want the evidence |
| [`releases/`](releases/) | the notes of the current release, `RELEASE_NOTES_vX.Y.Z.md` (the release workflow publishes the file of the tag; older notes are on the [releases page](https://github.com/IbrahimSiddiqui007/moe-cache/releases)) | everyone, per version |

`python3 tools/check_doc_links.py` checks that every relative link and every repository path in a code span points at something that exists (the quick tests run it).
