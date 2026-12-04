# Contributing to `MatyEjsr/xcl-ultimate`

This repository is a personal, system-tuned fork of upstream XCL (`ee7996ade6b8153f748a42232e81502edbb411f0`, **GPL-3.0-or-later**), built and benchmarked on **AMD Ryzen 7 7800X3D (8 logical threads, native SSE4a) + NVIDIA GeForce RTX 3090 24 GB (Resizable BAR + 2048 MB DRS shader heap) + Windows 11 + DXC 1.9**. It is not affiliated with upstream `xcl-dev/xcl` issue trackers or merge queues.

Contributions, bug fixes, and NVIDIA / Windows tuning PRs are welcome via [GitHub Pull Requests](https://github.com/MatyEjsr/xcl-ultimate/pulls) and [Issues](https://github.com/MatyEjsr/xcl-ultimate/issues).

## What a PR Needs

1. **Green CI (`CI` workflow):** `.\scripts\test.ps1 --nocapture --skip test_title_runs_and_game_folder_is_untouched` builds cleanly on Windows MSVC.
2. **Real verification in the PR description:**
   - Hardware (GPU + driver version, CPU, Windows build), Rust version, and build profile (`debug` / `release` / `release-lto`).
   - Exact test commands and counts (`passed / failed / ignored`, plus any `SKIPPED` GPU tests).
   - For runtime changes (`D3D12.X`, recompiler, memory/VRAM, `DirectStorage`): check stability for **zero real D3D12 device removals** (`0x887a...` / `DEVICE_HUNG` in `xcl.log`) and **zero Windows `nvlddmkm` Event IDs 13/14/153** during sustained runs.
3. **No game data or SDK material:** no game packages/archives, executables, video, audio banks, textures, dumps, console SDK headers/binaries, keys, tokens, or personal local paths (`%USERPROFILE%\...`).
4. **No unrelated churn:** keep changes focused, single-purpose, and cleanly formatted on modified lines only (do not run `cargo fmt` across unrelated files).

## PR Description Outline

```markdown
<What changes and why, in a few sentences.>

**What is in it**
- one bullet per logical change or ported commit, naming files and upstream sources

**Tested**
- hardware (GPU + driver, CPU), Windows build, Rust version, profile
- commands run and real counts (unit/integration tests, live game runs)
- stability check (`RealDevRem`, `nvlddmkm` Event Log, VRAM/FPS delta)

**Not tested**
- what was not checked (e.g. AMD RDNA / other GPU families / Linux)

**AI use**
- none, or tool + model + scope
```

## Commits

- Format: `<Area>: <what the change does>` (72 characters or less), matching existing history (`D3D12.X`, `Recompiler`, `DirectStorage`, `XGameRuntime`, `kernelx`, `VFS`, `Shaders`, `Build & Docs`, `Scripts`, `Tests`, `README`).
- Each commit should compile cleanly on its own.
- Disclose ported code clearly in commit messages and `THIRD_PARTY.md`.

## Tests

- Add unit tests in `#[cfg(test)] mod tests` for bug fixes or new behavior.
- GPU tests must use `gpu::recomp::runner::skip_test(...)` when required hardware is absent; never `#[ignore]` or weaken assertions to force a pass.
- Game-data tests rely on opt-in `XCL_SAMPLE_*` variables and must never bundle game assets in the repo.
- Run targeted or full tests locally before opening a PR:
  ```powershell
  cargo test --locked -p xcl --lib <filter>
  .\scripts\test.ps1
  ```

## License and Provenance

This fork is licensed under **GPL-3.0-or-later** (`LICENSE`).

- Any new dependency must be GPL-3.0-compatible (see `THIRD_PARTY.md`).
- Any code ported from another GPL-3.0 project (such as upstream XCL forks) must include a header attribution note (project, URL/commit, license, date of port per GPL-3.0 §5a) and an updated row in `THIRD_PARTY.md`.
- WinDurango (LGPL-3.0) is reference only — never port code from it.
- Nothing from console SDKs, nothing for DRM circumvention, no keys, and no game assets.

## AI-Assisted Contributions

AI tools are welcome provided:
- You review and verify every line of code and test output yourself before pushing.
- Never fabricate hardware measurements, `smoke` outputs, or test counts.
- Disclose tool and model usage accurately in the PR description.
