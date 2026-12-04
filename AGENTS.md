# Instructions for AI Agents (`MatyEjsr/xcl-ultimate`)

This file guides coding agents working in **`MatyEjsr/xcl-ultimate`**, a personal fork of upstream XCL (`ee7996ade6b8153f748a42232e81502edbb411f0`, **GPL-3.0-or-later**) tuned for an **AMD Ryzen 7 7800X3D (8 logical threads, native SSE4a) + NVIDIA GeForce RTX 3090 24 GB (Resizable BAR, 2048 MB shader heap) + Windows 11 + DXC 1.9** desktop system.

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`TESTING.md`](TESTING.md) before making changes.

## Project Overview

XCL runs unpacked Xbox Series X|S (GDK) titles on Windows without CPU emulation: x64 game code executes natively, XCL provides HLE system libraries (`kernelx`, `XGameRuntime`, `d3d12_xs`, …), and RDNA2 shaders are recompiled to HLSL / DXIL.

- User guide, fork changes, and verified benchmark summary: [`README.md`](README.md)
- Architecture spec: [`docs/specs/2026-11-20-xcl-design.md`](docs/specs/2026-11-20-xcl-design.md)
- Upstream research & implementation notes: [`HANDOFF.md`](HANDOFF.md)
- Third-party provenance & GPL-3.0 §5a credits: [`THIRD_PARTY.md`](THIRD_PARTY.md)

## Build and Test

Windows 10/11 x64 only (`stable-x86_64-pc-windows-msvc`, Windows SDK DXC, D3D12 SM 6.6).

```powershell
cargo check --locked -p xcl --bin xcl
cargo test --locked -p xcl --lib <filter>
.\scripts\test.ps1
```

- Always set `XCL_DXC_DIR` when running DXIL-validating unit tests so they do not silently skip.
- Report exact pass/fail/ignore/`SKIPPED` counts. Never mark a failing test `#[ignore]` or weaken assertions.
- On macOS / Linux the workspace does not build or run.
- Avoid `Get-Content` / `Set-Content` for UTF-8 source edits in PowerShell (use file tools or UTF-8 without BOM).

## Repository Conventions & Rules

- **Scope:** Change only what the task asks for. Do not run `cargo fmt` across whole files or unrelated crates.
- **Ported code & GPL-3.0 compliance:** Keep GPL-3.0 §5a header attribution in ported modules (`early_depth.rs`, `quad_mask.rs`, `quiet_waits.rs`, `bind.rs`) and credit every upstream fork in [`THIRD_PARTY.md`](THIRD_PARTY.md). Only use GPL-3.0-compatible dependencies. WinDurango is reference only.
- **No sensitive / personal data in git:** Never commit usernames, local filesystem paths (`%USERPROFILE%\...`, drive-specific folders), keys, tokens, API secrets, unreleased game dumps/assets, console SDK files, `.exe`/`.pdb`/`.plib`/`.log` artifacts, or `vendor/`.
- **System note:** This fork assumes native hardware SSE4a support (AMD Zen 4) and NVIDIA `wave32` + Resizable BAR (`nvprofile install --mb 2048`). Keep experimental switches that risk `DEVICE_HUNG` (such as `XCL_EARLY_DEPTH=1`) opt-in and off by default unless re-verified fault-free across both cold and warm runs.
- **Commits:** `<Area>: <concise summary>` (~72 chars), clean single-purpose commits, only pushed when requested.
