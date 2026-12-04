# Testing Guide (`MatyEjsr/xcl-ultimate`)

This guide documents how changes in this fork are verified before committing or releasing.

## 1. Choose Verification Scope

Match verification depth to what changed:

| Scope | What changed | Required checks |
|---|---|---|
| **Docs / Scripts** | Markdown, `.cmd` / `.ps1` launchers, CI workflows | PowerShell syntax check (`[System.Management.Automation.Language.Parser]::ParseFile`), script smoke test, diff review + privacy scan. |
| **Core / Recompiler / CLI** | `gpu/recomp`, `gpu/dxil`, `hle/*` outside `d3d12x`, `shaders.rs` | `cargo check --locked -p xcl --bin xcl` + targeted `cargo test --locked -p xcl --lib <filter>` (or full `.\scripts\test.ps1`), ensuring DXC is available (`XCL_DXC_DIR`) so DXIL tests do not skip silently. |
| **`D3D12.X` / Runtime / Launchers** | `hle/d3d12x/*`, `gpu/uma.rs`, `Cargo.toml` build profiles, tuned env flags | `release-lto` build (`RUSTFLAGS="-C target-cpu=native"` when targeting host Zen 4) + live timed run checking stability and GPU metrics (`scripts/smoke.ps1` or `scripts/launch-nvidia-tuned.ps1` with `XCL_RUN_SECONDS`). |

## 2. Standard Commands

```powershell
# Compile check (clean online crates.io check)
cargo check --locked -p xcl --bin xcl

# Targeted unit tests (example for ported optimizations)
$env:XCL_DXC_DIR = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64'
cargo test --locked -p xcl --lib early_depth
cargo test --locked -p xcl --lib quiet_waits
cargo test --locked -p xcl --lib quad_sample_mask
cargo test --locked -p xcl --lib rebind_leaves_what_the_list_has

# Release LTO build (with host CPU instructions)
$env:RUSTFLAGS = '-C target-cpu=native'
cargo build --locked --profile release-lto -p xcl --bin xcl
```

## 3. Live Stability & NVIDIA GPU Checks

When testing runtime or GPU tuning changes on NVIDIA (`xcl-ultimate` target: RTX 3090 24 GB):

1. Confirm NVIDIA DRS profile is active: `.\target\release-lto\xcl.exe nvprofile status` (`shader heap 2048 MB`).
2. Note on log false positives: XCL's `sparse upload split` / `texture upload split` lines print `"page faults of the process N"` during normal operation. Check real device removals explicitly:
   ```powershell
   Select-String -Path <xcl.log> -Pattern '0x887a|D3D12 device removed|DEVICE_HUNG'
   ```
3. Check Windows System Event Log for `nvlddmkm` TDR/fault events (Event IDs `13`, `14`, `153`) across the test window:
   ```powershell
   Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; StartTime=(Get-Date).AddMinutes(-15)} -ErrorAction SilentlyContinue | Where-Object { $_.Id -in 13,14,153 }
   ```
4. Always run a **warm** follow-up pass alongside cold compilation runs: pipeline compilation (`binds waited`) hides runtime GPU hangs until shaders/PSOs are cached on the second run (for example, `XCL_EARLY_DEPTH=1` passed the cold pass and triggered `0x887a0006` in the warm pass).
5. Report only directly observed metrics, commands, exit codes, and skips. Never extrapolate or invent results.
