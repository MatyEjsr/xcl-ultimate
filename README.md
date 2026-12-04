<p align="center">
  <img src="assets/readme/banner.svg" width="100%" alt="XCL – console games you own, running natively on Windows: no CPU emulation, RDNA2 shaders recompiled to DXIL, Direct3D 12">
</p>

<p align="center">
  <a href="https://github.com/MatyEjsr/xcl-ultimate/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/MatyEjsr/xcl-ultimate/ci.yml?branch=main&style=for-the-badge&label=CI"></a>
  <a href="LICENSE"><img alt="License: GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-7c5cff?style=for-the-badge"></a>
  <img alt="Windows 10 / 11 x64" src="https://img.shields.io/badge/Windows-10%20%2F%2011%20x64-2f80ed?style=for-the-badge">
  <img alt="Direct3D 12, Shader Model 6.6" src="https://img.shields.io/badge/D3D12-SM%206.6-1fb9d8?style=for-the-badge">
  <img alt="Rust" src="https://img.shields.io/badge/Rust-stable--msvc-1fb9d8?style=for-the-badge">
</p>

<p align="center">
  <b><a href="#games">Games</a></b> ·
  <b><a href="#highlights">Highlights</a></b> ·
  <b><a href="#how-it-works">How it works</a></b> ·
  <b><a href="#quick-start">Quick start</a></b> ·
  <b><a href="#what-works">What works</a></b> ·
  <b><a href="#controls">Controls</a></b> ·
  <b><a href="#building-and-usage">Building and usage</a></b> ·
  <b><a href="#tests">Tests</a></b> ·
  <b><a href="#contributing">Contributing</a></b>
</p>

# XCL – Xbox Series X|S → Windows compatibility layer

XCL is a compatibility layer that runs Xbox Series X|S (GDK) games you own on a Windows PC - in the spirit of Wine/Proton. There is no CPU emulation: the game's x64 code runs natively, and XCL provides its own, independently written implementations of the console system libraries the PC does not have (`kernelx.dll`, XGameRuntime, `d3d12_xs.dll`, …). The console's GPU code (RDNA2 machine code) is recompiled into PC shaders (HLSL → DXIL).

> [!IMPORTANT]
> XCL works only on unpacked game files you already own. It does not download, decrypt or unpack game packages (XVC / MSIXVC) and contains nothing for circumventing DRM. The repository holds no code, headers or binaries from the console SDK, no keys and no game data; the Windows components XCL relies on (XGameRuntime, XAudio2, D3D12, DXC) come from your own system or the public Windows SDK and are not distributed with XCL.

<p align="center"><img src="assets/readme/divider.svg" width="100%" alt=""></p>

## Fork: `MatyEjsr/xcl-ultimate`

**`MatyEjsr/xcl-ultimate`** is a personal fork built and tuned specifically for the author's desktop system (**AMD Ryzen 7 7800X3D [8 logical threads, native SSE4a], 32 GB RAM, NVIDIA GeForce RTX 3090 24 GB with Resizable BAR & 2048 MB NVIDIA DRS shader heap, Windows 11, DXC 1.9**). It is not affiliated with upstream `xcl-dev/xcl` issue trackers or merge queues.

- **Upstream Base**: XCL revision `ee7996ade6b8153f748a42232e81502edbb411f0` ([upstream Radicle mirror](https://oak.radicle.garden/z2XCtmrkMiJ98bNZ6MTgHsckZEigd.git), **GPL-3.0-or-later**, see [`LICENSE`](LICENSE) and [`THIRD_PARTY.md`](THIRD_PARTY.md)), retaining upstream `XCL_NATIVE_MESH`, `XCL_NATIVE_WAVE32`, `XCL_NATIVE_BARRIER`, `XCL_GPU_DETILE`, `XCL_LOOK_OVERLAP`, and the VRAM Governor.
- **Target Scope**: Maximum stability (`0` D3D12 device removals / `0` `nvlddmkm` TDRs) and throughput on NVIDIA Ampere (RTX 3090) + Zen 4 X3D (`target-cpu=native`, `release-lto`). Other GPUs/CPUs are untested.

### Ported Changes & Optimizations

| Feature | Env Switch | Upstream Source | Notes |
|---|---|---|---|
| Quiet waits elision | `XCL_QUIET_WAITS=1` | [`austinayers/xcl`](https://codeberg.org/austinayers/xcl) (`7f04c0b7`) / [`VIctory-Hydra`](https://github.com/ToLIManl/VIctory-Hydra) (`60d36c7`, GPL-3.0-or-later) | Skips redundant full waits when nothing was recorded since the last one. |
| Quad sample-mask culling | `XCL_SAMPLE_MASK=1` | [`austinayers/xcl`](https://codeberg.org/austinayers/xcl) (`7f04c0b7`) / [`VIctory-Hydra`](https://github.com/ToLIManl/VIctory-Hydra) (`60d36c7`, GPL-3.0-or-later) | Tracks `OMSetSampleMaskX` per list and skips draws leaving out the quad's first pixel (`Skip::SampleMask`). |
| Redundant rebind skip | `XCL_REBIND_SKIP=1` | [`ProjectPhoenix`](https://github.com/Jockerino/ProjectPhoenix) (`844c2293`, GPL-3.0-or-later, #667) | Avoids rebinding identical root signatures/PSOs on a command list; extended in this fork to compose safely with `emit_native_mesh_stage` (`XCL_NATIVE_MESH=1`). |
| Early depth-stencil propagation (opt-in) | `XCL_EARLY_DEPTH=1` | [`austinayers/xcl`](https://codeberg.org/austinayers/xcl) (`7f04c0b7`) / [`VIctory-Hydra`](https://github.com/ToLIManl/VIctory-Hydra) (`60d36c7`, GPL-3.0-or-later) | Propagates console `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` to `[earlydepthstencil]` / DXIL `ForceEarlyDepthStencil` with isolated cache key `xcl-early-depth-1`. **Default OFF / experimental** (see benchmark table below). |
| Release LTO profile | `[profile.release-lto]` | [`Cargo.toml`](Cargo.toml) | Thin LTO with `codegen-units = 1` (avoid `-C target-cpu=native` on AVX-512 CPUs due to an LLVM `vpgatherdd` codegen bug; use default `target-cpu` or `-C target-feature=-avx512f`). |

### RTX 3090 Verification Summary (180–240 s Runs, "A Newer Retail Game")

| Profile | Mode / Notes | Stability (DevRem / `nvlddmkm`) | Steady Avg FPS | GPU Util (avg / max) | Peak VRAM | PSOs Built |
|---|---|---|---|---|---|---|
| Series X (`anaconda`) warm | `EarlyDepth` OFF, `NATIVE_MESH=1` | `0` / `NONE` | `0.43` | `52.8%` / `100%` | `10 092 MiB` | `1 098` |
| **Series S (`lockhart`)** | `EarlyDepth` OFF, `NATIVE_MESH=1` (180 s) | `0` / `NONE` | `0.55` (`55/55` windows > 0) | **`66.3%`** / `100%` | `9 218 MiB` | `1 319` (`26 ms` wait) |
| **Series S (`lockhart`) warm** | `EarlyDepth` OFF, default preset (180 s) | **`0` / `NONE`** | **`0.60`** | `45.0%` / `100%` | **`8 849 MiB`** | **`1 513`** (`65 ms` wait) |
| Series S (`lockhart`) + `XCL_EARLY_DEPTH=1` warm | Experimental opt-in | **`0x887a0006` hang at `167.6 s`** | `0.60` | `61.4%` / `100%` | `9 063 MiB` | `1 596` |

The included GUI launcher (`scripts/Play-XCL-Ultimate.cmd`) no longer forces a console profile: it opens XCL's built-in menu (Run again / Choose a game…, then **Xbox Series X** or **Series S**), keeps upstream default render quality, and automatically detects your PC's CPU thread count and RAM size to tune first-run shader preparation (`XCL_PREPARE_WORKERS`, `XCL_PIPELINE_MAX_KB`, `XCL_PRELOAD_MAX_S`) so multi-MB megashaders compile via fast split dispatch-chain pieces without exhausting RAM. On an RTX 3090-class GPU, choose **Xbox Series X** (or **Xbox Series S** for lower VRAM use). `scripts/launch-nvidia-tuned.ps1 -Mode performance` keeps the benchmarked `lockhart` preset above, with `XCL_EARLY_DEPTH=0` and the same hardware auto-scaling.

### Building & Tuned Launch

```powershell
# Recommended release-lto build (avoid -C target-cpu=native on AVX-512 CPUs; default x64 target is fastest & crash-free)
cargo build --locked --profile release-lto -p xcl --bin xcl

# Install 2048 MB NVIDIA DRS shader heap once from an elevated prompt
.\target\release-lto\xcl.exe nvprofile install --mb 2048

# Launch an unpacked title you own with the verified NVIDIA tuning preset
.\scripts\launch-nvidia-tuned.ps1 -Game 'X:\Path\To\UnpackedGame\game.exe' -Mode performance

# Or double-click scripts\Play-XCL-Ultimate.cmd to open XCL's built-in GUI menu (game picker + Series X / Series S choice), or drag-and-drop a game exe onto it
# Inspect auto-detected values on your system without launching:
cmd /c .\scripts\Play-XCL-Ultimate.cmd --print-env
```

See [`scripts/launch-nvidia-tuned.ps1`](scripts/launch-nvidia-tuned.ps1) (`-Mode performance|quality` via `XCL_DEVICE_TYPE`, `-FpsCap`, `-DataRoot`, `-DxilCache`, `-DxcDir`, `-Prepare`, `-DisableNativeMesh`, `-EarlyDepth`) and [`scripts/Play-XCL-Ultimate.cmd`](scripts/Play-XCL-Ultimate.cmd) (GUI menu, upstream render defaults + hardware-adaptive preload).

#### Automatic CPU & RAM Scaling

Both `Play-XCL-Ultimate.cmd` and `launch-nvidia-tuned.ps1` detect logical CPU threads and physical RAM at startup (every value can still be overridden beforehand via environment variables):

| System Tier (Examples) | `XCL_PREPARE_WORKERS` | `XCL_PIPELINE_MAX_KB` | `XCL_PRELOAD_MAX_S` |
|---|---|---|---|
| 8–16 GB RAM (e.g. 4T / 8 GB → `1`, 12T / 16 GB → `4`) | `1`–`4` | `96` | `90`–`120` |
| 24–32 GB RAM (e.g. 8T / 32 GB → `7`, 16T / 32 GB → `8`) | `6`–`8` | `128` | `60` |
| 48–64+ GB RAM (e.g. 24T / 48 GB → `13`, 32T / 64 GB → `16`) | up to `16` | `192` | `60` |

<p align="center"><img src="assets/readme/divider.svg" width="100%" alt=""></p>

## Games

| Game | State | What works | Limits |
|---|---|---|---|
| **Minecraft Preview**<br><sub>`Microsoft.MinecraftBeta` 1.18.3064.0</sub> | ✅&nbsp;playable | fully playable | – |
| **Unicorn Overlord**<br><sub>`SEGAofAmericaInc.Pa253b0c1Y` 1.0.0.6</sub> | ✅&nbsp;playable | fully playable | – |
| **Fortnite**<br><sub>`436609B6.FortniteClient` 2.0.1461.7919</sub> | ✅&nbsp;works | works fully, as far as the game allows without its online services | the game itself is online-only (multiplayer servers) |
| **XDefiant**<br><sub>`Ubisoft.XDefiant-Game` 1.0.0.186</sub> | ✅&nbsp;works | works fully, as far as the game allows without its servers | the game's own servers have been shut down |
| **A newer retail game** | 🚧 | its 3D world loads and is visible, with some graphical artifacts; runs slowly while compiling shaders (see RTX 3090 summary above); on AMD GPUs use upstream's `amd-dev` branch | unstable; some graphical artifacts |

## Highlights

<table>
  <tr>
    <td width="33%" valign="top" align="center">
      <img src="assets/readme/icon-native.svg" width="56" alt=""><br>
      <p align="left"><b>No CPU emulation</b> – the game's x64 code runs natively, in the spirit of Wine / Proton.</p>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/readme/icon-shader.svg" width="56" alt=""><br>
      <p align="left"><b>100 % of a retail game's shaders translate</b> – all 26 698 RDNA2 programs (26 503 records) of its shader pack become HLSL; random samples compile to DXIL with 0 errors.</p>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/readme/icon-dll.svg" width="56" alt=""><br>
      <p align="left"><b>The game's own console DLLs run on the PC</b> – its Bink 2 video codec decodes the game's movies, its ray-tracing BVH builder builds acceleration structures on a PC GPU, the AMD FSR 4 console upscaler runs a whole frame on a PC GPU, the GDK HTTP library initialises.</p>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <img src="assets/readme/icon-texture.svg" width="56" alt=""><br>
      <p align="left"><b>Console texture layouts</b> – the archive test reads and detiles all 912 entries in the retail sample, including cubemaps and volume textures.</p>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/readme/icon-storage.svg" width="56" alt=""><br>
      <p align="left"><b>The console's storage queues</b> – DirectStorage with file and memory sources, zlib and BCPack (BC1, BC3 – BC7).</p>
    </td>
    <td width="33%" valign="top" align="center">
      <img src="assets/readme/icon-test.svg" width="56" alt=""><br>
      <p align="left"><b>370+ automated tests</b>, including GPU tests that compare translated shaders against expected results instruction by instruction.</p>
    </td>
  </tr>
</table>

## How it works

<p align="center">
  <img src="assets/readme/how.svg" width="100%" alt="How XCL works: the game's x64 code goes through the PE loader to the CPU and calls the console system libraries, which XCL implements; its RDNA2 shaders go through the shader recompiler to the Direct3D 12 driver and the GPU; its textures, sound and video go through XCL's memory, textures and DirectStorage">
</p>

The game's code runs on the CPU as it is; each call into a console library lands in XCL's own
implementation of it, and each shader is translated once and cached. The details:
[`docs/specs/2026-11-20-xcl-design.md`](docs/specs/2026-11-20-xcl-design.md), status and
measurements: [`HANDOFF.md`](HANDOFF.md).

## Quick start

1. **Build** – Windows 10 / 11 x64, Rust and the Windows SDK ([all requirements](#building-and-usage)):

   ```powershell
   cargo build --release --workspace
   ```

2. **Look at your game** – its unpacked files, the folder that holds `MicrosoftGame.config`:

   ```powershell
   target\release\xcl.exe inspect D:\Game\game.exe
   ```

3. **Run it** – or open `xcl.exe` from Explorer and choose the game:

   ```powershell
   target\release\xcl.exe run D:\Game
   ```

A gamepad is recommended ([Controls](#controls)). The game folder is never modified.

<p align="center"><img src="assets/readme/divider.svg" width="100%" alt=""></p>

## What works

✅ done and verified

<details>
<summary><b>Running the game's code</b> – PE loader, kernelx, Memory, File system, DirectStorage</summary>

| Feature | State | What it does | Verified by |
|---|---|---|---|
| **PE loader** | ✅ | relocations, imports by name / ordinal / delay-load, TLS callbacks, exception tables, game DLLs, data-driven import routing (HLE / Windows / stub) | the game's 16 console DLLs load with 0 unresolved imports |
| **kernelx** | ✅ | title memory (budget from MicrosoftGame.Config, physical pages), threads on the PC's processors, modules, OS / console info | unit + end-to-end tests |
| **Memory** | ✅ | title graphics memory shared by CPU and GPU without copies, up to 16 GB (4 GiB windows) | GPU tests: loads, stores and atomics across windows |
| **File system** | ✅ | console paths (`GAME:`, `G:`, `D:` …) → the game folder; writes go to an overlay, the game folder is never modified; the console's drives: `S:\` (persistent local storage) and `T:\` (temp) in the title's data folder; free disk space answered for console paths | end-to-end: the test title's folder stays byte-identical; PLS and free space through the real call path |
| **DirectStorage** | ✅ | the console's DirectStorage queues: file and memory sources, queued event notifications, zlib, and BCPack – the console's texture compression – for BC1, BC3, BC4, BC5, BC6H and BC7 (BC2 and the hardware swizzle are refused) | unit tests on synthetic streams; retail BCPack chunks of all six modes byte-identical with a reference decoder (`XCL_SAMPLE_BCPACK`) |

</details>

<details>
<summary><b>System services</b> – XGameRuntime, Input, Audio</summary>

| Feature | State | What it does | Verified by |
|---|---|---|---|
| **XGameRuntime** | ✅ | the GDK thunk protocol real titles use, laid out from a table of all 396 GDK runtime functions; offline XUser (separate lookups for local IDs and Xbox user IDs), XGameSave, persistent local storage, XPackage, XGame (title id), XSystem – the title sees an Xbox Series X / S; task queues, async, networking and dialogs through the PC's XGameRuntime | the game's libHttpClient initialises; users, saves and storage through the real call path; slot layout cross-checked against the game's own thunks |
| **Input** | ✅ | GameInput: one gamepad – the PC's XInput controller or a PlayStation controller, and keyboard and mouse as a gamepad (see [Controls](#controls)) | unit tests; an Xbox controller in Minecraft; a DualShock 4 (USB) |
| **Audio** | ✅ | XAudio2 → system XAudio2.9 (PCM / float voices; Opus 0x704F decoded via `MSOpusDecoder.dll`; XMA1 / XMA2 decoded in pure Rust) | unit + end-to-end tests |

</details>

<details>
<summary><b>Graphics</b> – Shader recompiler, Pipelines, D3D12.X compute, D3D12.X graphics, Textures, Ray tracing, Upscaling</summary>

| Feature | State | What it does | Verified by |
|---|---|---|---|
| **Shader recompiler** | ✅ | RDNA2 → HLSL → DXIL: VS, PS, CS, mesh (NGG), GS; atomics, LDS, scratch, images, samplers incl. static ones, wave ops, ray-tracing instructions; structured control flow; `s_load*` aligns each address component before addition; parallel DXC, disk cache | 26 698 / 26 698 programs of the retail pack; 0 DXC errors on random samples; per-instruction GPU tests |
| **Pipelines** | ✅ | PSOs from console shaders: VS+PS, CS, MS+PS, VS+GS+PS; root signature with the shaders' static samplers; non-blocking creation – a pipeline whose shaders are not compiled yet gets a stand-in at once and is built in the background | GPU tests drawing the game's own VS / PS pairs, also built in the background |
| **D3D12.X compute** | ✅ | console device slots, console descriptor heaps (T# / V# / S#), buffers at their console addresses, compute command lists recorded in the console format and replayed (tables, barriers with console flag translation, clears, copies) | the game's BVH builder and FSR 4 record and run through XCL |
| **D3D12.X graphics** | ✅ | device, resources and heaps (also placed in title memory), pipelines; the title's graphics command lists – draws, indirect draws, graphics root arguments, barriers, copies, clears – and command lists recorded by console code, replayed; `PresentX` and frame pacing into an XCL window | Minecraft Preview plays its worlds (millions of draws, none skipped); Fortnite and XDefiant draw their screens |
| **Textures** | ✅ | GFX10 tiling (all 14 2D swizzle modes, the 6 3D thick modes, linear), mip chains with mip tail, arrays, cubes and 3D textures → PC textures; supported GPU-written title subresources copy back before their writer queue's title fence becomes visible | 912 / 912 entries detiled in the tested retail archive; GPU upload bit exact in test fixtures |
| **Ray tracing** | ✅ | BLAS / TLAS built on the GPU by the game's own XboxBvhBuilder; RDNA2 BVH node format; BVH intersection instructions emulated in shaders, with misses for nodes outside mapped memory windows | GPU traversal = brute force reference; the game's builder output checked on the GPU |
| **Upscaling** | ✅ | the game's AMD FSR 4 console DLL (`amd_fidelityfx_upscaler_xbox.dll`): context, the 29 pipelines in the console driver's own container (FSPX) translated, a frame's 20 passes recorded and run on the GPU | end-to-end with the real DLL: a 1280×720 → 1920×1080 frame on an RX 9070, the input's gradient in the output |

Far-jump address calculations are resolved to fixed targets only when branches enter at the start of the calculation.
An entry partway through it keeps the jump indirect and subject to the recompiler's existing indirect-branch limits.

Superseded texture tiles are unmapped after any active texture upload finishes.
Late releases leave a batch open for the background worker when another thread has a queue's
submission turn.

CPU-emulated bottom-of-pipe writes wait for confirmed GPU completion. A stalled or removed
producer keeps its writes and readback resources held; a timeout does not publish progress.
Other producer queues keep their independent workers. Resources held after device loss remain retained until exit.

</details>

<details>
<summary><b>Media and tools</b> – Video, Tools</summary>

| Feature | State | What it does | Verified by |
|---|---|---|---|
| **Video** | ✅ | the game's Bink 2 console DLL decodes its movies (720p / 1080p) on the CPU; the game's own YUV → RGB display shaders (`PS_Bink…` in its pack) translate like any other. Bink's GPU-assisted mode needs no Bink-specific support: its compute shaders ship with the game and go through the recompiler too (no game seen using it yet) | a game movie decodes frame by frame, picture checked |
| **Tools** | ✅ | `xcl inspect`, `xcl run`, `xcl disasm` (RDNA2, console shader containers), `xcl shaders` (pack statistics, recompile / compile runs), `xcl rpf` | – |

</details>

## Controls

A **gamepad is recommended**: console games are made for one, and their menus and controls expect it.

- **Gamepad:** any controller Windows sees through XInput (Xbox controllers, wired or wireless) is the
  game's gamepad – buttons, sticks, triggers and rumble. It can be plugged in or out while the game runs.
  GameInput keeps half a second of recent state changes so titles can read inputs between frames.
- **PlayStation controllers** (DualShock 4 wired or over Bluetooth, DualSense wired) are the gamepad
  when no XInput controller is connected – buttons, sticks and triggers, no rumble or light bar.
  `XCL_PLAYSTATION_PAD=0` turns this off.
- **Keyboard and mouse** work too, as a gamepad: WASD the left stick, the mouse the right stick, mouse
  buttons the triggers, the wheel the bumpers, Enter / Space A, Escape / Backspace B, arrows the D-pad,
  E / Q Y / X, Shift / Ctrl the stick clicks, Tab View, P Menu. `keyboard_mouse` and `mouse_sensitivity` in
  the game's `xcl.toml` turn it off or change the mouse speed. A gamepad and the keyboard / mouse can be
  used together.

To override keyboard and mouse controls for one title, add an optional table to its `xcl.toml`.
For example, use arrow keys for the left stick, clear the arrow-key D-pad bindings, and swap the
mouse buttons:

```toml
[input_profile]
move_up = ["up"]
move_left = ["left"]
move_down = ["down"]
move_right = ["right"]
dpad_up = []
dpad_left = []
dpad_down = []
dpad_right = []
left_trigger = ["mouse_left"]
right_trigger = ["mouse_right"]
```

Omitted entries use the built-in bindings. An empty list clears a binding. The output names are
`move_up`, `move_left`, `move_down`, `move_right`, `a`, `b`, `x`, `y`, the four `dpad_*`
directions, `view`, `menu`, `left_bumper`, `right_bumper`, `left_stick`, `right_stick`,
`left_trigger`, and `right_trigger`. Each accepts a list of alternative inputs. Input names
include `a` through `z`, `digit0` through `digit9`, `num0` through `num9`, `f1` through `f12`,
`left_shift`, `right_ctrl`, `right_alt`, `mouse_middle`, `mouse_x1`, and `mouse_x2`.
The `physical_q`, `physical_w`, `physical_e`, `physical_a`, `physical_s`, and `physical_d`
inputs follow the positions used by the default layout. Set `wheel_up` and `wheel_down` to a
single gamepad button name such as `right_bumper` or `y`, or to `unbound`.
Restart the title to apply changes.

## Building and usage

Windows 10/11 x64, Rust (`stable-x86_64-pc-windows-msvc`), the Windows SDK (DXC: `dxcompiler.dll`
and `dxil.dll`, looked up in `Windows Kits\10\bin\<version>\x64`, next to `xcl.exe` or in
`%XCL_DXC_DIR%`), a D3D12 GPU with Shader Model 6.6 and mesh shaders, and the system XGameRuntime
(`System32\xgameruntime.dll`, part of Windows / Gaming Services). On **Windows 10** (22H2
KB5029331+), inbox `D3D12Core.dll` stops at SM 6.5; place the Microsoft D3D12 Agility SDK
(`D3D12Core.dll`, plus `d3d12SDKLayers.dll` if using `XCL_D3D12_DEBUG=1`) in a `D3D12\` folder
next to `xcl.exe`, directly next to `xcl.exe`, in `%LOCALAPPDATA%\XCL\D3D12\`, or point `%XCL_D3D12_DIR%` at it
(for `cargo test`, use `%LOCALAPPDATA%\XCL\D3D12\` or `%XCL_D3D12_DIR%`).

- **Shader translation:** console compute, vertex and pixel shaders are translated straight to DXIL;
  a shader the direct translator cannot handle yet goes through HLSL and DXC instead.
  `XCL_DIRECT_DXIL=1` keeps vertex and pixel shaders on the HLSL path, `XCL_DIRECT_DXIL=0` every
  shader (except very large compute programs, `XCL_DIRECT_HUGE`).
- **DXC:** 1.8 or newer is recommended, from the
  [DirectXShaderCompiler releases](https://github.com/microsoft/DirectXShaderCompiler/releases): unpack one
  and point `XCL_DXC_DIR` at its `bin\x64`. A Windows SDK may hold an older one (the same `10.0.26100.0`
  folder has DXC 1.7.2308 or 1.8.2502, depending on the SDK's revision). DXC 1.7's DXIL was 2–2.7 times the
  size of 1.9's for translated compute programs and took an NVIDIA driver 1.4–2.2 times as long to build
  pipelines from (upstream XCL issue #156). `xcl run` prints the DXC it loaded, and
  `report.json` has it under `dxc`. A compute program with many memory-window accesses is compiled
  as two libraries, the program and its accessors, and linked, which is much faster for DXC
  (`XCL_LINK_MEM=0` turns it off); the linker needs DXC 1.8 or newer. With an older one the first
  attempt fails, `xcl.log` says so, and every program is compiled whole after that.
- **GPU:** developed on AMD RDNA4. The console's geometry and NGG programs run as a compute pass plus a
  mesh pass, so a GPU without mesh shaders draws none of them. On GPUs with 32-lane waves only
  (NVIDIA) console wave64 compute, geometry and mesh programs run as two 32-lane halves that exchange
  masks and lane values ([`docs/wave64-on-wave32.md`](docs/wave64-on-wave32.md)) – slower than
  64-lane waves, most for groups of several waves. A compute or mesh program whose result does not
  depend on how its waves are cut runs each half as a wave of its own instead, with no exchange
  (`XCL_NATIVE_WAVE32=0` keeps the two-halves form); wave64 vertex and pixel shaders that read lanes 32–63
  can still differ there. Recognized compiler-pattern wave64 vertex and pixel min/max/and/or
  reductions and constant-lane scalar spill slots preserve missing partial-wave lanes; other
  missing-lane reads can still differ. With `XCL_PER_LANE=1`, compute groups
  made up of complete native waves can use the per-lane form for branches on whole-wave masks;
  split-wave64 programs that access LDS stay on the HLSL path to preserve instruction order
  between their two hardware wave32 halves.
  Fork issues / hardware notes: [`MatyEjsr/xcl-ultimate` Issues](https://github.com/MatyEjsr/xcl-ultimate/issues).

```powershell
cargo build --release --workspace          # target\release\xcl.exe

xcl inspect D:\Game\game.exe               # the game's imports and what XCL has for them
xcl run D:\Game [-- game arguments]        # run
xcl disasm <shader.bin> [--hex]            # RDNA2 disassembler (console containers too)
xcl shaders D:\data\shaders.rpf --top 50   # pack statistics; --recomp / --compile N
xcl shaders D:\data\shaders.rpf --precompile --only cs --pipelines   # build compute pipelines and save driver blobs for the next run (except by default on AMD)
xcl shaders D:\data\shaders.rpf --precompile --only cs --pipelines --used-only   # only the compute pipelines an earlier run of the title used
xcl shaders D:\data\shaders.rpf --export-hlsl out --record-hash HEX  # exact compute HLSL for investigation
xcl shaders D:\data\shaders.rpf --measure-pso HEX --repeat 3         # cold driver PSO timing (cache disabled)
xcl rpf D:\data\shaders.rpf --extract NAME --out folder
xcl nvprofile install --mb 1024            # NVIDIA: a bigger shader heap for xcl.exe (elevated, once; #2403)
```

Fill the reusable DXIL cache ahead of a run with the read-only package wrapper. Add
`-Pipelines` to warm the GPU driver's compute-pipeline cache too (slower and GPU/driver-specific):

```powershell
.\scripts\precompile-shaders.ps1 -Package 'D:\data\shaders.rpf'
.\scripts\precompile-shaders.ps1 -Package 'D:\data\shaders.rpf' -Pipelines
```

<details>
<summary><b>Switches, caches, logs and the files XCL writes</b></summary>

- XCL uses the game window to show preparation progress before executing title code. It prepares
  supported shader packs, supported loose shaders under `shaders/`, recorded graphics history and
  staged pipeline recipes. Closing the window cancels launch. A failed staged recipe stops launch.
  With presentation disabled, preparation runs without a window. A staged corpus still gates
  launch when the null renderer is selected. For an unstaged title set `XCL_PREPARE=0`
  to skip startup preparation, or `XCL_PREPARE_GRAPHICS=0` to skip optional graphics history.
  Prepared pipelines live in native pipeline libraries under `<game>\.xcl\pipeline-libraries\<windows>\`
  (`4`, `8`, `16-heap`, …: one folder per `XCL_UMA_WINDOWS` / `XCL_HEAP_WINDOWS` layout, so layouts
  coexist). A library entry is named after the exact translated shaders and state it was built
  from, so nothing is thrown away when the translator, a setting or the staged corpus changes:
  the next launch builds only the pipelines whose names are missing and imports the rest. Only a
  new driver makes the libraries unusable. `runtime.plib` there keeps every pipeline the title
  built while it ran (written every 30 s while it grows), so the next run loads it instead;
  `XCL_RUNTIME_LIBRARY_MB` (4096) starts it again when it grows past that. Do not rename, move or
  delete these folders to get a clean run.
  `XCL_PREPARE_CACHE_ONLY=1` instead stops launch when the libraries are absent or were prepared
  from another corpus, translation or setting; launch once without it to build what changed.
  Every 30 s the log has a `Pipelines:` line with where the title's pipelines came from (prepared
  library, runtime library, driver blob, built in the driver); a refused driver blob is logged with
  its HRESULT. `XCL_PIPELINE_MEASURE=1` adds `measurement: valid` or `invalid (N built)` to it and
  logs the first build: a run that built pipelines in the driver is not a measurement. One thread
  builds a given pipeline while others asking for it wait for it (`XCL_ONE_BUILD_WAIT_S`, 60).
  `xcl cache status <game>` reports the libraries' state without preparing pipelines.
  Under Series S (`lockhart`) the usage manifests and graphics history use `-lockhart` file names.
  `XCL_PREPARE_HISTORY_PRESENT=N` instead prepares at most 500 compute and exact graphics/mesh
  pipelines used through present `N` in the previous `XCL_PSO_MANIFEST=1` recording; use `tail`
  to prepare up to 4,096 pipelines first requested after its last present. Graphics
  recipes need a recording made by a build that writes their exact identity; older recordings
  still select compute pipelines. XCL checks the time budget between pipelines
  (`XCL_PREPARE_HISTORY_SECONDS`, 15 by default); one driver call cannot be interrupted.
  Native recipes validated on this adapter and driver reuse their verified blobs across
  rebuilds. Compute verification also survives changes to the preparation worker count.
  Changes to translation, pipeline layout, settings or cache files trigger validation. During
  validation, exact recipes that the driver accepts are imported from the previous pipeline
  library; incompatible or missing recipes are rebuilt normally.
- To prepare known graphics, two-pass mesh and compute recipes offline, use a local
  [archive layout profile](scripts/pso_corpus/archive-profile.md) with the following commands.
  The staging command accepts several journals, deduplicates their recipes and atomically publishes
  a content identity for later preparation receipts.

  ```powershell
  python scripts/pso_corpus/pso_archive.py profile.json archive.bin pipelines.bin
  python scripts/pso_corpus/stage.py --title <title-folder> pipelines.bin
  xcl shaders <title-folder> --prepare-corpus --threads 8
  ```

  The offline command accepts up to 32 workers. Normal launch also prepares the staged corpus.
  When a shader pack or local history overlaps the corpus, XCL prepares each exact match once.
  Use the same adapter and memory-window
  configuration for offline preparation and play so the driver can reuse the results.
  Graphics state combinations absent from the supplied recipes and local history can still
  require a first-use compile during play.
- For compute shaders that XCL can split, the runtime first tries the saved driver blob for
  the whole shader. A usable blob lets the GPU run it in one dispatch. If the blob is missing
  or the driver rejects it, XCL builds the split pieces. Startup preparation builds that whole
  blob, and builds the pieces only when the whole cannot be built or kept.
- A split program first seen through `ExecuteIndirect`, including a two-pass indirect mesh draw,
  is also kept in `used-indirect-split.txt` beside the DXIL cache. A later `--pipelines --used-only` pass still
  builds its direct-dispatch pieces and whole fallback, and additionally saves both its pieces and
  whole fallback under the indirect root; other split programs do not pay for those potentially
  long driver compiles.
- With a v1 PSO manifest recorded by `XCL_PSO_MANIFEST=1`, `--through-present N` builds the
  compute pipelines first used up to that recorded present, in first-use order. A missing cutoff
  or unmatched compute key stops the pass before any build. Graphics PSOs require additional state.
- **`--pipelines` size cap**: a compute program whose DXIL is over 8 MiB and that has no saved
  blob is left to the runtime instead of being compiled in the pass — those compiles take tens
  of minutes and gigabytes and stopped the pass on the biggest programs. `XCL_PIPELINE_MAX_KB`
  sets the cap in KiB (0 turns it off).
- **Without a command line** (xcl.exe opened from Explorer) XCL shows a small menu: *Choose a
  game…* (pick its exe or `MicrosoftGame.config`) or *Run again* (the last one). On an error the
  window stays open until Enter.
- XCL works on **unpacked** game files you own; it contains nothing for decrypting or
  circumventing DRM.
- **The game folder is never modified** – writes go to the overlay.
- **Switches for how a title runs** (set them in the environment of `xcl run`):
  - `XCL_SKIP_BINK`: skips the Bink 2 movies of a title that ships a `bink2*.dll` (its logos and
    intros), by taking them straight to their last frame without decoding. Off when unset or `0`,
    `off`, `false` or `no`; `all` also skips looping movies; any other value (`1`, `intro` …)
    skips the ones that do not loop.
  - `XCL_MUTE_TTS`: the title gets no Windows speech synthesis: its XAccessibility requests are
    answered by XCL's own object, which has closed captions and high contrast only. Off by
    default; any value except empty, `0`, `off` or `false` (in any case) turns it on.
  - `XCL_RAM_MB=<MB>`: a hard maximum for the process's working set; Windows then takes the pages
    used least out of RAM as it grows past it. `XCL_RAM_MB=auto` (the default): while less than
    `XCL_RAM_FREE_MB` (6144 unless given) of the system's RAM is available, the working set is
    trimmed by what is missing with a soft maximum it may grow past again (never under half of
    what it was, nor 4 GB). `auto-hard`: a hard maximum that follows the RAM available. `0`: none.
    Commit is unchanged.
  - `XCL_FRAME_INTERVAL_US`: changes the console frame clock. Unset, the title's own frame
    interval (`SetFrameIntervalX`) is kept. `0`, `off` or `uncapped` removes the cap, so
    `WaitFrameEventX` returns at once with a fresh token. A number of microseconds is an upper
    bound on the interval, never below 1000: `8333` for 120 Hz, `4167` for 240 Hz.
  - `XCL_WAIT_TIMEOUT_MS` and `XCL_GPU_WAIT_TIMEOUT_MS`, for diagnostics: the longest XCL waits
    for a `Wait32BitValueX` / `Wait64BitValueX` that nothing satisfies (2000 ms) and the
    watchdog for a GPU queue wait (5000 ms). A value that is not a number above 0 keeps the
    default. Expiry stops the title before later GPU work is submitted; it never treats elapsed
    time as proof that the waited-for work completed.
  - `XCL_SPARSE_WINDOWS=<n>` (1 to 8): the number of sparse windows (title memory the GPU sees, in
    video memory) of the `XCL_UMA_WINDOWS` layout. Unset: 3 (upstream makes it 4 with 16 windows;
    here `XCL_SPARSE_WINDOWS=4` opts in, which moves the coherent window to window 4). A title's
    `MEM_64K_PAGES` reservations go there while they fit, and plain write-watched memory, which
    shaders read as zeros, takes the rest; more windows can take more video memory.
  - `XCL_GRAPHICS_VIEW_WINDOWS=1` (16 windows; off by default): the windows after the view windows
    and the heaps' own windows (`XCL_COHERENT_HEAP_WINDOWS`) become write-watched view windows, and
    the title's graphics reservations the sparse and coherent windows have no room for go there,
    where the GPU sees them through view tiles. GPU heap accounting drops these reservations on
    release and counts plain-memory heaps separately. Off, such reservations are plain
    write-watched memory, which shaders read as zeros, as before.
- Retired two-pass mesh buffers from tracked command lists can be reused once all GPU
  submissions that used them complete, even while the title still holds the command allocator.
- Direct two-pass mesh draws can reuse one smaller record buffer across several slices when
  the memory cap is tight. Each slice keeps the draw's original mesh group IDs and checks its
  own failed-record marker before rendering. On wave32-only adapters,
  `XCL_MESH_SLICE=<MS hash>:<PS hash>:<group limit>` bounds the groups per native dispatch for
  one direct two-pass mesh pipeline. Other pipelines keep their usual dispatch sizes.
- Translated shaders are reused across XCL rebuilds when the translator sources and DXC
  toolchain are unchanged; `XCL_TRANSLATED_CACHE=0` disables that disk cache.
  Generated HLSL that differs only in comments or outer indentation shares one DXIL entry;
  an existing exact-source entry is promoted without recompiling it.
  Loading a cached shader without split pieces reuses the file buffer, avoiding a second
  payload-sized allocation.
- XCL saves an eligible driver blob when its pipeline takes at least 50 ms to build (20 ms for
  compute; `XCL_PSO_DISK_CACHE_MIN_MS` sets both), even
  after the bounded in-memory blob cache fills. This is off by default on AMD;
  `XCL_PSO_DISK_CACHE=1` forces it on, and `XCL_PSO_DISK_CACHE=0` disables it elsewhere.
  Compute blobs with different ordered static-sampler root signatures use separate entries.
  `XCL_PSO_DISK_CACHE_MAX_MB` keeps the blob files under that many MiB (no cap by default): once
  a run, the least recently used ones are removed until three quarters of the cap are left. Set
  it above the title's own set, or its pipelines are compiled again.
  Pipelines used by an earlier run are dequeued for preload before never-used speculative
  pipelines resume building ahead; demanded pipelines still overtake either kind.
- Once the in-memory driver blob cache has turned a blob away for want of room, a build too fast for the disk cache does not read its blob (`GetCachedBlob`) only to drop it. `XCL_PSO_BLOB_READ_FULL=1`: it is read, as before.
- Direct compute dispatches can split large programs into pipelines built in parallel.
  With guest LDS, single-wave groups can use any thread-group dimensions for native wave32
  and wave64 emulated on wave32.
  `XCL_DIRECT_SPLIT_INSTRUCTIONS` sets the target instructions per piece (default 12500,
  zero disables splitting). Loops stay in one piece. A strongly connected component over the
  target gets its own piece, up to four times the target. Larger components and indirect
  dispatches use the whole pipeline. A chained dispatch runs in slabs of groups that share one
  scratch buffer of at most `XCL_SPLIT_SCRATCH_MB` (default 256); the chains of one recording
  share it, and `XCL_SPLIT_SCRATCH_TOTAL_MB` (default 384) bounds what all recordings not yet
  reset hold together (past it a dispatch runs in smaller slabs).
- The pipeline (`xcl-pso*`) and shader compiler (`xcl-dxc*`) workers run below the normal
  priority, so the game's own threads go first; the worker of a pipeline a game thread waits for,
  and the compile it waits for, go up to normal for as long as it does.
  `XCL_LOW_PRIORITY_WORKERS=0` keeps them all at normal priority.
  The direct translator's threads (`xcl-dxil-translate`) and the helpers building a split program's
  pieces run at the priority of the pipeline they build and go up with it;
  `XCL_TRANSLATE_PRIORITY=0` starts the translator threads at normal and leaves the helpers alone.
  A worker goes back down only after it let go of the locks game threads take, and the worker of
  a waited pipeline only once the pipeline is built; `XCL_PRIORITY_DROP_UNLOCKED=0` keeps the old order.
  A game thread's wait for a pipeline ends at its deadline (start plus budget), and its log lines
  are written by a thread of their own; `XCL_PSO_WAIT_DEADLINE=0` checks the budget as before.
- `XCL_TITLE_PRIORITIES=1` (off by default, for A/B runs): a game thread that asks for the idle
  priority runs at the lowest instead (where its lowest-priority threads already run), so that it
  is not starved behind every other thread on the PC. It takes turns with the preload and backlog
  pipeline workers and stays behind below-normal pipeline builds, XCL's other workers and the
  game's normal threads; `GetThreadPriority` answers idle. Other priorities pass as they are.
  `xcl.log` has an info line for each thread raised (`asked for priority -15 (idle), runs at -2`).
- Pipelines whose shaders have the same bytes share one copy of them while they wait to be built
  or are kept for rebuilding; `XCL_PSO_BLOB_INTERN=0` gives each pipeline its own copy.
- Huge pipelines (translated DXIL of `XCL_HUGE_PSO_BYTES` or more, default 262144) built on the
  background `xcl-pso*` workers take turns in the driver's compiler: `XCL_HUGE_PSO_CONCURRENCY`
  at once (default 1, maximum 64). Pipelines of 4 MiB or more use a separate one-wide lane so
  they cannot occupy the ordinary huge-pipeline slot; one of them can therefore run next to the
  ordinary ones, and each gated compile starts only with 3 GB of commit free. Smaller pipelines
  and those a game thread waits for never wait. `xcl.log` shows each huge one as a numbered
  `driver compile start #K` / `driver compile finish #K: … PSO, N B DXIL, M ms` pair (compute
  ones with `record HASH`, the console record's hash that `--measure-pso` and
  `--export-hlsl --record-hash` take), with whether it was gated and how long it waited;
  `XCL_PSO_TRACE=1` logs every driver compile, and adds to each `D3D12.X: pipeline wait:` line
  the build's translation wall and CPU time, its worker's CPU time, whether its shaders came from
  the translated cache and its dispatch-chain pieces, plus its worker's priority, each translator
  thread and piece helper running for it (thread id, priority, CPU and wall ms), the translations
  running for all builds and the phase of each piece; the build's phase then names `translate`
  (one of its translator threads runs; with `XCL_TRANSLATE_PRIORITY` on) and `pieces` (it waits
  for its pieces), and a build whose pieces run at once shows the furthest-along piece's phase
  instead of the one set last. A huge compute program the driver refuses is
  logged with the driver's verdict (`the driver refused the compute PSO of record HASH … with
  0x…`): its dispatches are skipped.
  On AMD, cold 128–256 KiB compute pipelines use a separate lane (three background / four
  wanted at once on hosts with at least 32 GiB RAM, two / three below that), configurable with
  `XCL_MEDIUM_PSO_CONCURRENCY` and `XCL_MEDIUM_PSO_WANTED_CONCURRENCY`.
- A loop in a translated compute program run by a Dispatch (not ExecuteIndirect) is ended
  after its dispatch's share of passes for each entry (between 1024 and 65 536 a thread, fewer the
  more threads the dispatch has; the direct DXIL translator ends the thread's program there), so
  one that runs away does not hold the GPU past the time Windows gives it. With the direct
  translator a thread also runs at most four such shares in all its loops together (nested
  loops, loops one after another, and the compact form of programs of 20 000 instructions and
  more, which counts no entry); `XCL_DXIL_LOOP_SHARE=0` leaves it the thread's 65 536 passes
  in all, and `XCL_DXIL_LOOP_GUARD=<n>` sets those 65 536 (`0`: no loop guard at all).
  `XCL_PER_LANE` keeps only the thread's 65 536 passes in all. `XCL_DISPATCH_LOOP_BUDGET=0`
  leaves every loop the thread's 65 536 passes, as before (to compare).
- The direct DXIL compact form accepts tables up to 12 288 words on NVIDIA and 32 768 elsewhere.
  `XCL_COMPACT_TABLE_WORDS` sets the cutoff from 1 through 32 768. The translated cache keys
  distinguish different cutoffs.
- When the GPU hangs or the device is removed, XCL writes the console shaders of the draws and
  dispatches of its last two frames that took the direct DXIL translator (at most 32) to
  `hang-fallback.txt` in the title's cache folder; the next runs translate those through HLSL
  and DXC instead, with a line in `xcl.log` for each. Delete a line (or the file) to give a
  shader back to the direct translator; `XCL_HANG_FALLBACK=0` neither reads nor writes it.
- A D3D12 device removal logs DRED's page fault in `xcl.log` (on by default, `XCL_DRED=0`:
  off) and, with `XCL_DRED=1`, GPU breadcrumbs too. It also logs XCL's
  device-level calls in flight and its last 32 (tile mappings, heap and resource creation,
  residency, Map / Unmap, its own submits and signals) with their arguments, and names the first
  call after which the device was found removed (`XCL_DEVICE_CALLS=0`: off).
  `XCL_DEVICE_CALLS_TITLE_EXECUTE=1` adds the native title submits in flight and the last 32
  returns from the driver's CPU call, with queue, chunk, and first physical list. It adds no
  device polling or GPU completion checks. With `XCL_DRED=1`
  XCL examines up to 4,096 command lists and reports up to 64 unfinished lists, starting with
  those on which the GPU completed at least one operation. For each, it names the translated
  pipeline bound at the last operation DRED saw complete and those bound after it, by their
  console shaders' hashes (`cs`, `vs` / `ps`, `ms` / `ps`, `vs` / `gs` / `ps`).
- A heap the title makes for buffers only keeps its buffers in unified memory and gets a 64 KiB PC
  heap instead of a second one of its full size (video memory nothing was placed in).
  `XCL_SMALL_BUFFER_HEAPS=0` gives it the full-size PC heap again.
- `XCL_COHERENT_HEAP_WINDOWS` (off by default): the title's GPU heaps the coherent window
  (`XCL_COHERENT_MB`) has no room for each get a committed window of their own in the free
  slots of the 16-window aperture (6 with one coherent window), sized to the heap and made with
  the layout, so the GPU reads and writes them where the title has them (on NVIDIA a driver
  CUSTOM write-back L0 heap in system memory, else imported) instead of plain memory it never
  sees. `1` or `auto`: the sizes the last run with it stored (`cache/uma_heap_windows.txt`; the
  first run only stores them); `1277,1162,258`: these sizes in MB. At most
  `XCL_COHERENT_HEAP_WINDOWS_CAP_MB` in all (default 4096; an eighth of the RAM below 24 GB).
  The windows are pinned system memory, committed from the start.
- XCL's video-memory heaps get a residency priority by what they hold: high for render targets, depth buffers, UAVs and sparse/GPU-view tiles, low for sampled textures' pages (in heaps of their own), so over the budget Windows moves sampled textures to system memory first. `XCL_VRAM_PRIORITY=0`: no priorities and shared heaps, as before.
- The pool heaps of the textures' 64 KiB pages are 16 MiB each; `XCL_VRAM_POOL_MB=64`, `32`, `8` or `4` makes them that size instead (any other value: 16; 64 is the size before). A heap gives its video memory back only once it is empty, so smaller heaps waste less, for more `CreateHeap` calls on the submit thread.
- Small sampled textures the shared pages do not take, and those under 64 KiB on the console with no 64 KiB page of their own (each of their PC tiles was a private 64 KiB tile, shared only by placements at the same address), go on 4 KiB placements in 4 MiB heaps of XCL's own instead of 64 KiB tiles or committed resources. A later sampled texture at the same address that fits is placed over the same 4 KiB units (an alias, as on the shared pages); none is put there where a texture on the shared pages already is at its address. `XCL_SMALL_TEXTURES_FIRST=0`: the under-64 KiB ones try the shared pages first; `XCL_SMALL_TEXTURES=0`: none, as before.
- A texture made for a view by address is made once per address and description even when two threads ask at once: the second one made is released. `XCL_VIEW_AT_RECHECK=0`: the second replaces the first, which is never released, as before.
- Sampled title textures (2D, one slice) get video memory backing as their mip levels stream in. A view by address that starts at a smaller mip can limit placement and upload to the bytes of those resident mips, keeping adjacent packed textures separate. Wider views expand the upload range while the resource lives. XCL_TEXTURE_LEVEL_PAGES=0 uses immediate backing for ordinary placements; views with a resident extent still use lazy backing.
- Texture streaming rechecks sample physical backing pages when the title maps them separately from the texture view. Initial samples and later rechecks share a per-frame read allowance.
  Zero-filled mip uploads in a batch share one staging span and still clear any mapped tiles.
- When releasing an already shadowed placement leaves an older sampled texture uncovered, XCL restores the older texture before the next upload if a live shared descriptor still names it.
  When the title unmaps memory under such a texture, it goes up again at the next submit and its
  levels that are zeros now give their pages back. `XCL_TEXTURE_UNMAP_RELOOK=0`: only a write or first use brings that look, as before.
- A sampled texture on the shared pages (the textures made for views by address among them) whose own pages the title unmapped, decommitted or freed all, with nothing backing them now (nor, for one not 64 KiB aligned, the page of its first bytes, where its smallest mip levels lie), leaves them, as a render target does (`XCL_VRAM_WITHDRAW_UNMAPPED`): its video memory goes back. It comes back, and goes up whole, when the title maps memory under it again, writes that memory, uses it in a barrier or copy, or makes a view of it by address. Only textures kept in step with the title's memory alone (not GPU-written). `XCL_VRAM_WITHDRAW_SAMPLED=0`: they keep their pages, as before.
- Lazy mip groups withdrawn together from one texture use one tile-mapping call and one fence mark.
  Their backing stays held until that mark completes, then the tiles cool 2 s before reuse.
  Set `XCL_LEVEL_GIVEBACK_IDLE=1` to first keep them at their address for 2 s, starting at fence completion.
- A GPU-written texture with level pages whose whole memory the title freed with VirtualFree (still gone at the next submit, no GPU write captured or submitted since) is counted on the `over title-freed memory` line. `XCL_TEXTURE_FREE_FORGETS_GPU=1`: it also forgets the GPU's writes and goes up whole, giving back its pages; `0`: nothing is tracked; default `count`.
- A texture upload reading memory the title committed only part of asks Windows about its regions once per
  texture, not once per 64 KiB read. `XCL_READ_COMMIT_MAP=0`: per read, as before.
- Which levels of a 2D texture of one slice with level pages have texels is decided from the raw bytes of the
  levels an upload touches, up to the first word that is not zero, leaving memory that is not committed unread.
  `XCL_LEVEL_TEXELS=whole` (or `detile`): all its levels are checked in place at each upload, as for other textures.
- An upload of such a texture leaves out its levels that have no pages yet (their copies would be dropped);
  a later write to those levels sends them, not all of the texture. `XCL_LEVEL_SKIP_UNMAPPED=0`: they are copied, and the texture's next write sends all of it, as before.
- A GPU copy or resolve into one level of such a texture gives pages only to that level's group; the groups it leaves out are on the `target pages split` line. `XCL_GPU_WRITE_LEVELS=all`: all its levels get pages, as before.
- A texture the GPU wrote and the title reads goes back to its memory one `NtWriteVirtualMemory` per
  run of changed pages, its pages checked with one working-set query. `XCL_DOWNLOAD_NTWRITE=0`: one
  `VirtualQuery` per memory region and one `WriteProcessMemory` per run within it.
- Texture upload buffers (write-combined system memory) are bounded: at most 128 MB kept free (`XCL_UPLOAD_FREE_MB`, 512 before), a submit waits past 256 MB in flight on its queue and in earnest past four times that (`XCL_UPLOAD_INFLIGHT_MB`, 512 before), every queue's finished uploads come back at each submit, free buffers unused for 5 s and those above 64 MiB are released, each only after its queue's fence passed it. In-flight uploads also keep their destination textures until GPU completion. A device-removed fence result cannot recycle an upload. `XCL_UPLOAD_AGE_S=0`: reusable buffers are kept until the cap pushes them out, including buffers above 64 MiB. Completed uploads still release their destination textures and mappings.
  Title texture uploads fetch current destination states after staging, inside the queue's submission turn. They use the original selection's ownership to skip a replacement or intervening GPU write while preserving textures already pending at selection.
- A texture upload checks that its queue waited for the current tile mappings before submitting its copies. Its mapped destinations stay backed until the upload finishes. A changed mapping or an upload to the same mapped texture on another queue defers the new batch for retry.
- When local video memory reaches its budget or commit comes within 2 GB of the job's limit (the system's without one), XCL trims its own slack until it has not for 10 s: no spare empty video memory pool is kept, retired sparse pools go as soon as their fence has passed, the upload caps are halved (a quarter of the free list) and idle upload buffers over that cap go. Eviction preserves one largest reusable buffer that fits the smaller cap. A `vram governor` line in `xcl.log` says how much was trimmed. No tile is refused. `XCL_VRAM_GOVERNOR=0` turns it off.
  It starts 384 MB under the budget, and also when the system has under 1.5 GB of physical memory available; while local video memory is over that line, idle texture pages only sampled textures used go back to the pools at once (withdrawn targets' after 2 s instead of 10), and two-pass buffers kept for reuse that no recording took again in two frames (at least half a second, at most 2 s) are released. `XCL_VRAM_HARD_BUDGET=0`: at the budget and the commit limit only, slack only, as before.
- Parked sparse tiles stay mapped until the title queues pass their completion marks. The sparse queue then unmaps them and signals before their backing memory can be reused or released. Title queue marks normally go out after the sparse locks are released. `XCL_QUARANTINE_MARKS_INLINE=1` keeps the existing inline signalling option for comparisons.
- `XCL_SPARSE_HOLE_CHECK=1` checks dirty pages that sparse accounting still marks as holes. If Windows has a readable page and the tile has video memory, XCL uploads a full snapshot before recognizing the page as committed. The sparse diagnostics count dirty holes and confirmed resends separately.
- `XCL_GATE_SIGNALS_ON_COPIES=1` holds CPU-visible title fence completion until earlier sparse
  readbacks have published their CPU bytes. This applies to completion queries, events, and the
  title's mirrored fence cells. Native GPU waits still use native fence values.
  XCL reports and stops the title if a required sparse readback cannot be submitted or completed.
- Sparse uploads submit dirty bytes once when `XCL_SPARSE_ONE_LIST` combines tile clears and copies; the combined path no longer repeats the dirty upload afterward.
- File-backed DirectStorage requests are read and decoded in parallel on the CPU by a shared pool:
  plain reads, zlib, and BCPack after zlib or alone, into virtual memory or physical pages. A
  queue's status, signal and event entries keep their place and complete when everything before
  them has, while the requests behind them are already read and decoded; a request started that
  way that the title cancels before its turn is dropped. Half the logical processors (4 to 8)
  and a shared 128 MiB staging budget by default (`XCL_DSTORAGE_WORKERS`,
  `XCL_DSTORAGE_MEMORY_BUDGET_MIB`); requests retire in queue order; a `DirectStorage pool` line
  with `XCL_ACTIVITY`. `XCL_DS_POOL_ALL=0`: only zlib into virtual memory goes to the pool (four
  workers, 32 MiB), and every other entry first waits for it, as before.
  `XCL_DSTORAGE_PARALLEL_DECOMPRESS=0` decodes them on each queue's thread, one at a time.
  `XCL_DSTORAGE_FILE_IO=1` adds bytes returned by file reads before decompression to the
  `XCL_ACTIVITY` log, with the busiest file paths in each interval. Windows cached reads
  count here too. Use a physical disk trace to measure SSD transfers and paging.
- A DirectStorage destination outside XCL's own windows (the title's CPU memory) is checked with
  one `QueryWorkingSetEx` over its pages before VirtualQuery, which walks a committed region of
  gigabytes for 20-40 ms; VirtualQuery answers only for pages not resident, and a request the
  pool prepared is checked again in the working set only, its write failing without a fault on
  memory taken away meanwhile. `XCL_DS_WS_CHECK=0`: VirtualQuery for every check, as before.
- The DirectStorage decode pool takes the work of high and realtime queues first (first in, first
  out within a priority), runs it and those queues' threads above normal thread priority, and
  low and normal queues leave a quarter of the staging budget to them. `XCL_DS_PRIORITY=0`: one
  first-in-first-out list for all queues at normal priority, as before.
- Bottom-of-pipe writes into the title's own memory are checked against the working set, with
  VirtualQuery only for pages out of it; `XCL_CPU_WRITES_QUERY=1` restores the VirtualQuery checks.
- The thread that walks the title's memory for CPU writes leaves out the blocks the looks before a
  submit take anyway, and parks before each of its calls while a look runs.
  `XCL_WATCH_WALK_SKIP_HOT=0`: it walks them too and spins between its 32 MiB steps, as before.
- A block of the title's memory found written stays in the looks before a submit while it was found under 1.5 s ago or fewer than 4 presents ago (up to 10 s), so memory written once a frame, or one frame in two or three, at under 1 fps stays in them. `XCL_WATCH_HOT_PRESENTS=0`: by the 1.5 s only, as before (`=N`: N presents).
- A look's run across the watch ranges of one allocation leaves out stretches of more than 8 MiB between two ranges (memory nothing watched lies in); all of the ranges it covered stay covered. `XCL_WATCH_XGAP_MB=64`: bridged up to the in-range gap (`XCL_WATCH_GAP_MB`, 64), as before.
- A texture with written pages goes up with all of them when its submit's look took all of its memory; otherwise its written pages are asked for first. `XCL_ALL_HOT_TAKEN=0`: when its blocks are in the hot set, which may have gained blocks after the look took its runs, as before.
- While a submit looks for CPU writes, a thread of its own does the part of the submit's update that needs no written page: the sparse windows' own update, the texture page mappings, and the textures new since the last submit, which go up whole. `XCL_LOOK_OVERLAP=0`: after the look, on the submitting thread, as before.
  A sparse retry requested by that thread after the foreground update finishes is retried before the title's lists are submitted; an exhausted retry or untracked GPU work remains a failed preparation.
- The queue's page mappings (`CopyPageMappingsBatchX`: a title maps the pages its texture streaming
  fills into its GPU views) are applied: a GPU-view page shows the physical page mapped into it.
  `XCL_PAGE_MAPPINGS=0` turns them off (the call is ignored and a GPU-view page shows its CPU view at
  the same offset, as before).
- Releasing physical pages returns unused per-page home backing immediately; live sibling pages remain allocated, including after repeated frees.
- GPU-owned tiled textures placed over the same physical title page share its video-memory tile, including explicit home mappings and guest aliases after the CPU copy moves.
- A physical page's home in a sparse window gets video memory of its own only while the title maps the page at its home (only the title's addresses there read it; GPU views have tiles of their own): a page that goes home after an unmap, or that DirectStorage fills by page number, is kept there for the CPU only, and is listed with all of its bytes once the title maps it at home. `XCL_HOME_TILES=1`: every committed home gets its tiles, as before.
- Every run writes `report.json` (called stubs, unknown D3D12.X slots and interfaces, XGameRuntime
  classes asked for, shader statistics, audio formats, crash).
  `d3d12.presents` counts presentations, not visible content. With `XCL_FRAME_DUMP=N` (`N > 1`),
  the existing optional frame dumps also set `d3d12.last_frame_dump`: the latest sampled frame's
  zero-based index, source dimensions, DXGI format, sample step, sample count and `non_dark_samples`
  (decoded 8-bit R+G+B > 30). The field is `null` until a frame is sampled; `non_dark_samples` is
  `null` if its format cannot be decoded. Intermediate render-target dumps do not update it.
  Sampling uses every fourth pixel in each direction (`XCL_FRAME_DUMP_FULL=1`: every pixel).
  `XCL_DUMP_TARGETS=<draws>[,<frames>]` logs, for the first frames with that many draws and dispatches,
  each render target and the depth buffer drawn into (draws ran / stand-in / PC / skipped) and dumps
  the eight drawn into most (`target<k>_<n>.bmp`); `XCL_DUMP_AFTER_S=<s>` waits `s` seconds first.
  `XCL_DUMP_ON=<file>` waits for `file` instead: each time it appears (looked for every 15th present
  and removed), the next frames are dumped, so `touch /tmp/dump` at a scene dumps that scene (under
  Wine the path is the title's, `XCL_DUMP_ON=Z:\tmp\dump`).
  `XCL_CAPTURE_FRAME=<draws>[,<s>]` writes the command stream of the first frame with that many draws
  and dispatches (`s` seconds after the first present at the earliest) to `capture_<frame>/` next to
  the log: `frame.jsonl` (every submit, barrier, copy, clear, draw and dispatch in the order the GPU got
  them, with render targets and root arguments), `resources.jsonl`, `pipelines.jsonl`, the pipelines'
  shaders translated again and `summary.txt`. Every frame is recorded until then, which costs time.
  `XCL_GPU_TIMES=<frames>[,<s>]` times every draw and dispatch of the next `frames` busy frames (from
  `s` seconds after the first present) with GPU timestamps and logs the 60 programs that took the
  most GPU time per frame (`D3D12.X: GPU times:` lines); the times are coarse, fine for ranking.
  A coarse sample can miss detail; a non-dark sample does not establish correct rendering or gameplay.
  With `XCL_STALL_TRACE=1`, `report.json` also contains versioned aggregate counts, total/max time and
  log2-nanosecond histograms for coarse runtime stalls, plus a bounded list of the newest spans of at
  least 50 ms. The tracing is off by default.
  `XCL_STALL_TRACE_DETAIL=1` includes high-frequency draw, dispatch, binding, descriptor/view,
  barrier, copy and command-list lifecycle recording costs on the title's first observed submitting
  thread; it also enables the coarse trace. Use it only for a diagnostic run because every recorded
  call reads the clock and updates counters.
  `XCL_GPU_TIMING=1` times each native title `ExecuteCommandLists` chunk on the CPU. The count and
  slowest duration/list count are written to `report.json`; chunks taking at least 50 ms are logged
  (`XCL_GPU_TIMING_MS` changes that threshold). It also retains a bounded set of exact
  queue-generation fence receipts and polls them without waiting while collecting the report.
  Tracked, completed and pending receipt counts are reported separately, along with exact-marker
  failures, receipts discarded on tracker contention and pending receipts evicted at the capacity
  bound. They are the correlation foundation for GPU timestamp durations, not GPU timing samples.
- **Diagnostics for a bug report** (all off by default; set them in the environment of `xcl run`):
  - `XCL_RUN_SECONDS=n`: the title ends itself after `n` seconds, with the GPU drained and
    `xcl.log` and `report.json` written, so a run of a fixed length can be attached. A value that
    is not a whole number is ignored.
  - `XCL_ACTIVITY=1` (any value turns it on): every 2 seconds `xcl.log` gets an `activity (2 s)`
    line with what the title did in that time (presents, submits, draws, dispatches, frame-event
    waits, DirectStorage requests), a `memory:` line with the process's commit and video memory in
    use, a `memory by owner` line splitting the known XCL allocations from `other` (commit: upload
    staging, lazily committed pages, pipeline shader copies, the views-by-address map), and sampled
    texture resident / SRV-addressable / virtual texel totals. It also reports completed background
    pipelines retained behind stand-ins and how many frames ago they were last used, and the
    active foreground time plus
    serialization wait spent looking for CPU writes before submits (write-watch bytes/ranges/pages,
    sparse queue/fence-state/copy phases and zero/dirty volume, upload-gate wait/hold time split
    between submit preparation and synchronous readback, and other refresh work). A negative
    `other` exposes an overlapping or stale sample; unavailable
    adapter segments say `unknown`. Where the lines stop changing is where the title stopped.
    Video memory also lists the two-pass buffers in use and kept; every 10 s a `title memory
    alive` line gives the title's heaps and committed resources still alive by heap type (with
    `XCL_MEM_TRACE` on), and a `late releases held` line what waits for the queues by kind and
    the oldest batch's age. An owned sparse resource keeps its memory reservation through
    late release; decommit is queued after the resource's native release. Failed signals and
    removed-device fence values do not retire held batches. Once, at the first sample, a 256 MiB DEFAULT heap made and let go
    logs whether local video memory is charged to the process commit.
    Sparse readback failures leave the CPU view untouched. An already submitted copy whose completion signal fails
    keeps its buffer and source mappings until a covering signal on the same live queue completes.
  - `XCL_MEM_TRACE=1` (also on with `XCL_ACTIVITY`; `XCL_MEM_TRACE=0` turns it off): every 10 s, from counters only, the process's and the job object's commit, peak and limit, local and non-local video memory with their change, and XCL's upload staging (filling, in flight, free), sparse readback and staging buffers and coherent-window heaps, then the sparse-window blocks by owner, `sent` hash boxes, the title's physical pages, the title's heaps and committed resources by heap type, pipelines built by preload, backlog or first use (with those still unused) and `HeapSummary` over the process heaps; each texture upload buffer made or released is logged with its mapped address (the first 256, then at powers of two).
  - `XCL_PSO_PRESSURE_OBSERVE=1`: every 2 seconds, shadow the compute-pipeline eviction policy
    without changing residency. It retains rebuild inputs and logs bounded policy outcomes when
    adapter-local usage reaches 90% of budget. `XCL_ACTIVITY` is not required.
  - `XCL_PSO_PRESSURE_EVICT=1`: enable that policy. At most one rebuildable non-console compute
    pipeline unused for 600 frames and resident for 60 frames is evicted per sample (at most 32
    candidates scanned and 8 exact transactions attempted); demand restores its exact identity.
    Eviction stops below 75% of budget. This experimental opt-in takes precedence over observe mode.
    `report.json` records cumulative detach, owner-retirement and restoration totals under
    `d3d12.pipeline_pressure`. A generation-owner release means XCL issued COM `Release`; it does
    not prove that the driver immediately reclaimed the allocation or video memory.
  - `XCL_LOOK_STATS=2`: every 10 s, XCL's and the title's address-space calls (VirtualQuery,
    GetWriteWatch, …) by kind and thread role, and the ten call sites that took the longest.
    Every 1024 submits it also logs the parts of the submit refresh and of its texture uploads,
    the reads of title memory with holes and why textures went up whole (`submit cost, …`).
    Every 10 s a `look misses` line: pages looks took from blocks the walk made hot again (and how long and how many submits after they cooled), reheats by time and presents since cooling, the gap between looks finding writes in a block, walk finds next to hot blocks, the bytes a look would cover with 2 MiB / 256 KiB blocks and 4/16/64 MiB gaps, and `written_pages` peeks from texture uploads; it changes nothing.
  - `XCL_ASYNC_REFRESH=count`: every 10 s, how many title submits carry no sparse or texture effects (what an asynchronous submit refresh could leave running), each other reason counted on its own, the page mappings and Signals between submits, parked sparse flushes, shared-view epoch skips and the median time from a submit to the title's next CPU wait on a fence signalled after it. Counters only; any other value is off.
  - `XCL_THREAD_DUMP_AT=s1,s2,…`: at each of those seconds after the start, the state of every
    thread of the title goes into `xcl.log`, for a title that stalls.
  - `XCL_TRACE_FAULTS=1` (any value): the first 32 access violations are logged as they are raised
    (read, write or execute, the address, some registers and the callers on the stack), before the
    title's own handlers see them – for a title whose crash filter ends the process without a trace.
  - `XCL_TRACE_MEM=1` (any value turns it on): the title's memory allocations of 64 KiB or more
    are logged, the first 60 (`XCL_TRACE_MEM=n` with `n > 1`: the first `n`). The same variable
    also logs XCL's own allocations of 1 MB or more in the title's committed memory window, and
    the ones that fail.
  - `XCL_TRACE_IMPORTS`: logs the arguments and the result of every call of the imports it names.
    A comma-separated list: `1` or `hle` for every function XCL implements (also what a list with
    no word to add means), `all` for the system's functions too (short runs only), any other word
    is the start of a `dll!Function` name to add, and `-word` one to leave out; the name is the
    DLL's file name with its extension and case does not matter, so for example
    `hle,-kernelx.dll!GetTickCount,gameinput`.
  - `XCL_D3D12_TRACE=1` (any value): every call console code makes to a public D3D12.X method is
    logged with the interface and method name. Very verbose: use it for a short run.
- Title data: `%LOCALAPPDATA%\XCL\<title>\` (`%XCL_DATA_ROOT%`): `xcl.toml`, `overlay\`, `saves\`,
  `pls\` (the title's `S:\`), `temp\` (`T:\`), `cache\`, `logs\xcl.log`, `logs\report.json` (the
  previous run's: `xcl.prev.log`, `report.prev.json`). The launcher resolves a relative
  `XCL_DATA_ROOT` before starting the host in the game directory.

</details>

## Reproducible cold and warm runs

On a clean commit, build and run the same title once with fresh XCL caches and once with those
exact caches warm:

```powershell
.\scripts\perf-run.ps1 -Game 'D:\Games\SomeTitle' -OutDir 'D:\xcl-perf\run-1' -Seconds 120
```

The script builds `xcl` in release mode and refuses a dirty worktree or a non-empty output
folder. Both runs use a new temporary `XCL_DATA_ROOT` and `XCL_DXIL_CACHE`; the warm run reuses
the cold run's directories. They are deleted afterwards, and existing user caches are never read,
changed, or deleted. The output folder contains only each run's `xcl.log` and `report.json`, plus
a versioned `manifest.json` with the commit, run order, hardware/toolchain, selected XCL
environment, cache identity, durations, and exit status. It contains no game files or cache data.

The manifest identifies the workload with a SHA-256 metadata fingerprint over its sorted relative
file paths, lengths, and UTC modification-time ticks. Only the fingerprint and its algorithm/version
are recorded; the inventory's file names and absolute paths are not persisted. This is a metadata
fingerprint, not a content hash: a content change that preserves the path, length, and modification
time is not detected.

The manifest calls these states **XCL-cold** and **XCL-warm**. GPU driver caches are
driver-controlled and are explicitly recorded as `uncontrolled`; this is not a fully cold-driver
benchmark.

Compare two completed artifact folders without modifying them:

```powershell
.\scripts\perf-compare.ps1 -Baseline 'D:\xcl-perf\main' -Candidate 'D:\xcl-perf\change' > comparison.json
```

The console shows raw cold/warm duration, exit/timeout state, stall totals/counts/maxima, the five
compute-build coalescing counters, and ranked-preload submissions, starts and promotions. The
allocator section also reports execute/chunk topology, retirement-signal outcomes, mark writes and
allocator-state lock timing. Sparse upload-gate submit/readback wait and hold times are summed from
the activity log; artifacts from older builds label those counters missing rather than zero. The
redirected JSON keeps those values, raw deltas, and stall log2
histograms. Missing reports or preparation summaries and unsupported preparation versions remain
explicit states; they are not treated as zero. The tool
refuses different workload fingerprints or identity algorithm/versions, run order, requested
duration, runtime environment, system, GPU, or GPU driver. Missing reports and stall summaries are
labelled as missing; it does not infer significance or percentages.

## Tests

```powershell
.\scripts\test.ps1                         # build + benchmark smoke + all workspace tests
.\scripts\perf-run.tests.ps1               # cold/warm runner fixture (no game is run)
.\scripts\perf-compare.tests.ps1           # comparison fixture (synthetic artifacts)
cargo bench -p xcl                          # synthetic performance benchmarks
cargo bench -p xcl --bench core             # run one benchmark target
cargo bench -p xcl --bench core -- --json   # one versioned JSON object per result
cargo run -p xcl --bin xcl-bench-compare -- baseline.ndjson candidate.ndjson --max-regression-percent 5
```

Benchmarks use generated inputs and public XCL APIs; they do not require game files or a title
executable. The dependency-free harness prints median, mean and minimum time plus throughput; a
positional substring selects benchmarks, and `cargo bench -p xcl -- --test` runs every closure once
as a fast smoke check. `--json` emits newline-delimited, versioned records containing the sample
count and iterations, nanoseconds per iteration, optional throughput, and the build profile,
build profile, effective optimization level, debug-assertion setting, Rust compiler, OS, architecture
and CPU identity used for the run. The build fields describe the compiler invocation that produced
the benchmark, not whichever `rustc` is on `PATH` when it runs. `XCL_BENCH_PROFILE`,
`XCL_BENCH_OPT_LEVEL`, `XCL_BENCH_DEBUG_ASSERTIONS`, `XCL_BENCH_TOOLCHAIN`, `XCL_BENCH_OS`,
`XCL_BENCH_ARCH` and `XCL_BENCH_CPU` override those identity
fields for reproducible CI; set the CPU override on systems where automatic detection reports
`null`. The records are suitable for saved baselines and automated comparisons.
`xcl-bench-compare` requires an explicit allowed regression
percentage, compares the observed medians, and exits 1 when any benchmark exceeds it. It refuses
different benchmark sets or optional environment/hardware metadata. This is a deterministic
threshold check, not a claim of statistical significance.

Unit tests, an end-to-end test with our own "console title" (`tests/testtitle`) and GPU tests
(D3D12, SM 6.6; skipped without a GPU / DXC; `XCL_ADAPTER=1` or `XCL_ADAPTER=radeon` picks
another adapter than the first high-performance one, for titles too). A GPU test that cannot run on
the adapter (no GPU / DXC / wave64 / mesh shaders) passes too, but prints `SKIPPED <test>: <reason>`.
`scripts/test.ps1` counts them at the end. For GPU tests that use `runner::skip_test`,
`XCL_REQUIRE_GPU=wave64` allows only `no mesh shaders` skips, and `XCL_REQUIRE_GPU=mesh` allows
only `no wave64` skips. `XCL_REQUIRE_GPU=wave64,mesh` turns every skip from that helper into a failure.
Tests on real game data are opt-in through
environment variables pointing at your own files – `XCL_SAMPLE_RPF` (shader pack),
`XCL_SAMPLE_DLLS` (the game's console DLLs), `XCL_SAMPLE_TTPF` (an RDS5 texture archive, checked entry by entry),
`XCL_SAMPLE_BCPACK` (a folder of BCPack streams `<name>.bc<mode>` with a reference decoder's blocks of each, `<name>.vic<mode>`), `XCL_SAMPLE_BK2` (a movie), `XCL_SAMPLE_BVH4`, `XCL_SAMPLE_AWC` (a sound) – described in `HANDOFF.md`; without them those
tests pass without running anything (`scripts/test.ps1` lists the ones not set). No game data is
part of the repository.

## Contributing

This is a personal system-tuned fork (`MatyEjsr/xcl-ultimate`). Contributions, bug reports, and
RTX/Windows tuning notes are welcome via [GitHub Issues](https://github.com/MatyEjsr/xcl-ultimate/issues)
and pull requests – see [`CONTRIBUTING.md`](CONTRIBUTING.md) for license and testing expectations.

<p align="center"><img src="assets/readme/divider.svg" width="100%" alt=""></p>

## Licenses

**GPL-3.0-or-later** (`LICENSE`); third-party sources: `THIRD_PARTY.md` (including AMD's
machine-readable ISA, AMD addrlib swizzle patterns, LLVM disassembler tests, VIctory, FFmpeg,
libHttpClient headers). WinDurango serves only as a reference – no code is ported from it. The
repository contains no headers or binaries from the console SDK.

The artwork in `assets/readme` is drawn for this repository and under its license. XCL is an independent
project: it is not affiliated with, endorsed or sponsored by the owners of the trademarks named here,
which are named only to say what XCL runs and what it runs on.
