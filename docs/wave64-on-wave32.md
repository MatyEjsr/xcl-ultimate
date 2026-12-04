# Wave64 console programs on 32-lane GPUs

Status: implemented for compute / kernel mode, the mesh (NGG) first pass and ES+GS
(`gpu/recomp/emit.rs`, `PRELUDE_X64`); wave64 VS / PS, which cannot be paired, get the values
of the lanes ≥ 32 they read instead (`upper_lanes.rs`, "Vertex and pixel shaders" below).
A compute or mesh program whose result does not depend on the cut runs without the exchange
in the direct translator ("Lone halves" below).
The native path is untouched: the form below is only
generated when the adapter cannot run 64-lane waves (`D3D12_FEATURE_DATA_D3D12_OPTIONS1`
`WaveLaneCountMax < 64`, e.g. NVIDIA, whose D3D12 range is 32..32). On such an adapter a
`[WaveSize(64)]` compute shader is rejected at PSO creation, so until now wave64 compute
programs were refused there, and mesh / ES+GS programs ran as two independent halves only
when they had no cross-half operation (`geometry_wave32_hazards`) and were refused otherwise.

## Execution model it relies on

The recompiler runs every console lane through every instruction; EXEC only masks writes.
Branches are scalar (SCC, VCC/EXEC == 0, SGPR values), so control flow is uniform per
console wave as long as every scalar value is identical in all of the wave's threads.
Scalar values come from scalar code (identical when its inputs are), from scalar memory, and
from a handful of vector → scalar instructions: masks (`v_cmp*`, carries – all through
`ballot()`), `v_readlane` / `v_readfirstlane` (through `rla()`), and nothing else. Cross-lane
vector reads (DPP16, DPP8, `ds_swizzle`, `v_permlane(x)16`, `ds_bpermute`) also go through
`rla()`.

## The form

One console wave64 = two hardware wave32s of the same thread group ("halves"): the console
group keeps its `numthreads` and the shader gets `[WaveSize(32)]`. Which hardware threads
play which console thread is decided at the start (`xcl_x_thread`): the threads of a group
are interchangeable, but the console forms its waves from consecutive thread indices and
the PC GPU need not – on the RTX 5070 Ti, 1-D groups get consecutive `SV_GroupIndex` values
per wave, an 8 × 8 × 4 group does not. Each hardware wave takes the next 32 console threads
from a groupshared counter as it arrives (a partial wave the last ones), and the program
gets that console thread's ids (v0..v2 in compute, the vertex slot in mesh mode). Console
lane = console thread % 64, half = bit 5, console wave = console thread / 64.

Per-lane code is unchanged. The two halves meet ("exchange") exactly where a value has to be
whole-wave:

| operation | exchange |
|---|---|
| `ballot()` (every mask: `v_cmp*`, `v_cmpx*`, carries, EXEC at entry) | one word: each half gives its 32-bit ballot, both get the 64-bit mask – unless the mask is only read lane by lane (below) |
| `v_readlane`, `v_readfirstlane` (lane index uniform) | one word: each half gives the value of lane `l & 31`, the half that owns `l` wins |
| `ds_bpermute` (any lane) | 32 words: each half gives its lanes |
| DPP16, DPP8, `ds_swizzle`, `v_permlane(x)16` | none: the ISA keeps them inside a 32-lane half (`WaveReadLaneAt(v, l & 31)`) |
| `s_load*` / `s_buffer_load*` with GLC (or DLC) | up to 16 words: half 0's values for both (memory another wave writes may change between the two halves' loads; without GLC the console's scalar cache is not coherent either, so plain loads are read by both halves) |
| an LDS access (`ds_read*`, `ds_write*`, the LDS atomics) in kernel, compute and mesh mode | no words: the halves meet before it, so each half's earlier instructions are done (hazard 6) |

So both halves hold the full 64-bit EXEC / VCC / masks and identical SGPRs; every branch is
taken the same way by both, and the existing scalar code (`s_bcnt1_i32_b64`, `s_ff1`,
`s_cbranch_execz`, `v_mbcnt_hi`, …) needs no change. The kernel-mode runner stores the
SGPRs of both halves and the tests fail if they ever differ.

### Synchronisation

* **One console wave per group** (≤ 64 threads), now only in kernel mode (the tests), with
  `XCL_WAVE64_SPIN=0` in the HLSL path and in the direct translator's ES phase with
  `XCL_SAFE_BARRIER=0`: `GroupMemoryBarrierWithGroupSync` between writing and reading the
  slot. All hardware waves of the group are the two halves of the same console wave, which
  execute the same sequence of exchanges, so every barrier is reached by both. Portable (no
  forward-progress assumption) and cheap, but such barriers hung NVIDIA GPUs (#1727).
* **Several console waves per group** (mesh: 128 threads, compute > 64 threads): a group
  barrier would also wait for the *other* console waves, whose control flow may differ (wave
  index, per-wave data). Each pair instead meets through groupshared arrival counters:
  every lane stores its slot word(s) and fences (`GroupMemoryBarrier`); the wave's lane
  count (`WaveActiveCountBits` – a wave operation, so all its lanes have fenced) goes into
  its half's counter in one atomic; one lane waits until the partner's counter reaches
  `lanes × (k + 1)` (k = exchange number, identical in both halves) and the others take its
  verdict (`WaveReadLaneFirst`); a fence, then the read. Slots are double-buffered by the
  parity of k: the partner can be at most one exchange ahead, so it never overwrites the
  slot being read. The wait is bounded (2^20 polls, 2^12 in a program without a loop, where
  every wait is straight-line code; `XCL_WAVE64_SPIN_LOG2=<8..24>` sets it for every program,
  and for the bounded `s_barrier` too): if it ever runs out (a desynchronised
  pair – should not happen, see hazards), compare-exchange marks the partner's arrival
  counter failed unless that partner arrived first. Both halves then stop before later
  instructions can consume half-local exchange values. This relies on
  co-resident waves of one group making progress, which holds on GPUs (all waves of a group
  are resident on one SM / CU) but not necessarily on WARP. Both translators use this variant
  by default for one console wave per group too; `XCL_WAVE64_SPIN=0` forces the group barrier
  for groups of one console wave in the HLSL path only (the direct translator always spins for
  compute and mesh).
* **The program's own `s_barrier`** in a compute or mesh group of several hardware waves is a
  bounded arrival count in LDS (`xcl_s_barrier`, `Lw::safe_barrier_sync`): a wave that left
  stops counting. A mesh program without a loop whose `s_barrier`s every path from the start
  passes (`emit::program_shape`) uses the group barrier instead, in the direct translator and
  where no split pair can return early in the HLSL path (`XCL_NATIVE_BARRIER=0`: the bounded one).

For direct compute dispatches split across pipelines, a group of full console waves can
carry the exchange state through scratch. A signal and its bounded wait stay in one piece.
All threads meet at the piece exit and copy the arrival counters and both banks of slots.
The next piece assigns logical thread IDs again, restores the shared words and synchronises
before following each lane's continuation. Each console wave keeps its own exchange count,
including when other waves skip the piece. The guest LDS, with the exchange words at its top,
is copied the same way. A group of several console waves is then cut only before a block that
every thread reaches once without returning, so guest barriers pair as in the whole program.

A console wave whose upper half does not exist (group of 32 or 96 threads) exchanges with
nobody: the missing lanes count as inactive (ballot bits 0), exactly as on the console. The
GS phase of ES+GS runs in the lower half only (≤ 21 primitives), likewise without a partner.

### Memory

The exchange needs groupshared space: per console wave 2 counters + 2 halves × 2 parities ×
slot (1 word, 16 with wide GLC scalar loads, 32 with `ds_bpermute`). Without console LDS it
has arrays of its own; with LDS (`xcl_lds`, already the full 32 KB D3D12 limit) it lives in
the top of the LDS block (as PR #33 did), and the program's LDS accesses are clamped below
it. A program that really uses the whole 32 KB of LDS therefore loses its top dwords on a
32-lane GPU (the console allows 64 KB; XCL already wraps at 32 KB).

## Hazards (and why they are handled)

1. **Divergent halves** – anything that lets the two halves compute different scalar values
   desynchronises the exchanges. Covered: masks and lane reads (exchanged), GLC scalar loads
   (half 0's value), `s_memtime` (constant 0). Not exchanged: non-GLC scalar loads of memory
   that changes during the dispatch (incoherent on the console as well).
2. **Barriers in divergent control flow** – the barrier variant is only used when the group
   is exactly one console wave, whose control flow is identical in both halves; console
   `s_barrier` stays a group barrier (all console waves reach it, as on the console). The GS
   phase (lower half only) has no exchanges and its `s_barrier` is dropped (one wave).
3. **Lane numbering** – handled by `xcl_x_thread` (see above); NVIDIA really does form waves
   of non-consecutive thread indices for 3-D groups (`gpu_split_wave64_waves_diverge` fails
   without the remap).
4. **`WaveReadLaneAt` with a per-lane index** – used inside a half as before.
5. **Forward progress** – only the multi-wave variant spins; see above.
6. **LDS order** – a console wave runs an instruction in all 64 lanes before the next one,
   so a lane reads the LDS another lane wrote an instruction earlier with no `s_barrier`.
   Two halves that meet only at exchanges read such a word before it is written, or after a
   later write (`gpu_split_wave64_lds_follows_instruction_order`: up to three quarters of
   the threads on an RTX 5070 Ti). The halves therefore meet before an LDS access, except a
   read right after a read in the same basic block (two reads need no order) or an access
   after an exchange that lies between it and the block's previous access (the exchange is
   a meeting). The meeting orders instructions, not the lanes of one instruction: when
   lanes of both halves write or atomically update the same word in one instruction, which
   half goes first is not the console's order. Geometry mode has no meetings: it assumes ES
   code reads no other lane's item before the `s_barrier` (ES lanes write their own items,
   and the phases meet at a group barrier).

### Masks read lane by lane

A mask whose only readers take the reading lane's own bit – `v_cndmask_b32`'s selector, the
carry-in of `v_add_co_ci` / `v_sub(rev)_co_ci` – needs just that lane's half, so it is not
exchanged: `xcl_x_ballot_local` gives the half's own word and 0 for the other half
(`x64_masks.rs`). Which masks those are is a backward liveness analysis over the SGPRs: a
register is *whole-live* after an instruction when some path may read its whole value (any
SALU / SMEM operand, a VALU scalar operand, `s_cbranch_vcc*`, `src_vccz`, …) before it is
written again; a mask written to registers that are not whole-live stays in its half.

The halves then hold different values in those registers, so the rules follow what the
emitter does, not only the ISA's operand tables:
- a write is an overwrite only when the emitter replaces the whole register whatever it held:
  not `s_cmov*` / `s_cmovk` (conditional), `s_addk` / `s_mulk` / `s_bitset*` (they read the
  old value), `s_movreld` / `s_movrelsd_2` (they write `s[dst + m0]`), nor an SDWA compare
  with SD = 1 (it writes its SDST, VCC keeps its value);
- `s_movrels*` read `s[src + m0]`: every register from `src` up to s123, VCC included;
- SDWA scalar sources (the S0 / S1 bits), SMEM register offsets, `src_vccz` / `src_execz` and
  M0 are reads;
- EXEC is always whole-live; an indirect jump (`s_setpc` / `s_swappc` other than a far jump,
  which is a branch) makes every SGPR whole-live, and so does the end of a kernel-mode program
  (the runner reads the SGPRs back – the halves still end with the same SGPRs);
- every emitted loop can be left where its iteration budget (`LOOP_GUARD`) is checked – at
  its top, and in the `pc` dispatcher form before each of its blocks, to the code after it or
  (dispatcher) the end of the program: what is live there is live before each instruction of
  the loop.

A mask with no destination (VOP3 compare into NULL) or one that is 0 in every lane (the
`false` mask of `v_div_scale`) is not exchanged either. Both halves make the same static
choice, so their exchange counts stay in step. Geometry mode (ES → GS through `s_setpc`)
has no liveness pass: its masks are exchanged as before, except those two kinds (no
destination, 0 in every lane), which are the same in both halves either way.
Since #505 every mask is exchanged by default: in some programs a left-out exchange put the
halves out of step and the wave read zeros after the next exchange gave up.
`XCL_X64_PRECISE_MASKS=1` turns the analysis back on (for comparison).

### Idioms

Sequences around a whole-wave value that are exact without its exchange (`gpu/dxil/idioms.rs`,
the direct translator's compute and mesh programs without LDS; `XCL_WAVE64_IDIOMS=0` turns them
off, and is part of the translated cache's identity and the warm pipeline library's settings).

**A local vote.** `s_cbranch_execz` forward over lane work: the `if` of a shader
(`v_cmp`, `s_and_saveexec_b64`, `s_cbranch_execz`, the body, `s_or_b64 exec, exec, saved`). A
half with no lane in EXEC loses nothing by skipping the body whatever the other half does, so
the branch reads each half's own word and the compare stays in its half; the halves may take
different sides. It holds when, between the branch and its target,
- every instruction is per-lane work under EXEC, scalar arithmetic or a plain scalar load: no
  `v_readlane` / `v_readfirstlane` / `v_writelane`, no `ds_*`, no coherent scalar load, no
  `s_barrier`, nothing indirect or relative, and no mask that is itself exchanged (the halves
  would meet out of step);
- branches go forward and stay inside, and none comes in from outside;
- EXEC stays within the EXEC at the branch on every path (`s_and_saveexec_b64`, `s_and_b64`,
  `s_andn2_b64`, `s_or_b64` / `s_xor_b64` / `s_mov_b64` of pairs known to be within it, compares);
- no SGPR written there, SCC included, is read after the target, and EXEC is not read whole
  at the target if it was written.

**The saved EXEC's return.** At the target of such a vote, `s_or_b64 exec, exec, s` with `s`
the EXEC that `s_and_saveexec_b64` saved right before the branch gives `s`: EXEC there is
within it. A whole read of EXEC after the `if` then asks for `s` and not for the compare.

**A uniform first lane.** `v_readfirstlane` of a value every lane of EXEC holds: the compiler's
scalar arithmetic that has no scalar instruction (float conversion, reciprocal, a 0 / 1 from a
scalar condition), done in a VGPR and read back. When both halves have a running lane in EXEC
each reads its own first one, the same value; when one has none the halves exchange as before
(EXEC is still read whole, so both know). A value is known to be in every lane of EXEC when,
in its block and after the last write of EXEC, it came from plain VALU instructions whose
operands (an accumulator's or a 16-bit result's destination included) are scalars or such
values again, and whose lane masks (`v_cndmask_b32`'s, a carry in, `v_div_fmas_f32`'s VCC)
have one bit for all of EXEC's lanes (`s_cselect_b64` of EXEC and constants, bitwise 64-bit
operations and compares of such operands). Not a lane's rank or index (`v_mbcnt`), a
cross-lane read, a carry out, an SDWA / DPP form, nor a memory load: another wave may write
that memory between the halves' loads.

**A scalar constant.** `s_movk_i32`, `s_cmovk_i32`, `s_addk_i32`, `s_mulk_i32` and `s_cmpk_*`
read and write the registers they name, and `s_waitcnt_*cnt` and `s_version` none; the mask
demand took every SOPK instruction for one that may read any register, so a compare before any
of them was exchanged.

On a retail pack's 9 442 distinct wave64 compute and mesh programs without LDS
(`retail_wave64_compute_exchange_census`, ignored, `XCL_SAMPLE_RPF`): 157 393 exchanged compares
without the idioms, 114 214 with the votes, 90 743 with the constants too; 38 702 of 57 884
`v_readfirstlane` are uniform. Of the compares still exchanged, 66 037 are read by an
`s_cbranch_execz` whose side is more than lane work (an export count, another lane's value, a
scalar read later) or holds such a vote.

The decision is made with the mask demand (`mask_exchange.rs`): the votes are assumed local,
and one whose side turns out to exchange a compare, or to be followed by a whole read of the
EXEC it wrote, is taken back until nothing changes. `Kernel::exchange_sites` counts the places
where the halves meet in a translation.

## Cost

A wave64 program pays one exchange per mask write that is read whole (`v_cmp*` feeding
`s_and_saveexec`, `s_cbranch_vccz`, `s_bcnt1`, …) and per readlane / readfirstlane /
ds_bpermute / coherent scalar load / LDS access, nothing per ALU, global memory or DPP instruction, nor for
masks read lane by lane (selects, 64-bit carry chains). Wave32 programs and everything on GPUs with 64-lane waves are
unchanged (the HLSL of every native translation the test suite makes is byte-identical). A
wave64 VS / PS pays nothing for a lane ≥ 32 read as a constant (the lane read is skipped) and
one scalar per spill slot read from its shadow.

Measured on an RTX 5070 Ti (`bench_split_wave64`, an ignored test): a loop of 8
instructions with one exchange, 2^18 threads × 32 768 iterations, wave32 program (no
exchange) vs the same as wave64 split:

| | 1 exchange / 8 instructions | 2 exchanges / 10 instructions |
|---|---|---|
| one console wave per group (barrier) | 1.3× | 1.6–2.2× |
| four console waves per group (counters) | 4.6–5× | 8.4–9.7× |

This is the worst case – real shaders have far more ALU and memory work per mask. The
counter-paired variant is the expensive one: a waiting wave keeps issuing (no way to park
it in HLSL), taking issue slots from the waves it waits for. The next step would be to skip
the exchange for masks only used lane by lane (`v_cmp` + `v_cndmask` selects; each half's
own word is enough there), which needs a liveness pass over the mask registers.

That pass is now in (see "Masks read lane by lane"). The benchmark now counts the
exchanges a loop iteration makes and times each dispatch with GPU timestamps (median of 9
dispatches in one command list; `runner::dispatch_timed`). Before, it took the wall time of
a whole `runner::dispatch` – pipeline creation, buffers, uploads, submission and the CPU's
wait included – which shrank every ratio towards 1 (the 5070 Ti figures above were taken
that way). On an RTX 3090, three runs with all masks exchanged (`XCL_X64_ALL_MASKS=1`) and
five with the default:

| | mask only | mask + `v_readfirstlane` |
|---|---|---|
| exchanges per iteration (all masks / default) | 1 / 0 | 2 / 1 |
| one console wave per group (barrier) | 1.64–1.68× → 1.04–1.11× | 1.99–2.02× → 1.74–1.81× |
| four console waves per group (counters) | 3.90–4.14× → 1.07–1.16× | 6.45–6.64× → 4.09–4.34× |

(wave32 baseline 11.4–14.1 ms.) The 4–16 % left with no exchange at all is the rest of
the split form (64-bit masks, the threads' start), not measured further. The benchmark's
loop mask is exactly the kind the pass keeps local – it shows the exchange gone and what
one costs, not how often real shaders gain.

What is left is readlane / readfirstlane, `ds_bpermute`, coherent scalar loads and masks
read whole. Not measured on real compute shaders (none on that machine); Minecraft's 273
wave64 programs, translated as compute, have 38 mask writes, all only read lane by lane.

## Lone halves

A compute or mesh program whose result does not depend on how its waves are cut needs none of
the above. The direct translator (`gpu/dxil/kernel.rs`, `lone_halves`) runs such a program
with an upper half (more than 32 threads a group) as lone halves: each half is a hardware wave
that keeps the split form's thread counter, so its lanes are the console's (`xcl_x_thread`,
lanes 0..31 or 32..63 of console wave `tid / 64`), and never meets the other half:

* a ballot gives the half's own word and 0 for the other half's lanes, and so does EXEC at
  the entry. Which half a wave is comes from its first console thread (`WaveReadLaneFirst`),
  so the masks and the branches on them are values of the wave to the GPU's compiler, as in
  a native wave32 program, not a lane's;
* `v_readfirstlane` of a value every lane has reads the half's own lane;
* no slot words, no arrival counters, no wait, no meeting before an LDS access: only the
  counter and the barrier at the start, and a mesh program's own `s_barrier`s (the bounded
  ones of a group of several waves, as in the split form);
* a program without LDS or `s_barrier` larger than one piece of a dispatch chain is cut into
  one (`Shader::split_compute`) as the split form is. Lone halves are not in step, which a
  chain's cuts need of the halves whose shared state (the LDS, a barrier's arrivals) they
  carry: with either, or where the chain refuses them, lone halves larger than a piece keep
  the split form and its chain (`Lw::finish_cut`).

It is the form the per-lane code of a program already had; what it removes is the 64-bit
exchange at every mask read whole, which is where the split form's cost is (see "Cost").

`recomp/partition.rs` decides (`classify_group`, through `kernel::split_reasons`): the
cut-independence proof of wave64 VS / PS (#336) – no lane count, rank, first lane, lane index
or mask read as a number that reaches a store, a branch or EXEC; no other lane's value unless
every lane has it; votes whose sides narrow EXEC to the vote's mask and leave no scalar
behind – and what only a group can do. There a mask counts as every half's vote (all or none
of the lanes) only if it was made under the launch EXEC: all or none of a narrowed EXEC's
lanes is not the vote of a half that has none of them once the others are back on.

| reason | what the program does | why a lone half differs |
|---|---|---|
| `partner-bits` | a complement or a constant in EXEC, or in a mask a branch votes on | the other half's bits of it are set and never cleared: an `exec &= ~done` loop would not end |
| `coherent-load` | a scalar load of memory the dispatch writes (GLC / DLC) | a console wave loads it once, the halves each at its own time |
| `lds-order` | an LDS write and another LDS access with no `s_barrier` between (a group of several waves: a write and a read) | a console wave runs an instruction in all its lanes before the next one (hazard 6) |
| `barrier-under-vote` | an `s_barrier` in a block a branch on a mask decides | a half with none of the mask's lanes does not reach it |
| `sendmsg-under-vote` | an `s_sendmsg` there (a mesh program's counts) | the wave's first lane leaves them whatever EXEC is |
| `cross-lane` | `ds_bpermute` | any lane of the wave by its index |
| `relative-register` | `s_movrel*` / `v_movrel*` | which register it reads or writes is not followed |
| `barrier` | a compute program's `s_barrier` (`kernel::split_reasons`) | the lanes outside a dispatch's thread limits stay in such a program to reach it, so a half can run without a lane: it votes for none where the wave has the other half's lanes, also on a compare of values every lane has |

Every other program keeps the split form, and so does every program with
`XCL_NATIVE_WAVE32=0` (part of the translated cache's identity, as the classifier's sources
are). The HLSL path has no lone halves: a program the direct translator refuses is split.

Tests: `partition.rs` (the rules), `dxil/lone_tests.rs` (`gpu_lone_halves_leave_what_the_split_form_leaves`:
groups of 48 to 256 threads and `[8, 8, 4]` against the split form and the expected values;
`gpu_a_lane_count_is_a_halfs_own_in_lone_halves`: what the classifier keeps out is not exact as
lone halves; `a_compute_program_with_a_group_barrier_keeps_the_split_form`), `kernel.rs`
(`gpu_lone_halves_are_cut_into_a_dispatch_chain`).
`retail_wave64_group_cut_census` (ignored, `XCL_SAMPLE_RPF`) counts a pack's programs by verdict
and reason.

### What is not exact

* Global memory one half writes and the other reads with no `s_barrier` between is in no
  order, as in the split form between two exchanges (only LDS is ordered there).
* The classifier is conservative: a program that uses its lane index only as a number, or a
  mask's number only lane by lane, would be exact as lone halves (its lanes are the console's)
  and stays split.

## Vertex and pixel shaders

The driver picks the wave size of a VS or PS (HLSL has no `[WaveSize]` for them), and on a
GPU with 32-lane waves only a console wave64 VS / PS runs in waves of 32. Nothing pairs two of
them (no groupshared memory), so such a wave stands for a console wave whose lanes 32..63 are
not populated, as in the last, partial wave of a draw. Per-lane code is exact as it is, and so
are masks (their upper word is 0: those lanes are inactive), DPP / `ds_swizzle` /
`v_permlane(x)16` (inside a 32-lane half) and `v_readfirstlane`. What is not: a read of a lane
≥ 32 – `v_readlane` with a constant lane ≥ 32 or a lane from an SGPR, `ds_bpermute` – and
`v_writelane` to one. On the console those lanes exist, inactive, and hold what `v_writelane`
(which ignores EXEC) or whole-wave code (EXEC's upper word set, `s_or_saveexec_b64 s, -1`)
put there; here they do not exist, and `WaveReadLaneAt(v, l)` with l ≥ 32 is undefined (NVIDIA
gives lane l & 31).

### What the retail pack does

`retail_wave64_graphics_lane_census` (an ignored test) lists every such read in the pack's
wave64 VS / PS (13 210 programs; 749 – 748 PS, 1 VS – were flagged by the old `wave_hazards`):

| pattern | reads | programs (distinct code) | the console lane ≥ 32 holds | before |
|---|---|---|---|---|
| whole-wave reduction: the identity into the lanes outside the mask (`v_cndmask` with mask & saved EXEC), DPP8 xor 1 / 2 / 4, row_mirror, `v_permlanex16`, `v_readlane` 32 for the upper half, `v_readlane` 0 for the total; `v_min_u32` (identity -1), `v_max_u32` (0), `v_or_b32` (0) | 1 082 | 436 (434) | the identity | right by chance: NVIDIA reads lane 0 for lane 32, and min / max / or are idempotent (a sum would double) |
| waterfall / uniformity check: `v_readlane v, s` with s = `s_ff1_i32_b64(mask & EXEC)` | 355 | 353 (351) | nothing (the lane is < 32 unless the mask is empty; then 63, never written) | right |
| SGPR spill slots: `v_writelane` / `v_readlane` of lanes 0..47 of one VGPR | 200 | 11 | the spilled SGPR | wrong: the write is lost, the read returns another slot (lane & 31) |
| `ds_bpermute` | 0 | | | |

### The form

For a wave64 VS / PS, `upper_lanes.rs` follows what the console's lanes 32..63 hold through the
program, a forward data-flow pass over its control flow. Constants are used only in the
`split_wave64` form; spill shadows are also used in native partial waves:
- EXEC's upper word, with the SGPRs as words known to be 0, all ones, or anything: 0 at the
  start, 0 in every mask a VALU instruction writes while it is 0, combined by the bitwise SALU
  and saveexec forms. While it is 0 no VALU instruction writes lanes 32..63.
- per VGPR lane ≥ 32: unwritten, a constant, a spill slot, or unknown. A VALU write while
  EXEC's upper word is all ones is evaluated (moves, `v_cndmask`, integer min / max / and / or /
  xor / add, their DPP16 / DPP8 forms, `v_permlane(x)16` of lanes that all hold the same);
  `v_writelane` makes the lane a slot. Paths join lane by lane (an unwritten lane takes the
  other path's value: any value is right for it).

Each read then gets:
- unwritten: the read as it is – the console reads what an earlier wave left in the register,
  which no program can depend on;
- a constant: that constant (`uint t = c; if (!xcl_hw32) t = rla(…);`);
- a slot: its shadow `xcl_sh<vgpr>_<lane>`, a scalar every `v_writelane` of that slot also
  writes. A read uses the native lane when it was physically launched and the shadow otherwise
  (pixel helper lanes are present as members of a live quad);
- unknown: stays a hazard – `wave_hazards` reports only these.

Spill slots < 32 are read directly from their shadows, as long as no other instruction has
written the VGPR since the slot's `v_writelane`. For slots ≥ 32 the entry physical-presence mask
selects the native lane when it exists and the shadow when it did not launch. 287 pixel shaders
of the pack (3 540 reads) spill to lanes < 32.

The wave size is checked at run time (`xcl_hw32 = WaveGetLaneCount() < 64`) for constants. Spill
slots additionally capture the physical lanes at entry (`ballot(true)`, or helper-inclusive
`ballot_px(true)` for pixels).

Which GPUs get the constant form: every GPU whose wave range includes 32 (`pso::graphics_wave32`),
not only those without 64-lane waves. Spill shadows are emitted at every wave size. D3D12 has no
`WaveSize` for graphics shaders, so the driver
picks, and an RDNA2 driver (RX 6600 XT, issue #42) runs a wave64 PS in waves of 32 although it
reports 32–64: without the form, `v_readlane` 32 wrapped to lane 0 there
(`gpu_wave64_ps_whole_wave_reductions` summed twice). Compute, mesh and geometry programs set
`[WaveSize(64)]` and still get the split form only on GPUs without 64-lane waves.

On a GPU with 64-lane waves only, programs with spill slots gain their shadows; other programs'
native HLSL is unchanged (`retail_wave64_graphics_lane_forms` prints digests of the forms to
compare builds).

In the pack every read resolves: 1 082 constants, 355 unwritten, 3 740 slot reads; none is
left unsafe. Only a program with a constant or a slot to read gets the form: the HLSL changes
for 613 programs (the 436 reductions and the 287 with spill slots, which overlap), all of
which DXC compiles. Tests on the GPU: `gpu_wave64_ps_whole_wave_reductions`
(the pack's reduction as min and as a sum, and the waterfall read, checked per hardware wave
against a console wave of the same lanes and for min in a partial three-quad wave),
`gpu_wave64_ps_spill_slots` (whole target and a
6-pixel triangle), `gpu_wave64_vs_spill_slots_and_identity` (a wave of 3 vertices).

### What is still not exact

The compiler's exact min/max/and/or whole-wave reduction pattern is recognised as a whole and
rebuilt with a wave operation over the launched lanes. Lanes outside its saved mask hold the
operation's identity, so omitting console lanes the PC did not launch does not change the result.
The three-quad case that previously made min return 0 is covered by
`gpu_wave64_ps_whole_wave_reductions`. Other whole-wave sequences that do not match this exact
pattern can still read undefined values from lanes the PC did not launch.

## Relation to earlier work

* **PR #33** (ElHombreAlex, draft): first wave64 → wave32 "rendezvous" through groupshared
  for compute, and the finding that NVIDIA rejects `[WaveSize(64)]`. Its exchange keeps one
  slot per half (the partner can overwrite it with the next exchange before it is read),
  publishes from lane 0 only and times out into stale data; the FSR4 pass it targeted hung
  the GPU. This design keeps its idea of placing the exchange in the LDS tail and fixes the
  protocol (double-buffered slots, counted arrivals, barriers where they are legal).
* **PR #35** (bmjask): a separate per-slot lowering of mesh programs, validation only and
  not connected to translation; its merged parts (`mesh_wave.rs` requirement report,
  `mesh_dispatch.rs` scratch / rendezvous model) are not used by this form.
* **PRs #14 / #39** (split ES+GS / mesh into independent halves and reject cross-half
  operations): replaced by the exchange form, which needs no rejection list.
