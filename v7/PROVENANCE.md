# `phase3/kernels/v7/` — provenance

v7 is the **mutable** phase-3 kernel. It starts life as a copy of the frozen v5 rung so that the phase-3
optimisation run begins from a known, measured, numerically-gated state instead of from nothing.

- **Source tree:** `fa5090/kernels/v5/` (read-only for all of phase 3; never edited by this unit).
- **Source git sha:** `68e4a7177c1aee4a7c6e4d65165f1abd497a34e3` (`68e4a71`, *chore(p3): phase-3 workspace
  skeleton + gitignore for autoresearch logs*), which is the repository HEAD at seed time. The last commit that
  actually touched `fa5090/kernels/v5/` is `7a3dfed`; the v5 working tree was verified clean against the index
  at seed time, so the blob sha1s below are the committed blobs.
- **Seeded:** 2026-08-08.

## File-by-file

| `phase3/kernels/v7/` | copied from | source blob sha1 | changed on copy |
|---|---|---|---|
| `flash_v7.cu` | `fa5090/kernels/v5/flash_v5.cu` | `626cdf1db5b8dc49d91a2c27d55d8fdd03453b74` | renamed file + symbols; search-build guards |
| `cp_async.cuh` | `fa5090/kernels/v5/cp_async.cuh` | `77e7d4774828e34669da5503f0a87aea43d96d72` | C++ namespace only |
| `mma_sm120.cuh` | `fa5090/kernels/v5/mma_sm120.cuh` | `9fe4f2071906eaeae98ad21d147f5338409b374e` | C++ namespace; banned-token comment reword |
| `schedule.cuh` | `fa5090/kernels/v5/schedule.cuh` | `f6a4f48382cf982c173413446fb1f1455bf54d71` | C++ namespace only |
| `schedule_host.cpp` | `fa5090/kernels/v5/schedule_host.cpp` | `1e768af2c03ca8570820272f314d746856bd24e1` | C++ namespace; loader path in comment |
| `smem_layout.cuh` | `fa5090/kernels/v5/smem_layout.cuh` | `60a22d204b204a3a71f102412915793b13833868` | C++ namespace only |
| `softmax.cuh` | `fa5090/kernels/v5/softmax.cuh` | `029858678b2814e763f7f5ac304f0b9ceb15f51b` | C++ namespace only |
| `__init__.py` | `fa5090/kernels/v5/__init__.py` | `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391` | none (empty) |
| `build.py` | *rewritten*, spine from `fa5090/kernels/build.py` | — | three loaders; no `fa5090` import |
| `../build.py` | *rewritten*, from `fa5090/kernels/build.py` | — | flag constants restated verbatim in content |

## What changed on copy, and why each change was necessary

1. **Extension names and entry symbols: `v5` -> `v7`.** `flash_v5` -> `flash_v7` (62 sites: the kernel template
   `flash_v7_kernel`, every `TORCH_CHECK` message prefix, the module basename), `FA5090_V5_OCC` ->
   `FA5090_V7_OCC`. Loader names are `fa5090_flash_v7`, `fa5090_flash_v7_search`, `fa5090_v7_schedule`, all
   distinct from `fa5090_flash_v5` / `fa5090_v5_schedule`. Distinct `load()` names also mean distinct build
   directories, so neither tree's compile cache can invalidate the other's.
2. **C++ namespace `fa5090` -> `fa5090_v7`** in the five shared headers and their 62 use sites. The Python
   extension modules are dlopened `RTLD_LOCAL`, so this is belt-and-braces today — but v7 is about to diverge
   from v5 header by header, and two differing definitions of `fa5090::XorSwizzle` in one process is exactly the
   ODR hazard that shows up as a wrong answer rather than as a link error. Renaming it now costs one sed and
   removes the hazard for the whole run.
3. **No `fa5090` Python import anywhere under `phase3/kernels/`.** v5's `build.py` imported the frozen spine
   `fa5090.kernels.build` for its flag constants. `phase3/kernels/build.py` restates that spine instead, with the
   same `TORCH_CUDA_ARCH_LIST="12.0"`-before-`cpp_extension` ordering and the same `COMMON_CFLAGS` /
   `COMMON_CUDA_CFLAGS` contents. Verified by scan: zero `^\s*(from|import)\s+fa5090` lines under
   `phase3/kernels/`.
4. **The search build (`-DFA5090_V7_SEARCH=1`).** Guards at four dispatch sites drop the instantiations the frozen
   phase-3 configuration cannot reach — fp16, head_dim 64, and the fp16-only `coverage_counts` pass — leaving
   6 tiles x bf16 x head_dim 128 x 2 feature sets = 12 kernels instead of 48. Every dropped path becomes a
   fail-closed `TORCH_CHECK`, so the search build cannot silently answer for a cell it did not compile. The
   default (`FA5090_V7_SEARCH=0`) is the full build and is behaviourally v5.
5. **`mma_sm120.cuh` header comment reworded.** The original names the two PTX instruction families sm_120 does
   *not* have. Phase 3 bans those exact tokens from `phase3/kernels/v7/` so that a token scan is a *sufficient*
   check; a comment quoting the banned spelling would make the scan a permanent false positive, and a scan with
   exceptions is not a check. The claim is unchanged and the unredacted wording survives in
   `fa5090/kernels/v5/mma_sm120.cuh`.
6. **Prose references left alone.** Comments in the copied files still cite `tests/core/test_v5_*.py`,
   `profile/s6/v5_*.json` and `docs/` paths. Those are *correct as written*: they point at the read-only v5
   evidence this code came from. Rewriting them to `v7` would manufacture references to artifacts that do not
   exist.

## Seed-state verification (reduced config, N=2048; frozen config is N=32768 and is not measured here)

Config: batch 1, heads_q 24, heads_kv 4, N=2048 for Q and KV, head_dim 128, bf16, causal, seed 0, forward only.
Inputs from `fa5090.harness.inputs.make_inputs`; oracle and reference from `fa5090.impls.oracle`; bound from
`fa5090.core.tolerance.tolerance_bound` — all read-only.

- `torch.equal(v5.forward, v7_full.forward)` -> **True**. **Bit-identical**, not merely within tolerance.
- `torch.equal(v5.forward, v7_search.forward)` -> **True**. Bit-identical.
- Frozen adaptive gate `max_abs <= 2.0 * ref_max_abs + 1e-4` = 0.0246266: v5, v7-full and v7-search all measure
  the same `7.834196e-03`. All pass; the three numbers are equal because the outputs are equal.
- `default_config(128, 2048, 2048, 24, causal=True, bf16=True)` identical across all three modules
  (`tile 0, sched_kind 0, item_order 1, splits 1, causal_policy 1, rescale_skip 0, l2_policy 0`).
- `tile_occupancy(t64x64, 128, bf16, lean)` identical across all three: **195 registers/thread**, 0 static smem,
  **0 spill bytes**, 2 CTAs/SM, 8 warps/SM, 170 SMs. 195 registers is v5's published figure, so the search
  build's register pressure is the full build's, not a smaller kernel's.
- Banned-token scan over every file under `phase3/kernels/v7/`, case-insensitive, for `wgmma`, `tcgen05`, `tmem`,
  `wmma::`, `cute::`, `cutlass`: **zero hits**.

## Cold compile wall clock

Measured on the final source state. Cache cleared by `shutil.rmtree` of the target's own torch-extension build
directory — `torch.utils.cpp_extension._get_build_directory(<ext_name>)`, i.e.
`~/.cache/torch_extensions/py314_cu133/<ext_name>/` — immediately before timing, in a **fresh Python process per
measurement** so `functools.lru_cache` on the loader cannot serve a warm result. Only the target's directory is
removed, never the shared root, so the two variants do not perturb each other.

| variant | ext name | cold compile |
|---|---|---|
| full (`FA5090_V7_SEARCH=0`) | `fa5090_flash_v7` | **39.40 s** |
| search (`FA5090_V7_SEARCH=1`) | `fa5090_flash_v7_search` | **33.00 s** |
| host-only schedule module (overhead probe) | `fa5090_v7_schedule` | 10.43 s |

The search build saves **6.4 s, 16 % of wall clock**. Read against the probe, that is the honest framing: about
**10.4 s of the 39.4 s is fixed cost** (ninja setup, `torch/extension.h` + pybind11 host compile, link) and is
not addressable by cutting instantiations. On the device-compile remainder the cut is 29.0 s -> 22.6 s, **22 %**.
Dropping 48 instantiations to 12 buys 22 %, not 75 %, because the surviving 12 include every tile — the
expensive, deeply-unrolled ones included — and because ptxas work does not scale linearly with instantiation
count. If the phase-3 loop needs a bigger cut, the next lever is pinning the **tile** (the search build keeps all
six deliberately, since tile is an axis the search turns), not pinning more dtype/head-dim cells.
