# [FA5090 Journey](https://fengwang.github.io/posts/fa5090-optimization-journey/)


 From 3.23% to 94.6% of Roofline on a Consumer Blackwell GPU RTX 5090.

## The ladder that is possible to climb with FA5090

| rung | median ms (B=1) | TFLOP/s | % roofline | x cuDNN |
|---|---|---|---|---|
| v0 | 827.725 | 7.97 | 3.90 | 0.0434 |
| v1 | 96.355 | 68.47 | 33.54 | 0.3727 |
| v2 | 60.858 | 108.40 | 53.09 | 0.5901 |
| v3 | 41.516 | 158.90 | 77.83 | 0.8650 |
| v4 | 38.229 | 172.57 | 84.52 | 0.9394 |
| v5 | 35.767 | 184.45 | 90.34 | 1.0040 |
| v7 | 34.175 | 193.04 | 94.55 | 1.0447 |


## FA5090 Optimization Checklist

| # | FA5090 Optimization | In FA3? | In FA4? | Corresponding Components |
|---|---|---|---|---|
| **1** | Tensor Core Formulation (v0→v1: mma.sync+ldmatrix) | ✅ | ✅ | wgmma (asynchronous) / tcgen05+TMEM |
| **2** | XOR swizzle (v1→v2) | ✅ | ✅ | TMA hardware swizzle / CuTe layout |
| **3** | cp.async single-buffered pipeline (v2→v3) | ✅ Core | ✅ Deeper | TMA circular buffer / TMEM multi-stage pipeline |
| **4** | fast exp2 (v3→v4) | ⚠️ Different solutions | ✅ Same approach | FA3: pingpong hiding; FA4: software-emulated exp |
| **5** | HeaviestFirst/LPT (v4→v5) | ❌ | ✅ **Same as above** | FA4 LPT for causal (c-29607) |
| **6** | t64x32 tile / barrier domains (v7 exp1) | ⚠️ Partial | ✅ Larger | FA3: 128×64 + mbarrier; FA4: 128×128 TMEM |
| **7** | rescale_skip=1 (v7 exp3) | ❌ | ✅ **Same family** | FA4 conditional rescale τ=8.0 (c-29602) |
| **8** | MaskMode::None function-level specialization (v7 exp10) | ❌ | ❌ | None (FA5090 exclusive, compiler-level) |
| **9** | Loop splitting + type tag (v7 exp15) | ❌ | ❌ | None (FA5090 exclusive, compiler level) |
| **10** | A/A null methodology (v7) | ❌ | ❌ | None (FA5090 exclusive, measurement layer) |

## Missing Items in FA5090 (Present in FA3/FA4)

### Missing Items from FA3:

| Missing Items | FA3 Role | FA5090 Status |
|---|---|---|
| **Warp Specialization** (producer/consumer + circular buffer + setmaxnreg) | **First Pillar** | Not Used—sm_120 synchronization with mma.sync significantly reduces warp workload benefits; exp cannot overlap with PV mma (data dependency)  |
| **Pingpong Cross-Warpgroup Scheduling** | Second Pillar | Not Implemented (Same as above) |
| **TMA** | Main Data Transfer Tool | **Tested and Rejected**: Engine is 3.19% faster when matching occupancy, and the entire kernel output is 1.099% (99 KB ceiling) (Eat occupancy) |
| **FP8 + block quantization + incoherent processing** | Peak performance (1.2 PFLOPs) | (v6) **Test failed**: 416.6 TOPS, 566/612 rows do not meet tolerance |

### Missing from FA4:

| Missing item | FA4 role | FA5090 status |
|---|---|---|
| **TMEM everything** (128×128 tile, direct result writing) | Core | **Hardware unavailable** (sm_120 without TMEM) |
| **Software-emulated exp** (polynomial approximation) | MUFU offloading | Replaced with fast exp2 (simpler, single instruction) |
| **Conditional rescale τ=8.0** | Instruction reduction | Only identity version exp3, no threshold version |
| **2-CTA MMA + DSMEM** | Backward halving smem | None |
| **CuTe-DSL** (2.5s compilation) | Development efficiency | CUDA C++ |
| **Head/batch swizzling** (L2 optimization) | L2 hit | None (only CTA sequence) |
| **Deterministic mode** | Reproducible RL training | None |
| **Variable-length pre-sorting** | LPT extension | None (fixed shape) |

