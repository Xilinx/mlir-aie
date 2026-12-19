<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//-->

# AIE Kernels

These kernels are provided as example building blocks for larger designs, and also as illustrations of how to write single core programs for AIEs which can then be duplicated or mixed into multi-core designs using the structural IRON API.

Most kernels use the AIE API, a C++ header-only library providing types and operations that get translated into efficient low-level intrinsics, and whose documentation can be found [here](https://xilinx.github.io/aie_api/topics.html). A few use the architecture-specific low-level intrinsics directly.

> **NOTE:** this set of AIE kernels are meant for demonstration along with the programming examples. The goal is not to be 100% performant, there may be room for further improvement. The kernels are provided as-is with no guarantees of support of AMD or AMD Research and Advanced Development.

## Layout

Kernels are grouped by family, and each family directory matches a module under [`aie.iron.kernels`](../python/iron/kernels/). One source serves every architecture:

- Most `.cc` files build for AIE2, AIE2P and AIE4. They choose widths and paths from [`aie_arch.h`](./aie_arch.h), which names what each architecture offers (`AIE_BF16_LANES`, `AIE_HAS_NATIVE_TANH`, ...) and which code was tuned for it (`AIE_TUNED_AIE2`), rather than testing `__AIE_ARCH__`. It has one row per architecture and stops the build on an architecture without one.
- Every library kernel builds for each architecture with a row, or its factory refuses that architecture with `NotImplementedError`, naming what is missing (the `_refuse_*_on_aie4` helpers in [`aie.iron.kernels`](../python/iron/kernels/)). The build enumerators skip a refused build; `test_arch_traits.py` compiles every other one.
- Code tuned for one architecture sits beside an untuned branch that tests only those capabilities, which is what a new architecture's row builds first. `AIE_KERNELS_PORTABLE=1` in the environment selects the untuned branch on AIE2 and AIE2P too, and pairs the factories' stack sizes, tolerances and reference models with it, so it can be checked on hardware that exists. `mm.cc` is the exception: its headers follow the architecture, since AIE2 lacks some of AIE2P's `mmul` shapes.
- When the two architectures need different code, the family holds `X_aie2.h` and `X_aie2p.h` and a small `X.cc` that includes the right one.
- [`common/`](./common) holds helpers shared across families.

The tables below describe the sources. Which kernels each NPU builds, and whether they passed the nightly hardware sweep, is in the [Kernels section](https://xilinx.github.io/mlir-aie/dashboard/#view=kernels) of the maintainer dashboard, generated from `aie.iron.kernels` each night; each kernel's name there opens its own page with its cases' latest numbers and history.

## activation
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [leaky_relu.cc](./activation/leaky_relu.cc) | AIE API | Leaky ReLU activation | `bfloat16` |
| [gelu.cc](./activation/gelu.cc) | AIE API | GELU activation (tanh approx). The per-arch headers differ in tuning: the AIE2P one is MAC-fused with an `s*beta` precompute and post-RA pipelining | `bfloat16` |
| [gelu_erf.cc](./activation/gelu_erf.cc) | AIE API | Exact GELU, `x * Phi(x)` (erfc in f32 limbs, rounded once): correctly rounded wherever GELU is a normal bf16 (measured on npu2; npu1 unmeasured), subnormal results flushed to 0 | `bfloat16` |
| [silu.cc](./activation/silu.cc) | AIE API | SiLU / Swish activation (tanh path from `activations.h`) | `bfloat16` |
| [swiglu.cc](./activation/swiglu.cc) | AIE API | SwiGLU gated activation (tanh path from `activations.h`) | `bfloat16` |
| [tanh.cc](./activation/tanh.cc) | AIE API | Tanh activation (tanh path from `activations.h`: native on AIE2P, LUT on AIE2) | `bfloat16` |
| [sigmoid.cc](./activation/sigmoid.cc) | AIE API | Sigmoid activation (tanh path from `activations.h`) | `bfloat16` |
| [softmax.cc](./activation/softmax.cc) | AIE API | Softmax; on AIE2P also `softmax_rows` (optionally causal), `partial_softmax` (flash-attn) and `mask` | `bfloat16` |
| [bf16_exp.cc](./activation/bf16_exp.cc) | AIE API | Element-wise `e^x` | `bfloat16` |
| [exp2f_vec.cc](./activation/exp2f_vec.cc) | AIE API | Element-wise `2^x` (software polynomial; higher accuracy on negatives) | `float32` |
| [log_f32.cc](./activation/log_f32.cc) | AIE API | `log(x + offset)`, float32-accurate from bf16 limb products, rounded once (a log-mel floor); `log10_clamp_f32_bf16` takes Whisper's log-mel features, log10 clamped below the clip's peak, then shifted and scaled | `float32`→`bfloat16` |

## conv
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [conv2dk1_i8.cc](./conv/conv2dk1_i8.cc) | AIE API | 1x1 Conv2D; with a bias, ONNX QLinearConv for a power-of-two per-tensor scale and zero zero-points (an `int32` bias per output channel, then optionally a 256-entry `int8` table from [table_i8.h](./common/table_i8.h)) | `int8_t` |
| [conv2dk1.cc](./conv/conv2dk1.cc) | AIE API | 1x1 Conv2D with fused ReLU | `int8_t`, `uint8_t` |
| [conv2dk3.cc](./conv/conv2dk3.cc) | AIE API | 3x3 Conv2D with fused ReLU; with a bias, ONNX QLinearConv (power-of-two per-tensor scale, zero zero-points) to `int8` at stride 1 or 2, optionally through the `int8` table of [table_i8.h](./common/table_i8.h) | `int8_t`, `uint8_t` |
| [conv2dk1_skip.cc](./conv/conv2dk1_skip.cc) | AIE API| 1x1 Conv2D with fused skip addition | `int8_t`, `uint8_t` |
| [conv2dk1_skip_init.cc](./conv/conv2dk1_skip_init.cc) | AIE API | 1x1 Conv2D with fused 1x1 Conv2D skip addition | `int8_t`, `uint8_t` |
| [conv2dk14.cc](./conv/conv2dk14.cc) | AIE API | 1x14 / 14x1 Conv2D | `int8_t` |
| [bn_*.cc](./conv) | AIE API | BatchNorm-fused bottleneck conv set | `int8_t`, `uint8_t` |
| [dwconv1d_channels_first.cc](./conv/dwconv1d_channels_first.cc) | AIE API | Depthwise 1D convolution, **channels-first** — one channel per call, vectorizes along time; runtime length, `'same'` padding, optional bias. The general-purpose one | `bfloat16` |
| [dwconv1d_channels_last.cc](./conv/dwconv1d_channels_last.cc) | AIE API | Depthwise 1D convolution, **channels-last** — one timestep per call, vectorizes across channels with per-channel taps and an optional clamp. See [_Choosing a depthwise conv1d_](#choosing-a-depthwise-conv1d) | `bfloat16` |

## core
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [set_rounding.cc](./core/set_rounding.cc) | Intrinsics | Set the core's rounding mode | — |

## datamovement
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [transpose.cc](./datamovement/transpose.cc) | AIE API | Blocked matrix transpose (4×4 / 8×8 sub-tiles, VSHUFFLE) | `bfloat16` |
| [expand.cc](./datamovement/expand.cc) | AIE API | uint4→bf16 dequant with per-group scale factors (zero-extended, no zero point) | `uint4`→`bfloat16` |
| [axpy.cc](./datamovement/axpy.cc) | AIE API | `z = a*x + y` (SAXPY) | `bfloat16` |
| [rope.cc](./datamovement/rope.cc) | AIE API | RoPE — `rope` (interleaved / Llama) + `rope_two_halves` (HF) | `bfloat16` |
| [row_addresses.cc](./datamovement/row_addresses.cc) | Generic C | Each id's table row as a shim buffer descriptor's address words, the id clipped to the table | `int32`→`uint32` |
| [merge_rows.cc](./datamovement/merge_rows.cc) | Generic C | The table row each position of a token sequence takes: its own, or the next of a tower's rows for a placeholder, counted across calls | `int32` |
| [patch_positions.cc](./datamovement/patch_positions.cc) | Generic C | Where each patch of a vision tower's image comes from, in pooling-window order: its x and y, its position-table rows and its row of a padded raster, counted across calls | `int32` |
| [cast_f32_bf16.cc](./datamovement/cast_f32_bf16.cc) | AIE API | f32→bf16 narrowing cast (host-matching `conv_even` rounding) | `float32`→`bfloat16` |
| [limbs_f32.cc](./datamovement/limbs_f32.cc) | AIE API | f32 as six planes of its exact bf16 limbs (`hi + mid + lo`), for an f32-accurate bf16 matmul | `float32`→`bfloat16` |
| [affine_cast_f32_bf16.cc](./datamovement/affine_cast_f32_bf16.cc) | AIE API | Per-column affine `out = bf16(in*gamma + beta)`, gamma and beta packed in one buffer (`conv_even` rounding) | `float32`→`bfloat16` |
| [decode_coded.cc](./datamovement/decode_coded.cc) | AIE API | Lossless coded rows (`aie.utils.coded`) to their bf16 weights, through [coded_rows.h](./common/coded_rows.h) | `uint8`→`bfloat16` |

## eltwise
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [passThrough.cc](./eltwise/passThrough.cc) | AIE API | A simple memcpy operation | `uint8_t`, `int16_t`, `int32_t` |
| [add.cc](./eltwise/add.cc) | AIE API | Pointwise addition of 2 tensors; on `int8`, ONNX QLinearAdd with power-of-two scales | `bfloat16`, `int8_t` |
| [mul.cc](./eltwise/mul.cc) | AIE API | Pointwise multiplication of 2 tensors | `bfloat16` |
| [scale.cc](./eltwise/scale.cc) | AIE API | Scale all elements of a tensor with a scale factor | `int32_t` |
| [scale_shift.cc](./eltwise/scale_shift.cc) | AIE API | Scale-and-shift | `int32_t` |
| [relu.cc](./eltwise/relu.cc) | Intrinsics | ReLU activation | `bfloat16` |
| [clamp.cc](./eltwise/clamp.cc) | AIE API | Clamp to runtime bounds, each passed as its bf16 bits | `bfloat16` |
| [magnitude_f32.cc](./eltwise/magnitude_f32.cc) | AIE API | `sqrt(re^2 + im^2)` of `[re \| im]`, float32-accurate from bf16 limb products; `power_f32` is `re^2 + im^2` | `float32` |

## fused
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [fused_mm_tile.cc](./fused/fused_mm_tile.cc) | AIE API | Fused GEMM with in-L1 f32 accumulate and activation epilogue (`acc_init` / `k_step` / `epilogue_chunk`, from [mm_fused.h](./fused/mm_fused.h)); tile geometry via `-DMM_FUSED_*`, activation mode and clamp bounds as runtime arguments to `epilogue_chunk` | `bfloat16` |

### flm_gemma4
Kernels extracted from FastFlowLM's Gemma 4 implementation, each one core's kernel code in its prefill, LM-head or decode-layer design, called from that core's Worker body. AIE2P only, and not intended for other models, except prefill.cc's head dim 128 build. Several take their core lock ids as `-DFLM_GEMMA4_*_LOCK` flags, and the `decode_*` kernels build for the model geometry in `-DFLM_GEMMA4_DECODE_*` flags.

| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [prefill.cc](./flm_gemma4/prefill.cc) | AIE API | Flash-attention prefill, head dim 512 (global) or 256 or 128 (sliding window), on [flash_attn_prefill.h](./linalg/flash_attn_prefill.h) | `bfloat16` |
| [q4nx_lm_head.cc](./flm_gemma4/q4nx_lm_head.cc) | AIE API | LM head over q4nx weights: RMS norm, block accumulation, tanh softcap | `uint8_t`, `bfloat16` |
| [decode_attn_qk.cc](./flm_gemma4/decode_attn_qk.cc) | AIE API | Decode attention scores q·k with a running max, global or sliding window | `bfloat16` |
| [decode_attn_qk_kvh2.cc](./flm_gemma4/decode_attn_qk_kvh2.cc) | AIE API | As `decode_attn_qk.cc`, global, two KV heads | `bfloat16` |
| [decode_attn_kv.cc](./flm_gemma4/decode_attn_kv.cc) | AIE API | Decode attention softmax and s·v, global, one KV head | `bfloat16` |
| [decode_attn_kv_kvh2.cc](./flm_gemma4/decode_attn_kv_kvh2.cc) | AIE API | As `decode_attn_kv.cc`, two KV heads | `bfloat16` |
| [decode_swa_attn_kv.cc](./flm_gemma4/decode_swa_attn_kv.cc) | AIE API | As `decode_attn_kv.cc`, sliding window | `bfloat16` |
| [decode_rope.cc](./flm_gemma4/decode_rope.cc) | AIE API | RoPE with the q/k/v RMS norms | `bfloat16` |
| [decode_rms_residual.cc](./flm_gemma4/decode_rms_residual.cc) | AIE API | The layer's four RMS norms and two residual adds | `bfloat16` |
| [decode_proj_main.cc](./flm_gemma4/decode_proj_main.cc) | AIE API | q4nx matrix-vector projections (q/k/v/o, gate/up/down) | `bfloat16` |
| [decode_glu.cc](./flm_gemma4/decode_glu.cc) | AIE API | Gated linear unit (GELU) | `bfloat16` |
| [decode_per_layer_up.cc](./flm_gemma4/decode_per_layer_up.cc) | AIE API | Per-layer-input up projection and norm | `bfloat16` |
| [decode_proj_layer_embedding.cc](./flm_gemma4/decode_proj_layer_embedding.cc) | AIE API | Per-layer-embedding projection and norm | `bfloat16` |
| [decode_gate_layer_embedding.cc](./flm_gemma4/decode_gate_layer_embedding.cc) | AIE API | Per-layer-embedding gate projection with GELU | `bfloat16` |

## linalg
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [mm.cc](./linalg/mm.cc) | AIE API | Matrix/Matrix multiplication | `int8_t`,`int16_t`,`bfloat16` |
| [cascade_mm.cc](./linalg/cascade_mm.cc) | Scalar, cascade intrinsics | Cascade Matrix/Matrix multiply (multi-core) | `int16_t`,`bfloat16` |
| [mm_bfp.cc](./linalg/mm_bfp.cc) | AIE API | Block-floating-point matmul (AIE2P only) | `bfp16` |
| [mm_bfp_mixed.cc](./linalg/mm_bfp_mixed.cc) | AIE API | Mixed-precision BFP matmul (AIE2P only) | `bfp16` |
| [mv_bf16.cc](./linalg/mv_bf16.cc) | AIE API | Matrix/Vector multiply, row-major A (IRON GEMV); `-DA_COL_MAJ` reads A column-major with partial sums carried across calls, bit-identical to row-major; `-DA_CODED` reads A as lossless coded rows (`aie.utils.coded`, decoded by [coded_rows.h](./common/coded_rows.h)), bit-identical to plain | `bfloat16` |
| [mv_i16.cc](./linalg/mv_i16.cc) | AIE API | Matrix/Vector multiply, A word-transposed | `int16_t`→`int32_t` |
| [mha.cc](./linalg/mha.cc) | AIE API | Flash-attention toolkit (matmul_PV, partial_softmax, rescale_O, …) for query blocks a multiple of 8 rows, key blocks of 16, 32 or 64 and a head dimension a multiple of 16; `-DMHA_CAUSAL=0` and `-DMHA_WINDOW=w` select a bidirectional or sliding-window band in place of the causal one; on AIE2 (the factory refuses others), the fused entries run a key block on one core (`attend_block`, `attend_head`, `keep_q`; split decode's `take_q`, `open_partial`, `close_partial`, `merge_partials`), `-DMHA_F32_SCORES` keeps scores in float32, `-DMHA_SOFT_CAP=c` and `-DMHA_REL_BAND` add a soft cap and a relative-position band (`relative_rows`), and `-DMHA_PAIR` splits the head over two neighbouring cores (`pair_scores`, `attend_pair`); composes `softmax_aie2p.h` + its architecture's GEMM header (`mm_aie2.h` or `mm_aie2p.h`) | `bfloat16`, running state and O `float32` |
| [attention_i8.cc](./linalg/attention_i8.cc) | AIE API | One head of int8 attention over a 2-D map (YOLO26n's PSA), a row of queries a call: power-of-two scales, an integer softmax from a 256-entry exp table, rounding half to even | `int8_t`, table `int32_t` |
| [flash_attn_prefill.cc](./linalg/flash_attn_prefill.cc) | AIE API | Flash-attention **prefill** with online softmax, as five per-step entry points an ObjectFifo design drives (`round_begin`, `qk_step`, `block_mid`, `fv_step`, `epilogue`). `-DPREFILL_HEAD_DIM` picks the geometry: 512 global, 256 or 128 sliding-window | `bfloat16` |

## moe
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [router_top_k.cc](./moe/router_top_k.cc) | AIE API | A router's `top_k` expert ids and softmax weights, from one `sample_select` summary | `int32_t` → `int32_t`, `bfloat16` |
| [experts.cc](./moe/experts.cc) | AIE API | One row's gated feed-forward through its chosen experts, from the row and one stream of weight tiles, summed in float32 and rounded once | `bfloat16` |

## norm
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [layer_norm.cc](./norm/layer_norm.cc) | AIE API | Layer normalization — `layer_norm` (eps=1e-5) + `layer_norm_eps` (runtime eps) | `bfloat16` |
| [rms_norm.cc](./norm/rms_norm.cc) | AIE API | RMS normalization — `rms_norm` (eps=1e-5) + `rms_norm_eps` (runtime eps) | `bfloat16` |

## quant
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [q4nx_dequant.cc](./quant/q4nx_dequant.cc) | AIE API | Dequantize packed q4nx scales, minima and 4-bit codes into GEMM-ordered BFP blocks (AIE2P only); geometry via `-DQ4NX_*` | `uint8_t` → `bfp16ebs8` |

## reduce
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [argmax.cc](./reduce/argmax.cc) | AIE API | Index of the max value across a tensor, plus a pairwise record combine | `int32_t`, `bfloat16` |
| [reduce_add.cc](./reduce/reduce_add.cc) | Intrinsics | Sum of elements in a tensor | `int32_t` |
| [reduce_max.cc](./reduce/reduce_max.cc) | AIE API | Max value across a tensor | `int32_t`, `bfloat16`, `float32` |
| [reduce_min.cc](./reduce/reduce_min.cc) | Intrinsics | Min value across a tensor | `int32_t` |
| [maxpool2d.cc](./reduce/maxpool2d.cc) | AIE API | 5x5, stride-1 max pool of one row, padded with -inf (YOLO's SPPF) | `int8_t` |

## rng
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [xoshiro128pp.cc](./rng/xoshiro128pp.cc) | AIE API | xoshiro128++ 1.0, one stream per lane: `WORDS` outputs per lane a call, then the advanced states, through [xoshiro128pp.h](./rng/xoshiro128pp.h) | `uint32_t` |

## sample
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [sample_select.cc](./sample/sample_select.cc) | AIE API | One column's half of exact top-k sampling: reduces its slice of the logits to a summary (the entries above the k-th largest, and a bitmap of the ties at it); geometry via `-DSAMPLE_*`, shared with [sample.h](./sample/sample.h) | `bfloat16` → `int32_t` |
| [sample_combine.cc](./sample/sample_combine.cc) | Generic C | Draws one token from every column's summary, bit for bit as `aie.iron.kernels.sample.sample_ref` does: IEEE soft-float weights through [exp64.h](./sample/exp64.h), summed exactly in fixed point | `int32_t` |

## ssm
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [selective_scan.cc](./ssm/selective_scan.cc) | AIE API | Mamba2's state space recurrence for one head over a block of rows, the float32 state carried across calls | `bfloat16`, `float32` → `bfloat16`, `float32` |
| [gated_delta_rule.cc](./ssm/gated_delta_rule.cc) | AIE API | Gated DeltaNet's recurrence for one value head over a block of rows, the float32 state carried across calls as bf16 limbs (f32 products from exact limb products) | `bfloat16`, `float32` → `bfloat16`, `float32` |

## transformer
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [layer_norm_f32.cc](./transformer/layer_norm_f32.cc) | AIE API | f32 layer normalization: `layer_norm_f32` (identity affine) and `layer_norm_affine_cast` (affine, then cast to bf16) | `float32` |
| [mm_activation_epilogue.cc](./transformer/mm_activation_epilogue.cc) | AIE API | Matmul with fused activation epilogue | `float32` |

## vision
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [bitwiseOR.cc](./vision/bitwiseOR.cc) | AIE API | Bitwise OR of fixed point tensors | `uint8_t`,`int16_t`,`int32_t`|
| [bitwiseAND.cc](./vision/bitwiseAND.cc) | AIE API | Bitwise AND of fixed point tensors | `uint8_t`,`int16_t`,`int32_t` |
| [gray2rgba.cc](./vision/gray2rgba.cc) | AIE API | Convert from grayscale to RGBA format | `uint8_t` |
| [rgba2gray.cc](./vision/rgba2gray.cc) | AIE API | Convert from RGBA format to grayscale | `uint8_t` |
| [rgba2hue.cc](./vision/rgba2hue.cc) | AIE API | Convert from RGBA to hue | `uint8_t` |
| [addWeighted.cc](./vision/addWeighted.cc) | AIE API | Fixed point weighted sum of two tensors | `uint8_t` |
| [threshold.cc](./vision/threshold.cc) | AIE API | Clipping | `uint8_t` |
| [filter2d.cc](./vision/filter2d.cc) | AIE API | Fixed point 2D image processing filter | `uint8_t` |
| [levels.cc](./vision/levels.cc) | Generic C | A row of RGB pixels through per-channel 256-entry tables to bf16 pixels of four channels, a run of them placed in a filled row (an image processor's crop, rescale and normalization, or a letterbox) | `uint8_t` in, `bfloat16` out |
| [grid_decode.cc](./vision/grid_decode.cc) | AIE API | An anchor-free detector's boxes from a row of its prediction map, in float32: centres offset by the grid, sizes through `exp_f32`, both times the stride (YOLOX's `decode_outputs`) | `bfloat16` in, `float` out |
| [resize_linear.cc](./vision/resize_linear.cc) | Generic C | OpenCV's INTER_LINEAR resize of a uint8 RGB image, bit for bit its fixed-point path, a source row in and each output row out once both its rows are in (YOLOX's letterbox) | `uint8_t` |
| [resample_peak.cc](./vision/resample_peak.cc) | Generic C | The largest normalized weight of one core's share of a resize axis's filter table (torch's antialiased bicubic, IEEE float64), and `resample_join`, the larger of two; shared with [resample.h](./vision/resample.h) | `int32_t` |
| [resample_quantize.cc](./vision/resample_quantize.cc) | Generic C | One chunk of that table: each output's first sample, tap count and int16 weights at the precision the peak sets, bit for bit as torch on the CPU | `int32_t` |
| [nms.cc](./vision/nms.cc) | Generic C | A detector's score threshold and class-aware NMS, bit for bit torchvision's CPU `nms` under `batched_nms`'s coordinate-offset trick (YOLOX's `postprocess`): `nms_score` thresholds and compacts a row of [grid_decode](./vision/grid_decode.cc)'s boxes, `nms_finish` sorts and suppresses every candidate of one image | `float` |
| [resize.cc](./vision/resize.cc) | AIE API | A uint8 RGB image resized with those tables, across then down, each pass rounded to uint8 as torch on the CPU, and written as 16x16 patches of `u8 / 255`; six entry points share one core's state | `uint8_t` → `bfloat16` |

## zero
| Name | Coding style | Purpose | Datatypes |
|-|-|-|-|
| [zero.cc](./zero/zero.cc) | AIE API | Fill a tensor with zeroes | template |

## Choosing a depthwise conv1d

The two `dwconv1d` kernels compute the same thing over transposed tensors, and the layout is the whole distinction: it picks the vectorization axis, the tap representation, and which one is faster.

| | channels-first | channels-last |
|-|-|-|
| one call emits | one channel, all timesteps | one timestep, all channels |
| contiguous axis | time | channels |
| taps | `K` scalars, broadcast | `K` vectors of `C`, one per channel |
| vectorizes over | time, via `sliding_mul` (`mac_elem_16_2` on AIE2) | channels, via plain `mac` |
| `K` | runtime-templated, 1–17 | fixed per entry point (5 today) |
| sequence length | runtime | n/a |
| MACs per instruction slot (AIE2P) | 4.2 | 12.2 |

Channels-last retires nearly 3x the MACs per slot because `sliding_mul` spends half its vector on the window halo and then rebuilds each tap's operand with a `vshift`, while the channels-last form's operands are already aligned and every lane is a real MAC.

**That is not a reason to prefer it.** It only pays when the data is already channels-last — transposing to reach it costs more than it saves — and it wants `C * K` resident weights, a compile-time `C`, and program memory linear in `C`. Reach for channels-first by default; reach for channels-last when the producer already emits that layout.
