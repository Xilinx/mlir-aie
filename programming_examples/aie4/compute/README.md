<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//-->

# <ins>AIE4 Compute Examples</ins>

These examples exercise the AIE4 (npu3) compute pipeline — the vector unit (VMAC/VADD) and matrix unit (MMAC) — across the data types AIE4 adds on top of AIE2: standard integer and floating point, plus the MicroXcaling (MX) block-scaled formats (MXFP8/6/4, MXINT8).

Every example is a placed design (`<name>_placed.py`) plus an XRT host test (`test.cpp`), driven through a `Makefile` that builds `<name>.elf` via `aiecc --get-full-elf` and runs it on npu3 hardware.

A shared CPU reference library lives in [`cpu_ref/`](./cpu_ref) (`int_types.h`, `fp_types.h`, `mx_types.h`, `reference_ops.h`) and is used by every example's host test to check results.

## Elementwise Multiply (VMAC)

* [vmul_int8x8](./vmul_int8x8) - int8 × int8 → int32 acc, 32 lanes.
* [vmul_int16x16](./vmul_int16x16) - int16 × int16 → int32 acc, 32 lanes.
* [vmul_int32x16](./vmul_int32x16) - int32 × int16 → int64 acc, 16 lanes.
* [vmul_int32x32](./vmul_int32x32) - int32 × int32 → int64 acc, 16 lanes.
* [vmul_fp8](./vmul_fp8) - fp8 × fp8 → fp32 acc, 32 lanes.
* [vmul_fp16](./vmul_fp16) - fp16 × fp16 → fp32 acc, 32 lanes.
* [vmul_bf16](./vmul_bf16) - bf16 × bf16 → fp32 acc, 32 lanes.
* [vmul_bf16_64lane](./vmul_bf16_64lane) - bf16 × bf16 → bf16, 64 lanes, multiply-only.
* [vmul_fp32](./vmul_fp32) - fp32 × fp32 → fp32 acc, 16 lanes.
* [vmul_int32_fp32](./vmul_int32_fp32) - int32 × fp32 → fp32 acc, 16 lanes.

## Vector Add (VADD)

* [vadd_int8](./vadd_int8) - 128 lanes.
* [vadd_int16](./vadd_int16) - 64 lanes.
* [vadd_int32](./vadd_int32) - 32 lanes.
* [vadd_fp32](./vadd_fp32) - 32 lanes.
* [vadd_fp16](./vadd_fp16) - 32 lanes.
* [vadd_bf16](./vadd_bf16) - 32 lanes.

## Matrix Multiply (MMAC)

* [matmul_int4](./matmul_int4) - int4 × int4 → int32, 1×128 · 128×64.
* [matmul_int8](./matmul_int8) - int8 × int8 → int32, 1×64 · 64×64.
* [matmul_int16x8](./matmul_int16x8) - int16 × int8 → int32, 1×64 · 64×64, emulated on the int8 MMAC (A packed to int8).
* [matmul_int8_sparse](./matmul_int8_sparse) - int8 × int8 → int32 with a sparse B operand.
* [matmul_fp8](./matmul_fp8) - fp8 × fp8 → fp32, 1×64 · 64×64.
* [matmul_bf16](./matmul_bf16) - bf16 × bf16 → fp32, 1×32 · 32×64.
* [matmul_fp8_sparse](./matmul_fp8_sparse) - fp8 × fp8 → fp32 with a sparse B operand.
* [matmul_mxfp8](./matmul_mxfp8) - MXFP8 × MXFP8 → fp32, 1×64 · 64×64.
* [matmul_mxfp6](./matmul_mxfp6) - MXFP6 × MXFP6 → fp32, 1×64 · 64×64 (processed as MXFP8).
* [matmul_mxfp4](./matmul_mxfp4) - MXFP4 × MXFP4 → fp32, 1×64 · 64×64.
* [matmul_mxint8](./matmul_mxint8) - MXINT8 × MXINT8 → fp32, 1×64 · 64×64.

---

## Architecture Quick Reference

### Data Type Formats
| Format | Bits | Layout | Bias | Range | Notes |
|--------|------|--------|------|-------|-------|
| fp8 E4M3 | 8 | s1+e4+m3 | 7 | [-448, 448] | OCP standard. No inf, NaN=0x7F/0xFF. Subnorms → 0 on MAC input |
| fp16 IEEE | 16 | s1+e5+m10 | 15 | [-65504, 65504] | Standard IEEE half |
| bf16 | 16 | s1+e8+m7 | 127 | same as fp32 | Truncated fp32 mantissa |
| fp6 E2M3 | 6 | s1+e2+m3 | 1 | [-7.5, 7.5] | AIE4b only, no inf/NaN |
| fp4 E2M1 | 4 | s1+e2+m1 | 1 | [-6, 6] | AIE4b only, no inf/NaN |
| MXFP8 | 8+scale | E4M3 per element, E8M0 per block(32) | 127 (scale) | — | `val = fp8(elem) * 2^(scale-127)` |
| MXFP6 | 6+scale | E2M3 per element, E8M0 per block(32) | 1/127 | — | Processed internally as MXFP8 |
| MXFP4 | 4+scale | E2M1 per element, E8M0 per block(32) | 1/127 | — | 2 elements per byte, 17B per block |
| MXINT8 | 8+scale | S8 (6 frac bits) per element, E8M0 per block(8) | 127 | [-2, 1.984] | Max neg = -2 (asymmetric) |

### Hardware Dimensions
| Operation | Data Types | Matrix A | Matrix B | Output |
|-----------|-----------|----------|----------|--------|
| MMAC int4×4 | int4 | 1×128 | 128×64 | 1×64 (int32) |
| MMAC int8×8 | int8 | 1×64 | 64×64 | 1×64 (int32) |
| MMAC fp8×fp8 | fp8 | 1×64 | 64×64 | 1×64 (fp32) |
| MMAC bf16×bf16 | bf16 | 1×32 | 32×64 | 1×64 (fp32) |
| MMAC MXFP8/6/4 | MX | 1×64 | 64×64 | 1×64 (fp32) |
| MMAC MXINT8 | MX | 1×64 | 64×64 | 1×64 (fp32) |
| VMAC int8 | int8 | — | — | 32 lanes (int32) |
| VMAC int16 | int16 | — | — | 32 lanes (int32) |
| VMAC int32×16 | int32,int16 | — | — | 16 lanes (int64) |
| VMAC int32 | int32 | — | — | 16 lanes (int64) |
| VMAC fp8 | fp8 | — | — | 32 lanes (fp32) |
| VMAC fp16/bf16 | fp16/bf16 | — | — | 32 lanes (fp32) |
| VMAC bf16 64-lane | bf16 | — | — | 64 lanes (bf16) |
| VMAC fp32 | fp32 | — | — | 16 lanes (fp32) |
| VMAC int32×fp32 | int32,fp32 | — | — | 16 lanes (fp32) |
| VADD int8 | int8 | — | — | 128 lanes |
| VADD int16 | int16 | — | — | 64 lanes |
| VADD int32 | int32 | — | — | 32 lanes |

### Key Intrinsics
- **MMAC setup**: `insert_staging()` → `staging_to_matrix_m64x64int8()` / `staging_to_matrix_m64x64mxfp8()`
- **MMAC execute**: `mac_conf(vector, sign_x, sign_z, acc, zero_acc)` (int8) or `mac_conf(vector, acc, zero_acc)` (MX/fp)
- **VMAC**: `aie::mul(a, b)` / `aie::mac(acc, a, b)` via aie_api
- **VADD**: `aie::add(a, b)` / `aie::sub(a, b)` via aie_api
- **MX FIFO load**: `fifo_ld_pop_staging()` → `staging_to_matrix_m64x64mxfp8()`
- **Accumulators**: `v64acc32` (int), `v64accfloat` (fp), `undef_v64acc32()`/`undef_v64accfloat()` to init
- **SRS/UPS**: `aie::vector_cast<>()` or SRS/UPS intrinsics for acc→vector conversion

### Verification Tolerances
- Integer results: **exact match**
- fp32 from fp8/bf16 inputs: **relative tolerance 1e-3**
- fp32 from MX formats: **tolerance depends on element precision** (1e-2 for MXFP4, 1e-3 for MXFP8)
- Native fp32 operations: **1 ULP**

---

## Hardware Flow (npu3, XRT)

Every example contains:

| file | role |
|---|---|
| `kernel.cc` | compute kernel |
| `<name>_placed.py` | placed object-FIFO design (shim -> compute tile -> shim) |
| `Makefile` | builds `<name>.elf` via `aiecc --get-full-elf`, plus `test.exe` |
| `test.cpp` | XRT host: fills BOs, launches `main:sequence`, checks against `cpu_ref` |

Build and run one example:

```
make            # <name>.elf + test.exe
make run        # ./test.exe <name>.elf
```

Each example's hardware flow is tested on npu3 by its `run_npu3_makefile.lit`
(`REQUIRES: ryzen_ai_npu3, peano`).

### Peano (default) and Chess

The kernel and core are compiled with Peano by default
(`$PEANO_INSTALL_DIR/bin/clang++`, `aiecc --peano`). Chess is optional and
needs the Vitis AIE Essentials tools:

```
make                            # Peano
make KERNEL_CC=chess            # xchesscc_wrapper, aiecc --xchesscc --xbridge
make run KERNEL_CC=chess
```

Run `make clean` when switching compilers; both write `project/kernel.o`.
Most examples compile the same `kernel.cc` with both compilers. Three have a
`kernel_peano.cc` with the same entry points, used by the default Peano build,
because of Peano gaps described in each file's header:

* `matmul_int8_sparse`, `matmul_fp8_sparse` - Peano cannot select the
  two-argument `load_staging(B, mask)`, so the sparsity rows are loaded by a
  small file-scope assembly helper.
* `matmul_mxint8` - Peano lacks `v128mxint8_unaligned` and does not tie the
  operands of the plain MX fifo pops, so each vector uses a fill plus a
  jump-mode pop.

`matmul_mxfp8`, `matmul_mxfp6` and `matmul_mxfp4` reject `KERNEL_CC=peano`:
Peano cannot select the MXFP8 MMAC yet. They default to Chess, and their
`run_npu3_makefile.lit` is the one test that requires Chess
(`REQUIRES: ryzen_ai_npu3, chess`).

The other examples also have a `run_npu3_chess.lit` that builds with
`KERNEL_CC=chess`. It requires `chess` and `aie4_chess_full`, so it runs only
on request: `lit -D aie4_chess_full=1`.

Design notes:

- A single compute tile at (0, 2) in column 0. Inputs arrive over object
  FIFOs on two shim MM2S channels, the result drains on one S2MM channel:

  ```
  DDR --(shim MM2S ch0)--> inA  --> core(0, 2) --> outC --(S2MM)--> DDR
  DDR --(shim MM2S ch1)--> inB  -->
  ```

  The `controller_id` attribute on the shim tile and the
  `Control32 -> Controller32` packetflow (the CERT control-packet return
  path) are required npu3 CERT boilerplate.
- Several designs declare buffers of packed sub-word data (bf16, fp16, int4,
  int8, int16) as `i32` words and the kernel casts internally. This keeps the
  `external_func` call well typed against the kernel's signature.
- A compute tile has only **two** input DMA channels. The two sparse examples
  need three inputs, so they stream the activations and the sparsity mask as
  one contiguous buffer and split it again on the core with an additive
  `matmul_hw` wrapper at the bottom of their `kernel.cc`.
- The two sparse examples load the sparsity mask with the two-argument
  `load_staging(B, mask)`; the one-argument `insert_staging_sparsity()` does not
  fill the whole sparsity register. Both tests drive an independent random
  sparsity pattern per column.
