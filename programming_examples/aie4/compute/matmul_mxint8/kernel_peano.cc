//===- kernel_peano.cc - MMAC MXINT8 matrix multiply (Peano) -*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Peano port of kernel.cc (same entry point and semantics) on the Peano AIE4
// intrinsics. Peano has no v128mxint8_unaligned alias and does not tie the
// operands of the plain MXINT8 pops (VLDB.POP mxi_za[i], VLDA.POP mxi_y), so
// register allocation can split one fifo stream across two register sets and
// the MMAC reads garbage. The jump-mode pops are tied, so each vector gets its
// own fill and jump-mode pop; a jump clears the fifo, hence the refill.
//
//===----------------------------------------------------------------------===//

#include <stdint.h>

extern "C" {
void matmul(int8_t *restrict A, int8_t *restrict B, float *restrict C);
}

void matmul(int8_t *restrict A, int8_t *restrict B, float *restrict C) {
  constexpr unsigned K_outer = 4;
  constexpr unsigned M = 4;
  constexpr unsigned mxVecBytes = 132; // 128 int8 mantissa + 4 E8M0 (ebs32)

  v64accfloat acc[M];
#pragma clang loop unroll(full)
  for (unsigned l = 0; l < M; l++)
    acc[l] = undef_v64accfloat();

  fifo_state_t fA, fB;
  int zero_acc = 1;

  for (unsigned k = 0; k < K_outer; k++) {
    // B: 32 vectors (64 K x 64 N) through staging into the MMAC matrix.
    // Each vector gets its own fill + 1D (jump-mode) pop; see the header.
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < 32; j++) {
      v128mxint8_ebs32_unaligned *restrict pB =
          (v128mxint8_ebs32_unaligned *)(B + (k * 32 + j) * mxVecBytes);
      fifo_ld_reset(pB, fB);
      fifo_ld_pop_1d_byte_staging(pB, fB, 0, j);
    }
    staging_to_matrix_m64x64mxint8();

    // A: M/2 vectors, each holding two rows of 64 K. Fill + 2D (jump-mode)
    // pop per vector; the 2D jump itself is a no-op here.
#pragma clang loop unroll(full)
    for (unsigned i = 0; i < M / 2; i++) {
      v128mxint8_ebs32_unaligned *restrict pA =
          (v128mxint8_ebs32_unaligned *)(A + (k * M / 2 + i) * mxVecBytes);
      addr_t cnt = 0;
      fifo_ld_reset(pA, fA);
      v128mxint8 a = fifo_ld_pop_2d_byte(pA, fA, 0, 0, cnt, 0);
      acc[i] = mac_conf(extract_v64mxint8(a, 0), acc[i], zero_acc);
      acc[i + M / 2] =
          mac_conf(extract_v64mxint8(a, 1), acc[i + M / 2], zero_acc);
    }
    zero_acc = 0;
  }

  v64accfloat *restrict pOut = (v64accfloat *)C;
#pragma clang loop unroll(full)
  for (unsigned l = 0; l < M / 2; l++) {
    *pOut++ = acc[l];
    *pOut++ = acc[l + M / 2];
  }
}
