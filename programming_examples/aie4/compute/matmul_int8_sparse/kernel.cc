//===- kernel.cc - MMAC int8*int8 sparse matrix multiply -----*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// C[4x64] += A[4x128] * B_sparse[128x64], int8 in, int32 out, 4:2 structured
// sparsity on the 128x64 sparse MMAC (MMAC.i sparse). A is dense, 128 K per
// row; B is 64 stored rows x 64 columns, column-major; mask is the 768-byte
// sparsity register image. See set_sparsity_code in test.cpp for its
// encoding. AIE4 has no AIE2-style v256int8_sparse API; the sparse MMAC is
// fed through load_staging.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

using namespace aie;

extern "C" {
void matmul(int8_t *restrict A, int8_t *restrict B, int32_t *restrict C,
            uint32_t *restrict mask);
}

void matmul(int8_t *restrict A, int8_t *restrict B, int32_t *restrict C,
            uint32_t *restrict mask) {
  constexpr unsigned int M = 4;

  v64acc32 acc[M];
#pragma unroll
  for (unsigned l = 0; l < M; l++)
    acc[l] = undef_v64acc32();

  // Stage B (64 stored rows x 64 columns of int8) together with the full
  // 6-Kbit sparsity register image.  The two-argument load_staging writes
  // all six 1-Kbit row slices of Q; insert_staging_sparsity() writes only
  // one of them and would leave the other five stale.
  v128int8 *pB = (v128int8 *)B;
  load_staging(pB, (v32uint32 *)mask);

  // Copy data + mask into the sparse matrix register.
  staging_to_matrix_m128x64int8_sparse();

  // MAC: each A row supplies its 128 dense int8 activations.
#pragma unroll
  for (unsigned int i = 0; i < M; i++) {
    v128int8 Xbuff = *((v128int8 *)((int8_t *)A + i * 128));
    acc[i] = mac_conf(Xbuff, 1, 1, acc[i], /*zero_acc=*/1);
  }

  v64acc32 *restrict pOut = (v64acc32 *)C;
#pragma unroll
  for (unsigned l = 0; l < M; l++)
    *pOut++ = acc[l];
}

//===----------------------------------------------------------------------===//
// Hardware (npu3) entry point.
//
// An AIE4 compute tile has only two input DMA channels, but this kernel
// needs three inputs (A, B and the sparsity mask).  The hardware design
// therefore streams A and the mask as a single contiguous buffer, with the
// 768-byte mask appended after A's 512 bytes, and this thin wrapper splits
// it again.
//===----------------------------------------------------------------------===//

extern "C" {
void matmul_hw(int8_t *restrict AM, int8_t *restrict B, int32_t *restrict C);
}

void matmul_hw(int8_t *restrict AM, int8_t *restrict B, int32_t *restrict C) {
  matmul(AM, B, C, (uint32_t *)(AM + 512));
}
