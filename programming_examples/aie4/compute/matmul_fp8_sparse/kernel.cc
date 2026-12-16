//===- kernel.cc - MMAC fp8*fp8 sparse matrix multiply -------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// C[4x64] += A[4x128] * B_sparse[128x64], fp8 in, fp32 out, 4:2 structured
// sparsity on the 128x64 fp8 sparse matrix register QF_Zb (MMAC.f sparse).
// A is dense, 128 K per row; B is 64 stored rows x 64 columns, column-major;
// mask is the 768-byte sparsity register image. See set_sparsity_code in
// test.cpp for its encoding.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

using namespace aie;

extern "C" {
void matmul(int8_t *restrict A, int8_t *restrict B, float *restrict C,
            uint32_t *restrict mask);
}

void matmul(int8_t *restrict A, int8_t *restrict B, float *restrict C,
            uint32_t *restrict mask) {
  constexpr unsigned int M = 4;

  v64accfloat acc[M];
#pragma unroll
  for (unsigned l = 0; l < M; l++)
    acc[l] = undef_v64accfloat();

  // Stage B (64 stored rows x 64 columns of fp8) together with the full
  // 6-Kbit sparsity register image.  The two-argument load_staging writes
  // all six 1-Kbit row slices of Q; insert_staging_sparsity() writes only
  // one of them and would leave the other five stale.
  v128float8 *pB = (v128float8 *)B;
  load_staging(pB, (v32uint32 *)mask);

  // Copy data + mask to the QF_Zb matrix register
  staging_to_matrix_m128x64float8_sparse();

  // MAC: each A row supplies its 128 dense fp8 activations
#pragma unroll
  for (unsigned int i = 0; i < M; i++) {
    v128float8 Xbuff = *((v128float8 *)((int8_t *)A + i * 128));
    acc[i] = mac_conf(Xbuff, acc[i], 1);
  }

  v64accfloat *restrict pOut = (v64accfloat *)C;
#pragma unroll
  for (unsigned l = 0; l < M; l++)
    *pOut++ = acc[l];
}

//===----------------------------------------------------------------------===//
// Hardware (npu3) entry point.
//
// An AIE4 compute tile has only two input DMA channels, but this kernel
// needs three inputs (A, B and the sparsity mask).  The hardware design
// therefore streams A and the mask as a single contiguous buffer -- A's 512
// bytes followed by the mask's 768 bytes -- and this thin wrapper splits it
// again.
//===----------------------------------------------------------------------===//

extern "C" {
void matmul_hw(int8_t *restrict AM, int8_t *restrict B, float *restrict C);
}

void matmul_hw(int8_t *restrict AM, int8_t *restrict B, float *restrict C) {
  matmul(AM, B, C, (uint32_t *)(AM + 512));
}
