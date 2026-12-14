//===- kernel.cc - MMAC bf16*bf16 matrix multiply ------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// C[4x64] = A[4x128] * B[128x64], bf16 in, fp32 out, on the 32x64 bf16 MMAC
// (MMAC.f, AIE4b), K in 4 tiles of 32. C is write-only: the first K tile
// starts from zero_acc and the accumulators are then stored over C.
// A arrives as v64bfloat16 (two rows of 32) and each row is extracted per mac.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

using namespace aie;

extern "C" {
void matmul(bfloat16 *restrict A, bfloat16 *restrict B, float *restrict C);
}

void matmul(bfloat16 *restrict A, bfloat16 *restrict B, float *restrict C) {
  constexpr unsigned int K_outer = 4;
  constexpr unsigned int M = 4;

  v64accfloat acc[M];
#pragma unroll
  for (unsigned l = 0; l < M; l++)
    acc[l] = undef_v64accfloat();

  bool zero_acc = 1;

  for (unsigned int k = 0; k < K_outer; k++)
    chess_prepare_for_pipelining {
      v64bfloat16 *pB = (v64bfloat16 *)((bfloat16 *)B + k * 2048);
      load_staging(pB);
      staging_to_matrix_m32x64bfloat16();

#pragma unroll
      for (unsigned int i = 0; i < M / 2; i++) {
        unsigned int offset = (k * M / 2 + i) * 64;
        v64bfloat16 Xbuff = *((v64bfloat16 *)((bfloat16 *)A + offset));
        acc[2 * i] =
            mac_conf(extract_v32bfloat16(Xbuff, 0), acc[2 * i], zero_acc);
        acc[2 * i + 1] =
            mac_conf(extract_v32bfloat16(Xbuff, 1), acc[2 * i + 1], zero_acc);
      }

      zero_acc = 0;
    }

  v64accfloat *restrict pOut = (v64accfloat *)C;
#pragma unroll
  for (unsigned l = 0; l < M / 2; l++) {
    *pOut++ = acc[2 * l];
    *pOut++ = acc[2 * l + 1];
  }
}
