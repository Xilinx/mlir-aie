//===- kernel.cc - VMAC fp8*fp8 elementwise multiply ----------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// fp8 (E4M3) * fp8 -> fp32 on the VMAC: 32 lanes, fp32 accumulator.
// VMUL.f/VMAC.f with bmode=0.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

extern "C" {
void vmul_fp8(int8_t *restrict a, int8_t *restrict b, float *restrict c);
}

void vmul_fp8(int8_t *restrict a, int8_t *restrict b, float *restrict c) {
  constexpr int VECTOR_LEN = 32;
  constexpr int TOTAL_ELEMS = 256;

  for (int i = 0; i < TOTAL_ELEMS; i += VECTOR_LEN) {
    aie::vector<float8, VECTOR_LEN> va =
        aie::load_v<VECTOR_LEN>((float8 *)(a + i));
    aie::vector<float8, VECTOR_LEN> vb =
        aie::load_v<VECTOR_LEN>((float8 *)(b + i));
    aie::accum<accfloat, VECTOR_LEN> acc = aie::mul(va, vb);
    aie::store_v((float *)(c + i), acc.template to_vector<float>());
  }
}
