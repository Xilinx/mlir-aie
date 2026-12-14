//===- kernel.cc - VMAC bf16*bf16 elementwise multiply --------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// bf16 * bf16 -> fp32 on the VMAC: 32 lanes, fp32 accumulator.
// VMUL.f/VMAC.f with bmode=1 (bf16 shares the fp16 bmode).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

extern "C" {
void vmul_bf16(bfloat16 *restrict a, bfloat16 *restrict b, float *restrict c);
}

void vmul_bf16(bfloat16 *restrict a, bfloat16 *restrict b, float *restrict c) {
  constexpr int VECTOR_LEN = 32;
  constexpr int TOTAL_ELEMS = 256;

  for (int i = 0; i < TOTAL_ELEMS; i += VECTOR_LEN) {
    aie::vector<bfloat16, VECTOR_LEN> va =
        aie::load_v<VECTOR_LEN>((bfloat16 *)(a + i));
    aie::vector<bfloat16, VECTOR_LEN> vb =
        aie::load_v<VECTOR_LEN>((bfloat16 *)(b + i));
    aie::accum<accfloat, VECTOR_LEN> acc = aie::mul(va, vb);
    aie::store_v((float *)(c + i), acc.template to_vector<float>());
  }
}
