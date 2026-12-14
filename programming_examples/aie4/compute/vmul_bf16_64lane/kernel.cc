//===- kernel.cc - VMAC bf16*bf16 64-lane MUL only ----------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// bf16 * bf16 -> bf16 on the VMAC in 64-lane mode: multiply only, no
// accumulate. VMUL.f.64 with bmode=2.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

extern "C" {
void vmul_bf16_64(bfloat16 *restrict a, bfloat16 *restrict b,
                  bfloat16 *restrict c);
}

void vmul_bf16_64(bfloat16 *restrict a, bfloat16 *restrict b,
                  bfloat16 *restrict c) {
  constexpr int VECTOR_LEN = 32;
  constexpr int TOTAL_ELEMS = 256;

  for (int i = 0; i < TOTAL_ELEMS; i += VECTOR_LEN) {
    aie::vector<bfloat16, VECTOR_LEN> va =
        aie::load_v<VECTOR_LEN>((bfloat16 *)(a + i));
    aie::vector<bfloat16, VECTOR_LEN> vb =
        aie::load_v<VECTOR_LEN>((bfloat16 *)(b + i));
    aie::accum<accfloat, VECTOR_LEN> acc = aie::mul(va, vb);
    aie::vector<bfloat16, VECTOR_LEN> result =
        acc.template to_vector<bfloat16>();
    aie::store_v((bfloat16 *)(c + i), result);
  }
}
