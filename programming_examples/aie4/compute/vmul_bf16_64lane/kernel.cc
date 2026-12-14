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
  constexpr int VECTOR_LEN = 64;
  constexpr int TOTAL_ELEMS = 256;

  for (int i = 0; i < TOTAL_ELEMS; i += VECTOR_LEN) {
    aie::vector<bfloat16, VECTOR_LEN> va =
        aie::load_v<VECTOR_LEN>((bfloat16 *)(a + i));
    aie::vector<bfloat16, VECTOR_LEN> vb =
        aie::load_v<VECTOR_LEN>((bfloat16 *)(b + i));
    // mul<bfloat16> returns a bf16 vector directly (mul_elem_64b), with no
    // fp32 accumulator, unlike aie::mul(va, vb) in ../vmul_bf16.
    aie::vector<bfloat16, VECTOR_LEN> result = aie::mul<bfloat16>(va, vb);
    aie::store_v((bfloat16 *)(c + i), result);
  }
}
