//===- kernel.cc - Vector add bf16 ----------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// bf16 + bf16 -> bf16 on VADD.f, 32 lanes.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

extern "C" {
void vadd_bf16(bfloat16 *restrict a, bfloat16 *restrict b,
               bfloat16 *restrict c);
}

void vadd_bf16(bfloat16 *restrict a, bfloat16 *restrict b,
               bfloat16 *restrict c) {
  constexpr int VECTOR_LEN = 32;
  constexpr int TOTAL_ELEMS = 256;

  for (int i = 0; i < TOTAL_ELEMS; i += VECTOR_LEN) {
    aie::vector<bfloat16, VECTOR_LEN> va =
        aie::load_v<VECTOR_LEN>((bfloat16 *)(a + i));
    aie::vector<bfloat16, VECTOR_LEN> vb =
        aie::load_v<VECTOR_LEN>((bfloat16 *)(b + i));
    aie::vector<bfloat16, VECTOR_LEN> vc = aie::add(va, vb);
    aie::store_v((bfloat16 *)(c + i), vc);
  }
}
