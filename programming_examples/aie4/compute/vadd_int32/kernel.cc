//===- kernel.cc - Vector add int32 ---------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

extern "C" {
void vadd_int32(int32_t *restrict a, int32_t *restrict b, int32_t *restrict c);
}

void vadd_int32(int32_t *restrict a, int32_t *restrict b, int32_t *restrict c) {
  constexpr int VECTOR_LEN = 16;
  constexpr int TOTAL_ELEMS = 256;

  for (int i = 0; i < TOTAL_ELEMS; i += VECTOR_LEN) {
    aie::vector<int32, VECTOR_LEN> va =
        aie::load_v<VECTOR_LEN>((int32_t *)(a + i));
    aie::vector<int32, VECTOR_LEN> vb =
        aie::load_v<VECTOR_LEN>((int32_t *)(b + i));
    aie::vector<int32, VECTOR_LEN> vc = aie::add(va, vb);
    aie::store_v((int32_t *)(c + i), vc);
  }
}
