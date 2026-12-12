//===- lut_based_ops.h ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// getExpBf16, getTanhBf16, getInvBf16 and getGeluBf16 and their tables are
// not ported to AIE4; the library kernels built for it take the exp2, tanh
// and inv instructions instead. This keeps the constants kernels share with
// AIE2 and AIE2P.
//===----------------------------------------------------------------------===//
#ifndef __LUT_BASED_OPS_H__
#define __LUT_BASED_OPS_H__

#include "aie_api/aie.hpp"

// The input domain bf16_exp saturates to, the same on every architecture
// (see aie_runtime_lib/AIE2/lut_based_ops.h).
static constexpr float EXP_BF16_CLAMP = 88.0f;

#endif //__LUT_BASED_OPS_H__
