//===- AIE4MaskLowering.h - AIE4 masked vector operations -------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AIE_DIALECT_AIEVEC_TRANSFORMS_AIE4MASKLOWERING_H
#define AIE_DIALECT_AIEVEC_TRANSFORMS_AIE4MASKLOWERING_H

namespace mlir {
class Operation;
} // namespace mlir

namespace xilinx::aievec {

// Lower the masked transfers, maskedload/maskedstore, masked reductions and
// create_mask ops under `root` to AIE4 code that touches only active lanes.
// Other masked operations are left unchanged.
void lowerAIE4Masks(mlir::Operation *root);

} // namespace xilinx::aievec

#endif // AIE_DIALECT_AIEVEC_TRANSFORMS_AIE4MASKLOWERING_H
