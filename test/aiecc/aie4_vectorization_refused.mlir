//===- aie4_vectorization_refused.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// --enable-aie4-vectorization is refused for a design with no AIE4 device.

// RUN: not %aiecc --enable-aie4-vectorization --get=input_with_symbols.mlir --tmpdir=%t %s 2>&1 | FileCheck %s

// CHECK: --enable-aie4-vectorization applies to AIE4 devices only

module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %core = aie.core(%tile) {
      aie.end
    }
  }
}
