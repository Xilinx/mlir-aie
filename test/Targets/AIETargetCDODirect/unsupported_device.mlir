//===- unsupported_device.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: mkdir -p %t
// RUN: not aie-translate --aie-generate-cdo --work-dir-path=%t %s 2>&1 | FileCheck %s

// CHECK: error: 'aie.device' op CDO generation supports only NPU and AIE-ML (AIE2) devices
module {
  aie.device(xcvc1902) {
    %t = aie.tile(2, 3)
  }
}
