//===- aievec_outside_devices.mlir -----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// aiecc converts the devices' vectors to AIEVec in parallel, one device per
// task. A function outside the devices, which every core's module copies, is
// converted too.

// RUN: rm -rf %t && mkdir -p %t
// RUN: %aiecc --get=input_with_symbols.mlir --tmpdir=%t --output-dir=%t %s
// RUN: FileCheck %s --input-file=%t/input_with_symbols.mlir

// CHECK-LABEL: func.func @outside
// CHECK:         call @getExpBf16

module {
  func.func @outside(%a: vector<16xbf16>) -> vector<16xbf16> {
    %0 = math.exp %a : vector<16xbf16>
    return %0 : vector<16xbf16>
  }
  aie.device(npu1_1col) {
    %t = aie.tile(0, 2)
    %core = aie.core(%t) {
      aie.end
    }
  }
}
