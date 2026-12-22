//===- aie4_vectorization_refused.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The AIE4 vectorization options are refused for a design with no AIE4
// device, and --aie4-contract-afn is refused without the two options the
// matrix MAC needs.

// RUN: rm -rf %t && mkdir -p %t
// RUN: sed 's/DEVICE/npu2/' %s > %t/npu2.mlir
// RUN: sed 's/DEVICE/npu3/' %s > %t/npu3.mlir
// RUN: not %aiecc --enable-aie4-vectorization --get=input_with_symbols.mlir --tmpdir=%t/a %t/npu2.mlir 2>&1 | FileCheck %s --check-prefix=OTHER
// RUN: not %aiecc --aie4-flush-subnormals --get=input_with_symbols.mlir --tmpdir=%t/b %t/npu2.mlir 2>&1 | FileCheck %s --check-prefix=OTHER
// RUN: not %aiecc --aie4-contract-afn --enable-aie4-vectorization --get=input_with_symbols.mlir --tmpdir=%t/c %t/npu3.mlir 2>&1 | FileCheck %s --check-prefix=AFN
// RUN: not %aiecc --aie4-contract-afn --aie4-flush-subnormals --get=input_with_symbols.mlir --tmpdir=%t/d %t/npu3.mlir 2>&1 | FileCheck %s --check-prefix=AFN

// OTHER: --enable-aie4-vectorization, --aie4-flush-subnormals and --aie4-contract-afn apply to AIE4 devices only
// AFN: cannot take --aie4-contract-afn without --enable-aie4-vectorization and --aie4-flush-subnormals

module {
  aie.device(DEVICE) {
    %tile = aie.tile(0, 2)
    %core = aie.core(%tile) {
      aie.end
    }
  }
}
