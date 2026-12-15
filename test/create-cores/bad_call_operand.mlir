//===- bad_call_operand.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-create-cores %s -verify-diagnostics

// A core gets a buffer per call operand, so each must be a memref or scalar.

aie.device(xcvc1902) {
  %c0 = arith.constant 0 : index
  func.func @task0(%arg0: index) -> () {
    return
  }
  // expected-error@+1 {{'func.call' op operand 0 has type 'index'; a core call takes only memrefs and scalars}}
  func.call @task0(%c0) { aie.x = 1, aie.y = 1 } : (index) -> ()
}
