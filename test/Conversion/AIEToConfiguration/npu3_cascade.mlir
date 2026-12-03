//===- npu3_cascade.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 cascade directions are configured as on AIE2, in the core tile's
// accumulator control register (0xA1060): input bit 0 (North 0, West 1),
// output bit 1 (South 0, East 1). Core row r sits at address row r + 4.

// RUN: aie-opt --convert-aie-to-transaction %s | FileCheck %s

// CHECK-LABEL: aie.device(npu3)
// (1,3): 0x2000000 | 7 << 20 | 0xA1060, North -> East.
// CHECK: %[[A0:.*]] = arith.constant 41554016 : i32
// CHECK-NEXT: %[[V0:.*]] = arith.constant 2 : i32
// CHECK-NEXT: aiex.npu.write32(%[[A0]], %[[V0]])
// (1,4): West -> South.
// CHECK: %[[A1:.*]] = arith.constant 42602592 : i32
// CHECK-NEXT: %[[V1:.*]] = arith.constant 1 : i32
// CHECK-NEXT: aiex.npu.write32(%[[A1]], %[[V1]])
aie.device(npu3) {
  %t13 = aie.tile(1, 3)
  %t14 = aie.tile(1, 4)
  aie.configure_cascade(%t13, North, East)
  aie.configure_cascade(%t14, West, South)
}
