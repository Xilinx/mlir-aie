//===- broadcast-lane-rank2-aie2p.mlir --------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt %s --convert-aievec-to-llvm="aie-target=aie2p" 2>&1 | FileCheck %s

// llvm.shufflevector takes 1-D vectors only, so a 2-D broadcast is not
// lowered to one.
// CHECK-NOT: llvm.shufflevector
// CHECK: failed to legalize operation 'aievec.broadcast'
func.func @rank2(%v: vector<4x8xbf16>) -> vector<4x8xbf16> {
  %0 = aievec.broadcast %v {idx = 5 : i8} : vector<4x8xbf16>, vector<4x8xbf16>
  return %0 : vector<4x8xbf16>
}
