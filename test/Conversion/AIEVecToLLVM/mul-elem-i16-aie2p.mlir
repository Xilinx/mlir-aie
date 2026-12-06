//===- mul-elem-i16-aie2p.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// A 64-lane i16 aievec.mul_elem on AIE2P: the I1024.I1024.ACC2048 integer
// multiply-accumulate on a zero accumulator (signed x signed), its 64 acc32
// lanes as <32 x i64>.
// CHECK-LABEL: func.func @mul_i16_64
// CHECK-SAME: (%[[A:.*]]: vector<64xi16>, %[[B:.*]]: vector<64xi16>)
// CHECK-DAG: %[[Z:.*]] = llvm.mlir.constant(dense<0> : vector<32xi64>) : vector<32xi64>
// CHECK-DAG: %[[CONF:.*]] = llvm.mlir.constant(825 : i32) : i32
// CHECK-DAG: %[[A32:.*]] = llvm.bitcast %[[A]] : vector<64xi16> to vector<32xi32>
// CHECK: %[[P:.*]] = "xllvm.intr.aie2p.I1024.I1024.ACC2048.mac.conf"(%[[A32]], %[[B]], %[[Z]], %[[CONF]]) : (vector<32xi32>, vector<64xi16>, vector<32xi64>, i32) -> vector<32xi64>
// CHECK: llvm.bitcast %[[P]] : vector<32xi64> to vector<64xi32>
func.func @mul_i16_64(%a: vector<64xi16>, %b: vector<64xi16>) -> vector<64xi32> {
  %0 = aievec.mul_elem %a, %b : vector<64xi16>, vector<64xi16>, vector<64xi32>
  return %0 : vector<64xi32>
}

