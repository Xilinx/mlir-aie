//===- mac-elem-bf16-aie2p.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// bf16 aievec.mac_elem on AIE2P: one multiply-accumulate (or, with fmsub,
// multiply-subtract) intrinsic per op, by lane count. 16 lanes are padded to
// 32 for the 512-bit multiplier.

// CHECK-LABEL: func.func @mac_16
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mac.conf"
// CHECK-SAME: (vector<32xbf16>, vector<32xbf16>, vector<16xf32>, i32) -> vector<16xf32>
func.func @mac_16(%a: vector<16xbf16>, %b: vector<16xbf16>, %c: vector<16xf32>) -> vector<16xf32> {
  %0 = aievec.mac_elem %a, %b, %c : vector<16xbf16>, vector<16xbf16>, vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// CHECK-LABEL: func.func @mac_32
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mac.conf"
// CHECK-SAME: (vector<32xbf16>, vector<32xbf16>, vector<32xf32>, i32) -> vector<32xf32>
func.func @mac_32(%a: vector<32xbf16>, %b: vector<32xbf16>, %c: vector<32xf32>) -> vector<32xf32> {
  %0 = aievec.mac_elem %a, %b, %c : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// CHECK-LABEL: func.func @mac_64
// CHECK-SAME: (%[[A:.*]]: vector<64xbf16>, %[[B:.*]]: vector<64xbf16>, %[[C:.*]]: vector<64xf32>)
// CHECK: "xllvm.intr.aie2p.I1024.I1024.ACC2048.bf.mac.conf"(%[[A]], %[[B]], %[[C]], %{{.*}}) : (vector<64xbf16>, vector<64xbf16>, vector<64xf32>, i32) -> vector<64xf32>
func.func @mac_64(%a: vector<64xbf16>, %b: vector<64xbf16>, %c: vector<64xf32>) -> vector<64xf32> {
  %0 = aievec.mac_elem %a, %b, %c : vector<64xbf16>, vector<64xbf16>, vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

// CHECK-LABEL: func.func @msc_64
// CHECK-SAME: (%[[A:.*]]: vector<64xbf16>, %[[B:.*]]: vector<64xbf16>, %[[C:.*]]: vector<64xf32>)
// CHECK: "xllvm.intr.aie2p.I1024.I1024.ACC2048.bf.msc.conf"(%[[A]], %[[B]], %[[C]], %{{.*}}) : (vector<64xbf16>, vector<64xbf16>, vector<64xf32>, i32) -> vector<64xf32>
// CHECK-NOT: bf.mac.conf
func.func @msc_64(%a: vector<64xbf16>, %b: vector<64xbf16>, %c: vector<64xf32>) -> vector<64xf32> {
  %0 = aievec.mac_elem %a, %b, %c {fmsub = true} : vector<64xbf16>, vector<64xbf16>, vector<64xf32>
  return %0 : vector<64xf32>
}

