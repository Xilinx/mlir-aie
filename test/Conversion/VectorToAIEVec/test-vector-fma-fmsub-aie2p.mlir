//===- test-vector-fma-fmsub-aie2p.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An f32 vector.fma with bf16 inputs and one factor negated, fma(-a, b, acc),
// is acc - a*b: a multiply-subtract on the bf16 multiplier (aie::msc).

// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s
// RUN: aie-opt %s -split-input-file --convert-vector-to-aievec="aie-target=aie2p" --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: func @fms_16
// CHECK-SAME: (%[[A:.*]]: vector<16xbf16>, %[[B:.*]]: vector<16xbf16>, %[[ACC:.*]]: vector<16xf32>)
// CHECK: aievec.mac_elem %[[A]], %[[B]], %[[ACC]] {fmsub = true} : vector<16xbf16>, vector<16xbf16>, vector<16xf32>
// CHECK-NOT: arith.negf
// LLVM-LABEL: func @fms_16
// LLVM: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"
// LLVM-NOT: bf.mac.conf
func.func @fms_16(%a: vector<16xbf16>, %b: vector<16xbf16>, %acc: vector<16xf32>) -> vector<16xf32> {
  %0 = arith.extf %a : vector<16xbf16> to vector<16xf32>
  %1 = arith.extf %b : vector<16xbf16> to vector<16xf32>
  %2 = arith.negf %0 : vector<16xf32>
  %3 = vector.fma %2, %1, %acc : vector<16xf32>
  return %3 : vector<16xf32>
}

// -----

// The negated factor may be either one.
// CHECK-LABEL: func @fms_32
// CHECK-SAME: (%[[A:.*]]: vector<32xbf16>, %[[B:.*]]: vector<32xbf16>, %[[ACC:.*]]: vector<32xf32>)
// CHECK: aievec.mac_elem %[[A]], %[[B]], %[[ACC]] {fmsub = true} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// LLVM-LABEL: func @fms_32
// LLVM: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"
// LLVM-NOT: bf.mac.conf
func.func @fms_32(%a: vector<32xbf16>, %b: vector<32xbf16>, %acc: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = arith.negf %1 : vector<32xf32>
  %3 = vector.fma %0, %2, %acc : vector<32xf32>
  return %3 : vector<32xf32>
}

// -----

// 64 lanes: the I1024.I1024.ACC2048 multiply-subtract.
// CHECK-LABEL: func @fms_64
// CHECK-SAME: (%[[A:.*]]: vector<64xbf16>, %[[B:.*]]: vector<64xbf16>, %[[ACC:.*]]: vector<64xf32>)
// CHECK: aievec.mac_elem %[[A]], %[[B]], %[[ACC]] {fmsub = true} : vector<64xbf16>, vector<64xbf16>, vector<64xf32>
// LLVM-LABEL: func @fms_64
// LLVM: "xllvm.intr.aie2p.I1024.I1024.ACC2048.bf.msc.conf"
// LLVM-NOT: bf.mac.conf
func.func @fms_64(%a: vector<64xbf16>, %b: vector<64xbf16>, %acc: vector<64xf32>) -> vector<64xf32> {
  %0 = arith.extf %a : vector<64xbf16> to vector<64xf32>
  %1 = arith.extf %b : vector<64xbf16> to vector<64xf32>
  %2 = arith.negf %0 : vector<64xf32>
  %3 = vector.fma %2, %1, %acc : vector<64xf32>
  return %3 : vector<64xf32>
}

// -----

// Both factors negated is a multiply-add.
// CHECK-LABEL: func @fma_both_negated
// CHECK: aievec.mac_elem
// CHECK-NOT: fmsub
// LLVM-LABEL: func @fma_both_negated
// LLVM: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mac.conf"
// LLVM-NOT: bf.msc.conf
func.func @fma_both_negated(%a: vector<16xbf16>, %b: vector<16xbf16>, %acc: vector<16xf32>) -> vector<16xf32> {
  %0 = arith.extf %a : vector<16xbf16> to vector<16xf32>
  %1 = arith.extf %b : vector<16xbf16> to vector<16xf32>
  %2 = arith.negf %0 : vector<16xf32>
  %3 = arith.negf %1 : vector<16xf32>
  %4 = vector.fma %2, %3, %acc : vector<16xf32>
  return %4 : vector<16xf32>
}

// -----

// A product accumulated after a plain multiply, as aie::mul then aie::msc.
// CHECK-LABEL: func @mul_then_fms
// CHECK: aievec.mul_elem
// CHECK: aievec.mac_elem {{.*}} {fmsub = true}
// LLVM-LABEL: func @mul_then_fms
// LLVM: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"
// LLVM: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"
func.func @mul_then_fms(%a: vector<16xbf16>, %b: vector<16xbf16>, %c: vector<16xbf16>, %d: vector<16xbf16>) -> vector<16xf32> {
  %0 = arith.extf %a : vector<16xbf16> to vector<16xf32>
  %1 = arith.extf %b : vector<16xbf16> to vector<16xf32>
  %2 = arith.extf %c : vector<16xbf16> to vector<16xf32>
  %3 = arith.extf %d : vector<16xbf16> to vector<16xf32>
  %4 = arith.mulf %0, %1 : vector<16xf32>
  %5 = arith.negf %2 : vector<16xf32>
  %6 = vector.fma %5, %3, %4 : vector<16xf32>
  return %6 : vector<16xf32>
}

// -----

// math.fma takes the same form.
// CHECK-LABEL: func @math_fms_32
// CHECK: aievec.mac_elem {{.*}} {fmsub = true} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>
// LLVM-LABEL: func @math_fms_32
// LLVM: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"
func.func @math_fms_32(%a: vector<32xbf16>, %b: vector<32xbf16>, %acc: vector<32xf32>) -> vector<32xf32> {
  %0 = arith.extf %a : vector<32xbf16> to vector<32xf32>
  %1 = arith.extf %b : vector<32xbf16> to vector<32xf32>
  %2 = arith.negf %0 : vector<32xf32>
  %3 = math.fma %2, %1, %acc : vector<32xf32>
  return %3 : vector<32xf32>
}
