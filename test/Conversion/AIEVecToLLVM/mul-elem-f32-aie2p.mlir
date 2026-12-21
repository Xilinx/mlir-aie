//===- mul-elem-f32-aie2p.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// A 32-lane f32 multiply emulated with bf16 multiplies. Each operand
// is split into three bf16 parts: x = a + b + c, where a is x rounded to
// bf16, b the rest rounded to bf16 (an msc of a by ones from x), and c what
// remains after b; y = d + e + f likewise. The nine products are each a
// multiply of their own, summed by accumulator adds in a fixed order, the
// smallest first: c f, c e, b f, a f, b e, d c, b d, a e, a d. The adds are
// the f32 add_elem lowering's, which moves pairs of lanes as i64.

// CHECK-LABEL: func.func @mul_f32
// CHECK-SAME: (%[[X:.*]]: vector<32xf32>, %[[Y:.*]]: vector<32xf32>)
// CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(dense<1.000000e+00> : vector<32xbf16>)
// CHECK: %[[A:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[X]])
// CHECK: %[[XR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[A]], %[[ONE]], %[[X]],
// CHECK: %[[B:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[XR]])
// CHECK: %[[XRR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[B]], %[[ONE]], %[[XR]],
// CHECK: %[[C:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[XRR]])
// CHECK: %[[D:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[Y]])
// CHECK: %[[YR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[D]], %[[ONE]], %[[Y]],
// CHECK: %[[E:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[YR]])
// CHECK: %[[YRR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[E]], %[[ONE]], %[[YR]],
// CHECK: %[[F:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[YRR]])
// CHECK-NOT: mac
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[C]], %[[F]],
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[C]], %[[E]],
// CHECK: llvm.bitcast %{{.*}} : vector<32xf32> to vector<16xi64>
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: llvm.bitcast %{{.*}} : vector<16xi64> to vector<32xf32>
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[B]], %[[F]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A]], %[[F]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[B]], %[[E]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[D]], %[[C]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[B]], %[[D]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A]], %[[E]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A]], %[[D]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK-NOT: mac
// CHECK: return
func.func @mul_f32(%x: vector<32xf32>, %y: vector<32xf32>) -> vector<32xf32> {
  %0 = aievec.mul_elem %x, %y : vector<32xf32>, vector<32xf32>, vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// At 16 lanes the same, on the 16-lane accumulator: each bf16 part fills the
// low half of the multiplier's 32-lane operand and the high half is poison.
// CHECK-LABEL: func.func @mul_f32_16
// CHECK-SAME: (%[[X:.*]]: vector<16xf32>, %{{.*}}: vector<16xf32>)
// CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(dense<1.000000e+00> : vector<32xbf16>)
// CHECK: %[[AH:.*]] = "xllvm.intr.aie2p.v16accfloat.to.v16bf16"(%[[X]])
// CHECK: %[[A:.*]] = vector.shuffle %[[AH]], %[[AH]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"(%[[A]], %[[ONE]], %[[X]],
// CHECK-COUNT-3: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"
// CHECK-NOT: mac
// CHECK-COUNT-9: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"
// CHECK-NOT: ACC1024
// CHECK: return
func.func @mul_f32_16(%x: vector<16xf32>, %y: vector<16xf32>) -> vector<16xf32> {
  %0 = aievec.mul_elem %x, %y : vector<16xf32>, vector<16xf32>, vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// An n-D operand is flattened for the multiply and the result reshaped back.
// CHECK-LABEL: func.func @mul_f32_2x16
// CHECK-SAME: (%[[X:.*]]: vector<2x16xf32>, %[[Y:.*]]: vector<2x16xf32>)
// CHECK: %[[XF:.*]] = vector.shape_cast %[[X]] : vector<2x16xf32> to vector<32xf32>
// CHECK: %[[XC:.*]] = llvm.bitcast %[[XF]] : vector<32xf32> to vector<32xf32>
// CHECK: vector.shape_cast %[[Y]] : vector<2x16xf32> to vector<32xf32>
// CHECK: "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[XC]])
// CHECK-COUNT-9: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"
// CHECK: %[[R:.*]] = vector.shape_cast %{{.*}} : vector<32xf32> to vector<2x16xf32>
// CHECK: return %[[R]]
func.func @mul_f32_2x16(%x: vector<2x16xf32>, %y: vector<2x16xf32>) -> vector<2x16xf32> {
  %0 = aievec.mul_elem %x, %y : vector<2x16xf32>, vector<2x16xf32>, vector<2x16xf32>
  return %0 : vector<2x16xf32>
}

// -----

// An operand widened from bf16 is its own first part, and its second and
// third are zero: of the nine products only its three with the other
// operand's parts are not zero. They are added in the nine-product order
// after one of the zeros, the operand's rest rounded to bf16 times the other's
// first part, which keeps the sign of a zero result and makes an infinite
// operand give NaN, as the nine-product sum does. The first part is the
// widened operand's bf16 rounding; the bf16 operand is not read past the
// widening.
// CHECK-LABEL: func.func @mul_bf16_f32
// CHECK-SAME: (%[[XB:.*]]: vector<32xbf16>, %[[Y:.*]]: vector<32xf32>)
// CHECK-DAG: %[[X:.*]] = "xllvm.intr.aie2p.v32bf16.to.v32accfloat"(%[[XB]])
// CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(dense<1.000000e+00> : vector<32xbf16>)
// CHECK: %[[D:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[Y]])
// CHECK: %[[YR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[D]], %[[ONE]], %[[Y]],
// CHECK: %[[E:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[YR]])
// CHECK: %[[YRR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[E]], %[[ONE]], %[[YR]],
// CHECK: %[[F:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[YRR]])
// CHECK: %[[A:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[X]])
// CHECK: %[[XR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[A]], %[[ONE]], %[[X]],
// CHECK: %[[B:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[XR]])
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[B]], %[[D]],
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A]], %[[F]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A]], %[[E]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A]], %[[D]],
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// CHECK-NOT: bf.mul.conf
// CHECK-NOT: %[[XB]]
// CHECK: return
func.func @mul_bf16_f32(%xb: vector<32xbf16>, %y: vector<32xf32>) -> vector<32xf32> {
  %w = aievec.ups %xb {shift = 0 : i8} : vector<32xbf16>, vector<32xf32>
  %x = aievec.cast %w {isResAcc = false} : vector<32xf32>, vector<32xf32>
  %0 = aievec.mul_elem %x, %y : vector<32xf32>, vector<32xf32>, vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// The same with the bf16 operand on the right, at 16 lanes.
// CHECK-LABEL: func.func @mul_f32_bf16_16
// CHECK-SAME: (%[[X:.*]]: vector<16xf32>, %[[YB:.*]]: vector<16xbf16>)
// CHECK: %[[Y:.*]] = "xllvm.intr.aie2p.v16bf16.to.v16accfloat"(%[[YB]])
// CHECK: %[[DH:.*]] = "xllvm.intr.aie2p.v16accfloat.to.v16bf16"(%[[Y]])
// CHECK: %[[D:.*]] = vector.shuffle %[[DH]], %[[DH]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"(%[[D]], %{{.*}}, %[[Y]],
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"(%[[D]],
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"(%[[D]],
// CHECK: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"(%[[D]],
// CHECK-NOT: bf.mul.conf
// CHECK-NOT: %[[YB]]
// CHECK: return
func.func @mul_f32_bf16_16(%x: vector<16xf32>, %yb: vector<16xbf16>) -> vector<16xf32> {
  %w = aievec.ups %yb {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  %y = aievec.cast %w {isResAcc = false} : vector<16xf32>, vector<16xf32>
  %0 = aievec.mul_elem %x, %y : vector<16xf32>, vector<16xf32>, vector<16xf32>
  return %0 : vector<16xf32>
}

// -----

// A constant exact in bf16 holds bf16 values too; its first part is its bf16
// rounding, as for any operand.
// CHECK-LABEL: func.func @mul_f32_const
// CHECK-COUNT-4: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"
// CHECK-NOT: bf.mul.conf
// CHECK: return
func.func @mul_f32_const(%x: vector<32xf32>) -> vector<32xf32> {
  %c = arith.constant dense<0.125> : vector<32xf32>
  %0 = aievec.mul_elem %x, %c : vector<32xf32>, vector<32xf32>, vector<32xf32>
  return %0 : vector<32xf32>
}

// -----

// One that is not takes the nine products.
// CHECK-LABEL: func.func @mul_f32_inexact_const
// CHECK-COUNT-9: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"
// CHECK: return
func.func @mul_f32_inexact_const(%x: vector<32xf32>) -> vector<32xf32> {
  %c = arith.constant dense<0.1> : vector<32xf32>
  %0 = aievec.mul_elem %x, %c : vector<32xf32>, vector<32xf32>, vector<32xf32>
  return %0 : vector<32xf32>
}
