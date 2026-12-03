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
// smallest first: c f, c e, b f, a f, b e, d c, b d, a e, a d.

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
// CHECK: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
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
