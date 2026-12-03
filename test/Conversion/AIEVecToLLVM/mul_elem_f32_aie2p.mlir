//===- mul_elem_f32_aie2p.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An f32 mul_elem on AIE2P is emulated on the bf16 multiplier, as Peano's
// mul_elem_{16,32}_accuracy_{safe,fast,low}: each operand is split into bf16
// parts (to_bf16, then msc against 1.0 for the remainder) and the partial
// products are summed in f32.

// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s --check-prefix=SAFE
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie2p aie2-fp32-emulation-strategy=accuracy-fast" | FileCheck %s --check-prefix=FAST
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie2p aie2-fp32-emulation-strategy=accuracy-low" | FileCheck %s --check-prefix=LOW

func.func @f32_mul_elem_32(%a : vector<32xf32>, %b : vector<32xf32>) -> vector<32xf32> {
  %0 = aievec.mul_elem %a, %b : vector<32xf32>, vector<32xf32>, vector<32xf32>
  return %0 : vector<32xf32>
}

// SAFE-LABEL: @f32_mul_elem_32
// SAFE-SAME: (%[[A:.*]]: vector<32xf32>, %[[B:.*]]: vector<32xf32>)
// SAFE-DAG: %[[CONF:.*]] = llvm.mlir.constant(60 : i32) : i32
// SAFE-DAG: %[[ONE:.*]] = llvm.mlir.constant(dense<1.000000e+00> : vector<32xbf16>)
// SAFE: %[[A0:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[A]])
// SAFE: %[[AR0:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[A0]], %[[ONE]], %[[A]], %[[CONF]])
// SAFE: %[[A1:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[AR0]])
// SAFE: %[[AR1:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[A1]], %[[ONE]], %[[AR0]], %[[CONF]])
// SAFE: %[[A2:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[AR1]])
// SAFE: %[[B0:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[B]])
// SAFE: %[[BR0:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[B0]], %[[ONE]], %[[B]], %[[CONF]])
// SAFE: %[[B1:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[BR0]])
// SAFE: %[[BR1:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[B1]], %[[ONE]], %[[BR0]], %[[CONF]])
// SAFE: %[[B2:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[BR1]])
// All nine products, smallest first, each added on the 2048-bit accumulator.
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A2]], %[[B2]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A2]], %[[B1]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A1]], %[[B2]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A0]], %[[B2]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A1]], %[[B1]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[B0]], %[[A2]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A1]], %[[B0]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A0]], %[[B1]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A0]], %[[B0]], %[[CONF]])
// SAFE: "xllvm.intr.aie2p.ACC2048.accfloat.add.conf"
// SAFE-NOT: xllvm.intr
// SAFE: return

// FAST-LABEL: @f32_mul_elem_32
// FAST-COUNT-4: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"
// The three smallest products are dropped; the rest chain through mac.
// FAST: %[[P:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"
// FAST-COUNT-5: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mac.conf"
// FAST-NOT: xllvm.intr
// FAST: return

// LOW-LABEL: @f32_mul_elem_32
// LOW-SAME: (%[[A:.*]]: vector<32xf32>, %[[B:.*]]: vector<32xf32>)
// LOW: %[[A0:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[A]])
// LOW: %[[AR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[A0]], %{{.*}}, %[[A]], %{{.*}})
// LOW: %[[A1:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[AR]])
// LOW: %[[B0:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[B]])
// LOW: %[[BR:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.msc.conf"(%[[B0]], %{{.*}}, %[[B]], %{{.*}})
// LOW: %[[B1:.*]] = "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[BR]])
// LOW: %[[P:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"(%[[A1]], %[[B0]], %{{.*}})
// LOW: %[[Q:.*]] = "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mac.conf"(%[[A0]], %[[B1]], %[[P]], %{{.*}})
// LOW: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mac.conf"(%[[A0]], %[[B0]], %[[Q]], %{{.*}})
// LOW-NOT: xllvm.intr
// LOW: return

// -----

func.func @f32_mul_elem_16(%a : vector<16xf32>, %b : vector<16xf32>) -> vector<16xf32> {
  %0 = aievec.mul_elem %a, %b : vector<16xf32>, vector<16xf32>, vector<16xf32>
  return %0 : vector<16xf32>
}

// At 16 lanes each bf16 part fills the low half of the multiplier operand and
// the high half is zero.
// SAFE-LABEL: @f32_mul_elem_16
// SAFE-SAME: (%[[A:.*]]: vector<16xf32>, %{{.*}}: vector<16xf32>)
// SAFE: %[[A0:.*]] = "xllvm.intr.aie2p.v16accfloat.to.v16bf16"(%[[A]])
// SAFE: %[[I:.*]] = llvm.bitcast %[[A0]] : vector<16xbf16> to vector<8xi32>
// SAFE: %[[W:.*]] = vector.shuffle %[[I]], %[[I]] [0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1]
// SAFE: %[[Z:.*]] = llvm.mlir.constant(dense<0> : vector<16xi32>)
// SAFE: %[[P:.*]] = vector.shuffle %[[W]], %[[Z]] [0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30, 31]
// SAFE: %[[A0W:.*]] = llvm.bitcast %[[P]] : vector<16xi32> to vector<32xbf16>
// SAFE: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"(%[[A0W]], %{{.*}}, %[[A]], %{{.*}})
// SAFE-COUNT-3: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"
// SAFE-COUNT-9: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"
// SAFE-NOT: xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf
// SAFE: return

// FAST-LABEL: @f32_mul_elem_16
// FAST-COUNT-4: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"
// FAST: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"
// FAST-COUNT-5: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mac.conf"
// FAST-NOT: xllvm.intr
// FAST: return

// LOW-LABEL: @f32_mul_elem_16
// LOW-COUNT-2: "xllvm.intr.aie2p.I512.I512.ACC512.bf.msc.conf"
// LOW: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mul.conf"
// LOW-COUNT-2: "xllvm.intr.aie2p.I512.I512.ACC512.bf.mac.conf"
// LOW-NOT: xllvm.intr
// LOW: return

// -----

// A 2-D operand is flattened for the multiply and the result reshaped back.
// SAFE-LABEL: @f32_mul_elem_2x16
// SAFE-SAME: (%[[A:.*]]: vector<2x16xf32>, %[[B:.*]]: vector<2x16xf32>)
// SAFE: %[[AF:.*]] = vector.shape_cast %[[A]] : vector<2x16xf32> to vector<32xf32>
// SAFE: %[[AC:.*]] = llvm.bitcast %[[AF]] : vector<32xf32> to vector<32xf32>
// SAFE: vector.shape_cast %[[B]] : vector<2x16xf32> to vector<32xf32>
// SAFE: "xllvm.intr.aie2p.v32accfloat.to.v32bf16"(%[[AC]])
// SAFE-COUNT-9: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mul.conf"
// SAFE: %[[R:.*]] = vector.shape_cast %{{.*}} : vector<32xf32> to vector<2x16xf32>
// SAFE: return %[[R]]
func.func @f32_mul_elem_2x16(%a : vector<2x16xf32>, %b : vector<2x16xf32>) -> vector<2x16xf32> {
  %0 = aievec.mul_elem %a, %b : vector<2x16xf32>, vector<2x16xf32>, vector<2x16xf32>
  return %0 : vector<2x16xf32>
}
