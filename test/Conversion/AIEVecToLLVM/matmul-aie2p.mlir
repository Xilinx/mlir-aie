//===- matmul-aie2p.mlir ---------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

func.func @matmul_aie2p_8x8x8(%A : vector<8x8xbf16>, %B : vector<8x8xbf16>,
                              %C : vector<8x8xf32>) -> vector<8x8xf32> {
  %0 = aievec.matmul_aie2p %A, %B, %C : vector<8x8xbf16>, vector<8x8xbf16>
                                        into vector<8x8xf32>
  return %0 : vector<8x8xf32>
}

// CHECK-LABEL: @matmul_aie2p_8x8x8
// CHECK-SAME: %[[A:.*]]: vector<8x8xbf16>, %[[B:.*]]: vector<8x8xbf16>, %[[C:.*]]: vector<8x8xf32>
// aievec.to_bfp16 of LHS, as loaded: widened a 32-lane half at a time
// CHECK:      %[[FA:.*]] = vector.shape_cast %[[A]] : vector<8x8xbf16> to vector<64xbf16>
// CHECK:      "xllvm.intr.aie2p.v32bf16.to.v32accfloat"
// CHECK:      "xllvm.intr.aie2p.v32bf16.to.v32accfloat"
// CHECK:      vector.shuffle {{.*}} : vector<32xf32>, vector<32xf32>
// CHECK:      "xllvm.intr.aie2p.v64accfloat.to.v64bfp16ebs8"
// aievec.to_bfp16 of RHS, transposed to [n, k] in bf16 first
// CHECK:      %[[FB:.*]] = vector.shape_cast %[[B]] : vector<8x8xbf16> to vector<64xbf16>
// CHECK:      llvm.bitcast %[[FB]] : vector<64xbf16> to vector<32xi32>
// CHECK:      vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] : vector<32xi32>, vector<32xi32>
// CHECK:      vector.shuffle {{.*}} [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] : vector<32xi32>, vector<32xi32>
// CHECK:      llvm.mlir.constant(52 : i32) : i32
// CHECK:      llvm.mlir.constant(53 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.vshuffle"({{.*}}, {{.*}}, {{.*}}) : (vector<16xi32>, vector<16xi32>, i32) -> vector<16xi32>
// CHECK:      "xllvm.intr.aie2p.vshuffle"({{.*}}, {{.*}}, {{.*}}) : (vector<16xi32>, vector<16xi32>, i32) -> vector<16xi32>
// CHECK:      vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] : vector<16xi32>, vector<16xi32>
// CHECK:      llvm.bitcast {{.*}} : vector<32xi32> to vector<64xbf16>
// Widen the transposed RHS by a multiply by 1.0
// CHECK:      %[[ONES:.*]] = llvm.mlir.constant(dense<1.000000e+00> : vector<64xbf16>) : vector<64xbf16>
// CHECK:      %[[MULCONF:.*]] = llvm.mlir.constant(60 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.I1024.I1024.ACC2048.bf.mul.conf"({{.*}}, %[[ONES]], %[[MULCONF]]) : (vector<64xbf16>, vector<64xbf16>, i32) -> vector<64xf32>
// CHECK:      "xllvm.intr.aie2p.v64accfloat.to.v64bfp16ebs8"
// aievec.matmul_aie2p_bfp16: BFP16 multiply with conf=780
// CHECK:      %[[FC:.*]] = vector.shape_cast %[[C]] : vector<8x8xf32> to vector<64xf32>
// CHECK:      llvm.bitcast %[[FC]] : vector<64xf32> to vector<64xi32>
// CHECK:      llvm.mlir.constant(780 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.BFP576.BFP576.ACC2048.mac.conf"
// CHECK:      llvm.bitcast {{.*}} : vector<64xi32> to vector<64xf32>
// CHECK:      vector.shape_cast {{.*}} : vector<64xf32> to vector<8x8xf32>

func.func @matmul_aie2p_8x8x4(%A : vector<8x8xbf16>, %B : vector<8x4xbf16>,
                              %C : vector<8x4xf32>) -> vector<8x4xf32> {
  %0 = aievec.matmul_aie2p %A, %B, %C : vector<8x8xbf16>, vector<8x4xbf16>
                                        into vector<8x4xf32>
  return %0 : vector<8x4xf32>
}

// CHECK-LABEL: @matmul_aie2p_8x8x4
// CHECK-SAME: %[[A:.*]]: vector<8x8xbf16>, %[[B:.*]]: vector<8x4xbf16>, %[[C:.*]]: vector<8x4xf32>
// CHECK-DAG:  %[[FA:.*]] = vector.shape_cast %[[A]] : vector<8x8xbf16> to vector<64xbf16>
// CHECK-DAG:  %[[FB:.*]] = vector.shape_cast %[[B]] : vector<8x4xbf16> to vector<32xbf16>
// CHECK-DAG:  %[[FC:.*]] = vector.shape_cast %[[C]] : vector<8x4xf32> to vector<32xf32>
// The multiply reads LHS as [k, m]: transpose it from its two halves with
// modes 52/53
// CHECK:      llvm.bitcast %[[FA]] : vector<64xbf16> to vector<32xi32>
// CHECK:      llvm.mlir.constant(52 : i32) : i32
// CHECK:      llvm.mlir.constant(53 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.vshuffle"({{.*}}, {{.*}}, {{.*}}) : (vector<16xi32>, vector<16xi32>, i32) -> vector<16xi32>
// CHECK:      "xllvm.intr.aie2p.vshuffle"({{.*}}, {{.*}}, {{.*}}) : (vector<16xi32>, vector<16xi32>, i32) -> vector<16xi32>
// Each LHS column is an extract-broadcast of 128 bits, then mode 29
// CHECK-COUNT-8: "xllvm.intr.aie2p.vextract.broadcast128.I512"({{.*}}, {{.*}}) : (vector<16xi32>, i32) -> vector<16xi32>
// Performs 8 MAC operations with conf=60
// CHECK-COUNT-8: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mac.conf"
// CHECK:      vector.shape_cast {{.*}} : vector<32xf32> to vector<8x4xf32>

func.func @matmul_aie2p_4x8x8(%A : vector<4x8xbf16>, %B : vector<8x8xbf16>,
                              %C : vector<4x8xf32>) -> vector<4x8xf32> {
  %0 = aievec.matmul_aie2p %A, %B, %C : vector<4x8xbf16>, vector<8x8xbf16>
                                        into vector<4x8xf32>
  return %0 : vector<4x8xf32>
}

// CHECK-LABEL: @matmul_aie2p_4x8x8
// CHECK-SAME: %[[A:.*]]: vector<4x8xbf16>, %[[B:.*]]: vector<8x8xbf16>, %[[C:.*]]: vector<4x8xf32>
// aievec.to_bfp16 of the 4-row LHS: v32bf16 to v32accfloat, padded to v64accfloat
// CHECK:      %[[FA:.*]] = vector.shape_cast %[[A]] : vector<4x8xbf16> to vector<32xbf16>
// CHECK:      "xllvm.intr.aie2p.v32bf16.to.v32accfloat"(%[[FA]]) : (vector<32xbf16>) -> vector<32xf32>
// CHECK:      vector.shuffle {{.*}}, {{.*}} {{.*}}-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1{{.*}} : vector<32xf32>, vector<32xf32>
// CHECK:      "xllvm.intr.aie2p.v64accfloat.to.v64bfp16ebs8"
// aievec.to_bfp16 of RHS, transposed to [n, k] in bf16 first
// CHECK:      %[[FB:.*]] = vector.shape_cast %[[B]] : vector<8x8xbf16> to vector<64xbf16>
// CHECK:      llvm.bitcast %[[FB]] : vector<64xbf16> to vector<32xi32>
// CHECK:      vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] : vector<32xi32>, vector<32xi32>
// CHECK:      vector.shuffle {{.*}} [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] : vector<32xi32>, vector<32xi32>
// CHECK:      llvm.mlir.constant(52 : i32) : i32
// CHECK:      llvm.mlir.constant(53 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.vshuffle"({{.*}}, {{.*}}, {{.*}}) : (vector<16xi32>, vector<16xi32>, i32) -> vector<16xi32>
// CHECK:      "xllvm.intr.aie2p.vshuffle"({{.*}}, {{.*}}, {{.*}}) : (vector<16xi32>, vector<16xi32>, i32) -> vector<16xi32>
// CHECK:      vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] : vector<16xi32>, vector<16xi32>
// CHECK:      llvm.bitcast {{.*}} : vector<32xi32> to vector<64xbf16>
// Widen the transposed RHS by a multiply by 1.0
// CHECK:      %[[ONES:.*]] = llvm.mlir.constant(dense<1.000000e+00> : vector<64xbf16>) : vector<64xbf16>
// CHECK:      %[[MULCONF:.*]] = llvm.mlir.constant(60 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.I1024.I1024.ACC2048.bf.mul.conf"({{.*}}, %[[ONES]], %[[MULCONF]]) : (vector<64xbf16>, vector<64xbf16>, i32) -> vector<64xf32>
// CHECK:      "xllvm.intr.aie2p.v64accfloat.to.v64bfp16ebs8"
// aievec.matmul_aie2p_bfp16 into the 4-row ACC: padded, conf=780, first 32 lanes
// CHECK:      %[[FC:.*]] = vector.shape_cast %[[C]] : vector<4x8xf32> to vector<32xf32>
// CHECK:      llvm.bitcast %[[FC]] : vector<32xf32> to vector<32xi32>
// CHECK:      vector.shuffle {{.*}}, {{.*}} {{.*}}-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1{{.*}} : vector<32xi32>, vector<32xi32>
// CHECK:      llvm.mlir.constant(780 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.BFP576.BFP576.ACC2048.mac.conf"
// CHECK:      vector.shuffle {{.*}}, {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] : vector<64xi32>, vector<64xi32>
// CHECK:      llvm.bitcast {{.*}} : vector<32xi32> to vector<32xf32>
// CHECK:      vector.shape_cast {{.*}} : vector<32xf32> to vector<4x8xf32>

func.func @matmul_aie2p_i512_acc2048_int(%A : vector<16xi32>, %B : vector<32xi16>,
                                         %C : vector<32xi64>) -> vector<32xi64> {
  %conf = arith.constant 0 : i32
  %0 = "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"(%A, %B, %C, %conf) :
      (vector<16xi32>, vector<32xi16>, vector<32xi64>, i32) -> vector<32xi64>
  return %0 : vector<32xi64>
}

// CHECK-LABEL: @matmul_aie2p_i512_acc2048_int
// CHECK-SAME: %[[A:.*]]: vector<16xi32>, %[[B:.*]]: vector<32xi16>, %[[C:.*]]: vector<32xi64>
// CHECK:      %[[CONF:.*]] = arith.constant 0 : i32
// CHECK:      %[[RACC:.*]] = "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"(
// CHECK-SAME:         %[[A]], %[[B]], %[[C]], %[[CONF]]) :
// CHECK-SAME:         (vector<16xi32>, vector<32xi16>, vector<32xi64>, i32)
// CHECK-SAME:         -> vector<32xi64>
// CHECK:      return %[[RACC]] : vector<32xi64>

func.func @matmul_aie2p_i1024_acc2048_int(%A : vector<32xi32>, %B : vector<64xi16>,
                                          %C : vector<32xi64>) -> vector<32xi64> {
  %conf = arith.constant 0 : i32
  %0 = "xllvm.intr.aie2p.I1024.I1024.ACC2048.mac.conf"(%A, %B, %C, %conf) :
      (vector<32xi32>, vector<64xi16>, vector<32xi64>, i32) -> vector<32xi64>
  return %0 : vector<32xi64>
}

// CHECK-LABEL: @matmul_aie2p_i1024_acc2048_int
// CHECK-SAME: %[[A:.*]]: vector<32xi32>, %[[B:.*]]: vector<64xi16>, %[[C:.*]]: vector<32xi64>
// CHECK:      %[[CONF:.*]] = arith.constant 0 : i32
// CHECK:      %[[RACC:.*]] = "xllvm.intr.aie2p.I1024.I1024.ACC2048.mac.conf"(
// CHECK-SAME:         %[[A]], %[[B]], %[[C]], %[[CONF]]) :
// CHECK-SAME:         (vector<32xi32>, vector<64xi16>, vector<32xi64>, i32)
// CHECK-SAME:         -> vector<32xi64>
// CHECK:      return %[[RACC]] : vector<32xi64>

func.func @matmul_aie2p_i512_acc2048(%A : vector<4x8xbf16>, %B : vector<8x4xbf16>,
                                     %C : vector<4x4xf32>) -> vector<4x4xf32> {
  %0 = aievec.matmul_aie2p %A, %B, %C : vector<4x8xbf16>, vector<8x4xbf16>
                                        into vector<4x4xf32>
  return %0 : vector<4x4xf32>
}

// CHECK-LABEL: @matmul_aie2p_i512_acc2048
// CHECK-SAME: %[[A:.*]]: vector<4x8xbf16>, %[[B:.*]]: vector<8x4xbf16>, %[[C:.*]]: vector<4x4xf32>
// CHECK-DAG:  %[[FA:.*]] = vector.shape_cast %[[A]] : vector<4x8xbf16> to vector<32xbf16>
// CHECK-DAG:  %[[FB:.*]] = vector.shape_cast %[[B]] : vector<8x4xbf16> to vector<32xbf16>
// CHECK-DAG:  %[[FC:.*]] = vector.shape_cast %[[C]] : vector<4x4xf32> to vector<16xf32>
// Pad LHS from 32 to 64 bfloat16
// CHECK:      vector.shuffle %[[FA]], %[[FA]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
// Pad ACC from 16 to 32 float
// CHECK:      vector.shuffle %[[FC]], %[[FC]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
// Uses shared helper perform8x8x4MatMul: split LHS, shuffle with modes 52/53, prepare 8 rows, prepare 8 columns
// CHECK-COUNT-8: "xllvm.intr.aie2p.vextract.broadcast128.I512"
// CHECK:      "xllvm.intr.aie2p.vshuffle"({{.*}}, {{.*}}, {{.*}}) : (vector<16xi32>, vector<16xi32>, i32) -> vector<16xi32>
// Performs 8 MAC operations
// CHECK-COUNT-8: "xllvm.intr.aie2p.I512.I512.ACC1024.bf.mac.conf"
// Extract first 16 elements from 32-element result
// CHECK:      vector.shuffle {{.*}} : vector<32xf32>, vector<32xf32>
// CHECK:      vector.shape_cast {{.*}} : vector<16xf32> to vector<4x4xf32>


// i8 x i8 matmul MAC configuration word for each signedness combination.
// Operand signedness is carried in the element type (si8/ui8). The AIE2P config
// word places signX at bit 9 and signY at bit 8 over the base (bmode=1 -> 0x8),
// so: uns/uns=8, uns/sgn=264, sgn/uns=520, sgn/sgn=776.

func.func @matmul_aie2p_i8_signed_signed(%A : vector<8x8xsi8>, %B : vector<8x8xsi8>,
                                         %C : vector<8x8xi32>) -> vector<8x8xi32> {
  %0 = aievec.matmul_aie2p %A, %B, %C :
       vector<8x8xsi8>, vector<8x8xsi8> into vector<8x8xi32>
  return %0 : vector<8x8xi32>
}

// CHECK-LABEL: @matmul_aie2p_i8_signed_signed
// CHECK:      %[[CONF:.*]] = llvm.mlir.constant(776 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"({{.*}}, {{.*}}, {{.*}}, %[[CONF]])


func.func @matmul_aie2p_i8_unsigned_signed(%A : vector<8x8xui8>, %B : vector<8x8xsi8>,
                                           %C : vector<8x8xi32>) -> vector<8x8xi32> {
  %0 = aievec.matmul_aie2p %A, %B, %C :
       vector<8x8xui8>, vector<8x8xsi8> into vector<8x8xi32>
  return %0 : vector<8x8xi32>
}

// CHECK-LABEL: @matmul_aie2p_i8_unsigned_signed
// CHECK:      %[[CONF:.*]] = llvm.mlir.constant(264 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"({{.*}}, {{.*}}, {{.*}}, %[[CONF]])


func.func @matmul_aie2p_i8_signed_unsigned(%A : vector<8x8xsi8>, %B : vector<8x8xui8>,
                                           %C : vector<8x8xi32>) -> vector<8x8xi32> {
  %0 = aievec.matmul_aie2p %A, %B, %C :
       vector<8x8xsi8>, vector<8x8xui8> into vector<8x8xi32>
  return %0 : vector<8x8xi32>
}

// CHECK-LABEL: @matmul_aie2p_i8_signed_unsigned
// CHECK:      %[[CONF:.*]] = llvm.mlir.constant(520 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"({{.*}}, {{.*}}, {{.*}}, %[[CONF]])


func.func @matmul_aie2p_i8_unsigned_unsigned(%A : vector<8x8xui8>, %B : vector<8x8xui8>,
                                             %C : vector<8x8xi32>) -> vector<8x8xi32> {
  %0 = aievec.matmul_aie2p %A, %B, %C :
       vector<8x8xui8>, vector<8x8xui8> into vector<8x8xi32>
  return %0 : vector<8x8xi32>
}

// CHECK-LABEL: @matmul_aie2p_i8_unsigned_unsigned
// CHECK:      %[[CONF:.*]] = llvm.mlir.constant(8 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"({{.*}}, {{.*}}, {{.*}}, %[[CONF]])


// Signless element type: integer lowering defaults to signed x signed (776).
func.func @matmul_aie2p_i8_default(%A : vector<8x8xi8>, %B : vector<8x8xi8>,
                                   %C : vector<8x8xi32>) -> vector<8x8xi32> {
  %0 = aievec.matmul_aie2p %A, %B, %C :
       vector<8x8xi8>, vector<8x8xi8> into vector<8x8xi32>
  return %0 : vector<8x8xi32>
}

// CHECK-LABEL: @matmul_aie2p_i8_default
// CHECK:      %[[CONF:.*]] = llvm.mlir.constant(776 : i32) : i32
// CHECK:      "xllvm.intr.aie2p.I512.I512.ACC2048.mac.conf"({{.*}}, {{.*}}, {{.*}}, %[[CONF]])

// An f32 tile is already the accumulator's values: it is converted as is,
// and a 4-row tile is padded to 64 lanes.
// CHECK-LABEL: @to_bfp16_f32
// CHECK-SAME: %[[A:.*]]: vector<8x8xf32>, %[[C:.*]]: vector<4x8xf32>
// CHECK: %[[FA:.*]] = vector.shape_cast %[[A]] : vector<8x8xf32> to vector<64xf32>
// CHECK-NOT: to.v32accfloat
// CHECK: "xllvm.intr.aie2p.v64accfloat.to.v64bfp16ebs8"(%[[FA]])
// CHECK: %[[FC:.*]] = vector.shape_cast %[[C]] : vector<4x8xf32> to vector<32xf32>
// CHECK: %[[PC:.*]] = vector.shuffle %[[FC]], %[[FC]] {{.*}}-1, -1{{.*}} : vector<32xf32>, vector<32xf32>
// CHECK: "xllvm.intr.aie2p.v64accfloat.to.v64bfp16ebs8"(%[[PC]])
func.func @to_bfp16_f32(%a: vector<8x8xf32>, %c: vector<4x8xf32>) -> (vector<64xi8>, vector<64xi8>) {
  %am, %ae = aievec.to_bfp16 %a : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
  %cm, %ce = aievec.to_bfp16 %c : vector<4x8xf32> -> vector<64xi8>, vector<8xi8>
  return %am, %cm : vector<64xi8>, vector<64xi8>
}
