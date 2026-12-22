//===- test-reduce-aie2p.mlir ----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s --check-prefix=CHECK-AIE2P

// CHECK-LABEL:func @reduce_add_i32
// CHECK-SAME: %[[SRC:.*]]: vector<16xi32>
func.func @reduce_add_i32(%arg0: vector<16xi32>) -> i32 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[ADD1:.*]] = aievec.add_elem %[[SRC]], %[[SHIFT32]] : vector<16xi32>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[ADD1]], %[[ADD1]], %[[C16]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[SHIFT16]] : vector<16xi32>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[ADD2]], %[[ADD2]], %[[C8]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[SHIFT8]] : vector<16xi32>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[ADD3]], %[[ADD3]], %[[C4]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[SHIFT4]] : vector<16xi32>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[ADD4]], %[[C0]] : vector<16xi32>, i32, i32
  %0 = vector.reduction <add>, %arg0 : vector<16xi32> into i32
  // CHECK: return %[[EXTELEM]] : i32
  return %0 : i32
}

// CHECK-LABEL:func @reduce_min_i32
// CHECK-SAME: %[[SRC:.*]]: vector<16xi32>
func.func @reduce_min_i32(%arg0: vector<16xi32>) -> i32 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[MIN1:.*]] = aievec.min %[[SRC]], %[[SHIFT32]] : vector<16xi32>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MIN1]], %[[MIN1]], %[[C16]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[MIN2:.*]] = aievec.min %[[MIN1]], %[[SHIFT16]] : vector<16xi32>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MIN2]], %[[MIN2]], %[[C8]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[MIN3:.*]] = aievec.min %[[MIN2]], %[[SHIFT8]] : vector<16xi32>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MIN3]], %[[MIN3]], %[[C4]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[MIN4:.*]] = aievec.min %[[MIN3]], %[[SHIFT4]] : vector<16xi32>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MIN4]], %[[C0]] : vector<16xi32>, i32, i32
  %0 = vector.reduction <minsi>, %arg0 : vector<16xi32> into i32
  // CHECK: return %[[EXTELEM]] : i32
  return %0 : i32
}

// CHECK-LABEL:func @reduce_max_i32
// CHECK-SAME: %[[SRC:.*]]: vector<16xi32>
func.func @reduce_max_i32(%arg0: vector<16xi32>) -> i32 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[MAX1:.*]] = aievec.max %[[SRC]], %[[SHIFT32]] : vector<16xi32>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MAX1]], %[[MAX1]], %[[C16]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[MAX2:.*]] = aievec.max %[[MAX1]], %[[SHIFT16]] : vector<16xi32>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MAX2]], %[[MAX2]], %[[C8]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[MAX3:.*]] = aievec.max %[[MAX2]], %[[SHIFT8]] : vector<16xi32>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MAX3]], %[[MAX3]], %[[C4]] {isAcc = false} : vector<16xi32>, vector<16xi32>, i32, vector<16xi32>
  // CHECK: %[[MAX4:.*]] = aievec.max %[[MAX3]], %[[SHIFT4]] : vector<16xi32>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MAX4]], %[[C0]] : vector<16xi32>, i32, i32
  %0 = vector.reduction <maxsi>, %arg0 : vector<16xi32> into i32
  // CHECK: return %[[EXTELEM]] : i32
  return %0 : i32
}

// CHECK-LABEL:func @reduce_add_i16
// CHECK-SAME: %[[SRC:.*]]: vector<32xi16>
func.func @reduce_add_i16(%arg0: vector<32xi16>) -> i16 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[ADD1:.*]] = aievec.add_elem %[[SRC]], %[[SHIFT32]] : vector<32xi16>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[ADD1]], %[[ADD1]], %[[C16]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[SHIFT16]] : vector<32xi16>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[ADD2]], %[[ADD2]], %[[C8]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[SHIFT8]] : vector<32xi16>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[ADD3]], %[[ADD3]], %[[C4]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[SHIFT4]] : vector<32xi16>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[ADD4]], %[[ADD4]], %[[C2]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[ADD5:.*]] = aievec.add_elem %[[ADD4]], %[[SHIFT5]] : vector<32xi16>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[ADD5]], %[[C0]] : vector<32xi16>, i32, i16
  %0 = vector.reduction <add>, %arg0 : vector<32xi16> into i16
  // CHECK: return %[[EXTELEM]] : i16
  return %0 : i16
}

// CHECK-LABEL:func @reduce_min_i16
// CHECK-SAME: %[[SRC:.*]]: vector<32xi16>
func.func @reduce_min_i16(%arg0: vector<32xi16>) -> i16 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MIN1:.*]] = aievec.min %[[SRC]], %[[SHIFT32]] : vector<32xi16>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MIN1]], %[[MIN1]], %[[C16]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MIN2:.*]] = aievec.min %[[MIN1]], %[[SHIFT16]] : vector<32xi16>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MIN2]], %[[MIN2]], %[[C8]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MIN3:.*]] = aievec.min %[[MIN2]], %[[SHIFT8]] : vector<32xi16>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MIN3]], %[[MIN3]], %[[C4]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MIN4:.*]] = aievec.min %[[MIN3]], %[[SHIFT4]] : vector<32xi16>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MIN4]], %[[MIN4]], %[[C2]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MIN5:.*]] = aievec.min %[[MIN4]], %[[SHIFT5]] : vector<32xi16>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MIN5]], %[[C0]] : vector<32xi16>, i32, i16
  %0 = vector.reduction <minsi>, %arg0 : vector<32xi16> into i16
  // CHECK: return %[[EXTELEM]] : i16
  return %0 : i16
}

// CHECK-LABEL:func @reduce_max_i16
// CHECK-SAME: %[[SRC:.*]]: vector<32xi16>
func.func @reduce_max_i16(%arg0: vector<32xi16>) -> i16 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MAX1:.*]] = aievec.max %[[SRC]], %[[SHIFT32]] : vector<32xi16>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MAX1]], %[[MAX1]], %[[C16]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MAX2:.*]] = aievec.max %[[MAX1]], %[[SHIFT16]] : vector<32xi16>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MAX2]], %[[MAX2]], %[[C8]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MAX3:.*]] = aievec.max %[[MAX2]], %[[SHIFT8]] : vector<32xi16>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MAX3]], %[[MAX3]], %[[C4]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MAX4:.*]] = aievec.max %[[MAX3]], %[[SHIFT4]] : vector<32xi16>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MAX4]], %[[MAX4]], %[[C2]] {isAcc = false} : vector<32xi16>, vector<32xi16>, i32, vector<32xi16>
  // CHECK: %[[MAX5:.*]] = aievec.max %[[MAX4]], %[[SHIFT5]] : vector<32xi16>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MAX5]], %[[C0]] : vector<32xi16>, i32, i16
  %0 = vector.reduction <maxsi>, %arg0 : vector<32xi16> into i16
  // CHECK: return %[[EXTELEM]] : i16
  return %0 : i16
}

// CHECK-LABEL:func @reduce_add_i8
// CHECK-SAME: %[[SRC:.*]]: vector<64xi8>
func.func @reduce_add_i8(%arg0: vector<64xi8>) -> i8 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C1:.*]] = arith.constant 1 : i32
  // CHECK: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[ADD1:.*]] = aievec.add_elem %[[SRC]], %[[SHIFT32]] : vector<64xi8>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[ADD1]], %[[ADD1]], %[[C16]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[SHIFT16]] : vector<64xi8>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[ADD2]], %[[ADD2]], %[[C8]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[SHIFT8]] : vector<64xi8>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[ADD3]], %[[ADD3]], %[[C4]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[SHIFT4]] : vector<64xi8>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[ADD4]], %[[ADD4]], %[[C2]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[ADD5:.*]] = aievec.add_elem %[[ADD4]], %[[SHIFT5]] : vector<64xi8>
  // CHECK: %[[SHIFT6:.*]] = aievec.shift %[[ADD5]], %[[ADD5]], %[[C1]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[ADD6:.*]] = aievec.add_elem %[[ADD5]], %[[SHIFT6]] : vector<64xi8>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[ADD6]], %[[C0]] : vector<64xi8>, i32, i8
  %0 = vector.reduction <add>, %arg0 : vector<64xi8> into i8
  // CHECK: return %[[EXTELEM]] : i8
  return %0 : i8
}

// CHECK-LABEL:func @reduce_min_i8
// CHECK-SAME: %[[SRC:.*]]: vector<64xi8>
func.func @reduce_min_i8(%arg0: vector<64xi8>) -> i8 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C1:.*]] = arith.constant 1 : i32
  // CHECK: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MIN1:.*]] = aievec.min %[[SRC]], %[[SHIFT32]] : vector<64xi8>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MIN1]], %[[MIN1]], %[[C16]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MIN2:.*]] = aievec.min %[[MIN1]], %[[SHIFT16]] : vector<64xi8>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MIN2]], %[[MIN2]], %[[C8]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MIN3:.*]] = aievec.min %[[MIN2]], %[[SHIFT8]] : vector<64xi8>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MIN3]], %[[MIN3]], %[[C4]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MIN4:.*]] = aievec.min %[[MIN3]], %[[SHIFT4]] : vector<64xi8>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MIN4]], %[[MIN4]], %[[C2]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MIN5:.*]] = aievec.min %[[MIN4]], %[[SHIFT5]] : vector<64xi8>
  // CHECK: %[[SHIFT6:.*]] = aievec.shift %[[MIN5]], %[[MIN5]], %[[C1]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MIN6:.*]] = aievec.min %[[MIN5]], %[[SHIFT6]] : vector<64xi8>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MIN6]], %[[C0]] : vector<64xi8>, i32, i8
  %0 = vector.reduction <minsi>, %arg0 : vector<64xi8> into i8
  // CHECK: return %[[EXTELEM]] : i8
  return %0 : i8
}

// CHECK-LABEL:func @reduce_max_i8
// CHECK-SAME: %[[SRC:.*]]: vector<64xi8>
func.func @reduce_max_i8(%arg0: vector<64xi8>) -> i8 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C1:.*]] = arith.constant 1 : i32
  // CHECK: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MAX1:.*]] = aievec.max %[[SRC]], %[[SHIFT32]] : vector<64xi8>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MAX1]], %[[MAX1]], %[[C16]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MAX2:.*]] = aievec.max %[[MAX1]], %[[SHIFT16]] : vector<64xi8>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MAX2]], %[[MAX2]], %[[C8]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MAX3:.*]] = aievec.max %[[MAX2]], %[[SHIFT8]] : vector<64xi8>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MAX3]], %[[MAX3]], %[[C4]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MAX4:.*]] = aievec.max %[[MAX3]], %[[SHIFT4]] : vector<64xi8>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MAX4]], %[[MAX4]], %[[C2]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MAX5:.*]] = aievec.max %[[MAX4]], %[[SHIFT5]] : vector<64xi8>
  // CHECK: %[[SHIFT6:.*]] = aievec.shift %[[MAX5]], %[[MAX5]], %[[C1]] {isAcc = false} : vector<64xi8>, vector<64xi8>, i32, vector<64xi8>
  // CHECK: %[[MAX6:.*]] = aievec.max %[[MAX5]], %[[SHIFT6]] : vector<64xi8>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MAX6]], %[[C0]] : vector<64xi8>, i32, i8
  %0 = vector.reduction <maxsi>, %arg0 : vector<64xi8> into i8
  // CHECK: return %[[EXTELEM]] : i8
  return %0 : i8
}

// CHECK-LABEL:func @reduce_add_f32
// CHECK-SAME: %[[SRC:.*]]: vector<16xf32>
func.func @reduce_add_f32(%arg0: vector<16xf32>) -> f32 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[CASTL1:.*]] = aievec.cast %[[SRC]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[CASTR1:.*]] = aievec.cast %[[SHIFT32]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[ADD1:.*]] = aievec.add_elem %[[CASTL1]], %[[CASTR1]] : vector<16xf32>
  // CHECK: %[[CAST1:.*]] = aievec.cast %[[ADD1]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[CAST1]], %[[CAST1]], %[[C16]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[CASTR2:.*]] = aievec.cast %[[SHIFT16]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[CASTR2]] : vector<16xf32>
  // CHECK: %[[CAST2:.*]] = aievec.cast %[[ADD2]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[CAST2]], %[[CAST2]], %[[C8]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[CASTR3:.*]] = aievec.cast %[[SHIFT8]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[CASTR3]] : vector<16xf32>
  // CHECK: %[[CAST3:.*]] = aievec.cast %[[ADD3]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[CAST3]], %[[CAST3]], %[[C4]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[CASTR4:.*]] = aievec.cast %[[SHIFT4]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[CASTR4]] : vector<16xf32>
  // CHECK: %[[CAST4:.*]] = aievec.cast %[[ADD4]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[CAST4]], %[[C0]] : vector<16xf32>, i32, f32
  %0 = vector.reduction <add>, %arg0 : vector<16xf32> into f32
  // CHECK: return %[[EXTELEM]] : f32
  return %0 : f32
}

// CHECK-LABEL:func @reduce_min_f32
// CHECK-SAME: %[[SRC:.*]]: vector<16xf32>
func.func @reduce_min_f32(%arg0: vector<16xf32>) -> f32 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[MIN1:.*]] = aievec.min %[[SRC]], %[[SHIFT32]] : vector<16xf32>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MIN1]], %[[MIN1]], %[[C16]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[MIN2:.*]] = aievec.min %[[MIN1]], %[[SHIFT16]] : vector<16xf32>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MIN2]], %[[MIN2]], %[[C8]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[MIN3:.*]] = aievec.min %[[MIN2]], %[[SHIFT8]] : vector<16xf32>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MIN3]], %[[MIN3]], %[[C4]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[MIN4:.*]] = aievec.min %[[MIN3]], %[[SHIFT4]] : vector<16xf32>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MIN4]], %[[C0]] : vector<16xf32>, i32, f32 
  %0 = vector.reduction <minimumf>, %arg0 : vector<16xf32> into f32
  // CHECK: return %[[EXTELEM]] : f32
  return %0 : f32
}

// CHECK-LABEL:func @reduce_max_f32
// CHECK-SAME: %[[SRC:.*]]: vector<16xf32>
func.func @reduce_max_f32(%arg0: vector<16xf32>) -> f32 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[MAX1:.*]] = aievec.max %[[SRC]], %[[SHIFT32]] : vector<16xf32>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MAX1]], %[[MAX1]], %[[C16]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[MAX2:.*]] = aievec.max %[[MAX1]], %[[SHIFT16]] : vector<16xf32>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MAX2]], %[[MAX2]], %[[C8]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[MAX3:.*]] = aievec.max %[[MAX2]], %[[SHIFT8]] : vector<16xf32>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MAX3]], %[[MAX3]], %[[C4]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[MAX4:.*]] = aievec.max %[[MAX3]], %[[SHIFT4]] : vector<16xf32>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MAX4]], %[[C0]] : vector<16xf32>, i32, f32
  %0 = vector.reduction <maximumf>, %arg0 : vector<16xf32> into f32
  // CHECK: return %[[EXTELEM]] : f32
  return %0 : f32
}

// CHECK-LABEL:func @reduce_min_bf16
// CHECK-SAME: %[[SRC:.*]]: vector<32xbf16>
func.func @reduce_min_bf16(%arg0: vector<32xbf16>) -> bf16 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN1:.*]] = aievec.min %[[SRC]], %[[SHIFT32]] : vector<32xbf16>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MIN1]], %[[MIN1]], %[[C16]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN2:.*]] = aievec.min %[[MIN1]], %[[SHIFT16]] : vector<32xbf16>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MIN2]], %[[MIN2]], %[[C8]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN3:.*]] = aievec.min %[[MIN2]], %[[SHIFT8]] : vector<32xbf16>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MIN3]], %[[MIN3]], %[[C4]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN4:.*]] = aievec.min %[[MIN3]], %[[SHIFT4]] : vector<32xbf16>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MIN4]], %[[MIN4]], %[[C2]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN5:.*]] = aievec.min %[[MIN4]], %[[SHIFT5]] : vector<32xbf16>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MAX5]], %[[C0]] : vector<32xbf16>, i32, bf16
  %0 = vector.reduction <minimumf>, %arg0 : vector<32xbf16> into bf16
  // CHECK: return %[[EXTELEM]] : bf16
  return %0 : bf16
}

// CHECK-LABEL:func @reduce_max_bf16
// CHECK-SAME: %[[SRC:.*]]: vector<32xbf16>
func.func @reduce_max_bf16(%arg0: vector<32xbf16>) -> bf16 {
  // CHECK: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX1:.*]] = aievec.max %[[SRC]], %[[SHIFT32]] : vector<32xbf16>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MAX1]], %[[MAX1]], %[[C16]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX2:.*]] = aievec.max %[[MAX1]], %[[SHIFT16]] : vector<32xbf16>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MAX2]], %[[MAX2]], %[[C8]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX3:.*]] = aievec.max %[[MAX2]], %[[SHIFT8]] : vector<32xbf16>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MAX3]], %[[MAX3]], %[[C4]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX4:.*]] = aievec.max %[[MAX3]], %[[SHIFT4]] : vector<32xbf16>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MAX4]], %[[MAX4]], %[[C2]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX5:.*]] = aievec.max %[[MAX4]], %[[SHIFT5]] : vector<32xbf16>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MAX5]], %[[C0]] : vector<32xbf16>, i32, bf16
  %0 = vector.reduction <maximumf>, %arg0 : vector<32xbf16> into bf16
  // CHECK: return %[[EXTELEM]] : bf16
  return %0 : bf16
}

// CHECK-LABEL:func @reduce_add_f32_w_acc
// CHECK-SAME: %[[SRC:.*]]: vector<16xf32>
func.func @reduce_add_f32_w_acc(%arg0: vector<16xf32>) -> f32 {
  // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK-DAG: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK-DAG: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK-DAG: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[CASTL1:.*]] = aievec.cast %[[SRC]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[CASTR1:.*]] = aievec.cast %[[SHIFT32]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[ADD1:.*]] = aievec.add_elem %[[CASTL1]], %[[CASTR1]] : vector<16xf32>
  // CHECK: %[[CAST1:.*]] = aievec.cast %[[ADD1]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[CAST1]], %[[CAST1]], %[[C16]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[CASTR2:.*]] = aievec.cast %[[SHIFT16]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[CASTR2]] : vector<16xf32>
  // CHECK: %[[CAST2:.*]] = aievec.cast %[[ADD2]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[CAST2]], %[[CAST2]], %[[C8]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[CASTR3:.*]] = aievec.cast %[[SHIFT8]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[CASTR3]] : vector<16xf32>
  // CHECK: %[[CAST3:.*]] = aievec.cast %[[ADD3]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[CAST3]], %[[CAST3]], %[[C4]] {isAcc = false} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK: %[[CASTR4:.*]] = aievec.cast %[[SHIFT4]] {isResAcc = true} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[CASTR4]] : vector<16xf32>
  // CHECK: %[[CAST4:.*]] = aievec.cast %[[ADD4]] {isResAcc = false} : vector<16xf32>, vector<16xf32>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[CAST4]], %[[C0]] : vector<16xf32>, i32, f32
  // CHECK: %[[ADD5:.*]] = arith.addf %[[EXTELEM]], %[[CST]] : f32
  %cst = arith.constant 0.000000e+00 : f32
  %0 = vector.reduction <add>, %arg0, %cst : vector<16xf32> into f32
  // CHECK: return %[[ADD5]] : f32
  return %0 : f32
}

// CHECK-LABEL:func @reduce_min_bf16_w_acc
// CHECK-SAME: %[[SRC:.*]]: vector<32xbf16>
func.func @reduce_min_bf16_w_acc(%arg0: vector<32xbf16>) -> bf16 {
  // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK-DAG: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK-DAG: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK-DAG: %[[CST:.*]] = arith.constant 0x4E6E0000 : f32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN1:.*]] = aievec.min %[[SRC]], %[[SHIFT32]] : vector<32xbf16>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MIN1]], %[[MIN1]], %[[C16]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN2:.*]] = aievec.min %[[MIN1]], %[[SHIFT16]] : vector<32xbf16>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MIN2]], %[[MIN2]], %[[C8]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN3:.*]] = aievec.min %[[MIN2]], %[[SHIFT8]] : vector<32xbf16>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MIN3]], %[[MIN3]], %[[C4]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN4:.*]] = aievec.min %[[MIN3]], %[[SHIFT4]] : vector<32xbf16>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MIN4]], %[[MIN4]], %[[C2]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MIN5:.*]] = aievec.min %[[MIN4]], %[[SHIFT5]] : vector<32xbf16>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MIN5]], %[[C0]] : vector<32xbf16>, i32, bf16
  // CHECK: %[[EXTF:.*]] = arith.extf %[[EXTELEM]] : bf16 to f32
  // CHECK: %[[CMP:.*]] = arith.cmpf olt, %[[EXTF]], %[[CST]] : f32
  // CHECK: %[[SELECT:.*]] = arith.select %[[CMP]], %[[EXTF]], %[[CST]] : f32
  // CHECK: %[[TRUNCF:.*]] = arith.truncf %[[SELECT]] : f32 to bf16
  %cst = arith.constant 1.0e+09 : bf16
  %0 = vector.reduction <minimumf>, %arg0, %cst : vector<32xbf16> into bf16
  // CHECK: return %[[TRUNCF]] : bf16
  return %0 : bf16
}

// CHECK-LABEL:func @reduce_max_bf16_w_acc
// CHECK-SAME: %[[SRC:.*]]: vector<32xbf16>
func.func @reduce_max_bf16_w_acc(%arg0: vector<32xbf16>) -> bf16 {
  // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK-DAG: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK-DAG: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK-DAG: %[[CST:.*]] = arith.constant 0xCE6E0000 : f32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX1:.*]] = aievec.max %[[SRC]], %[[SHIFT32]] : vector<32xbf16>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MAX1]], %[[MAX1]], %[[C16]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX2:.*]] = aievec.max %[[MAX1]], %[[SHIFT16]] : vector<32xbf16>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MAX2]], %[[MAX2]], %[[C8]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX3:.*]] = aievec.max %[[MAX2]], %[[SHIFT8]] : vector<32xbf16>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MAX3]], %[[MAX3]], %[[C4]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX4:.*]] = aievec.max %[[MAX3]], %[[SHIFT4]] : vector<32xbf16>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MAX4]], %[[MAX4]], %[[C2]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX5:.*]] = aievec.max %[[MAX4]], %[[SHIFT5]] : vector<32xbf16>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MAX5]], %[[C0]] : vector<32xbf16>, i32, bf16
  // CHECK: %[[EXTF:.*]] = arith.extf %[[EXTELEM]] : bf16 to f32
  // CHECK: %[[CMP:.*]] = arith.cmpf ogt, %[[EXTF]], %[[CST]] : f32
  // CHECK: %[[SELECT:.*]] = arith.select %[[CMP]], %[[EXTF]], %[[CST]] : f32
  // CHECK: %[[TRUNCF:.*]] = arith.truncf %[[SELECT]] : f32 to bf16
  %cst = arith.constant -1.0e+09 : bf16
  %0 = vector.reduction <maximumf>, %arg0, %cst : vector<32xbf16> into bf16
  // CHECK: return %[[TRUNCF]] : bf16
  return %0 : bf16
}
// CHECK-LABEL:func @reduce_maxnumf_bf16_w_acc
// CHECK-SAME: %[[SRC:.*]]: vector<32xbf16>
func.func @reduce_maxnumf_bf16_w_acc(%arg0: vector<32xbf16>) -> bf16 {
  // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[C2:.*]] = arith.constant 2 : i32
  // CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK-DAG: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK-DAG: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK-DAG: %[[CST:.*]] = arith.constant 0xCE6E0000 : f32
  // CHECK: %[[SHIFT32:.*]] = aievec.shift %[[SRC]], %[[SRC]], %[[C32]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX1:.*]] = aievec.max %[[SRC]], %[[SHIFT32]] : vector<32xbf16>
  // CHECK: %[[SHIFT16:.*]] = aievec.shift %[[MAX1]], %[[MAX1]], %[[C16]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX2:.*]] = aievec.max %[[MAX1]], %[[SHIFT16]] : vector<32xbf16>
  // CHECK: %[[SHIFT8:.*]] = aievec.shift %[[MAX2]], %[[MAX2]], %[[C8]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX3:.*]] = aievec.max %[[MAX2]], %[[SHIFT8]] : vector<32xbf16>
  // CHECK: %[[SHIFT4:.*]] = aievec.shift %[[MAX3]], %[[MAX3]], %[[C4]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX4:.*]] = aievec.max %[[MAX3]], %[[SHIFT4]] : vector<32xbf16>
  // CHECK: %[[SHIFT5:.*]] = aievec.shift %[[MAX4]], %[[MAX4]], %[[C2]] {isAcc = false} : vector<32xbf16>, vector<32xbf16>, i32, vector<32xbf16>
  // CHECK: %[[MAX5:.*]] = aievec.max %[[MAX4]], %[[SHIFT5]] : vector<32xbf16>
  // CHECK: %[[EXTELEM:.*]] = aievec.ext_elem %[[MAX5]], %[[C0]] : vector<32xbf16>, i32, bf16
  // CHECK: %[[EXTF:.*]] = arith.extf %[[EXTELEM]] : bf16 to f32
  // CHECK: %[[CMP:.*]] = arith.cmpf ogt, %[[EXTF]], %[[CST]] : f32
  // CHECK: %[[SELECT:.*]] = arith.select %[[CMP]], %[[EXTF]], %[[CST]] : f32
  // CHECK: %[[TRUNCF:.*]] = arith.truncf %[[SELECT]] : f32 to bf16
  %cst = arith.constant -1.0e+09 : bf16
  %0 = vector.reduction <maxnumf>, %arg0, %cst : vector<32xbf16> into bf16
  // CHECK: return %[[TRUNCF]] : bf16
  return %0 : bf16
}

// CHECK-AIE2-LABEL:func @reduce_add_bf16
// CHECK-AIE2-SAME: %[[SRC:.*]]: vector<32xbf16>
// CHECK-AIE2P-LABEL:func @reduce_add_bf16
// CHECK-AIE2P-SAME: %[[SRC:.*]]: vector<32xbf16>
func.func @reduce_add_bf16(%arg0: vector<32xbf16>) -> bf16 {
  // CHECK-AIE2-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-AIE2-DAG: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK-AIE2-DAG: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK-AIE2-DAG: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK-AIE2-DAG: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK-AIE2: %[[EXT0:.*]] = aievec.ext %[[SRC]] {index = 0 : i8} : vector<32xbf16>, vector<16xbf16>
  // CHECK-AIE2: %[[EXT1:.*]] = aievec.ext %[[SRC]] {index = 1 : i8} : vector<32xbf16>, vector<16xbf16>
  // CHECK-AIE2: %[[UPS0:.*]] = aievec.ups %[[EXT0]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  // CHECK-AIE2: %[[UPS1:.*]] = aievec.ups %[[EXT1]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  // CHECK-AIE2: %[[ADD_HALVES:.*]] = aievec.add_elem %[[UPS0]], %[[UPS1]] : vector<16xf32>
  // CHECK-AIE2: %[[SHIFT1:.*]] = aievec.shift %[[ADD_HALVES]], %[[ADD_HALVES]], %[[C32]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2: %[[ADD1:.*]] = aievec.add_elem %[[ADD_HALVES]], %[[SHIFT1]] : vector<16xf32>
  // CHECK-AIE2: %[[SHIFT2:.*]] = aievec.shift %[[ADD1]], %[[ADD1]], %[[C16]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[SHIFT2]] : vector<16xf32>
  // CHECK-AIE2: %[[SHIFT3:.*]] = aievec.shift %[[ADD2]], %[[ADD2]], %[[C8]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[SHIFT3]] : vector<16xf32>
  // CHECK-AIE2: %[[SHIFT4:.*]] = aievec.shift %[[ADD3]], %[[ADD3]], %[[C4]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[SHIFT4]] : vector<16xf32>
  // CHECK-AIE2: %[[SRS:.*]] = aievec.srs %[[ADD4]], %[[C0]] : vector<16xf32>, i32, vector<16xbf16>
  // CHECK-AIE2: %[[CONCAT:.*]] = aievec.concat %[[SRS]], %[[SRS]] : vector<16xbf16>, vector<32xbf16>
  // CHECK-AIE2: %[[EXTELEM:.*]] = aievec.ext_elem %[[CONCAT]], %[[C0]] : vector<32xbf16>, i32, bf16

  // CHECK-AIE2P-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-AIE2P-DAG: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK-AIE2P-DAG: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK-AIE2P-DAG: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK-AIE2P-DAG: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK-AIE2P: %[[EXT0:.*]] = aievec.ext %[[SRC]] {index = 0 : i8} : vector<32xbf16>, vector<16xbf16>
  // CHECK-AIE2P: %[[EXT1:.*]] = aievec.ext %[[SRC]] {index = 1 : i8} : vector<32xbf16>, vector<16xbf16>
  // CHECK-AIE2P: %[[UPS0:.*]] = aievec.ups %[[EXT0]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  // CHECK-AIE2P: %[[UPS1:.*]] = aievec.ups %[[EXT1]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  // CHECK-AIE2P: %[[ADD_HALVES:.*]] = aievec.add_elem %[[UPS0]], %[[UPS1]] : vector<16xf32>
  // CHECK-AIE2P: %[[SHIFT1:.*]] = aievec.shift %[[ADD_HALVES]], %[[ADD_HALVES]], %[[C32]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2P: %[[ADD1:.*]] = aievec.add_elem %[[ADD_HALVES]], %[[SHIFT1]] : vector<16xf32>
  // CHECK-AIE2P: %[[SHIFT2:.*]] = aievec.shift %[[ADD1]], %[[ADD1]], %[[C16]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2P: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[SHIFT2]] : vector<16xf32>
  // CHECK-AIE2P: %[[SHIFT3:.*]] = aievec.shift %[[ADD2]], %[[ADD2]], %[[C8]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2P: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[SHIFT3]] : vector<16xf32>
  // CHECK-AIE2P: %[[SHIFT4:.*]] = aievec.shift %[[ADD3]], %[[ADD3]], %[[C4]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2P: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[SHIFT4]] : vector<16xf32>
  // CHECK-AIE2P: %[[EXTELEM_F32:.*]] = aievec.ext_elem %[[ADD4]], %[[C0]] : vector<16xf32>, i32, f32
  // CHECK-AIE2P: %[[EXTELEM:.*]] = arith.truncf %[[EXTELEM_F32]] : f32 to bf16

  %0 = vector.reduction <add>, %arg0 : vector<32xbf16> into bf16
  // CHECK-AIE2: return %[[EXTELEM]] : bf16
  // CHECK-AIE2P: return %[[EXTELEM]] : bf16
  return %0 : bf16
}

// CHECK-AIE2-LABEL:func @reduce_add_bf16_w_acc
// CHECK-AIE2-SAME: %[[SRC:.*]]: vector<32xbf16>
// CHECK-AIE2P-LABEL:func @reduce_add_bf16_w_acc
// CHECK-AIE2P-SAME: %[[SRC:.*]]: vector<32xbf16>
func.func @reduce_add_bf16_w_acc(%arg0: vector<32xbf16>) -> bf16 {
  // CHECK-AIE2-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-AIE2-DAG: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK-AIE2-DAG: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK-AIE2-DAG: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK-AIE2-DAG: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK-AIE2-DAG: %[[CST:.*]] = arith.constant 1.000000e+00 : bf16
  // CHECK-AIE2: %[[EXT0:.*]] = aievec.ext %[[SRC]] {index = 0 : i8} : vector<32xbf16>, vector<16xbf16>
  // CHECK-AIE2: %[[EXT1:.*]] = aievec.ext %[[SRC]] {index = 1 : i8} : vector<32xbf16>, vector<16xbf16>
  // CHECK-AIE2: %[[UPS0:.*]] = aievec.ups %[[EXT0]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  // CHECK-AIE2: %[[UPS1:.*]] = aievec.ups %[[EXT1]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  // CHECK-AIE2: %[[ADD_HALVES:.*]] = aievec.add_elem %[[UPS0]], %[[UPS1]] : vector<16xf32>
  // CHECK-AIE2: %[[SHIFT1:.*]] = aievec.shift %[[ADD_HALVES]], %[[ADD_HALVES]], %[[C32]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2: %[[ADD1:.*]] = aievec.add_elem %[[ADD_HALVES]], %[[SHIFT1]] : vector<16xf32>
  // CHECK-AIE2: %[[SHIFT2:.*]] = aievec.shift %[[ADD1]], %[[ADD1]], %[[C16]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[SHIFT2]] : vector<16xf32>
  // CHECK-AIE2: %[[SHIFT3:.*]] = aievec.shift %[[ADD2]], %[[ADD2]], %[[C8]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[SHIFT3]] : vector<16xf32>
  // CHECK-AIE2: %[[SHIFT4:.*]] = aievec.shift %[[ADD3]], %[[ADD3]], %[[C4]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[SHIFT4]] : vector<16xf32>
  // CHECK-AIE2: %[[SRS:.*]] = aievec.srs %[[ADD4]], %[[C0]] : vector<16xf32>, i32, vector<16xbf16>
  // CHECK-AIE2: %[[CONCAT:.*]] = aievec.concat %[[SRS]], %[[SRS]] : vector<16xbf16>, vector<32xbf16>
  // CHECK-AIE2: %[[EXTELEM:.*]] = aievec.ext_elem %[[CONCAT]], %[[C0]] : vector<32xbf16>, i32, bf16
  // CHECK-AIE2: %[[ADDF:.*]] = arith.addf %[[EXTELEM]], %[[CST]] : bf16

  // CHECK-AIE2P-DAG: %[[C0:.*]] = arith.constant 0 : i32
  // CHECK-AIE2P-DAG: %[[C4:.*]] = arith.constant 4 : i32
  // CHECK-AIE2P-DAG: %[[C8:.*]] = arith.constant 8 : i32
  // CHECK-AIE2P-DAG: %[[C16:.*]] = arith.constant 16 : i32
  // CHECK-AIE2P-DAG: %[[C32:.*]] = arith.constant 32 : i32
  // CHECK-AIE2P-DAG: %[[CST:.*]] = arith.constant 1.000000e+00 : bf16
  // CHECK-AIE2P: %[[EXT0:.*]] = aievec.ext %[[SRC]] {index = 0 : i8} : vector<32xbf16>, vector<16xbf16>
  // CHECK-AIE2P: %[[EXT1:.*]] = aievec.ext %[[SRC]] {index = 1 : i8} : vector<32xbf16>, vector<16xbf16>
  // CHECK-AIE2P: %[[UPS0:.*]] = aievec.ups %[[EXT0]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  // CHECK-AIE2P: %[[UPS1:.*]] = aievec.ups %[[EXT1]] {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
  // CHECK-AIE2P: %[[ADD_HALVES:.*]] = aievec.add_elem %[[UPS0]], %[[UPS1]] : vector<16xf32>
  // CHECK-AIE2P: %[[SHIFT1:.*]] = aievec.shift %[[ADD_HALVES]], %[[ADD_HALVES]], %[[C32]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2P: %[[ADD1:.*]] = aievec.add_elem %[[ADD_HALVES]], %[[SHIFT1]] : vector<16xf32>
  // CHECK-AIE2P: %[[SHIFT2:.*]] = aievec.shift %[[ADD1]], %[[ADD1]], %[[C16]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2P: %[[ADD2:.*]] = aievec.add_elem %[[ADD1]], %[[SHIFT2]] : vector<16xf32>
  // CHECK-AIE2P: %[[SHIFT3:.*]] = aievec.shift %[[ADD2]], %[[ADD2]], %[[C8]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2P: %[[ADD3:.*]] = aievec.add_elem %[[ADD2]], %[[SHIFT3]] : vector<16xf32>
  // CHECK-AIE2P: %[[SHIFT4:.*]] = aievec.shift %[[ADD3]], %[[ADD3]], %[[C4]] {isAcc = true} : vector<16xf32>, vector<16xf32>, i32, vector<16xf32>
  // CHECK-AIE2P: %[[ADD4:.*]] = aievec.add_elem %[[ADD3]], %[[SHIFT4]] : vector<16xf32>
  // CHECK-AIE2P: %[[EXTELEM_F32:.*]] = aievec.ext_elem %[[ADD4]], %[[C0]] : vector<16xf32>, i32, f32
  // CHECK-AIE2P: %[[EXTELEM:.*]] = arith.truncf %[[EXTELEM_F32]] : f32 to bf16
  // CHECK-AIE2P: %[[ADDF:.*]] = arith.addf %[[EXTELEM]], %[[CST]] : bf16

  %cst = arith.constant 1.0e+00 : bf16
  %0 = vector.reduction <add>, %arg0, %cst : vector<32xbf16> into bf16
  // CHECK-AIE2: return %[[ADDF]] : bf16
  // CHECK-AIE2P: return %[[ADDF]] : bf16
  return %0 : bf16
}

// An integer min/max reduction with an accumulator combines the accumulator
// with the integer op of its kind (arith.maxsi etc.), not with arith.cmpf. The
// pass lowers a signed i32 one further, to aievec.max/min.

// CHECK-AIE2P-LABEL: func @reduce_maxsi_i32_w_acc
// CHECK-AIE2P-SAME: %[[SRC:.*]]: vector<16xi32>, %[[ACC:.*]]: i32
// CHECK-AIE2P: %[[EXT:.*]] = aievec.ext_elem
// CHECK-AIE2P-NOT: arith.cmpf
// CHECK-AIE2P: %[[B0:.*]] = aievec.broadcast_scalar %[[EXT]] : i32, vector<16xi32>
// CHECK-AIE2P: %[[B1:.*]] = aievec.broadcast_scalar %[[ACC]] : i32, vector<16xi32>
// CHECK-AIE2P: %[[M:.*]] = aievec.max %[[B0]], %[[B1]] : vector<16xi32>
// CHECK-AIE2P: %[[R:.*]] = aievec.ext_elem %[[M]]
// CHECK-AIE2P: return %[[R]] : i32
func.func @reduce_maxsi_i32_w_acc(%arg0: vector<16xi32>, %acc: i32) -> i32 {
  %0 = vector.reduction <maxsi>, %arg0, %acc : vector<16xi32> into i32
  return %0 : i32
}

// CHECK-AIE2P-LABEL: func @reduce_minsi_i32_w_acc
// CHECK-AIE2P-SAME: %[[SRC:.*]]: vector<16xi32>, %[[ACC:.*]]: i32
// CHECK-AIE2P: %[[EXT:.*]] = aievec.ext_elem
// CHECK-AIE2P-NOT: arith.cmpf
// CHECK-AIE2P: %[[B0:.*]] = aievec.broadcast_scalar %[[EXT]] : i32, vector<16xi32>
// CHECK-AIE2P: %[[B1:.*]] = aievec.broadcast_scalar %[[ACC]] : i32, vector<16xi32>
// CHECK-AIE2P: %[[M:.*]] = aievec.min %[[B0]], %[[B1]] : vector<16xi32>
// CHECK-AIE2P: %[[R:.*]] = aievec.ext_elem %[[M]]
// CHECK-AIE2P: return %[[R]] : i32
func.func @reduce_minsi_i32_w_acc(%arg0: vector<16xi32>, %acc: i32) -> i32 {
  %0 = vector.reduction <minsi>, %arg0, %acc : vector<16xi32> into i32
  return %0 : i32
}

// Unsigned min/max: the native integer min/max is signed, so the tree runs on
// the operands with their sign bits flipped and flips the result back.
// CHECK-AIE2P-LABEL: func @reduce_maxui_i16_w_acc
// CHECK-AIE2P-SAME: %[[SRC:.*]]: vector<32xi16>, %[[ACC:.*]]: i16
// CHECK-AIE2P-DAG: %[[S:.*]] = arith.constant -32768 : i16
// CHECK-AIE2P-DAG: %[[VS:.*]] = arith.constant dense<-32768> : vector<32xi16>
// CHECK-AIE2P: %[[X:.*]] = arith.xori %[[SRC]], %[[VS]] : vector<32xi16>
// CHECK-AIE2P: aievec.max %[[X]]
// CHECK-AIE2P: %[[EXT:.*]] = aievec.ext_elem
// CHECK-AIE2P: %[[U:.*]] = arith.xori %[[EXT]], %[[S]] : i16
// CHECK-AIE2P: %[[R:.*]] = arith.maxui %[[U]], %[[ACC]] : i16
// CHECK-AIE2P: return %[[R]] : i16
func.func @reduce_maxui_i16_w_acc(%arg0: vector<32xi16>, %acc: i16) -> i16 {
  %0 = vector.reduction <maxui>, %arg0, %acc : vector<32xi16> into i16
  return %0 : i16
}

// CHECK-AIE2P-LABEL: func @reduce_minui_i8_w_acc
// CHECK-AIE2P-SAME: %[[SRC:.*]]: vector<64xi8>, %[[ACC:.*]]: i8
// CHECK-AIE2P-DAG: %[[S:.*]] = arith.constant -128 : i8
// CHECK-AIE2P-DAG: %[[VS:.*]] = arith.constant dense<-128> : vector<64xi8>
// CHECK-AIE2P: %[[X:.*]] = arith.xori %[[SRC]], %[[VS]] : vector<64xi8>
// CHECK-AIE2P: aievec.min %[[X]]
// CHECK-AIE2P: %[[EXT:.*]] = aievec.ext_elem
// CHECK-AIE2P: %[[U:.*]] = arith.xori %[[EXT]], %[[S]] : i8
// CHECK-AIE2P: %[[R:.*]] = arith.minui %[[U]], %[[ACC]] : i8
// CHECK-AIE2P: return %[[R]] : i8
func.func @reduce_minui_i8_w_acc(%arg0: vector<64xi8>, %acc: i8) -> i8 {
  %0 = vector.reduction <minui>, %arg0, %acc : vector<64xi8> into i8
  return %0 : i8
}

// CHECK-AIE2P-LABEL: func @reduce_maxui_i32
// CHECK-AIE2P-SAME: %[[SRC:.*]]: vector<16xi32>
// CHECK-AIE2P-DAG: %[[S:.*]] = arith.constant -2147483648 : i32
// CHECK-AIE2P-DAG: %[[VS:.*]] = arith.constant dense<-2147483648> : vector<16xi32>
// CHECK-AIE2P: %[[X:.*]] = arith.xori %[[SRC]], %[[VS]] : vector<16xi32>
// CHECK-AIE2P: aievec.max %[[X]]
// CHECK-AIE2P: %[[EXT:.*]] = aievec.ext_elem
// CHECK-AIE2P: %[[R:.*]] = arith.xori %[[EXT]], %[[S]] : i32
// CHECK-AIE2P: return %[[R]] : i32
func.func @reduce_maxui_i32(%arg0: vector<16xi32>) -> i32 {
  %0 = vector.reduction <maxui>, %arg0 : vector<16xi32> into i32
  return %0 : i32
}

// f32 keeps cmpf and select.
// CHECK-AIE2P-LABEL: func @reduce_max_f32_w_acc
// CHECK-AIE2P-SAME: %[[SRC:.*]]: vector<16xf32>, %[[ACC:.*]]: f32
// CHECK-AIE2P: %[[EXT:.*]] = aievec.ext_elem
// CHECK-AIE2P: %[[CMP:.*]] = arith.cmpf ogt, %[[EXT]], %[[ACC]] : f32
// CHECK-AIE2P: %[[R:.*]] = arith.select %[[CMP]], %[[EXT]], %[[ACC]] : f32
// CHECK-AIE2P: return %[[R]] : f32
func.func @reduce_max_f32_w_acc(%arg0: vector<16xf32>, %acc: f32) -> f32 {
  %0 = vector.reduction <maximumf>, %arg0, %acc : vector<16xf32> into f32
  return %0 : f32
}
