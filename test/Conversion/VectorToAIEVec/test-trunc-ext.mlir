//===- test-trunc-ext.mlir -----------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec | FileCheck %s
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s --check-prefix=AIE2P

// CHECK-LABEL: func.func @test_exti(
// CHECK-SAME: %[[V1:[a-zA-Z0-9]+]]: vector<32xi8>
// CHECK-SAME: %[[V2:[a-zA-Z0-9]+]]: vector<32xi8>
// CHECK-SAME: %[[V3:[a-zA-Z0-9]+]]: vector<32xi16>
// AIE2P-LABEL: func.func @test_exti(
// AIE2P-SAME: %[[V1:[a-zA-Z0-9]+]]: vector<32xi8>
// AIE2P-SAME: %[[V2:[a-zA-Z0-9]+]]: vector<32xi8>
// AIE2P-SAME: %[[V3:[a-zA-Z0-9]+]]: vector<32xi16>
func.func @test_exti(%vi8_4_i16 : vector<32xi8>, %vi8_4_i32 : vector<32xi8>,
                     %vi16_4_i32 : vector<32xi16>) ->
                        (vector<32xi16>, vector<32xi32>, vector<32xi32>) {
    // CHECK: %[[C0:.*]] = arith.constant 0 : i32
    // AIE2P: %[[C0:.*]] = arith.constant 0 : i32
    %0 = arith.extsi %vi8_4_i16 : vector<32xi8> to vector<32xi16>
    // CHECK: %[[V1A:.*]] = aievec.ups %[[V1]] {shift = 0 : i8} :
    // CHECK-SAME:                           vector<32xi8>, vector<32xi32>
    // CHECK: %[[V1E:.*]] = aievec.srs %[[V1A]], %[[C0]] :
    // CHECK-SAME:                           vector<32xi32>, i32, vector<32xi16>
    // AIE2P: %[[V1A:.*]] = aievec.ups %[[V1]] {shift = 0 : i8} :
    // AIE2P-SAME:                           vector<32xi8>, vector<32xi32>
    // AIE2P: %[[V1E:.*]] = aievec.srs %[[V1A]], %[[C0]] :
    // AIE2P-SAME:                           vector<32xi32>, i32, vector<32xi16>
    %1 = arith.extsi %vi8_4_i32 : vector<32xi8> to vector<32xi32>
    // CHECK: %[[V2A:.*]] = aievec.ups %[[V2]] {shift = 0 : i8} :
    // CHECK-SAME:                           vector<32xi8>, vector<32xi32>
    // CHECK: %[[V2E:.*]] = aievec.cast %[[V2A]] {isResAcc = false} :
    // CHECK-SAME:                           vector<32xi32>, vector<32xi32>
    // AIE2P: %[[V2A:.*]] = aievec.ups %[[V2]] {shift = 0 : i8} :
    // AIE2P-SAME:                           vector<32xi8>, vector<32xi32>
    // AIE2P: %[[V2E:.*]] = aievec.cast %[[V2A]] {isResAcc = false} :
    // AIE2P-SAME:                           vector<32xi32>, vector<32xi32>
    %2 = arith.extsi %vi16_4_i32 : vector<32xi16> to vector<32xi32>
    // CHECK: %[[V3A:.*]] = aievec.ups %[[V3]] {shift = 0 : i8} :
    // CHECK-SAME:                           vector<32xi16>, vector<32xi32>
    // CHECK: %[[V3E:.*]] = aievec.cast %[[V3A]] {isResAcc = false} :
    // CHECK-SAME:                           vector<32xi32>, vector<32xi32>
    // AIE2P: %[[V3A:.*]] = aievec.ups %[[V3]] {shift = 0 : i8} :
    // AIE2P-SAME:                           vector<32xi16>, vector<32xi32>
    // AIE2P: %[[V3E:.*]] = aievec.cast %[[V3A]] {isResAcc = false} :
    // AIE2P-SAME:                           vector<32xi32>, vector<32xi32>
    return %0, %1, %2 : vector<32xi16>, vector<32xi32>, vector<32xi32>
    // CHECK: return %[[V1E]], %[[V2E]], %[[V3E]]
    // AIE2P: return %[[V1E]], %[[V2E]], %[[V3E]]
}

// CHECK-LABEL: func.func @test_extf(
// CHECK-SAME: %[[V:[a-zA-Z0-9]+]]: vector<16xbf16>
// AIE2P-LABEL: func.func @test_extf(
// AIE2P-SAME: %[[V:[a-zA-Z0-9]+]]: vector<16xbf16>
func.func @test_extf(%vbf16_4_f32 : vector<16xbf16>) -> vector<16xf32> {
    %0 = arith.extf %vbf16_4_f32 : vector<16xbf16> to vector<16xf32>
    // CHECK: %[[VA:.*]] = aievec.ups %[[V]] {shift = 0 : i8} :
    // CHECK-SAME:                           vector<16xbf16>, vector<16xf32>
    // CHECK: %[[VE:.*]] = aievec.cast %[[VA]] {isResAcc = false} :
    // CHECK-SAME:                           vector<16xf32>, vector<16xf32>
    // AIE2P: %[[VA:.*]] = aievec.ups %[[V]] {shift = 0 : i8} :
    // AIE2P-SAME:                           vector<16xbf16>, vector<16xf32>
    // AIE2P: %[[VE:.*]] = aievec.cast %[[VA]] {isResAcc = false} :
    // AIE2P-SAME:                           vector<16xf32>, vector<16xf32>
    return %0 : vector<16xf32>
    // CHECK: return %[[VE]]
    // AIE2P: return %[[VE]]
}

// CHECK-LABEL: func.func @test_trunci(
// CHECK-SAME: %[[V1:[a-zA-Z0-9]+]]: vector<32xi32>
// CHECK-SAME: %[[V2:[a-zA-Z0-9]+]]: vector<32xi32>
// CHECK-SAME: %[[V3:[a-zA-Z0-9]+]]: vector<32xi16>
// AIE2P-LABEL: func.func @test_trunci(
// AIE2P-SAME: %[[V1:[a-zA-Z0-9]+]]: vector<32xi32>
// AIE2P-SAME: %[[V2:[a-zA-Z0-9]+]]: vector<32xi32>
// AIE2P-SAME: %[[V3:[a-zA-Z0-9]+]]: vector<32xi16>
func.func @test_trunci(%vi32_4_i8 : vector<32xi32>, %vi32_4_i16 : vector<32xi32>,
                       %vi16_4_i8 : vector<32xi16>) ->
                        (vector<32xi8>, vector<32xi16>, vector<32xi8>) {
    %0 = arith.trunci %vi32_4_i8 : vector<32xi32> to vector<32xi8>
    // CHECK: aievec.shuffle %{{.*}}, %{{.*}} [t16_32x2_lo] : vector<32xi16>
    // CHECK: %[[S1:.*]] = aievec.shuffle %{{.*}}, %{{.*}} [t8_64x2_lo] : vector<64xi8>
    // CHECK: %[[V1T:.*]] = aievec.ext %[[S1]] {index = 0 : i8} : vector<64xi8>, vector<32xi8>
    // AIE2P: aievec.shuffle %{{.*}}, %{{.*}} [t16_32x2_lo] : vector<32xi16>
    // AIE2P: %[[S1:.*]] = aievec.shuffle %{{.*}}, %{{.*}} [t8_64x2_lo] : vector<64xi8>
    // AIE2P: %[[V1T:.*]] = aievec.ext %[[S1]] {index = 0 : i8} : vector<64xi8>, vector<32xi8>
    %1 = arith.trunci %vi32_4_i16 : vector<32xi32> to vector<32xi16>
    // CHECK: %[[V2T:.*]] = aievec.shuffle %{{.*}}, %{{.*}} [t16_32x2_lo] : vector<32xi16>
    // AIE2P: %[[V2T:.*]] = aievec.shuffle %{{.*}}, %{{.*}} [t16_32x2_lo] : vector<32xi16>
    %2 = arith.trunci %vi16_4_i8 : vector<32xi16> to vector<32xi8>
    // CHECK: %[[B3:.*]] = vector.bitcast %[[V3]] : vector<32xi16> to vector<64xi8>
    // CHECK: %[[S3:.*]] = aievec.shuffle %[[B3]], %[[B3]] [t8_64x2_lo] : vector<64xi8>
    // CHECK: %[[V3T:.*]] = aievec.ext %[[S3]] {index = 0 : i8} : vector<64xi8>, vector<32xi8>
    // AIE2P: %[[B3:.*]] = vector.bitcast %[[V3]] : vector<32xi16> to vector<64xi8>
    // AIE2P: %[[S3:.*]] = aievec.shuffle %[[B3]], %[[B3]] [t8_64x2_lo] : vector<64xi8>
    // AIE2P: %[[V3T:.*]] = aievec.ext %[[S3]] {index = 0 : i8} : vector<64xi8>, vector<32xi8>
    return %0, %1, %2 : vector<32xi8>, vector<32xi16>, vector<32xi8>
    // CHECK: return %[[V1T]], %[[V2T]], %[[V3T]]
    // AIE2P: return %[[V1T]], %[[V2T]], %[[V3T]]
}

// A result wider than 512 bits is joined from its halves.

// AIE2P-LABEL: func.func @trunci_i32_i16_64
// AIE2P-NOT: aievec.srs
// AIE2P-COUNT-4: aievec.ext {{.*}} : vector<64xi32>, vector<16xi32>
// AIE2P-DAG: aievec.shuffle {{.*}} [t16_32x2_lo] : vector<32xi16>
// AIE2P-DAG: aievec.shuffle {{.*}} [t16_32x2_lo] : vector<32xi16>
// AIE2P: aievec.concat %{{.*}}, %{{.*}} : vector<32xi16>, vector<64xi16>
func.func @trunci_i32_i16_64(%v: vector<64xi32>) -> vector<64xi16> {
  %narrow = arith.trunci %v : vector<64xi32> to vector<64xi16>
  return %narrow : vector<64xi16>
}

// AIE2P-LABEL: func.func @trunci_i64_i8
// AIE2P-NOT: aievec.srs
// AIE2P-COUNT-2: aievec.ext {{.*}} : vector<16xi64>, vector<8xi64>
// AIE2P: aievec.shuffle {{.*}} [t32_16x2_lo] : vector<16xi32>
// AIE2P: %[[S:.*]] = aievec.shuffle {{.*}} [t8_16x4] : vector<64xi8>
// AIE2P: aievec.ext %[[S]] {index = 0 : i8} : vector<64xi8>, vector<16xi8>
func.func @trunci_i64_i8(%v: vector<16xi64>) -> vector<16xi8> {
  %narrow = arith.trunci %v : vector<16xi64> to vector<16xi8>
  return %narrow : vector<16xi8>
}

// CHECK-LABEL: func.func @test_truncf(
// CHECK-SAME: %[[V:[a-zA-Z0-9]+]]: vector<16xf32>
// AIE2P-LABEL: func.func @test_truncf(
// AIE2P-SAME: %[[V:[a-zA-Z0-9]+]]: vector<16xf32>
func.func @test_truncf(%vf32_4_bf16 : vector<16xf32>) -> vector<16xbf16> {
    // CHECK: %[[C0:.*]] = arith.constant 0 : i32
    // AIE2P: %[[C0:.*]] = arith.constant 0 : i32
    %0 = arith.truncf %vf32_4_bf16 : vector<16xf32> to vector<16xbf16>
    // CHECK: %[[VA:.*]] = aievec.cast %[[V]] {isResAcc = true} :
    // CHECK-SAME:                           vector<16xf32>, vector<16xf32>
    // CHECK: %[[VT:.*]] = aievec.srs %[[VA]], %[[C0]] :
    // CHECK-SAME:                           vector<16xf32>, i32, vector<16xbf16>
    // AIE2P: %[[VA:.*]] = aievec.cast %[[V]] {isResAcc = true} :
    // AIE2P-SAME:                           vector<16xf32>, vector<16xf32>
    // AIE2P: %[[VT:.*]] = aievec.srs %[[VA]], %[[C0]] :
    // AIE2P-SAME:                           vector<16xf32>, i32, vector<16xbf16>
    return %0 : vector<16xbf16>
    // CHECK: return %[[VE]]
    // AIE2P: return %[[VE]]
}

// CHECK-LABEL: func.func @test_scalar_extsi(
// CHECK-SAME: %[[S:[a-zA-Z0-9]+]]: i8
// AIE2P-LABEL: func.func @test_scalar_extsi(
// AIE2P-SAME: %[[S:[a-zA-Z0-9]+]]: i8
func.func @test_scalar_extsi(%s : i8) -> i32 {
    %0 = arith.extsi %s : i8 to i32
    // CHECK: %[[R:.*]] = arith.extsi %[[S]] : i8 to i32
    // AIE2P: %[[R:.*]] = arith.extsi %[[S]] : i8 to i32
    return %0 : i32
    // CHECK: return %[[R]]
    // AIE2P: return %[[R]]
}

// CHECK-LABEL: func.func @test_scalar_extf(
// CHECK-SAME: %[[S:[a-zA-Z0-9]+]]: bf16
// AIE2P-LABEL: func.func @test_scalar_extf(
// AIE2P-SAME: %[[S:[a-zA-Z0-9]+]]: bf16
func.func @test_scalar_extf(%s : bf16) -> f32 {
    %0 = arith.extf %s : bf16 to f32
    // CHECK: %[[R:.*]] = arith.extf %[[S]] : bf16 to f32
    // AIE2P: %[[R:.*]] = arith.extf %[[S]] : bf16 to f32
    return %0 : f32
    // CHECK: return %[[R]]
    // AIE2P: return %[[R]]
}

// CHECK-LABEL: func.func @test_scalar_trunci(
// CHECK-SAME: %[[S:[a-zA-Z0-9]+]]: i32
// AIE2P-LABEL: func.func @test_scalar_trunci(
// AIE2P-SAME: %[[S:[a-zA-Z0-9]+]]: i32
func.func @test_scalar_trunci(%s : i32) -> i8 {
    %0 = arith.trunci %s : i32 to i8
    // CHECK: %[[R:.*]] = arith.trunci %[[S]] : i32 to i8
    // AIE2P: %[[R:.*]] = arith.trunci %[[S]] : i32 to i8
    return %0 : i8
    // CHECK: return %[[R]]
    // AIE2P: return %[[R]]
}

// CHECK-LABEL: func.func @test_scalar_truncf(
// CHECK-SAME: %[[S:[a-zA-Z0-9]+]]: f32
// AIE2P-LABEL: func.func @test_scalar_truncf(
// AIE2P-SAME: %[[S:[a-zA-Z0-9]+]]: f32
func.func @test_scalar_truncf(%s : f32) -> bf16 {
    %0 = arith.truncf %s : f32 to bf16
    // CHECK: %[[R:.*]] = arith.truncf %[[S]] : f32 to bf16
    // AIE2P: %[[R:.*]] = arith.truncf %[[S]] : f32 to bf16
    return %0 : bf16
    // CHECK: return %[[R]]
    // AIE2P: return %[[R]]
}

// CHECK-LABEL: func.func @test_non_multiple_16_extsi(
// CHECK-SAME: %[[V:[a-zA-Z0-9]+]]: vector<1xi8>
// AIE2P-LABEL: func.func @test_non_multiple_16_extsi(
// AIE2P-SAME: %[[V:[a-zA-Z0-9]+]]: vector<1xi8>
func.func @test_non_multiple_16_extsi(%v : vector<1xi8>) -> vector<1xi32> {
    %0 = arith.extsi %v : vector<1xi8> to vector<1xi32>
    // CHECK: %[[R:.*]] = arith.extsi %[[V]] : vector<1xi8> to vector<1xi32>
    // AIE2P: %[[R:.*]] = arith.extsi %[[V]] : vector<1xi8> to vector<1xi32>
    return %0 : vector<1xi32>
    // CHECK: return %[[R]]
    // AIE2P: return %[[R]]
}

// CHECK-LABEL: func.func @test_non_multiple_16_extf(
// CHECK-SAME: %[[V:[a-zA-Z0-9]+]]: vector<1xbf16>
// AIE2P-LABEL: func.func @test_non_multiple_16_extf(
// AIE2P-SAME: %[[V:[a-zA-Z0-9]+]]: vector<1xbf16>
func.func @test_non_multiple_16_extf(%v : vector<1xbf16>) -> vector<1xf32> {
    %0 = arith.extf %v : vector<1xbf16> to vector<1xf32>
    // CHECK: %[[R:.*]] = arith.extf %[[V]] : vector<1xbf16> to vector<1xf32>
    // AIE2P: %[[R:.*]] = arith.extf %[[V]] : vector<1xbf16> to vector<1xf32>
    return %0 : vector<1xf32>
    // CHECK: return %[[R]]
    // AIE2P: return %[[R]]
}

// CHECK-LABEL: func.func @test_non_multiple_16_trunci(
// CHECK-SAME: %[[V:[a-zA-Z0-9]+]]: vector<1xi32>
// AIE2P-LABEL: func.func @test_non_multiple_16_trunci(
// AIE2P-SAME: %[[V:[a-zA-Z0-9]+]]: vector<1xi32>
func.func @test_non_multiple_16_trunci(%v : vector<1xi32>) -> vector<1xi8> {
    %0 = arith.trunci %v : vector<1xi32> to vector<1xi8>
    // CHECK: %[[R:.*]] = arith.trunci %[[V]] : vector<1xi32> to vector<1xi8>
    // AIE2P: %[[R:.*]] = arith.trunci %[[V]] : vector<1xi32> to vector<1xi8>
    return %0 : vector<1xi8>
    // CHECK: return %[[R]]
    // AIE2P: return %[[R]]
}

// CHECK-LABEL: func.func @test_non_multiple_16_truncf(
// CHECK-SAME: %[[V:[a-zA-Z0-9]+]]: vector<1xf32>
// AIE2P-LABEL: func.func @test_non_multiple_16_truncf(
// AIE2P-SAME: %[[V:[a-zA-Z0-9]+]]: vector<1xf32>
func.func @test_non_multiple_16_truncf(%v : vector<1xf32>) -> vector<1xbf16> {
    %0 = arith.truncf %v : vector<1xf32> to vector<1xbf16>
    // CHECK: %[[R:.*]] = arith.truncf %[[V]] : vector<1xf32> to vector<1xbf16>
    // AIE2P: %[[R:.*]] = arith.truncf %[[V]] : vector<1xf32> to vector<1xbf16>
    return %0 : vector<1xbf16>
    // CHECK: return %[[R]]
    // AIE2P: return %[[R]]
}
