// Copyright (C) 2023-2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -canonicalize -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @test_srs_ups_fold(
// CHECK-SAME: %[[INV:.*]]: vector<8xi80>
func.func @test_srs_ups_fold(%in : vector<8xi80>) -> vector<8xi80> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.srs %in, %c0 : vector<8xi80>, i32, vector<8xi32>
    %1 = aievec.ups %0 {shift = 0 : i8} : vector<8xi32>, vector<8xi80>
    // CHECK: return %[[INV]] : vector<8xi80>
    return %1 : vector<8xi80>
}

// -----

// CHECK-LABEL: func.func @test_ups_srs_fold(
// CHECK-SAME: %[[INV:.*]]: vector<16xi16>
func.func @test_ups_srs_fold(%in : vector<16xi16>) -> vector<16xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 0 : i8} : vector<16xi16>, vector<16xi48>
    %1 = aievec.srs %0, %c0 : vector<16xi48>, i32, vector<16xi16>
    // CHECK: return %[[INV]] : vector<16xi16>
    return %1 : vector<16xi16>
}

// -----

// CHECK-LABEL: func.func @test_cast_fold(
// CHECK-SAME: %[[IN:.*]]: vector<16xi16>
func.func @test_cast_fold(%in : vector<16xi16>) -> (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) {
    %0 = aievec.cast %in {isResAcc = false} : vector<16xi16>, vector<16xi16>
    %1 = aievec.cast %0 {isResAcc = true} : vector<16xi16>, vector<16xi16>
    %2 = aievec.cast %in {isResAcc = true} : vector<16xi16>, vector<16xi16>
    %3 = aievec.cast %2 {isResAcc = false} : vector<16xi16>, vector<16xi16>
    %4 = aievec.cast %in {isResAcc = true} : vector<16xi16>, vector<16xi16>
    %5 = aievec.cast %4 {isResAcc = true} : vector<16xi16>, vector<16xi16>
    %6 = aievec.cast %in {isResAcc = false} : vector<16xi16>, vector<16xi16>
    %7 = aievec.cast %6 {isResAcc = false} : vector<16xi16>, vector<16xi16>
    // CHECK: %[[CAST1:.*]] = aievec.cast %[[IN]] {isResAcc = true} : vector<16xi16>, vector<16xi16>
    // CHECK-NEXT: %[[CAST2:.*]] = aievec.cast %[[IN]] {isResAcc = false} : vector<16xi16>, vector<16xi16>
    // CHECK-NEXT: return %[[IN]], %[[IN]], %[[CAST1]], %[[CAST2]] : vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>
    return %1, %3, %5, %7 : vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>
}


// -----

// An SRS to bf16 rounds, so the UPS back does not recover the accumulator.

// CHECK-LABEL: func.func @test_srs_ups_bf16_no_fold(
// CHECK-SAME: %[[IN:.*]]: vector<16xf32>
func.func @test_srs_ups_bf16_no_fold(%in : vector<16xf32>) -> vector<16xf32> {
    %c0 = arith.constant 0 : i32
    // CHECK: %[[SRS:.*]] = aievec.srs %[[IN]]
    // CHECK: %[[UPS:.*]] = aievec.ups %[[SRS]]
    // CHECK: return %[[UPS]] : vector<16xf32>
    %0 = aievec.srs %in, %c0 : vector<16xf32>, i32, vector<16xbf16>
    %1 = aievec.ups %0 {shift = 0 : i8} : vector<16xbf16>, vector<16xf32>
    return %1 : vector<16xf32>
}

// -----

// An ups that shifts left is not undone by an srs that does not shift.
// CHECK-LABEL: func.func @test_ups_shift_srs_no_fold(
// CHECK-SAME: %[[IN:.*]]: vector<32xi16>
// CHECK: %[[UPS:.*]] = aievec.ups %[[IN]] {shift = 7 : i8}
// CHECK: %[[SRS:.*]] = aievec.srs %[[UPS]]
// CHECK: return %[[SRS]]
func.func @test_ups_shift_srs_no_fold(%in : vector<32xi16>) -> vector<32xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 7 : i8} : vector<32xi16>, vector<32xi32>
    %1 = aievec.srs %0, %c0 : vector<32xi32>, i32, vector<32xi16>
    return %1 : vector<32xi16>
}

// -----

// An srs that shifts right is not undone by an ups that does not shift.
// CHECK-LABEL: func.func @test_srs_shift_ups_no_fold(
// CHECK-SAME: %[[IN:.*]]: vector<16xi32>
// CHECK: %[[SRS:.*]] = aievec.srs %[[IN]]
// CHECK: %[[UPS:.*]] = aievec.ups %[[SRS]]
// CHECK: return %[[UPS]]
func.func @test_srs_shift_ups_no_fold(%in : vector<16xi32>) -> vector<16xi32> {
    %c3 = arith.constant 3 : i32
    %0 = aievec.srs %in, %c3 : vector<16xi32>, i32, vector<16xi16>
    %1 = aievec.ups %0 {shift = 0 : i8} : vector<16xi16>, vector<16xi32>
    return %1 : vector<16xi32>
}

// -----

// An unsigned saturating srs clamps a negative value: not folded.
// CHECK-LABEL: func.func @test_ups_srs_unsigned_saturate_no_fold(
// CHECK: %[[UPS:.*]] = aievec.ups
// CHECK: %[[SRS:.*]] = aievec.srs %[[UPS]], %{{.*}} {saturate, sign = 0 : i32}
// CHECK: return %[[SRS]]
func.func @test_ups_srs_unsigned_saturate_no_fold(%in : vector<32xi16>) -> vector<32xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 0 : i8} : vector<32xi16>, vector<32xi32>
    %1 = aievec.srs %0, %c0 {saturate, sign = 0 : i32} : vector<32xi32>, i32, vector<32xi16>
    return %1 : vector<32xi16>
}

// -----

// A signed saturating srs leaves a value of its own type as it is: folded.
// CHECK-LABEL: func.func @test_ups_srs_signed_saturate_fold(
// CHECK-SAME: %[[IN:.*]]: vector<32xi16>
// CHECK-NEXT: return %[[IN]]
func.func @test_ups_srs_signed_saturate_fold(%in : vector<32xi16>) -> vector<32xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 0 : i8} : vector<32xi16>, vector<32xi32>
    %1 = aievec.srs %0, %c0 {saturate} : vector<32xi32>, i32, vector<32xi16>
    return %1 : vector<32xi16>
}

// -----

// A saturating srs clamps the accumulator: an ups of it is not folded.
// CHECK-LABEL: func.func @test_srs_saturate_ups_no_fold(
// CHECK: %[[SRS:.*]] = aievec.srs %{{.*}} {saturate}
// CHECK: %[[UPS:.*]] = aievec.ups %[[SRS]]
// CHECK: return %[[UPS]]
func.func @test_srs_saturate_ups_no_fold(%in : vector<32xi32>) -> vector<32xi32> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.srs %in, %c0 {saturate} : vector<32xi32>, i32, vector<32xi16>
    %1 = aievec.ups %0 {shift = 0 : i8} : vector<32xi16>, vector<32xi32>
    return %1 : vector<32xi32>
}

// -----

// A zero extension is undone by an unsigned srs, saturating or not,
// CHECK-LABEL: func.func @test_unsigned_ups_srs_unsigned_fold(
// CHECK-SAME: %[[IN:.*]]: vector<32xi16>
// CHECK-NEXT: return %[[IN]]
func.func @test_unsigned_ups_srs_unsigned_fold(%in : vector<32xi16>) -> vector<32xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 0 : i8, sign = 0 : i32} : vector<32xi16>, vector<32xi32>
    %1 = aievec.srs %0, %c0 {sign = 0 : i32} : vector<32xi32>, i32, vector<32xi16>
    return %1 : vector<32xi16>
}

// -----

// CHECK-LABEL: func.func @test_unsigned_ups_srs_unsigned_saturate_fold(
// CHECK-SAME: %[[IN:.*]]: vector<32xi16>
// CHECK-NEXT: return %[[IN]]
func.func @test_unsigned_ups_srs_unsigned_saturate_fold(%in : vector<32xi16>) -> vector<32xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 0 : i8, sign = 0 : i32} : vector<32xi16>, vector<32xi32>
    %1 = aievec.srs %0, %c0 {saturate, sign = 0 : i32} : vector<32xi32>, i32, vector<32xi16>
    return %1 : vector<32xi16>
}

// -----

// but not by a signed one, which clamps x where its sign bit is set if the
// core saturates: whether or not it has `saturate`,
// CHECK-LABEL: func.func @test_unsigned_ups_srs_signed_no_fold(
// CHECK: %[[UPS:.*]] = aievec.ups %{{.*}} {shift = 0 : i8, sign = 0 : i32}
// CHECK: %[[SRS:.*]] = aievec.srs %[[UPS]]
// CHECK: return %[[SRS]]
func.func @test_unsigned_ups_srs_signed_no_fold(%in : vector<32xi16>) -> vector<32xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 0 : i8, sign = 0 : i32} : vector<32xi16>, vector<32xi32>
    %1 = aievec.srs %0, %c0 : vector<32xi32>, i32, vector<32xi16>
    return %1 : vector<32xi16>
}

// -----

// or with it.
// CHECK-LABEL: func.func @test_unsigned_ups_srs_signed_saturate_no_fold(
// CHECK: %[[UPS:.*]] = aievec.ups %{{.*}} {shift = 0 : i8, sign = 0 : i32}
// CHECK: %[[SRS:.*]] = aievec.srs %[[UPS]], %{{.*}} {saturate}
// CHECK: return %[[SRS]]
func.func @test_unsigned_ups_srs_signed_saturate_no_fold(%in : vector<32xi16>) -> vector<32xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 0 : i8, sign = 0 : i32} : vector<32xi16>, vector<32xi32>
    %1 = aievec.srs %0, %c0 {saturate} : vector<32xi32>, i32, vector<32xi16>
    return %1 : vector<32xi16>
}

// -----

// A zero extension of an srs is not the accumulator the srs read.
// CHECK-LABEL: func.func @test_srs_unsigned_ups_no_fold(
// CHECK: %[[SRS:.*]] = aievec.srs
// CHECK: %[[UPS:.*]] = aievec.ups %[[SRS]] {shift = 0 : i8, sign = 0 : i32}
// CHECK: return %[[UPS]]
func.func @test_srs_unsigned_ups_no_fold(%in : vector<32xi32>) -> vector<32xi32> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.srs %in, %c0 : vector<32xi32>, i32, vector<32xi16>
    %1 = aievec.ups %0 {shift = 0 : i8, sign = 0 : i32} : vector<32xi16>, vector<32xi32>
    return %1 : vector<32xi32>
}

// -----

// Likewise a sign extension is not undone by an unsigned srs.
// CHECK-LABEL: func.func @test_ups_srs_unsigned_no_fold(
// CHECK: %[[UPS:.*]] = aievec.ups
// CHECK: %[[SRS:.*]] = aievec.srs %[[UPS]], %{{.*}} {sign = 0 : i32}
// CHECK: return %[[SRS]]
func.func @test_ups_srs_unsigned_no_fold(%in : vector<32xi16>) -> vector<32xi16> {
    %c0 = arith.constant 0 : i32
    %0 = aievec.ups %in {shift = 0 : i8} : vector<32xi16>, vector<32xi32>
    %1 = aievec.srs %0, %c0 {sign = 0 : i32} : vector<32xi32>, i32, vector<32xi16>
    return %1 : vector<32xi16>
}
