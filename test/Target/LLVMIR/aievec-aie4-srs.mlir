// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// aievec.aie4.srs through LLVM IR: shift and sign are the trailing i32
// arguments, and no mode register write is emitted.
//
// RUN: aie-opt %s --convert-aievec-to-llvm="aie-target=aie4" --convert-func-to-llvm --convert-arith-to-llvm --reconcile-unrealized-casts | aie-translate --mlir-to-llvmir | FileCheck %s --implicit-check-not=set.ctrl.reg

// CHECK-LABEL: define <64 x i8> @srs_v64
// CHECK: call <64 x i8> @llvm.aie4.I512.v64.acc32.srs(<64 x i32> %{{.*}}, i32 12, i32 1)
func.func @srs_v64(%acc : vector<64xi32>) -> vector<64xi8> {
  %0 = aievec.aie4.srs %acc {shift = 12 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
  return %0 : vector<64xi8>
}

// CHECK-LABEL: define <32 x i16> @srs_v32
// CHECK: call <32 x i16> @llvm.aie4.I512.v32.acc32.srs(<32 x i32> %{{.*}}, i32 59, i32 0)
func.func @srs_v32(%acc : vector<32xi32>) -> vector<32xi16> {
  %0 = aievec.aie4.srs %acc {shift = 59 : i32, isSigned = false} : vector<32xi32> -> vector<32xi16>
  return %0 : vector<32xi16>
}
