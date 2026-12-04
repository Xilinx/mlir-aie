// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Check the lowering of row loops and its behaviour under canonicalization
// and CSE. Formats, signedness and layouts are covered by mmac-aie4.mlir.
// RUN: aie-opt %s -split-input-file -convert-aievec-to-llvm="aie-target=aie4" -canonicalize -cse 2>/dev/null | FileCheck %s --enable-var-scope --implicit-check-not=aievec.aie4.


// CHECK-LABEL: func.func @k_loop_row_loop(
// CHECK-SAME: %[[V0:[a-zA-Z0-9_]+]]: vector<4x32xbf16>, %[[V1:[a-zA-Z0-9_]+]]: vector<32x64xbf16>, %[[V2:[a-zA-Z0-9_]+]]: vector<4x64xf32>) -> vector<4x64xf32> {
// CHECK-DAG: %[[V3:[a-zA-Z0-9_]+]] = arith.constant 31 : i32
// CHECK-DAG: %[[V4:[a-zA-Z0-9_]+]] = arith.constant 0 : i32
// CHECK: %[[V5:[a-zA-Z0-9_]+]] = scf.for %[[V6:[a-zA-Z0-9_]+]] = %[[V7:[a-zA-Z0-9_]+]] to %[[V8:[a-zA-Z0-9_]+]] step %[[V9:[a-zA-Z0-9_]+]] iter_args(%[[V10:[a-zA-Z0-9_]+]] = %[[V2]]) -> (vector<4x64xf32>) {
// CHECK: %[[V11:[a-zA-Z0-9_]+]] = vector.transpose %[[V1]], [1, 0] : vector<32x64xbf16> to vector<64x32xbf16>
// CHECK: %[[V12:[a-zA-Z0-9_]+]] = vector.extract %[[V11]][0] : vector<32xbf16> from vector<64x32xbf16>
// CHECK: %[[V13:[a-zA-Z0-9_]+]] = vector.extract %[[V11]][1] : vector<32xbf16> from vector<64x32xbf16>
// CHECK: %[[V14:[a-zA-Z0-9_]+]] = vector.shuffle %[[V12]], %[[V13]] [0, 1, 2, {{.*}}, 62, 63] : vector<32xbf16>, vector<32xbf16>
// CHECK: "xllvm.intr.aie4.insert.staging.bf16.I1024"(%[[V14]], %[[V4]]) : (vector<64xbf16>, i32) -> ()
// CHECK-COUNT-30: "xllvm.intr.aie4.insert.staging.bf16.I1024"(%{{.*}}, %{{.*}}) : (vector<64xbf16>, i32) -> ()
// CHECK: %[[V15:[a-zA-Z0-9_]+]] = vector.extract %[[V11]][62] : vector<32xbf16> from vector<64x32xbf16>
// CHECK: %[[V16:[a-zA-Z0-9_]+]] = vector.extract %[[V11]][63] : vector<32xbf16> from vector<64x32xbf16>
// CHECK: %[[V17:[a-zA-Z0-9_]+]] = vector.shuffle %[[V15]], %[[V16]] [0, 1, 2, {{.*}}, 62, 63] : vector<32xbf16>, vector<32xbf16>
// CHECK: "xllvm.intr.aie4.insert.staging.bf16.I1024"(%[[V17]], %[[V3]]) : (vector<64xbf16>, i32) -> ()
// CHECK-NOT: "xllvm.intr.aie4.
// CHECK: "xllvm.intr.aie4.staging.to.matrix.I32768"() : () -> ()
// CHECK: %[[V18:[a-zA-Z0-9_]+]] = scf.for %[[V19:[a-zA-Z0-9_]+]] = %[[V7]] to %[[V8]] step %[[V9]] iter_args(%[[V20:[a-zA-Z0-9_]+]] = %[[V10]]) -> (vector<4x64xf32>) {
// CHECK: %[[V21:[a-zA-Z0-9_]+]] = vector.extract %[[V0]][%[[V19]]] : vector<32xbf16> from vector<4x32xbf16>
// CHECK: %[[V22:[a-zA-Z0-9_]+]] = vector.extract %[[V20]][%[[V19]]] : vector<64xf32> from vector<4x64xf32>
// CHECK: %[[V23:[a-zA-Z0-9_]+]] = "xllvm.intr.aie4.bf16.I512.ACC2048.mmac"(%[[V22]], %[[V21]]) : (vector<64xf32>, vector<32xbf16>) -> vector<64xf32>
// CHECK: %[[V24:[a-zA-Z0-9_]+]] = vector.insert %[[V23]], %[[V20]] [%[[V19]]] : vector<64xf32> into vector<4x64xf32>
// CHECK: scf.yield %[[V24]] : vector<4x64xf32>
// CHECK: scf.yield %[[V18]] : vector<4x64xf32>
// CHECK-NEXT: }
// CHECK-NEXT: return %[[V5]] : vector<4x64xf32>
func.func @k_loop_row_loop(%a: vector<4x32xbf16>, %b: vector<32x64xbf16>, %c: vector<4x64xf32>) -> vector<4x64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %res = scf.for %k = %c0 to %c4 step %c1 iter_args(%acc_k = %c) -> (vector<4x64xf32>) {
    %out = aievec.aie4.matrix_region bf16 %b : vector<32x64xbf16>, %acc_k : vector<4x64xf32> -> vector<4x64xf32> {
    ^bb0(%acc0: vector<4x64xf32>):
      %rows = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %acc0) -> (vector<4x64xf32>) {
        %a_i = vector.extract %a[%i] : vector<32xbf16> from vector<4x32xbf16>
        %c_i = vector.extract %acc[%i] : vector<64xf32> from vector<4x64xf32>
        %r_i = aievec.aie4.mmac bf16 %a_i, %c_i : vector<32xbf16>, vector<64xf32> -> vector<64xf32>
        %next = vector.insert %r_i, %acc [%i] : vector<64xf32> into vector<4x64xf32>
        scf.yield %next : vector<4x64xf32>
      }
      aievec.aie4.matrix_yield %rows : vector<4x64xf32>
    }
    scf.yield %out : vector<4x64xf32>
  }
  return %res : vector<4x64xf32>
}

// -----

// CHECK-LABEL: func.func @no_cse(
// CHECK-SAME: %[[V0:[a-zA-Z0-9_]+]]: vector<64xi8>, %[[V1:[a-zA-Z0-9_]+]]: vector<64x64xi8>, %[[V2:[a-zA-Z0-9_]+]]: vector<64xi32>) -> (vector<64xi32>, vector<64xi32>) {
// CHECK-DAG: %[[V3:[a-zA-Z0-9_]+]] = arith.constant 31 : i32
// CHECK-DAG: %[[V4:[a-zA-Z0-9_]+]] = arith.constant 0 : i32
// CHECK: %[[V5:[a-zA-Z0-9_]+]] = vector.transpose %[[V1]], [1, 0] : vector<64x64xi8> to vector<64x64xi8>
// CHECK: %[[V6:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][0] : vector<64xi8> from vector<64x64xi8>
// CHECK: %[[V7:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][1] : vector<64xi8> from vector<64x64xi8>
// CHECK: %[[V8:[a-zA-Z0-9_]+]] = vector.shuffle %[[V6]], %[[V7]] [0, 1, 2, {{.*}}, 126, 127] : vector<64xi8>, vector<64xi8>
// CHECK: "xllvm.intr.aie4.insert.staging.int.I1024"(%[[V8]], %[[V4]]) <{mode = 3 : i32}> : (vector<128xi8>, i32) -> ()
// CHECK-COUNT-30: "xllvm.intr.aie4.insert.staging.int.I1024"(%{{.*}}, %{{.*}}) <{mode = 3 : i32}> : (vector<128xi8>, i32) -> ()
// CHECK: %[[V9:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][62] : vector<64xi8> from vector<64x64xi8>
// CHECK: %[[V10:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][63] : vector<64xi8> from vector<64x64xi8>
// CHECK: %[[V11:[a-zA-Z0-9_]+]] = vector.shuffle %[[V9]], %[[V10]] [0, 1, 2, {{.*}}, 126, 127] : vector<64xi8>, vector<64xi8>
// CHECK: "xllvm.intr.aie4.insert.staging.int.I1024"(%[[V11]], %[[V3]]) <{mode = 3 : i32}> : (vector<128xi8>, i32) -> ()
// CHECK-NOT: "xllvm.intr.aie4.
// CHECK: "xllvm.intr.aie4.staging.to.matrix.I32768"() : () -> ()
// CHECK: %[[V12:[a-zA-Z0-9_]+]] = "xllvm.intr.aie4.I512.ACC2048.mmac"(%[[V2]], %[[V0]]) <{bmode = 1 : i32, xSign = 1 : i32, zSign = 1 : i32}> : (vector<64xi32>, vector<64xi8>) -> vector<64xi32>
// CHECK: "xllvm.intr.aie4.insert.staging.int.I1024"(%[[V8]], %[[V4]]) <{mode = 3 : i32}> : (vector<128xi8>, i32) -> ()
// CHECK-COUNT-30: "xllvm.intr.aie4.insert.staging.int.I1024"(%{{.*}}, %{{.*}}) <{mode = 3 : i32}> : (vector<128xi8>, i32) -> ()
// CHECK: "xllvm.intr.aie4.insert.staging.int.I1024"(%[[V11]], %[[V3]]) <{mode = 3 : i32}> : (vector<128xi8>, i32) -> ()
// CHECK-NOT: "xllvm.intr.aie4.
// CHECK: "xllvm.intr.aie4.staging.to.matrix.I32768"() : () -> ()
// CHECK: %[[V13:[a-zA-Z0-9_]+]] = "xllvm.intr.aie4.I512.ACC2048.mmac"(%[[V2]], %[[V0]]) <{bmode = 1 : i32, xSign = 1 : i32, zSign = 1 : i32}> : (vector<64xi32>, vector<64xi8>) -> vector<64xi32>
// CHECK-NEXT: return %[[V12]], %[[V13]] : vector<64xi32>, vector<64xi32>
func.func @no_cse(%a: vector<64xi8>, %b: vector<64x64xi8>, %c: vector<64xi32>) -> (vector<64xi32>, vector<64xi32>) {
  %r0 = aievec.aie4.matrix_region int8 %b : vector<64x64xi8> -> vector<64xi32> attributes {rhs_signed = true} {
    %x = aievec.aie4.mmac int8 %a, %c {lhs_signed = true, rhs_signed = true} : vector<64xi8>, vector<64xi32> -> vector<64xi32>
    aievec.aie4.matrix_yield %x : vector<64xi32>
  }
  %r1 = aievec.aie4.matrix_region int8 %b : vector<64x64xi8> -> vector<64xi32> attributes {rhs_signed = true} {
    %x = aievec.aie4.mmac int8 %a, %c {lhs_signed = true, rhs_signed = true} : vector<64xi8>, vector<64xi32> -> vector<64xi32>
    aievec.aie4.matrix_yield %x : vector<64xi32>
  }
  return %r0, %r1 : vector<64xi32>, vector<64xi32>
}

// -----

// CHECK-LABEL: func.func @no_dce(
// CHECK-SAME: %[[V0:[a-zA-Z0-9_]+]]: vector<64xf8E4M3FN>, %[[V1:[a-zA-Z0-9_]+]]: vector<64x64xf8E4M3FN>) {
// CHECK-DAG: %[[V2:[a-zA-Z0-9_]+]] = llvm.mlir.poison : vector<64xf32>
// CHECK-DAG: %[[V3:[a-zA-Z0-9_]+]] = arith.constant 31 : i32
// CHECK-DAG: %[[V4:[a-zA-Z0-9_]+]] = arith.constant 0 : i32
// CHECK: %[[V5:[a-zA-Z0-9_]+]] = vector.transpose %[[V1]], [1, 0] : vector<64x64xf8E4M3FN> to vector<64x64xf8E4M3FN>
// CHECK: %[[V6:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][0] : vector<64xf8E4M3FN> from vector<64x64xf8E4M3FN>
// CHECK: %[[V7:[a-zA-Z0-9_]+]] = vector.bitcast %[[V6]] : vector<64xf8E4M3FN> to vector<64xi8>
// CHECK: %[[V8:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][1] : vector<64xf8E4M3FN> from vector<64x64xf8E4M3FN>
// CHECK: %[[V9:[a-zA-Z0-9_]+]] = vector.bitcast %[[V8]] : vector<64xf8E4M3FN> to vector<64xi8>
// CHECK: %[[V10:[a-zA-Z0-9_]+]] = vector.shuffle %[[V7]], %[[V9]] [0, 1, 2, {{.*}}, 126, 127] : vector<64xi8>, vector<64xi8>
// CHECK: "xllvm.intr.aie4.insert.staging.fp8.I1024"(%[[V10]], %[[V4]]) : (vector<128xi8>, i32) -> ()
// CHECK-COUNT-30: "xllvm.intr.aie4.insert.staging.fp8.I1024"(%{{.*}}, %{{.*}}) : (vector<128xi8>, i32) -> ()
// CHECK: %[[V11:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][62] : vector<64xf8E4M3FN> from vector<64x64xf8E4M3FN>
// CHECK: %[[V12:[a-zA-Z0-9_]+]] = vector.bitcast %[[V11]] : vector<64xf8E4M3FN> to vector<64xi8>
// CHECK: %[[V13:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][63] : vector<64xf8E4M3FN> from vector<64x64xf8E4M3FN>
// CHECK: %[[V14:[a-zA-Z0-9_]+]] = vector.bitcast %[[V13]] : vector<64xf8E4M3FN> to vector<64xi8>
// CHECK: %[[V15:[a-zA-Z0-9_]+]] = vector.shuffle %[[V12]], %[[V14]] [0, 1, 2, {{.*}}, 126, 127] : vector<64xi8>, vector<64xi8>
// CHECK: "xllvm.intr.aie4.insert.staging.fp8.I1024"(%[[V15]], %[[V3]]) : (vector<128xi8>, i32) -> ()
// CHECK-NOT: "xllvm.intr.aie4.
// CHECK: "xllvm.intr.aie4.staging.to.matrix.FP32768"() : () -> ()
// CHECK: %[[V16:[a-zA-Z0-9_]+]] = vector.bitcast %[[V0]] : vector<64xf8E4M3FN> to vector<64xi8>
// CHECK: %[[V17:[a-zA-Z0-9_]+]] = "xllvm.intr.aie4.fp8.I512.ACC2048.mmac"(%[[V2]], %[[V16]]) <{emode = 0 : i32, zeroAcc}> : (vector<64xf32>, vector<64xi8>) -> vector<64xf32>
// CHECK-NEXT: return
func.func @no_dce(%a: vector<64xf8E4M3FN>, %b: vector<64x64xf8E4M3FN>) {
  %r = aievec.aie4.matrix_region fp8 %b : vector<64x64xf8E4M3FN> -> vector<64xf32> {
    %x = aievec.aie4.mmac fp8 %a : vector<64xf8E4M3FN> -> vector<64xf32>
    aievec.aie4.matrix_yield %x : vector<64xf32>
  }
  return
}

// -----

// CHECK-LABEL: func.func @bf16_rows(
// CHECK-SAME: %[[V0:[a-zA-Z0-9_]+]]: vector<3x32xbf16>, %[[V1:[a-zA-Z0-9_]+]]: vector<32x64xbf16>, %[[V2:[a-zA-Z0-9_]+]]: vector<3x64xf32>) -> vector<3x64xf32> {
// CHECK-DAG: %[[V3:[a-zA-Z0-9_]+]] = arith.constant 31 : i32
// CHECK-DAG: %[[V4:[a-zA-Z0-9_]+]] = arith.constant 0 : i32
// CHECK: %[[V5:[a-zA-Z0-9_]+]] = vector.transpose %[[V1]], [1, 0] : vector<32x64xbf16> to vector<64x32xbf16>
// CHECK: %[[V6:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][0] : vector<32xbf16> from vector<64x32xbf16>
// CHECK: %[[V7:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][1] : vector<32xbf16> from vector<64x32xbf16>
// CHECK: %[[V8:[a-zA-Z0-9_]+]] = vector.shuffle %[[V6]], %[[V7]] [0, 1, 2, {{.*}}, 62, 63] : vector<32xbf16>, vector<32xbf16>
// CHECK: "xllvm.intr.aie4.insert.staging.bf16.I1024"(%[[V8]], %[[V4]]) : (vector<64xbf16>, i32) -> ()
// CHECK-COUNT-30: "xllvm.intr.aie4.insert.staging.bf16.I1024"(%{{.*}}, %{{.*}}) : (vector<64xbf16>, i32) -> ()
// CHECK: %[[V9:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][62] : vector<32xbf16> from vector<64x32xbf16>
// CHECK: %[[V10:[a-zA-Z0-9_]+]] = vector.extract %[[V5]][63] : vector<32xbf16> from vector<64x32xbf16>
// CHECK: %[[V11:[a-zA-Z0-9_]+]] = vector.shuffle %[[V9]], %[[V10]] [0, 1, 2, {{.*}}, 62, 63] : vector<32xbf16>, vector<32xbf16>
// CHECK: "xllvm.intr.aie4.insert.staging.bf16.I1024"(%[[V11]], %[[V3]]) : (vector<64xbf16>, i32) -> ()
// CHECK-NOT: "xllvm.intr.aie4.
// CHECK: "xllvm.intr.aie4.staging.to.matrix.I32768"() : () -> ()
// CHECK: %[[V12:[a-zA-Z0-9_]+]] = vector.extract %[[V0]][0] : vector<32xbf16> from vector<3x32xbf16>
// CHECK: %[[V13:[a-zA-Z0-9_]+]] = vector.extract %[[V2]][0] : vector<64xf32> from vector<3x64xf32>
// CHECK: %[[V14:[a-zA-Z0-9_]+]] = "xllvm.intr.aie4.bf16.I512.ACC2048.mmac"(%[[V13]], %[[V12]]) : (vector<64xf32>, vector<32xbf16>) -> vector<64xf32>
// CHECK: %[[V15:[a-zA-Z0-9_]+]] = vector.extract %[[V0]][1] : vector<32xbf16> from vector<3x32xbf16>
// CHECK: %[[V16:[a-zA-Z0-9_]+]] = vector.extract %[[V2]][1] : vector<64xf32> from vector<3x64xf32>
// CHECK: %[[V17:[a-zA-Z0-9_]+]] = "xllvm.intr.aie4.bf16.I512.ACC2048.mmac"(%[[V16]], %[[V15]]) : (vector<64xf32>, vector<32xbf16>) -> vector<64xf32>
// CHECK: %[[V18:[a-zA-Z0-9_]+]] = vector.extract %[[V0]][2] : vector<32xbf16> from vector<3x32xbf16>
// CHECK: %[[V19:[a-zA-Z0-9_]+]] = vector.extract %[[V2]][2] : vector<64xf32> from vector<3x64xf32>
// CHECK: %[[V20:[a-zA-Z0-9_]+]] = "xllvm.intr.aie4.bf16.I512.ACC2048.mmac"(%[[V19]], %[[V18]]) : (vector<64xf32>, vector<32xbf16>) -> vector<64xf32>
// CHECK: %[[V21:[a-zA-Z0-9_]+]]:64 = vector.to_elements %[[V14]] : vector<64xf32>
// CHECK: %[[V22:[a-zA-Z0-9_]+]]:64 = vector.to_elements %[[V17]] : vector<64xf32>
// CHECK: %[[V23:[a-zA-Z0-9_]+]]:64 = vector.to_elements %[[V20]] : vector<64xf32>
// CHECK: %[[V24:[a-zA-Z0-9_]+]] = vector.from_elements %[[V21]]#0, %[[V21]]#1, %[[V21]]#2, %[[V21]]#3, %[[V21]]#4, %[[V21]]#5, %[[V21]]#6, %[[V21]]#7, %[[V21]]#8, %[[V21]]#9, %[[V21]]#10, %[[V21]]#11, %[[V21]]#12, %[[V21]]#13, %[[V21]]#14, %[[V21]]#15, %[[V21]]#16, %[[V21]]#17, %[[V21]]#18, %[[V21]]#19, %[[V21]]#20, %[[V21]]#21, %[[V21]]#22, %[[V21]]#23, %[[V21]]#24, %[[V21]]#25, %[[V21]]#26, %[[V21]]#27, %[[V21]]#28, %[[V21]]#29, %[[V21]]#30, %[[V21]]#31, %[[V21]]#32, %[[V21]]#33, %[[V21]]#34, %[[V21]]#35, %[[V21]]#36, %[[V21]]#37, %[[V21]]#38, %[[V21]]#39, %[[V21]]#40, %[[V21]]#41, %[[V21]]#42, %[[V21]]#43, %[[V21]]#44, %[[V21]]#45, %[[V21]]#46, %[[V21]]#47, %[[V21]]#48, %[[V21]]#49, %[[V21]]#50, %[[V21]]#51, %[[V21]]#52, %[[V21]]#53, %[[V21]]#54, %[[V21]]#55, %[[V21]]#56, %[[V21]]#57, %[[V21]]#58, %[[V21]]#59, %[[V21]]#60, %[[V21]]#61, %[[V21]]#62, %[[V21]]#63, %[[V22]]#0, %[[V22]]#1, %[[V22]]#2, %[[V22]]#3, %[[V22]]#4, %[[V22]]#5, %[[V22]]#6, %[[V22]]#7, %[[V22]]#8, %[[V22]]#9, %[[V22]]#10, %[[V22]]#11, %[[V22]]#12, %[[V22]]#13, %[[V22]]#14, %[[V22]]#15, %[[V22]]#16, %[[V22]]#17, %[[V22]]#18, %[[V22]]#19, %[[V22]]#20, %[[V22]]#21, %[[V22]]#22, %[[V22]]#23, %[[V22]]#24, %[[V22]]#25, %[[V22]]#26, %[[V22]]#27, %[[V22]]#28, %[[V22]]#29, %[[V22]]#30, %[[V22]]#31, %[[V22]]#32, %[[V22]]#33, %[[V22]]#34, %[[V22]]#35, %[[V22]]#36, %[[V22]]#37, %[[V22]]#38, %[[V22]]#39, %[[V22]]#40, %[[V22]]#41, %[[V22]]#42, %[[V22]]#43, %[[V22]]#44, %[[V22]]#45, %[[V22]]#46, %[[V22]]#47, %[[V22]]#48, %[[V22]]#49, %[[V22]]#50, %[[V22]]#51, %[[V22]]#52, %[[V22]]#53, %[[V22]]#54, %[[V22]]#55, %[[V22]]#56, %[[V22]]#57, %[[V22]]#58, %[[V22]]#59, %[[V22]]#60, %[[V22]]#61, %[[V22]]#62, %[[V22]]#63, %[[V23]]#0, %[[V23]]#1, %[[V23]]#2, %[[V23]]#3, %[[V23]]#4, %[[V23]]#5, %[[V23]]#6, %[[V23]]#7, %[[V23]]#8, %[[V23]]#9, %[[V23]]#10, %[[V23]]#11, %[[V23]]#12, %[[V23]]#13, %[[V23]]#14, %[[V23]]#15, %[[V23]]#16, %[[V23]]#17, %[[V23]]#18, %[[V23]]#19, %[[V23]]#20, %[[V23]]#21, %[[V23]]#22, %[[V23]]#23, %[[V23]]#24, %[[V23]]#25, %[[V23]]#26, %[[V23]]#27, %[[V23]]#28, %[[V23]]#29, %[[V23]]#30, %[[V23]]#31, %[[V23]]#32, %[[V23]]#33, %[[V23]]#34, %[[V23]]#35, %[[V23]]#36, %[[V23]]#37, %[[V23]]#38, %[[V23]]#39, %[[V23]]#40, %[[V23]]#41, %[[V23]]#42, %[[V23]]#43, %[[V23]]#44, %[[V23]]#45, %[[V23]]#46, %[[V23]]#47, %[[V23]]#48, %[[V23]]#49, %[[V23]]#50, %[[V23]]#51, %[[V23]]#52, %[[V23]]#53, %[[V23]]#54, %[[V23]]#55, %[[V23]]#56, %[[V23]]#57, %[[V23]]#58, %[[V23]]#59, %[[V23]]#60, %[[V23]]#61, %[[V23]]#62, %[[V23]]#63 : vector<3x64xf32>
// CHECK-NEXT: return %[[V24]] : vector<3x64xf32>
func.func @bf16_rows(%a: vector<3x32xbf16>, %b: vector<32x64xbf16>, %c: vector<3x64xf32>) -> vector<3x64xf32> {
  %0 = aievec.aie4.matmul %a, %b, %c : vector<3x32xbf16>, vector<32x64xbf16> into vector<3x64xf32>
  return %0 : vector<3x64xf32>
}

