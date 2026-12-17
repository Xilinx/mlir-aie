// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: aie-opt --aie-standard-lowering %s | FileCheck %s --implicit-check-not=rounding --implicit-check-not=saturation
// RUN: aie-opt %s --aie-standard-lowering --convert-aievec-to-llvm="aie-target=aie4" \
// RUN:   --canonicalize --finalize-memref-to-llvm \
// RUN:   --convert-func-to-llvm="use-bare-ptr-memref-call-conv" \
// RUN:   --convert-to-llvm=dynamic=true --convert-vector-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir | FileCheck %s --check-prefix=LLVM

// LLVM-LABEL: define <64 x i8> @direct(
// LLVM:         call void @external()
// LLVM:         call <64 x i8> @llvm.aie4.I512.v64.acc32.srs(
// LLVM-LABEL: define <64 x i8> @indirect(
// LLVM:         call <64 x i8> @llvm.aie4.I512.v64.acc32.srs(
// LLVM-LABEL: define void @core_0_2()
// LLVM:         call <64 x i8> @direct(
// LLVM:         call <64 x i8> @indirect(

// CHECK: llvm.func @external()
// CHECK: llvm.func @direct(
// CHECK:   llvm.call @external()
// CHECK:   aievec.aie4.srs
// CHECK:   llvm.return
// CHECK: llvm.func @indirect(
// CHECK:   aievec.aie4.srs
// CHECK:   llvm.return
// CHECK: func.func @core_0_2()
// CHECK:   arith.constant 45 : i32
// CHECK-NEXT: arith.constant 3 : i32
// CHECK-NEXT: call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT: arith.constant 46 : i32
// CHECK-NEXT: arith.constant 9 : i32
// CHECK-NEXT: call @llvm.aie4.set.ctrl.reg
// CHECK:   llvm.call @direct(
// CHECK:   %[[PTR:.*]] = llvm.mlir.addressof @indirect
// CHECK:   llvm.call %[[PTR]](
module {
  // The module and device share a declaration.
  llvm.func @external()
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    llvm.func @external()
    llvm.func @direct(%acc : vector<64xi32>) -> vector<64xi8> {
      llvm.call @external() : () -> ()
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
      llvm.return %y : vector<64xi8>
    }
    llvm.func @indirect(%acc : vector<64xi32>) -> vector<64xi8> {
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
      llvm.return %y : vector<64xi8>
    }
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %x = llvm.call @direct(%acc) : (vector<64xi32>) -> vector<64xi8>
      %p = llvm.mlir.addressof @indirect : !llvm.ptr
      %y = llvm.call %p(%acc) : !llvm.ptr, (vector<64xi32>) -> vector<64xi8>
      aie.end
    } {aie4.modes = {crRnd = #aievec.aie4_rnd<pos_inf>, crSat = #aievec.aie4_sat<symmetric>}}
  }
}
