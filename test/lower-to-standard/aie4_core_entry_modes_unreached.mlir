//===- aie4_core_entry_modes_unreached.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Core lowering drops the stated modes from all of the device's code, also
// from a function that no core reaches: it does not run in this output, so
// convert-aievec-to-llvm accepts it.
//
// RUN: aie-opt --aie-standard-lowering %s | FileCheck %s
// RUN: aie-opt --aie-standard-lowering --convert-aievec-to-llvm="aie-target=aie4" %s | FileCheck %s --check-prefix=LLVM

// CHECK:       func.func private @reached(%{{.*}}: vector<64xi32>) -> vector<64xi8> {
// CHECK-NEXT:    aievec.aie4.srs %{{[0-9a-z_]+}} {isSigned = true, shift = 4 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK:       func.func @unreached(%{{.*}}: vector<64xi32>) -> vector<64xi8> {
// CHECK-NEXT:    aievec.aie4.srs %{{[0-9a-z_]+}} {isSigned = true, shift = 3 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg

// LLVM-LABEL:  func.func @unreached
// LLVM:          "xllvm.intr.aie4.I512.v64.acc32.srs"
module {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %a2 = aie.buffer(%t2) {sym_name = "a2"} : memref<64xi32>
    %b2 = aie.buffer(%t2) {sym_name = "b2"} : memref<64xi8>
    func.func private @reached(%acc : vector<64xi32>) -> vector<64xi8> {
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
      return %y : vector<64xi8>
    }
    func.func @unreached(%acc : vector<64xi32>) -> vector<64xi8> {
      %y = aievec.aie4.srs %acc {shift = 3 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      return %y : vector<64xi8>
    }
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a2[%c0] : memref<64xi32>, vector<64xi32>
      %y = func.call @reached(%acc) : (vector<64xi32>) -> vector<64xi8>
      vector.store %y, %b2[%c0] : memref<64xi8>, vector<64xi8>
      aie.end
    }
  }
}
