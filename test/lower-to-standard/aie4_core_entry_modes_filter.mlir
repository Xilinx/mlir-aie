//===- aie4_core_entry_modes_filter.mlir -----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// With tilecol/tilerow, only exported cores are checked; a filtered core is
// checked when it is exported, e.g. in aiecc's per-core compile. The code a
// filtered core reaches is still stripped of its stated modes, so
// convert-aievec-to-llvm accepts it.
//
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=2" %s | FileCheck %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=2" --convert-aievec-to-llvm="aie-target=aie4" %s | FileCheck %s --check-prefix=LLVM
// RUN: not aie-opt --aie-standard-lowering="tilecol=0 tilerow=3" %s 2>&1 | FileCheck %s --check-prefix=CORE03
// RUN: not aie-opt --aie-standard-lowering %s 2>&1 | FileCheck %s --check-prefix=ALL

// The exported core is valid; the invalid filtered ones do not fail it.
// CHECK:       func.func private @narrow3(%{{.*}}: vector<64xi32>) -> vector<64xi8> {
// CHECK-NEXT:    aievec.aie4.srs %{{.*}} {isSigned = true, shift = 3 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK-NOT:   func.func @core_0_4
// CHECK-NOT:   func.func @core_0_3
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 1 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 12 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.srs %{{.*}} {isSigned = true, shift = 4 : i32} : vector<64xi32> -> vector<64xi8>

// LLVM:        func.func private @narrow3(
// LLVM-NEXT:     "xllvm.intr.aie4.I512.v64.acc32.srs"
// LLVM:        func.func @core_0_2()
// LLVM:          "xllvm.intr.aie4.I512.v64.acc32.srs"

// The exported invalid core fails its compile.
// CORE03-NOT:  error:
// CORE03:      error: 'aie.core' op holds ops that need different rounding modes (crRnd = 0 and crRnd = 9); a core has one crRnd
// CORE03:      note: needs crRnd = 0 (floor)
// CORE03:      note: needs crRnd = 9 (pos_inf)
// CORE03-NOT:  error:

// Unfiltered, every failing core is reported.
// ALL:         error: 'aie.core' op holds ops that need different rounding modes (crRnd = 0 and crRnd = 9); a core has one crRnd
// ALL:         error: 'aie.core' op holds ops that need different saturation modes (crSat = 1 and crSat = 3); a core has one crSat
// ALL:         note: needs crSat = 1 (saturate)
// ALL:         note: needs crSat = 3 (symmetric)
// ALL-NOT:     error:
module {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %t4 = aie.tile(0, 4)
    %a2 = aie.buffer(%t2) {sym_name = "a2"} : memref<64xi32>
    %a3 = aie.buffer(%t3) {sym_name = "a3"} : memref<64xi32>
    %a4 = aie.buffer(%t4) {sym_name = "a4"} : memref<64xi32>
    // Only the filtered core (0, 3) reaches it.
    func.func private @narrow3(%acc : vector<64xi32>) -> vector<64xi8> {
      %y = aievec.aie4.srs %acc {shift = 3 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      return %y : vector<64xi8>
    }
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a2[%c0] : memref<64xi32>, vector<64xi32>
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
      aie.end
    }
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a3[%c0] : memref<64xi32>, vector<64xi32>
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
      %y = func.call @narrow3(%acc) : (vector<64xi32>) -> vector<64xi8>
      aie.end
    }
    aie.core(%t4) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a4[%c0] : memref<64xi32>, vector<64xi32>
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, saturation = #aievec.aie4_sat<symmetric>} : vector<64xi32> -> vector<64xi8>
      aie.end
    }
  }
}
