//===- aie4_core_entry_modes.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// AIE4 cores write their mode registers once at entry (stated SRS/conversion
// modes override the defaults); nothing is written after calls. The stated
// modes are then dropped from the code the cores reach.
//
// RUN: aie-opt --aie-standard-lowering --split-input-file %s | FileCheck %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=3" --split-input-file %s | FileCheck %s --check-prefix=FILTER
// RUN: aie-opt --aie-standard-lowering --convert-aievec-to-llvm="aie-target=aie4" --split-input-file %s | FileCheck %s --check-prefix=LLVM

// The writes open every core, even one without float or vector code.
// CHECK-LABEL: module @plain
// CHECK:       func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK:       func.func @core_0_2() {
// CHECK-NEXT:    %[[R0:.*]] = arith.constant 23 : i32
// CHECK-NEXT:    %[[V0:.*]] = arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R0]], %[[V0]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R1:.*]] = arith.constant 24 : i32
// CHECK-NEXT:    %[[V1:.*]] = arith.constant 12 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R1]], %[[V1]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R5:.*]] = arith.constant 44 : i32
// CHECK-NEXT:    %[[V5:.*]] = arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R5]], %[[V5]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R2:.*]] = arith.constant 45 : i32
// CHECK-NEXT:    %[[V2:.*]] = arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R2]], %[[V2]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R3:.*]] = arith.constant 46 : i32
// CHECK-NEXT:    %[[V3:.*]] = arith.constant 12 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R3]], %[[V3]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R4:.*]] = arith.constant 47 : i32
// CHECK-NEXT:    %[[V4:.*]] = arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R4]], %[[V4]]) : (i32, i32) -> ()
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         return
module @plain {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %b = aie.buffer(%t) {sym_name = "b"} : memref<16xi32>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %v = arith.constant 7 : i32
      memref.store %v, %b[%c0] : memref<16xi32>
      aie.end
    }
  }
}

// -----

// A to_nearest_even truncation states crRnd = 12, which core entry gives, and
// loses the statement.
// CHECK-LABEL: module @truncf_rne
// CHECK:       func.func private @helper({{.*}}) -> bf16 {
// CHECK-NEXT:    arith.truncf %arg0 : f32 to bf16
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 12 : i32
// CHECK:         arith.truncf %{{[0-9a-z_]+}} : f32 to bf16
// Filtered out, the core's helper is still stripped.
// FILTER-LABEL: module @truncf_rne
// FILTER:       func.func private @helper({{.*}}) -> bf16 {
// FILTER-NEXT:    arith.truncf %arg0 : f32 to bf16
// FILTER-NOT:   func.func @core_0_2
// LLVM-LABEL:  module @truncf_rne
// LLVM:        func.func private @helper({{.*}}) -> bf16 {
// LLVM-NEXT:     arith.truncf %arg0 : f32 to bf16
module @truncf_rne {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<16xf32>
    %h = aie.buffer(%t) {sym_name = "h"} : memref<16xbf16>
    func.func private @helper(%x : f32) -> bf16 {
      %y = arith.truncf %x to_nearest_even : f32 to bf16
      return %y : bf16
    }
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %x = memref.load %f[%c0] : memref<16xf32>
      %y = arith.truncf %x to_nearest_even : f32 to bf16
      %z = func.call @helper(%x) : (f32) -> bf16
      memref.store %y, %h[%c0] : memref<16xbf16>
      memref.store %z, %h[%c0] : memref<16xbf16>
      aie.end
    }
  }
}

// -----

// Stated SRS modes replace the defaults; the op reads them from then on.
// CHECK-LABEL: module @stated_srs
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 1 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 9 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.srs %{{.*}} {isSigned = true, shift = 4 : i32} : vector<64xi32> -> vector<64xi8>
// LLVM-LABEL:  module @stated_srs
// LLVM:        func.func @core_0_2() {
// LLVM:          arith.constant 45 : i32
// LLVM-NEXT:     arith.constant 1 : i32
// LLVM-NEXT:     call @llvm.aie4.set.ctrl.reg
// LLVM-NEXT:     arith.constant 46 : i32
// LLVM-NEXT:     arith.constant 9 : i32
// LLVM-NEXT:     call @llvm.aie4.set.ctrl.reg
// LLVM:          "xllvm.intr.aie4.I512.v64.acc32.srs"(%{{.*}}) <{shift = 4 : i32, sign = 1 : i32}>
module @stated_srs {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %b = aie.buffer(%t) {sym_name = "b"} : memref<64xi8>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
      vector.store %y, %b[%c0] : memref<64xi8>, vector<64xi8>
      aie.end
    }
  }
}

// -----

// A mode stated in a function the core reaches counts too, and is dropped
// there.
// CHECK-LABEL: module @stated_in_helper
// CHECK:       func.func private @narrow({{.*}}) -> vector<32xi16> {
// CHECK-NEXT:    aievec.aie4.srs %{{.*}} {isSigned = true, shift = 4 : i32} : vector<32xi32> -> vector<32xi16>
// CHECK:       func.func private @mid({{.*}}) -> vector<32xi16> {
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 10 : i32
// Filtered out, the core is not checked, but what it reaches is stripped.
// FILTER-LABEL: module @stated_in_helper
// FILTER:       func.func private @narrow({{.*}}) -> vector<32xi16> {
// FILTER-NEXT:    aievec.aie4.srs %{{.*}} {isSigned = true, shift = 4 : i32} : vector<32xi32> -> vector<32xi16>
// FILTER-NOT:   func.func @core_0_2
// LLVM-LABEL:  module @stated_in_helper
// LLVM:        func.func private @narrow({{.*}}) -> vector<32xi16> {
// LLVM-NEXT:     "xllvm.intr.aie4.I512.v32.acc32.srs"(%{{.*}}) <{shift = 4 : i32, sign = 1 : i32}>
module @stated_in_helper {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<32xi32>
    func.func private @narrow(%acc : vector<32xi32>) -> vector<32xi16> {
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<sym_zero>} : vector<32xi32> -> vector<32xi16>
      return %y : vector<32xi16>
    }
    func.func private @mid(%acc : vector<32xi32>) -> vector<32xi16> {
      %y = func.call @narrow(%acc) : (vector<32xi32>) -> vector<32xi16>
      return %y : vector<32xi16>
    }
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<32xi32>, vector<32xi32>
      %y = func.call @mid(%acc) : (vector<32xi32>) -> vector<32xi16>
      aie.end
    }
  }
}

// -----

// Each core that reaches a helper takes the helper's modes.
// CHECK-LABEL: module @two_cores
// CHECK:       func.func private @narrow({{.*}}) -> vector<64xi8> {
// CHECK-NEXT:    aievec.aie4.srs %{{.*}} {isSigned = true, shift = 4 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK:       func.func @core_0_3() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 3 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 9 : i32
// CHECK:         aievec.aie4.srs %{{.*}} {isSigned = true, shift = 2 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 9 : i32
// FILTER-LABEL: module @two_cores
// FILTER:       func.func private @narrow({{.*}}) -> vector<64xi8> {
// FILTER-NEXT:    aievec.aie4.srs %{{.*}} {isSigned = true, shift = 4 : i32} : vector<64xi32> -> vector<64xi8>
// FILTER-NOT:   func.func @core_0_2
// FILTER:       func.func @core_0_3() {
// FILTER:         arith.constant 45 : i32
// FILTER-NEXT:    arith.constant 3 : i32
// FILTER-NEXT:    call @llvm.aie4.set.ctrl.reg
// FILTER-NEXT:    arith.constant 46 : i32
// FILTER-NEXT:    arith.constant 9 : i32
// LLVM-LABEL:  module @two_cores
// LLVM:        func.func private @narrow({{.*}}) -> vector<64xi8> {
// LLVM-NEXT:     "xllvm.intr.aie4.I512.v64.acc32.srs"(%{{.*}}) <{shift = 4 : i32, sign = 1 : i32}>
module @two_cores {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %a2 = aie.buffer(%t2) {sym_name = "a2"} : memref<64xi32>
    %a3 = aie.buffer(%t3) {sym_name = "a3"} : memref<64xi32>
    func.func private @narrow(%acc : vector<64xi32>) -> vector<64xi8> {
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      return %y : vector<64xi8>
    }
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a2[%c0] : memref<64xi32>, vector<64xi32>
      %y = func.call @narrow(%acc) : (vector<64xi32>) -> vector<64xi8>
      aie.end
    }
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a3[%c0] : memref<64xi32>, vector<64xi32>
      %y = func.call @narrow(%acc) : (vector<64xi32>) -> vector<64xi8>
      %z = aievec.aie4.srs %acc {shift = 2 : i32, isSigned = true, saturation = #aievec.aie4_sat<symmetric>} : vector<64xi32> -> vector<64xi8>
      aie.end
    }
  }
}

// -----

// A core also reaches a function whose address it takes. One core calls the
// helper indirectly, the other directly; both take its floor rounding.
// CHECK-LABEL: module @indirect_and_direct
// CHECK:       func.func private @narrow({{.*}}) -> vector<64xi8> {
// CHECK-NEXT:    aievec.aie4.srs %{{[0-9a-z_]+}} {isSigned = true, shift = 4 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK:       func.func @core_0_3() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         call_indirect
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         call @narrow(
// Exported alone, the indirect caller takes the helper's rounding too.
// FILTER-LABEL: module @indirect_and_direct
// FILTER:       func.func private @narrow({{.*}}) -> vector<64xi8> {
// FILTER-NEXT:    aievec.aie4.srs %{{[0-9a-z_]+}} {isSigned = true, shift = 4 : i32} : vector<64xi32> -> vector<64xi8>
// FILTER-NOT:   func.func @core_0_2
// FILTER:       func.func @core_0_3() {
// FILTER:         arith.constant 46 : i32
// FILTER-NEXT:    arith.constant 0 : i32
// FILTER-NEXT:    call @llvm.aie4.set.ctrl.reg
// FILTER:         call_indirect
// LLVM-LABEL:  module @indirect_and_direct
// LLVM:        func.func private @narrow({{.*}}) -> vector<64xi8> {
// LLVM-NEXT:     "xllvm.intr.aie4.I512.v64.acc32.srs"(%{{.*}}) <{shift = 4 : i32, sign = 1 : i32}>
module @indirect_and_direct {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %a2 = aie.buffer(%t2) {sym_name = "a2"} : memref<64xi32>
    %b2 = aie.buffer(%t2) {sym_name = "b2"} : memref<64xi8>
    %a3 = aie.buffer(%t3) {sym_name = "a3"} : memref<64xi32>
    %b3 = aie.buffer(%t3) {sym_name = "b3"} : memref<64xi8>
    func.func private @narrow(%acc : vector<64xi32>) -> vector<64xi8> {
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
      return %y : vector<64xi8>
    }
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a2[%c0] : memref<64xi32>, vector<64xi32>
      %y = func.call @narrow(%acc) : (vector<64xi32>) -> vector<64xi8>
      vector.store %y, %b2[%c0] : memref<64xi8>, vector<64xi8>
      aie.end
    }
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %f = func.constant @narrow : (vector<64xi32>) -> vector<64xi8>
      %acc = vector.load %a3[%c0] : memref<64xi32>, vector<64xi32>
      %y = func.call_indirect %f(%acc) : (vector<64xi32>) -> vector<64xi8>
      vector.store %y, %b3[%c0] : memref<64xi8>, vector<64xi8>
      aie.end
    }
  }
}

// -----

// A helper that a core reaches only through its address is stripped too, and
// the core takes its modes.
// CHECK-LABEL: module @indirect_only
// CHECK:       func.func private @narrow({{.*}}) -> vector<32xi16> {
// CHECK-NEXT:    aievec.aie4.srs %{{[0-9a-z_]+}} {isSigned = true, shift = 4 : i32} : vector<32xi32> -> vector<32xi16>
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 1 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 9 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         call_indirect
// LLVM-LABEL:  module @indirect_only
// LLVM:        func.func private @narrow({{.*}}) -> vector<32xi16> {
// LLVM-NEXT:     "xllvm.intr.aie4.I512.v32.acc32.srs"(%{{.*}}) <{shift = 4 : i32, sign = 1 : i32}>
module @indirect_only {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<32xi32>
    %b = aie.buffer(%t) {sym_name = "b"} : memref<32xi16>
    func.func private @narrow(%acc : vector<32xi32>) -> vector<32xi16> {
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<32xi32> -> vector<32xi16>
      return %y : vector<32xi16>
    }
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %f = func.constant @narrow : (vector<32xi32>) -> vector<32xi16>
      %acc = vector.load %a[%c0] : memref<32xi32>, vector<32xi32>
      %y = func.call_indirect %f(%acc) : (vector<32xi32>) -> vector<32xi16>
      vector.store %y, %b[%c0] : memref<32xi16>, vector<32xi16>
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @float_to_int
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 2 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} : vector<32xf32>, vector<32xi32>
// LLVM-LABEL:  module @float_to_int
// LLVM:          "xllvm.intr.aie4.v32float.to.v32int32"(%{{.*}}) <{scale = 0 : i32, sign = 1 : i32}>
module @float_to_int {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    %i = aie.buffer(%t) {sym_name = "i"} : memref<32xi32>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %x = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      %y = aievec.aie4.conv_f32_i32 %x {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
      vector.store %y, %i[%c0] : memref<32xi32>, vector<32xi32>
      aie.end
    }
  }
}

// -----

// Symmetric saturation clips only signed conversions.
// CHECK-LABEL: module @symmetric_unsigned_float_to_int
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 3 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 2 : i32
// CHECK:         aievec.aie4.conv_f32_i32 %{{.*}} {isSigned = false} : vector<32xf32>, vector<32xi32>
module @symmetric_unsigned_float_to_int {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, saturation = #aievec.aie4_sat<symmetric>} : vector<64xi32> -> vector<64xi8>
      %v = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      %i = aievec.aie4.conv_f32_i32 %v {isSigned = false, rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
      aie.end
    }
  }
}

// -----

// A modeless signed float -> int conversion sits next to a write that keeps
// crSat bit 1 clear or that writes another register, and an unsigned one next
// to symmetric saturation.
// CHECK-LABEL: module @float_to_int_and_writes
// CHECK:       func.func @core_0_4() {
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK:         %[[R4:.*]] = arith.constant 46 : i32
// CHECK-NEXT:    %[[V4:.*]] = arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R4]], %[[V4]])
// CHECK:         aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} : vector<32xf32>, vector<32xi32>
// CHECK:       func.func @core_0_3() {
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK:         %[[R3:.*]] = arith.constant 45 : i32
// CHECK-NEXT:    %[[V3:.*]] = arith.constant 3 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R3]], %[[V3]])
// CHECK:         aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} {isSigned = false} : vector<32xf32>, vector<32xi32>
// CHECK:       func.func @core_0_2() {
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK:         %[[R2:.*]] = arith.constant 45 : i32
// CHECK-NEXT:    %[[V2:.*]] = arith.constant 1 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R2]], %[[V2]])
// CHECK:         aievec.aie4.conv_f32_i32 %{{[0-9a-z_]+}} : vector<32xf32>, vector<32xi32>
module @float_to_int_and_writes {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %t4 = aie.tile(0, 4)
    %f2 = aie.buffer(%t2) {sym_name = "f2"} : memref<32xf32>
    %i2 = aie.buffer(%t2) {sym_name = "i2"} : memref<32xi32>
    %f3 = aie.buffer(%t3) {sym_name = "f3"} : memref<32xf32>
    %i3 = aie.buffer(%t3) {sym_name = "i3"} : memref<32xi32>
    %f4 = aie.buffer(%t4) {sym_name = "f4"} : memref<32xf32>
    %i4 = aie.buffer(%t4) {sym_name = "i4"} : memref<32xi32>
    func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %r = arith.constant 45 : i32
      %m = arith.constant 1 : i32
      func.call @llvm.aie4.set.ctrl.reg(%r, %m) : (i32, i32) -> ()
      %x = vector.load %f2[%c0] : memref<32xf32>, vector<32xf32>
      %y = aievec.aie4.conv_f32_i32 %x : vector<32xf32>, vector<32xi32>
      vector.store %y, %i2[%c0] : memref<32xi32>, vector<32xi32>
      aie.end
    }
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %r = arith.constant 45 : i32
      %m = arith.constant 3 : i32
      func.call @llvm.aie4.set.ctrl.reg(%r, %m) : (i32, i32) -> ()
      %x = vector.load %f3[%c0] : memref<32xf32>, vector<32xf32>
      %y = aievec.aie4.conv_f32_i32 %x {isSigned = false} : vector<32xf32>, vector<32xi32>
      vector.store %y, %i3[%c0] : memref<32xi32>, vector<32xi32>
      aie.end
    }
    aie.core(%t4) {
      %c0 = arith.constant 0 : index
      %r = arith.constant 46 : i32
      %m = arith.constant 0 : i32
      func.call @llvm.aie4.set.ctrl.reg(%r, %m) : (i32, i32) -> ()
      %x = vector.load %f4[%c0] : memref<32xf32>, vector<32xf32>
      %y = aievec.aie4.conv_f32_i32 %x : vector<32xf32>, vector<32xi32>
      vector.store %y, %i4[%c0] : memref<32xi32>, vector<32xi32>
      aie.end
    }
  }
}

// -----

// Sign-only math does not round, so it sits next to another crRnd.
// CHECK-LABEL: module @sign_only_math
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 9 : i32
// CHECK:         math.absf %{{.*}} : vector<32xbf16>
// CHECK:         math.copysign %{{.*}} : vector<32xbf16>
// CHECK:         math.absf %{{.*}} : f16
// CHECK:         math.copysign %{{.*}} : f16
module @sign_only_math {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %b = aie.buffer(%t) {sym_name = "b"} : memref<32xbf16>
    %h = aie.buffer(%t) {sym_name = "h"} : memref<2xf16>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>} : vector<64xi32> -> vector<64xi8>
      %v = vector.load %b[%c0] : memref<32xbf16>, vector<32xbf16>
      %va = math.absf %v : vector<32xbf16>
      %vc = math.copysign %v, %va : vector<32xbf16>
      vector.store %vc, %b[%c0] : memref<32xbf16>, vector<32xbf16>
      %s = memref.load %h[%c0] : memref<2xf16>
      %sa = math.absf %s : f16
      %sc = math.copysign %s, %sa : f16
      memref.store %sc, %h[%c1] : memref<2xf16>
      aie.end
    }
  }
}

// -----

// Modeless ops read the default modes.
// CHECK-LABEL: module @modeless
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 12 : i32
// CHECK:         aievec.aie4.srs_i32_i16
// CHECK:         aievec.aie4.conv_f32_bf16
// CHECK:         arith.addf
module @modeless {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<32xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    %h = aie.buffer(%t) {sym_name = "h"} : memref<32xbf16>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<32xi32>, vector<32xi32>
      %n = aievec.aie4.srs_i32_i16 %acc {shift = 2 : i32} : vector<32xi32>, vector<32xi16>
      %x = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      %e = aievec.aie4.conv_f32_bf16 %x : vector<32xf32>, vector<32xbf16>
      %s = arith.addf %e, %e : vector<32xbf16>
      vector.store %s, %h[%c0] : memref<32xbf16>, vector<32xbf16>
      aie.end
    }
  }
}

// -----

// CHECK-LABEL: module @stated_default
// CHECK:       func.func @core_0_2() {
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK:         call @kernel() : () -> ()
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.srs %{{.*}} {isSigned = true, shift = 2 : i32} : vector<32xi32> -> vector<32xi16>
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         return
module @stated_default {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<32xi32>
    %h = aie.buffer(%t) {sym_name = "h"} : memref<16xbf16>
    func.func private @kernel()
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      func.call @kernel() : () -> ()
      %acc = vector.load %a[%c0] : memref<32xi32>, vector<32xi32>
      %n = aievec.aie4.srs %acc {shift = 2 : i32, isSigned = true, rounding = #aievec.aie4_rnd<conv_even>, saturation = #aievec.aie4_sat<truncate>} : vector<32xi32> -> vector<32xi16>
      %x = memref.load %h[%c0] : memref<16xbf16>
      %s = arith.addf %x, %x : bf16
      memref.store %s, %h[%c0] : memref<16xbf16>
      aie.end
    }
  }
}

// -----

// Other targets keep their own entry setup.
// CHECK-LABEL: module @npu2
// CHECK-NOT:   llvm.aie4.set.ctrl.reg
module @npu2 {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    aie.core(%t) {
      aie.end
    }
  }
}

// -----

// No writes follow calls, external or internal, in any block.
// CHECK-LABEL: module @no_writes_after_calls
// CHECK:       func.func private @helper()
// CHECK-NOT:     llvm.aie4.set.ctrl.reg
// CHECK:       func.func @core_0_2()
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         call @helper() : () -> ()
// CHECK-NEXT:    call @kernel() : () -> ()
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:       ^bb1:
// CHECK-NEXT:    call @kernel() : () -> ()
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.conv_f32_i32
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         cf.br ^bb1
module @no_writes_after_calls {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %f = aie.buffer(%t) {sym_name = "f"} : memref<32xf32>
    func.func private @kernel()
    func.func private @helper() {
      return
    }
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      func.call @helper() : () -> ()
      func.call @kernel() : () -> ()
      cf.br ^loop
    ^loop:
      func.call @kernel() : () -> ()
      %x = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      %y = aievec.aie4.conv_f32_i32 %x {rounding = #aievec.aie4_rnd<sym_floor>} : vector<32xf32>, vector<32xi32>
      cf.br ^loop
    }
  }
}

// -----

// A core without stated modes may write a mode register itself; its own
// declaration of the intrinsic merges with the one the lowering adds.
// CHECK-LABEL: module @manual_write
// CHECK:       func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK-NOT:   func.func private @llvm.aie4.set.ctrl.reg
// CHECK:       func.func @core_0_2() {
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK:         %[[R:.*]] = arith.constant 46 : i32
// CHECK-NEXT:    %[[V:.*]] = arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R]], %[[V]]) : (i32, i32) -> ()
// CHECK:         return
module @manual_write {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
    aie.core(%t) {
      %r = arith.constant 46 : i32
      %m = arith.constant 0 : i32
      func.call @llvm.aie4.set.ctrl.reg(%r, %m) : (i32, i32) -> ()
      aie.end
    }
  }
}

// -----

// A declaration of the intrinsic that the module already holds is reused.
// CHECK-LABEL: module @module_level_decl
// CHECK:       func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
// CHECK-NOT:   func.func private @llvm.aie4.set.ctrl.reg
// CHECK:       func.func @core_0_2()
module @module_level_decl {
  func.func private @llvm.aie4.set.ctrl.reg(i32, i32)
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    aie.core(%t) {
      aie.end
    }
  }
}
