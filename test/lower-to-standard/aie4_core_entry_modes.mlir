//===- aie4_core_entry_modes.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// AIE4 cores write their mode registers once at entry, with the values an
// aie4.modes dictionary gives replacing the defaults. Nothing else is
// written: not around ops, not after calls.
//
// RUN: aie-opt --aie-standard-lowering --split-input-file %s | FileCheck %s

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

// aie4.modes replaces the values it names; the others keep the defaults.
// CHECK-LABEL: module @modes_attr
// CHECK:       func.func @core_0_3() {
// CHECK-NEXT:    arith.constant 23 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 24 : i32
// CHECK-NEXT:    arith.constant 12 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 44 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 45 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 2 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK-NEXT:    arith.constant 47 : i32
// CHECK-NEXT:    arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:       func.func @core_0_2() {
// CHECK-NEXT:    %[[R0:.*]] = arith.constant 23 : i32
// CHECK-NEXT:    %[[V0:.*]] = arith.constant 1 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R0]], %[[V0]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R1:.*]] = arith.constant 24 : i32
// CHECK-NEXT:    %[[V1:.*]] = arith.constant 0 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R1]], %[[V1]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R5:.*]] = arith.constant 44 : i32
// CHECK-NEXT:    %[[V5:.*]] = arith.constant 3 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R5]], %[[V5]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R2:.*]] = arith.constant 45 : i32
// CHECK-NEXT:    %[[V2:.*]] = arith.constant 3 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R2]], %[[V2]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R3:.*]] = arith.constant 46 : i32
// CHECK-NEXT:    %[[V3:.*]] = arith.constant 9 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R3]], %[[V3]]) : (i32, i32) -> ()
// CHECK-NEXT:    %[[R4:.*]] = arith.constant 47 : i32
// CHECK-NEXT:    %[[V4:.*]] = arith.constant 1 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg(%[[R4]], %[[V4]]) : (i32, i32) -> ()
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.srs
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         return
module @modes_attr {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %a = aie.buffer(%t2) {sym_name = "a"} : memref<64xi32>
    %b = aie.buffer(%t2) {sym_name = "b"} : memref<64xi8>
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
      vector.store %y, %b[%c0] : memref<64xi8>, vector<64xi8>
      aie.end
    } {aie4.modes = {crRnd = #aievec.aie4_rnd<pos_inf>,
                     crSat = #aievec.aie4_sat<symmetric>,
                     crVecRnd = #aievec.aie4_rnd<floor>,
                     crVecSat = #aievec.aie4_sat<saturate>,
                     crFPConvSat = 3 : i32, crFPOrder = 1 : i32}}
    aie.core(%t3) {
      aie.end
    } {aie4.modes = {crRnd = #aievec.aie4_rnd<sym_floor>}}
  }
}

// -----

// Ops read the current modes, and a hand-written override stays as written.
// CHECK-LABEL: module @override
// CHECK:       func.func private @helper(%{{.*}}: vector<64xi32>) -> vector<64xi8> {
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.srs
// CHECK:       func.func @core_0_2() {
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK:         %[[OLD:.*]] = aievec.aie4.get_ctrl_reg crRnd : i32
// CHECK-NEXT:    aievec.aie4.set_ctrl_reg crRnd, %{{.*}} : i32
// CHECK-NEXT:    aievec.aie4.srs %{{.*}} {isSigned = true, shift = 4 : i32} : vector<64xi32> -> vector<64xi8>
// CHECK-NEXT:    aievec.aie4.set_ctrl_reg crRnd, %[[OLD]] : i32
// CHECK-NEXT:    call @helper
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         return
module @override {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %b = aie.buffer(%t) {sym_name = "b"} : memref<128xi8>
    func.func private @helper(%acc: vector<64xi32>) -> vector<64xi8> {
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
      return %y : vector<64xi8>
    }
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %floor = arith.constant 0 : i32
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %old = aievec.aie4.get_ctrl_reg crRnd : i32
      aievec.aie4.set_ctrl_reg crRnd, %floor : i32
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
      aievec.aie4.set_ctrl_reg crRnd, %old : i32
      %z = func.call @helper(%acc) : (vector<64xi32>) -> vector<64xi8>
      vector.store %y, %b[%c0] : memref<128xi8>, vector<64xi8>
      vector.store %z, %b[%c64] : memref<128xi8>, vector<64xi8>
      aie.end
    }
  }
}

// -----

// LLVM float ops in a mixed-dialect core lower as they are, next to an SRS
// override: nothing rejects them or writes modes around them.
// CHECK-LABEL: module @llvm_float_ops
// CHECK:       func.func @core_0_2() {
// CHECK-COUNT-6: call @llvm.aie4.set.ctrl.reg
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         %[[OLD:.*]] = aievec.aie4.get_ctrl_reg crRnd : i32
// CHECK-NEXT:    aievec.aie4.set_ctrl_reg crRnd
// CHECK-NEXT:    aievec.aie4.srs
// CHECK-NEXT:    aievec.aie4.set_ctrl_reg crRnd, %[[OLD]] : i32
// CHECK:         llvm.fptrunc %{{.*}} : f32 to bf16
// CHECK-NEXT:    llvm.fadd %{{.*}}, %{{.*}} : vector<16xf16>
// CHECK-NEXT:    llvm.fneg %{{.*}} : vector<16xf16>
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         return
module @llvm_float_ops {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<16xf32>
    %h = aie.buffer(%t) {sym_name = "h"} : memref<16xf16>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %floor = arith.constant 0 : i32
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %old = aievec.aie4.get_ctrl_reg crRnd : i32
      aievec.aie4.set_ctrl_reg crRnd, %floor : i32
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
      aievec.aie4.set_ctrl_reg crRnd, %old : i32
      %v = memref.load %f[%c0] : memref<16xf32>
      %w = vector.load %h[%c0] : memref<16xf16>, vector<16xf16>
      %n = llvm.fptrunc %v : f32 to bf16
      %s = llvm.fadd %w, %w : vector<16xf16>
      %g = llvm.fneg %s : vector<16xf16>
      aie.end
    }
  }
}

// -----

// A design written for the earlier stated-mode scheme still lowers: the
// rounding attribute it leaves on aievec.aie4.srs is discardable and ignored,
// and the core gets the default entry modes.
// CHECK-LABEL: module @stale_rounding_attr
// CHECK:       func.func @core_0_2() {
// CHECK:         arith.constant 46 : i32
// CHECK-NEXT:    arith.constant 12 : i32
// CHECK-NEXT:    call @llvm.aie4.set.ctrl.reg
// CHECK:         aievec.aie4.srs %{{.*}} {isSigned = true, rounding = #aievec.aie4_rnd<floor>, shift = 4 : i32}
// CHECK:         llvm.fneg %{{.*}} : vector<16xf16>
// CHECK-NOT:     call @llvm.aie4.set.ctrl.reg
// CHECK:         return
module @stale_rounding_attr {
  aie.device(npu3) {
    %t = aie.tile(0, 2)
    %a = aie.buffer(%t) {sym_name = "a"} : memref<64xi32>
    %f = aie.buffer(%t) {sym_name = "f"} : memref<16xf16>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %x = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<floor>} : vector<64xi32> -> vector<64xi8>
      %v = vector.load %f[%c0] : memref<16xf16>, vector<16xf16>
      %h = llvm.fneg %v : vector<16xf16>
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
      %y = aievec.aie4.conv_f32_i32 %x : vector<32xf32>, vector<32xi32>
      cf.br ^loop
    }
  }
}

// -----

// A core may write a mode register itself; its own declaration of the
// intrinsic merges with the one the lowering adds.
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
