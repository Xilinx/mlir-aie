//===- srs_rounding_mode_function.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// A function whose SRS ops ask for another mode than its caller's sets it at
// entry and restores the caller's at return, and is not inlined. One that
// asks for none, or for its caller's, runs in the caller's.
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=2" %s | FileCheck --check-prefix=C02 %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=3" %s | FileCheck --check-prefix=C03 %s
// RUN: aie-opt --aie-standard-lowering="tilecol=0 tilerow=4" %s | FileCheck --check-prefix=C04 %s
// RUN: aie-opt --aie-standard-lowering="device=npu1_dev" %s | FileCheck --check-prefix=NPU1 %s
// RUN: aie-opt --aie-standard-lowering="device=decl_dev" %s | FileCheck --check-prefix=DECL %s

// The core rounds downward (0); @even rounds to nearest even (12) and @plain,
// called from it, in @even's mode.
// C02:      func.func private @llvm.aie2p.get.ctrl.reg(i32) -> i32
// C02-LABEL: func.func private @plain()
// C02-NOT:   ctrl.reg
// C02:        return
// C02-LABEL: func.func private @even()
// C02-SAME:   attributes {llvm.no_inline}
// C02:        %[[REG:.*]] = arith.constant 1 : i32
// C02:        %[[SAVED:.*]] = call @llvm.aie2p.get.ctrl.reg(%[[REG]])
// C02:        %[[MODE:.*]] = arith.constant 12 : i32
// C02:        call @llvm.aie2p.set.ctrl.reg(%[[REG]], %[[MODE]])
// C02:        aievec.srs
// C02:        call @plain()
// C02:        call @llvm.aie2p.set.ctrl.reg(%[[REG]], %[[SAVED]])
// C02-NEXT:   return
// C02-LABEL: func.func @core_0_2()
// C02:        %c0_i32 = arith.constant 0 : i32
// C02:        call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c0_i32)

// A core whose ops sit in functions that agree enters with their mode, and
// none switches.
// C03-NOT:   get.ctrl.reg
// C03-LABEL: func.func private @down()
// C03-NOT:   attributes
// C03-NOT:   ctrl.reg
// C03:        return
// C03-LABEL: func.func @core_0_3()
// C03:        %c0_i32 = arith.constant 0 : i32
// C03:        call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c0_i32)

// A core that asks for no mode itself enters with the first function's; the
// other switches.
// C04-LABEL: func.func private @even()
// C04-SAME:   attributes {llvm.no_inline}
// C04:        call @llvm.aie2p.get.ctrl.reg
// C04-LABEL: func.func private @down()
// C04-NOT:   ctrl.reg
// C04:        return
// C04-LABEL: func.func @core_0_4()
// C04:        %c0_i32 = arith.constant 0 : i32
// C04:        call @llvm.aie2p.set.ctrl.reg(%{{.*}}, %c0_i32)

// AIE2: crRnd is register 6.
// NPU1-LABEL: func.func private @even1()
// NPU1-SAME:   attributes {llvm.no_inline}
// NPU1:        %[[REG:.*]] = arith.constant 6 : i32
// NPU1:        %[[SAVED:.*]] = call @llvm.aie2.get.ctrl.reg(%[[REG]])
// NPU1:        call @llvm.aie2.set.ctrl.reg(%[[REG]], %{{.*}})
// NPU1:        call @llvm.aie2.set.ctrl.reg(%[[REG]], %[[SAVED]])
// NPU1-NEXT:   return

// The device's own declaration of the getter is the one called, and a forced
// inline in the passthrough list goes with the no_inline.
// DECL:      func.func private @llvm.aie2p.get.ctrl.reg(i32) -> i32
// DECL-NOT:  func.func private @llvm.aie2p.get.ctrl.reg
// DECL-LABEL: func.func private @even2()
// DECL-SAME:   attributes {llvm.no_inline, llvm.passthrough = ["minsize"]}
// DECL:        call @llvm.aie2p.get.ctrl.reg
// DECL-NOT:  func.func private @llvm.aie2p.get.ctrl.reg

module @test_srs_rounding_mode_function {
  aie.device(npu2) {
    func.func private @plain() {
      return
    }
    func.func private @even() attributes {llvm.always_inline} {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 0 : i32} : vector<16xf32>, i32, vector<16xbf16>
      func.call @plain() : () -> ()
      return
    }
    func.func private @down() {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
      return
    }

    %t0_2 = aie.tile(0, 2)
    %core0_2 = aie.core(%t0_2) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
      func.call @even() : () -> ()
      aie.end
    }

    %t0_3 = aie.tile(0, 3)
    %core0_3 = aie.core(%t0_3) {
      func.call @down() : () -> ()
      func.call @down() : () -> ()
      aie.end
    }

    %t0_4 = aie.tile(0, 4)
    %core0_4 = aie.core(%t0_4) {
      func.call @down() : () -> ()
      func.call @even() : () -> ()
      aie.end
    }
  }

  aie.device(npu1) @npu1_dev {
    func.func private @even1() {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 0 : i32} : vector<16xf32>, i32, vector<16xbf16>
      return
    }
    %t = aie.tile(0, 2)
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
      func.call @even1() : () -> ()
      aie.end
    }
  }

  aie.device(npu2) @decl_dev {
    func.func private @llvm.aie2p.get.ctrl.reg(i32) -> i32
    func.func private @even2() attributes {llvm.passthrough = ["alwaysinline", "minsize"]} {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 0 : i32} : vector<16xf32>, i32, vector<16xbf16>
      return
    }
    %t = aie.tile(0, 2)
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : i32
      %v = arith.constant dense<1.0> : vector<16xf32>
      %srs = aievec.srs %v, %c0 {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
      func.call @even2() : () -> ()
      aie.end
    }
  }
}
