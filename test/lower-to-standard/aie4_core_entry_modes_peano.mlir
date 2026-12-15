//===- aie4_core_entry_modes_peano.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The core-entry mode writes, including those aie4.modes sets, and a
// hand-written override around an SRS survive Peano. The override order is
// checked in the optimized IR. Peano schedules each write by its reader's
// pipeline stage, so a write may share a bundle with, or follow, its reader
// in the listing: the object is checked only for the writes and the
// save/restore pairs.

// REQUIRES: peano_aie4
// RUN: rm -rf aie4_core_entry_modes_peano && mkdir -p aie4_core_entry_modes_peano
// RUN: aie-opt --aie-localize-locks --aie-normalize-address-spaces \
// RUN:   --aie-standard-lowering --aiex-standard-lowering \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --canonicalize \
// RUN:   --finalize-memref-to-llvm \
// RUN:   --convert-func-to-llvm="use-bare-ptr-memref-call-conv" \
// RUN:   --convert-to-llvm=dynamic=true --convert-vector-to-llvm \
// RUN:   --reconcile-unrealized-casts %s \
// RUN:   | aie-translate --mlir-to-llvmir -o aie4_core_entry_modes_peano/core.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 aie4_core_entry_modes_peano/core.ll \
// RUN:   -o aie4_core_entry_modes_peano/core.opt.ll
// RUN: FileCheck %s --check-prefix=IR --input-file=aie4_core_entry_modes_peano/core.opt.ll
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj \
// RUN:   aie4_core_entry_modes_peano/core.opt.ll -o aie4_core_entry_modes_peano/core.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn \
// RUN:   aie4_core_entry_modes_peano/core.o | FileCheck %s

// IR-LABEL: define void @core_0_4()
// IR-COUNT-6: call void @llvm.aie4.set.ctrl.reg(i32 {{2[34]|4[4-7]}}, i32 {{0|1|9|12}})
// IR-NEXT:  load <64 x i32>, ptr @c
// IR-NEXT:  call <64 x i8> @llvm.aie4.I512.v64.acc32.srs
// IR-NOT:   ctrl.reg
// IR:       ret void

// IR-LABEL: define void @core_0_3()
// IR-COUNT-6: call void @llvm.aie4.set.ctrl.reg(i32 {{2[34]|4[4-7]}}, i32 {{0|12}})
// IR-NEXT:  %[[ACC:.*]] = load <64 x i32>, ptr @a, align 64
// IR-NEXT:  %[[RND:.*]] = {{.*}}call i32 @llvm.aie4.get.ctrl.reg(i32 46)
// IR-NEXT:  %[[SAT:.*]] = {{.*}}call i32 @llvm.aie4.get.ctrl.reg(i32 45)
// IR-NEXT:  {{.*}}call void @llvm.aie4.set.ctrl.reg(i32 46, i32 9)
// IR-NEXT:  {{.*}}call void @llvm.aie4.set.ctrl.reg(i32 45, i32 1)
// IR-NEXT:  %[[Y:.*]] = {{.*}}call <64 x i8> @llvm.aie4.I512.v64.acc32.srs(<64 x i32> %[[ACC]], i32 4, i32 1)
// IR-NEXT:  {{.*}}call void @llvm.aie4.set.ctrl.reg(i32 45, i32 %[[SAT]])
// IR-NEXT:  {{.*}}call void @llvm.aie4.set.ctrl.reg(i32 46, i32 %[[RND]])
// IR-NEXT:  store <64 x i8> %[[Y]], ptr @b, align 64

// IR-LABEL: define void @core_0_2()
// IR-NOT:   get.ctrl.reg
// IR:       ret void

// aie4.modes replaces the crSat and crRnd entry values.
// CHECK-LABEL: <core_0_4>:
// CHECK-DAG: movx{{[[:blank:]]+}}crvecsat, #0x0
// CHECK-DAG: movx{{[[:blank:]]+}}crvecrnd, #0xc
// CHECK-DAG: movx{{[[:blank:]]+}}crfpconvsat, #0x0
// CHECK-DAG: movx{{[[:blank:]]+}}crsat, #0x1
// CHECK-DAG: movx{{[[:blank:]]+}}crrnd, #0x9
// CHECK-DAG: movx{{[[:blank:]]+}}crfporder, #0x0
// CHECK-DAG: vst.srs.4x

// CHECK-LABEL: <core_0_3>:
// CHECK-DAG: movx{{[[:blank:]]+}}crsat, #0x0
// CHECK-DAG: movx{{[[:blank:]]+}}crrnd, #0xc
// CHECK-DAG: mov{{[[:blank:]]+}}[[RND:r[0-9]+]], crrnd
// CHECK-DAG: mov{{[[:blank:]]+}}[[SAT:r[0-9]+]], crsat
// CHECK-DAG: movx{{[[:blank:]]+}}crrnd, #0x9
// CHECK-DAG: movx{{[[:blank:]]+}}crsat, #0x1
// CHECK-DAG: vst.srs.4x
// CHECK-DAG: mov{{[[:blank:]]+}}crrnd, [[RND]]
// CHECK-DAG: mov{{[[:blank:]]+}}crsat, [[SAT]]

// CHECK-LABEL: <core_0_2>:
// CHECK-DAG: movx{{[[:blank:]]+}}crvecsat, #0x0
// CHECK-DAG: movx{{[[:blank:]]+}}crvecrnd, #0xc
// CHECK-DAG: movx{{[[:blank:]]+}}crfpconvsat, #0x0
// CHECK-DAG: movx{{[[:blank:]]+}}crsat, #0x0
// CHECK-DAG: movx{{[[:blank:]]+}}crrnd, #0xc
// CHECK-DAG: movx{{[[:blank:]]+}}crfporder, #0x0
// CHECK-DAG: vadd.f
module {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %t4 = aie.tile(0, 4)
    %f = aie.buffer(%t2) {sym_name = "f"} : memref<64xf32>
    %a = aie.buffer(%t3) {sym_name = "a"} : memref<64xi32>
    %b = aie.buffer(%t3) {sym_name = "b"} : memref<64xi8>
    %c = aie.buffer(%t4) {sym_name = "c"} : memref<64xi32>
    %d = aie.buffer(%t4) {sym_name = "d"} : memref<64xi8>
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %c32 = arith.constant 32 : index
      %x = vector.load %f[%c0] : memref<64xf32>, vector<32xf32>
      %y = vector.load %f[%c32] : memref<64xf32>, vector<32xf32>
      %s = arith.addf %x, %y : vector<32xf32>
      vector.store %s, %f[%c0] : memref<64xf32>, vector<32xf32>
      aie.end
    }
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %a[%c0] alignment = 64 : memref<64xi32>, vector<64xi32>
      %rnd = aievec.aie4.get_ctrl_reg crRnd : i32
      %sat = aievec.aie4.get_ctrl_reg crSat : i32
      %pos_inf = arith.constant 9 : i32
      %saturate = arith.constant 1 : i32
      aievec.aie4.set_ctrl_reg crRnd, %pos_inf : i32
      aievec.aie4.set_ctrl_reg crSat, %saturate : i32
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
      aievec.aie4.set_ctrl_reg crSat, %sat : i32
      aievec.aie4.set_ctrl_reg crRnd, %rnd : i32
      vector.store %y, %b[%c0] alignment = 64 : memref<64xi8>, vector<64xi8>
      aie.end
    }
    aie.core(%t4) {
      %c0 = arith.constant 0 : index
      %acc = vector.load %c[%c0] alignment = 64 : memref<64xi32>, vector<64xi32>
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true} : vector<64xi32> -> vector<64xi8>
      vector.store %y, %d[%c0] alignment = 64 : memref<64xi8>, vector<64xi8>
      aie.end
    } {aie4.modes = {crRnd = #aievec.aie4_rnd<pos_inf>, crSat = #aievec.aie4_sat<saturate>}}
  }
}
