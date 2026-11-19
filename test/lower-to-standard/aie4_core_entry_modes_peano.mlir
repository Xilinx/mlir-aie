//===- aie4_core_entry_modes_peano.mlir ------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The core-entry mode writes survive Peano. Peano schedules them freely, so
// only presence is checked.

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
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj \
// RUN:   aie4_core_entry_modes_peano/core.opt.ll -o aie4_core_entry_modes_peano/core.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn \
// RUN:   aie4_core_entry_modes_peano/core.o | FileCheck %s

// CHECK-LABEL: <core_0_3>:
// CHECK-DAG: movx{{[[:blank:]]+}}crvecsat, #0x0
// CHECK-DAG: movx{{[[:blank:]]+}}crvecrnd, #0xc
// CHECK-DAG: movx{{[[:blank:]]+}}crfpconvsat, #0x0
// CHECK-DAG: movx{{[[:blank:]]+}}crsat, #0x1
// CHECK-DAG: movx{{[[:blank:]]+}}crrnd, #0x9
// CHECK-DAG: movx{{[[:blank:]]+}}crfporder, #0x0
// CHECK-DAG: vsrs.4x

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
    %f = aie.buffer(%t2) {sym_name = "f"} : memref<64xf32>
    %a = aie.buffer(%t3) {sym_name = "a"} : memref<64xi32>
    %b = aie.buffer(%t3) {sym_name = "b"} : memref<64xi8>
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
      %acc = vector.load %a[%c0] : memref<64xi32>, vector<64xi32>
      %y = aievec.aie4.srs %acc {shift = 4 : i32, isSigned = true, rounding = #aievec.aie4_rnd<pos_inf>, saturation = #aievec.aie4_sat<saturate>} : vector<64xi32> -> vector<64xi8>
      vector.store %y, %b[%c0] : memref<64xi8>, vector<64xi8>
      aie.end
    }
  }
}
