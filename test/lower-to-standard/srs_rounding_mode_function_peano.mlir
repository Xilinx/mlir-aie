//===- srs_rounding_mode_function_peano.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A function called in a loop that rounds in another mode than the core keeps
// its boundary through Peano: it saves crRnd, sets its own mode before its
// SRS and restores the saved mode on return; the core sets its own at entry.

// REQUIRES: peano
// RUN: rm -rf srs_rounding_mode_function_peano && mkdir -p srs_rounding_mode_function_peano
// RUN: aie-opt --convert-scf-to-cf --aie-localize-locks \
// RUN:   --aie-normalize-address-spaces --aie-standard-lowering \
// RUN:   --aiex-standard-lowering --convert-aievec-to-llvm="aie-target=aie2p" \
// RUN:   --canonicalize --finalize-memref-to-llvm \
// RUN:   --convert-func-to-llvm="use-bare-ptr-memref-call-conv" \
// RUN:   --convert-to-llvm=dynamic=true --convert-vector-to-llvm \
// RUN:   --reconcile-unrealized-casts %s \
// RUN:   | aie-translate --mlir-to-llvmir -o srs_rounding_mode_function_peano/core.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie2p srs_rounding_mode_function_peano/core.ll \
// RUN:   -o srs_rounding_mode_function_peano/core.opt.ll
// RUN: FileCheck %s --check-prefix=IR --input-file=srs_rounding_mode_function_peano/core.opt.ll
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie2p -filetype=obj \
// RUN:   srs_rounding_mode_function_peano/core.opt.ll -o srs_rounding_mode_function_peano/core.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn \
// RUN:   srs_rounding_mode_function_peano/core.o | FileCheck %s

// IR-LABEL: define void @even(
// IR:         %[[SAVED:.*]] = tail call i32 @llvm.aie2p.get.ctrl.reg(i32 1)
// IR-NEXT:    tail call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 12)
// IR:         @llvm.aie2p.v16accfloat.to.v16bf16
// IR:         tail call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 %[[SAVED]])
// IR-NEXT:    ret void
// IR-LABEL: define void @core_0_2()
// IR:         tail call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 0)
// IR:       .lr.ph:
// IR:         tail call void @even(
// IR:         br i1
// IR:       attributes #[[#]] = { {{.*}}noinline

// CHECK-LABEL: <even>:
// CHECK:         mov r[[R:[0-9]+]], crrnd
// CHECK:         mov crrnd, #0xc
// CHECK:         vconv.bf16.fp32
// CHECK:         mov crrnd, r[[R]]
// CHECK-LABEL: <core_0_2>:
// CHECK:         mov crrnd, #0x0
// CHECK:         jl
// CHECK:         jnz

module {
  aie.device(npu2) {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) {sym_name = "buf"} : memref<16xbf16>
    %res = aie.buffer(%t) {sym_name = "res"} : memref<16xbf16>
    %src = aie.buffer(%t) {sym_name = "src"} : memref<16xf32>
    %cnt = aie.buffer(%t) {sym_name = "cnt"} : memref<1xindex>
    func.func private @even(%out: memref<16xbf16>, %in: memref<16xf32>) {
      %c0 = arith.constant 0 : index
      %s = arith.constant 0 : i32
      %p = arith.constant 0.0 : f32
      %v = vector.transfer_read %in[%c0], %p {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
      %r = aievec.srs %v, %s {roundingmode = 0 : i32} : vector<16xf32>, i32, vector<16xbf16>
      vector.transfer_write %r, %out[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16>
      return
    }
    %core = aie.core(%t) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %s = arith.constant 0 : i32
      %p = arith.constant 0.0 : f32
      %v = vector.transfer_read %src[%c0], %p {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
      %r = aievec.srs %v, %s {roundingmode = 1 : i32} : vector<16xf32>, i32, vector<16xbf16>
      vector.transfer_write %r, %buf[%c0] {in_bounds = [true]} : vector<16xbf16>, memref<16xbf16>
      %n = memref.load %cnt[%c0] : memref<1xindex>
      scf.for %i = %c0 to %n step %c1 {
        func.call @even(%res, %src) : (memref<16xbf16>, memref<16xf32>) -> ()
      }
      aie.end
    }
  }
}
