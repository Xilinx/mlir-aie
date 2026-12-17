// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// An aievec.aie4.add_f32 inside an override in a loop stays there through
// MLIR loop-invariant code motion and CSE and through opt -O2, although its
// operands are loop-invariant; an arith.addf would be hoisted.
//
// REQUIRES: peano_aie4
// RUN: rm -rf add_sub_f32_aie4_peano && mkdir -p add_sub_f32_aie4_peano
// RUN: aie-opt %s --loop-invariant-code-motion --cse \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --canonicalize --cse \
// RUN:   --convert-scf-to-cf --finalize-memref-to-llvm \
// RUN:   --convert-func-to-llvm="use-bare-ptr-memref-call-conv" \
// RUN:   --convert-to-llvm=dynamic=true --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir -o add_sub_f32_aie4_peano/in.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 add_sub_f32_aie4_peano/in.ll -o add_sub_f32_aie4_peano/opt.ll
// RUN: FileCheck %s --input-file=add_sub_f32_aie4_peano/opt.ll
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj \
// RUN:   add_sub_f32_aie4_peano/opt.ll -o add_sub_f32_aie4_peano/out.o

// CHECK-LABEL: define void @loop(
// CHECK-NOT:  llvm.aie4.add.fp32
// CHECK:      [[LOOP:.*]]:
// CHECK:      %[[OLD:.*]] = {{.*}}call i32 @llvm.aie4.get.ctrl.reg(i32 24)
// CHECK-NEXT: call void @llvm.aie4.set.ctrl.reg(i32 24, i32 %{{.*}})
// CHECK-NEXT: %[[S:.*]] = {{.*}}call float @llvm.aie4.add.fp32(float %{{.*}}, float %{{.*}})
// CHECK-NEXT: call void @llvm.aie4.set.ctrl.reg(i32 24, i32 %[[OLD]])
// CHECK:      store float %[[S]]
func.func @loop(%a: f32, %b: f32, %mode: i32, %n: index, %out: memref<?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %t = aievec.aie4.get_ctrl_reg crVecRnd : i32
    aievec.aie4.set_ctrl_reg crVecRnd, %mode : i32
    %s = aievec.aie4.add_f32 %a, %b : f32
    aievec.aie4.set_ctrl_reg crVecRnd, %t : i32
    memref.store %s, %out[%i] : memref<?xf32>
  }
  return
}
