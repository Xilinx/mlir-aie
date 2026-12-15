// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Two named ops that lower to the same mode-reading intrinsic, each under its
// own override, stay two calls through opt -O2: the intrinsics are ordered
// against the mode writes, so neither is merged into the other or moved out
// of its override. Named scalar truncf results compile when stored side by
// side.
//
// REQUIRES: peano_aie4
// RUN: rm -rf named_rounding_aie4_peano && mkdir -p named_rounding_aie4_peano
// RUN: aie-opt %s --convert-aievec-to-llvm="aie-target=aie4" --canonicalize \
// RUN:   --cse --convert-func-to-llvm --convert-to-llvm=dynamic=true \
// RUN:   --convert-vector-to-llvm --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir -o named_rounding_aie4_peano/in.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 named_rounding_aie4_peano/in.ll -o named_rounding_aie4_peano/opt.ll
// RUN: FileCheck %s --input-file=named_rounding_aie4_peano/opt.ll
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj \
// RUN:   named_rounding_aie4_peano/opt.ll -o named_rounding_aie4_peano/out.o

// CHECK-LABEL: define void @truncf(
// CHECK:      call void @llvm.aie4.set.ctrl.reg(i32 46, i32 0)
// CHECK-NEXT: %[[A:.*]] = {{.*}}call <32 x bfloat> @llvm.aie4.v32accfloat.to.v32bfloat16(<32 x float> %[[X:.*]])
// CHECK-NEXT: call void @llvm.aie4.set.ctrl.reg(i32 46, i32 1)
// CHECK-NEXT: %[[B:.*]] = {{.*}}call <32 x bfloat> @llvm.aie4.v32accfloat.to.v32bfloat16(<32 x float> %[[X]])
// CHECK-DAG:  store <32 x bfloat> %[[A]]
// CHECK-DAG:  store <32 x bfloat> %[[B]]
func.func @truncf(%x: vector<32xf32>, %p: !llvm.ptr, %q: !llvm.ptr) {
  %floor = arith.constant 0 : i32
  %ceil = arith.constant 1 : i32
  aievec.aie4.set_ctrl_reg crRnd, %floor : i32
  %a = arith.truncf %x downward : vector<32xf32> to vector<32xbf16>
  aievec.aie4.set_ctrl_reg crRnd, %ceil : i32
  %b = arith.truncf %x upward : vector<32xf32> to vector<32xbf16>
  llvm.store %a, %p : vector<32xbf16>, !llvm.ptr
  llvm.store %b, %q : vector<32xbf16>, !llvm.ptr
  return
}

// CHECK-LABEL: define void @addf(
// CHECK:      call void @llvm.aie4.set.ctrl.reg(i32 24, i32 0)
// CHECK-NEXT: %[[A:.*]] = {{.*}}call <32 x float> @llvm.aie4.vadd32f.I1024.I1024(<32 x float> %[[X:.*]], <32 x float> %[[Y:.*]], i32 0)
// CHECK-NEXT: call void @llvm.aie4.set.ctrl.reg(i32 24, i32 1)
// CHECK-NEXT: %[[B:.*]] = {{.*}}call <32 x float> @llvm.aie4.vadd32f.I1024.I1024(<32 x float> %[[X]], <32 x float> %[[Y]], i32 0)
// CHECK-DAG:  store <32 x float> %[[A]]
// CHECK-DAG:  store <32 x float> %[[B]]
func.func @addf(%x: vector<32xf32>, %y: vector<32xf32>, %p: !llvm.ptr, %q: !llvm.ptr) {
  %floor = arith.constant 0 : i32
  %ceil = arith.constant 1 : i32
  aievec.aie4.set_ctrl_reg crVecRnd, %floor : i32
  %a = arith.addf %x, %y downward : vector<32xf32>
  aievec.aie4.set_ctrl_reg crVecRnd, %ceil : i32
  %b = arith.addf %x, %y upward : vector<32xf32>
  llvm.store %a, %p : vector<32xf32>, !llvm.ptr
  llvm.store %b, %q : vector<32xf32>, !llvm.ptr
  return
}

// CHECK-LABEL: define void @subf_scalar(
// CHECK:      call void @llvm.aie4.set.ctrl.reg(i32 24, i32 0)
// CHECK-NEXT: %[[A:.*]] = {{.*}}call float @llvm.aie4.sub.fp32(float %[[X:.*]], float %[[Y:.*]])
// CHECK-NEXT: call void @llvm.aie4.set.ctrl.reg(i32 24, i32 1)
// CHECK-NEXT: %[[B:.*]] = {{.*}}call float @llvm.aie4.sub.fp32(float %[[X]], float %[[Y]])
// CHECK-DAG:  store float %[[A]]
// CHECK-DAG:  store float %[[B]]
func.func @subf_scalar(%x: f32, %y: f32, %p: !llvm.ptr, %q: !llvm.ptr) {
  %floor = arith.constant 0 : i32
  %ceil = arith.constant 1 : i32
  aievec.aie4.set_ctrl_reg crVecRnd, %floor : i32
  %a = arith.subf %x, %y downward : f32
  aievec.aie4.set_ctrl_reg crVecRnd, %ceil : i32
  %b = arith.subf %x, %y upward : f32
  llvm.store %a, %p : f32, !llvm.ptr
  llvm.store %b, %q : f32, !llvm.ptr
  return
}

// CHECK-LABEL: define void @addf_scalar(
// CHECK:      call void @llvm.aie4.set.ctrl.reg(i32 24, i32 0)
// CHECK-NEXT: %[[A:.*]] = {{.*}}call float @llvm.aie4.add.fp32(float %[[X:.*]], float %[[Y:.*]])
// CHECK-NEXT: call void @llvm.aie4.set.ctrl.reg(i32 24, i32 1)
// CHECK-NEXT: %[[B:.*]] = {{.*}}call float @llvm.aie4.add.fp32(float %[[X]], float %[[Y]])
// CHECK-DAG:  store float %[[A]]
// CHECK-DAG:  store float %[[B]]
func.func @addf_scalar(%x: f32, %y: f32, %p: !llvm.ptr, %q: !llvm.ptr) {
  %floor = arith.constant 0 : i32
  %ceil = arith.constant 1 : i32
  aievec.aie4.set_ctrl_reg crVecRnd, %floor : i32
  %a = arith.addf %x, %y downward : f32
  aievec.aie4.set_ctrl_reg crVecRnd, %ceil : i32
  %b = arith.addf %x, %y upward : f32
  llvm.store %a, %p : f32, !llvm.ptr
  llvm.store %b, %q : f32, !llvm.ptr
  return
}

// CHECK-LABEL: define void @subf(
// CHECK:      call void @llvm.aie4.set.ctrl.reg(i32 24, i32 0)
// CHECK-NEXT: %[[A:.*]] = {{.*}}call <32 x float> @llvm.aie4.vsub32f.I1024.I1024(<32 x float> %[[X:.*]], <32 x float> %[[Y:.*]], i32 0)
// CHECK-NEXT: call void @llvm.aie4.set.ctrl.reg(i32 24, i32 1)
// CHECK-NEXT: %[[B:.*]] = {{.*}}call <32 x float> @llvm.aie4.vsub32f.I1024.I1024(<32 x float> %[[X]], <32 x float> %[[Y]], i32 0)
// CHECK-DAG:  store <32 x float> %[[A]]
// CHECK-DAG:  store <32 x float> %[[B]]
func.func @subf(%x: vector<32xf32>, %y: vector<32xf32>, %p: !llvm.ptr, %q: !llvm.ptr) {
  %floor = arith.constant 0 : i32
  %ceil = arith.constant 1 : i32
  aievec.aie4.set_ctrl_reg crVecRnd, %floor : i32
  %a = arith.subf %x, %y downward : vector<32xf32>
  aievec.aie4.set_ctrl_reg crVecRnd, %ceil : i32
  %b = arith.subf %x, %y upward : vector<32xf32>
  llvm.store %a, %p : vector<32xf32>, !llvm.ptr
  llvm.store %b, %q : vector<32xf32>, !llvm.ptr
  return
}

// Two named scalar truncf results, bf16 and f16, stored side by side, inside
// an override that is restored after them.
// CHECK-LABEL: define void @truncf_scalar(
// CHECK:      %[[OLD:.*]] = {{.*}}call i32 @llvm.aie4.get.ctrl.reg(i32 46)
// CHECK-NEXT: call void @llvm.aie4.set.ctrl.reg(i32 46, i32 0)
// CHECK:      call <64 x bfloat> @llvm.aie4.v64accfloat.to.v64bfloat16(
// CHECK:      call <64 x half> @llvm.aie4.v64accfloat.to.v64float16(
// CHECK-NOT:  set.ctrl.reg
// CHECK:      call void @llvm.aie4.set.ctrl.reg(i32 46, i32 %[[OLD]])
func.func @truncf_scalar(%x: f32, %y: f32, %p: !llvm.ptr) {
  %floor = arith.constant 0 : i32
  %old = aievec.aie4.get_ctrl_reg crRnd : i32
  aievec.aie4.set_ctrl_reg crRnd, %floor : i32
  %a = arith.truncf %x downward : f32 to bf16
  %b = arith.truncf %y downward : f32 to f16
  aievec.aie4.set_ctrl_reg crRnd, %old : i32
  %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, bf16
  llvm.store %a, %p : bf16, !llvm.ptr
  llvm.store %b, %q : f16, !llvm.ptr
  return
}

// Two bf16 results stored side by side become one <2 x bfloat> store.
// CHECK-LABEL: define void @truncf_scalar_bf16_pair(
// CHECK:      %[[A:.*]] = {{.*}}call <64 x bfloat> @llvm.aie4.v64accfloat.to.v64bfloat16(
// CHECK:      %[[B:.*]] = {{.*}}call <64 x bfloat> @llvm.aie4.v64accfloat.to.v64bfloat16(
// CHECK:      %[[PAIR:.*]] = shufflevector <64 x bfloat> %[[A]], <64 x bfloat> %[[B]], <2 x i32> <i32 0, i32 64>
// CHECK-NEXT: store <2 x bfloat> %[[PAIR]], ptr
func.func @truncf_scalar_bf16_pair(%x: f32, %y: f32, %p: !llvm.ptr) {
  %a = arith.truncf %x downward : f32 to bf16
  %b = arith.truncf %y upward : f32 to bf16
  %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, bf16
  llvm.store %a, %p : bf16, !llvm.ptr
  llvm.store %b, %q : bf16, !llvm.ptr
  return
}
