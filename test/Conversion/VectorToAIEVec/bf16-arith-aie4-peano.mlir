// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// bf16 add, subtract and fma on vector<32xbf16> compile with Peano in an
// AIE4 core; a second core converts f32 to i32 natively in any mode.
//
// REQUIRES: peano
// RUN: rm -rf bf16_arith_aie4_peano && mkdir -p bf16_arith_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4 aie4-flush-subnormals" \
// RUN:   --convert-scf-to-cf --aie-localize-locks --aie-normalize-address-spaces \
// RUN:   --aie-standard-lowering --aiex-standard-lowering \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --canonicalize \
// RUN:   --finalize-memref-to-llvm \
// RUN:   --convert-func-to-llvm="use-bare-ptr-memref-call-conv" \
// RUN:   --convert-to-llvm=dynamic=true --convert-vector-to-llvm \
// RUN:   --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir -o bf16_arith_aie4_peano/in.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 bf16_arith_aie4_peano/in.ll -o bf16_arith_aie4_peano/opt.ll
// RUN: FileCheck %s --check-prefix=IR --input-file=bf16_arith_aie4_peano/opt.ll \
// RUN:   --implicit-check-not="fadd <32 x bfloat>" \
// RUN:   --implicit-check-not="fsub <32 x bfloat>" --implicit-check-not=fptrunc \
// RUN:   --implicit-check-not=fptosi
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj bf16_arith_aie4_peano/opt.ll -o bf16_arith_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -dr --no-show-raw-insn bf16_arith_aie4_peano/out.o \
// RUN:   | FileCheck %s --implicit-check-not=jl

// No generic bf16 vector arithmetic, truncation or float -> int conversion
// is left for Peano.
// IR-LABEL: define void @core_0_3()
// IR: call void @llvm.aie4.set.ctrl.reg(i32 46, i32 12)
// IR: call <32 x i32> @llvm.aie4.v32float.to.v32int32(<32 x float> %{{.*}}, i32 0, i32 0)
// IR: call <32 x i32> @llvm.aie4.v32float.to.v32int32(<32 x float> %{{.*}}, i32 0, i32 1)
// IR-LABEL: define void @core_0_2()
// IR: call void @llvm.aie4.set.ctrl.reg(i32 24, i32 12)
// IR: call void @llvm.aie4.set.ctrl.reg(i32 46, i32 12)
// IR-COUNT-3: call <32 x bfloat> @llvm.aie4.v32accfloat.to.v32bfloat16(

// Mode writes are scheduled freely up to their first reader, so only their
// presence is checked.
// CHECK-LABEL: <core_0_3>:
// CHECK-DAG: movx{{[[:blank:]]+}}crrnd, #0xc
// CHECK-DAG: conv.i32.fp32
// CHECK-LABEL: <core_0_2>:
// CHECK-DAG: movx{{[[:blank:]]+}}crvecrnd, #0xc
// CHECK-DAG: movx{{[[:blank:]]+}}crrnd, #0xc
// CHECK-DAG: vconv.fp32.bf16
// CHECK-DAG: vadd.f
// CHECK-DAG: vsub.f
// CHECK-DAG: vmul.f
// A conversion followed by a store of its result is one vst.conv.
// CHECK-DAG: {{vconv|vst.conv}}.bf16.fp32
// CHECK-DAG: {{vconv|vst.conv}}.bf16.fp32
// CHECK-DAG: {{vconv|vst.conv}}.bf16.fp32
module {
  aie.device(npu3) {
    %t2 = aie.tile(0, 2)
    %t3 = aie.tile(0, 3)
    %x = aie.buffer(%t2) {sym_name = "x"} : memref<32xbf16>
    %y = aie.buffer(%t2) {sym_name = "y"} : memref<32xbf16>
    %z = aie.buffer(%t2) {sym_name = "z"} : memref<32xbf16>
    %o = aie.buffer(%t2) {sym_name = "o"} : memref<96xbf16>
    %f = aie.buffer(%t3) {sym_name = "f"} : memref<32xf32>
    %i = aie.buffer(%t3) {sym_name = "i"} : memref<32xi32>
    aie.core(%t2) {
      %c0 = arith.constant 0 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %a = vector.load %x[%c0] : memref<32xbf16>, vector<32xbf16>
      %b = vector.load %y[%c0] : memref<32xbf16>, vector<32xbf16>
      %c = vector.load %z[%c0] : memref<32xbf16>, vector<32xbf16>
      %s = arith.addf %a, %b : vector<32xbf16>
      %d = arith.subf %a, %b : vector<32xbf16>
      %m = vector.fma %a, %b, %c : vector<32xbf16>
      vector.store %s, %o[%c0] : memref<96xbf16>, vector<32xbf16>
      vector.store %d, %o[%c32] : memref<96xbf16>, vector<32xbf16>
      vector.store %m, %o[%c64] : memref<96xbf16>, vector<32xbf16>
      aie.end
    }
    aie.core(%t3) {
      %c0 = arith.constant 0 : index
      %v = vector.load %f[%c0] : memref<32xf32>, vector<32xf32>
      %n = arith.fptosi %v : vector<32xf32> to vector<32xi32>
      vector.store %n, %i[%c0] : memref<32xi32>, vector<32xi32>
      aie.end
    }
  }
}
