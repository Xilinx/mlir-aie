// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// afn exp, exp2, tanh and erf compile with Peano to native VEXP2 and VTANH.
// Peano's LLVM cannot parse the f0x literals aie-translate prints, so the
// sed rewrites them in the double-widened hex form, as aiecc does.
// REQUIRES: peano
// RUN: rm -rf math_approx_aie4_peano && mkdir -p math_approx_aie4_peano
// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie4" \
// RUN:   --convert-aievec-to-llvm="aie-target=aie4" --convert-vector-to-llvm \
// RUN:   --convert-to-llvm --reconcile-unrealized-casts \
// RUN:   | aie-translate --mlir-to-llvmir \
// RUN:   | sed -e 's/f0x3FB8AA3B/0x3FF7154760000000/g' \
// RUN:         -e 's/f0x445FC004/0x408BF80080000000/g' \
// RUN:         -e 's/f0x445FC010/0x408BF80200000000/g' \
// RUN:         -e 's/f0x3DCEAA63/0x3FB9D54C60000000/g' \
// RUN:         -e 's/f0x3F906EBB/0x3FF20DD760000000/g' \
// RUN:   > math_approx_aie4_peano/in.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -S -O2 -mtriple=aie4 math_approx_aie4_peano/in.ll -o math_approx_aie4_peano/opt.ll
// RUN: FileCheck %s --check-prefix=IR --input-file=math_approx_aie4_peano/opt.ll \
// RUN:   --implicit-check-not=@llvm.exp --implicit-check-not=@llvm.tanh
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -mcpu=aie4b -filetype=obj math_approx_aie4_peano/opt.ll -o math_approx_aie4_peano/out.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -dr --no-show-raw-insn math_approx_aie4_peano/out.o \
// RUN:   | FileCheck %s --implicit-check-not=R_AIE

// No generic exp, exp2, tanh or erf and no relocation (library call) is left.

// IR-LABEL: @exp_f32(
// IR: %[[T0:.*]] = {{.*}}call <32 x float> @llvm.aie4.I1024.I1024.ACC1024.fp.mul.ewise.conf(<32 x float> %{{.*}}, <32 x float> splat (float 0x3FF7154760000000), i32 27)
// IR: %[[B0:.*]] = fadd <32 x float> %[[T0]], splat (float 0x408BF80080000000)
// IR: call <32 x float> @llvm.aie4.exp2.bf20(<32 x float> %[[B0]])
// CHECK-LABEL: <exp_f32>:
// CHECK: vmul.f
// CHECK: vadd.f
// CHECK: vexp2.fp32
func.func @exp_f32(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.exp %x fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}

// IR-LABEL: @exp_bf16(
// IR: call <32 x float> @llvm.aie4.v32bf16.to.v32accfloat(
// IR: fadd <32 x float> %{{.*}}, splat (float 0x408BF80200000000)
// IR: call <32 x bfloat> @llvm.aie4.exp2(
// CHECK-LABEL: <exp_bf16>:
// CHECK: vconv.fp32.bf16
// CHECK: vexp2.bf16
func.func @exp_bf16(%x: vector<32xbf16>) -> vector<32xbf16> {
  %0 = math.exp %x fastmath<afn> : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// CHECK-LABEL: <exp2_f32>:
// CHECK: vadd.f
// CHECK: vexp2.fp32
func.func @exp2_f32(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.exp2 %x fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <exp2_bf16>:
// CHECK: vexp2.bf16
func.func @exp2_bf16(%x: vector<32xbf16>) -> vector<32xbf16> {
  %0 = math.exp2 %x fastmath<fast> : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// CHECK-LABEL: <exp2_f32_64>:
// CHECK-COUNT-2: vexp2.fp32
// CHECK-NOT: vexp2
// CHECK-LABEL: <tanh_f32>:
func.func @exp2_f32_64(%x: memref<64xf32>, %y: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %v = vector.load %x[%c0] : memref<64xf32>, vector<64xf32>
  %0 = math.exp2 %v fastmath<afn> : vector<64xf32>
  vector.store %0, %y[%c0] : memref<64xf32>, vector<64xf32>
  return
}

// CHECK: vtanh
// CHECK: vconv.fp32.bf16
func.func @tanh_f32(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.tanh %x fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}

// CHECK-LABEL: <tanh_bf16>:
// CHECK: vconv.fp32.bf16
// CHECK: vtanh
func.func @tanh_bf16(%x: vector<32xbf16>) -> vector<32xbf16> {
  %0 = math.tanh %x fastmath<afn> : vector<32xbf16>
  return %0 : vector<32xbf16>
}

// CHECK-LABEL: <erf_f32>:
// CHECK: vmul.f
// CHECK: vmac.f
// CHECK: vmul.f
// CHECK: vtanh
func.func @erf_f32(%x: vector<32xf32>) -> vector<32xf32> {
  %0 = math.erf %x fastmath<afn> : vector<32xf32>
  return %0 : vector<32xf32>
}
