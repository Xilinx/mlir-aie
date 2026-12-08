//===- cpp_split_wide_loads_widen.mlir -------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: peano

// An AIE2P core widens a 1024-bit bf16 tile to fp32 one half at a time. The
// tile reaches LLVM as two 512-bit loads, so each widening can read its own.

// RUN: %aiecc --get='llvmIR_{0}.ll' --tmpdir=%t --output-dir=%t %s
// RUN: FileCheck %s --input-file=%t/llvmIR_main_core_0_2.ll

// CHECK-NOT: load <64 x bfloat>
// CHECK: load <32 x bfloat>, ptr @acc
// CHECK: load <32 x bfloat>, ptr getelementptr inbounds{{.*}}(i8, ptr @acc, i64 64)
// CHECK-NOT: load <64 x bfloat>
// CHECK: call <32 x float> @llvm.aie2p.v32bf16.to.v32accfloat
// CHECK: call <32 x float> @llvm.aie2p.v32bf16.to.v32accfloat

module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %acc = aie.buffer(%tile) {sym_name = "acc"} : memref<64xbf16>
    %out = aie.buffer(%tile) {sym_name = "out"} : memref<64xf32>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %cst = arith.constant 0.0 : bf16
      %v = vector.transfer_read %acc[%c0], %cst {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %w = arith.extf %v : vector<64xbf16> to vector<64xf32>
      vector.transfer_write %w, %out[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
      aie.end
    }
  }
}
