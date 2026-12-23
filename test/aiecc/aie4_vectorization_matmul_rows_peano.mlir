//===- aie4_vectorization_matmul_rows_peano.mlir ---------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// As aie4_vectorization_matmul_peano.mlir, with B packed [K1, N1, k, n],
// row-major, as a matmul reads it from a row-major K x N matrix. Staging
// transposes its 32 x 64 tile in registers: each 32 x 32 half by five rounds
// of 32 vshuffle zips (modes 82 and 83). The core keeps the 32 rows of a half
// live across a round, hence the larger stack.

// REQUIRES: peano
// RUN: rm -rf %t && mkdir -p %t
// RUN: %aiecc --enable-aie4-vectorization --get-core-elfs --tmpdir=%t/prj --output-dir=%t/out %s
// RUN: FileCheck %s --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: FileCheck %s --check-prefix=NOEXT --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: %PEANO_INSTALL_DIR/bin/llvm-readelf -h %t/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s --check-prefix=ELF

// NOEXT-NOT: extractelement
// CHECK-COUNT-320: call <16 x i32> @llvm.aie4.vshuffle(<16 x i32> %{{.*}}, <16 x i32> %{{.*}}, i32 {{82|83}})
// CHECK-NOT: call <16 x i32> @llvm.aie4.vshuffle
// CHECK-COUNT-32: call void @llvm.aie4.insert.staging.bf16.I1024
// CHECK: call void @llvm.aie4.staging.to.matrix.
// ELF: Type: EXEC

module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %a = aie.buffer(%tile) {sym_name = "a"} : memref<1x1x8x32xbf16>
    %b = aie.buffer(%tile) {sym_name = "b"} : memref<1x1x32x64xbf16>
    %c = aie.buffer(%tile) {sym_name = "c"} : memref<1x1x8x64xf32>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %pf = arith.constant 0.0 : f32
      %pb = arith.constant 0.0 : bf16
      %va = vector.transfer_read %a[%c0, %c0, %c0, %c0], %pb {in_bounds = [true, true, true, true]} : memref<1x1x8x32xbf16>, vector<1x1x8x32xbf16>
      %vb = vector.transfer_read %b[%c0, %c0, %c0, %c0], %pb {in_bounds = [true, true, true, true]} : memref<1x1x32x64xbf16>, vector<1x1x32x64xbf16>
      %vc = vector.transfer_read %c[%c0, %c0, %c0, %c0], %pf {in_bounds = [true, true, true, true]} : memref<1x1x8x64xf32>, vector<1x1x8x64xf32>
      %aw = arith.extf %va : vector<1x1x8x32xbf16> to vector<1x1x8x32xf32>
      %bw = arith.extf %vb : vector<1x1x32x64xbf16> to vector<1x1x32x64xf32>
      %r = vector.contract {indexing_maps = [
                              affine_map<(m1, n1, k1, m, n, k) -> (m1, k1, m, k)>,
                              affine_map<(m1, n1, k1, m, n, k) -> (k1, n1, k, n)>,
                              affine_map<(m1, n1, k1, m, n, k) -> (m1, n1, m, n)>],
                            iterator_types = ["parallel", "parallel", "reduction", "parallel", "parallel", "reduction"],
                            kind = #vector.kind<add>, fastmath = #arith.fastmath<afn>}
           %aw, %bw, %vc : vector<1x1x8x32xf32>, vector<1x1x32x64xf32> into vector<1x1x8x64xf32>
      vector.transfer_write %r, %c[%c0, %c0, %c0, %c0] {in_bounds = [true, true, true, true]} : vector<1x1x8x64xf32>, memref<1x1x8x64xf32>
      aie.end
    } {stack_size = 8192 : i32}
  }
}
