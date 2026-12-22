//===- aie4_vectorization_matmul_peano.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A packed bf16 matmul tile read and written whole, as a tiling compiler
// writes it: A [M1, K1, m, k], B [K1, N1, n, k] (column-major) and
// C [M1, N1, m, n], with M1 = N1 = K1 = 1. With AIE4 vectorization it
// compiles with Peano to one matrix MAC per row of A, with A, B and C
// accessed one row at a time.

// REQUIRES: peano
// RUN: rm -rf %t && mkdir -p %t
// RUN: %aiecc --enable-aie4-vectorization --aie4-flush-subnormals --get-core-elfs --tmpdir=%t/prj --output-dir=%t/out %s
// RUN: FileCheck %s --check-prefix=BF16 --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: FileCheck %s --check-prefix=STAGE --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: FileCheck %s --check-prefix=MMAC --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: FileCheck %s --check-prefix=ACC --input-file=%t/prj/peano-compat_main_core_0_2.ll
// RUN: %PEANO_INSTALL_DIR/bin/llvm-readelf -h %t/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s --check-prefix=ELF

// 8 rows of A and 64 columns of B, the columns staged two at a time.
// BF16-COUNT-72: load <32 x bfloat>
// BF16-NOT:      load <{{[0-9]+}} x bfloat>
// STAGE-COUNT-32: call void @llvm.aie4.insert.staging.bf16.
// STAGE:          call void @llvm.aie4.staging.to.matrix.
// MMAC-COUNT-8: call {{.*}}@llvm.aie4.bf16.I512.ACC2048.mmac
// MMAC-NOT:     call {{.*}}@llvm.aie4.bf16.I512.ACC2048.mmac
// ACC-COUNT-8: load <64 x float>
// ACC-COUNT-8: store <64 x float>
// ELF: Type: EXEC

module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %a = aie.buffer(%tile) {sym_name = "a"} : memref<1x1x8x32xbf16>
    %b = aie.buffer(%tile) {sym_name = "b"} : memref<1x1x64x32xbf16>
    %c = aie.buffer(%tile) {sym_name = "c"} : memref<1x1x8x64xf32>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %pf = arith.constant 0.0 : f32
      %pb = arith.constant 0.0 : bf16
      %va = vector.transfer_read %a[%c0, %c0, %c0, %c0], %pb {in_bounds = [true, true, true, true]} : memref<1x1x8x32xbf16>, vector<1x1x8x32xbf16>
      %vb = vector.transfer_read %b[%c0, %c0, %c0, %c0], %pb {in_bounds = [true, true, true, true]} : memref<1x1x64x32xbf16>, vector<1x1x64x32xbf16>
      %vc = vector.transfer_read %c[%c0, %c0, %c0, %c0], %pf {in_bounds = [true, true, true, true]} : memref<1x1x8x64xf32>, vector<1x1x8x64xf32>
      %aw = arith.extf %va : vector<1x1x8x32xbf16> to vector<1x1x8x32xf32>
      %bw = arith.extf %vb : vector<1x1x64x32xbf16> to vector<1x1x64x32xf32>
      %r = vector.contract {indexing_maps = [
                              affine_map<(m1, n1, k1, m, n, k) -> (m1, k1, m, k)>,
                              affine_map<(m1, n1, k1, m, n, k) -> (k1, n1, n, k)>,
                              affine_map<(m1, n1, k1, m, n, k) -> (m1, n1, m, n)>],
                            iterator_types = ["parallel", "parallel", "reduction", "parallel", "parallel", "reduction"],
                            kind = #vector.kind<add>, fastmath = #arith.fastmath<afn>}
           %aw, %bw, %vc : vector<1x1x8x32xf32>, vector<1x1x64x32xf32> into vector<1x1x8x64xf32>
      vector.transfer_write %r, %c[%c0, %c0, %c0, %c0] {in_bounds = [true, true, true, true]} : vector<1x1x8x64xf32>, memref<1x1x8x64xf32>
      aie.end
    }
  }
}
