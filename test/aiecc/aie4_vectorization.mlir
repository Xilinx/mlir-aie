//===- aie4_vectorization.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 core's vector code is converted to AIEVec only with
// --enable-aie4-vectorization. --aie4-flush-subnormals lets float
// multiplies use the native unit, and --aie4-contract-afn lets a bf16
// contraction without `afn` use the matrix MAC.

// RUN: rm -rf %t && mkdir -p %t
// RUN: %aiecc --get=input_with_symbols.mlir --tmpdir=%t/off --output-dir=%t/off %s
// RUN: FileCheck %s --check-prefix=OFF --input-file=%t/off/input_with_symbols.mlir
// RUN: %aiecc --enable-aie4-vectorization --get=input_with_symbols.mlir --tmpdir=%t/on --output-dir=%t/on %s
// RUN: FileCheck %s --check-prefix=ON --input-file=%t/on/input_with_symbols.mlir
// RUN: %aiecc --enable-aie4-vectorization --aie4-flush-subnormals --get=input_with_symbols.mlir --tmpdir=%t/flush --output-dir=%t/flush %s
// RUN: FileCheck %s --check-prefix=FLUSH --input-file=%t/flush/input_with_symbols.mlir
// RUN: %aiecc --enable-aie4-vectorization --aie4-flush-subnormals --aie4-contract-afn --get=input_with_symbols.mlir --tmpdir=%t/afn --output-dir=%t/afn %s
// RUN: FileCheck %s --check-prefix=AFN --input-file=%t/afn/input_with_symbols.mlir

// OFF-LABEL: aie.core
// OFF-NOT:     aievec.
// OFF:         arith.mulf {{.*}} : vector<32xf32>
// OFF:         vector.contract

// Without flushing, neither the multiply nor the contraction is native.
// ON-LABEL:  aie.core
// ON-NOT:      aievec.aie4.mul_ewise_f32
// ON-NOT:      aievec.aie4.matmul
// ON:          vector.contract

// FLUSH-LABEL: aie.core
// FLUSH:         aievec.aie4.mul_ewise_f32
// FLUSH-NOT:     aievec.aie4.matmul
// FLUSH:         vector.contract

// AFN-LABEL: aie.core
// AFN:         aievec.aie4.mul_ewise_f32
// AFN:         aievec.aie4.matmul
// AFN-NOT:     vector.contract

module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %x = aie.buffer(%tile) {sym_name = "x"} : memref<32xf32>
    %a = aie.buffer(%tile) {sym_name = "a"} : memref<4x32xbf16>
    %b = aie.buffer(%tile) {sym_name = "b"} : memref<32x64xbf16>
    %c = aie.buffer(%tile) {sym_name = "c"} : memref<4x64xf32>
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %pf = arith.constant 0.0 : f32
      %pb = arith.constant 0.0 : bf16
      %v = vector.transfer_read %x[%c0], %pf {in_bounds = [true]} : memref<32xf32>, vector<32xf32>
      %sq = arith.mulf %v, %v : vector<32xf32>
      vector.transfer_write %sq, %x[%c0] {in_bounds = [true]} : vector<32xf32>, memref<32xf32>
      %va = vector.transfer_read %a[%c0, %c0], %pb {in_bounds = [true, true]} : memref<4x32xbf16>, vector<4x32xbf16>
      %vb = vector.transfer_read %b[%c0, %c0], %pb {in_bounds = [true, true]} : memref<32x64xbf16>, vector<32x64xbf16>
      %vc = vector.transfer_read %c[%c0, %c0], %pf {in_bounds = [true, true]} : memref<4x64xf32>, vector<4x64xf32>
      %aw = arith.extf %va : vector<4x32xbf16> to vector<4x32xf32>
      %bw = arith.extf %vb : vector<32x64xbf16> to vector<32x64xf32>
      %r = vector.contract {indexing_maps = [
                              affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
                            iterator_types = ["parallel", "parallel", "reduction"],
                            kind = #vector.kind<add>}
           %aw, %bw, %vc : vector<4x32xf32>, vector<32x64xf32> into vector<4x64xf32>
      vector.transfer_write %r, %c[%c0, %c0] {in_bounds = [true, true]} : vector<4x64xf32>, memref<4x64xf32>
      aie.end
    }
  }
}
