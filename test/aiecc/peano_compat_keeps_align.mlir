//===- peano_compat_keeps_align.mlir - core IR keeps its alignment --------===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The IR handed to Peano keeps the `align` of each load and store. Without it,
// a load gets its type's ABI alignment, and llc reads a vector at an offset
// that is not a multiple of the vector size from the aligned address below it.
//
// The buffers' globals carry the alignment of their addresses.
// `aie-align-vector-accesses` gives each vector access what that alignment and
// its offset prove: the loop's accesses are full vectors, and only the load at
// element offset 3 keeps the element's `align 2`. Peano's opt keeps them.

// REQUIRES: peano

// RUN: %aiecc --tmpdir %t --get='peano-compat_{0}.ll' --get='opted_{0}.ll' --output-dir=%t %s
// RUN: FileCheck %s --check-prefix=COMPAT --input-file %t/peano-compat_main_core_0_2.ll
// RUN: FileCheck %s --check-prefix=OPTED --input-file %t/opted_main_core_0_2.ll

// COMPAT-DAG: @buf_a = external global [256 x bfloat], align 64
// COMPAT-DAG: @buf_b = external global [256 x bfloat], align 64
// COMPAT-DAG: @buf_c = external global [256 x bfloat], align 64
// COMPAT-DAG: @buf_d = external global [16 x bfloat], align 32
// COMPAT: define void @core_0_2()
// COMPAT-COUNT-2: load <16 x bfloat>, ptr {{.*}}, align 32
// COMPAT: store <16 x bfloat> {{.*}}, align 32
// COMPAT: load <16 x bfloat>, ptr getelementptr {{.*}}(i8, ptr @buf_a, {{.*}} 6), align 2
// COMPAT: store <16 x bfloat> {{.*}} @buf_d, align 32

// OPTED: define void @core_0_2()
// OPTED-COUNT-2: load <16 x bfloat>, ptr {{.*}}, align 32
// OPTED: store <16 x bfloat> {{.*}}, align 32
// OPTED: load <16 x bfloat>, ptr getelementptr {{.*}}(i8, ptr @buf_a, {{.*}} 6), align 2
// OPTED: store <16 x bfloat> {{.*}} @buf_d, align 32

module {
  aie.device(npu2) {
    %tile_0_2 = aie.tile(0, 2)
    %buf_a = aie.buffer(%tile_0_2) {sym_name = "buf_a"} : memref<256xbf16>
    %buf_b = aie.buffer(%tile_0_2) {sym_name = "buf_b"} : memref<256xbf16>
    %buf_c = aie.buffer(%tile_0_2) {sym_name = "buf_c"} : memref<256xbf16>
    %buf_d = aie.buffer(%tile_0_2) {sym_name = "buf_d"} : memref<16xbf16>

    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %c3 = arith.constant 3 : index
      %c256 = arith.constant 256 : index
      %c16 = arith.constant 16 : index
      %cst = arith.constant 0.0 : bf16

      scf.for %i = %c0 to %c256 step %c16 {
        %a = vector.transfer_read %buf_a[%i], %cst {in_bounds = [true]} : memref<256xbf16>, vector<16xbf16>
        %b = vector.transfer_read %buf_b[%i], %cst {in_bounds = [true]} : memref<256xbf16>, vector<16xbf16>
        %c = arith.addf %a, %b : vector<16xbf16>
        vector.transfer_write %c, %buf_c[%i] {in_bounds = [true]} : vector<16xbf16>, memref<256xbf16>
      }
      %u = vector.load %buf_a[%c3] : memref<256xbf16>, vector<16xbf16>
      vector.store %u, %buf_d[%c0] : memref<16xbf16>, vector<16xbf16>
      aie.end
    }
  }
}
