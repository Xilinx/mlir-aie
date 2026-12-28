//===- peano_compat_special_float_names.mlir -------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The rewrite of LLVM 23's signed special float literals for Peano (see
// peano_compat_signed_special_floats.mlir) must leave alone what only looks
// like one or like a float type: a value named '%half' before a '+inf' (not a
// half), a value named '%-qnan', and the string "float +qnan". A merged kernel
// has such names; Peano's opt rejects the IR if any is rewritten.

// REQUIRES: peano

// RUN: rm -rf %t && mkdir -p %t
// RUN: aiecc --tmpdir %t %s
// RUN: FileCheck %s --input-file %t/peano-linked_main_core_0_2.ll

// CHECK-DAG: c"float +qnan"
// CHECK-DAG: fcmp oeq float %half, 0x7FF0000000000000
// CHECK-DAG: %-qnan = select i1 %is_inf, float 0xFFF8000000000000, float %half
// CHECK-DAG: store float %-qnan, ptr

module {
  aie.device(npu2) {
    %tile = aie.tile(0, 2)
    %buf = aie.buffer(%tile) {sym_name = "buf"} : memref<4xf32>

    func.func private @names_kernel(memref<4xf32>) attributes {link_with = "Inputs/peano_special_float_names_kernel.ll", link_with_mode = "merge"}

    %core = aie.core(%tile) {
      func.call @names_kernel(%buf) : (memref<4xf32>) -> ()
      aie.end
    }
  }
}
