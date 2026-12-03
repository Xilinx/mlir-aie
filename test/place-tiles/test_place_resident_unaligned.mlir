//===- test_place_resident_unaligned.mlir ----------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-place-tiles --aie-assign-buffer-addresses %s | FileCheck %s
// RUN: aie-opt --aie-place-tiles='placer=sa_placer sa-seed=1' --aie-assign-buffer-addresses %s | FileCheck %s

// @a keeps its data resident for @w at byte 2052, unaligned. @b uses the same
// tile without that buffer, so it gets a placeholder at 2052. The placeholder
// is unaligned like the buffer it stands for, so allocation accepts it, and
// @b's own buffer is placed around it.
// CHECK-LABEL: aie.device(npu2) @a
// CHECK: aie.buffer(%{{.*}}) {address = 2052 : i32, aligned = false, {{.*}}resident = @w, sym_name = "wa"}
// CHECK-LABEL: aie.device(npu2) @b
// CHECK-DAG: aie.buffer(%{{.*}}) {address = 2052 : i32, aligned = false, {{.*}}resident = @w, sym_name = "w_resident0"}
// CHECK-DAG: aie.buffer(%{{.*}}) {address = {{[0-9]+}} : i32, {{.*}}sym_name = "other"}
module @resident_unaligned {
  memref.global "private" @w : memref<4xi32>
  aie.device(npu2) @a {
    %t = aie.tile(3, 4)
    %buf = aie.buffer(%t) {sym_name = "wa", address = 2052 : i32, aligned = false, resident = @w} : memref<4xi32>
    aie.core(%t) {
      aie.end
    }
  }
  aie.device(npu2) @b {
    %t = aie.tile(3, 4)
    %other = aie.buffer(%t) {sym_name = "other"} : memref<64xi32>
    aie.core(%t) {
      %c0 = arith.constant 0 : index
      %v = memref.load %other[%c0] : memref<64xi32>
      aie.end
    }
  }
  aie.device(npu2) @main {
    aie.runtime_sequence @run() {
      aiex.npu.load_pdi {device_ref = @a}
      aiex.npu.load_pdi {device_ref = @b}
    }
  }
}
