//===- aie4_core_loop_narrowing.mlir ---------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// aiecc narrows an AIE4 core's loops to i32 (aie-core-int-range-narrowing):
// the INT64_MAX "forever" loop loses its counter, the bounded vector loop gets
// an i32 one, and Peano makes it a zero-overhead loop whose start and end
// registers hold the loop's own labels.

// REQUIRES: peano_aie4
// RUN: rm -rf aie4_core_loop_narrowing && mkdir -p aie4_core_loop_narrowing
// RUN: aiecc --get-core-elfs --tmpdir=aie4_core_loop_narrowing/prj --output-dir=aie4_core_loop_narrowing/out %s
// RUN: FileCheck %s --check-prefix=LLVM --implicit-check-not="{{phi|icmp .*}} i64" --input-file=aie4_core_loop_narrowing/prj/peano-compat_main_core_0_2.ll
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d aie4_core_loop_narrowing/out/elfs_main_core_0_2/elfs_main_core_0_2.elf | FileCheck %s

// LLVM-LABEL: define void @core_0_2()
// LLVM:       phi i32
// LLVM-NEXT:  icmp slt i32 %{{.*}}, 1024
// LLVM:       add <16 x i32>

// CHECK-LABEL: <main>:
// CHECK:       movxm{{[[:space:]]+}}ls, #0x[[LS:[0-9a-f]+]]
// CHECK:       movxm{{[[:space:]]+}}le, #0x[[LE:[0-9a-f]+]]
// CHECK:       add.nc{{[[:space:]]+}}lc,
// CHECK:       {{^0*}}[[LS]] <.LBB
// CHECK:       vadd.32
// CHECK:       {{^0*}}[[LE]] <.L_LEnd

module {
  aie.device(npu3) {
    %tile = aie.tile(0, 2)
    %a = aie.buffer(%tile) {sym_name = "a"} : memref<1024xi32>
    %b = aie.buffer(%tile) {sym_name = "b"} : memref<1024xi32>
    %c = aie.buffer(%tile) {sym_name = "c"} : memref<1024xi32>
    %lin = aie.lock(%tile, 0) {init = 0 : i32, sym_name = "lin"}
    %lout = aie.lock(%tile, 1) {init = 1 : i32, sym_name = "lout"}
    %core = aie.core(%tile) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %c1024 = arith.constant 1024 : index
      %cmax = arith.constant 9223372036854775807 : index
      %one = arith.constant 1 : i32
      scf.for %it = %c0 to %cmax step %c1 {
        aie.use_lock(%lin, AcquireGreaterEqual, %one)
        aie.use_lock(%lout, AcquireGreaterEqual, %one)
        scf.for %i = %c0 to %c1024 step %c16 {
          %va = vector.load %a[%i] : memref<1024xi32>, vector<16xi32>
          %vb = vector.load %b[%i] : memref<1024xi32>, vector<16xi32>
          %vc = arith.addi %va, %vb : vector<16xi32>
          vector.store %vc, %c[%i] : memref<1024xi32>, vector<16xi32>
        }
        aie.use_lock(%lout, Release, %one)
        aie.use_lock(%lin, Release, %one)
      }
      aie.end
    }
  }
}
