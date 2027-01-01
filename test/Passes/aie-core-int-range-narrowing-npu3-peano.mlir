//===- aie-core-int-range-narrowing-npu3-peano.mlir ------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// After narrowing, an AIE4 core loop reaches LLVM with an i32 counter, and
// Peano turns the bounded vector loop into a zero-overhead loop (ls, le, lc).

// REQUIRES: peano
// RUN: rm -rf aie-core-int-range-narrowing-npu3-peano
// RUN: mkdir -p aie-core-int-range-narrowing-npu3-peano
// RUN: aie-opt --aie-core-int-range-narrowing --aie-scf-to-control-flow \
// RUN:   --aie-localize-locks --aie-normalize-address-spaces \
// RUN:   --aie-standard-lowering --aiex-standard-lowering --canonicalize \
// RUN:   --finalize-memref-to-llvm \
// RUN:   --convert-func-to-llvm="use-bare-ptr-memref-call-conv" \
// RUN:   --convert-to-llvm=dynamic=true --convert-vector-to-llvm \
// RUN:   --reconcile-unrealized-casts %s \
// RUN:   -o aie-core-int-range-narrowing-npu3-peano/core.llvm.mlir
// RUN: aie-translate --mlir-to-llvmir \
// RUN:   aie-core-int-range-narrowing-npu3-peano/core.llvm.mlir \
// RUN:   -o aie-core-int-range-narrowing-npu3-peano/core.ll
// RUN: %PEANO_INSTALL_DIR/bin/opt -O2 -mtriple=aie4 -S \
// RUN:   aie-core-int-range-narrowing-npu3-peano/core.ll \
// RUN:   -o aie-core-int-range-narrowing-npu3-peano/core.opt.ll
// RUN: FileCheck %s --check-prefix=LLVM \
// RUN:   --input-file=aie-core-int-range-narrowing-npu3-peano/core.opt.ll
// RUN: %PEANO_INSTALL_DIR/bin/llc -O2 -mtriple=aie4 -filetype=obj \
// RUN:   aie-core-int-range-narrowing-npu3-peano/core.opt.ll \
// RUN:   -o aie-core-int-range-narrowing-npu3-peano/core.o
// RUN: %PEANO_INSTALL_DIR/bin/llvm-objdump -d --no-show-raw-insn \
// RUN:   aie-core-int-range-narrowing-npu3-peano/core.o | FileCheck %s

// LLVM-LABEL: define void @core_0_2()
// LLVM-NOT:   phi i64
// LLVM:       phi i32
// LLVM:       add <16 x i32>
// LLVM:       icmp {{.*}} i32
// LLVM-NOT:   icmp {{.*}} i64

// The object is not linked, so the loop start and end addresses are still 0.
// CHECK-LABEL: <core_0_2>:
// The loop is software-pipelined: the first loads come before the loop
// registers are set, the rest are in the body.
// CHECK-DAG:   movxm{{[[:space:]]+}}ls,
// CHECK-DAG:   movxm{{[[:space:]]+}}le,
// CHECK-DAG:   add.nc{{[[:space:]]+}}lc,
// CHECK:       vadd.32
// CHECK:       vst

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
