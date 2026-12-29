//===- default_stack_size.mlir -------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// --default-stack-size stands in for the target's built-in default on any core
// that leaves stack_size absent. The rest of the build treats that value as an
// explicit stack_size, so aiecc no longer sizes the stack from its measurement.

// REQUIRES: peano
// RUN: rm -rf %t.d && mkdir -p %t.d
// RUN: clang++ --target=aie2p-none-unknown-elf -std=c++20 -O0 -DNDEBUG -ffunction-sections -fdata-sections -fstack-size-section -c %S/stack_size_max_not_sum_kernel.cc -o %t.d/stack_size_max_not_sum_kernel.o

// Without the flag, the measured requirement sizes the stack.
// RUN: cd %t.d && %aiecc %s 2>&1 | FileCheck --check-prefix=ABSENT --allow-empty %s
// ABSENT-NOT: error

// RUN: cd %t.d && not %aiecc --default-stack-size=2048 %s 2>&1 | FileCheck --check-prefix=TOOSMALL %s
// TOOSMALL: stack_size = 2048 is insufficient
// TOOSMALL-NOT: stack_size is absent

// RUN: cd %t.d && %aiecc --default-stack-size=8192 %s 2>&1 | FileCheck --check-prefix=SUFFICIENT --allow-empty %s
// SUFFICIENT-NOT: is insufficient
// SUFFICIENT-NOT: stack_size is absent

// tile_0_3 keeps its explicit stack_size.
// RUN: cd %t.d && %aiecc --default-stack-size=8192 --get=default_stack_size.mlir --output-dir=%t.pop %s
// RUN: FileCheck --check-prefix=POPULATED %s < %t.pop/default_stack_size.mlir
// POPULATED: aie.core(%tile_0_2) {
// POPULATED: } {stack_size = 8192 : i32}
// POPULATED: aie.core(%tile_0_3) {
// POPULATED: } {stack_size = 222 : i32}

module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)
    %tile_0_3 = aie.tile(0, 3)

    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<512xi8>>

    func.func private @entry_a(memref<512xi8>) attributes {link_with = "stack_size_max_not_sum_kernel.o"}

    %core_0_2 = aie.core(%tile_0_2) {
      %e = aie.objectfifo.acquire @of_out(Produce, 1) : memref<512xi8>
      func.call @entry_a(%e) : (memref<512xi8>) -> ()
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    }

    %core_0_3 = aie.core(%tile_0_3) {
      aie.end
    } { stack_size = 222 : i32 }

    aie.runtime_sequence(%out : memref<512xi8>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c512 = arith.constant 512 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<512xi8> offset = 0 len = 512) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_await_task(%mcpy_task_0)
    }
  }
}
