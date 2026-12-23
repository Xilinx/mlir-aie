//===- stack_size_same_named_static_helpers.mlir --------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A `static` symbol is visible only inside the object that defines it, so two
// objects in one core's link_files can define an unrelated `helper` under one
// name. The `helper` of stack_size_same_named_static_a_kernel.cc calls
// nothing, and entry_a calls it. The `helper` of b_kernel.cc calls itself, and
// only unused_entry_b reaches it, which this core never calls.
//
// The linker gives each `helper` its own address, and the analysis keys its
// nodes by address. Under one shared node, the path of entry_a would pick up
// the self-loop of b and the build would fail with "recursion detected".
// stack_size = 8192 covers the requirement of entry_a, so the build succeeds.

// REQUIRES: peano
// RUN: rm -rf %t.d && mkdir -p %t.d
// RUN: clang++ --target=aie2p-none-unknown-elf -std=c++20 -O0 -DNDEBUG -ffunction-sections -fdata-sections -fstack-size-section -c %S/stack_size_same_named_static_a_kernel.cc -o %t.d/stack_size_same_named_static_a_kernel.o
// RUN: clang++ --target=aie2p-none-unknown-elf -std=c++20 -O0 -DNDEBUG -ffunction-sections -fdata-sections -fstack-size-section -c %S/stack_size_same_named_static_b_kernel.cc -o %t.d/stack_size_same_named_static_b_kernel.o
// RUN: cd %t.d && %aiecc %s 2>&1 | FileCheck --allow-empty %s

// CHECK-NOT: recursion detected
// CHECK-NOT: error:

module {
  aie.device(npu2) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<512xi8>>

    func.func private @entry_a(memref<512xi8>)

    %core_0_2 = aie.core(%tile_0_2) {
      %e = aie.objectfifo.acquire @of_out(Produce, 1) : memref<512xi8>
      func.call @entry_a(%e) : (memref<512xi8>) -> ()
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    } {
      stack_size = 8192 : i32,
      link_files = ["stack_size_same_named_static_a_kernel.o", "stack_size_same_named_static_b_kernel.o"]
    }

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
