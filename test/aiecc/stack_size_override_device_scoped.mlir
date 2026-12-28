//===- stack_size_override_device_scoped.mlir ---------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// aiecc collects stack_size_override per aie.device. A DeviceOp is its own
// symbol table (IsolatedFromAbove), so two devices can declare one symbol name
// with different overrides. Both devices below link the same recursive kernel
// object under the name @recursive_touch, and the declaration of the first
// device carries the override. Under a module-wide override map, the
// @recursive_touch of the second device would inherit that override, and the
// unbounded recursion of the second device would go unreported.

// REQUIRES: peano
// RUN: rm -rf %t.d && mkdir -p %t.d
// RUN: clang++ --target=aie2p-none-unknown-elf -std=c++20 -O0 -DNDEBUG -ffunction-sections -fdata-sections -fstack-size-section -c %S/stack_size_recursive_kernel.cc -o %t.d/stack_size_recursive_kernel.o
// RUN: cd %t.d && not %aiecc %s 2>&1 | FileCheck %s

// CHECK: error: cannot determine this core's stack requirement: recursion detected: __start@0x{{[0-9A-Fa-f]+}} -> _main_init@0x{{[0-9A-Fa-f]+}} -> core_0_2@0x{{[0-9A-Fa-f]+}} -> recursive_touch@0x{{[0-9A-Fa-f]+}} -> recurse@0x{{[0-9A-Fa-f]+}} -> recurse@0x{{[0-9A-Fa-f]+}}
// CHECK-SAME: set stack_size_override

module {
  // This device overrides recursive_touch and builds.
  aie.device(npu2) @dev_overridden {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<512xi8>>

    func.func private @recursive_touch(memref<512xi8>) attributes {link_with = "stack_size_recursive_kernel.o", stack_size_override = 4096 : i32}

    %core_0_2 = aie.core(%tile_0_2) {
      %e = aie.objectfifo.acquire @of_out(Produce, 1) : memref<512xi8>
      func.call @recursive_touch(%e) : (memref<512xi8>) -> ()
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    } { stack_size = 8192 : i32 }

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

  // This device declares no override, so the recursion fails the build here.
  aie.device(npu2) @dev_plain {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<512xi8>>

    func.func private @recursive_touch(memref<512xi8>) attributes {link_with = "stack_size_recursive_kernel.o"}

    %core_0_2 = aie.core(%tile_0_2) {
      %e = aie.objectfifo.acquire @of_out(Produce, 1) : memref<512xi8>
      func.call @recursive_touch(%e) : (memref<512xi8>) -> ()
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%out : memref<512xi8>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c512 = arith.constant 512 : i64
      %mcpy_task_1 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<512xi8> offset = 0 len = 512) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
    }
  }
}
