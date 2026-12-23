//===- cpp_multi_link_with.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Test that one core calling two func.func declarations each with a distinct
// link_with attribute produces two INPUT() lines in the ldscript and two
// _include _file lines in the BCF.

// RUN: aie-opt --aie-assign-core-link-files %s | FileCheck %s --check-prefix=OPT
// RUN: aie-opt --aie-assign-core-link-files %s | aie-translate --aie-generate-ldscript --tilecol=0 --tilerow=2 | FileCheck %s --check-prefix=LDSCRIPT
// RUN: aie-opt --aie-assign-core-link-files %s | aie-translate --aie-generate-bcf --tilecol=0 --tilerow=2 | FileCheck %s --check-prefix=BCF

// OPT: link_files = ["kernelA.o", "kernelB.o"]

// LDSCRIPT: INPUT(kernelA.o)
// LDSCRIPT: INPUT(kernelB.o)

// BCF: _include _file kernelA.o
// BCF: _include _file kernelB.o

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_2 = aie.tile(0, 2)

    aie.objectfifo @of_in(%tile_0_0, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @of_out(%tile_0_2, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    func.func private @kernelA(memref<16xi32>) attributes {link_with = "kernelA.o"}
    func.func private @kernelB(memref<16xi32>) attributes {link_with = "kernelB.o"}

    %core_0_2 = aie.core(%tile_0_2) {
      %elem_in = aie.objectfifo.acquire @of_in(Consume, 1) : memref<16xi32>

      %elem_out = aie.objectfifo.acquire @of_out(Produce, 1) : memref<16xi32>

      func.call @kernelA(%elem_in) : (memref<16xi32>) -> ()
      func.call @kernelB(%elem_out) : (memref<16xi32>) -> ()

      aie.objectfifo.release @of_in(Consume, 1)
      aie.objectfifo.release @of_out(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%in : memref<16xi32>, %out : memref<16xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c16 = arith.constant 16 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%out : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
