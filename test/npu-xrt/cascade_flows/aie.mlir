//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

module {
  aie.device(npu1_2col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t03 = aie.tile(0, 3)
    %t13 = aie.tile(1, 3)
    %t12 = aie.tile(1, 2)

    aie.cascade_flow(%t03, %t13)
    aie.cascade_flow(%t13, %t12)

    aie.objectfifo @objFifo_in0(%t00, {%t01}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @objFifo_in1(%t01, {%t03}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@objFifo_in0] -> [@objFifo_in1] ([] [])

    aie.objectfifo @objFifo_out1(%t12, {%t01}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @objFifo_out0(%t01, {%t00}, 1 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@objFifo_out1] -> [@objFifo_out0] ([] [])

    func.func private @extern_kernel1() -> () attributes {link_with = "kernel1.o"}
    func.func private @extern_kernel2() -> () attributes {link_with = "kernel2.o"}
    func.func private @extern_kernel3(%b: memref<64xi32>, %size: i32) -> () attributes {link_with = "kernel3.o"}

    %core02 = aie.core(%t03) {
      %subview0_obj0 = aie.objectfifo.acquire @objFifo_in1(Consume, 1) : memref<64xi32>

      func.call @extern_kernel1() : () -> ()

      aie.objectfifo.release @objFifo_in1(Consume, 1)

      aie.end
    }

    %core13 = aie.core(%t13) {
      func.call @extern_kernel2() : () -> ()

      aie.end
    }

    %core12 = aie.core(%t12) {
      %size = arith.constant 64 : i32

      %elem1 = aie.objectfifo.acquire @objFifo_out1(Produce, 1) : memref<64xi32>

      func.call @extern_kernel3(%elem1, %size) : (memref<64xi32>, i32) -> ()

      aie.objectfifo.release @objFifo_out1(Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%in : memref<64xi32>, %buf : memref<32xi32>, %out : memref<64xi32>) {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %c64 = arith.constant 64 : i64
      %mcpy_task_0 = aiex.dma_configure_task_for @objFifo_out0 {
        aie.dma_bd(%out : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @objFifo_in0 {
        aie.dma_bd(%in : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
