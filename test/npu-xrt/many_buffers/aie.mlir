//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// 16-host-buffer end-to-end test. Exercises host buffer arguments beyond the
// first 5 (XRT group_id 3..7), which the NPU firmware does not pre-translate
// into the AIE address space -- so their DDR address patches must fold in the
// translation offset (see AIETargetNPU.cpp). Eight core-free shim->memtile->
// shim passthrough lanes (2 per column across 4 columns) pass 8 independent
// in/out pairs = 16 host buffers, all in one runtime sequence.

module {
  aie.device(NPUDEVICE) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    %s1 = aie.tile(1, 0)
    %m1 = aie.tile(1, 1)
    %s2 = aie.tile(2, 0)
    %m2 = aie.tile(2, 1)
    %s3 = aie.tile(3, 0)
    %m3 = aie.tile(3, 1)
    aie.objectfifo @in0 (%s0, {%m0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out0(%m0, {%s0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in0] -> [@out0] ([] [])
    aie.objectfifo @in1 (%s0, {%m0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out1(%m0, {%s0}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in1] -> [@out1] ([] [])
    aie.objectfifo @in2 (%s1, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out2(%m1, {%s1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in2] -> [@out2] ([] [])
    aie.objectfifo @in3 (%s1, {%m1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out3(%m1, {%s1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in3] -> [@out3] ([] [])
    aie.objectfifo @in4 (%s2, {%m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out4(%m2, {%s2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in4] -> [@out4] ([] [])
    aie.objectfifo @in5 (%s2, {%m2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out5(%m2, {%s2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in5] -> [@out5] ([] [])
    aie.objectfifo @in6 (%s3, {%m3}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out6(%m3, {%s3}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in6] -> [@out6] ([] [])
    aie.objectfifo @in7 (%s3, {%m3}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out7(%m3, {%s3}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in7] -> [@out7] ([] [])
    aie.runtime_sequence(%in0: memref<64xi32>, %out0: memref<64xi32>, %in1: memref<64xi32>, %out1: memref<64xi32>, %in2: memref<64xi32>, %out2: memref<64xi32>, %in3: memref<64xi32>, %out3: memref<64xi32>, %in4: memref<64xi32>, %out4: memref<64xi32>, %in5: memref<64xi32>, %out5: memref<64xi32>, %in6: memref<64xi32>, %out6: memref<64xi32>, %in7: memref<64xi32>, %out7: memref<64xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%in0 : memref<64xi32> offset = 0 len = 64) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%out0 : memref<64xi32> offset = 0 len = 64) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%in1 : memref<64xi32> offset = 0 len = 64) {bd_id = 2 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%out1 : memref<64xi32> offset = 0 len = 64) {bd_id = 3 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      %mcpy_task_4 = aiex.dma_configure_task_for @in2 {
        aie.dma_bd(%in2 : memref<64xi32> offset = 0 len = 64) {bd_id = 4 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_4)
      aiex.dma_free_task(%mcpy_task_4)
      %mcpy_task_5 = aiex.dma_configure_task_for @out2 {
        aie.dma_bd(%out2 : memref<64xi32> offset = 0 len = 64) {bd_id = 5 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_5)
      %mcpy_task_6 = aiex.dma_configure_task_for @in3 {
        aie.dma_bd(%in3 : memref<64xi32> offset = 0 len = 64) {bd_id = 6 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_6)
      aiex.dma_free_task(%mcpy_task_6)
      %mcpy_task_7 = aiex.dma_configure_task_for @out3 {
        aie.dma_bd(%out3 : memref<64xi32> offset = 0 len = 64) {bd_id = 7 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_7)
      %mcpy_task_8 = aiex.dma_configure_task_for @in4 {
        aie.dma_bd(%in4 : memref<64xi32> offset = 0 len = 64) {bd_id = 8 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_8)
      aiex.dma_free_task(%mcpy_task_8)
      %mcpy_task_9 = aiex.dma_configure_task_for @out4 {
        aie.dma_bd(%out4 : memref<64xi32> offset = 0 len = 64) {bd_id = 9 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_9)
      %mcpy_task_10 = aiex.dma_configure_task_for @in5 {
        aie.dma_bd(%in5 : memref<64xi32> offset = 0 len = 64) {bd_id = 10 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_10)
      aiex.dma_free_task(%mcpy_task_10)
      %mcpy_task_11 = aiex.dma_configure_task_for @out5 {
        aie.dma_bd(%out5 : memref<64xi32> offset = 0 len = 64) {bd_id = 11 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_11)
      %mcpy_task_12 = aiex.dma_configure_task_for @in6 {
        aie.dma_bd(%in6 : memref<64xi32> offset = 0 len = 64) {bd_id = 12 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_12)
      aiex.dma_free_task(%mcpy_task_12)
      %mcpy_task_13 = aiex.dma_configure_task_for @out6 {
        aie.dma_bd(%out6 : memref<64xi32> offset = 0 len = 64) {bd_id = 13 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_13)
      %mcpy_task_14 = aiex.dma_configure_task_for @in7 {
        aie.dma_bd(%in7 : memref<64xi32> offset = 0 len = 64) {bd_id = 14 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_14)
      aiex.dma_free_task(%mcpy_task_14)
      %mcpy_task_15 = aiex.dma_configure_task_for @out7 {
        aie.dma_bd(%out7 : memref<64xi32> offset = 0 len = 64) {bd_id = 15 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_15)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_3)
      aiex.dma_await_task(%mcpy_task_5)
      aiex.dma_await_task(%mcpy_task_7)
      aiex.dma_await_task(%mcpy_task_9)
      aiex.dma_await_task(%mcpy_task_11)
      aiex.dma_await_task(%mcpy_task_13)
      aiex.dma_await_task(%mcpy_task_15)
    }
  }
}
