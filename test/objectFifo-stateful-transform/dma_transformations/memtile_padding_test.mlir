//===- memtile_padding_test.mlir --------------------------------*- MLIR -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-objectFifo-stateful-transform --aie-objectFifo-unroll %s | FileCheck %s
    // CHECK-DAG:       %[[SHIM_TILE:.*]] = aie.tile(0, 0)
    // CHECK-DAG:       %[[MEM_TILE:.*]] = aie.tile(0, 1)
    // CHECK-DAG:       %[[COMP_TILE:.*]] = aie.tile(0, 2)
    // CHECK-DAG:   %[[OUT1_CONS_BUFF_0:.*]] = aie.buffer(%[[MEM_TILE]]) {sym_name = "objFifo_out1__cons__buf0"} : memref<64x64xi8>
    // CHECK-DAG:   %[[OUT1_CONS_BUFF_1:.*]] = aie.buffer(%[[MEM_TILE]]) {sym_name = "objFifo_out1__cons__buf1"} : memref<64x64xi8>
    // CHECK-DAG:   %[[OUT1_CONS_PROD_LOCK:.*]] = aie.lock(%[[MEM_TILE]]) {init = 2 : i32, sym_name = "objFifo_out1__cons__prodlock0"}
    // CHECK-DAG:   %[[OUT1_CONS_CONS_LOCK:.*]] = aie.lock(%[[MEM_TILE]]) {init = 0 : i32, sym_name = "objFifo_out1__cons__conslock0"}
    // CHECK-DAG:   %[[OUT1_BUFF_0:.*]] = aie.buffer(%[[COMP_TILE]]) {sym_name = "objFifo_out1__buf0"} : memref<64x64xi8>
    // CHECK-DAG:   %[[OUT1_BUFF_1:.*]] = aie.buffer(%[[COMP_TILE]]) {sym_name = "objFifo_out1__buf1"} : memref<64x64xi8>
    // CHECK-DAG:   %[[OUT1_PROD_LOCK:.*]] = aie.lock(%[[COMP_TILE]]) {init = 2 : i32, sym_name = "objFifo_out1__prodlock0"}
    // CHECK-DAG:   %[[OUT1_CONS_LOCK:.*]] = aie.lock(%[[COMP_TILE]]) {init = 0 : i32, sym_name = "objFifo_out1__conslock0"}
    // CHECK-DAG:   %[[IN1_CONS_BUFF_0:.*]] = aie.buffer(%[[COMP_TILE]]) {sym_name = "objFifo_in1__cons__buf0"} : memref<64x64xi8>
    // CHECK-DAG:   %[[IN1_CONS_BUFF_1:.*]] = aie.buffer(%[[COMP_TILE]]) {sym_name = "objFifo_in1__cons__buf1"} : memref<64x64xi8>
    // CHECK-DAG:   %[[IN1_CONS_PROD_LOCK:.*]] = aie.lock(%[[COMP_TILE]]) {init = 2 : i32, sym_name = "objFifo_in1__cons__prodlock0"}
    // CHECK-DAG:   %[[IN1_CONS_CONS_LOCK:.*]] = aie.lock(%[[COMP_TILE]]) {init = 0 : i32, sym_name = "objFifo_in1__cons__conslock0"}
    // CHECK-DAG:   %[[IN1_BUFF_0:.*]] = aie.buffer(%[[MEM_TILE]]) {sym_name = "objFifo_in1__buf0"} : memref<64x64xi8>
    // CHECK-DAG:   %[[IN1_BUFF_1:.*]] = aie.buffer(%[[MEM_TILE]]) {sym_name = "objFifo_in1__buf1"} : memref<64x64xi8>
    // CHECK-DAG:   %[[IN1_PROD_LOCK:.*]] = aie.lock(%[[MEM_TILE]]) {init = 2 : i32, sym_name = "objFifo_in1__prodlock0"}
    // CHECK-DAG:   %[[IN1_CONS_LOCK:.*]] = aie.lock(%[[MEM_TILE]]) {init = 0 : i32, sym_name = "objFifo_in1__conslock0"}
    // CHECK-DAG:   aie.flow(%[[SHIM_TILE]], DMA : 0, %[[MEM_TILE]], DMA : 1)
    // CHECK-DAG:   aie.flow(%[[MEM_TILE]], DMA : 1, %[[COMP_TILE]], DMA : 0)
    // CHECK-DAG:   aie.flow(%[[COMP_TILE]], DMA : 0, %[[MEM_TILE]], DMA : 0)
    // CHECK-DAG:   aie.flow(%[[MEM_TILE]], DMA : 0, %[[SHIM_TILE]], DMA : 0)
    // CHECK:       %core_0_2 = aie.core(%[[COMP_TILE]]) {
    // CHECK-DAG:         %c0 = arith.constant 0 : index
    // CHECK-DAG:         %c1 = arith.constant 1 : index
    // CHECK-DAG:         %c64 = arith.constant 64 : index
    // CHECK-DAG:         %c12_i8 = arith.constant 12 : i8
    // CHECK:         aie.use_lock(%[[IN1_CONS_CONS_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.use_lock(%[[OUT1_PROD_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         scf.for %arg0 = %c0 to %c64 step %c1 {
    // CHECK:           scf.for %arg1 = %c0 to %c64 step %c1 {
    // CHECK:             %0 = memref.load %[[IN1_CONS_BUFF_0]][%arg0, %arg1] : memref<64x64xi8>
    // CHECK:             %1 = arith.addi %0, %c12_i8 : i8
    // CHECK:             memref.store %1, %[[IN1_CONS_BUFF_0]][%arg0, %arg1] : memref<64x64xi8>
    // CHECK:           }
    // CHECK:         }
    // CHECK:         aie.use_lock(%[[IN1_CONS_PROD_LOCK]], Release, %{{.*}})
    // CHECK:         aie.use_lock(%[[OUT1_CONS_LOCK]], Release, %{{.*}})
    // CHECK:         aie.end
    // CHECK:       }
    // CHECK:       aie.runtime_sequence(%arg0: memref<64x64xi8>, %arg1: memref<32xi8>, %arg2: memref<64x64xi8>) {
    // CHECK:         %[[T0:.*]] = aiex.dma_configure_task_for @objFifo_in0__shim_alloc {
    // CHECK:           aie.dma_bd(%arg0 : memref<64x64xi8> offset = 0 sizes = [1, 64, 64] strides = [0, 64, 1]) {bd_id = 0 : i32}
    // CHECK:           aie.end
    // CHECK:         }
    // CHECK:         aiex.dma_start_task(%[[T0]])
    // CHECK:         %[[T1:.*]] = aiex.dma_configure_task_for @objFifo_out0__shim_alloc {
    // CHECK:           aie.dma_bd(%arg2 : memref<64x64xi8> offset = 0 sizes = [1, 64, 64] strides = [0, 64, 1]) {bd_id = 1 : i32}
    // CHECK:           aie.end
    // CHECK:         } {issue_token = true}
    // CHECK:         aiex.dma_start_task(%[[T1]])
    // CHECK:         aiex.dma_await_task(%[[T1]])
    // CHECK:         aiex.dma_free_task(%[[T0]])
    // CHECK:       }
    // CHECK-DAG:       aie.shim_dma_allocation @objFifo_in0__shim_alloc(%shim_noc_tile_0_0, MM2S, 0)
    // CHECK-DAG:       aie.shim_dma_allocation @objFifo_out0__shim_alloc(%shim_noc_tile_0_0, S2MM, 0)
    // CHECK:       %memtile_dma_0_1 = aie.memtile_dma(%[[MEM_TILE]]) {
    // CHECK:         %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb3)
    // CHECK:       ^bb1:
    // CHECK:         aie.use_lock(%[[OUT1_CONS_PROD_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[OUT1_CONS_BUFF_0]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[OUT1_CONS_CONS_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb2
    // CHECK:       ^bb2:
    // CHECK:         aie.use_lock(%[[OUT1_CONS_PROD_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[OUT1_CONS_BUFF_1]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[OUT1_CONS_CONS_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb1
    // CHECK:       ^bb3:
    // CHECK:         %1 = aie.dma_start(S2MM, 1, ^bb4, ^bb6)
    // CHECK:       ^bb4:
    // CHECK:         aie.use_lock(%[[IN1_PROD_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[IN1_BUFF_0]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[IN1_CONS_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb5
    // CHECK:       ^bb5:
    // CHECK:         aie.use_lock(%[[IN1_PROD_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[IN1_BUFF_1]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[IN1_CONS_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb4
    // CHECK:       ^bb6:
    // CHECK:         %2 = aie.dma_start(MM2S, 0, ^bb7, ^bb9)
    // CHECK:       ^bb7:
    // CHECK:         aie.use_lock(%[[OUT1_CONS_CONS_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[OUT1_CONS_BUFF_0]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[OUT1_CONS_PROD_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb8
    // CHECK:       ^bb8:
    // CHECK:         aie.use_lock(%[[OUT1_CONS_CONS_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[OUT1_CONS_BUFF_1]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[OUT1_CONS_PROD_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb7
    // CHECK:       ^bb9:
    // CHECK:         %3 = aie.dma_start(MM2S, 1, ^bb10, ^bb12)
    // CHECK:       ^bb10:
    // CHECK:         aie.use_lock(%[[IN1_CONS_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[IN1_BUFF_0]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[IN1_PROD_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb11
    // CHECK:       ^bb11:
    // CHECK:         aie.use_lock(%[[IN1_CONS_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[IN1_BUFF_1]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[IN1_PROD_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb10
    // CHECK:       ^bb12:
    // CHECK:         aie.end
    // CHECK:       }
    // CHECK:       %mem_0_2 = aie.mem(%[[COMP_TILE]]) {
    // CHECK:         %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb3)
    // CHECK:       ^bb1:
    // CHECK:         aie.use_lock(%[[IN1_CONS_PROD_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[IN1_CONS_BUFF_0]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[IN1_CONS_CONS_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb2
    // CHECK:       ^bb2:
    // CHECK:         aie.use_lock(%[[IN1_CONS_PROD_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[IN1_CONS_BUFF_1]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[IN1_CONS_CONS_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb1
    // CHECK:       ^bb3:
    // CHECK:         %1 = aie.dma_start(MM2S, 0, ^bb4, ^bb6)
    // CHECK:       ^bb4:
    // CHECK:         aie.use_lock(%[[OUT1_CONS_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[OUT1_BUFF_0]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[OUT1_PROD_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb5
    // CHECK:       ^bb5:
    // CHECK:         aie.use_lock(%[[OUT1_CONS_LOCK]], AcquireGreaterEqual, %{{.*}})
    // CHECK:         aie.dma_bd(%[[OUT1_BUFF_1]] : memref<64x64xi8> offset = {{.*}} len = {{.*}})
    // CHECK:         aie.use_lock(%[[OUT1_PROD_LOCK]], Release, %{{.*}})
    // CHECK:         aie.next_bd ^bb4
    // CHECK:       ^bb6:
    // CHECK:         aie.end
    // CHECK:       }

module {
  aie.device(npu1_1col) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_1 = aie.tile(0, 1)
    %tile_0_2 = aie.tile(0, 2)
    aie.objectfifo @objFifo_in0(%tile_0_0, {%tile_0_1}, 2 : i32) : !aie.objectfifo<memref<56x56xi8>>
    aie.objectfifo @objFifo_in1(%tile_0_1, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<64x64xi8>>
    aie.objectfifo.link [@objFifo_in0] -> [@objFifo_in1] ([] [])
    aie.objectfifo @objFifo_out1(%tile_0_2, {%tile_0_1}, 2 : i32) : !aie.objectfifo<memref<64x64xi8>>
    aie.objectfifo @objFifo_out0(%tile_0_1 dimensionsToStream [<size = 61, stride = 56>, <size = 56, stride = 1>], {%tile_0_0}, 2 : i32) {padDimensions = #aie<bd_pad_layout_array[<const_pad_before = 2, const_pad_after = 1>, <const_pad_before = 4, const_pad_after = 4>]>} : !aie.objectfifo<memref<64x64xi8>>
    aie.objectfifo.link [@objFifo_out1] -> [@objFifo_out0] ([] [])
    %core_0_2 = aie.core(%tile_0_2) {
      %elem = aie.objectfifo.acquire @objFifo_in1 (Consume, 1) : memref<64x64xi8>
      %subview1_obj0 = aie.objectfifo.acquire @objFifo_out1 (Produce, 1) : memref<64x64xi8>

      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c64 = arith.constant 64 : index
      %c12_i8 = arith.constant 12 : i8
      scf.for %arg1 = %c0 to %c64 step %c1 {
        scf.for %arg2 = %c0 to %c64 step %c1 {
          %0 = memref.load %elem[%arg1, %arg2] : memref<64x64xi8>
          %1 = arith.addi %0, %c12_i8 : i8
          memref.store %1, %elem[%arg1, %arg2] : memref<64x64xi8>
        }
      }
      aie.objectfifo.release @objFifo_in1 (Consume, 1)
      aie.objectfifo.release @objFifo_out1 (Produce, 1)
      aie.end
    }

    aie.runtime_sequence(%arg0: memref<64x64xi8>, %arg1: memref<32xi8>, %arg2: memref<64x64xi8>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @objFifo_in0 {
        aie.dma_bd(%arg0 : memref<64x64xi8> offset = 0 sizes = [1, 64, 64] strides = [0, 64, 1]) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @objFifo_out0 {
        aie.dma_bd(%arg2 : memref<64x64xi8> offset = 0 sizes = [1, 64, 64] strides = [0, 64, 1]) {bd_id = 1 : i32}
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_await_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_0)
    }
  }
}
