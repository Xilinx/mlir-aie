//===- aie.mlir ------------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

module {
  aie.device(NPUDEVICE) {
    %tile_0_0 = aie.tile(0, 0)
    %tile_1_0 = aie.tile(1, 0)
    %tile_2_0 = aie.tile(2, 0)
    %tile_0_1 = aie.tile(0, 1)
    %tile_1_1 = aie.tile(1, 1)
    %tile_2_1 = aie.tile(2, 1)
    %tile_0_2 = aie.tile(0, 2)
    %lock_1_1 = aie.lock(%tile_1_1, 1) {init = 1 : i32}
    %lock_1_1_0 = aie.lock(%tile_1_1, 0) {init = 0 : i32}
    %lock_0_1 = aie.lock(%tile_0_1, 1) {init = 1 : i32}
    %lock_0_1_1 = aie.lock(%tile_0_1, 0) {init = 0 : i32}
    %lock_2_1 = aie.lock(%tile_2_1, 1) {init = 1 : i32}
    %lock_2_1_2 = aie.lock(%tile_2_1, 0) {init = 0 : i32}
    %lock_0_2 = aie.lock(%tile_0_2, 5) {init = 1 : i32}
    %lock_0_2_3 = aie.lock(%tile_0_2, 4) {init = 0 : i32}
    %lock_0_2_4 = aie.lock(%tile_0_2, 3) {init = 1 : i32}
    %lock_0_2_5 = aie.lock(%tile_0_2, 2) {init = 0 : i32}
    %lock_0_2_6 = aie.lock(%tile_0_2, 1) {init = 1 : i32}
    %lock_0_2_7 = aie.lock(%tile_0_2, 0) {init = 0 : i32}
    %buf8 = aie.buffer(%tile_0_1) {sym_name = "buf8"} : memref<12xi32, 1 : i32>
    %buf7 = aie.buffer(%tile_0_1) {sym_name = "buf7"} : memref<5xi32, 1 : i32>
    %buf6 = aie.buffer(%tile_1_1) {sym_name = "buf6"} : memref<12xi32, 1 : i32>
    %buf5 = aie.buffer(%tile_2_1) {sym_name = "buf5"} : memref<9xi32, 1 : i32>
    %buf4 = aie.buffer(%tile_0_2) {sym_name = "buf4"} : memref<12xi32, 2 : i32>
    %buf3 = aie.buffer(%tile_0_2) {sym_name = "buf3"} : memref<5xi32, 2 : i32>
    %buf2 = aie.buffer(%tile_0_2) {sym_name = "buf2"} : memref<9xi32, 2 : i32>
    %buf1 = aie.buffer(%tile_0_2) {sym_name = "buf1"} : memref<12xi32, 2 : i32>
    %mem_0_2 = aie.mem(%tile_0_2) {
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:  // pred: ^bb0
      %c1_ul1 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_4, AcquireGreaterEqual, %c1_ul1)
      aie.dma_bd(%buf3 : memref<5xi32, 2 : i32> offset = 0 len = 5)
      %c1_ul2 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_5, Release, %c1_ul2)
      aie.next_bd ^bb4
    ^bb2:  // pred: ^bb0
      %1 = aie.dma_start(S2MM, 0, ^bb3, ^bb7, repeat_count = 7)
    ^bb3:  // pred: ^bb2
      %c1_ul3 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_4, AcquireGreaterEqual, %c1_ul3)
      aie.dma_bd(%buf4 : memref<12xi32, 2 : i32> offset = 0 len = 12)
      %c1_ul4 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_5, Release, %c1_ul4)
      aie.next_bd ^bb4
    ^bb4:  // 3 preds: ^bb1, ^bb3, ^bb5
      aie.end
    ^bb5:  // pred: ^bb7
      %2 = aie.dma_start(S2MM, 1, ^bb6, ^bb4, repeat_count = 1)
    ^bb6:  // 2 preds: ^bb5, ^bb6
      %c1_ul5 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2, AcquireGreaterEqual, %c1_ul5)
      aie.dma_bd(%buf1 : memref<12xi32, 2 : i32> offset = 0 len = 12)
      %c1_ul6 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_3, Release, %c1_ul6)
      aie.next_bd ^bb6
    ^bb7:  // pred: ^bb2
      %3 = aie.dma_start(MM2S, 0, ^bb8, ^bb5, repeat_count = 1)
    ^bb8:  // 2 preds: ^bb7, ^bb8
      %c1_ul7 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_7, AcquireGreaterEqual, %c1_ul7)
      aie.dma_bd(%buf2 : memref<9xi32, 2 : i32> offset = 0 len = 9)
      %c1_ul8 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_6, Release, %c1_ul8)
      aie.next_bd ^bb8
    }
    %core_0_2 = aie.core(%tile_0_2) {
      %c0_i32 = arith.constant 0 : i32
      %c12 = arith.constant 12 : index
      %c9 = arith.constant 9 : index
      %c5 = arith.constant 5 : index
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      cf.br ^bb1
    ^bb1:  // 2 preds: ^bb0, ^bb1
      %c1_ul9 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_6, AcquireGreaterEqual, %c1_ul9)
      scf.for %arg0 = %c0 to %c9 step %c1 {
        memref.store %c0_i32, %buf2[%arg0] : memref<9xi32, 2 : i32>
      }
      %c1_ul10 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_5, AcquireGreaterEqual, %c1_ul10)
      scf.for %arg0 = %c0 to %c5 step %c1 {
        %0 = memref.load %buf2[%c0] : memref<9xi32, 2 : i32>
        %1 = memref.load %buf3[%arg0] : memref<5xi32, 2 : i32>
        %2 = arith.addi %0, %1 : i32
        memref.store %2, %buf2[%c0] : memref<9xi32, 2 : i32>
      }
      %c1_ul11 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_4, Release, %c1_ul11)
      scf.for %arg0 = %c1 to %c9 step %c1 {
        %c1_ul12 = arith.constant 1 : i32
        aie.use_lock(%lock_0_2_5, AcquireGreaterEqual, %c1_ul12)
        %c1_ul13 = arith.constant 1 : i32
        aie.use_lock(%lock_0_2_3, AcquireGreaterEqual, %c1_ul13)
        scf.for %arg1 = %c0 to %c12 step %c1 {
          %0 = memref.load %buf4[%arg1] : memref<12xi32, 2 : i32>
          %1 = memref.load %buf1[%arg1] : memref<12xi32, 2 : i32>
          %2 = memref.load %buf2[%arg0] : memref<9xi32, 2 : i32>
          %3 = arith.addi %0, %1 : i32
          %4 = arith.addi %3, %2 : i32
          memref.store %4, %buf2[%arg0] : memref<9xi32, 2 : i32>
        }
        %c1_ul14 = arith.constant 1 : i32
        aie.use_lock(%lock_0_2, Release, %c1_ul14)
        %c1_ul15 = arith.constant 1 : i32
        aie.use_lock(%lock_0_2_4, Release, %c1_ul15)
      }
      %c1_ul16 = arith.constant 1 : i32
      aie.use_lock(%lock_0_2_7, Release, %c1_ul16)
      cf.br ^bb1
    }
    aie.flow(%tile_0_0, DMA : 0, %tile_0_1, DMA : 0)
    aie.flow(%tile_1_0, DMA : 0, %tile_1_1, DMA : 0)
    aie.flow(%tile_2_1, DMA : 0, %tile_2_0, DMA : 0)
    aie.flow(%tile_0_1, DMA : 0, %tile_0_2, DMA : 0)
    aie.flow(%tile_1_1, DMA : 0, %tile_0_2, DMA : 1)
    aie.flow(%tile_0_2, DMA : 0, %tile_2_1, DMA : 0)
    %memtile_dma_2_1 = aie.memtile_dma(%tile_2_1) {
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb3, repeat_count = 1)
    ^bb1:  // 2 preds: ^bb0, ^bb1
      %c1_ul17 = arith.constant 1 : i32
      aie.use_lock(%lock_2_1, AcquireGreaterEqual, %c1_ul17)
      aie.dma_bd(%buf5 : memref<9xi32, 1 : i32> offset = 0 len = 9)
      %c1_ul18 = arith.constant 1 : i32
      aie.use_lock(%lock_2_1_2, Release, %c1_ul18)
      aie.next_bd ^bb1
    ^bb2:  // pred: ^bb3
      aie.end
    ^bb3:  // pred: ^bb0
      %1 = aie.dma_start(MM2S, 0, ^bb4, ^bb2, repeat_count = 1)
    ^bb4:  // 2 preds: ^bb3, ^bb4
      %c1_ul19 = arith.constant 1 : i32
      aie.use_lock(%lock_2_1_2, AcquireGreaterEqual, %c1_ul19)
      aie.dma_bd(%buf5 : memref<9xi32, 1 : i32> offset = 0 len = 9)
      %c1_ul20 = arith.constant 1 : i32
      aie.use_lock(%lock_2_1, Release, %c1_ul20)
      aie.next_bd ^bb4
    }
    %memtile_dma_0_1 = aie.memtile_dma(%tile_0_1) {
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb2)
    ^bb1:  // pred: ^bb0
      %c1_ul21 = arith.constant 1 : i32
      aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_ul21)
      aie.dma_bd(%buf7 : memref<5xi32, 1 : i32> offset = 0 len = 5)
      %c1_ul22 = arith.constant 1 : i32
      aie.use_lock(%lock_0_1_1, Release, %c1_ul22)
      aie.next_bd ^bb4
    ^bb2:  // pred: ^bb0
      %1 = aie.dma_start(S2MM, 0, ^bb3, ^bb5, repeat_count = 7)
    ^bb3:  // pred: ^bb2
      %c1_ul23 = arith.constant 1 : i32
      aie.use_lock(%lock_0_1, AcquireGreaterEqual, %c1_ul23)
      aie.dma_bd(%buf8 : memref<12xi32, 1 : i32> offset = 0 len = 12)
      %c1_ul24 = arith.constant 1 : i32
      aie.use_lock(%lock_0_1_1, Release, %c1_ul24)
      aie.next_bd ^bb4
    ^bb4:  // 5 preds: ^bb1, ^bb3, ^bb6, ^bb7, ^bb8
      aie.end
    ^bb5:  // pred: ^bb2
      %2 = aie.dma_start(MM2S, 0, ^bb6, ^bb7)
    ^bb6:  // pred: ^bb5
      %c1_ul25 = arith.constant 1 : i32
      aie.use_lock(%lock_0_1_1, AcquireGreaterEqual, %c1_ul25)
      aie.dma_bd(%buf7 : memref<5xi32, 1 : i32> offset = 0 len = 5)
      %c1_ul26 = arith.constant 1 : i32
      aie.use_lock(%lock_0_1, Release, %c1_ul26)
      aie.next_bd ^bb4
    ^bb7:  // pred: ^bb5
      %3 = aie.dma_start(MM2S, 0, ^bb8, ^bb4, repeat_count = 7)
    ^bb8:  // pred: ^bb7
      %c1_ul27 = arith.constant 1 : i32
      aie.use_lock(%lock_0_1_1, AcquireGreaterEqual, %c1_ul27)
      aie.dma_bd(%buf8 : memref<12xi32, 1 : i32> offset = 0 len = 12)
      %c1_ul28 = arith.constant 1 : i32
      aie.use_lock(%lock_0_1, Release, %c1_ul28)
      aie.next_bd ^bb4
    }
    %memtile_dma_1_1 = aie.memtile_dma(%tile_1_1) {
      %0 = aie.dma_start(S2MM, 0, ^bb1, ^bb3, repeat_count = 1)
    ^bb1:  // 2 preds: ^bb0, ^bb1
      %c1_ul29 = arith.constant 1 : i32
      aie.use_lock(%lock_1_1, AcquireGreaterEqual, %c1_ul29)
      aie.dma_bd(%buf6 : memref<12xi32, 1 : i32> offset = 0 len = 12)
      %c1_ul30 = arith.constant 1 : i32
      aie.use_lock(%lock_1_1_0, Release, %c1_ul30)
      aie.next_bd ^bb1
    ^bb2:  // pred: ^bb3
      aie.end
    ^bb3:  // pred: ^bb0
      %1 = aie.dma_start(MM2S, 0, ^bb4, ^bb2, repeat_count = 1)
    ^bb4:  // 2 preds: ^bb3, ^bb4
      %c1_ul31 = arith.constant 1 : i32
      aie.use_lock(%lock_1_1_0, AcquireGreaterEqual, %c1_ul31)
      aie.dma_bd(%buf6 : memref<12xi32, 1 : i32> offset = 0 len = 12)
      %c1_ul32 = arith.constant 1 : i32
      aie.use_lock(%lock_1_1, Release, %c1_ul32)
      aie.next_bd ^bb4
    }
    aie.shim_dma_allocation @airMemcpyId12 (%tile_2_0, S2MM, 0)
    aie.shim_dma_allocation @airMemcpyId4 (%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @airMemcpyId5 (%tile_1_0, MM2S, 0)
    aie.runtime_sequence @six(%arg0: memref<5xi32>, %arg1: memref<96xi32>, %arg2: memref<96xi32>, %arg3: memref<9xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @airMemcpyId4 {
        aie.dma_bd(%arg0 : memref<5xi32> offset = 0 len = 5)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %mcpy_task_1 = aiex.dma_configure_task_for @airMemcpyId4 {
        aie.dma_bd(%arg1 : memref<96xi32> offset = 0 len = 96)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      %mcpy_task_2 = aiex.dma_configure_task_for @airMemcpyId5 {
        aie.dma_bd(%arg2 : memref<96xi32> offset = 0 len = 96)
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      %mcpy_task_3 = aiex.dma_configure_task_for @airMemcpyId12 {
        aie.dma_bd(%arg3 : memref<9xi32> offset = 0 len = 9)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%mcpy_task_3)
      %cst_npu_0 = arith.constant 2 : i32
      %cst_npu_1 = arith.constant 0 : i32
      %cst_npu_2 = arith.constant 0 : i32
      %cst_npu_3 = arith.constant 0 : i32
      %cst_npu_4 = arith.constant 1 : i32
      %cst_npu_5 = arith.constant 1 : i32
      aiex.npu.sync(%cst_npu_0, %cst_npu_1, %cst_npu_2, %cst_npu_3, %cst_npu_4, %cst_npu_5) : i32, i32, i32, i32, i32, i32
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_3)
    }
  }
}
