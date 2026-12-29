//===- aie2.mlir -----------------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2024 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

module {
    aie.device(NPUDEVICE) @base {
    %tile_0_0 = aie.tile(0, 0)
    %tile_1_0 = aie.tile(1, 0)
    %tile_2_0 = aie.tile(2, 0)
    %tile_3_0 = aie.tile(3, 0)
    %tile_0_1 = aie.tile(0, 1)
    %tile_1_1 = aie.tile(1, 1)
    %tile_2_1 = aie.tile(2, 1)
    %tile_3_1 = aie.tile(3, 1)
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_2 = aie.tile(1, 2)
    %tile_2_2 = aie.tile(2, 2)
    %tile_3_2 = aie.tile(3, 2)
  }
  aie.device(NPUDEVICE) @main {
    %tile_0_0 = aie.tile(0, 0)
    %tile_1_0 = aie.tile(1, 0)
    %tile_2_0 = aie.tile(2, 0)
    %tile_3_0 = aie.tile(3, 0)
    %tile_0_1 = aie.tile(0, 1)
    %tile_1_1 = aie.tile(1, 1)
    %tile_2_1 = aie.tile(2, 1)
    %tile_3_1 = aie.tile(3, 1)
    %tile_0_2 = aie.tile(0, 2)
    %tile_1_2 = aie.tile(1, 2)
    %tile_2_2 = aie.tile(2, 2)
    %tile_3_2 = aie.tile(3, 2)

    // Tile 0, 2 buffers and locks

    %tile_0_2_buff_0 = aie.buffer(%tile_0_2) {sym_name = "tile_0_2_buff_0"} : memref<64x64xi8>
    %tile_0_2_buff_1 = aie.buffer(%tile_0_2) {sym_name = "tile_0_2_buff_1"} : memref<64x64xi8>

    %tile_0_2_lock_0 = aie.lock(%tile_0_2, 0) {init = 1 : i32, sym_name = "tile_0_2_lock_0"}
    %tile_0_2_lock_1 = aie.lock(%tile_0_2, 1) {init = 0 : i32, sym_name = "tile_0_2_lock_1"}
    %tile_0_2_lock_2 = aie.lock(%tile_0_2, 2) {init = 0 : i32, sym_name = "tile_0_2_lock_2"}
    %tile_0_2_lock_3 = aie.lock(%tile_0_2, 3) {init = 1 : i32, sym_name = "tile_0_2_lock_3"}

    // Tile 1, 2 buffers and locks

    %tile_1_2_buff_0 = aie.buffer(%tile_1_2) {sym_name = "tile_1_2_buff_0"} : memref<64x64xi8>
    %tile_1_2_buff_1 = aie.buffer(%tile_1_2) {sym_name = "tile_1_2_buff_1"} : memref<64x64xi8>

    %tile_1_2_lock_0 = aie.lock(%tile_1_2, 0) {init = 1 : i32, sym_name = "tile_1_2_lock_0"}
    %tile_1_2_lock_1 = aie.lock(%tile_1_2, 1) {init = 0 : i32, sym_name = "tile_1_2_lock_1"}
    %tile_1_2_lock_2 = aie.lock(%tile_1_2, 2) {init = 0 : i32, sym_name = "tile_1_2_lock_2"}
    %tile_1_2_lock_3 = aie.lock(%tile_1_2, 3) {init = 1 : i32, sym_name = "tile_1_2_lock_3"}

    // Tile 2, 2 buffers and locks

    %tile_2_2_buff_0 = aie.buffer(%tile_2_2) {sym_name = "tile_2_2_buff_0"} : memref<64x64xi8>
    %tile_2_2_buff_1 = aie.buffer(%tile_2_2) {sym_name = "tile_2_2_buff_1"} : memref<64x64xi8>

    %tile_2_2_lock_0 = aie.lock(%tile_2_2, 0) {init = 1 : i32, sym_name = "tile_2_2_lock_0"}
    %tile_2_2_lock_1 = aie.lock(%tile_2_2, 1) {init = 0 : i32, sym_name = "tile_2_2_lock_1"}
    %tile_2_2_lock_2 = aie.lock(%tile_2_2, 2) {init = 0 : i32, sym_name = "tile_2_2_lock_2"}
    %tile_2_2_lock_3 = aie.lock(%tile_2_2, 3) {init = 1 : i32, sym_name = "tile_2_2_lock_3"}

    // Tile 3, 2 buffers and locks

    %tile_3_2_buff_0 = aie.buffer(%tile_3_2) {sym_name = "tile_3_2_buff_0"} : memref<64x64xi8>
    %tile_3_2_buff_1 = aie.buffer(%tile_3_2) {sym_name = "tile_3_2_buff_1"} : memref<64x64xi8>

    %tile_3_2_lock_0 = aie.lock(%tile_3_2, 0) {init = 1 : i32, sym_name = "tile_3_2_lock_0"}
    %tile_3_2_lock_1 = aie.lock(%tile_3_2, 1) {init = 0 : i32, sym_name = "tile_3_2_lock_1"}
    %tile_3_2_lock_2 = aie.lock(%tile_3_2, 2) {init = 0 : i32, sym_name = "tile_3_2_lock_2"}
    %tile_3_2_lock_3 = aie.lock(%tile_3_2, 3) {init = 1 : i32, sym_name = "tile_3_2_lock_3"}

    aie.flow(%tile_0_2, DMA : 0, %tile_0_0, DMA : 0)
    aie.flow(%tile_1_2, DMA : 0, %tile_1_0, DMA : 0)
    aie.flow(%tile_2_2, DMA : 0, %tile_2_0, DMA : 0)
    aie.flow(%tile_3_2, DMA : 0, %tile_3_0, DMA : 0)

    aie.packet_flow(1) {
      aie.packet_source<%tile_0_0, DMA : 0>
      aie.packet_dest<%tile_0_2, DMA : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%tile_1_0, DMA : 0>
      aie.packet_dest<%tile_1_2, DMA : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%tile_2_0, DMA : 0>
      aie.packet_dest<%tile_2_2, DMA : 0>
    }
    aie.packet_flow(1) {
      aie.packet_source<%tile_3_0, DMA : 0>
      aie.packet_dest<%tile_3_2, DMA : 0>
    }

    // Tile 0, 2 core and dma
    %core_0_2 = aie.core(%tile_0_2) {
      %c8 = arith.constant 8 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c12_i8 = arith.constant 12 : i8
      %c2 = arith.constant 2 : index
      %c64 = arith.constant 64 : index
      %c1_ul0 = arith.constant 1 : i32
      aie.use_lock(%tile_0_2_lock_3, AcquireGreaterEqual, %c1_ul0)
      %c1_ul1 = arith.constant 1 : i32
      aie.use_lock(%tile_0_2_lock_1, AcquireGreaterEqual, %c1_ul1)
      scf.for %arg1 = %c0 to %c64 step %c1 {
        scf.for %arg2 = %c0 to %c64 step %c1 {
          %0 = memref.load %tile_0_2_buff_0[%arg1, %arg2] : memref<64x64xi8>
          %1 = arith.addi %0, %c12_i8 : i8
          memref.store %1, %tile_0_2_buff_1[%arg1, %arg2] : memref<64x64xi8>
        }
      }
      %c1_ul2 = arith.constant 1 : i32
      aie.use_lock(%tile_0_2_lock_0, Release, %c1_ul2)
      %c1_ul3 = arith.constant 1 : i32
      aie.use_lock(%tile_0_2_lock_2, Release, %c1_ul3)
      aie.end
    }

    %mem_0_2 = aie.mem(%tile_0_2) {
      %0 = aie.dma(S2MM, 0) [{
        %c1_ul4 = arith.constant 1 : i32
        aie.use_lock(%tile_0_2_lock_0, AcquireGreaterEqual, %c1_ul4)
        aie.dma_bd(%tile_0_2_buff_0 : memref<64x64xi8>)
        %c1_ul5 = arith.constant 1 : i32
        aie.use_lock(%tile_0_2_lock_1, Release, %c1_ul5)
      }]
      %1 = aie.dma(MM2S, 0) [{
        %c1_ul6 = arith.constant 1 : i32
        aie.use_lock(%tile_0_2_lock_2, AcquireGreaterEqual, %c1_ul6)
        aie.dma_bd(%tile_0_2_buff_1 : memref<64x64xi8>)
        %c1_ul7 = arith.constant 1 : i32
        aie.use_lock(%tile_0_2_lock_3, Release, %c1_ul7)
      }]
      aie.end
    }

    // Tile 1, 2 core and dma
    %core_1_2 = aie.core(%tile_1_2) {
      %c8 = arith.constant 8 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c13_i8 = arith.constant 13 : i8
      %c2 = arith.constant 2 : index
      %c64 = arith.constant 64 : index
      %c1_ul8 = arith.constant 1 : i32
      aie.use_lock(%tile_1_2_lock_3, AcquireGreaterEqual, %c1_ul8)
      %c1_ul9 = arith.constant 1 : i32
      aie.use_lock(%tile_1_2_lock_1, AcquireGreaterEqual, %c1_ul9)
      scf.for %arg1 = %c0 to %c64 step %c1 {
        scf.for %arg2 = %c0 to %c64 step %c1 {
          %0 = memref.load %tile_1_2_buff_0[%arg1, %arg2] : memref<64x64xi8>
          %1 = arith.addi %0, %c13_i8 : i8
          memref.store %1, %tile_1_2_buff_1[%arg1, %arg2] : memref<64x64xi8>
        }
      }
      %c1_ul10 = arith.constant 1 : i32
      aie.use_lock(%tile_1_2_lock_0, Release, %c1_ul10)
      %c1_ul11 = arith.constant 1 : i32
      aie.use_lock(%tile_1_2_lock_2, Release, %c1_ul11)
      aie.end
    }

    %mem_1_2 = aie.mem(%tile_1_2) {
      %0 = aie.dma(S2MM, 0) [{
        %c1_ul12 = arith.constant 1 : i32
        aie.use_lock(%tile_1_2_lock_0, AcquireGreaterEqual, %c1_ul12)
        aie.dma_bd(%tile_1_2_buff_0 : memref<64x64xi8>)
        %c1_ul13 = arith.constant 1 : i32
        aie.use_lock(%tile_1_2_lock_1, Release, %c1_ul13)
      }]
      %1 = aie.dma(MM2S, 0) [{
        %c1_ul14 = arith.constant 1 : i32
        aie.use_lock(%tile_1_2_lock_2, AcquireGreaterEqual, %c1_ul14)
        aie.dma_bd(%tile_1_2_buff_1 : memref<64x64xi8>)
        %c1_ul15 = arith.constant 1 : i32
        aie.use_lock(%tile_1_2_lock_3, Release, %c1_ul15)
      }]
      aie.end
    }

    // Tile 2, 2 core and dma
    %core_2_2 = aie.core(%tile_2_2) {
      %c8 = arith.constant 8 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c14_i8 = arith.constant 14 : i8
      %c2 = arith.constant 2 : index
      %c64 = arith.constant 64 : index
      %c1_ul16 = arith.constant 1 : i32
      aie.use_lock(%tile_2_2_lock_3, AcquireGreaterEqual, %c1_ul16)
      %c1_ul17 = arith.constant 1 : i32
      aie.use_lock(%tile_2_2_lock_1, AcquireGreaterEqual, %c1_ul17)
      scf.for %arg1 = %c0 to %c64 step %c1 {
        scf.for %arg2 = %c0 to %c64 step %c1 {
          %0 = memref.load %tile_2_2_buff_0[%arg1, %arg2] : memref<64x64xi8>
          %1 = arith.addi %0, %c14_i8 : i8
          memref.store %1, %tile_2_2_buff_1[%arg1, %arg2] : memref<64x64xi8>
        }
      }
      %c1_ul18 = arith.constant 1 : i32
      aie.use_lock(%tile_2_2_lock_0, Release, %c1_ul18)
      %c1_ul19 = arith.constant 1 : i32
      aie.use_lock(%tile_2_2_lock_2, Release, %c1_ul19)
      aie.end
    }

    %mem_2_2 = aie.mem(%tile_2_2) {
      %0 = aie.dma(S2MM, 0) [{
        %c1_ul20 = arith.constant 1 : i32
        aie.use_lock(%tile_2_2_lock_0, AcquireGreaterEqual, %c1_ul20)
        aie.dma_bd(%tile_2_2_buff_0 : memref<64x64xi8>)
        %c1_ul21 = arith.constant 1 : i32
        aie.use_lock(%tile_2_2_lock_1, Release, %c1_ul21)
      }]
      %1 = aie.dma(MM2S, 0) [{
        %c1_ul22 = arith.constant 1 : i32
        aie.use_lock(%tile_2_2_lock_2, AcquireGreaterEqual, %c1_ul22)
        aie.dma_bd(%tile_2_2_buff_1 : memref<64x64xi8>)
        %c1_ul23 = arith.constant 1 : i32
        aie.use_lock(%tile_2_2_lock_3, Release, %c1_ul23)
      }]
      aie.end
    }

    // Tile 3, 2 core and dma
    %core_3_2 = aie.core(%tile_3_2) {
      %c8 = arith.constant 8 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c15_i8 = arith.constant 15 : i8
      %c2 = arith.constant 2 : index
      %c64 = arith.constant 64 : index
      %c1_ul24 = arith.constant 1 : i32
      aie.use_lock(%tile_3_2_lock_3, AcquireGreaterEqual, %c1_ul24)
      %c1_ul25 = arith.constant 1 : i32
      aie.use_lock(%tile_3_2_lock_1, AcquireGreaterEqual, %c1_ul25)
      scf.for %arg1 = %c0 to %c64 step %c1 {
        scf.for %arg2 = %c0 to %c64 step %c1 {
          %0 = memref.load %tile_3_2_buff_0[%arg1, %arg2] : memref<64x64xi8>
          %1 = arith.addi %0, %c15_i8 : i8
          memref.store %1, %tile_3_2_buff_1[%arg1, %arg2] : memref<64x64xi8>
        }
      }
      %c1_ul26 = arith.constant 1 : i32
      aie.use_lock(%tile_3_2_lock_0, Release, %c1_ul26)
      %c1_ul27 = arith.constant 1 : i32
      aie.use_lock(%tile_3_2_lock_2, Release, %c1_ul27)
      aie.end
    }

    %mem_3_2 = aie.mem(%tile_3_2) {
      %0 = aie.dma(S2MM, 0) [{
        %c1_ul28 = arith.constant 1 : i32
        aie.use_lock(%tile_3_2_lock_0, AcquireGreaterEqual, %c1_ul28)
        aie.dma_bd(%tile_3_2_buff_0 : memref<64x64xi8>)
        %c1_ul29 = arith.constant 1 : i32
        aie.use_lock(%tile_3_2_lock_1, Release, %c1_ul29)
      }]
      %1 = aie.dma(MM2S, 0) [{
        %c1_ul30 = arith.constant 1 : i32
        aie.use_lock(%tile_3_2_lock_2, AcquireGreaterEqual, %c1_ul30)
        aie.dma_bd(%tile_3_2_buff_1 : memref<64x64xi8>)
        %c1_ul31 = arith.constant 1 : i32
        aie.use_lock(%tile_3_2_lock_3, Release, %c1_ul31)
      }]
      aie.end
    }

    aie.shim_dma_allocation @shim_in_0 (%tile_0_0, MM2S, 0)
    aie.shim_dma_allocation @shim_in_1 (%tile_1_0, MM2S, 0)
    aie.shim_dma_allocation @shim_in_2 (%tile_2_0, MM2S, 0)
    aie.shim_dma_allocation @shim_in_3 (%tile_3_0, MM2S, 0)
    aie.shim_dma_allocation @shim_out_0 (%tile_0_0, S2MM, 0)
    aie.shim_dma_allocation @shim_out_1 (%tile_1_0, S2MM, 0)
    aie.shim_dma_allocation @shim_out_2 (%tile_2_0, S2MM, 0)
    aie.shim_dma_allocation @shim_out_3 (%tile_3_0, S2MM, 0)

    aie.runtime_sequence @run(%arg0: memref<4x64x64xi8>, %arg1: memref<4x64x64xi8>) {
      %c0_i64 = arith.constant 0 : i64
      %c1_i64 = arith.constant 1 : i64
      %c2_i64 = arith.constant 2 : i64
      %c3_i64 = arith.constant 3 : i64
      %c4_i64 = arith.constant 4 : i64
      %c4096_i64 = arith.constant 4096 : i64
      %c64_i64 = arith.constant 64 : i64
      aiex.configure @main {
        %mcpy_task_0 = aiex.dma_configure_task_for @shim_in_0 {
          aie.dma_bd(%arg0 : memref<4x64x64xi8> offset = 0 len = 4096 sizes = [1, 64, 64] strides = [4096, 64, 1]) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
          aie.end
        }
        aiex.dma_start_task(%mcpy_task_0)
        %mcpy_task_1 = aiex.dma_configure_task_for @shim_in_1 {
          aie.dma_bd(%arg0 : memref<4x64x64xi8> offset = 4096 len = 4096 sizes = [1, 64, 64] strides = [4096, 64, 1]) {bd_id = 1 : i32, packet = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
          aie.end
        }
        aiex.dma_start_task(%mcpy_task_1)
        %mcpy_task_2 = aiex.dma_configure_task_for @shim_in_2 {
          aie.dma_bd(%arg0 : memref<4x64x64xi8> offset = 8192 len = 4096 sizes = [1, 64, 64] strides = [4096, 64, 1]) {bd_id = 2 : i32, packet = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
          aie.end
        }
        aiex.dma_start_task(%mcpy_task_2)
        %mcpy_task_3 = aiex.dma_configure_task_for @shim_in_3 {
          aie.dma_bd(%arg0 : memref<4x64x64xi8> offset = 12288 len = 4096 sizes = [1, 64, 64] strides = [4096, 64, 1]) {bd_id = 3 : i32, packet = #aie.packet_info<pkt_type = 0, pkt_id = 1>}
          aie.end
        }
        aiex.dma_start_task(%mcpy_task_3)

        %mcpy_task_4 = aiex.dma_configure_task_for @shim_out_0 {
          aie.dma_bd(%arg1 : memref<4x64x64xi8> offset = 0 len = 4096 sizes = [1, 64, 64] strides = [4096, 64, 1]) {bd_id = 4 : i32}
          aie.end
        } {issue_token = true}
        aiex.dma_start_task(%mcpy_task_4)
        %mcpy_task_5 = aiex.dma_configure_task_for @shim_out_1 {
          aie.dma_bd(%arg1 : memref<4x64x64xi8> offset = 4096 len = 4096 sizes = [1, 64, 64] strides = [4096, 64, 1]) {bd_id = 5 : i32}
          aie.end
        } {issue_token = true}
        aiex.dma_start_task(%mcpy_task_5)
        %mcpy_task_6 = aiex.dma_configure_task_for @shim_out_2 {
          aie.dma_bd(%arg1 : memref<4x64x64xi8> offset = 8192 len = 4096 sizes = [1, 64, 64] strides = [4096, 64, 1]) {bd_id = 6 : i32}
          aie.end
        } {issue_token = true}
        aiex.dma_start_task(%mcpy_task_6)
        %mcpy_task_7 = aiex.dma_configure_task_for @shim_out_3 {
          aie.dma_bd(%arg1 : memref<4x64x64xi8> offset = 12288 len = 4096 sizes = [1, 64, 64] strides = [4096, 64, 1]) {bd_id = 7 : i32}
          aie.end
        } {issue_token = true}
        aiex.dma_start_task(%mcpy_task_7)
        aiex.dma_await_task(%mcpy_task_4)
        aiex.dma_await_task(%mcpy_task_5)
        aiex.dma_await_task(%mcpy_task_6)
        aiex.dma_await_task(%mcpy_task_7)
        aiex.dma_free_task(%mcpy_task_0)
        aiex.dma_free_task(%mcpy_task_1)
        aiex.dma_free_task(%mcpy_task_2)
        aiex.dma_free_task(%mcpy_task_3)
      }
    }
  }
}
