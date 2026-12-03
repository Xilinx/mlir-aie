//===- test_place_lock_pairs.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-place-tiles --aie-objectFifo-stateful-transform %s | FileCheck %s

// A pair of locks only cores use may sit on any core tile they all reach, a
// free one included, which aie-place-tiles then declares, as allocation
// takes locks only on the device's tiles. A core with two fills, two drains
// and five fifos in its own memory holds 16 of its tile's 16 locks; the fifth
// pair goes to the free tile north of it.

// CHECK-LABEL: module @core_alone
// CHECK:       %tile_0_3 = aie.tile(0, 3)
// CHECK-COUNT-2: aie.lock(%tile_0_3)

module @core_alone {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %t = aie.tile(0, 2)
    aie.objectfifo @in0(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out1(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own0(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own1(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own2(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own3(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own4(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %a0 = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Consume, 1)
      %b0 = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out0(Produce, 1)
      %a1 = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in1(Consume, 1)
      %b1 = aie.objectfifo.acquire @out1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out1(Produce, 1)
      %p0 = aie.objectfifo.acquire @own0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own0(Produce, 1)
      %c0 = aie.objectfifo.acquire @own0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own0(Consume, 1)
      %p1 = aie.objectfifo.acquire @own1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own1(Produce, 1)
      %c1 = aie.objectfifo.acquire @own1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own1(Consume, 1)
      %p2 = aie.objectfifo.acquire @own2(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own2(Produce, 1)
      %c2 = aie.objectfifo.acquire @own2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own2(Consume, 1)
      %p3 = aie.objectfifo.acquire @own3(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own3(Produce, 1)
      %c3 = aie.objectfifo.acquire @own3(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own3(Consume, 1)
      %p4 = aie.objectfifo.acquire @own4(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own4(Produce, 1)
      %c4 = aie.objectfifo.acquire @own4(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own4(Consume, 1)
      aie.end
    }
  }
}

// -----

// The same core at (1, 2): its fifth pair takes (1, 3), in its own column,
// not the free tile west of it in column 0, which would widen the columns the
// device takes.

// CHECK-LABEL: module @core_alone_in_column_1
// CHECK:       %tile_1_3 = aie.tile(1, 3)
// CHECK-COUNT-2: aie.lock(%tile_1_3)
// CHECK-NOT:   aie.tile(0, 2)

module @core_alone_in_column_1 {
  aie.device(npu2) {
    %s = aie.tile(1, 0)
    %t = aie.tile(1, 2)
    aie.objectfifo @in0(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out0(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in1(%s, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out1(%t, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own0(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own1(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own2(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own3(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @own4(%t, {%t}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%t) {
      %a0 = aie.objectfifo.acquire @in0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in0(Consume, 1)
      %b0 = aie.objectfifo.acquire @out0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out0(Produce, 1)
      %a1 = aie.objectfifo.acquire @in1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in1(Consume, 1)
      %b1 = aie.objectfifo.acquire @out1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out1(Produce, 1)
      %p0 = aie.objectfifo.acquire @own0(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own0(Produce, 1)
      %c0 = aie.objectfifo.acquire @own0(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own0(Consume, 1)
      %p1 = aie.objectfifo.acquire @own1(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own1(Produce, 1)
      %c1 = aie.objectfifo.acquire @own1(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own1(Consume, 1)
      %p2 = aie.objectfifo.acquire @own2(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own2(Produce, 1)
      %c2 = aie.objectfifo.acquire @own2(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own2(Consume, 1)
      %p3 = aie.objectfifo.acquire @own3(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own3(Produce, 1)
      %c3 = aie.objectfifo.acquire @own3(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own3(Consume, 1)
      %p4 = aie.objectfifo.acquire @own4(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @own4(Produce, 1)
      %c4 = aie.objectfifo.acquire @own4(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @own4(Consume, 1)
      aie.end
    }
  }
}

// -----

// Four RoPEs on one unpinned core: 12 locks its packet transport pins, a
// barrier and three pairs of fifos in its own memory, 19 in all. It lands at
// (0, 2) and two of its pairs take the free tile north of it. The barrier,
// which (0, 2) has room for beside what cannot move, stays there.

// CHECK-LABEL: module
// CHECK:       %tile_0_3 = aie.tile(0, 3)
// CHECK-COUNT-4: aie.lock(%tile_0_3)
// CHECK-NOT:     aie.lock(%tile_0_3)

module attributes {iron.configuration_count = 1 : i32, iron.entry = "locks:sequence", iron.provenance = {}} {
  aie.device(npu2) @locks {
    %logical_core = aie.logical_tile<CoreTile>(?, ?)
    %logical_shim_noc = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_0 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem_1 = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_2 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem_3 = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_4 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_mem_5 = aie.logical_tile<MemTile>(?, ?)
    %logical_shim_noc_6 = aie.logical_tile<ShimNOCTile>(?, ?)
    %logical_shim_noc_7 = aie.logical_tile<ShimNOCTile>(?, ?)
    aie.objectfifo @hops_0(%logical_shim_noc, {%logical_mem}, 2 : i32) : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo @fifo_0(%logical_mem, {%logical_core}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo.link [@hops_0] -> [@fifo_0]([] [])
    aie.objectfifo @hops_1(%logical_shim_noc_0, {%logical_mem_1}, 2 : i32) : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo @fifo_1(%logical_mem_1, {%logical_core}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo.link [@hops_1] -> [@fifo_1]([] [])
    aie.objectfifo @hops_2(%logical_shim_noc_2, {%logical_mem_3}, 2 : i32) : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo @fifo_2(%logical_mem_3, {%logical_core}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo.link [@hops_2] -> [@fifo_2]([] [])
    aie.objectfifo @hops_3(%logical_shim_noc_4, {%logical_mem_5}, 2 : i32) : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo @fifo_3(%logical_mem_5, {%logical_core}, 2 : i32) {cons_ports = [#aie.end_port<DMA : 0>], transport = #aie.transport<dma, packet = #aie.packet_info<>, out_of_order = true>} : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo.link [@hops_3] -> [@fifo_3]([] [])
    aie.objectfifo @made_0(%logical_shim_noc_6, {%logical_core}, 2 : i32) {prod_port = #aie.end_port<DMA : 0>, transport = #aie.transport<dma, packet = #aie.packet_info<>>} : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo @made_1(%logical_core, {%logical_shim_noc_7}, 2 : i32) : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo @made_2(%logical_core, {%logical_core}, [0 : i32, 1 : i32]) : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo @made_3(%logical_core, {%logical_core}, [0 : i32, 1 : i32]) : !aie.objectfifo<memref<1x64xbf16>>  
    aie.objectfifo @made_4(%logical_core, {%logical_core}, [0 : i32, 1 : i32]) : !aie.objectfifo<memref<1x64xbf16>>  
    func.func private @"0f0e2991_rope_two_halves"(memref<64xbf16>, memref<64xbf16>, memref<64xbf16>, i32) attributes {link_with = "rope_two_halves_0f0e2991.o"}
    %buffer_0 = aie.buffer(%logical_core) {sym_name = "buffer_0"} : memref<2xi32> 
    %buffer_1 = aie.buffer(%logical_core) {sym_name = "buffer_1"} : memref<2xi32> 
    %buffer_2 = aie.buffer(%logical_core) {sym_name = "buffer_2"} : memref<2xi32> 
    %buffer_3 = aie.buffer(%logical_core) {sym_name = "buffer_3"} : memref<2xi32> 
    func.func private @set_rounding_conv_even() attributes {link_with = "set_rounding_conv_even_6e8c78e6.ll", link_with_mode = "merge"}
    %0 = aie.lock(%logical_core)
    %1 = aie.core(%logical_core) {
      func.call @set_rounding_conv_even() : () -> ()
      scf.while : () -> () {
        %true = arith.constant true
        scf.condition(%true)
      } do {
        %c1_i32 = arith.constant 1 : i32
        aie.use_lock(%0, Acquire, %c1_i32)
        %c0 = arith.constant 0 : index
        %2 = memref.load %buffer_0[%c0] : memref<2xi32>
        %c1 = arith.constant 1 : index
        %3 = memref.load %buffer_0[%c1] : memref<2xi32>
        %c1_i32_8 = arith.constant 1 : i32
        aie.use_lock(%0, Release, %c1_i32_8)
        %c0_9 = arith.constant 0 : index
        %4 = arith.index_cast %2 : i32 to index
        %c1_10 = arith.constant 1 : index
        scf.for %arg0 = %c0_9 to %4 step %c1_10 {
          %14 = aie.objectfifo.acquire @fifo_1(Consume, 1) : memref<1x64xbf16>
          %c0_23 = arith.constant 0 : index
          %15 = arith.index_cast %3 : i32 to index
          %c1_24 = arith.constant 1 : index
          scf.for %arg1 = %c0_23 to %15 step %c1_24 {
            %16 = aie.objectfifo.acquire @fifo_0(Consume, 1) : memref<1x64xbf16>
            %17 = aie.objectfifo.acquire @made_2(Produce, 1) : memref<1x64xbf16>
            %collapse_shape = memref.collapse_shape %16 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %collapse_shape_25 = memref.collapse_shape %14 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %collapse_shape_26 = memref.collapse_shape %17 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %c64_i32 = arith.constant 64 : i32
            func.call @"0f0e2991_rope_two_halves"(%collapse_shape, %collapse_shape_25, %collapse_shape_26, %c64_i32) : (memref<64xbf16>, memref<64xbf16>, memref<64xbf16>, i32) -> ()
            aie.objectfifo.release @fifo_0(Consume, 1)
            aie.objectfifo.release @made_2(Produce, 1)
          }
          aie.objectfifo.release @fifo_1(Consume, 1)
        }
        %c0_11 = arith.constant 0 : index
        %5 = memref.load %buffer_1[%c0_11] : memref<2xi32>
        %c1_12 = arith.constant 1 : index
        %6 = memref.load %buffer_1[%c1_12] : memref<2xi32>
        %c0_13 = arith.constant 0 : index
        %7 = arith.index_cast %5 : i32 to index
        %c1_14 = arith.constant 1 : index
        scf.for %arg0 = %c0_13 to %7 step %c1_14 {
          %14 = aie.objectfifo.acquire @fifo_2(Consume, 1) : memref<1x64xbf16>
          %c0_23 = arith.constant 0 : index
          %15 = arith.index_cast %6 : i32 to index
          %c1_24 = arith.constant 1 : index
          scf.for %arg1 = %c0_23 to %15 step %c1_24 {
            %16 = aie.objectfifo.acquire @made_2(Consume, 1) : memref<1x64xbf16>
            %17 = aie.objectfifo.acquire @made_3(Produce, 1) : memref<1x64xbf16>
            %collapse_shape = memref.collapse_shape %16 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %collapse_shape_25 = memref.collapse_shape %14 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %collapse_shape_26 = memref.collapse_shape %17 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %c64_i32 = arith.constant 64 : i32
            func.call @"0f0e2991_rope_two_halves"(%collapse_shape, %collapse_shape_25, %collapse_shape_26, %c64_i32) : (memref<64xbf16>, memref<64xbf16>, memref<64xbf16>, i32) -> ()
            aie.objectfifo.release @made_2(Consume, 1)
            aie.objectfifo.release @made_3(Produce, 1)
          }
          aie.objectfifo.release @fifo_2(Consume, 1)
        }
        %c0_15 = arith.constant 0 : index
        %8 = memref.load %buffer_2[%c0_15] : memref<2xi32>
        %c1_16 = arith.constant 1 : index
        %9 = memref.load %buffer_2[%c1_16] : memref<2xi32>
        %c0_17 = arith.constant 0 : index
        %10 = arith.index_cast %8 : i32 to index
        %c1_18 = arith.constant 1 : index
        scf.for %arg0 = %c0_17 to %10 step %c1_18 {
          %14 = aie.objectfifo.acquire @fifo_3(Consume, 1) : memref<1x64xbf16>
          %c0_23 = arith.constant 0 : index
          %15 = arith.index_cast %9 : i32 to index
          %c1_24 = arith.constant 1 : index
          scf.for %arg1 = %c0_23 to %15 step %c1_24 {
            %16 = aie.objectfifo.acquire @made_3(Consume, 1) : memref<1x64xbf16>
            %17 = aie.objectfifo.acquire @made_4(Produce, 1) : memref<1x64xbf16>
            %collapse_shape = memref.collapse_shape %16 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %collapse_shape_25 = memref.collapse_shape %14 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %collapse_shape_26 = memref.collapse_shape %17 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %c64_i32 = arith.constant 64 : i32
            func.call @"0f0e2991_rope_two_halves"(%collapse_shape, %collapse_shape_25, %collapse_shape_26, %c64_i32) : (memref<64xbf16>, memref<64xbf16>, memref<64xbf16>, i32) -> ()
            aie.objectfifo.release @made_3(Consume, 1)
            aie.objectfifo.release @made_4(Produce, 1)
          }
          aie.objectfifo.release @fifo_3(Consume, 1)
        }
        %c0_19 = arith.constant 0 : index
        %11 = memref.load %buffer_3[%c0_19] : memref<2xi32>
        %c1_20 = arith.constant 1 : index
        %12 = memref.load %buffer_3[%c1_20] : memref<2xi32>
        %c0_21 = arith.constant 0 : index
        %13 = arith.index_cast %11 : i32 to index
        %c1_22 = arith.constant 1 : index
        scf.for %arg0 = %c0_21 to %13 step %c1_22 {
          %14 = aie.objectfifo.acquire @made_0(Consume, 1) : memref<1x64xbf16>
          %c0_23 = arith.constant 0 : index
          %15 = arith.index_cast %12 : i32 to index
          %c1_24 = arith.constant 1 : index
          scf.for %arg1 = %c0_23 to %15 step %c1_24 {
            %16 = aie.objectfifo.acquire @made_4(Consume, 1) : memref<1x64xbf16>
            %17 = aie.objectfifo.acquire @made_1(Produce, 1) : memref<1x64xbf16>
            %collapse_shape = memref.collapse_shape %16 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %collapse_shape_25 = memref.collapse_shape %14 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %collapse_shape_26 = memref.collapse_shape %17 [[0, 1]] : memref<1x64xbf16> into memref<64xbf16>
            %c64_i32 = arith.constant 64 : i32
            func.call @"0f0e2991_rope_two_halves"(%collapse_shape, %collapse_shape_25, %collapse_shape_26, %c64_i32) : (memref<64xbf16>, memref<64xbf16>, memref<64xbf16>, i32) -> ()
            aie.objectfifo.release @made_4(Consume, 1)
            aie.objectfifo.release @made_1(Produce, 1)
          }
          aie.objectfifo.release @made_0(Consume, 1)
        }
        scf.yield
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<64xbf16>, %arg1: memref<64xbf16>, %arg2: memref<64xbf16>, %arg3: memref<64xbf16>, %arg4: memref<64xbf16>, %arg5: memref<64xbf16>) {
      %c1_i32 = arith.constant 1 : i32
      aiex.npu.rtp_write(@buffer_0, 0, %c1_i32) : i32
      %c1_i32_8 = arith.constant 1 : i32
      aiex.npu.rtp_write(@buffer_0, 1, %c1_i32_8) : i32
      %c1_i32_9 = arith.constant 1 : i32
      aiex.npu.rtp_write(@buffer_1, 0, %c1_i32_9) : i32
      %c1_i32_10 = arith.constant 1 : i32
      aiex.npu.rtp_write(@buffer_1, 1, %c1_i32_10) : i32
      %c1_i32_11 = arith.constant 1 : i32
      aiex.npu.rtp_write(@buffer_2, 0, %c1_i32_11) : i32
      %c1_i32_12 = arith.constant 1 : i32
      aiex.npu.rtp_write(@buffer_2, 1, %c1_i32_12) : i32
      %c1_i32_13 = arith.constant 1 : i32
      aiex.npu.rtp_write(@buffer_3, 0, %c1_i32_13) : i32
      %c1_i32_14 = arith.constant 1 : i32
      aiex.npu.rtp_write(@buffer_3, 1, %c1_i32_14) : i32
      %c1_i32_15 = arith.constant 1 : i32
      aiex.set_lock(%0, %c1_i32_15)
      %2 = aiex.dma_configure_task_for @hops_0 {
        aie.dma_bd(%arg0 : memref<64xbf16> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%2)
      %3 = aiex.dma_configure_task_for @hops_1 {
        aie.dma_bd(%arg1 : memref<64xbf16> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%3)
      %4 = aiex.dma_configure_task_for @hops_2 {
        aie.dma_bd(%arg2 : memref<64xbf16> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%4)
      %5 = aiex.dma_configure_task_for @hops_3 {
        aie.dma_bd(%arg3 : memref<64xbf16> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%5)
      %6 = aiex.dma_configure_task_for @made_0 {
        aie.dma_bd(%arg4 : memref<64xbf16> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%6)
      %7 = aiex.dma_configure_task_for @made_1 {
        aie.dma_bd(%arg5 : memref<64xbf16> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%7)
      aiex.dma_await_task(%6)
      aiex.dma_await_task(%7)
      aiex.dma_free_task(%2)
      aiex.dma_free_task(%3)
      aiex.dma_free_task(%4)
      aiex.dma_free_task(%5)
      aiex.dma_free_task(%6)
      aiex.dma_free_task(%7)
    }
  }
}

// -----

// A lock only its core and the runtime sequence use is homed as a pair of
// one. 11 locks pinned on the core and a fill's and a drain's pairs leave its
// tile one lock: its first barrier takes it and its second the free tile
// north of it, which placement declares and allocation moves it to.

// CHECK-LABEL: module @barriers
// CHECK-DAG:   %[[T02:.*]] = aie.tile(0, 2)
// CHECK-DAG:   %[[T03:.*]] = aie.tile(0, 3)
// CHECK-DAG:   %[[B0:.*]] = aie.lock(%[[T02]]){{$}}
// CHECK-DAG:   %[[B1:.*]] = aie.lock(%[[T03]]){{$}}
// CHECK:       aie.core(%[[T02]])
// CHECK:       aie.use_lock(%[[B0]], AcquireGreaterEqual,
// CHECK:       aie.use_lock(%[[B1]], AcquireGreaterEqual,
// CHECK:       aiex.set_lock(%[[B0]],
// CHECK:       aiex.set_lock(%[[B1]],

module @barriers {
  aie.device(npu2_1col) {
    %s = aie.tile(0, 0)
    %c = aie.logical_tile<CoreTile>(?, ?)
    %k0 = aie.lock(%c, 0) {sym_name = "pinned0"}
    %k1 = aie.lock(%c, 1) {sym_name = "pinned1"}
    %k2 = aie.lock(%c, 2) {sym_name = "pinned2"}
    %k3 = aie.lock(%c, 3) {sym_name = "pinned3"}
    %k4 = aie.lock(%c, 4) {sym_name = "pinned4"}
    %k5 = aie.lock(%c, 5) {sym_name = "pinned5"}
    %k6 = aie.lock(%c, 6) {sym_name = "pinned6"}
    %k7 = aie.lock(%c, 7) {sym_name = "pinned7"}
    %k8 = aie.lock(%c, 8) {sym_name = "pinned8"}
    %k9 = aie.lock(%c, 9) {sym_name = "pinned9"}
    %k10 = aie.lock(%c, 10) {sym_name = "pinned10"}
    %b0 = aie.lock(%c)
    %b1 = aie.lock(%c)
    aie.objectfifo @in(%s, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out(%c, {%s}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%c) {
      %one = arith.constant 1 : i32
      aie.use_lock(%b0, AcquireGreaterEqual, %one)
      aie.use_lock(%b1, AcquireGreaterEqual, %one)
      %a = aie.objectfifo.acquire @in(Consume, 1) : memref<16xi32>
      %b = aie.objectfifo.acquire @out(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @in(Consume, 1)
      aie.objectfifo.release @out(Produce, 1)
      aie.end
    }
    aie.runtime_sequence() {
      %one = arith.constant 1 : i32
      aiex.set_lock(%b0, %one)
      aiex.set_lock(%b1, %one)
    }
  }
}
