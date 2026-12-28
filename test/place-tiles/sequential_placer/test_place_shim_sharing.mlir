//===- test_place_shim_sharing.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --split-input-file --aie-place-tiles --aie-objectFifo-stateful-transform %s | FileCheck %s
// RUN: aie-opt --split-input-file --aie-place-tiles='placer=sa_placer sa-seed=42' --aie-objectFifo-stateful-transform %s 2>&1 | FileCheck %s --check-prefixes=CHECK,SA
// RUN: sed -e 's/in_a/in_z/g' -e 's/in_c/in_a/g' %s > %t.renamed.mlir
// RUN: aie-opt --split-input-file --aie-place-tiles --aie-objectFifo-stateful-transform %t.renamed.mlir | FileCheck %t.renamed.mlir

// The placer counts a shim tile's channels the way objectFIFO allocation
// shares them: once the tile runs out, ends never in flight together count
// once. Three members of a pack, one runtime sequence each, fill three ends on
// the one shim tile npu2_1col has, which sends on two channels; two of them
// take turns on one.
// SA-NOT:      warning
// CHECK-LABEL: module @pack
// CHECK-DAG:   aie.shim_dma_allocation @in_a__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = {{[0-9]+}}>)
// CHECK-DAG:   aie.shim_dma_allocation @in_b__shim_alloc(%{{.*}}, MM2S, 0, <pkt_id = {{[0-9]+}}>)
// CHECK-DAG:   aie.shim_dma_allocation @in_c__shim_alloc(%{{.*}}, MM2S, 1)
module @pack {
  aie.device(npu2_1col) {
    %s_a = aie.logical_tile<ShimNOCTile>(?, ?)
    %s_b = aie.logical_tile<ShimNOCTile>(?, ?)
    %s_c = aie.logical_tile<ShimNOCTile>(?, ?)
    %a = aie.logical_tile<CoreTile>(?, ?)
    %b = aie.logical_tile<CoreTile>(?, ?)
    %c = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in_a(%s_a, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s_b, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_c(%s_c, {%c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %x = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.core(%c) {
      %x = aie.objectfifo.acquire @in_c(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_c(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run_a(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_0)
    }
    aie.runtime_sequence @run_b(%in : memref<16xi32>) {
      %mcpy_task_1 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_1)
    }
    aie.runtime_sequence @run_c(%in : memref<16xi32>) {
      %mcpy_task_2 = aiex.dma_configure_task_for @in_c {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_2)
      aiex.dma_free_task(%mcpy_task_2)
    }
  }
}

// -----

// Three receiving ends pinned to the shim tile, one runtime sequence draining
// them as IRON's waited runtime tasks do, awaiting each before freeing it, so
// each end finishes before the next starts, and the cores sending out_a and
// out_b each wait on an input filled in their turn. out_c's core waits on
// nothing, so it keeps a channel to itself. (A sending end is never done
// before its sequence ends: a shim MM2S task reports itself complete before
// its words leave the shim.)
// CHECK-LABEL: module @pinned_freed
// CHECK-DAG:   aie.shim_dma_allocation @out_a__shim_alloc(%{{.*}}, S2MM, [[CH:[0-9]]])
// CHECK-DAG:   aie.shim_dma_allocation @out_b__shim_alloc(%{{.*}}, S2MM, [[CH]])
// CHECK-DAG:   aie.shim_dma_allocation @out_c__shim_alloc(%{{.*}}, S2MM, {{[0-9]}})
module @pinned_freed {
  aie.device(npu2_1col) {
    %s_a = aie.logical_tile<ShimNOCTile>(0, 0)
    %s_b = aie.logical_tile<ShimNOCTile>(0, 0)
    %s_c = aie.logical_tile<ShimNOCTile>(0, 0)
    %a = aie.logical_tile<CoreTile>(?, ?)
    %b = aie.logical_tile<CoreTile>(?, ?)
    %c = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in_a(%s_a, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_a(%a, {%s_a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s_b, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_b(%b, {%s_b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @out_c(%c, {%s_c}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c1 step %c1 {
        %got = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_a(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_a(Consume, 1)
        aie.objectfifo.release @out_a(Produce, 1)
      }
      aie.end
    }
    aie.core(%b) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      scf.for %i = %c0 to %c1 step %c1 {
        %got = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
        %put = aie.objectfifo.acquire @out_b(Produce, 1) : memref<16xi32>
        aie.objectfifo.release @in_b(Consume, 1)
        aie.objectfifo.release @out_b(Produce, 1)
      }
      aie.end
    }
    aie.core(%c) {
      %x = aie.objectfifo.acquire @out_c(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @out_c(Produce, 1)
      aie.end
    }
    aie.runtime_sequence(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 8 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      %ta = aiex.dma_configure_task_for @out_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%ta)
      aiex.dma_await_task(%ta)
      aiex.dma_free_task(%mcpy_task_0)
      aiex.dma_free_task(%ta)
      %mcpy_task_1 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 9 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      %tb = aiex.dma_configure_task_for @out_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%tb)
      aiex.dma_await_task(%tb)
      aiex.dma_free_task(%mcpy_task_1)
      aiex.dma_free_task(%tb)
      %tc = aiex.dma_configure_task_for @out_c {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16)
        aie.end
      }
      aiex.dma_start_task(%tc)
      aiex.dma_free_task(%tc)
    }
  }
}

// -----

// Two ends fit the tile, so nothing is shared and both keep a channel each.
// CHECK-LABEL: module @fits
// CHECK-DAG:   aie.shim_dma_allocation @in_a__shim_alloc(%{{.*}}, MM2S, 0)
// CHECK-DAG:   aie.shim_dma_allocation @in_b__shim_alloc(%{{.*}}, MM2S, 1)
module @fits {
  aie.device(npu2_1col) {
    %s_a = aie.logical_tile<ShimNOCTile>(?, ?)
    %s_b = aie.logical_tile<ShimNOCTile>(?, ?)
    %a = aie.logical_tile<CoreTile>(?, ?)
    %b = aie.logical_tile<CoreTile>(?, ?)
    aie.objectfifo @in_a(%s_a, {%a}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @in_b(%s_b, {%b}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.core(%a) {
      %x = aie.objectfifo.acquire @in_a(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_a(Consume, 1)
      aie.end
    }
    aie.core(%b) {
      %x = aie.objectfifo.acquire @in_b(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @in_b(Consume, 1)
      aie.end
    }
    aie.runtime_sequence @run_a(%in : memref<16xi32>) {
      %mcpy_task_0 = aiex.dma_configure_task_for @in_a {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_0)
      aiex.dma_free_task(%mcpy_task_0)
    }
    aie.runtime_sequence @run_b(%in : memref<16xi32>) {
      %mcpy_task_1 = aiex.dma_configure_task_for @in_b {
        aie.dma_bd(%in : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
        aie.end
      }
      aiex.dma_start_task(%mcpy_task_1)
      aiex.dma_free_task(%mcpy_task_1)
    }
  }
}
