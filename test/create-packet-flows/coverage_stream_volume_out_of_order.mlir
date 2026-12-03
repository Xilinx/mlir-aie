//===- coverage_stream_volume_out_of_order.mlir ----------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: not aie-opt --split-input-file --aie-create-pathfinder-flows="circuit-switch-hops=false" %s 2>/dev/null | FileCheck %s
// RUN: not aie-opt --split-input-file --aie-create-pathfinder-flows="circuit-switch-hops=false" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ERR

// As coverage_stream_volume.mlir, flows 4 and 6 must share memtile (0,1)'s one
// free arbiter, which is safe only if flow 6 sends its receiver at most the
// 64 bytes it takes. Flow 6's sender is core (0,3)'s relay, which sends a
// buffer each time its out-of-order receiver fills one, and that receiver's
// task takes up to 4 packets (repeat_count = 3) where the host sends it
// fewer. An out-of-order receiver fills one BD per packet, so it fills its BD
// once per packet sent, not once per repeat: the relay sends what the host
// sends.

// One packet from the host: the relay sends 64 bytes, which fit.

// CHECK-LABEL: aie.switchbox(%mem_tile_0_1)
// CHECK-DAG:     aie.amsel<5> (0)
// CHECK-DAG:     aie.amsel<5> (1)

module {
  aie.device(npu2_1col) {
    %s0 = aie.tile(0, 0)
    %m  = aie.tile(0, 1)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %sb = aie.switchbox(%m) {
      %a00 = aie.amsel<0> (0)
      %a01 = aie.amsel<0> (1)
      %a02 = aie.amsel<0> (2)
      %a03 = aie.amsel<0> (3)
      aie.masterset(North : 0, %a00, %a01, %a02, %a03)
      %a10 = aie.amsel<1> (0)
      %a11 = aie.amsel<1> (1)
      %a12 = aie.amsel<1> (2)
      %a13 = aie.amsel<1> (3)
      aie.masterset(North : 1, %a10, %a11, %a12, %a13)
      %a20 = aie.amsel<2> (0)
      %a21 = aie.amsel<2> (1)
      %a22 = aie.amsel<2> (2)
      %a23 = aie.amsel<2> (3)
      aie.masterset(North : 2, %a20, %a21, %a22, %a23)
      %a30 = aie.amsel<3> (0)
      %a31 = aie.amsel<3> (1)
      %a32 = aie.amsel<3> (2)
      %a33 = aie.amsel<3> (3)
      aie.masterset(North : 3, %a30, %a31, %a32, %a33)
      %a40 = aie.amsel<4> (0)
      %a41 = aie.amsel<4> (1)
      %a42 = aie.amsel<4> (2)
      %a43 = aie.amsel<4> (3)
      aie.masterset(North : 4, %a40, %a41, %a42, %a43)
    }
    aie.packet_flow(4) { aie.packet_source<%m, DMA : 0>  aie.packet_dest<%c2, DMA : 0> }
    aie.packet_flow(6) { aie.packet_source<%c3, DMA : 0>  aie.packet_dest<%m, DMA : 0> }
    aie.packet_flow(7) { aie.packet_source<%s0, DMA : 0>  aie.packet_dest<%c3, DMA : 0> }
    %prod = aie.lock(%m, 0) {init = 1 : i32}
    %cons = aie.lock(%m, 1) {init = 0 : i32}
    %buf = aie.buffer(%m) : memref<16xi32>
    aie.memtile_dma(%m) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^in, ^ch1)
    ^in:
      aie.use_lock(%prod, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%cons, Release, %one)
      aie.next_bd ^in
    ^ch1:
      %1 = aie.dma_start(MM2S, 0, ^out, ^end)
    ^out:
      aie.use_lock(%cons, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%prod, Release, %one)
      aie.next_bd ^out
    ^end:
      aie.end
    }
    %rprod = aie.lock(%c3, 0) {init = 1 : i32}
    %rcons = aie.lock(%c3, 1) {init = 0 : i32}
    %rbuf = aie.buffer(%c3) : memref<16xi32>
    aie.mem(%c3) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^in, ^ch1, repeat_count = 3) {out_of_order}
    ^in:
      aie.use_lock(%rprod, AcquireGreaterEqual, %one)
      aie.dma_bd_packet(0, 7)
      aie.dma_bd(%rbuf : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.use_lock(%rcons, Release, %one)
      aie.next_bd ^done
    ^done:
      aie.end
    ^ch1:
      %1 = aie.dma_start(MM2S, 0, ^out, ^end)
    ^out:
      aie.use_lock(%rcons, AcquireGreaterEqual, %one)
      aie.dma_bd_packet(0, 6)
      aie.dma_bd(%rbuf : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32}
      aie.use_lock(%rprod, Release, %one)
      aie.next_bd ^out
    ^end:
      aie.end
    }
    aie.shim_dma_allocation @in7(%s0, MM2S, 0, <pkt_id = 7>)
    aie.runtime_sequence(%a: memref<64xi32>) {
      aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) { metadata = @in7, id = 0 : i64, issue_token = true } : memref<64xi32>
      aiex.npu.dma_wait {symbol = @in7}
    }
  }
}

// -----

// The memtile's receiver run out of order, flow 6 keeping its headers: an
// out-of-order receiver stores none (the header picks the BD, and the
// payload alone fills it), so one 64-byte packet still fits its 64 bytes.

// CHECK-LABEL: aie.switchbox(%mem_tile_0_1)
// CHECK-DAG:     aie.amsel<5> (0)
// CHECK-DAG:     aie.amsel<5> (1)

module {
  aie.device(npu2_1col) {
    %s0 = aie.tile(0, 0)
    %m  = aie.tile(0, 1)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %sb = aie.switchbox(%m) {
      %a00 = aie.amsel<0> (0)
      %a01 = aie.amsel<0> (1)
      %a02 = aie.amsel<0> (2)
      %a03 = aie.amsel<0> (3)
      aie.masterset(North : 0, %a00, %a01, %a02, %a03)
      %a10 = aie.amsel<1> (0)
      %a11 = aie.amsel<1> (1)
      %a12 = aie.amsel<1> (2)
      %a13 = aie.amsel<1> (3)
      aie.masterset(North : 1, %a10, %a11, %a12, %a13)
      %a20 = aie.amsel<2> (0)
      %a21 = aie.amsel<2> (1)
      %a22 = aie.amsel<2> (2)
      %a23 = aie.amsel<2> (3)
      aie.masterset(North : 2, %a20, %a21, %a22, %a23)
      %a30 = aie.amsel<3> (0)
      %a31 = aie.amsel<3> (1)
      %a32 = aie.amsel<3> (2)
      %a33 = aie.amsel<3> (3)
      aie.masterset(North : 3, %a30, %a31, %a32, %a33)
      %a40 = aie.amsel<4> (0)
      %a41 = aie.amsel<4> (1)
      %a42 = aie.amsel<4> (2)
      %a43 = aie.amsel<4> (3)
      aie.masterset(North : 4, %a40, %a41, %a42, %a43)
    }
    aie.packet_flow(4) { aie.packet_source<%m, DMA : 0>  aie.packet_dest<%c2, DMA : 0> }
    aie.packet_flow(6) { aie.packet_source<%c3, DMA : 0>  aie.packet_dest<%m, DMA : 0> } {keep_pkt_header = true}
    aie.packet_flow(7) { aie.packet_source<%s0, DMA : 0>  aie.packet_dest<%c3, DMA : 0> }
    %prod = aie.lock(%m, 0) {init = 1 : i32}
    %cons = aie.lock(%m, 1) {init = 0 : i32}
    %buf = aie.buffer(%m) : memref<16xi32>
    aie.memtile_dma(%m) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^in, ^ch1, repeat_count = 255) {out_of_order}
    ^in:
      aie.use_lock(%prod, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32, packet = #aie.packet_info<pkt_id = 6>}
      aie.use_lock(%cons, Release, %one)
      aie.next_bd ^done
    ^done:
      aie.end
    ^ch1:
      %1 = aie.dma_start(MM2S, 0, ^out, ^end)
    ^out:
      aie.use_lock(%cons, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%prod, Release, %one)
      aie.next_bd ^out
    ^end:
      aie.end
    }
    %rprod = aie.lock(%c3, 0) {init = 1 : i32}
    %rcons = aie.lock(%c3, 1) {init = 0 : i32}
    %rbuf = aie.buffer(%c3) : memref<16xi32>
    aie.mem(%c3) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^in, ^ch1, repeat_count = 3) {out_of_order}
    ^in:
      aie.use_lock(%rprod, AcquireGreaterEqual, %one)
      aie.dma_bd_packet(0, 7)
      aie.dma_bd(%rbuf : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.use_lock(%rcons, Release, %one)
      aie.next_bd ^done
    ^done:
      aie.end
    ^ch1:
      %1 = aie.dma_start(MM2S, 0, ^out, ^end)
    ^out:
      aie.use_lock(%rcons, AcquireGreaterEqual, %one)
      aie.dma_bd(%rbuf : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32, out_of_order_id = 0 : i32, packet = #aie.packet_info<pkt_id = 6>}
      aie.use_lock(%rprod, Release, %one)
      aie.next_bd ^out
    ^end:
      aie.end
    }
    aie.shim_dma_allocation @in7(%s0, MM2S, 0, <pkt_id = 7>)
    aie.runtime_sequence(%a: memref<64xi32>) {
      aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) { metadata = @in7, id = 0 : i64, issue_token = true } : memref<64xi32>
      aiex.npu.dma_wait {symbol = @in7}
    }
  }
}

// -----

// Two packets: the relay sends 128 bytes, which overrun the receiver.

// ERR: error: Unable to find a legal routing: at tile (0, 1), {{.*}} (id 6) can fill its receiver, and draining that waits on (0, 1) MM2S 0, which sends {{.*}} (id 4).{{$}}

module {
  aie.device(npu2_1col) {
    %s0 = aie.tile(0, 0)
    %m  = aie.tile(0, 1)
    %c2 = aie.tile(0, 2)
    %c3 = aie.tile(0, 3)
    %sb = aie.switchbox(%m) {
      %a00 = aie.amsel<0> (0)
      %a01 = aie.amsel<0> (1)
      %a02 = aie.amsel<0> (2)
      %a03 = aie.amsel<0> (3)
      aie.masterset(North : 0, %a00, %a01, %a02, %a03)
      %a10 = aie.amsel<1> (0)
      %a11 = aie.amsel<1> (1)
      %a12 = aie.amsel<1> (2)
      %a13 = aie.amsel<1> (3)
      aie.masterset(North : 1, %a10, %a11, %a12, %a13)
      %a20 = aie.amsel<2> (0)
      %a21 = aie.amsel<2> (1)
      %a22 = aie.amsel<2> (2)
      %a23 = aie.amsel<2> (3)
      aie.masterset(North : 2, %a20, %a21, %a22, %a23)
      %a30 = aie.amsel<3> (0)
      %a31 = aie.amsel<3> (1)
      %a32 = aie.amsel<3> (2)
      %a33 = aie.amsel<3> (3)
      aie.masterset(North : 3, %a30, %a31, %a32, %a33)
      %a40 = aie.amsel<4> (0)
      %a41 = aie.amsel<4> (1)
      %a42 = aie.amsel<4> (2)
      %a43 = aie.amsel<4> (3)
      aie.masterset(North : 4, %a40, %a41, %a42, %a43)
    }
    aie.packet_flow(4) { aie.packet_source<%m, DMA : 0>  aie.packet_dest<%c2, DMA : 0> }
    aie.packet_flow(6) { aie.packet_source<%c3, DMA : 0>  aie.packet_dest<%m, DMA : 0> }
    aie.packet_flow(7) { aie.packet_source<%s0, DMA : 0>  aie.packet_dest<%c3, DMA : 0> }
    %prod = aie.lock(%m, 0) {init = 1 : i32}
    %cons = aie.lock(%m, 1) {init = 0 : i32}
    %buf = aie.buffer(%m) : memref<16xi32>
    aie.memtile_dma(%m) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^in, ^ch1)
    ^in:
      aie.use_lock(%prod, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%cons, Release, %one)
      aie.next_bd ^in
    ^ch1:
      %1 = aie.dma_start(MM2S, 0, ^out, ^end)
    ^out:
      aie.use_lock(%cons, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%prod, Release, %one)
      aie.next_bd ^out
    ^end:
      aie.end
    }
    %rprod = aie.lock(%c3, 0) {init = 1 : i32}
    %rcons = aie.lock(%c3, 1) {init = 0 : i32}
    %rbuf = aie.buffer(%c3) : memref<16xi32>
    aie.mem(%c3) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(S2MM, 0, ^in, ^ch1, repeat_count = 3) {out_of_order}
    ^in:
      aie.use_lock(%rprod, AcquireGreaterEqual, %one)
      aie.dma_bd_packet(0, 7)
      aie.dma_bd(%rbuf : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32}
      aie.use_lock(%rcons, Release, %one)
      aie.next_bd ^done
    ^done:
      aie.end
    ^ch1:
      %1 = aie.dma_start(MM2S, 0, ^out, ^end)
    ^out:
      aie.use_lock(%rcons, AcquireGreaterEqual, %one)
      aie.dma_bd_packet(0, 6)
      aie.dma_bd(%rbuf : memref<16xi32> offset = 0 len = 16) {bd_id = 1 : i32}
      aie.use_lock(%rprod, Release, %one)
      aie.next_bd ^out
    ^end:
      aie.end
    }
    aie.shim_dma_allocation @in7(%s0, MM2S, 0, <pkt_id = 7>)
    aie.runtime_sequence(%a: memref<64xi32>) {
      aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][2, 1, 1, 16][16, 0, 0, 1]) { metadata = @in7, id = 0 : i64, issue_token = true } : memref<64xi32>
      aiex.npu.dma_wait {symbol = @in7}
    }
  }
}
