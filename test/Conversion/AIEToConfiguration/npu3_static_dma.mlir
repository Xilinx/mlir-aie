//===- npu3_static_dma.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Static DMA configuration of an AIE4 array through aie-codegen. Every word
// and register address below equals what aie-codegen writes for the same
// descriptors and channels when called directly.

// RUN: aie-opt --aie-assign-bd-ids --convert-aie-to-transaction %s | FileCheck %s
// RUN: aie-opt --aie-assign-bd-ids %s | aie-translate --aie-generate-cdo --cdo-debug=true 2>&1 | FileCheck %s --check-prefix=CDO

// The CDO carries the same writes.
// CDO: (Write64): Address:  0x0000000000110050 Data:  0x00000002
// CDO: (BlockWrite-DMAWriteCmd): Start Address: 0x00000000006AC080  Size: 6
// CDO: Address: 0x00000000006AC094 {{.*}} is: 0x24047FE2
// CDO: (BlockWrite-DMAWriteCmd): Start Address: 0x0000000002108C60  Size: 11
// CDO: (BlockWrite-DMAWriteCmd): Start Address: 0x0000000002148360  Size: 11
// CDO: (BlockWrite-DMAWriteCmd): Start Address: 0x0000000000018000  Size: 9
// CDO: (BlockWrite-DMAWriteCmd): Start Address: 0x0000000000058030  Size: 9
// CDO: (Write64): Address:  0x00000000006ACE0C Data:  0x00000004
// CDO: (Write64): Address:  0x0000000000058554 Data:  0x012C0001

// CHECK-LABEL: aie.device(npu3)
// Core tile (0,2) BD 4 (6 words): buffer 1024 / 4, d0 16, d1 8 x 16, locks.
// CHECK: memref.global "private" constant @[[CORE:.*]] : memref<6xi32> = dense<[16777344, 0, 1048576, 2097153, 67108865, 604274658]>
// Memtile (1,1) MM2S 0 BD 2 (11 words): the west memtile's buffer at
// (0xB00000 + 6 * 0x300000 + 4096) / 4, acquire lock 6 * 64 + 5, release lock
// 7 * 64 + 9.
// CHECK: memref.global "private" constant @[[MM2S:.*]] : memref<11xi32> = dense<[7603200, -33553920, 407899027, 16, 128, 1, 1, 0, 0, 4194816, 335609856]>
// Memtile (1,1) S2MM 5 BD 2: its own buffer, acquire lock 7 * 64 + 40.
// CHECK: memref.global "private" constant @[[S2MM:.*]] : memref<11xi32> = dense<[8390656, -33554176, 511708051, 1, 1, 1, 1, 0, 0, 0, 335544320]>
// Shim BDs 0, 17 (burst 256 bytes, encoding 2), 1 and 18 (9 words, AxCACHE
// 0, default burst 512 bytes, encoding 3).
// CHECK: memref.global "private" constant @[[SHIM0:.*]] : memref<9xi32> = dense<[0, 0, 1024, 50331648, 0, 1, 1, 1, 1024]>
// CHECK: memref.global "private" constant @[[SHIM17:.*]] : memref<9xi32> = dense<[0, 0, 512, 33587204, 8388608, 335544352, 256, 1, 1024]>
// CHECK: memref.global "private" constant @[[SHIM1:.*]] : memref<9xi32> = dense<[0, 0, 256, 50331648, 0, 1, 1, 1, 1024]>
// CHECK: memref.global "private" constant @[[SHIM18:.*]] : memref<9xi32> = dense<[0, 2048, 512, 50331648, 0, 1, 1, 1, 1024]>
// Lock initial values: memtile (0,1) lock 5 at 0x110050, memtile (1,1) locks
// 9 and 40 (upper bank) at 0x2110090 and 0x2150080, core locks at 0x6AE020
// and 0x6AE030.
// CHECK: arith.constant 1114192 : i32
// CHECK: arith.constant 34668688 : i32
// CHECK: arith.constant 34930816 : i32
// CHECK: arith.constant 7004192 : i32
// CHECK: arith.constant 7004208 : i32
// Shim DMA 0 -> North 0.
// CHECK: arith.constant 32800 : i32
// CHECK: arith.constant 32832 : i32
// Every BD is written before any queue is pushed.
// CHECK: memref.get_global @[[CORE]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 6996096 : ui32}
// The memtile BDs go into the pools of MM2S 0 and S2MM 5.
// CHECK-NEXT: memref.get_global @[[MM2S]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 34638944 : ui32}
// CHECK-NEXT: memref.get_global @[[S2MM]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 34898784 : ui32}
// Shim BDs 0 and 1 in the lower bank (0x18000), 17 and 18 in the upper one
// (0x58000).
// CHECK-NEXT: memref.get_global @[[SHIM0]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 98304 : ui32}
// CHECK-NEXT: memref.get_global @[[SHIM17]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 360496 : ui32}
// CHECK-NEXT: memref.get_global @[[SHIM1]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 98352 : ui32}
// CHECK-NEXT: memref.get_global @[[SHIM18]]
// CHECK-NEXT: aiex.npu.blockwrite(%{{.*}}) {address = 360544 : ui32}
// Core S2MM 1 queue: start BD 4. No channel enable: AIE4 channels have none.
// CHECK-NEXT: %[[Q:.*]] = arith.constant 6999564 : i32
// CHECK-NEXT: %[[V:.*]] = arith.constant 4 : i32
// CHECK-NEXT: aiex.npu.write32(%[[Q]], %[[V]])
// CHECK: arith.constant 34643556 : i32
// CHECK: arith.constant 34905612 : i32
// Queues: MM2S 0 BD 0; MM2S 2 BD 17 (bank-local 1) repeated 300 times, in the
// 12-bit repeat field; S2MM 0 BD 1 with a task-complete token.
// CHECK: arith.constant 99668 : i32
// CHECK: %[[Q2:.*]] = arith.constant 361812 : i32
// CHECK-NEXT: %[[V2:.*]] = arith.constant 19660801 : i32
// CHECK-NEXT: aiex.npu.write32(%[[Q2]], %[[V2]])
// CHECK: %[[Q3:.*]] = arith.constant 99652 : i32
// CHECK-NEXT: %[[V3:.*]] = arith.constant -2147483647 : i32
// CHECK-NEXT: aiex.npu.write32(%[[Q3]], %[[V3]])

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  %mem0 = aie.tile(0, 1)
  %mem1 = aie.tile(1, 1)
  %core = aie.tile(0, 2)

  %ext = aie.external_buffer {sym_name = "ext"} : memref<1024xi32>
  %mbuf0 = aie.buffer(%mem0) {address = 4096 : i32, sym_name = "mbuf0"} : memref<512xi32>
  %mbuf1 = aie.buffer(%mem1) {address = 8192 : i32, sym_name = "mbuf1"} : memref<256xi32>
  %cbuf = aie.buffer(%core) {address = 1024 : i32, sym_name = "cbuf"} : memref<128xi32>

  %ml0 = aie.lock(%mem0, 5) {init = 2 : i32, sym_name = "ml0"}
  %ml1 = aie.lock(%mem1, 9) {init = 0 : i32, sym_name = "ml1"}
  %ml2 = aie.lock(%mem1, 40) {init = 1 : i32, sym_name = "ml2"}
  %cl0 = aie.lock(%core, 2) {init = 1 : i32, sym_name = "cl0"}
  %cl1 = aie.lock(%core, 3) {init = 0 : i32, sym_name = "cl1"}

  aie.switchbox(%shim) {
    aie.connect<DMA : 0, North : 0>
  }

  // Shim: MM2S 0 from the lower BD bank, MM2S 2 from the upper one, S2MM 0.
  aie.shim_dma(%shim) {
    %0 = aie.dma_start(MM2S, 0, ^bd0, ^dma1)
  ^dma1:
    %1 = aie.dma_start(MM2S, 2, ^bd17, ^dma2, repeat_count = 300)
  ^dma2:
    %2 = aie.dma_start(S2MM, 0, ^bd1, ^end)
  ^bd0:
    aie.dma_bd(%ext : memref<1024xi32> offset = 0 len = 1024) {bd_id = 0 : i32}
    aie.next_bd ^end
  ^bd17:
    aie.dma_bd(%ext : memref<1024xi32> offset = 0 len = 512 sizes = [4, 8, 16] strides = [256, 32, 1]) {bd_id = 17 : i32, burst_length = 256 : i32}
    aie.next_bd ^bd18
  ^bd18:
    aie.dma_bd(%ext : memref<1024xi32> offset = 512 len = 512) {bd_id = 18 : i32}
    aie.next_bd ^end
  ^bd1:
    aie.dma_bd(%ext : memref<1024xi32> offset = 0 len = 256) {bd_id = 1 : i32}
    aie.next_bd ^end
  ^end:
    aie.end
  }

  // Memtile (1,1): MM2S 0 reads the west memtile's buffer and acquires its
  // lock; S2MM 5 writes its own buffer. Both use BD 2 of their own pools.
  aie.memtile_dma(%mem1) {
    %0 = aie.dma_start(MM2S, 0, ^bd0, ^dma1)
  ^dma1:
    %1 = aie.dma_start(S2MM, 5, ^bd1, ^end)
  ^bd0:
    %c1 = arith.constant 1 : i32
    aie.use_lock(%ml0, AcquireGreaterEqual, %c1)
    aie.dma_bd(%mbuf0 : memref<512xi32> offset = 0 len = 512 sizes = [4, 8, 16] strides = [128, 16, 1]) {bd_id = 2 : i32}
    aie.use_lock(%ml1, Release, %c1)
    aie.next_bd ^bd0
  ^bd1:
    %c1b = arith.constant 1 : i32
    aie.use_lock(%ml2, AcquireGreaterEqual, %c1b)
    aie.dma_bd(%mbuf1 : memref<256xi32> offset = 0 len = 256) {bd_id = 2 : i32}
    aie.use_lock(%ml1, Release, %c1b)
    aie.next_bd ^bd1
  ^end:
    aie.end
  }

  // Core tile DMA: S2MM 1 into the tile's own memory.
  aie.mem(%core) {
    %0 = aie.dma_start(S2MM, 1, ^bd0, ^end)
  ^bd0:
    %c1 = arith.constant 1 : i32
    aie.use_lock(%cl0, AcquireGreaterEqual, %c1)
    aie.dma_bd(%cbuf : memref<128xi32> offset = 0 len = 128 sizes = [8, 16] strides = [16, 1]) {bd_id = 4 : i32}
    aie.use_lock(%cl1, Release, %c1)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
}
