//===- read-decoded-bfp16.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --optimize-aievec="aie-target=aie2p" | FileCheck %s

// A DMA brings k as 4 bfp16ebs8 blocks, which the core decodes into bf16
// tiles that are only read whole by untransposed conversions. The matmuls
// load the blocks instead (here as a load stream), the decode loop and the
// bf16 tile buffer are removed, and the lock release of the block buffer
// moves after the reads.
// CHECK-LABEL: aie.device(npu2) @decoded
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aie.use_lock(%{{.*}}, AcquireGreaterEqual
// CHECK: aievec.fifo_start
// CHECK: scf.for
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aievec.matmul_aie2p_bfp16
// CHECK: aie.use_lock(%{{.*}}, Release
aie.device(npu2) @decoded {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The tiles are converted transposed, which the blocks cannot provide, so
// the decode stays.
// CHECK-LABEL: aie.device(npu2) @transposed
// CHECK: arith.sitofp
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @transposed {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %kv = vector.transfer_read %k[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv transpose : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
      %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    }
    aie.end
  }
}

// -----

// The tiles are also used as bf16 values, so the decode stays.
// CHECK-LABEL: aie.device(npu2) @other_use
// CHECK: arith.sitofp
// CHECK-NOT: aievec.load_bfp16 %kb
aie.device(npu2) @other_use {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
        %kf = vector.shape_cast %kv : vector<8x8xbf16> to vector<64xbf16>
        vector.transfer_write %kf, %q[%c0] {in_bounds = [true]} : vector<64xbf16>, memref<64xbf16>
      }
    }
    aie.end
  }
}

// -----

// The block buffer's lock is acquired again between the decode and the
// reads, so the release cannot move past it and the decode stays.
// CHECK-LABEL: aie.device(npu2) @lock_between
// CHECK: arith.sitofp
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @lock_between {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %kv = vector.transfer_read %k[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
      %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    }
    aie.end
  }
}

// -----

// No DMA writes the blocks, so they are not known to be complete bfp16
// blocks and the decode stays.
// CHECK-LABEL: aie.device(npu2) @not_from_dma
// CHECK: arith.sitofp
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @not_from_dma {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %kv = vector.transfer_read %k[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
      %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    }
    aie.end
  }
}

// -----

// Each tile is the lhs of two bf16 matmuls. Their expansion converts it
// once, so both matmuls use the one read of its block.
// CHECK-LABEL: aie.device(npu2) @two_uses
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: %{{.*}}, %{{.*}}, %{{.*}}, %[[M:[^,]*]], %[[E:[^ ]*]] = aievec.fifo_ld_pop_bfp16
// CHECK: aievec.matmul_aie2p_bfp16 %[[M]], %[[E]],
// CHECK: aievec.matmul_aie2p_bfp16 %[[M]], %[[E]],
aie.device(npu2) @two_uses {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true, true]} : memref<4x8x8xbf16>, vector<1x8x8xbf16>
        %kt = vector.shape_cast %kv : vector<1x8x8xbf16> to vector<8x8xbf16>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %r0 = aievec.matmul_aie2p %kt, %qt, %a : vector<8x8xbf16>, vector<8x8xbf16> into vector<8x8xf32>
        %r1 = aievec.matmul_aie2p %kt, %qt, %r0 : vector<8x8xbf16>, vector<8x8xbf16> into vector<8x8xf32>
        %rv = vector.shape_cast %r1 : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The decode loop also counts its rows, and the count is used after it,
// so the loop cannot be removed and the decode stays.
// CHECK-LABEL: aie.device(npu2) @nest_result
// CHECK: arith.sitofp
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @nest_result {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %cnt = aie.buffer(%t) {sym_name = "cnt"} : memref<1xindex>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      %n = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (index) {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
        %a1 = arith.addi %a, %c1 : index
        scf.yield %a1 : index
      }
      memref.store %n, %cnt[%c0] : memref<1xindex>
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The core changes a byte of the blocks after decoding them, so the
// decoded tiles differ from the blocks and the decode stays.
// CHECK-LABEL: aie.device(npu2) @bytes_written
// CHECK: arith.sitofp
// CHECK-NOT: aievec.load_bfp16
aie.device(npu2) @bytes_written {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      %z8 = arith.constant 0 : i8
      memref.store %z8, %kb[%c0, %c0, %c1] : memref<4x8x9xi8>
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// A tile is read before the release of the blocks' lock and converted
// after it. The block is loaded where the tile is read, before the release.
// CHECK-LABEL: aie.device(npu2) @release_first
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aievec.load_bfp16
// CHECK: aie.use_lock(%{{.*}}, Release
// CHECK-NOT: aievec.load_bfp16
// CHECK: aievec.matmul_aie2p_bfp16
aie.device(npu2) @release_first {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      %k0 = vector.transfer_read %k[%c0, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      aie.use_lock(%lkp, Release, %one)
      %k0m, %k0e = aievec.to_bfp16 %k0 : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %a0v = vector.transfer_read %acc[%c0, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a0 = vector.shape_cast %a0v : vector<64xf32> to vector<8x8xf32>
      %r0 = aievec.matmul_aie2p_bfp16 %k0m, %k0e, %k0m, %k0e, %a0 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %r0v = vector.shape_cast %r0 : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %r0v, %acc[%c0, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    aie.end
  }
}

// -----

// One tile read feeds conversions in two loops. Both use one load of the
// block.
// CHECK-LABEL: aie.device(npu2) @two_convs
// CHECK-NOT: arith.sitofp
// CHECK: %{{.*}}, %{{.*}}, %{{.*}}, %[[M:[^,]*]], %[[E:[^ ]*]] = aievec.fifo_ld_pop_bfp16
// CHECK: aievec.matmul_aie2p_bfp16 %{{.*}}, %{{.*}}, %[[M]], %[[E]]
// CHECK: aievec.matmul_aie2p_bfp16 %{{.*}}, %{{.*}}, %[[M]], %[[E]]
aie.device(npu2) @two_convs {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        scf.for %u0 = %c0 to %c1 step %c1 {
          %km0, %ke0 = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
          %av0 = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
          %a0 = vector.shape_cast %av0 : vector<64xf32> to vector<8x8xf32>
          %res0 = aievec.matmul_aie2p_bfp16 %qm, %qe, %km0, %ke0, %a0 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
          %rv0 = vector.shape_cast %res0 : vector<8x8xf32> to vector<64xf32>
          vector.transfer_write %rv0, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
        }
        scf.for %u1 = %c0 to %c1 step %c1 {
          %km1, %ke1 = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
          %av1 = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
          %a1 = vector.shape_cast %av1 : vector<64xf32> to vector<8x8xf32>
          %res1 = aievec.matmul_aie2p_bfp16 %qm, %qe, %km1, %ke1, %a1 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
          %rv1 = vector.shape_cast %res1 : vector<8x8xf32> to vector<64xf32>
          vector.transfer_write %rv1, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
        }
      }
    }
    aie.end
  }
}

// -----

// kb's DMA chain acquires the lock that guards kb on the block before kb's
// own. The core's release of that lock moves after the reads of the blocks.
// CHECK-LABEL: aie.device(npu2) @bd_chain
// CHECK: aie.core
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aie.use_lock(%{{.*}}, Release
aie.device(npu2) @bd_chain {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %other = aie.buffer(%t) {sym_name = "other"} : memref<64xi8>
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%other : memref<64xi8> offset = 0 len = 64)
    aie.next_bd ^bd1
  ^bd1:
    %m2 = arith.constant 1 : i32
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m2)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// kb's DMA chain also moves vb, under locks of its own. Using vb's locks
// between the decode and the reads does not touch kb, so the matmuls still
// read kb's blocks.
// CHECK-LABEL: aie.device(npu2) @shared_chain
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aievec.fifo_ld_pop_bfp16
aie.device(npu2) @shared_chain {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %vbytes = aie.buffer(%t) {sym_name = "vb"} : memref<288xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %lv = aie.lock(%t, 2) {init = 0 : i32}
  %lvp = aie.lock(%t, 3) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bdv
  ^bdv:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%lvp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%vbytes : memref<288xi8> offset = 0 len = 288)
    aie.use_lock(%lv, Release, %m2)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      aie.use_lock(%lv, AcquireGreaterEqual, %one)
      aie.use_lock(%lvp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The core decodes two block buffers into the same tiles in turn, as when a
// loop over ping-pong buffers is unrolled. Each decode serves the reads up to
// the next one, so the first reads load kb0's blocks and the second kb1's,
// each release moves after its own reads, and the tiles are removed.
// CHECK-LABEL: aie.device(npu2) @ping_pong
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: memref.collapse_shape %kb0
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aie.use_lock(%{{.*}}, Release
// CHECK-NEXT: aie.use_lock(%{{.*}}, AcquireGreaterEqual
// CHECK: memref.collapse_shape %kb1
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aie.use_lock(%{{.*}}, Release
// CHECK-NOT: arith.sitofp
aie.device(npu2) @ping_pong {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kb1 = aie.buffer(%t) {sym_name = "kb1"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 2 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd1
  ^bd1:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%kb1 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m2)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb1[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb1[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The loop body reads the tiles before its first decode, so that read sees
// the decode of kb1 from the previous iteration. The decodes stay.
// CHECK-LABEL: aie.device(npu2) @pp_read_first
// CHECK: arith.sitofp
// CHECK: arith.sitofp
// CHECK-NOT: aievec.load_bfp16
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
aie.device(npu2) @pp_read_first {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kb1 = aie.buffer(%t) {sym_name = "kb1"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 2 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd1
  ^bd1:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%kb1 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m2)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb1[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb1[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The second decode is in a loop that runs once, so it runs whenever that
// loop does: the reads in the loop see it, and the reads before the loop the
// first decode. Both decodes go.
// CHECK-LABEL: aie.device(npu2) @pp_other_block
// CHECK-NOT: arith.sitofp
// CHECK: memref.collapse_shape %kb0
// CHECK: aievec.fifo_start
// CHECK: memref.collapse_shape %kb1
// CHECK: aievec.fifo_start
aie.device(npu2) @pp_other_block {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kb1 = aie.buffer(%t) {sym_name = "kb1"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 2 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd1
  ^bd1:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%kb1 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m2)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      scf.for %h = %c0 to %c1 step %c1 {
        aie.use_lock(%lk, AcquireGreaterEqual, %one)
        scf.for %i = %c0 to %c4 step %c1 {
          scf.for %r = %c0 to %c8 step %c1 {
            scf.for %cc = %c0 to %c8 step %c1 {
              %e8 = memref.load %kb1[%i, %r, %c0] : memref<4x8x9xi8>
              %c1x = arith.addi %cc, %c1 : index
              %m8 = memref.load %kb1[%i, %r, %c1x] : memref<4x8x9xi8>
              %ez = arith.extui %e8 : i8 to i32
              %eb = arith.subi %ez, %c6 : i32
              %es = arith.shli %eb, %c23 : i32
              %sc = arith.bitcast %es : i32 to f32
              %mf = arith.sitofp %m8 : i8 to f32
              %v = arith.mulf %mf, %sc : f32
              %vb = arith.truncf %v : f32 to bf16
              memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
            }
          }
        }
        aie.use_lock(%lkp, Release, %one)
        scf.for %j = %c0 to %c4 step %c1 {
          %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
          %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
          %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
          %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
          %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
          %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
          vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
        }
      }
    }
    aie.end
  }
}

// -----

// The second decode stores inside a loop that runs no times in the first
// iteration, so it may not overwrite the tiles and the reads after it may see
// the first decode. The decodes stay.
// CHECK-LABEL: aie.device(npu2) @pp_extra_loop
// CHECK: arith.sitofp
// CHECK: arith.sitofp
// CHECK-NOT: aievec.load_bfp16
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
aie.device(npu2) @pp_extra_loop {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kb1 = aie.buffer(%t) {sym_name = "kb1"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 2 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd1
  ^bd1:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%kb1 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m2)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %z = %c0 to %blk step %c1 {
          scf.for %r = %c0 to %c8 step %c1 {
            scf.for %cc = %c0 to %c8 step %c1 {
              %e8 = memref.load %kb1[%i, %r, %c0] : memref<4x8x9xi8>
              %c1x = arith.addi %cc, %c1 : index
              %m8 = memref.load %kb1[%i, %r, %c1x] : memref<4x8x9xi8>
              %ez = arith.extui %e8 : i8 to i32
              %eb = arith.subi %ez, %c6 : i32
              %es = arith.shli %eb, %c23 : i32
              %sc = arith.bitcast %es : i32 to f32
              %mf = arith.sitofp %m8 : i8 to f32
              %v = arith.mulf %mf, %sc : f32
              %vb = arith.truncf %v : f32 to bf16
              memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
            }
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The lock for kb1 is acquired before the reads of the first decode, so the
// release after it cannot move past them and that decode stays. The second
// decode is still replaced.
// CHECK-LABEL: aie.device(npu2) @pp_lock_early
// CHECK: aie.core
// CHECK: memref.load %kb0
// CHECK: arith.sitofp
// CHECK: memref.collapse_shape %kb1
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK-NOT: arith.sitofp
aie.device(npu2) @pp_lock_early {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kb1 = aie.buffer(%t) {sym_name = "kb1"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 2 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd1
  ^bd1:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%kb1 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m2)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb1[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb1[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The core also writes the tiles between the two decodes, but the second
// decode writes every tile before any read after that write: no read sees
// it. Both decodes go; the write stays.
// CHECK-LABEL: aie.device(npu2) @pp_write_between
// CHECK-NOT: arith.sitofp
// CHECK: aievec.fifo_start
// CHECK: vector.transfer_write %{{.*}}, %{{.*}}[%{{.*}}] {in_bounds = [true]} : vector<64xbf16>, memref<256xbf16>
// CHECK: aievec.fifo_start
aie.device(npu2) @pp_write_between {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kb1 = aie.buffer(%t) {sym_name = "kb1"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 2 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd1
  ^bd1:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%kb1 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m2)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      %kw = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %k2 = memref.collapse_shape %k [[0, 1, 2]] : memref<4x8x8xbf16> into memref<256xbf16>
      vector.transfer_write %kw, %k2[%c0] {in_bounds = [true]} : vector<64xbf16>, memref<256xbf16>
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb1[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb1[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}



// -----

// The blocks of %kb0 are decoded, then a loop reads the tiles and decodes
// %kc into them after the reads: from its second iteration on, a read sees
// that decode. The decode of %kb0 stays.
// CHECK-LABEL: aie.device(npu2) @rd_loop_carried
// CHECK: memref.load %kb0
// CHECK-NOT: aievec.load_bfp16
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
aie.device(npu2) @rd_loop_carried {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kc = aie.buffer(%t) {sym_name = "kc"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %h = %c0 to %c4 step %c1 {
        scf.for %j = %c0 to %c4 step %c1 {
          %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
          %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
          %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
          %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
          %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
          %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
          vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
        }
        scf.for %i = %c0 to %c4 step %c1 {
          scf.for %r = %c0 to %c8 step %c1 {
            scf.for %cc = %c0 to %c8 step %c1 {
              %e8 = memref.load %kc[%i, %r, %c0] : memref<4x8x9xi8>
              %c1x = arith.addi %cc, %c1 : index
              %m8 = memref.load %kc[%i, %r, %c1x] : memref<4x8x9xi8>
              %ez = arith.extui %e8 : i8 to i32
              %eb = arith.subi %ez, %c6 : i32
              %es = arith.shli %eb, %c23 : i32
              %sc = arith.bitcast %es : i32 to f32
              %mf = arith.sitofp %m8 : i8 to f32
              %v = arith.mulf %mf, %sc : f32
              %vb = arith.truncf %v : f32 to bf16
              memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
            }
          }
        }
      }
    }
    aie.end
  }
}

// -----

// The second reads see a write that need not write every tile, so they may
// see the decode too: it stays.
// CHECK-LABEL: aie.device(npu2) @rd_partial_write
// CHECK: memref.load %kb0
// CHECK-NOT: aievec.load_bfp16
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
aie.device(npu2) @rd_partial_write {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kc = aie.buffer(%t) {sym_name = "kc"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      %kf = memref.collapse_shape %k [[0, 1, 2]] : memref<4x8x8xbf16> into memref<256xbf16>
      %kw = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      vector.transfer_write %kw, %kf[%c0] {in_bounds = [true]} : vector<64xbf16>, memref<256xbf16>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// A loop that runs once decodes %kc, then %kb0, and reads; the reads after
// the loop see the decode of %kb0 too, which stays.
// CHECK-LABEL: aie.device(npu2) @rd_after_loop
// CHECK: memref.load %kb0
// CHECK-NOT: aievec.load_bfp16
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
aie.device(npu2) @rd_after_loop {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kc = aie.buffer(%t) {sym_name = "kc"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      scf.for %h = %c0 to %c1 step %c1 {
        scf.for %i = %c0 to %c4 step %c1 {
          scf.for %r = %c0 to %c8 step %c1 {
            scf.for %cc = %c0 to %c8 step %c1 {
              %e8 = memref.load %kc[%i, %r, %c0] : memref<4x8x9xi8>
              %c1x = arith.addi %cc, %c1 : index
              %m8 = memref.load %kc[%i, %r, %c1x] : memref<4x8x9xi8>
              %ez = arith.extui %e8 : i8 to i32
              %eb = arith.subi %ez, %c6 : i32
              %es = arith.shli %eb, %c23 : i32
              %sc = arith.bitcast %es : i32 to f32
              %mf = arith.sitofp %m8 : i8 to f32
              %v = arith.mulf %mf, %sc : f32
              %vb = arith.truncf %v : f32 to bf16
              memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
            }
          }
        }
        aie.use_lock(%lk, AcquireGreaterEqual, %one)
        scf.for %i = %c0 to %c4 step %c1 {
          scf.for %r = %c0 to %c8 step %c1 {
            scf.for %cc = %c0 to %c8 step %c1 {
              %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
              %c1x = arith.addi %cc, %c1 : index
              %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
              %ez = arith.extui %e8 : i8 to i32
              %eb = arith.subi %ez, %c6 : i32
              %es = arith.shli %eb, %c23 : i32
              %sc = arith.bitcast %es : i32 to f32
              %mf = arith.sitofp %m8 : i8 to f32
              %v = arith.mulf %mf, %sc : f32
              %vb = arith.truncf %v : f32 to bf16
              memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
            }
          }
        }
        aie.use_lock(%lkp, Release, %one)
        scf.for %j = %c0 to %c4 step %c1 {
          %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
          %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
          %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
          %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
          %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
          %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
          vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
        }
      }
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The same, with the reads after the loop only after a decode of %kc that
// runs whenever the loop does: they do not see the decode of %kb0, which
// goes.
// CHECK-LABEL: aie.device(npu2) @rd_covered
// CHECK-NOT: memref.load %kb0
// CHECK: aievec.fifo_start
aie.device(npu2) @rd_covered {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kc = aie.buffer(%t) {sym_name = "kc"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      scf.for %h = %c0 to %c1 step %c1 {
        scf.for %i = %c0 to %c4 step %c1 {
          scf.for %r = %c0 to %c8 step %c1 {
            scf.for %cc = %c0 to %c8 step %c1 {
              %e8 = memref.load %kc[%i, %r, %c0] : memref<4x8x9xi8>
              %c1x = arith.addi %cc, %c1 : index
              %m8 = memref.load %kc[%i, %r, %c1x] : memref<4x8x9xi8>
              %ez = arith.extui %e8 : i8 to i32
              %eb = arith.subi %ez, %c6 : i32
              %es = arith.shli %eb, %c23 : i32
              %sc = arith.bitcast %es : i32 to f32
              %mf = arith.sitofp %m8 : i8 to f32
              %v = arith.mulf %mf, %sc : f32
              %vb = arith.truncf %v : f32 to bf16
              memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
            }
          }
        }
      }
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The tiles decoded from kb1 are also used as bf16 values, so that decode
// stays. The reads before it only see the decode of kb0, which is still
// replaced.
// CHECK-LABEL: aie.device(npu2) @pp_second_unconverted
// CHECK: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: memref.collapse_shape %kb0
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: memref.load %kb1
// CHECK: arith.sitofp
// CHECK: memref.store %{{.*}}, %k[
// CHECK-NOT: aievec.fifo_ld_pop_bfp16
aie.device(npu2) @pp_second_unconverted {
  %t = aie.tile(0, 2)
  %kb0 = aie.buffer(%t) {sym_name = "kb0"} : memref<4x8x9xi8>
  %kb1 = aie.buffer(%t) {sym_name = "kb1"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 2) {init = 2 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
  ^bd0:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb0 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd1
  ^bd1:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%kb1 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m2)
    aie.next_bd ^bd0
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %blk = %c0 to %c8 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb0[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb0[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb1[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb1[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
        %kf = vector.shape_cast %kv : vector<8x8xbf16> to vector<64xbf16>
        vector.transfer_write %kf, %q[%c0] {in_bounds = [true]} : vector<64xbf16>, memref<64xbf16>
      }
    }
    aie.end
  }
}

// -----

// The same with f32 tiles: the decode makes f32 values, which the
// conversions round to bfp16. The blocks are loaded instead.
// CHECK-LABEL: aie.device(npu2) @decoded_f32
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aievec.matmul_aie2p_bfp16
aie.device(npu2) @decoded_f32 {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xf32>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            memref.store %v, %k[%i, %r, %cc] : memref<4x8x8xf32>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %fz {in_bounds = [true, true]} : memref<4x8x8xf32>, vector<8x8xf32>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xf32> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// A tile read with a leading unit dim is a whole tile too.
// CHECK-LABEL: aie.device(npu2) @decoded_unit_dim
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aievec.matmul_aie2p_bfp16
aie.device(npu2) @decoded_unit_dim {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv1 = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true, true]} : memref<4x8x8xbf16>, vector<1x8x8xbf16>
        %kv = vector.shape_cast %kv1 : vector<1x8x8xbf16> to vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----
// The blocks in a flat byte buffer at any multiple of the block size apart,
// here 144 bytes (every other block slot). The matmul loads the block of the
// tile it reads, tile 2 at byte 288.
// CHECK-LABEL: aie.device(npu2) @decoded_flat
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: %[[OFF:.*]] = arith.constant 288 : index
// CHECK: aievec.load_bfp16 %{{.*}}[%[[OFF]]]
// CHECK: aievec.matmul_aie2p_bfp16
aie.device(npu2) @decoded_flat {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 64)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %eo = affine.apply affine_map<(d0, d1) -> (d0 * 144 + d1 * 9)>(%i, %r)
            %mo = affine.apply affine_map<(d0, d1, d2) -> (d0 * 144 + d1 * 9 + d2 + 1)>(%i, %r, %cc)
            %e8 = memref.load %kb[%eo] : memref<576xi8>
            %m8 = memref.load %kb[%mo] : memref<576xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %k[%c2, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.use_lock(%lkp, Release, %one)
    aie.end
  }
}

// -----
// Blocks 80 bytes apart do not start at block boundaries: not matched.
// CHECK-LABEL: aie.device(npu2) @decoded_flat_misaligned
// CHECK: sym_name = "k"
// CHECK: arith.sitofp
aie.device(npu2) @decoded_flat_misaligned {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 64)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %eo = affine.apply affine_map<(d0, d1) -> (d0 * 80 + d1 * 9)>(%i, %r)
            %mo = affine.apply affine_map<(d0, d1, d2) -> (d0 * 80 + d1 * 9 + d2 + 1)>(%i, %r, %cc)
            %e8 = memref.load %kb[%eo] : memref<576xi8>
            %m8 = memref.load %kb[%mo] : memref<576xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %k[%c2, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.use_lock(%lkp, Release, %one)
    aie.end
  }
}

// -----
// Rows of a block 8 bytes apart are not bfp16ebs8 rows: not matched.
// CHECK-LABEL: aie.device(npu2) @decoded_flat_rows
// CHECK: sym_name = "k"
// CHECK: arith.sitofp
aie.device(npu2) @decoded_flat_rows {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 64)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %eo = affine.apply affine_map<(d0, d1) -> (d0 * 144 + d1 * 8)>(%i, %r)
            %mo = affine.apply affine_map<(d0, d1, d2) -> (d0 * 144 + d1 * 8 + d2 + 1)>(%i, %r, %cc)
            %e8 = memref.load %kb[%eo] : memref<576xi8>
            %m8 = memref.load %kb[%mo] : memref<576xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %k[%c2, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.use_lock(%lkp, Release, %one)
    aie.end
  }
}

// -----
// Unit dims of the tile buffer, stored at index 0.
// CHECK-LABEL: aie.device(npu2) @decoded_unit_dims
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: %[[OFF:.*]] = arith.constant 144 : index
// CHECK: aievec.load_bfp16 %{{.*}}[%[[OFF]]]
aie.device(npu2) @decoded_unit_dims {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<1x4x1x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 64)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %m1i = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %m1i] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%c0, %i, %c0, %r, %cc] : memref<1x4x1x8x8xbf16>
          }
        }
      }
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %k[%c0, %c2, %c0, %c0, %c0], %bz {in_bounds = [true, true]} : memref<1x4x1x8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.use_lock(%lkp, Release, %one)
    aie.end
  }
}

// -----
// The tiles read through a view of part of the buffer: the read's tile is
// counted from the start of the buffer (tile 2, the view's first).
// CHECK-LABEL: aie.device(npu2) @decoded_subview
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK-NOT: memref.subview
// CHECK: %[[OFF:.*]] = arith.constant 144 : index
// CHECK: aievec.load_bfp16 %{{.*}}[%[[OFF]]]
aie.device(npu2) @decoded_subview {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 64)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %m1i = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %m1i] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
    %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
    %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %sv = memref.subview %k[2, 0, 0] [2, 8, 8] [1, 1, 1] : memref<4x8x8xbf16> to memref<2x8x8xbf16, strided<[64, 8, 1], offset: 128>>
    %flat = memref.collapse_shape %sv [[0, 1, 2]] : memref<2x8x8xbf16, strided<[64, 8, 1], offset: 128>> into memref<128xbf16, strided<[1], offset: 128>>
    %kv = vector.transfer_read %flat[%c0], %bz {in_bounds = [true]} : memref<128xbf16, strided<[1], offset: 128>>, vector<64xbf16>
    %kv2 = vector.shape_cast %kv : vector<64xbf16> to vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv2 : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %acc[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %acc[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    aie.use_lock(%lkp, Release, %one)
    aie.end
  }
}

// -----

// The blocks come in a flat byte buffer, as a core's buffer for a channel
// holds them, and the decode reads it through a view of its blocks laid out
// contiguously: the same as reading the buffer.
// CHECK-LABEL: aie.device(npu2) @decoded_through_view
// CHECK-NOT: sym_name = "k"
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aievec.fifo_start
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aievec.matmul_aie2p_bfp16
aie.device(npu2) @decoded_through_view {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<288xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<288xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %kv3 = memref.reinterpret_cast %kb to offset: [0], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<288xi8> to memref<4x8x9xi8, strided<[72, 9, 1]>>
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kv3[%i, %r, %c0] : memref<4x8x9xi8, strided<[72, 9, 1]>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kv3[%i, %r, %c1x] : memref<4x8x9xi8, strided<[72, 9, 1]>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// A view that skips bytes between its blocks (72-byte blocks 144 bytes
// apart, as a K half of an A tile takes every other run of a tile's
// blocks): the blocks are loaded where the view has them.
// CHECK-LABEL: aie.device(npu2) @view_with_gaps
// CHECK-NOT: arith.sitofp
// CHECK: aievec.matmul_aie2p_bfp16
aie.device(npu2) @view_with_gaps {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 576)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %kv3 = memref.reinterpret_cast %kb to offset: [0], sizes: [4, 8, 9], strides: [144, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[144, 9, 1]>>
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kv3[%i, %r, %c0] : memref<4x8x9xi8, strided<[144, 9, 1]>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kv3[%i, %r, %c1x] : memref<4x8x9xi8, strided<[144, 9, 1]>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The matmul is a function of its own, which every call hands tiles
// decoded just before. The function takes the blocks
// instead and loads them; each call passes the block buffer, whose release
// moves after the call, and the decodes and the tile buffer go.
// CHECK-LABEL: aie.device(npu2) @through_call
// CHECK-NOT: sym_name = "k"
// CHECK: func.func private @mm(%{{.*}}: memref<4x8x9xi8>
// CHECK: %[[F:.*]] = memref.collapse_shape %{{.*}} {{\[}}[0, 1, 2]] : memref<4x8x9xi8> into memref<288xi8>
// CHECK: aievec.fifo_start %[[F]]
// CHECK: scf.for
// CHECK-NOT: aievec.to_bfp16
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aievec.matmul_aie2p_bfp16
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aie.use_lock(%{{.*}}, AcquireGreaterEqual
// CHECK-NEXT: call @mm(%{{.*}}, %{{.*}}) : (memref<4x8x9xi8>, memref<4x64xf32>) -> ()
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release
aie.device(npu2) @through_call {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The function is also called with tiles nothing decodes: it keeps reading
// tiles, and the decode stays.
// CHECK-LABEL: aie.device(npu2) @call_without_decode
// CHECK: func.func private @mm(%{{.*}}: memref<8x8xbf16>
// CHECK: aie.core
// CHECK: arith.sitofp
aie.device(npu2) @call_without_decode {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %k2 = aie.buffer(%t) {sym_name = "k2"} : memref<8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      func.call @mm(%k2, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
      aie.use_lock(%lkp, Release, %one)
    }
    aie.end
  }
}

// -----

// The function writes the tiles it is given: they are no copy of the blocks,
// and the decode stays.
// CHECK-LABEL: aie.device(npu2) @call_writes_tiles
// CHECK: func.func private @mm(%{{.*}}: memref<8x8xbf16>
// CHECK: aie.core
// CHECK: arith.sitofp
aie.device(npu2) @call_writes_tiles {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %bz8 = arith.constant dense<0.0> : vector<8x8xbf16>
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
      vector.transfer_write %bz8, %x[%c0, %c0] {in_bounds = [true, true]} : vector<8x8xbf16>, memref<8x8xbf16>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The same, the buffers in the core's memory space, which the calls cast
// away (as a core passes its own buffer to a function): the call passes the
// blocks cast the same way.
// CHECK-LABEL: aie.device(npu2) @through_space_cast
// CHECK: func.func private @mm(%{{.*}}: memref<4x8x9xi8>
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: %[[C:.*]] = memref.memory_space_cast %{{.*}} : memref<4x8x9xi8, 2 : i32> to memref<4x8x9xi8>
// CHECK: call @mm(%[[C]], %{{.*}})
aie.device(npu2) @through_space_cast {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8, 2 : i32>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16, 2 : i32>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8, 2 : i32> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    %kc = memref.memory_space_cast %k : memref<4x8x8xbf16, 2 : i32> to memref<4x8x8xbf16>
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8, 2 : i32>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8, 2 : i32>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16, 2 : i32>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%kc, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The function reads the tiles through a flat view of them: the same.
// CHECK-LABEL: aie.device(npu2) @call_reads_view
// CHECK: func.func private @mm(%{{.*}}: memref<4x8x9xi8>
// CHECK-NOT: memref<256xbf16>
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: call @mm(%{{.*}}, %{{.*}}) : (memref<4x8x9xi8>, memref<4x64xf32>) -> ()
aie.device(npu2) @call_reads_view {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %xf = memref.collapse_shape %x [[0, 1, 2]] : memref<4x8x8xbf16> into memref<256xbf16>
    %c64 = arith.constant 64 : index
    scf.for %j = %c0 to %c4 step %c1 {
      %o = arith.muli %j, %c64 : index
      %kf = vector.transfer_read %xf[%o], %bz {in_bounds = [true]} : memref<256xbf16>, vector<64xbf16>
      %kv = vector.shape_cast %kf : vector<64xbf16> to vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// A view whose rows of a block are 18 bytes apart: no 72 bytes of it are a
// block, and the decode stays.
// CHECK-LABEL: aie.device(npu2) @rows_with_gaps
// CHECK: arith.sitofp
aie.device(npu2) @rows_with_gaps {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 576)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %kv3 = memref.reinterpret_cast %kb to offset: [0], sizes: [4, 8, 9], strides: [144, 18, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[144, 18, 1]>>
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kv3[%i, %r, %c0] : memref<4x8x9xi8, strided<[144, 18, 1]>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kv3[%i, %r, %c1x] : memref<4x8x9xi8, strided<[144, 18, 1]>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// A function that reads a K half of a tile: the calls pass tiles decoded from blocks at different offsets of their buffer (here
// its two halves). The function takes the buffer and where the blocks
// start, which each call passes, and reads the blocks from there as one
// stream.
// CHECK-LABEL: aie.device(npu2) @through_call_halves
// CHECK: func.func private @mm(%[[B:.*]]: memref<576xi8>, %{{.*}}: memref<4x64xf32>, %[[S:.*]]: index)
// CHECK: aievec.fifo_start %[[B]][%[[S]]]
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[C1:.*]] = arith.constant 288 : index
// CHECK: call @mm(%{{.*}}, %{{.*}}, %[[C0]]) : (memref<576xi8>, memref<4x64xf32>, index) -> ()
// CHECK: call @mm(%{{.*}}, %{{.*}}, %[[C1]]) : (memref<576xi8>, memref<4x64xf32>, index) -> ()
aie.device(npu2) @through_call_halves {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 576)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    %h0 = memref.reinterpret_cast %kb to offset: [0], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[72, 9, 1], offset: 0>>
    %h1 = memref.reinterpret_cast %kb to offset: [288], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[72, 9, 1], offset: 288>>
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %h0[%i, %r, %c0] : memref<4x8x9xi8, strided<[72, 9, 1], offset: 0>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %h0[%i, %r, %c1x] : memref<4x8x9xi8, strided<[72, 9, 1], offset: 0>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %h1[%i, %r, %c0] : memref<4x8x9xi8, strided<[72, 9, 1], offset: 288>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %h1[%i, %r, %c1x] : memref<4x8x9xi8, strided<[72, 9, 1], offset: 288>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// @through_call_halves with argument attributes on the function: they stay on
// their arguments, and the added offset argument has none.
// CHECK-LABEL: aie.device(npu2) @through_call_halves_arg_attrs
// CHECK: func.func private @mm(%[[B:.*]]: memref<576xi8> {llvm.noalias}, %{{.*}}: memref<4x64xf32> {llvm.noalias}, %[[S:.*]]: index)
// CHECK: aievec.fifo_start %[[B]][%[[S]]]
// CHECK: aievec.fifo_ld_pop_bfp16
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[C1:.*]] = arith.constant 288 : index
// CHECK: call @mm(%{{.*}}, %{{.*}}, %[[C0]]) : (memref<576xi8>, memref<4x64xf32>, index) -> ()
// CHECK: call @mm(%{{.*}}, %{{.*}}, %[[C1]]) : (memref<576xi8>, memref<4x64xf32>, index) -> ()
aie.device(npu2) @through_call_halves_arg_attrs {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 576)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16> {llvm.noalias}, %a: memref<4x64xf32> {llvm.noalias}) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    %h0 = memref.reinterpret_cast %kb to offset: [0], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[72, 9, 1], offset: 0>>
    %h1 = memref.reinterpret_cast %kb to offset: [288], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[72, 9, 1], offset: 288>>
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %h0[%i, %r, %c0] : memref<4x8x9xi8, strided<[72, 9, 1], offset: 0>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %h0[%i, %r, %c1x] : memref<4x8x9xi8, strided<[72, 9, 1], offset: 0>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %h1[%i, %r, %c0] : memref<4x8x9xi8, strided<[72, 9, 1], offset: 288>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %h1[%i, %r, %c1x] : memref<4x8x9xi8, strided<[72, 9, 1], offset: 288>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The blocks read through a view of rows 576 bytes apart whose index the
// folding of a reshape split into dims: row x floordiv 288, column x mod
// 288. For every value the decode's loops take, x < 288: the first row,
// the blocks of @decoded.
// CHECK-LABEL: aie.device(npu2) @delinearized
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aievec.matmul_aie2p_bfp16
aie.device(npu2) @delinearized {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<1152xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<1152xi8> offset = 0 len = 1152)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    %kview = memref.reinterpret_cast %kb to offset: [0], sizes: [2, 288], strides: [576, 1] : memref<1152xi8> to memref<2x288xi8, strided<[576, 1]>>
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %eo = affine.apply affine_map<(i, r) -> ((i * 72 + r * 9) floordiv 288)>(%i, %r)
            %ei = affine.apply affine_map<(i, r) -> (i * 72 + r * 9 - ((i * 72 + r * 9) floordiv 288) * 288)>(%i, %r)
            %e8 = memref.load %kview[%eo, %ei] : memref<2x288xi8, strided<[576, 1]>>
            %mo = affine.apply affine_map<(i, r, c) -> ((i * 72 + r * 9 + c + 1) floordiv 288)>(%i, %r, %cc)
            %mi = affine.apply affine_map<(i, r, c) -> (i * 72 + r * 9 + c + 1 - ((i * 72 + r * 9 + c + 1) floordiv 288) * 288)>(%i, %r, %cc)
            %m8 = memref.load %kview[%mo, %mi] : memref<2x288xi8, strided<[576, 1]>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// One decoded buffer read by two calls (each into its own accumulator). The first call is passed no blocks, so it cannot
// change them: both calls take the blocks, and the release follows the
// second.
// CHECK-LABEL: aie.device(npu2) @two_calls_one_decode
// CHECK: func.func private @mm(%{{.*}}: memref<8x9xi8>
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: call @mm(%{{.*}}, %{{.*}}) : (memref<8x9xi8>, memref<64xf32>) -> ()
// CHECK-NEXT: call @mm(%{{.*}}, %{{.*}}) : (memref<8x9xi8>, memref<64xf32>) -> ()
// CHECK-NEXT: aie.use_lock(%{{.*}}, Release
aie.device(npu2) @two_calls_one_decode {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %acc2 = aie.buffer(%t) {sym_name = "acc2"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
      func.call @mm(%k, %acc2) : (memref<8x8xbf16>, memref<64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The core decodes another buffer's blocks into the tiles under an if,
// between the last decode in the call's block and the call: the call may see
// either. The function keeps the tiles.
// CHECK-LABEL: aie.device(npu2) @if_decode_before_call
// CHECK: func.func private @mm(%{{.*}}: memref<8x8xbf16>
// CHECK: arith.sitofp
aie.device(npu2) @if_decode_before_call {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %kb2 = aie.buffer(%t) {sym_name = "kb2"} : memref<8x9xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %first = arith.cmpi eq, %blk, %c0 : index
      scf.if %first {
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb2[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb2[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      }
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The call also passes the blocks, through a view, which the function may
// write before it reads the tiles. The function keeps the tiles.
// CHECK-LABEL: aie.device(npu2) @call_gets_bytes_view
// CHECK: func.func private @mm(%{{.*}}: memref<4x8x8xbf16>
// CHECK: arith.sitofp
aie.device(npu2) @call_gets_bytes_view {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>, %w: memref<288xi8>) {
    %z8 = arith.constant 0 : i8
    %i0 = arith.constant 0 : index
    memref.store %z8, %w[%i0] : memref<288xi8>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %kf = memref.collapse_shape %kb [[0, 1, 2]] : memref<4x8x9xi8> into memref<288xi8>
      func.call @mm(%k, %acc, %kf) : (memref<4x8x8xbf16>, memref<4x64xf32>, memref<288xi8>) -> ()
    }
    aie.end
  }
}

// -----

// The decode reads the blocks at an offset the core computes, which the
// function cannot see. The function keeps the tiles.
// CHECK-LABEL: aie.device(npu2) @dyn_offset_call
// CHECK: func.func private @mm(%{{.*}}: memref<4x8x8xbf16>
// CHECK: arith.sitofp
aie.device(npu2) @dyn_offset_call {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 576)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    %h0 = memref.reinterpret_cast %kb to offset: [0], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[72, 9, 1], offset: 0>>
    %h1 = memref.reinterpret_cast %kb to offset: [288], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[72, 9, 1], offset: 288>>
    scf.for %blk = %c0 to %c16 step %c1 {
      %c2 = arith.constant 2 : index
      %c288 = arith.constant 288 : index
      %par = arith.remui %blk, %c2 : index
      %o = arith.muli %par, %c288 : index
      %hd = memref.reinterpret_cast %kb to offset: [%o], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[72, 9, 1], offset: ?>>
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %hd[%i, %r, %c0] : memref<4x8x9xi8, strided<[72, 9, 1], offset: ?>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %hd[%i, %r, %c1x] : memref<4x8x9xi8, strided<[72, 9, 1], offset: ?>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The call passes the tiles twice: the function keeps them.
// CHECK-LABEL: aie.device(npu2) @call_passes_tiles_twice
// CHECK: func.func private @mm(%{{.*}}: memref<8x8xbf16>, %{{.*}}: memref<8x8xbf16>
// CHECK: arith.sitofp
aie.device(npu2) @call_passes_tiles_twice {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %y: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %k, %acc) : (memref<8x8xbf16>, memref<8x8xbf16>, memref<64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// Tiles with an initial value hold it before any decode: the function keeps
// them.
// CHECK-LABEL: aie.device(npu2) @tiles_initial_value
// CHECK: func.func private @mm(%{{.*}}: memref<8x8xbf16>
// CHECK: arith.sitofp
aie.device(npu2) @tiles_initial_value {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16> = dense<0.0>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// A DMA also fills the tiles: the function keeps them.
// CHECK-LABEL: aie.device(npu2) @tiles_dma_filled
// CHECK: func.func private @mm(%{{.*}}: memref<4x8x8xbf16>
// CHECK: arith.sitofp
aie.device(npu2) @tiles_dma_filled {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %lt = aie.lock(%t, 2) {init = 0 : i32}
  %ltp = aie.lock(%t, 3) {init = 1 : i32}
  %m = aie.mem(%t) {
    %1 = aie.dma_start(S2MM, 1, ^bdk, ^s0)
  ^bdk:
    %m2 = arith.constant 1 : i32
    aie.use_lock(%ltp, AcquireGreaterEqual, %m2)
    aie.dma_bd(%k : memref<4x8x8xbf16> offset = 0 len = 256)
    aie.use_lock(%lt, Release, %m2)
    aie.next_bd ^bdk
  ^s0:
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// Two decodes into the tiles before the call: the call is passed the blocks of
// the second.
// CHECK-LABEL: aie.device(npu2) @last_of_two_decodes
// CHECK: func.func private @mm(%{{.*}}: memref<8x9xi8>
// CHECK: call @mm(%kb2, %acc)
aie.device(npu2) @last_of_two_decodes {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %kb2 = aie.buffer(%t) {sym_name = "kb2"} : memref<8x9xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd2
  ^bd2:
    %m3 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m3)
    aie.dma_bd(%kb2 : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m3)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb2[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb2[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// Two calls, each after a decode of its own blocks laid out alike: each is
// passed its blocks.
// CHECK-LABEL: aie.device(npu2) @two_calls_same
// CHECK: func.func private @mm(%{{.*}}: memref<8x9xi8>
// CHECK: call @mm(%kb, %acc)
// CHECK: call @mm(%kb2, %acc)
aie.device(npu2) @two_calls_same {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %kb2 = aie.buffer(%t) {sym_name = "kb2"} : memref<8x9xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd2
  ^bd2:
    %m3 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m3)
    aie.dma_bd(%kb2 : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m3)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb2[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb2[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The same, with the second decode reading the blocks in the other order:
// one function cannot read both, so it keeps the tiles.
// CHECK-LABEL: aie.device(npu2) @calls_layouts_differ
// CHECK: func.func private @mm(%{{.*}}: memref<4x8x8xbf16>
// CHECK: arith.sitofp
aie.device(npu2) @calls_layouts_differ {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %kb2 = aie.buffer(%t) {sym_name = "kb2"} : memref<4x8x9xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd2
  ^bd2:
    %m3 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m3)
    aie.dma_bd(%kb2 : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m3)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %ri = affine.apply affine_map<(d0) -> (3 - d0)>(%i)
            %e8 = memref.load %kb2[%ri, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb2[%ri, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The same blocks, but the second call's in a buffer of another type: the
// function keeps the tiles.
// CHECK-LABEL: aie.device(npu2) @calls_bytes_types_differ
// CHECK: func.func private @mm(%{{.*}}: memref<4x8x8xbf16>
// CHECK: arith.sitofp
aie.device(npu2) @calls_bytes_types_differ {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %kb2 = aie.buffer(%t) {sym_name = "kb2"} : memref<288xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd2
  ^bd2:
    %m3 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m3)
    aie.dma_bd(%kb2 : memref<288xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m3)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %eo = affine.apply affine_map<(d0, d1) -> (d0 * 72 + d1 * 9)>(%i, %r)
            %e8 = memref.load %kb2[%eo] : memref<288xi8>
            %mo = affine.apply affine_map<(d0, d1, d2) -> (d0 * 72 + d1 * 9 + d2 + 1)>(%i, %r, %cc)
            %m8 = memref.load %kb2[%mo] : memref<288xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// A function that decodes the blocks it is passed into tiles of its own:
// it loads the blocks instead.
// CHECK-LABEL: aie.device(npu2) @local_decode_ok
// CHECK: func.func private @f(%[[B:.*]]: memref<4x8x9xi8>
// CHECK-NOT: arith.sitofp
// CHECK: aievec.fifo_start
// CHECK: aie.core
aie.device(npu2) @local_decode_ok {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  func.func private @f(%b: memref<4x8x9xi8>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %k = memref.alloca() : memref<4x8x8xbf16>
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>

    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %b[%i, %r, %c0] : memref<4x8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %b[%i, %r, %c1x] : memref<4x8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
        }
      }
    }
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    func.call @f(%kb, %acc) : (memref<4x8x9xi8>, memref<4x64xf32>) -> ()
    aie.end
  }
}

// -----

// The same, but a call passes memory that is not a buffer: the decode stays.
// CHECK-LABEL: aie.device(npu2) @local_decode_not_buffer
// CHECK: func.func private @f(
// CHECK: arith.sitofp
aie.device(npu2) @local_decode_not_buffer {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  func.func private @f(%b: memref<8x9xi8>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %k = memref.alloca() : memref<8x8xbf16>
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>

    scf.for %r = %c0 to %c8 step %c1 {
      scf.for %cc = %c0 to %c8 step %c1 {
        %e8 = memref.load %b[%r, %c0] : memref<8x9xi8>
        %c1x = arith.addi %cc, %c1 : index
        %m8 = memref.load %b[%r, %c1x] : memref<8x9xi8>
        %ez = arith.extui %e8 : i8 to i32
        %eb = arith.subi %ez, %c6 : i32
        %es = arith.shli %eb, %c23 : i32
        %sc = arith.bitcast %es : i32 to f32
        %mf = arith.sitofp %m8 : i8 to f32
        %v = arith.mulf %mf, %sc : f32
        %vb = arith.truncf %v : f32 to bf16
        memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
      }
    }
    %kv = vector.transfer_read %k[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %own = memref.alloca() : memref<8x9xi8>
    func.call @f(%own, %acc) : (memref<8x9xi8>, memref<64xf32>) -> ()
    aie.end
  }
}

// -----

// The core decodes the blocks at an offset it computes before the decode:
// the reads load them from that offset.
// CHECK-LABEL: aie.device(npu2) @core_decode_run_time_offset
// CHECK-NOT: arith.sitofp
// CHECK: %[[H:.*]] = arith.remui
// CHECK: %[[O:.*]] = affine.apply #{{.*}}()[%[[H]]]
// CHECK: aievec.fifo_start %{{.*}}[%[[O]]]
aie.device(npu2) @core_decode_run_time_offset {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<576xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<576xi8> offset = 0 len = 576)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c2 = arith.constant 2 : index
    %c288 = arith.constant 288 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      %half = arith.remui %blk, %c2 : index
      %o = arith.muli %half, %c288 : index
      %kv8 = memref.reinterpret_cast %kb to offset: [%o], sizes: [4, 8, 9], strides: [72, 9, 1] : memref<576xi8> to memref<4x8x9xi8, strided<[72, 9, 1], offset: ?>>
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kv8[%i, %r, %c0] : memref<4x8x9xi8, strided<[72, 9, 1], offset: ?>>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kv8[%i, %r, %c1x] : memref<4x8x9xi8, strided<[72, 9, 1], offset: ?>>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %q = arith.constant dense<1.0> : vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      scf.for %j = %c0 to %c4 step %c1 {
        %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// A function that reads its tiles before it decodes into them: the first
// read sees no write, so the decode stays.
// CHECK-LABEL: aie.device(npu2) @local_read_before_decode
// CHECK: func.func private @f
// CHECK: arith.sitofp
// CHECK: aie.core
aie.device(npu2) @local_read_before_decode {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  func.func private @f(%b: memref<4x8x9xi8>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %k = memref.alloca() : memref<4x8x8xbf16>
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %k0 = vector.transfer_read %k[%c0, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
    %k0m, %k0e = aievec.to_bfp16 %k0 : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %a0v = vector.transfer_read %a[%c0, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
    %a08 = vector.shape_cast %a0v : vector<64xf32> to vector<8x8xf32>
    %r0 = aievec.matmul_aie2p_bfp16 %qm, %qe, %k0m, %k0e, %a08 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %r0v = vector.shape_cast %r0 : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %r0v, %a[%c0, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>

    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %b[%i, %r, %c0] : memref<4x8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %b[%i, %r, %c1x] : memref<4x8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
        }
      }
    }
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    func.call @f(%kb, %acc) : (memref<4x8x9xi8>, memref<4x64xf32>) -> ()
    aie.end
  }
}

// -----

// The read is in an scf.if: its block load stays under the condition, even
// though its offset is known where the decode was.
// CHECK-LABEL: aie.device(npu2) @guarded_read
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK-NOT: aievec.load_bfp16 {{.*}} : memref<288xi8>
// CHECK: scf.if
// CHECK: aievec.load_bfp16 {{.*}} : memref<288xi8>
// CHECK: aievec.matmul_aie2p_bfp16
aie.device(npu2) @guarded_read {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %in = arith.cmpi ult, %blk, %c4 : index
      scf.if %in {
        %kv = vector.transfer_read %k[%blk, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
        %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
        %av = vector.transfer_read %acc[%c0, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
        %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
        %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
        %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
        vector.transfer_write %rv, %acc[%c0, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
      }
    }
    aie.end
  }
}

// -----

// The function takes the lock whose release would move after the call: the
// decode stays.
// CHECK-LABEL: aie.device(npu2) @call_takes_lock
// CHECK: func.func private @mm(%{{.*}}: memref<8x8xbf16>
// CHECK: aie.core
// CHECK: arith.sitofp
// CHECK: aie.use_lock(%{{.*}}, Release
// CHECK-NEXT: call @mm
aie.device(npu2) @call_takes_lock {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>, %l: index) {
    %n = arith.constant 1 : i32
    aie.use_lock(%l, AcquireGreaterEqual, %n)
    aie.use_lock(%l, Release, %n)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc, %lkp) : (memref<8x8xbf16>, memref<64xf32>, index) -> ()
    }
    aie.end
  }
}

// -----

// The function calls one with no body, which may use locks: the decode stays.
// CHECK-LABEL: aie.device(npu2) @call_calls_extern
// CHECK: func.func private @mm(%{{.*}}: memref<8x8xbf16>
// CHECK: aie.core
// CHECK: arith.sitofp
// CHECK: aie.use_lock(%{{.*}}, Release
// CHECK-NEXT: call @mm
aie.device(npu2) @call_calls_extern {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<8x9xi8> offset = 0 len = 72)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @ext()
  func.func private @mm(%x: memref<8x8xbf16>, %a: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    func.call @ext() : () -> ()
    %kv = vector.transfer_read %x[%c0, %c0], %bz {in_bounds = [true, true]} : memref<8x8xbf16>, vector<8x8xbf16>
    %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    %av = vector.transfer_read %a[%c0], %fz {in_bounds = [true]} : memref<64xf32>, vector<64xf32>
    %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
    %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
    %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
    vector.transfer_write %rv, %a[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32>
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %kb[%r, %c0] : memref<8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %kb[%r, %c1x] : memref<8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%r, %cc] : memref<8x8xbf16>
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @mm(%k, %acc) : (memref<8x8xbf16>, memref<64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// A call between the release and the kernel's call takes the lock the
// release gives: the release cannot move past it, and the decode stays.
// CHECK-LABEL: aie.device(npu2) @call_between_takes_lock
// CHECK: aie.core
// CHECK: arith.sitofp
// CHECK: aie.use_lock(%{{.*}}, Release
// CHECK-NEXT: call @wait
aie.device(npu2) @call_between_takes_lock {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  func.func private @wait(%l: index) {
    %n = arith.constant 1 : i32
    aie.use_lock(%l, AcquireGreaterEqual, %n)
    aie.use_lock(%l, Release, %n)
    return
  }
  func.func private @mm(%x: memref<4x8x8xbf16>, %a: memref<4x64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %x[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      func.call @wait(%lkp) : (index) -> ()
      func.call @mm(%k, %acc) : (memref<4x8x8xbf16>, memref<4x64xf32>) -> ()
    }
    aie.end
  }
}

// -----

// The function changes the blocks through another argument, which every
// call passes the same buffer for, after decoding them: the tiles differ
// from the blocks, and the decode stays.
// CHECK-LABEL: aie.device(npu2) @local_alias_written
// CHECK: func.func private @f
// CHECK: arith.sitofp
// CHECK: aie.core
aie.device(npu2) @local_alias_written {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  func.func private @g(%x: memref<4x8x9xi8>) {
    %c0 = arith.constant 0 : index
    %z = arith.constant 0 : i8
    memref.store %z, %x[%c0, %c0, %c0] : memref<4x8x9xi8>
    return
  }
  func.func private @f(%b: memref<4x8x9xi8>, %a: memref<4x64xf32>, %alias: memref<4x8x9xi8>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %k = memref.alloca() : memref<4x8x8xbf16>
    %q = arith.constant dense<1.0> : vector<8x8xbf16>
    %qm, %qe = aievec.to_bfp16 %q : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>

    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %r = %c0 to %c8 step %c1 {
        scf.for %cc = %c0 to %c8 step %c1 {
          %e8 = memref.load %b[%i, %r, %c0] : memref<4x8x9xi8>
          %c1x = arith.addi %cc, %c1 : index
          %m8 = memref.load %b[%i, %r, %c1x] : memref<4x8x9xi8>
          %ez = arith.extui %e8 : i8 to i32
          %eb = arith.subi %ez, %c6 : i32
          %es = arith.shli %eb, %c23 : i32
          %sc = arith.bitcast %es : i32 to f32
          %mf = arith.sitofp %m8 : i8 to f32
          %v = arith.mulf %mf, %sc : f32
          %vb = arith.truncf %v : f32 to bf16
          memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
        }
      }
    }
    func.call @g(%alias) : (memref<4x8x9xi8>) -> ()
    scf.for %j = %c0 to %c4 step %c1 {
      %kv = vector.transfer_read %k[%j, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %a[%j, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a8 = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a8 : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %a[%j, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    return
  }
  %c = aie.core(%t) {
    func.call @f(%kb, %acc, %kb) : (memref<4x8x9xi8>, memref<4x64xf32>, memref<4x8x9xi8>) -> ()
    aie.end
  }
}

// -----

// The read is in the decode's block, at an offset computed after it, so its
// block is loaded where it was. The release follows that load.
// CHECK-LABEL: aie.device(npu2) @read_after_release
// CHECK: aie.core
// CHECK-NOT: arith.sitofp
// CHECK: aievec.load_bfp16 {{.*}} : memref<288xi8>
// CHECK: aie.use_lock(%{{.*}}, Release
aie.device(npu2) @read_after_release {
  %t = aie.tile(0, 2)
  %kb = aie.buffer(%t) {sym_name = "kb"} : memref<4x8x9xi8>
  %k = aie.buffer(%t) {sym_name = "k"} : memref<4x8x8xbf16>
  %q = aie.buffer(%t) {sym_name = "q"} : memref<64xbf16>
  %acc = aie.buffer(%t) {sym_name = "acc"} : memref<4x64xf32>
  %lk = aie.lock(%t, 0) {init = 0 : i32}
  %lkp = aie.lock(%t, 1) {init = 1 : i32}
  %m = aie.mem(%t) {
    %0 = aie.dma_start(S2MM, 0, ^bd, ^end)
  ^bd:
    %m1 = arith.constant 1 : i32
    aie.use_lock(%lkp, AcquireGreaterEqual, %m1)
    aie.dma_bd(%kb : memref<4x8x9xi8> offset = 0 len = 288)
    aie.use_lock(%lk, Release, %m1)
    aie.next_bd ^bd
  ^end:
    aie.end
  }
  %c = aie.core(%t) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : i32
    %c23 = arith.constant 23 : i32
    %bz = arith.constant 0.0 : bf16
    %fz = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32
    scf.for %blk = %c0 to %c16 step %c1 {
      aie.use_lock(%lk, AcquireGreaterEqual, %one)
      scf.for %i = %c0 to %c4 step %c1 {
        scf.for %r = %c0 to %c8 step %c1 {
          scf.for %cc = %c0 to %c8 step %c1 {
            %e8 = memref.load %kb[%i, %r, %c0] : memref<4x8x9xi8>
            %c1x = arith.addi %cc, %c1 : index
            %m8 = memref.load %kb[%i, %r, %c1x] : memref<4x8x9xi8>
            %ez = arith.extui %e8 : i8 to i32
            %eb = arith.subi %ez, %c6 : i32
            %es = arith.shli %eb, %c23 : i32
            %sc = arith.bitcast %es : i32 to f32
            %mf = arith.sitofp %m8 : i8 to f32
            %v = arith.mulf %mf, %sc : f32
            %vb = arith.truncf %v : f32 to bf16
            memref.store %vb, %k[%i, %r, %cc] : memref<4x8x8xbf16>
          }
        }
      }
      aie.use_lock(%lkp, Release, %one)
      %qv = vector.transfer_read %q[%c0], %bz {in_bounds = [true]} : memref<64xbf16>, vector<64xbf16>
      %qt = vector.shape_cast %qv : vector<64xbf16> to vector<8x8xbf16>
      %qm, %qe = aievec.to_bfp16 %qt : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %t0 = arith.remui %blk, %c4 : index
      %kv = vector.transfer_read %k[%t0, %c0, %c0], %bz {in_bounds = [true, true]} : memref<4x8x8xbf16>, vector<8x8xbf16>
      %km, %ke = aievec.to_bfp16 %kv : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
      %av = vector.transfer_read %acc[%c0, %c0], %fz {in_bounds = [true]} : memref<4x64xf32>, vector<64xf32>
      %a = vector.shape_cast %av : vector<64xf32> to vector<8x8xf32>
      %res = aievec.matmul_aie2p_bfp16 %qm, %qe, %km, %ke, %a : vector<64xi8>, vector<8xi8>, vector<64xi8>, vector<8xi8> into vector<8x8xf32>
      %rv = vector.shape_cast %res : vector<8x8xf32> to vector<64xf32>
      vector.transfer_write %rv, %acc[%c0, %c0] {in_bounds = [true]} : vector<64xf32>, memref<4x64xf32>
    }
    aie.end
  }
}
