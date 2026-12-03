//===- bfp16-fifo-aie2p.mlir -----------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s -split-input-file --convert-aievec-to-llvm="aie-target=aie2p" | FileCheck %s

// A single block: the FIFO is filled at the block's address, starting from
// an undefined state, and popped once. The address is an offset from the
// memref's aligned pointer.
// CHECK-LABEL: @load_bfp16
// CHECK: %[[D:.*]] = builtin.unrealized_conversion_cast %{{.*}} : memref<288xi8> to !llvm.struct
// CHECK: %[[AP:.*]] = llvm.extractvalue %[[D]][1]
// CHECK: %[[OFF:.*]] = llvm.extractvalue %[[D]][2]
// CHECK: %[[O:.*]] = llvm.add %[[OFF]], %{{.*}} : i64
// CHECK: %[[P:.*]] = llvm.getelementptr %[[AP]][%[[O]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NOT: llvm.inttoptr
// CHECK: %[[U:.*]] = llvm.mlir.undef : vector<32xi32>
// CHECK: %[[F:.*]] = "xllvm.intr.aie2p.fifo.ld.fill.p0.p0"(%[[P]], %[[U]], %{{.*}})
// CHECK: "xllvm.intr.aie2p.fifo.ld.pop.576.bfp16.p0.p0"
func.func @load_bfp16(%b: memref<288xi8>, %o: index) -> (vector<64xi8>, vector<8xi8>) {
  %m, %e = aievec.load_bfp16 %b[%o] : memref<288xi8> -> vector<64xi8>, vector<8xi8>
  return %m, %e : vector<64xi8>, vector<8xi8>
}

// A stream starts empty. A pop fills the FIFO first unless no_fill is set.
// The address stays a pointer from one access to the next.
// CHECK-LABEL: @load_stream
// CHECK: %[[P:.*]] = llvm.getelementptr
// CHECK-NOT: llvm.ptrtoint
// CHECK: llvm.mlir.undef : vector<32xi32>
// CHECK: "xllvm.intr.aie2p.fifo.ld.fill.p0.p0"(%[[P]],
// CHECK-NEXT: llvm.extractvalue
// CHECK: %[[POP:.*]] = "xllvm.intr.aie2p.fifo.ld.pop.576.bfp16.p0.p0"
// CHECK: %[[A:.*]] = llvm.extractvalue %[[POP]][0]
// CHECK-NOT: "xllvm.intr.aie2p.fifo.ld.fill.p0.p0"
// CHECK-NOT: llvm.inttoptr
// CHECK: "xllvm.intr.aie2p.fifo.ld.pop.576.bfp16.p0.p0"(%[[A]],
func.func @load_stream(%b: memref<576xi8>) -> (vector<64xi8>, vector<64xi8>) {
  %c0 = arith.constant 0 : index
  %a, %s, %n = aievec.fifo_start %b[%c0] : memref<576xi8> -> vector<32xi32>
  %a1, %s1, %n1, %m1, %e1 = aievec.fifo_ld_pop_bfp16 %a, %s, %n : vector<32xi32> -> vector<32xi32>, vector<64xi8>, vector<8xi8>
  %a2, %s2, %n2, %m2, %e2 = aievec.fifo_ld_pop_bfp16 %a1, %s1, %n1 no_fill : vector<32xi32> -> vector<32xi32>, vector<64xi8>, vector<8xi8>
  return %m1, %m2 : vector<64xi8>, vector<64xi8>
}

// In a store stream, each block is pushed and then flushed. The next push
// takes the address the flush returns.
// CHECK-LABEL: @store_stream
// CHECK: %[[PU:.*]] = "xllvm.intr.aie2p.fifo.st.push.576.bfp16.p0.p0"
// CHECK: %[[FL:.*]] = "xllvm.intr.aie2p.fifo.st.flush.p0.p0"
// CHECK: %[[A:.*]] = llvm.extractvalue %[[FL]][0]
// CHECK-NOT: llvm.ptrtoint
// CHECK-NOT: llvm.inttoptr
// CHECK: "xllvm.intr.aie2p.fifo.st.push.576.bfp16.p0.p0"(%[[A]],
func.func @store_stream(%b: memref<144xi8>, %m: vector<64xi8>, %e: vector<8xi8>) {
  %c0 = arith.constant 0 : index
  %a, %s, %n = aievec.fifo_start %b[%c0] : memref<144xi8> -> vector<32xi32>
  %a1, %s1, %n1 = aievec.fifo_st_push_bfp16 %a, %s, %n, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  %a2, %s2, %n2 = aievec.fifo_st_push_bfp16 %a1, %s1, %n1, %m, %e : vector<32xi32>, vector<64xi8>, vector<8xi8> -> vector<32xi32>
  return
}

// A loop carries the address as a pointer, not as an integer converted at
// every access.
// CHECK-LABEL: @loop_stream
// CHECK: scf.for {{.*}} -> (!llvm.ptr, vector<32xi32>, i32)
// CHECK-NOT: llvm.ptrtoint
// CHECK-NOT: llvm.inttoptr
// CHECK: "xllvm.intr.aie2p.fifo.ld.pop.576.bfp16.p0.p0"
// CHECK: scf.yield
func.func @loop_stream(%b: memref<576xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %a, %s, %n = aievec.fifo_start %b[%c0] : memref<576xi8> -> vector<32xi32>
  %r:3 = scf.for %i = %c0 to %c8 step %c1 iter_args(%x = %a, %y = %s, %z = %n) -> (!llvm.ptr, vector<32xi32>, i32) {
    %a1, %s1, %n1, %m1, %e1 = aievec.fifo_ld_pop_bfp16 %x, %y, %z : vector<32xi32> -> vector<32xi32>, vector<64xi8>, vector<8xi8>
    scf.yield %a1, %s1, %n1 : !llvm.ptr, vector<32xi32>, i32
  }
  return
}


// -----

// A buffer in another address space: the address is cast to the FIFO's.
// CHECK-LABEL: @load_addrspace
// CHECK: %[[P:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr<2>, i64) -> !llvm.ptr<2>, i8
// CHECK: %[[C:.*]] = llvm.addrspacecast %[[P]] : !llvm.ptr<2> to !llvm.ptr
// CHECK: "xllvm.intr.aie2p.fifo.ld.fill.p0.p0"(%[[C]],
func.func @load_addrspace(%b: memref<288xi8, 2>, %o: index) -> (vector<64xi8>, vector<8xi8>) {
  %m, %e = aievec.load_bfp16 %b[%o] : memref<288xi8, 2> -> vector<64xi8>, vector<8xi8>
  return %m, %e : vector<64xi8>, vector<8xi8>
}

// -----

// With 32-bit indices in the module's data layout, the offsets are i32, as
// the later lowerings make them.
// CHECK-LABEL: @load_index32
// CHECK: %[[D:.*]] = builtin.unrealized_conversion_cast %{{.*}} : memref<288xi8> to !llvm.struct<(ptr, ptr, i32, array<1 x i32>, array<1 x i32>)>
// CHECK: %[[O:.*]] = llvm.add %{{.*}}, %{{.*}} : i32
// CHECK: llvm.getelementptr %{{.*}}[%[[O]]] : (!llvm.ptr, i32) -> !llvm.ptr, i8
module attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>} {
  func.func @load_index32(%b: memref<288xi8>, %o: index) -> (vector<64xi8>, vector<8xi8>) {
    %m, %e = aievec.load_bfp16 %b[%o] : memref<288xi8> -> vector<64xi8>, vector<8xi8>
    return %m, %e : vector<64xi8>, vector<8xi8>
  }
}
