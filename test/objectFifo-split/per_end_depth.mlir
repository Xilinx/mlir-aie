//===- per_end_depth.mlir --------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --aie-objectfifo-split %s | FileCheck %s
// RUN: aie-opt --aie-objectFifo-stateful-transform %s | FileCheck %s --check-prefix=STATEFUL
// RUN: aie-opt --aie-objectFifo-stateful-transform %s | FileCheck %s --check-prefix=BUFFERS

// A depth given per end, [producer, consumer...], is each end's pool exactly,
// the producer's included, whatever the end's core acquires. A single depth is
// a conceptual one: each core's end keeps its largest acquire plus one.

// CHECK-LABEL: module @per_end_depth
// CHECK-DAG: aie.objectfifo.pool @both__pool(%{{.*}}) {depth = 8 : i32
// CHECK-DAG: aie.objectfifo.pool @both__cons__pool(%{{.*}}) {depth = 8 : i32
// CHECK-DAG: aie.objectfifo.pool @prod_deeper__pool(%{{.*}}) {depth = 6 : i32
// CHECK-DAG: aie.objectfifo.pool @prod_deeper__cons__pool(%{{.*}}) {depth = 2 : i32
// The producer acquires 2 of its 2; a single depth of 2 would give it 3.
// CHECK-DAG: aie.objectfifo.pool @exact__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @exact__cons__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @scalar__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @scalar__cons__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @bcast__pool(%{{.*}}) {depth = 4 : i32
// CHECK-DAG: aie.objectfifo.pool @bcast__cons0__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @bcast__cons1__pool(%{{.*}}) {depth = 3 : i32
// A link input's producer on a core keeps its 5. A link output's producer end
// on the memtile is the link's pool, which keeps its owner's depth: the
// input's 2, the output's 4 there ignored.
// CHECK-DAG: aie.objectfifo.pool @to_mem__pool(%{{.*}}) {depth = 5 : i32
// CHECK-DAG: aie.objectfifo.pool @to_mem__cons__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @from_shim__cons__pool(%{{.*}}) {depth = 2 : i32
// CHECK-DAG: aie.objectfifo.pool @fwd__cons__pool(%{{.*}}) {depth = 2 : i32

// STATEFUL-LABEL: module @per_end_depth
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 8 : i32, sym_name = "both__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 8 : i32, sym_name = "both__cons__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 6 : i32, sym_name = "prod_deeper__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "prod_deeper__cons__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "exact__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "exact__cons__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "scalar__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "scalar__cons__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 4 : i32, sym_name = "bcast__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "bcast__cons0__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 3 : i32, sym_name = "bcast__cons1__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 5 : i32, sym_name = "to_mem__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "to_mem__cons__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "from_shim__cons__prodlock0"}
// STATEFUL-DAG: aie.lock(%{{.*}}) {init = 2 : i32, sym_name = "fwd__cons__prodlock0"}

// Each pool's last buffer, and none past it, in the order they are declared.
// BUFFERS-LABEL: module @per_end_depth
// BUFFERS: %to_mem__cons__buf1 = aie.buffer
// BUFFERS-NOT: %to_mem__cons__buf2 = aie.buffer
// BUFFERS: %from_shim__cons__buf1 = aie.buffer
// BUFFERS-NOT: %from_shim__cons__buf2 = aie.buffer
// BUFFERS: %both__buf7 = aie.buffer
// BUFFERS-NOT: %both__buf8 = aie.buffer
// BUFFERS: %both__cons__buf7 = aie.buffer
// BUFFERS-NOT: %both__cons__buf8 = aie.buffer
// BUFFERS: %prod_deeper__buf5 = aie.buffer
// BUFFERS-NOT: %prod_deeper__buf6 = aie.buffer
// BUFFERS: %prod_deeper__cons__buf1 = aie.buffer
// BUFFERS-NOT: %prod_deeper__cons__buf2 = aie.buffer
// BUFFERS: %exact__buf1 = aie.buffer
// BUFFERS-NOT: %exact__buf2 = aie.buffer
// BUFFERS: %exact__cons__buf1 = aie.buffer
// BUFFERS-NOT: %exact__cons__buf2 = aie.buffer
// BUFFERS: %scalar__buf1 = aie.buffer
// BUFFERS-NOT: %scalar__buf2 = aie.buffer
// BUFFERS: %scalar__cons__buf1 = aie.buffer
// BUFFERS-NOT: %scalar__cons__buf2 = aie.buffer
// BUFFERS: %bcast__buf3 = aie.buffer
// BUFFERS-NOT: %bcast__buf4 = aie.buffer
// BUFFERS: %bcast__cons0__buf1 = aie.buffer
// BUFFERS-NOT: %bcast__cons0__buf2 = aie.buffer
// BUFFERS: %bcast__cons1__buf2 = aie.buffer
// BUFFERS-NOT: %bcast__cons1__buf3 = aie.buffer
// BUFFERS: %to_mem__buf4 = aie.buffer
// BUFFERS-NOT: %to_mem__buf5 = aie.buffer
// BUFFERS: %fwd__cons__buf1 = aie.buffer
// BUFFERS-NOT: %fwd__cons__buf2 = aie.buffer
module @per_end_depth {
  aie.device(npu2) {
    %shim = aie.tile(0, 0)
    %mem = aie.tile(0, 1)
    %shim1 = aie.tile(1, 0)
    %mem1 = aie.tile(1, 1)
    %t02 = aie.tile(0, 2)
    %t04 = aie.tile(0, 4)
    %t12 = aie.tile(1, 2)
    %t14 = aie.tile(1, 4)
    %t22 = aie.tile(2, 2)
    %t24 = aie.tile(2, 4)
    %t32 = aie.tile(3, 2)
    %t34 = aie.tile(3, 4)
    %t42 = aie.tile(4, 2)
    %t44 = aie.tile(4, 4)
    %t45 = aie.tile(4, 5)
    %t52 = aie.tile(5, 2)
    %t54 = aie.tile(5, 4)
    aie.objectfifo @both(%t02, {%t04}, [8, 8]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @prod_deeper(%t12, {%t14}, [6, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @exact(%t22, {%t24}, [2, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @scalar(%t32, {%t34}, 4 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @bcast(%t42, {%t44, %t45}, [4, 2, 3]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_mem(%t52, {%mem}, [5, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @to_shim(%mem, {%shim}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@to_mem] -> [@to_shim] ([] [])
    aie.objectfifo @from_shim(%shim1, {%mem1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @fwd(%mem1, {%t54}, [4, 2]) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@from_shim] -> [@fwd] ([] [])
    aie.core(%t02) {
      %0 = aie.objectfifo.acquire @both(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @both(Produce, 1)
      aie.end
    }
    aie.core(%t04) {
      %0 = aie.objectfifo.acquire @both(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @both(Consume, 1)
      aie.end
    }
    aie.core(%t12) {
      %0 = aie.objectfifo.acquire @prod_deeper(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @prod_deeper(Produce, 1)
      aie.end
    }
    aie.core(%t14) {
      %0 = aie.objectfifo.acquire @prod_deeper(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @prod_deeper(Consume, 1)
      aie.end
    }
    aie.core(%t22) {
      %0, %1 = aie.objectfifo.acquire @exact(Produce, 2) : memref<16xi32>, memref<16xi32>
      aie.objectfifo.release @exact(Produce, 2)
      aie.end
    }
    aie.core(%t24) {
      %0 = aie.objectfifo.acquire @exact(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @exact(Consume, 1)
      aie.end
    }
    aie.core(%t32) {
      %0 = aie.objectfifo.acquire @scalar(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @scalar(Produce, 1)
      aie.end
    }
    aie.core(%t34) {
      %0 = aie.objectfifo.acquire @scalar(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @scalar(Consume, 1)
      aie.end
    }
    aie.core(%t42) {
      %0 = aie.objectfifo.acquire @bcast(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @bcast(Produce, 1)
      aie.end
    }
    aie.core(%t44) {
      %0 = aie.objectfifo.acquire @bcast(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @bcast(Consume, 1)
      aie.end
    }
    aie.core(%t45) {
      %0 = aie.objectfifo.acquire @bcast(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @bcast(Consume, 1)
      aie.end
    }
    aie.core(%t52) {
      %0 = aie.objectfifo.acquire @to_mem(Produce, 1) : memref<16xi32>
      aie.objectfifo.release @to_mem(Produce, 1)
      aie.end
    }
    aie.core(%t54) {
      %0 = aie.objectfifo.acquire @fwd(Consume, 1) : memref<16xi32>
      aie.objectfifo.release @fwd(Consume, 1)
      aie.end
    }
  }
}
