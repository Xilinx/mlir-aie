//===- lowered_sequence_split.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Splitting a lowered sequence at its load_pdi.

// RUN: aie-opt --aie-npu-to-cert --split-input-file --verify-diagnostics %s | FileCheck %s

// The operations after the load keep the sequence's arguments.
// CHECK-LABEL: aie.device(npu3)
// CHECK: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: ^bb0(%{{.*}}: memref<64xi32>):
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg)
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: ^bb0(%[[ARG:.*]]: memref<64xi32>):
// CHECK-NEXT: aiex.npu.dma_memcpy_nd(%[[ARG]][0, 0, 0, 0]{{.*}} : memref<64xi32>
// CHECK-NEXT: }
// CHECK-NEXT: aiex.cert.page {
// CHECK-NEXT: aiex.cert.job
// CHECK-NEXT: aiex.cert.load_pdi({{[0-9]+}}, @cfg)
aie.device(npu3) @cfg {
  aie.runtime_sequence @configure() {}
}
aie.device(npu3) @main {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in0(%shim, MM2S, 0)
  aie.runtime_sequence @first(%a: memref<64xi32>) {
    aiex.npu.load_pdi {device_ref = @cfg}
    aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, metadata = @in0} : memref<64xi32>
  }
  aie.runtime_sequence @next() {
    aiex.npu.load_pdi {device_ref = @cfg}
  }
}

// -----

// A sequence without aie.end is left whole for the verifier to reject.
aie.device(npu3) @cfg {
  aie.runtime_sequence @configure() {}
}
aie.device(npu3) @main {
  // expected-error@+2 {{expects regions to end with 'aie.end', found 'llvm.unreachable'}}
  // expected-note@+1 {{the absence of terminator implies 'aie.end'}}
  aie.runtime_sequence @first() {
    aiex.npu.load_pdi {device_ref = @cfg}
    llvm.unreachable
  }
  aie.runtime_sequence @next() {
    aiex.npu.load_pdi {device_ref = @cfg}
  }
}
