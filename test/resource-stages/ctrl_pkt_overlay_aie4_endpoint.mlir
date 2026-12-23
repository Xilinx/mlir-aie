// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: not aie-opt %s -aie-resource-stages="load-pdi-to-ctrl-pkt=true" 2>&1 | FileCheck %s

// Overlay generation runs before symbolic DMA starts have channel indices.
// Leave the endpoint for allocation to diagnose the direction mismatch.
// CHECK: starts ControlMM2S on @out, but its route makes it MM2S
aie.device(npu3_1col) {
  %s = aie.tile(0, 0)
  %t = aie.tile(0, 2)
  aie.route_endpoint @out(%s) DMA
  aie.route_endpoint @in(%t) DMA
  aie.route from @out to [@in]
  %buf = aie.external_buffer : memref<16xi32>
  aie.shim_dma(%s) {
    %c = aie.dma_start(ControlMM2S, @out, ^bd, ^end)
  ^bd:
    aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
    aie.next_bd ^end
  ^end:
    aie.end
  }
}
