// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -aie-generate-column-control-overlay="configuration=true" -aie-import-overlay -aie-create-pathfinder-flows | FileCheck %s

// The application owns DMAControl:0 even without a resident DMA start.
// Routing the application after import must still have access to that port.
// CHECK-LABEL: aie.device(npu3_1col) {
// CHECK-DAG: aie.connect<DMAControl : 0,
// CHECK-DAG: aie.packet_rules(DMAControl : 1)
// CHECK-DAG: aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan1({{.*}}, ControlMM2S, 1)

aie.device(npu3_1col) {
  %shim = aie.tile(0, 0)
  %core = aie.tile(0, 2)
  aie.flow(%shim, DMAControl : 0, %core, Core : 0)
}
