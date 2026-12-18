// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: aie-opt %s -aie-generate-column-control-overlay="configuration=true adaptive=false multicast-span=1" | FileCheck %s --implicit-check-not="keep_pkt_header = true" --implicit-check-not="packet_rules(DMA :"
// RUN: aie-opt %s -aie-generate-column-control-overlay="configuration=true adaptive=false multicast-span=2" | FileCheck %s --check-prefix=SPAN2 --implicit-check-not="keep_pkt_header = true" --implicit-check-not="packet_rules(DMA :"

// An AIE4 control multicast leaves the shim as the column's unicast control
// packets do, from DMAControl, and every TileControl it reaches drops the
// stream header, so the two kinds share each TileControl master.

// CHECK-LABEL: aie.device(npu3) @ctrl_pkt_overlay
// CHECK:       aie.switchbox(%tile_0_4) {
// CHECK:         aie.masterset(TileControl : 0, {{.*}}) {aie.is_ctrl_pkt_overlay, keep_pkt_header = false}
// CHECK:       aie.switchbox(%tile_0_2) {
// CHECK:         aie.masterset(TileControl : 0, {{.*}}) {aie.is_ctrl_pkt_overlay, keep_pkt_header = false}
// CHECK:       aie.switchbox(%shim_noc_tile_0_0) {
// CHECK:         {{[<(]}}DMAControl : 0
// CHECK:       aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%{{.*}}, ControlMM2S, 0)
// CHECK:       aie.shim_dma_allocation @ctrlpkt_col1_mm2s_chan0(%{{.*}}, ControlMM2S, 0)
// CHECK:       aie.ctrl_pkt_multicast = [{allocation = @ctrlpkt_col0_mm2s_chan0, packet_id = 28 : i32, tiles = [#aie.tile<0, 2>, #aie.tile<0, 4>]}, {allocation = @ctrlpkt_col1_mm2s_chan0, packet_id = 28 : i32, tiles = [#aie.tile<1, 2>, #aie.tile<1, 4>]}]

// SPAN2-LABEL: aie.device(npu3) @ctrl_pkt_overlay
// SPAN2:       aie.ctrl_pkt_multicast = [{allocation = @ctrlpkt_col0_mm2s_chan0, packet_id = 28 : i32, tiles = [#aie.tile<0, 2>, #aie.tile<0, 4>, #aie.tile<1, 2>, #aie.tile<1, 4>]}]

aie.device(npu3) {
  %t00 = aie.tile(0, 0)
  %t02 = aie.tile(0, 2)
  %t04 = aie.tile(0, 4)
  %t10 = aie.tile(1, 0)
  %t12 = aie.tile(1, 2)
  %t14 = aie.tile(1, 4)
  %c02 = aie.core(%t02) { aie.end }
  %c04 = aie.core(%t04) { aie.end }
  %c12 = aie.core(%t12) { aie.end }
  %c14 = aie.core(%t14) { aie.end }
}
