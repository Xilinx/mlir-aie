//===- npu3_ctrlpkt_aiebu.mlir ---------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// AIE4 control packets, lowered to ControlMM2S transfers from a runtime
// buffer, assembled by aiebu-asm into a configuration ELF. aiebu places the
// packet binary in a .ctrlpkt-<arg> section and resolves each address patch
// of a ControlMM2S BD against it (relocation type 6, shim_dma_57_aie4).

// REQUIRES: aiebu_aie4

// RUN: rm -rf npu3_ctrlpkt_aiebu && mkdir -p npu3_ctrlpkt_aiebu
// RUN: aie-opt -aie-ctrl-packet-infer-tiles -aie-legalize-ctrl-packet %s -o npu3_ctrlpkt_aiebu/packets.mlir
// RUN: aie-translate --aie-ctrlpkt-to-bin npu3_ctrlpkt_aiebu/packets.mlir -o npu3_ctrlpkt_aiebu/ctrlpkt.bin
// RUN: aie-opt -aie-ctrl-packet-to-dma -aie-materialize-bd-chains -aie-substitute-shim-dma-allocations -aie-assign-runtime-sequence-bd-ids -aie-dma-tasks-to-npu -aie-dma-to-npu -aie-npu-to-cert -cert-legalize-pages npu3_ctrlpkt_aiebu/packets.mlir | aie-translate --aie-cert-to-asm -o npu3_ctrlpkt_aiebu/ctrl.asm
// RUN: echo '{"external_buffers": {"buffer_ctrl": {"xrt_id": 0, "logical_id": -1, "size_in_bytes": 84, "ctrl_pkt_buffer": true, "path": "ctrlpkt.bin", "name": "runtime_control_packet"}}}' > npu3_ctrlpkt_aiebu/ext.json
// RUN: echo '{"xrt-kernels": [{"name": "DPU", "arguments": [{"name": "ctrlpkt", "type": "char *", "offset": "0x00"}], "instance": [{"id": "dpu", "ctrl_code_file": "ctrl.asm", "patch_info_file": "ext.json"}]}]}' > npu3_ctrlpkt_aiebu/config.json
// RUN: cd npu3_ctrlpkt_aiebu
// RUN: %aiebu_asm -t aie4_config -j config.json -o ctrlpkt.elf
// RUN: llvm-readelf -S -r ctrlpkt.elf | FileCheck %s
// RUN: llvm-objdump -s -j .ctrlpkt-0.0 ctrlpkt.elf | FileCheck %s --check-prefix=PKT

// The section holds the 84-byte packet binary, padded to 16 bytes.
// CHECK: .ctrlpkt-0.0 PROGBITS {{[0-9a-f]+}} {{[0-9a-f]+}} 000060
// One relocation against it per ControlMM2S transfer.
// CHECK-COUNT-3: {{[0-9a-f]+}} {{[0-9a-f]+}} {{.*}} .ctrlpkt-0 + 0
// CHECK-NOT: .ctrlpkt-0 + 0

// Stream header, control word, payload: two one-word writes to core tile
// (0, 3), then 16 words.
// PKT: 1d000000 00000000 64000000 1d000000
// PKT-NEXT: 01000000 c8000000 1d000000 00b8e201
// PKT-NEXT: 00000000 01000000 02000000 03000000

aie.device(npu3) {
  %shim = aie.tile(0, 0)
  aie.runtime_sequence() {
    aiex.control_packet {address = 0x700000 : ui32, data = array<i32: 100>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x700004 : ui32, data = array<i32: 200>, opcode = 0 : i32, stream_id = 0 : i32}
    aiex.control_packet {address = 0x7AE000 : ui32, data = array<i32: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15>, opcode = 0 : i32, stream_id = 0 : i32}
  }
  aie.shim_dma_allocation @ctrlpkt_col0_mm2s_chan0(%shim, ControlMM2S, 0) {aie.is_ctrl_pkt_overlay}
}
