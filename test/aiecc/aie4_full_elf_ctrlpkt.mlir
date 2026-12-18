//===- aie4_full_elf_ctrlpkt.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// An AIE4 full ELF whose configurations are control-packet reloads. The
// control packets travel in an argument after the sequence's two buffers:
// the entry's instance names a patch info for slot 2 whose payload aiebu
// carries as `.ctrlpkt-2`, which the control DMA's BDs are relocated against.
// @a's own sequence has a payload too, which the ELF does not carry. No
// teardown is added unless asked for, and AIE4 has none.

// REQUIRES: aiebu_aie4
// RUN: rm -rf aie4_full_elf_ctrlpkt && mkdir -p aie4_full_elf_ctrlpkt
// RUN: aiecc --get-full-elf --load-pdi-to-ctrl-pkt --dump-intermediates --tmpdir=aie4_full_elf_ctrlpkt --output-dir=aie4_full_elf_ctrlpkt %s
// RUN: FileCheck %s --check-prefix=CONFIG --input-file=aie4_full_elf_ctrlpkt/full_elf_config.json
// RUN: FileCheck %s --check-prefix=PATCH --input-file=aie4_full_elf_ctrlpkt/full_elf_main_sequence.aie4_patch_info.json
// RUN: FileCheck %s --check-prefix=DMA --input-file=aie4_full_elf_ctrlpkt/ctrlpkt_to_dma.mlir
// RUN: test -s aie4_full_elf_ctrlpkt/full_elf_a_run.ctrlpkt.bin
// RUN: FileCheck %s --check-prefix=ASM --input-file=aie4_full_elf_ctrlpkt/full_elf_cert.asm
// RUN: llvm-readelf -S -r aie4_full_elf_ctrlpkt/aie.elf | FileCheck %s --check-prefix=ELF
// RUN: not aiecc --get-full-elf --load-pdi-to-ctrl-pkt --reconfig-teardown --tmpdir=aie4_full_elf_ctrlpkt/teardown %s 2>&1 | FileCheck %s --check-prefix=TEARDOWN

// CONFIG: "instance": [
// CONFIG-NEXT: {
// CONFIG-NEXT: "ctrl_code_file": "{{.*}}full_elf_cert.asm",
// CONFIG-NEXT: "id": "sequence",
// CONFIG-NEXT: "patch_info_file": "{{.*}}full_elf_main_sequence.aie4_patch_info.json"
// CONFIG-NEXT: }
// CONFIG-NEXT: ]
// CONFIG-NOT: a_run

// PATCH: "ctrl_pkt_buffer": true,
// PATCH-NEXT: "logical_id": 2,
// PATCH-NEXT: "path": "{{.*}}full_elf_main_sequence.ctrlpkt.bin",
// PATCH-NEXT: "size_in_bytes": {{[1-9][0-9]*}},
// PATCH-NEXT: "xrt_id": 2

// Each 32-word initializer is two 16-word writes under one routing header.
// DMA: aie.dma_bd({{.*}} : memref<?xi32> offset = {{[0-9]+}} len = 35)
// DMA: aie.dma_bd({{.*}} : memref<?xi32> offset = {{[0-9]+}} len = 35)

// ASM: APPLY_OFFSET_57 {{ *}}@blockwrite_data_{{[0-9]+}}, 1, 2

// ELF: .ctrlpkt-2.0 PROGBITS
// ELF: .ctrlpkt-2 + 0

// TEARDOWN: error: 'aie.device' op cannot be torn down through aie-codegen on the AIE4 architecture yet

module {
  aie.device(npu3_1col) @main {
    aie.runtime_sequence @sequence(%in: memref<32xi32>, %out: memref<32xi32>) {
      aiex.configure @a {
        aiex.run @run(%out) : (memref<32xi32>)
      }
      aiex.configure @b {
        aiex.run @run(%out) : (memref<32xi32>)
      }
    }
  }
  aie.device(npu3_1col) @a {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    %cbuf = aie.buffer(%core) {sym_name = "cbuf", address = 1024 : i32, initial_value = dense<101> : tensor<32xi32>} : memref<32xi32>
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.dma_bd(%cbuf : memref<32xi32> offset = 0 len = 16)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }
    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)
    aie.runtime_sequence @run(%out: memref<32xi32>) {
      aiex.control_packet {address = 6292480 : ui32, data = array<i32: 101>, opcode = 0 : i32, stream_id = 0 : i32}
      aiex.npu.dma_memcpy_nd(%out[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @out} : memref<32xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
  aie.device(npu3_1col) @b {
    %shim = aie.tile(0, 0)
    %core = aie.tile(0, 2)
    %cbuf = aie.buffer(%core) {sym_name = "cbuf", address = 1024 : i32, initial_value = dense<202> : tensor<32xi32>} : memref<32xi32>
    aie.mem(%core) {
      %0 = aie.dma_start(MM2S, 0, ^bb1, ^bb2)
    ^bb1:
      aie.dma_bd(%cbuf : memref<32xi32> offset = 0 len = 16)
      aie.next_bd ^bb2
    ^bb2:
      aie.end
    }
    aie.flow(%core, DMA : 0, %shim, DMA : 0)
    aie.shim_dma_allocation @out (%shim, S2MM, 0)
    aie.runtime_sequence @run(%out: memref<32xi32>) {
      aiex.npu.dma_memcpy_nd(%out[0, 0, 0, 16][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, issue_token = true, metadata = @out} : memref<32xi32>
      aiex.npu.dma_wait {symbol = @out}
    }
  }
}
