//===- keep_unchanged_programs.mlir ----------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: cp %S/../../Conversion/AIEToConfiguration/convert_aie_to_ctrl_pkts_elfs/core_0_2.elf %t.elf
// RUN: llvm-objcopy --add-symbol=neighbour_buf=0x70400,global %t.elf %t.neighbour.elf
// RUN: %python -c "import sys; d = bytearray(open(sys.argv[1], 'rb').read()); d[0x158] ^= 1; open(sys.argv[2], 'wb').write(d)" %t.elf %t.other.elf
// RUN: sed -e "s|@SAME_ELF@|%t.elf|" -e "s|@NEIGHBOUR_ELF@|%t.neighbour.elf|" -e "s|@OTHER_ELF@|%t.other.elf|" %s > %t.mlir
// RUN: aie-opt --aie-expand-load-pdi="teardown=true" %t.mlir -o %t.lazy.mlir
// RUN: FileCheck %s --input-file=%t.lazy.mlir
// RUN: aie-opt --aie-expand-load-pdi="teardown=true inline-config=true" %t.mlir -o %t.inline.mlir
// RUN: FileCheck %s --check-prefix=INLINE --input-file=%t.inline.mlir
// RUN: FileCheck %s --check-prefix=DATA --input-file=%t.inline.mlir
// RUN: aie-translate --aie-npu-to-binary --aie-output-binary --aie-device-name=main --aie-sequence-name=seq %t.lazy.mlir -o %t.lazy.bin
// RUN: aie-translate --aie-npu-to-binary --aie-output-binary --aie-device-name=main --aie-sequence-name=seq %t.inline.mlir -o %t.inline.bin
// RUN: cmp %t.lazy.bin %t.inline.bin
// RUN: aie-opt --aie-expand-load-pdi %t.mlir | FileCheck %s --check-prefix=RESET

// Under teardown nothing resets the array between a sequence's
// configurations, and a teardown leaves a core's program memory as it was,
// so each configuration after the first is written `after` the one before.
// A core whose ELF writes the same program memory on the same tile then
// keeps it: @b's ELF is @a's with one more symbol, a neighbour's buffer, as
// a configuration whose neighbours differ links it, so it loads only its
// data sections (the 9-word blockwrite into data memory), not its 148 words
// of program memory at 0x220000. @c's ELF has one bit of its program, the
// first byte of .text at file offset 0x158, flipped, so it loads both.

// CHECK-LABEL: aie.runtime_sequence @seq
// CHECK:      aiex.npu.write_config @a{{$}}
// CHECK-NEXT: aiex.npu.write_teardown @a
// CHECK-NEXT: aiex.npu.write_config @b after @a
// CHECK-NEXT: aiex.npu.write_teardown @b
// CHECK-NEXT: aiex.npu.write_config @c after @b
// CHECK-NEXT: aiex.npu.write_teardown @c

// INLINE-LABEL: aie.runtime_sequence @seq
// INLINE-COUNT-2: blockwrite({{.*}}) {address = 2228224 : ui32} : memref<148xi32>
// INLINE-NOT:     address = 2228224

// DATA-LABEL: aie.runtime_sequence @seq
// DATA-COUNT-3: blockwrite({{.*}}) {address = 2099200 : ui32} : memref<9xi32>

// Each configuration after a reset loads its programs whole.
// RESET-LABEL: aie.runtime_sequence @seq
// RESET-NOT:   after

module {
  aie.device(npu1_1col) @a {
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      aie.end
    } {elf_file = "@SAME_ELF@", lock_acquires = #aie.core_lock_acquires<complete = true, acquires = []>}
  }
  aie.device(npu1_1col) @b {
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      aie.end
    } {elf_file = "@NEIGHBOUR_ELF@", lock_acquires = #aie.core_lock_acquires<complete = true, acquires = []>}
  }
  aie.device(npu1_1col) @c {
    %t = aie.tile(0, 2)
    %c = aie.core(%t) {
      aie.end
    } {elf_file = "@OTHER_ELF@", lock_acquires = #aie.core_lock_acquires<complete = true, acquires = []>}
  }
  aie.device(npu1_1col) @main {
    %t = aie.tile(0, 0)
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @a}
      aiex.npu.load_pdi {device_ref = @b}
      aiex.npu.load_pdi {device_ref = @c}
    }
  }
}
