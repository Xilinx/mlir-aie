//===- teardown_endless_send.mlir -------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: split-file %s %t
// RUN: aie-opt --aie-expand-load-pdi="teardown=true" --split-input-file %t/write32.mlir | FileCheck %s
// RUN: aie-opt --aie-expand-load-pdi="teardown=true ctrl-pkt=true" %t/ctrlpkt.mlir | FileCheck %s --check-prefix=CTRLPKT
// RUN: aie-opt --aie-expand-load-pdi="teardown=true init-entry=true" --verify-diagnostics --split-input-file %t/resident.mlir
// RUN: sed -e 's/aie.device(npu1_1col)/aie.device(npu2_1col)/' -e '/expected-/d' %t/resident.mlir | aie-opt --aie-expand-load-pdi="teardown=true init-entry=true" --split-input-file | FileCheck %s --check-prefix=NPU2

// A DMA sending without end leaves words in the stream switches and DMAs when
// a run ends, which no teardown clears, so its configuration is not torn down
// and a reset follows it, of the copy the firmware did not load last: a memtile
// MM2S looping without a lock, as a buffer kept on chip streams, @endless.

// CHECK-LABEL: aie.runtime_sequence @endless_then_gated
// CHECK:      aiex.npu.load_pdi {device_ref = @empty_0
// CHECK-NEXT: aiex.npu.write_config @endless{{$}}
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @empty_1
// CHECK-NEXT: aiex.npu.write_config @gated{{$}}
// CHECK-NEXT: aiex.npu.write_teardown @gated
// CHECK-NEXT: aiex.npu.write_config @gated after @gated
// CHECK-NEXT: aiex.npu.write_teardown @gated
// CHECK-NEXT: {{^    }}}

// Ending on @endless, the sequence ends in a reset.
// CHECK-LABEL: aie.runtime_sequence @gated_then_endless
// CHECK:      aiex.npu.load_pdi {device_ref = @empty_1
// CHECK-NEXT: aiex.npu.write_config @gated{{$}}
// CHECK-NEXT: aiex.npu.write_teardown @gated
// CHECK-NEXT: aiex.npu.write_config @endless after @gated
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @empty_0
// CHECK-NEXT: {{^    }}}

// Two resets in a row alternate copies whatever their positions.
// CHECK-LABEL: aie.runtime_sequence @endless_twice
// CHECK:      aiex.npu.load_pdi {device_ref = @empty_1
// CHECK-NEXT: aiex.npu.write_config @endless{{$}}
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @empty_0
// CHECK-NEXT: aiex.npu.write_config @endless{{$}}
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @empty_1
// CHECK-NEXT: {{^    }}}

//--- write32.mlir

module {
  aie.device(npu2_1col) @endless {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) : memref<16xi32>
    aie.memtile_dma(%mem) {
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  }
  // Its MM2S waits on a count only a core gives.
  aie.device(npu2_1col) @gated {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) : memref<16xi32>
    %full = aie.lock(%mem, 0) {init = 0 : i32}
    %empty = aie.lock(%mem, 1) {init = 1 : i32}
    aie.memtile_dma(%mem) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.use_lock(%full, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%empty, Release, %one)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @endless_then_gated() {
      aiex.npu.load_pdi {device_ref = @endless}
      aiex.npu.load_pdi {device_ref = @gated}
      aiex.npu.load_pdi {device_ref = @gated}
    }
    aie.runtime_sequence @gated_then_endless() {
      aiex.npu.load_pdi {device_ref = @gated}
      aiex.npu.load_pdi {device_ref = @endless}
    }
    aie.runtime_sequence @endless_twice() {
      aiex.npu.load_pdi {device_ref = @endless}
      aiex.npu.load_pdi {device_ref = @endless}
    }
  }
}

// -----

// Loops that take only what they give back send without end: one releasing
// the count it takes, two trading counts, and an `aie.dma` looping on the
// count it gives back. Each keeps the reset after it.

// CHECK-LABEL: aie.runtime_sequence @self_gated
// CHECK:      aiex.npu.write_config @self_gated{{$}}
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @empty_
// CHECK-NEXT: aiex.npu.write_config @ends{{$}}
// CHECK-NEXT: aiex.npu.write_teardown @ends

// CHECK-LABEL: aie.runtime_sequence @trading
// CHECK:      aiex.npu.write_config @trading{{$}}
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @empty_
// CHECK-NEXT: aiex.npu.write_config @ends{{$}}

// CHECK-LABEL: aie.runtime_sequence @dma_loop
// CHECK:      aiex.npu.write_config @dma_loop{{$}}
// CHECK-NEXT: aiex.npu.load_pdi {device_ref = @empty_
// CHECK-NEXT: aiex.npu.write_config @ends{{$}}

// A loop that takes more than it gives, an `aie.dma` that does not loop, and a
// receiving loop all end, and the teardown leaves the array ready.

// CHECK-LABEL: aie.runtime_sequence @short
// CHECK:      aiex.npu.write_config @short{{$}}
// CHECK-NEXT: aiex.npu.write_teardown @short
// CHECK-NEXT: aiex.npu.write_config @ends after @short

// CHECK-LABEL: aie.runtime_sequence @dma_once
// CHECK:      aiex.npu.write_config @dma_once{{$}}
// CHECK-NEXT: aiex.npu.write_teardown @dma_once
// CHECK-NEXT: aiex.npu.write_config @ends after @dma_once

// CHECK-LABEL: aie.runtime_sequence @receiving
// CHECK:      aiex.npu.write_config @receiving{{$}}
// CHECK-NEXT: aiex.npu.write_teardown @receiving
// CHECK-NEXT: aiex.npu.write_config @ends after @receiving

module {
  aie.device(npu2_1col) @self_gated {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) : memref<16xi32>
    %lock = aie.lock(%mem, 0) {init = 1 : i32}
    aie.memtile_dma(%mem) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.use_lock(%lock, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%lock, Release, %one)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  }
  aie.device(npu2_1col) @trading {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) : memref<16xi32>
    %a = aie.lock(%mem, 0) {init = 1 : i32}
    %b = aie.lock(%mem, 1) {init = 0 : i32}
    aie.memtile_dma(%mem) {
      %one = arith.constant 1 : i32
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^mm2s1)
    ^bd0:
      aie.use_lock(%a, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%b, Release, %one)
      aie.next_bd ^bd0
    ^mm2s1:
      %1 = aie.dma_start(MM2S, 1, ^bd1, ^end)
    ^bd1:
      aie.use_lock(%b, AcquireGreaterEqual, %one)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%a, Release, %one)
      aie.next_bd ^bd1
    ^end:
      aie.end
    }
  }
  aie.device(npu2_1col) @dma_loop {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) : memref<16xi32>
    %lock = aie.lock(%t, 0) {init = 1 : i32}
    aie.mem(%t) {
      %0 = aie.dma(MM2S, 0) [{
        %one = arith.constant 1 : i32
        aie.use_lock(%lock, AcquireGreaterEqual, %one)
        aie.dma_bd(%buf : memref<16xi32>)
        aie.use_lock(%lock, Release, %one)
      }]
      aie.end
    }
  }
  // Takes two counts and gives back one.
  aie.device(npu2_1col) @short {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) : memref<16xi32>
    %lock = aie.lock(%mem, 0) {init = 4 : i32}
    aie.memtile_dma(%mem) {
      %one = arith.constant 1 : i32
      %two = arith.constant 2 : i32
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.use_lock(%lock, AcquireGreaterEqual, %two)
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.use_lock(%lock, Release, %one)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  }
  aie.device(npu2_1col) @dma_once {
    %t = aie.tile(0, 2)
    %buf = aie.buffer(%t) : memref<16xi32>
    %lock = aie.lock(%t, 0) {init = 1 : i32}
    aie.mem(%t) {
      %0 = aie.dma(MM2S, 0) {loop = false} [{
        %one = arith.constant 1 : i32
        aie.use_lock(%lock, AcquireGreaterEqual, %one)
        aie.dma_bd(%buf : memref<16xi32>)
        aie.use_lock(%lock, Release, %one)
      }]
      aie.end
    }
  }
  aie.device(npu2_1col) @receiving {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) : memref<16xi32>
    aie.memtile_dma(%mem) {
      %0 = aie.dma_start(S2MM, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  }
  aie.device(npu2_1col) @ends {
  }
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @self_gated() {
      aiex.npu.load_pdi {device_ref = @self_gated}
      aiex.npu.load_pdi {device_ref = @ends}
    }
    aie.runtime_sequence @trading() {
      aiex.npu.load_pdi {device_ref = @trading}
      aiex.npu.load_pdi {device_ref = @ends}
    }
    aie.runtime_sequence @dma_loop() {
      aiex.npu.load_pdi {device_ref = @dma_loop}
      aiex.npu.load_pdi {device_ref = @ends}
    }
    aie.runtime_sequence @short() {
      aiex.npu.load_pdi {device_ref = @short}
      aiex.npu.load_pdi {device_ref = @ends}
    }
    aie.runtime_sequence @dma_once() {
      aiex.npu.load_pdi {device_ref = @dma_once}
      aiex.npu.load_pdi {device_ref = @ends}
    }
    aie.runtime_sequence @receiving() {
      aiex.npu.load_pdi {device_ref = @receiving}
      aiex.npu.load_pdi {device_ref = @ends}
    }
  }
}

//--- ctrlpkt.mlir

// Streamed as control packets, the same: no teardown packets for @endless, and
// an overlay load of the other copy after it and at the sequence's end.

// CTRLPKT-LABEL: aie.runtime_sequence @seq
// CTRLPKT:      aiex.npu.load_pdi {device_ref = @ctrl_pkt_overlay,
// CTRLPKT-NEXT: aiex.npu.load_pdi {device_ref = @endless, expand_mode = 3 : i32}
// CTRLPKT-NOT:  aiex.npu.load_pdi
// CTRLPKT:      aiex.npu.load_pdi {device_ref = @ctrl_pkt_overlay_copy,
// CTRLPKT-NEXT: aiex.npu.load_pdi {device_ref = @endless, expand_mode = 3 : i32}
// CTRLPKT-NOT:  aiex.npu.load_pdi
// CTRLPKT:      aiex.npu.load_pdi {device_ref = @ctrl_pkt_overlay,
// CTRLPKT-NEXT: {{^    }}}

module {
  aie.device(npu2_1col) @ctrl_pkt_overlay {
    %shim = aie.tile(0, 0)
    aie.shim_mux(%shim) {
      aie.connect<DMA : 0, North : 3> {aie.is_ctrl_pkt_overlay}
    }
    %mem = aie.tile(0, 1)
    aie.switchbox(%mem) {
      %a = aie.amsel<5> (3)
      aie.masterset(TileControl : 0, %a) {aie.is_ctrl_pkt_overlay}
      aie.packet_rules(South : 1) {
        aie.rule(31, 26, %a)
      } {aie.is_ctrl_pkt_overlay}
    }
  }
  aie.device(npu2_1col) @endless {
    %mem = aie.tile(0, 1)
    %buf = aie.buffer(%mem) {address = 0 : i32, sym_name = "buf"} : memref<16xi32>
    aie.memtile_dma(%mem) {
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16) {bd_id = 0 : i32, next_bd_id = 0 : i32}
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  } {overlay = @ctrl_pkt_overlay}
  aie.device(npu2_1col) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @endless}
      aiex.npu.load_pdi {device_ref = @endless}
    }
  }
}

//--- resident.mlir

// On npu1 a reset clears data memory, so the reset after a configuration
// sending without end clears a buffer resident on a global another
// configuration holds; on npu2 the reset keeps it. The firmware would skip
// that reset on the next dispatch, as the PDI it loaded last, so the device
// gets no init entry and the sequence's first load keeps its preload.

// NPU2-NOT:   @reconfig_init
// NPU2-LABEL: aie.runtime_sequence @seq
// NPU2:      aiex.npu.load_pdi {device_ref = @empty_0
// NPU2-NEXT: aiex.npu.write_config @kept{{$}}
// NPU2-NEXT: aiex.npu.load_pdi {device_ref = @empty_1
// NPU2-NEXT: aiex.npu.write_config @other{{$}}
// NPU2-NEXT: aiex.npu.write_teardown @other
module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu1_1col) @kept {
    %mem = aie.tile(0, 1)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%mem) {sym_name = "kept", resident = @w} : memref<16xi32>
    aie.memtile_dma(%mem) {
      // expected-note@+1 {{sends without end here}}
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  }
  aie.device(npu1_1col) @other {
    %mem = aie.tile(0, 1)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%mem) {sym_name = "other", resident = @w} : memref<16xi32>
  }
  aie.device(npu1_1col) @main {
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @kept}
      // expected-error@+1 {{resets the array between @kept and @other, which both hold a buffer resident on @w; teardown cannot drain @kept, which sends without end}}
      aiex.npu.load_pdi {device_ref = @other}
    }
  }
}

// -----

// Ending on @kept, the sequence ends in a reset, which clears what @other
// finds when the sequence runs again.

// NPU2-LABEL: aie.runtime_sequence @seq
// NPU2:      aiex.npu.load_pdi {device_ref = @empty_0
// NPU2-NEXT: aiex.npu.write_config @other{{$}}
// NPU2-NEXT: aiex.npu.write_teardown @other
// NPU2-NEXT: aiex.npu.write_config @kept after @other
// NPU2-NEXT: aiex.npu.load_pdi {device_ref = @empty_1
// NPU2-NEXT: {{^    }}}
module {
  memref.global "private" @w : memref<16xi32>
  aie.device(npu1_1col) @kept {
    %mem = aie.tile(0, 1)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%mem) {sym_name = "kept", resident = @w} : memref<16xi32>
    aie.memtile_dma(%mem) {
      // expected-note@+1 {{sends without end here}}
      %0 = aie.dma_start(MM2S, 0, ^bd0, ^end)
    ^bd0:
      aie.dma_bd(%buf : memref<16xi32> offset = 0 len = 16)
      aie.next_bd ^bd0
    ^end:
      aie.end
    }
  }
  aie.device(npu1_1col) @other {
    %mem = aie.tile(0, 1)
    // expected-note@+1 {{resident here}}
    %buf = aie.buffer(%mem) {sym_name = "other", resident = @w} : memref<16xi32>
  }
  aie.device(npu1_1col) @main {
    // expected-error@+1 {{resets the array between @kept and @other, which both hold a buffer resident on @w when the sequence runs again; teardown cannot drain @kept, which sends without end}}
    aie.runtime_sequence @seq() {
      aiex.npu.load_pdi {device_ref = @other}
      aiex.npu.load_pdi {device_ref = @kept}
    }
  }
}
