// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// REQUIRES: peano, aiebu_aie4
// RUN: split-file %s %t
// RUN: aiecc --get-full-elf --load-pdi-to-ctrl-pkt --ctrlpkt-multicast-span=0 --get=npu_expanded.mlir --tmpdir=%t/off/work --output-dir=%t/off %t/input.mlir
// RUN: aiecc --get-full-elf --load-pdi-to-ctrl-pkt --ctrlpkt-multicast-span=1 --get=npu_expanded.mlir --tmpdir=%t/on/work --output-dir=%t/on %t/input.mlir
// RUN: %python %t/check.py %t/off/npu_expanded.mlir %t/on/npu_expanded.mlir

// A runs the same add on two cores and initializes a lock in column 0.
// B uses only column 2, with different programs and data on the same cores.
// Compare the programs delivered by multicast with a unicast reference so
// that no particular Peano instruction encoding or packet count is required.

//--- check.py
import re
import sys
from pathlib import Path

# AIE4 addresses of (2,2) and (2,4), including the hardware row offset.
tiles = (0x4600000, 0x4800000)


def programs(path, multicast):
    text = Path(path).read_text()
    if multicast:
        assert "tiles = [#aie.tile<2, 2>, #aie.tile<2, 4>]" in text
    else:
        assert "multicast_id" not in text

    loads = text.split("aiex.npu.write_reset")[1:]
    assert len(loads) == 4
    images = []
    for device, load in zip("aaba", loads):
        assert "aiex.npu.write_config @ctrl_pkt_overlay" in load
        assert re.findall(r"aiex.set_device @(\w+)", load) == [device]
        # Lock 0 on (0,2) belongs to A alone.
        lock = (
            "address = 7004160 : ui32, aiex.batch_setup_write, "
            "data = array<i32: 1>"
        )
        assert (lock in load) == (device == "a")
        image = [[], []]
        data = []
        shared_code = False
        for addr, words, group in re.findall(
            r"aiex\.control_packet \{address = (\d+) : ui32, "
            r"data = array<i32: ([^>]+)>(?:, multicast_id = (\d+))?",
            load,
        ):
            addr = int(addr)
            if group:
                assert multicast and group == "0"
            for row, base in enumerate(tiles):
                offset = addr - base
                if offset == 0x4000:
                    data.append((row, words, bool(group)))
                if 0x80000 <= offset < 0x88000:
                    shared_code |= bool(group)
                    for dest in (0, 1) if group else (row,):
                        image[dest].extend(
                            (offset + 4 * i, word)
                            for i, word in enumerate(words.split(", "))
                        )
        if device == "b":
            assert sorted(data) == [(0, "2222", False), (1, "4444", False)], data
        elif multicast:
            assert shared_code
            assert data == [(0, "1111", True)], data
        else:
            assert sorted(data) == [(0, "1111", False), (1, "1111", False)], data
        assert all(image)
        images.append(image)
    a, repeat, b, restored = images
    assert a == repeat == restored
    assert a[0] == a[1]
    assert b[0] != b[1] and a[0] not in b
    return images


assert programs(sys.argv[1], False) == programs(sys.argv[2], True)

//--- input.mlir
module {
  aie.device(npu3) @main {
    aie.runtime_sequence @sequence() {
      aiex.npu.load_pdi {device_ref = @a}
      // Keep two distinct load sites across canonicalization.
      aiex.control_packet_barrier
      aiex.npu.load_pdi {device_ref = @a}
      aiex.npu.load_pdi {device_ref = @b}
      aiex.npu.load_pdi {device_ref = @a}
    }
  }
  aie.device(npu3) @a {
    %left = aie.tile(0, 2)
    %lock = aie.lock(%left, 0) {init = 1 : i32}
    %t2 = aie.tile(2, 2)
    %b2 = aie.buffer(%t2) {address = 16384 : i32, sym_name = "b2"} : memref<1xi32> = dense<1111>
    aie.core(%t2) {
      %i = arith.constant 0 : index
      %k = arith.constant 3 : i32
      %v = memref.load %b2[%i] : memref<1xi32>
      %r = arith.addi %v, %k : i32
      memref.store %r, %b2[%i] : memref<1xi32>
      aie.end
    }
    %t4 = aie.tile(2, 4)
    %b4 = aie.buffer(%t4) {address = 16384 : i32, sym_name = "b4"} : memref<1xi32> = dense<1111>
    aie.core(%t4) {
      %i = arith.constant 0 : index
      %k = arith.constant 3 : i32
      %v = memref.load %b4[%i] : memref<1xi32>
      %r = arith.addi %v, %k : i32
      memref.store %r, %b4[%i] : memref<1xi32>
      aie.end
    }
  }
  aie.device(npu3) @b {
    %t2 = aie.tile(2, 2)
    %b2 = aie.buffer(%t2) {address = 16384 : i32, sym_name = "b2"} : memref<1xi32> = dense<2222>
    aie.core(%t2) {
      %i = arith.constant 0 : index
      %k = arith.constant 3 : i32
      %v = memref.load %b2[%i] : memref<1xi32>
      %r = arith.muli %v, %k : i32
      memref.store %r, %b2[%i] : memref<1xi32>
      aie.end
    }
    %t4 = aie.tile(2, 4)
    %b4 = aie.buffer(%t4) {address = 16384 : i32, sym_name = "b4"} : memref<1xi32> = dense<4444>
    aie.core(%t4) {
      %i = arith.constant 0 : index
      %k = arith.constant 3 : i32
      %v = memref.load %b4[%i] : memref<1xi32>
      %r = arith.subi %v, %k : i32
      memref.store %r, %b4[%i] : memref<1xi32>
      aie.end
    }
  }
}
