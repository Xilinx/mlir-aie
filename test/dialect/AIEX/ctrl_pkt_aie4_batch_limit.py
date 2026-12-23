# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %python %s

"""Check both consumers of the AIE4 stream layout across the batch limit."""

import re
import subprocess


def run(tool, *args, source):
    return subprocess.check_output([tool, *args], input=source, text=True)


for count in (127, 128, 129):
    data = ", ".join(map(str, range(count * 16)))
    source = f"""
    aie.device(npu3) {{
      aie.runtime_sequence() attributes {{aiex.batch_control_packets}} {{
        aiex.control_packet {{address = 0x680000 : ui32, data = array<i32: {data}>, opcode = 0 : i32, stream_id = 0 : i32}}
      }}
    }}
    """
    ir = run(
        "aie-opt",
        "-aie-legalize-ctrl-packet",
        "-aie-ctrl-packet-infer-tiles",
        "-aie-generate-column-control-overlay=configuration=true adaptive=false",
        "-aie-import-overlay",
        source=source,
    )
    dma = run("aie-opt", "-aie-ctrl-packet-to-dma", source=ir)
    binary = run(
        "aie-translate", "--aie-ctrlpkt-to-bin", "-aie-output-binary=false", source=ir
    )
    words = [int(word, 16) for word in binary.split()]
    bds = re.findall(r"aie.dma_bd\(.*?offset = (\d+) len = (\d+)", dma)
    expected = []
    ranges = []
    for first in range(0, count, 128):
        stop = min(first + 128, count)
        ranges.append((len(expected), 1 + 17 * (stop - first)))
        expected.append(27)  # Controller of (0, 2).
        for packet in range(first, stop):
            expected.append((15 << 21) | (0x80000 // 4 + packet * 16))
            expected.extend(range(packet * 16, (packet + 1) * 16))
    assert [(int(o), int(n)) for o, n in bds] == ranges, bds
    assert words == expected, count
