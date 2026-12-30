# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""txn_suffix.py FULL PREFIX SUFFIX: SUFFIX is FULL without PREFIX's ops.

Each argument is a TXN binary: 4 header words (version, device, op count,
bytes), then the ops. FULL must start with PREFIX's ops, byte for byte, and
SUFFIX's ops must be the rest of FULL's.
"""

import struct
import sys


def header(b):
    return struct.unpack("<4I", b[:16])


full, prefix, suffix = (open(p, "rb").read() for p in sys.argv[1:4])
hf, hp, hs = header(full), header(prefix), header(suffix)
body = prefix[16:]
assert hf[:2] == hp[:2] == hs[:2], "the streams are for different devices"
assert full[16 : 16 + len(body)] == body, "FULL does not start with PREFIX's ops"
assert (
    hs[2] == hf[2] - hp[2]
), f"SUFFIX has {hs[2]} ops, FULL less PREFIX {hf[2] - hp[2]}"
assert suffix[16:] == full[16 + len(body) :], "SUFFIX's ops differ from FULL's"
assert hs[3] == len(suffix), "SUFFIX's byte count"
print(f"switch == full less configure_a: {hs[2]} ops")
