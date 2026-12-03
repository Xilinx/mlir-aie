# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# RUN: %python %s | FileCheck %s

"""The links a fifo's ends are bound to (``ObjectFifo.links``).

A fifo a core fills, distributed on a memtile and forwarded to another reader
too: both links read it. Its pieces each have the distribute as their
producer's link, and a fifo only workers touch has none. An end not yet
passed to a link counts for nothing until it is.
"""

import aie.iron as iron
import numpy as np
from aie.iron import ObjectFifo, Worker
from aie.iron.device import NPU2

iron.set_current_device(NPU2())
row_ty = np.ndarray[(16,), np.dtype[np.int32]]
half_ty = np.ndarray[(8,), np.dtype[np.int32]]


def touch_fn(a):
    a.acquire(1)
    a.release(1)


rows = ObjectFifo(row_ty, name="rows")
Worker(touch_fn, [rows.prod()])
print("unread", len(rows.links))
# CHECK: unread 0

halves = rows.cons().split([0, 8], obj_types=[half_ty, half_ty], names=["h0", "h1"])
copy = rows.cons().forward(name="copy")
print("rows", [len(link.srcs) for link in rows.links])
# CHECK: rows [1, 1]
print("rows reads", [link.srcs[0].object_fifo is rows for link in rows.links])
# CHECK: rows reads [True, True]
print("halves", [link is rows.links[0] for h in halves for link in h.links])
# CHECK: halves [True, True]
print("copy", [link is rows.links[1] for link in copy.links])
# CHECK: copy [True]

plain = ObjectFifo(row_ty, name="plain")
Worker(touch_fn, [plain.prod()])
Worker(touch_fn, [plain.cons()])
print("plain", len(plain.links))
# CHECK: plain 0
pending = plain.cons()
print("pending", len(plain.links))
# CHECK: pending 0
