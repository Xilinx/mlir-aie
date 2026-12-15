# verify_npu_memcpy_migration.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Equivalence oracle for aiex.npu.dma_memcpy_nd → task-syntax migration.

Proves (or disproves) that a migrated MLIR file lowers to the same NPU
instruction stream as the original.  For each // ----- chunk that contains a
runtime_sequence, both texts are lowered through the same NPU DMA pipeline and
the binary TXN outputs are compared, with three optional normalizations
(all enabled by default):

  N1 (offset-word): zero BD buffer-offset words subsequently overwritten by
  an address_patch on both sides before comparing.

  N2 (token-bit): mask the issue-token bit (bit 31) of push_queue writes
  for DMA channels that have no corresponding npu.sync anywhere in the stream.

  N3 (bd-id-order): compare AIE2/AIE2P streams by replaying BD register writes
  and address patches into per-push BD-chain snapshots (ignoring allocated
  bd_id / next_bd numbering and safe pre-push write ordering), while preserving
  all push, TCT, and non-BD register order and rejecting in-flight BD
  overwrite hazards.

Pass pipeline is taken verbatim from getNpuDmaLoweringPipeline in
tools/aiecc/IRTransforms.h.

Developer-only tool: requires aie-opt and aie-translate from a build directory.
Not installed via python/CMakeLists.txt (which only tracks source files shipped
in the wheel).  Invoke directly from the repository root.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# NPU DMA lowering pipeline
# (from getNpuDmaLoweringPipeline in tools/aiecc/IRTransforms.h)
# ---------------------------------------------------------------------------

_DEVICE_PASSES = (
    "aie-resolve-address-patch-buffers,"
    "aie-materialize-bd-chains,"
    "aie-substitute-shim-dma-allocations,"
    "aie-unroll-runtime-sequence-loops,"
    "canonicalize,"
    "aie-normalize-dma-bd-dims,"
    "aie-decompose-large-dma-bd,"
    "aie-split-long-repeats,"
    "aie-lower-dynamic-bd-pool,"
    "canonicalize,"
    "aie-assign-runtime-sequence-bd-ids,"
    "aie-dma-tasks-to-npu,"
    "aie-lower-dma-channel-reset,"
    "aie-dma-to-npu,"
    "aie-lower-set-lock,"
    "aie-lower-core-reset,"
    "cse"
)


def _build_pipeline(has_objectfifo: bool = False, full_flow: bool = False) -> str:
    device_passes = _DEVICE_PASSES
    if has_objectfifo:
        # aie-objectFifo-stateful-transform materializes shim_dma_allocation
        # and buffer symbols that subsequent passes require.
        device_passes = "aie-objectFifo-stateful-transform," + device_passes
    if full_flow:
        # aie-assign-buffer-addresses is needed for designs that use
        # aie.buffer ops (e.g. those with AIE cores) so the NPU pipeline
        # can resolve buffer addresses it encounters.
        device_passes = "aie-assign-buffer-addresses," + device_passes
    return f"builtin.module(aie.device({device_passes}))"


# ---------------------------------------------------------------------------
# TXN binary format constants (from include/aie/Runtime/TxnEncoding.h)
# ---------------------------------------------------------------------------

TXN_OPC_WRITE = 0x00  # 6 words: [opc, 0, addr, 0, val, size]
TXN_OPC_BLOCKWRITE = 0x01  # 4+N words: [opc, col|row, addr, size, data...]
TXN_OPC_BLOCKSET = 0x02
TXN_OPC_MASKWRITE = 0x03  # 7 words
TXN_OPC_MASKPOLL = 0x04  # 7 words
TXN_OPC_NOOP = 0x05
TXN_OPC_PREEMPT = 0x06  # 1 word
TXN_OPC_MASKPOLL_BUSY = 0x07  # 7 words
TXN_OPC_LOADPDI = 0x08  # 4 words
TXN_OPC_LOAD_PM_START = 0x09
TXN_OPC_CREATE_SCRATCHPAD = 0x0A  # 4 words
TXN_OPC_UPDATE_STATE_TABLE = 0x0B
TXN_OPC_UPDATE_REG = 0x0C  # 3 words
TXN_OPC_UPDATE_SCRATCH = 0x0D  # 1 word
TXN_OPC_TCT = (
    0x80  # 4 words: [opc, size, dir|row<<8|col<<16, nrow<<8|ncol<<16|chan<<24]
)
TXN_OPC_DDR_PATCH = (
    0x81  # 12 words: [opc, size, 0,0,0, action, regaddr,0, argidx,0, plus_lo,plus_hi]
)

# DMA queue register offsets for AIE2/AIE2P shim tiles (from AIETargetModel.cpp)
# queue = control + 4; control = 0x1D200 + chan*8 (S2MM), 0x1D210 + chan*8 (MM2S)
_AIE2_S2MM_QUEUE_BASE = 0x1D204  # S2MM ch0 queue register offset
_AIE2_MM2S_QUEUE_BASE = 0x1D214  # MM2S ch0 queue register offset
_AIE2_COL_SHIFT = 25
_AIE2_ROW_SHIFT = 20
_AIE2_REG_MASK = (1 << _AIE2_ROW_SHIFT) - 1
_AIE2_DEV_GENS = frozenset({3, 4})  # 3: AIE2/NPU1, 4: AIE2P/NPU2


# ---------------------------------------------------------------------------
# TXN binary parser
# ---------------------------------------------------------------------------


@dataclass
class TxnOp:
    opc: int
    start: int  # word index in the binary word list
    size: int  # total words for this instruction


def _parse_txn_body_checked(words: list[int]) -> tuple[list[TxnOp], bool]:
    """Parse TXN instructions after the 4-word header; return (ops, all_valid)."""
    ops: list[TxnOp] = []
    i = 4
    n = len(words)
    while i < n:
        opc = words[i] & 0xFF
        if opc == TXN_OPC_WRITE:
            if i + 6 > n:
                return ops, False
            ops.append(TxnOp(opc, i, 6))
            i += 6
        elif opc in (TXN_OPC_BLOCKWRITE, TXN_OPC_BLOCKSET):
            if i + 4 > n:
                return ops, False
            byte_size = words[i + 3]
            if byte_size < 16 or byte_size % 4 != 0:
                return ops, False
            total = byte_size // 4
            if i + total > n:
                return ops, False
            ops.append(TxnOp(opc, i, total))
            i += total
        elif opc in (TXN_OPC_MASKWRITE, TXN_OPC_MASKPOLL, TXN_OPC_MASKPOLL_BUSY):
            if i + 7 > n:
                return ops, False
            ops.append(TxnOp(opc, i, 7))
            i += 7
        elif opc in (TXN_OPC_NOOP, TXN_OPC_PREEMPT, TXN_OPC_UPDATE_SCRATCH):
            ops.append(TxnOp(opc, i, 1))
            i += 1
        elif opc in (TXN_OPC_LOAD_PM_START, TXN_OPC_UPDATE_STATE_TABLE):
            if i + 2 > n:
                return ops, False
            ops.append(TxnOp(opc, i, 2))
            i += 2
        elif opc == TXN_OPC_UPDATE_REG:
            if i + 3 > n:
                return ops, False
            ops.append(TxnOp(opc, i, 3))
            i += 3
        elif opc in (TXN_OPC_LOADPDI, TXN_OPC_CREATE_SCRATCHPAD):
            if i + 4 > n:
                return ops, False
            ops.append(TxnOp(opc, i, 4))
            i += 4
        elif opc >= 0x80:
            if i + 2 > n:
                return ops, False
            byte_size = words[i + 1]
            min_bytes = 8
            if opc == TXN_OPC_TCT:
                min_bytes = 16
            elif opc == TXN_OPC_DDR_PATCH:
                min_bytes = 48
            if byte_size < min_bytes or byte_size % 4 != 0:
                return ops, False
            total = byte_size // 4
            if i + total > n:
                return ops, False
            ops.append(TxnOp(opc, i, total))
            i += total
        else:
            return ops, False
    return ops, True


def parse_txn_body(words: list[int]) -> list[TxnOp]:
    """Parse TXN instructions from a word list (skips the 4-word header)."""
    ops, _ = _parse_txn_body_checked(words)
    return ops


def _decode_dma_queue(addr: int) -> Optional[tuple[int, int, int, int]]:
    """Decode a register address to (col, row, dir, chan) if it is a DMA task-queue register.

    dir=0 for S2MM, dir=1 for MM2S.  Returns None if the address does not
    match a known shim-tile DMA queue register (AIE2/AIE2P layout).
    """
    col = (addr >> _AIE2_COL_SHIFT) & 0xFF
    row = (addr >> _AIE2_ROW_SHIFT) & 0x1F
    if row != 0:
        return None
    offset = addr & ((1 << _AIE2_ROW_SHIFT) - 1)

    # Two channels per direction; an open-ended range would read the MM2S
    # queues (0x1D214, 0x1D21C) as S2MM channels 2 and 3.
    for base, direction in ((_AIE2_S2MM_QUEUE_BASE, 0), (_AIE2_MM2S_QUEUE_BASE, 1)):
        rel = offset - base
        if rel in (0, 8):
            return (col, row, direction, rel // 8)
    return None


# ---------------------------------------------------------------------------
# N1 / N2 normalizations
# ---------------------------------------------------------------------------


def apply_n1(words_a: list[int], words_b: list[int]) -> int:
    """N1 offset-word normalization (in-place on both word lists).

    For every address_patch (DDR_PATCH) targeting register address X, find the
    most recent preceding blockwrite that covers X and zero the corresponding
    data word on both sides.  Return the number of words zeroed across both
    sides.
    """
    count = 0
    for words in (words_a, words_b):
        ops = parse_txn_body(words)
        # Track active blockwrites seen so far: (bw_start, bw_addr, bw_count)
        bws: list[tuple[int, int, int]] = []
        for op in ops:
            if op.opc == TXN_OPC_BLOCKWRITE:
                bw_addr = words[op.start + 2]
                bw_byte_size = words[op.start + 3]
                bw_data_count = bw_byte_size // 4 - 4
                bws.append((op.start, bw_addr, bw_data_count))
            elif op.opc == TXN_OPC_DDR_PATCH and words[op.start + 7] == 0:
                regaddr = words[op.start + 6]
                for bw_start, bw_addr, bw_count in reversed(bws):
                    if bw_addr <= regaddr < bw_addr + bw_count * 4:
                        rel = regaddr - bw_addr
                        if rel % 4 == 0:
                            data_word_pos = bw_start + 4 + rel // 4
                            if words[data_word_pos] != 0:
                                words[data_word_pos] = 0
                                count += 1
                        break
    return count


def apply_n2(words_a: list[int], words_b: list[int]) -> int:
    """N2 token-bit normalization (in-place on both word lists).

    For DMA channels with no npu.sync (TCT) in the combined stream, mask bit 31
    (issue-token) of WRITE32 ops targeting that channel's task-queue register.
    Return the number of values modified across both sides.
    """

    def collect_syncs(words: list[int]) -> set[tuple[int, int, int, int]]:
        syncs: set[tuple[int, int, int, int]] = set()
        for op in parse_txn_body(words):
            if op.opc == TXN_OPC_TCT:
                w2 = words[op.start + 2]
                w3 = words[op.start + 3]
                dir_ = w2 & 0xFF
                row = (w2 >> 8) & 0xFF
                col = (w2 >> 16) & 0xFF
                nrow = (w3 >> 8) & 0xFF
                ncol = (w3 >> 16) & 0xFF
                chan = (w3 >> 24) & 0xFF
                for dc in range(max(1, ncol)):
                    for dr in range(max(1, nrow)):
                        syncs.add((col + dc, row + dr, dir_, chan))
        return syncs

    # A channel with a sync on EITHER side keeps its token bit.
    syncs = collect_syncs(words_a) | collect_syncs(words_b)

    count = 0
    for words in (words_a, words_b):
        for op in parse_txn_body(words):
            if op.opc == TXN_OPC_WRITE and words[op.start + 3] == 0:
                addr = words[op.start + 2]
                val = words[op.start + 4]
                channel = _decode_dma_queue(addr)
                if channel is not None and (val & 0x80000000):
                    if channel not in syncs:
                        words[op.start + 4] = val & 0x7FFFFFFF
                        count += 1
    return count


# ---------------------------------------------------------------------------
# N3 BD-id and safe write-order normalization (AIE2 / AIE2P)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DmaTileLayout:
    bd_base: int
    num_bds: int
    bd_stride: int
    bd_words: int
    next_bd_word: int
    use_next_bit: int
    next_bd_shift: int
    next_bd_mask: int
    start_bd_mask: int
    queues: dict[int, tuple[int, int]]
    status: dict[int, tuple[int, int]]
    pool_size: int  # 0: shared across channels; >0: split by channel parity


_AIE2_DMA_LAYOUTS: dict[str, _DmaTileLayout] = {
    "shim": _DmaTileLayout(
        bd_base=0x1D000,
        num_bds=16,
        bd_stride=0x20,
        bd_words=8,
        next_bd_word=7,
        use_next_bit=26,
        next_bd_shift=27,
        next_bd_mask=0xF,
        start_bd_mask=0xF,
        queues={0x1D204: (0, 0), 0x1D20C: (0, 1), 0x1D214: (1, 0), 0x1D21C: (1, 1)},
        status={0x1D220: (0, 0), 0x1D224: (0, 1), 0x1D228: (1, 0), 0x1D22C: (1, 1)},
        pool_size=0,
    ),
    "mem": _DmaTileLayout(
        bd_base=0xA0000,
        num_bds=48,
        bd_stride=0x20,
        bd_words=8,
        next_bd_word=1,
        use_next_bit=19,
        next_bd_shift=20,
        next_bd_mask=0x3F,
        start_bd_mask=0x3F,
        queues={
            **{0xA0604 + 8 * c: (0, c) for c in range(6)},
            **{0xA0634 + 8 * c: (1, c) for c in range(6)},
        },
        status={
            **{0xA0660 + 4 * c: (0, c) for c in range(6)},
            **{0xA0680 + 4 * c: (1, c) for c in range(6)},
        },
        pool_size=24,
    ),
    "core": _DmaTileLayout(
        bd_base=0x1D000,
        num_bds=16,
        bd_stride=0x20,
        bd_words=6,
        next_bd_word=5,
        use_next_bit=26,
        next_bd_shift=27,
        next_bd_mask=0xF,
        start_bd_mask=0xF,
        queues={0x1DE04: (0, 0), 0x1DE0C: (0, 1), 0x1DE14: (1, 0), 0x1DE1C: (1, 1)},
        status={0x1DF00: (0, 0), 0x1DF04: (0, 1), 0x1DF10: (1, 0), 0x1DF14: (1, 1)},
        pool_size=0,
    ),
}

_ChannelKey = tuple[int, int, int, int]  # (col, row, dir, chan)
_BdKey = tuple[tuple[int, int], int]  # ((col, row), bd_id)
_BdWord = Optional[tuple[tuple, tuple[tuple, ...]]]

_STATUS_QSIZE_MASK = 0x7 << 20
_STATUS_IDLE_MASK = _STATUS_QSIZE_MASK | (1 << 19) | 0x3C


@dataclass
class _QueueEntry:
    bd_keys: frozenset[_BdKey]
    has_token: bool


@dataclass
class _ChannelState:
    queue: list[_QueueEntry] = field(default_factory=list)
    unconsumed_tokens: int = 0


@dataclass
class _N3Trace:
    device: tuple[int, int, int, int, int, int]
    events: list[tuple]
    dirty_snapshots: list[tuple[tuple[int, int], tuple]]
    push_count: int


def _decode_header_device(words: list[int]) -> tuple[int, int, int, int, int, int]:
    w0, w1 = words[0], words[1]
    return (
        w0 & 0xFF,  # major
        (w0 >> 8) & 0xFF,  # minor
        (w0 >> 16) & 0xFF,  # dev_gen
        (w0 >> 24) & 0xFF,  # num_rows
        w1 & 0xFF,  # num_cols
        (w1 >> 8) & 0xFF,  # num_mem_tile_rows
    )


def _tile_kind_and_layout(
    addr: int, num_mem_tile_rows: int
) -> tuple[tuple[int, int], int, _DmaTileLayout]:
    col = (addr >> _AIE2_COL_SHIFT) & 0x7F
    row = (addr >> _AIE2_ROW_SHIFT) & 0x1F
    offset = addr & _AIE2_REG_MASK
    kind = "shim" if row == 0 else ("mem" if row <= num_mem_tile_rows else "core")
    return (col, row), offset, _AIE2_DMA_LAYOUTS[kind]


def _decode_bd_word(layout: _DmaTileLayout, offset: int) -> Optional[tuple[int, int]]:
    rel = offset - layout.bd_base
    if rel < 0 or rel >= layout.num_bds * layout.bd_stride or rel % 4 != 0:
        return None
    bd_id = rel // layout.bd_stride
    word_idx = (rel % layout.bd_stride) // 4
    if word_idx >= layout.bd_words:
        return None
    return bd_id, word_idx


def _retire_on_tct(state: _ChannelState) -> None:
    """Retire pushes up to and including the oldest token-issuing entry.

    If an earlier status poll retired a token-issuing entry without consuming
    its TCT, this TCT consumes that queued hardware token instead of retiring
    a newer in-flight entry.
    """
    if state.unconsumed_tokens > 0:
        state.unconsumed_tokens -= 1
        return
    for idx, entry in enumerate(state.queue):
        if entry.has_token:
            del state.queue[: idx + 1]
            return


def _retire_on_status_poll(state: _ChannelState, val: int, mask: int) -> None:
    """Retire queue entries proved drained by a DMA_Status maskpoll."""
    if (mask & _STATUS_IDLE_MASK) == _STATUS_IDLE_MASK and (
        val & _STATUS_IDLE_MASK
    ) == 0:
        state.unconsumed_tokens += sum(1 for entry in state.queue if entry.has_token)
        state.queue.clear()
        return
    if (mask & _STATUS_QSIZE_MASK) == 0:
        return
    bound = 0
    for size in range(8):
        if ((size << 20) & mask & _STATUS_QSIZE_MASK) == (
            val & mask & _STATUS_QSIZE_MASK
        ):
            bound = size
    keep = bound + 1
    if len(state.queue) > keep:
        n_retire = len(state.queue) - keep
        state.unconsumed_tokens += sum(
            1 for entry in state.queue[:n_retire] if entry.has_token
        )
        del state.queue[:n_retire]


def _replay_n3_trace(
    words: list[int], *, use_n1: bool = True
) -> tuple[Optional[_N3Trace], str]:
    """Replay a TXN stream into ordered observable events for N3 comparison."""
    if len(words) < 4:
        return None, "stream shorter than 4-word TXN header"
    device = _decode_header_device(words)
    dev_gen = device[2]
    num_mem_tile_rows = device[5]
    if dev_gen not in _AIE2_DEV_GENS:
        return None, f"unsupported dev_gen={dev_gen}"

    ops, valid = _parse_txn_body_checked(words)
    if not valid:
        return None, "unrecognized or truncated TXN instruction"

    bds: dict[_BdKey, list[_BdWord]] = {}
    dirty_bds: set[_BdKey] = set()
    channel_states: dict[_ChannelKey, _ChannelState] = {}
    events: list[tuple] = []
    push_count = 0

    def active_channel_for_bd(bd_key: _BdKey) -> Optional[_ChannelKey]:
        for ch_key, state in channel_states.items():
            for entry in state.queue:
                if bd_key in entry.bd_keys:
                    return ch_key
        return None

    def ensure_bd(bd_key: _BdKey, layout: _DmaTileLayout) -> Optional[list[_BdWord]]:
        live_ch = active_channel_for_bd(bd_key)
        if live_ch is not None:
            return None
        slots = bds.get(bd_key)
        if slots is None:
            new_slots: list[_BdWord] = [None] * layout.bd_words
            bds[bd_key] = new_slots
            slots = new_slots
        dirty_bds.add(bd_key)
        return slots

    def resolve_chain(
        tile: tuple[int, int],
        layout: _DmaTileLayout,
        chan: int,
        start_bd_id: int,
    ) -> tuple[Optional[tuple[tuple, Optional[int], frozenset[_BdKey]]], str]:
        chain: list[tuple] = []
        seen: dict[int, int] = {}
        bd_keys: set[_BdKey] = set()
        cur_id = start_bd_id
        loop_target: Optional[int] = None

        while True:
            if cur_id in seen:
                loop_target = seen[cur_id]
                break
            if cur_id < 0 or cur_id >= layout.num_bds:
                return None, f"BD id {cur_id} out of range on tile {tile}"
            if layout.pool_size > 0:
                lo = (chan & 1) * layout.pool_size
                hi = lo + layout.pool_size
                if not (lo <= cur_id < hi):
                    return (
                        None,
                        f"BD id {cur_id} outside channel {chan} pool [{lo}, {hi})",
                    )

            seen[cur_id] = len(chain)
            bd_key = (tile, cur_id)
            bd_keys.add(bd_key)
            slots = bds.get(bd_key)
            if slots is None or any(slot is None for slot in slots):
                return None, f"push references unwritten BD {cur_id} on tile {tile}"

            next_entry = slots[layout.next_bd_word]
            assert next_entry is not None
            next_base, next_updates = next_entry
            if next_base[0] != "val" or next_updates:
                return (
                    None,
                    f"non-static next_bd word on tile {tile} bd_id {cur_id}",
                )
            w_next = next_base[1]
            use_next = bool((w_next >> layout.use_next_bit) & 1)
            nxt_id = (w_next >> layout.next_bd_shift) & layout.next_bd_mask

            norm_words: list[tuple] = []
            for w_idx, slot in enumerate(slots):
                assert slot is not None
                base, updates = slot
                if w_idx == layout.next_bd_word and use_next:
                    base = (
                        "val",
                        base[1] & ~(layout.next_bd_mask << layout.next_bd_shift),
                    )
                norm_words.append((base, updates))
            chain.append(tuple(norm_words))
            dirty_bds.discard(bd_key)

            if not use_next:
                break
            cur_id = nxt_id

        return (tuple(chain), loop_target, frozenset(bd_keys)), ""

    for op in ops:
        s = op.start
        opc = op.opc

        if opc == TXN_OPC_WRITE:
            if words[s + 3] != 0:
                events.append(("RAW", opc, tuple(words[s : s + op.size])))
                continue
            addr = words[s + 2]
            val = words[s + 4]
            tile, off, layout = _tile_kind_and_layout(addr, num_mem_tile_rows)
            bd_pos = _decode_bd_word(layout, off)
            if bd_pos is not None:
                bd_id, w_idx = bd_pos
                slots = ensure_bd((tile, bd_id), layout)
                if slots is None:
                    return (
                        None,
                        f"in-flight BD overwrite on tile {tile} bd_id {bd_id}",
                    )
                slots[w_idx] = (("val", val), ())
                continue
            q = layout.queues.get(off)
            if q is not None:
                direction, chan = q
                start_bd_id = val & layout.start_bd_mask
                resolved, err = resolve_chain(tile, layout, chan, start_bd_id)
                if resolved is None:
                    return None, err
                chain, loop_target, bd_keys = resolved
                ch_key = (tile[0], tile[1], direction, chan)
                has_token = bool(val & 0x80000000)
                channel_states.setdefault(ch_key, _ChannelState()).queue.append(
                    _QueueEntry(bd_keys=bd_keys, has_token=has_token)
                )
                queue_flags = val & ~layout.start_bd_mask
                events.append(
                    ("PUSH", ch_key, ("write", queue_flags), chain, loop_target)
                )
                push_count += 1
                continue
            events.append(("WRITE", addr, val))

        elif opc == TXN_OPC_BLOCKWRITE:
            col_row = words[s + 1]
            addr = words[s + 2]
            payload = words[s + 4 : s + op.size]
            tile, off, layout = _tile_kind_and_layout(addr, num_mem_tile_rows)
            if off % 4 != 0 or (
                col_row != 0 and col_row != ((tile[0] & 0xFF) | ((tile[1] & 0xFF) << 8))
            ):
                return None, f"unaligned or mismatched blockwrite at {addr:#x}"
            bd_hits = 0
            for k in range(len(payload)):
                w_tile, w_off, w_layout = _tile_kind_and_layout(
                    addr + 4 * k, num_mem_tile_rows
                )
                if w_tile != tile:
                    return None, "blockwrite crosses tile boundary"
                if w_off in w_layout.queues:
                    return None, "blockwrite targets DMA queue register"
                if _decode_bd_word(w_layout, w_off) is not None:
                    bd_hits += 1
            if bd_hits == 0:
                events.append(("BLOCKWRITE", col_row, addr, tuple(payload)))
                continue
            if bd_hits != len(payload):
                return None, "mixed BD/non-BD blockwrite"
            for k, val in enumerate(payload):
                w_tile, w_off, w_layout = _tile_kind_and_layout(
                    addr + 4 * k, num_mem_tile_rows
                )
                bd_pos = _decode_bd_word(w_layout, w_off)
                assert bd_pos is not None
                bd_id, w_idx = bd_pos
                slots = ensure_bd((w_tile, bd_id), w_layout)
                if slots is None:
                    return (
                        None,
                        f"in-flight BD overwrite on tile {w_tile} bd_id {bd_id}",
                    )
                slots[w_idx] = (("val", val), ())

        elif opc == TXN_OPC_DDR_PATCH:
            if words[s + 7] != 0:
                events.append(("RAW", opc, tuple(words[s : s + op.size])))
                continue
            action = words[s + 5]
            regaddr = words[s + 6]
            arg_idx = words[s + 8] | (words[s + 9] << 32)
            arg_plus = words[s + 10] | (words[s + 11] << 32)
            tile, off, layout = _tile_kind_and_layout(regaddr, num_mem_tile_rows)
            if off in layout.queues:
                return None, "DDR_PATCH targets DMA queue register"
            bd_pos = _decode_bd_word(layout, off)
            if bd_pos is not None:
                bd_id, w_idx = bd_pos
                slots = ensure_bd((tile, bd_id), layout)
                if slots is None:
                    return (
                        None,
                        f"in-flight BD overwrite on tile {tile} bd_id {bd_id}",
                    )
                cur = slots[w_idx]
                if use_n1:
                    base: tuple = ("patch", action, arg_idx, arg_plus)
                else:
                    pre_patch = (
                        cur[0][1]
                        if cur is not None and cur[0][0] == "val" and not cur[1]
                        else cur
                    )
                    base = ("patch", action, arg_idx, arg_plus, pre_patch)
                slots[w_idx] = (base, ())
                continue
            events.append(("DDR_PATCH", action, regaddr, arg_idx, arg_plus))

        elif opc == TXN_OPC_MASKWRITE:
            if words[s + 3] != 0:
                events.append(("RAW", opc, tuple(words[s : s + op.size])))
                continue
            addr = words[s + 2]
            val = words[s + 4]
            mask = words[s + 5]
            tile, off, layout = _tile_kind_and_layout(addr, num_mem_tile_rows)
            if off in layout.queues:
                return None, "maskwrite targets DMA queue register"
            bd_pos = _decode_bd_word(layout, off)
            if bd_pos is not None:
                bd_id, w_idx = bd_pos
                slots = ensure_bd((tile, bd_id), layout)
                if slots is None:
                    return (
                        None,
                        f"in-flight BD overwrite on tile {tile} bd_id {bd_id}",
                    )
                cur = slots[w_idx]
                if cur is None or cur[0][0] != "val":
                    return (
                        None,
                        f"maskwrite on unwritten/patched BD word tile {tile} bd_id {bd_id}",
                    )
                if not cur[1]:
                    new_val = (cur[0][1] & ~mask) | (val & mask)
                    slots[w_idx] = (("val", new_val), ())
                else:
                    slots[w_idx] = (
                        cur[0],
                        cur[1] + (("maskwrite", val & mask, mask),),
                    )
                continue
            events.append(("MASKWRITE", addr, val, mask))

        elif opc in (TXN_OPC_MASKPOLL, TXN_OPC_MASKPOLL_BUSY):
            if words[s + 3] == 0:
                addr = words[s + 2]
                val = words[s + 4]
                mask = words[s + 5]
                tile, off, layout = _tile_kind_and_layout(addr, num_mem_tile_rows)
                if off in layout.queues or _decode_bd_word(layout, off) is not None:
                    return None, "maskpoll targets BD or DMA queue register"
                st = layout.status.get(off)
                if st is not None:
                    ch_key = (tile[0], tile[1], st[0], st[1])
                    if ch_key in channel_states:
                        _retire_on_status_poll(channel_states[ch_key], val, mask)
            events.append(("RAW", opc, tuple(words[s : s + op.size])))

        elif opc == TXN_OPC_UPDATE_REG:
            w0 = words[s]
            state_idx = (w0 >> 8) & 0xFF
            func = (w0 >> 16) & 0xFF
            func_arg = words[s + 1]
            addr = words[s + 2]
            tile, off, layout = _tile_kind_and_layout(addr, num_mem_tile_rows)
            bd_pos = _decode_bd_word(layout, off)
            if bd_pos is not None:
                bd_id, w_idx = bd_pos
                slots = ensure_bd((tile, bd_id), layout)
                if slots is None:
                    return (
                        None,
                        f"in-flight BD overwrite on tile {tile} bd_id {bd_id}",
                    )
                if w_idx + 1 >= layout.bd_words:
                    return (
                        None,
                        f"update_reg straddles end of BD on tile {tile} bd_id {bd_id}",
                    )
                cur = slots[w_idx]
                next_cur = slots[w_idx + 1]
                if cur is None or next_cur is None:
                    return (
                        None,
                        f"update_reg on unwritten BD word tile {tile} bd_id {bd_id}",
                    )
                slots[w_idx] = (
                    cur[0],
                    cur[1] + (("update_reg_lo", state_idx, func, func_arg),),
                )
                slots[w_idx + 1] = (
                    next_cur[0],
                    next_cur[1] + (("update_reg_hi", state_idx, func, func_arg),),
                )
                continue
            q = layout.queues.get(off)
            if q is not None:
                if func != 1:
                    return None, f"unsupported update_reg func={func} on DMA queue"
                direction, chan = q
                start_bd_id = func_arg & layout.start_bd_mask
                if (start_bd_id & 3) != 0:
                    return (
                        None,
                        f"unaligned update_reg start_bd_id={start_bd_id} on DMA queue",
                    )
                resolved, err = resolve_chain(tile, layout, chan, start_bd_id)
                if resolved is None:
                    return None, err
                chain, loop_target, bd_keys = resolved
                ch_key = (tile[0], tile[1], direction, chan)
                has_token = bool(func_arg & 0x80000000)
                channel_states.setdefault(ch_key, _ChannelState()).queue.append(
                    _QueueEntry(bd_keys=bd_keys, has_token=has_token)
                )
                flags = func_arg & ~layout.start_bd_mask
                events.append(
                    (
                        "PUSH",
                        ch_key,
                        ("update_reg", state_idx, func, flags),
                        chain,
                        loop_target,
                    )
                )
                push_count += 1
                continue
            events.append(("UPDATE_REG", state_idx, func, func_arg, addr))

        elif opc == TXN_OPC_TCT:
            w2 = words[s + 2]
            w3 = words[s + 3]
            dir_ = w2 & 0xFF
            row = (w2 >> 8) & 0xFF
            col = (w2 >> 16) & 0xFF
            nrow = (w3 >> 8) & 0xFF
            ncol = (w3 >> 16) & 0xFF
            chan = (w3 >> 24) & 0xFF
            if ncol == 1 and nrow == 1:
                ch_key = (col, row, dir_, chan)
                if ch_key in channel_states:
                    _retire_on_tct(channel_states[ch_key])
            events.append(("TCT", w2, w3))

        else:
            events.append(("RAW", opc, tuple(words[s : s + op.size])))

    dirty_snapshots = sorted(
        ((tile, tuple(bds[(tile, bd_id)])) for tile, bd_id in dirty_bds),
        key=lambda item: (item[0], repr(item[1])),
    )
    return (
        _N3Trace(
            device=device,
            events=events,
            dirty_snapshots=dirty_snapshots,
            push_count=push_count,
        ),
        "",
    )


def compare_n3(
    words_a: list[int], words_b: list[int], *, use_n1: bool = True
) -> tuple[bool, int, str]:
    """Compare two TXN streams under N3 (bd_id and safe write-order normalization).

    Return (equivalent, normalized_item_count, failure_reason).
    """
    trace_a, err_a = _replay_n3_trace(words_a, use_n1=use_n1)
    if trace_a is None:
        return False, 0, f"N3: original {err_a}"
    trace_b, err_b = _replay_n3_trace(words_b, use_n1=use_n1)
    if trace_b is None:
        return False, 0, f"N3: migrated {err_b}"

    if trace_a.device != trace_b.device:
        return False, 0, "N3: TXN device headers differ"

    for idx, (ev_a, ev_b) in enumerate(zip(trace_a.events, trace_b.events)):
        if ev_a != ev_b:
            return (
                False,
                0,
                f"N3: event {idx} differs ({ev_a[0]} vs {ev_b[0]})",
            )
    if len(trace_a.events) != len(trace_b.events):
        return (
            False,
            0,
            f"N3: event count differs ({len(trace_a.events)} vs {len(trace_b.events)})",
        )
    if trace_a.dirty_snapshots != trace_b.dirty_snapshots:
        return False, 0, "N3: unpushed BD state differs"

    count = (
        trace_a.push_count
        if trace_a.push_count > 0
        else max(1, len(trace_a.dirty_snapshots))
    )
    return True, count, ""


# ---------------------------------------------------------------------------
# Tool invocation helpers
# ---------------------------------------------------------------------------


def _run(cmd: list[str], stdin: Optional[str] = None) -> tuple[str, str, int]:
    """Run a subprocess, return (stdout, stderr, returncode)."""
    result = subprocess.run(
        cmd,
        input=stdin,
        capture_output=True,
        text=True,
    )
    return result.stdout, result.stderr, result.returncode


def _strip_comments(text: str) -> str:
    """Remove // line comments so pattern searches don't match inside comments."""
    return re.sub(r"//[^\n]*", "", text)


def _has_objectfifo(mlir_text: str) -> bool:
    return bool(re.search(r"\baie\.objectfifo\b", _strip_comments(mlir_text)))


_RUN_SED_NPUDEVICE = re.compile(
    r"//\s*RUN:.*sed\s+['\"]?s(?:[^'\"]+)?NPUDEVICE\s*/\s*([A-Za-z0-9_]+)\s*/['\"]?"
)


def _substitute_npudevice(mlir_text: str, source: list[str] | None = None) -> str:
    """Replace NPUDEVICE placeholder.

    Preference order:
    1. Device name found in a RUN-line sed command  (e.g. ``sed 's/NPUDEVICE/npu1_1col/'``).
    2. Heuristic from maximum tile column number.

    If *source* is provided it is updated with a one-element list describing
    which source was used (for diagnostics).
    """
    code = _strip_comments(mlir_text)
    if "NPUDEVICE" not in code:
        return mlir_text
    # Try to extract from a RUN-line sed substitution.
    m = _RUN_SED_NPUDEVICE.search(mlir_text)
    if m:
        device = m.group(1)
        if source is not None:
            source.append(f"RUN-sed:{device}")
    else:
        cols = [int(mc.group(1)) for mc in re.finditer(r"aie\.tile\((\d+),", code)]
        max_col = max(cols) if cols else 0
        if max_col >= 4:
            device = "npu2"
        elif max_col >= 1:
            device = "npu1"
        else:
            device = "npu1_1col"
        if source is not None:
            source.append(f"col-heuristic:{device}")
    return mlir_text.replace("NPUDEVICE", device)


def _has_runtime_sequence(mlir_text: str) -> bool:
    return bool(re.search(r"\bruntime_sequence\b", _strip_comments(mlir_text)))


def _extract_device_name(lowered_mlir: str) -> str:
    """Return the sym_name of the first aie.device in the lowered text.

    DeviceOp defaults its sym_name to 'main', so an anonymous device already
    has sym_name = 'main' in the printed form.
    """
    m = re.search(r"aie\.device\([^)]+\)\s*@(\w+)", lowered_mlir)
    if m:
        return m.group(1)
    return "main"


def _extract_sequence_name(lowered_mlir: str) -> str:
    """Return the name of the first runtime_sequence in the lowered text."""
    m = re.search(r"aie\.runtime_sequence\s+@(\w+)", lowered_mlir)
    if m:
        return m.group(1)
    # Anonymous sequence name falls back to empty (aie-translate picks the first).
    return ""


def _first_error(stderr: str) -> str:
    """Extract first error message from tool stderr, stripping location prefix."""
    for line in stderr.splitlines():
        if "error:" in line.lower():
            # Strip leading location "file:line:col:" or "<stdin>:line:col:"
            stripped = re.sub(r"^[^:]+:\d+:\d+:\s*", "", line).strip()
            return stripped
    return stderr.strip()[:200]


def _lower(mlir_text: str, aie_opt: str) -> tuple[Optional[str], str]:
    """Lower a chunk through the NPU DMA pipeline.

    Tries the standard pipeline first; if it fails with a buffer-address error,
    retries with aie-assign-buffer-addresses prepended (full_flow mode).

    Returns (lowered_text, stderr).  lowered_text is None on failure.
    """
    mlir_text = _substitute_npudevice(mlir_text)
    has_of = _has_objectfifo(mlir_text)

    def _run_pipeline(full_flow: bool) -> tuple[Optional[str], str]:
        pipeline = _build_pipeline(has_objectfifo=has_of, full_flow=full_flow)
        with tempfile.NamedTemporaryFile(
            suffix=".mlir", mode="w", encoding="utf-8", delete=False
        ) as f:
            f.write(mlir_text)
            tmp = f.name
        try:
            stdout, stderr, rc = _run([aie_opt, f"--pass-pipeline={pipeline}", tmp])
        finally:
            os.unlink(tmp)
        if rc != 0:
            return None, stderr
        return stdout, stderr

    result, err = _run_pipeline(full_flow=False)
    if result is None and "buffer must have address assigned" in err:
        # Design uses aie.buffer (probably has AIE cores); retry with the
        # buffer-address assignment pass prepended.
        result, err = _run_pipeline(full_flow=True)
    return result, err


def _translate(
    lowered: str, aie_translate: str, device_name: str, seq_name: str
) -> tuple[Optional[list[int]], str]:
    """Translate lowered MLIR to a TXN binary word list.

    Returns (words, stderr).  words is None on failure.
    """
    cmd = [
        aie_translate,
        "--aie-npu-to-binary",
        "--aie-output-binary=false",
        "-",
    ]
    if device_name:
        cmd += [f"--aie-device-name={device_name}"]
    if seq_name:
        cmd += [f"--aie-sequence-name={seq_name}"]
    stdout, stderr, rc = _run(cmd, stdin=lowered)
    if rc != 0:
        return None, stderr
    try:
        words = [int(h, 16) for h in stdout.split() if h.strip()]
    except ValueError as exc:
        return None, str(exc)
    return words, stderr


# ---------------------------------------------------------------------------
# Chunk comparison
# ---------------------------------------------------------------------------


@dataclass
class ChunkResult:
    status: str  # EQUIVALENT / EQUIVALENT_AFTER_NORMALIZATION / MISMATCH / BOTH_FAIL_SAME / FAIL_MISMATCH / SKIPPED
    normalizations: list[str] = field(default_factory=list)
    diff_excerpt: list[str] = field(default_factory=list)
    reason: str = ""
    elapsed_s: float = 0.0

    def status_line(self) -> str:
        if self.normalizations:
            return f"EQUIVALENT_AFTER_NORMALIZATION({self.normalizations})"
        if self.diff_excerpt:
            excerpt = "\n".join(self.diff_excerpt[:10])
            if self.reason:
                return f"{self.status}({self.reason})\n{excerpt}"
            return f"{self.status}\n{excerpt}"
        if self.reason:
            return f"{self.status}({self.reason})"
        return self.status


def _hex_lines(words: list[int]) -> list[str]:
    return [f"{w:08X}" for w in words]


def _compare_chunk_binary(
    words_a: list[int],
    words_b: list[int],
    *,
    use_n1: bool = True,
    use_n2: bool = True,
    use_n3: bool = True,
) -> ChunkResult:
    """Compare two TXN binary word lists with N1/N2/N3 normalizations."""
    if len(words_a) < 4 or len(words_b) < 4:
        return ChunkResult(
            status="MISMATCH",
            reason="TXN stream shorter than 4-word header",
        )
    if _decode_header_device(words_a) != _decode_header_device(words_b):
        return ChunkResult(
            status="MISMATCH",
            reason="TXN device headers differ",
        )

    wa = list(words_a)
    wb = list(words_b)
    n1_count = apply_n1(wa, wb) if use_n1 else 0
    n2_count = apply_n2(wa, wb) if use_n2 else 0

    norms: list[str] = []
    if n1_count:
        norms.append(f"N1-offset-word({n1_count})")
    if n2_count:
        norms.append(f"N2-token-bit({n2_count})")

    # Skip the 4-word header whose op_count / total_size fields are invariant
    # across N1/N2 body normalization.
    if wa[4:] == wb[4:]:
        return ChunkResult(status="EQUIVALENT", normalizations=norms)

    n3_reason = ""
    if use_n3:
        n3_ok, n3_count, n3_reason = compare_n3(wa, wb, use_n1=use_n1)
        if n3_ok:
            norms.append(f"N3-bd-id-order({n3_count})")
            return ChunkResult(status="EQUIVALENT", normalizations=norms)

    diff = list(
        difflib.unified_diff(
            _hex_lines(wa[4:]),
            _hex_lines(wb[4:]),
            fromfile="original",
            tofile="migrated",
            lineterm="",
            n=3,
        )
    )
    return ChunkResult(status="MISMATCH", diff_excerpt=diff[:30], reason=n3_reason)


def compare_chunk_pair(
    orig_text: str,
    mig_text: str,
    aie_opt: str,
    aie_translate: str,
    *,
    use_n1: bool = True,
    use_n2: bool = True,
    use_n3: bool = True,
) -> ChunkResult:
    """Compare one chunk from original and migrated files."""
    t0 = time.monotonic()

    if not _has_runtime_sequence(orig_text) and not _has_runtime_sequence(mig_text):
        return ChunkResult(
            status="SKIPPED", reason="no-runtime-seq", elapsed_s=time.monotonic() - t0
        )

    if orig_text.strip() == mig_text.strip():
        return ChunkResult(
            status="EQUIVALENT", reason="trivially", elapsed_s=time.monotonic() - t0
        )

    orig_low, orig_err = _lower(orig_text, aie_opt)
    mig_low, mig_err = _lower(mig_text, aie_opt)

    if orig_low is None and mig_low is None:
        e_orig = _first_error(orig_err)
        e_mig = _first_error(mig_err)
        status = "BOTH_FAIL_SAME" if e_orig == e_mig else "FAIL_MISMATCH"
        return ChunkResult(
            status=status,
            reason=f"orig={e_orig!r} mig={e_mig!r}",
            elapsed_s=time.monotonic() - t0,
        )
    if orig_low is None or mig_low is None:
        failing = orig_err if orig_low is None else mig_err
        return ChunkResult(
            status="FAIL_MISMATCH",
            reason=f"one-side-fails: {_first_error(failing)!r}",
            elapsed_s=time.monotonic() - t0,
        )

    dev_name = _extract_device_name(orig_low)
    seq_name = _extract_sequence_name(orig_low)

    orig_words, orig_terr = _translate(orig_low, aie_translate, dev_name, seq_name)
    mig_words, mig_terr = _translate(mig_low, aie_translate, dev_name, seq_name)

    if orig_words is None and mig_words is None:
        e_orig = _first_error(orig_terr)
        e_mig = _first_error(mig_terr)
        status = "BOTH_FAIL_SAME" if e_orig == e_mig else "FAIL_MISMATCH"
        return ChunkResult(
            status=status,
            reason=f"translate-both-fail orig={e_orig!r} mig={e_mig!r}",
            elapsed_s=time.monotonic() - t0,
        )
    if orig_words is None or mig_words is None:
        # Fall back to textual comparison of the lowered MLIR.
        return _compare_textual_fallback(orig_low, mig_low, t0)

    result = _compare_chunk_binary(
        orig_words, mig_words, use_n1=use_n1, use_n2=use_n2, use_n3=use_n3
    )
    result.elapsed_s = time.monotonic() - t0
    return result


def _strip_loc_annotations(text: str) -> str:
    """Remove loc(...) suffixes from MLIR op lines (handles nested parens)."""
    result: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        # Look for ' loc(' pattern.
        idx = text.find(" loc(", i)
        if idx == -1:
            result.append(text[i:])
            break
        result.append(text[i:idx])
        # Skip over the balanced paren group starting at idx+4 (the '(').
        p = idx + 4  # position of '('
        depth = 1
        p += 1
        while p < n and depth > 0:
            c = text[p]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            p += 1
        i = p  # resume after the closing ')'
    return "".join(result)


def _normalize_mlir_text(lowered: str) -> str:
    """Strip SSA value names and locations from lowered MLIR for textual comparison."""
    # Replace SSA value names like %0, %c0_i32, %arg0 with positional tokens
    # by removing them (they carry no semantic weight after lowering).
    text = re.sub(r"%\w+ = ", "", lowered)
    # Strip loc(...) annotations (balanced-paren scan for nested parens).
    text = _strip_loc_annotations(text)
    # Collapse repeated whitespace within lines
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text


def _compare_textual_fallback(orig_low: str, mig_low: str, t0: float) -> ChunkResult:
    """Textual comparison of lowered NPU ops when binary translation is unavailable."""
    a = _normalize_mlir_text(orig_low)
    b = _normalize_mlir_text(mig_low)
    if a == b:
        return ChunkResult(
            status="EQUIVALENT",
            reason="textual-fallback",
            elapsed_s=time.monotonic() - t0,
        )
    diff = list(
        difflib.unified_diff(
            a.splitlines(),
            b.splitlines(),
            fromfile="original-lowered",
            tofile="migrated-lowered",
            lineterm="",
            n=2,
        )
    )
    return ChunkResult(
        status="MISMATCH",
        diff_excerpt=diff[:30],
        reason="textual-fallback",
        elapsed_s=time.monotonic() - t0,
    )


# ---------------------------------------------------------------------------
# File-level comparison
# ---------------------------------------------------------------------------

# MLIR's split-input-file marker: a line that is `// -----` with optional surrounding
# whitespace and at least 3 dashes.  Both tools use this same pattern.
_SEPARATOR_RE = re.compile(r"^\s*//\s*-{3,}\s*$", re.MULTILINE)


def split_chunks(text: str) -> list[str]:
    """Split on // ----- lines; each chunk is non-empty text."""
    return _SEPARATOR_RE.split(text)


def compare_file_pair(
    orig_text: str,
    mig_text: str,
    aie_opt: str,
    aie_translate: str,
    jobs: int = 1,
    *,
    use_n1: bool = True,
    use_n2: bool = True,
    use_n3: bool = True,
) -> list[ChunkResult]:
    orig_chunks = split_chunks(orig_text)
    mig_chunks = split_chunks(mig_text)

    if len(orig_chunks) != len(mig_chunks):
        return [
            ChunkResult(
                status="MISMATCH",
                reason=f"chunk-count orig={len(orig_chunks)} mig={len(mig_chunks)}",
            )
        ]

    pairs = list(zip(orig_chunks, mig_chunks))
    if jobs <= 1 or len(pairs) <= 1:
        return [
            compare_chunk_pair(
                o,
                m,
                aie_opt,
                aie_translate,
                use_n1=use_n1,
                use_n2=use_n2,
                use_n3=use_n3,
            )
            for o, m in pairs
        ]

    # Parallel chunk comparisons: subprocess-bound, so threads work fine.
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(
                compare_chunk_pair,
                o,
                m,
                aie_opt,
                aie_translate,
                use_n1=use_n1,
                use_n2=use_n2,
                use_n3=use_n3,
            )
            for o, m in pairs
        ]
        return [f.result() for f in futures]


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def git_show(ref: str, rel_path: str, repo_root: str) -> Optional[str]:
    """Return file content at a git ref, or None on failure."""
    stdout, _, rc = _run(["git", "-C", repo_root, "show", f"{ref}:{rel_path}"])
    return stdout if rc == 0 else None


def _repo_root(path: str) -> Optional[str]:
    stdout, _, rc = _run(
        [
            "git",
            "-C",
            os.path.dirname(os.path.abspath(path)),
            "rev-parse",
            "--show-toplevel",
        ]
    )
    return stdout.strip() if rc == 0 else None


def _rel_path(abs_path: str, root: str) -> str:
    return Path(os.path.relpath(abs_path, root)).as_posix()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _parse_norm_label(label: str) -> tuple[str, int]:
    m = re.match(r"^([^(]+)\((\d+)\)$", label)
    if m:
        return m.group(1), int(m.group(2))
    return label, 1


def _print_report(
    results_by_file: list[tuple[str, list[ChunkResult]]],
    *,
    use_json: bool = False,
) -> int:
    """Print a human-readable or JSON report; return exit code (0=all equiv, 1=any mismatch)."""
    any_bad = False
    norm_totals: dict[str, int] = {}
    norm_levels: dict[str, dict[str, int]] = {}
    output: list[dict] = []

    for filepath, results in results_by_file:
        for i, r in enumerate(results):
            is_ok = r.status in ("EQUIVALENT", "SKIPPED", "BOTH_FAIL_SAME")
            if not is_ok:
                any_bad = True
            for norm in r.normalizations:
                norm_totals[norm] = norm_totals.get(norm, 0) + 1
                level, item_count = _parse_norm_label(norm)
                entry_lvl = norm_levels.setdefault(level, {"chunks": 0, "items": 0})
                entry_lvl["chunks"] += 1
                entry_lvl["items"] += item_count
            if use_json:
                entry = {
                    "file": filepath,
                    "chunk": i,
                    "status": r.status,
                    "normalizations": r.normalizations,
                    "elapsed_s": round(r.elapsed_s, 3),
                }
                if r.diff_excerpt:
                    entry["diff"] = r.diff_excerpt
                if r.reason:
                    entry["reason"] = r.reason
                output.append(entry)
            else:
                chunk_label = f"{filepath}[{i}]" if len(results) > 1 else filepath
                status_str = r.status_line()
                mark = "OK" if is_ok else "!!"
                print(f"[{mark}] {chunk_label}: {status_str}  ({r.elapsed_s:.2f}s)")

    if use_json:
        summary = {
            "norm_totals": norm_totals,
            "norm_levels": norm_levels,
            "pass": not any_bad,
        }
        json.dump({"chunks": output, "summary": summary}, sys.stdout, indent=2)
        print()
    else:
        if norm_levels:
            print("\nNormalization totals:")
            for k, v in sorted(norm_levels.items()):
                print(f"  {k}: {v['chunks']} chunk(s), {v['items']} item(s)")
        print(
            f"\n{'PASS' if not any_bad else 'FAIL'}: "
            f"{sum(len(r) for _, r in results_by_file)} chunk(s) checked"
        )

    return 1 if any_bad else 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

_DEFAULT_AIE_OPT = str(
    Path(__file__).parent.parent.parent / "build" / "bin" / "aie-opt"
)
_DEFAULT_AIE_TRANSLATE = str(
    Path(__file__).parent.parent.parent / "build" / "bin" / "aie-translate"
)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--base-ref",
        metavar="GIT-REF",
        help="git ref for the original text; each FILE is compared against"
        " git show <base-ref>:<file-path>",
    )
    mode.add_argument(
        "--original",
        metavar="FILE",
        help="original MLIR file (use with --migrated for a single pair)",
    )
    p.add_argument(
        "--migrated",
        metavar="FILE",
        help="migrated MLIR file (required with --original)",
    )
    p.add_argument(
        "files",
        nargs="*",
        metavar="FILE",
        help="migrated files to check (with --base-ref)",
    )
    p.add_argument(
        "--aie-opt",
        default=_DEFAULT_AIE_OPT,
        help="path to aie-opt binary (default: build/bin/aie-opt)",
    )
    p.add_argument(
        "--aie-translate",
        default=_DEFAULT_AIE_TRANSLATE,
        help="path to aie-translate binary (default: build/bin/aie-translate)",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="parallel chunk comparisons (default: 1)",
    )
    p.add_argument(
        "--no-n1",
        action="store_false",
        dest="use_n1",
        default=True,
        help="disable N1 offset-word normalization",
    )
    p.add_argument(
        "--no-n2",
        action="store_false",
        dest="use_n2",
        default=True,
        help="disable N2 token-bit normalization",
    )
    p.add_argument(
        "--no-n3",
        action="store_false",
        dest="use_n3",
        default=True,
        help="disable N3 bd_id and BD write-order normalization",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="emit JSON output",
    )
    return p


def main() -> int:
    p = _build_arg_parser()
    args = p.parse_args()

    aie_opt = args.aie_opt
    aie_translate = args.aie_translate

    results_by_file: list[tuple[str, list[ChunkResult]]] = []

    jobs = args.jobs
    norm_opts = {
        "use_n1": args.use_n1,
        "use_n2": args.use_n2,
        "use_n3": args.use_n3,
    }

    if args.original:
        if not args.migrated:
            p.error("--migrated is required with --original")
        orig_text = Path(args.original).read_text(encoding="utf-8")
        mig_text = Path(args.migrated).read_text(encoding="utf-8")
        results = compare_file_pair(
            orig_text, mig_text, aie_opt, aie_translate, jobs=jobs, **norm_opts
        )
        label = f"{args.original} → {args.migrated}"
        results_by_file.append((label, results))
    elif args.base_ref:
        if not args.files:
            p.error("at least one FILE is required with --base-ref")

        def _process_one(mig_path: str):
            abs_mig = os.path.abspath(mig_path)
            root = _repo_root(mig_path)
            if root is None:
                print(
                    f"WARNING: {mig_path} is not in a git repo; skipping",
                    file=sys.stderr,
                )
                return mig_path, [
                    ChunkResult(status="SKIPPED", reason="not-in-git-repo")
                ]
            rel = _rel_path(abs_mig, root)
            orig_text = git_show(args.base_ref, rel, root)
            if orig_text is None:
                return mig_path, [
                    ChunkResult(status="SKIPPED", reason=f"not-in-ref {args.base_ref}")
                ]
            mig_text = Path(mig_path).read_text(encoding="utf-8")
            results = compare_file_pair(
                orig_text, mig_text, aie_opt, aie_translate, jobs=1, **norm_opts
            )
            return mig_path, results

        if jobs <= 1:
            for mig_path in args.files:
                label, results = _process_one(mig_path)
                results_by_file.append((label, results))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(_process_one, f) for f in args.files]
                for fut in futures:
                    label, results = fut.result()
                    results_by_file.append((label, results))
    else:
        p.error("one of --base-ref or --original/--migrated is required")

    return _print_report(results_by_file, use_json=args.json)


if __name__ == "__main__":
    sys.exit(main())
