# test_verify_npu_memcpy_migration.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %pytest --noconftest %s
"""Pure-Python unit tests for verify_npu_memcpy_migration TXN parsing and N1/N2/N3."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "python"
    / "utils"
    / "verify_npu_memcpy_migration.py"
)


def _load_oracle() -> Any:
    spec = importlib.util.spec_from_file_location(
        "verify_npu_memcpy_migration", _MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ORC = _load_oracle()

_COL_SHIFT = 25
_ROW_SHIFT = 20

_SHIM_BD_BASE = 0x1D000
_SHIM_S2MM_Q0 = 0x1D204
_SHIM_MM2S_Q0 = 0x1D214
_SHIM_MM2S_STATUS0 = 0x1D228

_MEM_BD_BASE = 0xA0000
_MEM_S2MM_Q0 = 0xA0604
_MEM_S2MM_Q1 = 0xA060C

_CORE_BD_BASE = 0x1D000
_CORE_MM2S_Q0 = 0x1DE14

_TOKEN_BIT = 1 << 31


def _tile(col: int, row: int) -> int:
    return (col << _COL_SHIFT) | (row << _ROW_SHIFT)


def _write32(addr: int, val: int) -> list[int]:
    return [ORC.TXN_OPC_WRITE, 0, addr, 0, val, 24]


def _blockwrite(addr: int, data: list[int], col: int = 0, row: int = 0) -> list[int]:
    return [
        ORC.TXN_OPC_BLOCKWRITE,
        (col & 0xFF) | ((row & 0xFF) << 8),
        addr,
        4 * (4 + len(data)),
        *data,
    ]


def _maskwrite(addr: int, val: int, mask: int) -> list[int]:
    return [ORC.TXN_OPC_MASKWRITE, 0, addr, 0, val, mask, 28]


def _maskpoll(addr: int, val: int, mask: int) -> list[int]:
    return [ORC.TXN_OPC_MASKPOLL, 0, addr, 0, val, mask, 28]


def _ddr_patch(regaddr: int, arg_idx: int, arg_plus: int, action: int = 0) -> list[int]:
    return [
        ORC.TXN_OPC_DDR_PATCH,
        48,
        0,
        0,
        0,
        action,
        regaddr,
        0,
        arg_idx & 0xFFFFFFFF,
        arg_idx >> 32,
        arg_plus & 0xFFFFFFFF,
        arg_plus >> 32,
    ]


def _tct(
    col: int, row: int, direction: int, chan: int, ncol: int = 1, nrow: int = 1
) -> list[int]:
    return [
        ORC.TXN_OPC_TCT,
        16,
        (direction & 0xFF) | ((row & 0xFF) << 8) | ((col & 0xFF) << 16),
        ((nrow & 0xFF) << 8) | ((ncol & 0xFF) << 16) | ((chan & 0xFF) << 24),
    ]


def _update_reg(state_idx: int, func: int, func_arg: int, addr: int) -> list[int]:
    w0 = ORC.TXN_OPC_UPDATE_REG | ((state_idx & 0xFF) << 8) | ((func & 0xFF) << 16)
    return [w0, func_arg, addr]


def _shim_bd_words(
    length: int,
    *,
    offset: int = 0,
    pkt_id: int | None = None,
    next_bd: int | None = None,
    valid: bool = True,
) -> list[int]:
    w = [length, offset, 0, 0, 0, 2 << 24, 0, 0]
    if pkt_id is not None:
        w[2] |= (1 << 30) | ((pkt_id & 0x1F) << 19)
    w[7] = (1 << 25) if valid else 0
    if next_bd is not None:
        w[7] |= (1 << 26) | ((next_bd & 0xF) << 27)
    return w


def _mem_bd_words(
    length: int, *, offset: int = 0, next_bd: int | None = None
) -> list[int]:
    w = [length & 0x1FFFF, offset & 0x7FFFF, 0, 0, 0, 0, 0, 1 << 31]
    if next_bd is not None:
        w[1] |= (1 << 19) | ((next_bd & 0x3F) << 20)
    return w


def _core_bd_words(
    length: int, *, offset: int = 0, next_bd: int | None = None
) -> list[int]:
    w = [
        (length & 0x3FFF) | ((offset & 0x3FFF) << 14),
        0,
        0,
        0,
        0,
        1 << 25,
    ]
    if next_bd is not None:
        w[5] |= (1 << 26) | ((next_bd & 0xF) << 27)
    return w


def _txn(
    *ops: list[int],
    dev_gen: int = 4,
    num_rows: int = 6,
    num_cols: int = 4,
    num_mem_tile_rows: int = 1,
) -> list[int]:
    body = [word for op in ops for word in op]
    total_bytes = 4 * (4 + len(body))
    w0 = (num_rows << 24) | (dev_gen << 16) | (1 << 8)
    w1 = (num_mem_tile_rows << 8) | num_cols
    return [w0, w1, len(ops), total_bytes, *body]


def _shim_transfer(
    bd_id: int,
    length: int,
    arg_idx: int,
    arg_plus: int,
    queue_off: int,
    *,
    col: int = 0,
    pre_offset: int = 0,
    token: bool = False,
    repeat: int = 0,
    next_bd: int | None = None,
) -> list[list[int]]:
    base = _tile(col, 0) | (_SHIM_BD_BASE + bd_id * 0x20)
    q_addr = _tile(col, 0) | queue_off
    q_val = (bd_id & 0xF) | ((repeat & 0xFF) << 16) | (_TOKEN_BIT if token else 0)
    return [
        _blockwrite(base, _shim_bd_words(length, offset=pre_offset, next_bd=next_bd)),
        _ddr_patch(base + 4, arg_idx, arg_plus),
        _write32(q_addr, q_val),
    ]


# ---------------------------------------------------------------------------
# TXN parser tests
# ---------------------------------------------------------------------------


def test_parse_txn_body_covers_all_known_opcodes():
    stream = _txn(
        _write32(0x1D214, 1),
        _blockwrite(_SHIM_BD_BASE, _shim_bd_words(64)),
        _maskwrite(0x1D200, 0x100, 0x1F00),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, 1 << 22),
        [ORC.TXN_OPC_MASKPOLL_BUSY, 0, _SHIM_MM2S_STATUS0, 0, 0, 1 << 22, 28],
        [ORC.TXN_OPC_NOOP],
        [ORC.TXN_OPC_PREEMPT | (2 << 8)],
        [ORC.TXN_OPC_LOADPDI | (3 << 16), 0x100, 0x1000, 0],
        [ORC.TXN_OPC_LOAD_PM_START | (1 << 8), 7],
        [ORC.TXN_OPC_CREATE_SCRATCHPAD | (1 << 8), 0x400, 0, 0],
        [ORC.TXN_OPC_UPDATE_STATE_TABLE | (1 << 8), 4],
        _update_reg(2, 1, 0x10, _SHIM_BD_BASE + 4),
        [ORC.TXN_OPC_UPDATE_SCRATCH],
        _tct(0, 0, 0, 0),
        _ddr_patch(_SHIM_BD_BASE + 4, 0, 0x400),
    )
    ops, valid = ORC._parse_txn_body_checked(stream)
    assert valid
    assert [op.opc for op in ops] == [
        ORC.TXN_OPC_WRITE,
        ORC.TXN_OPC_BLOCKWRITE,
        ORC.TXN_OPC_MASKWRITE,
        ORC.TXN_OPC_MASKPOLL,
        ORC.TXN_OPC_MASKPOLL_BUSY,
        ORC.TXN_OPC_NOOP,
        ORC.TXN_OPC_PREEMPT,
        ORC.TXN_OPC_LOADPDI,
        ORC.TXN_OPC_LOAD_PM_START,
        ORC.TXN_OPC_CREATE_SCRATCHPAD,
        ORC.TXN_OPC_UPDATE_STATE_TABLE,
        ORC.TXN_OPC_UPDATE_REG,
        ORC.TXN_OPC_UPDATE_SCRATCH,
        ORC.TXN_OPC_TCT,
        ORC.TXN_OPC_DDR_PATCH,
    ]
    assert ops[-1].start + ops[-1].size == len(stream)


def test_parse_txn_body_rejects_unknown_or_truncated_op():
    unknown = _txn([0x42, 0, 0, 0])
    _, valid = ORC._parse_txn_body_checked(unknown)
    assert not valid

    truncated = _txn(_write32(0x1D214, 1))[:-2]
    _, valid_trunc = ORC._parse_txn_body_checked(truncated)
    assert not valid_trunc

    # TCT requires at least 16 bytes (4 words).
    short_tct = _txn([ORC.TXN_OPC_TCT, 12, 0])
    _, valid_tct = ORC._parse_txn_body_checked(short_tct)
    assert not valid_tct

    # DDR_PATCH requires at least 48 bytes (12 words).
    short_patch = _txn([ORC.TXN_OPC_DDR_PATCH, 44, *([0] * 9)])
    _, valid_patch = ORC._parse_txn_body_checked(short_patch)
    assert not valid_patch


# ---------------------------------------------------------------------------
# Exact / N1 / N2 tests
# ---------------------------------------------------------------------------


def test_exact_match_has_no_normalizations():
    s = _txn(*_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0))
    res = ORC._compare_chunk_binary(s, list(s))
    assert res.status == "EQUIVALENT"
    assert res.normalizations == []


def test_n1_offset_word_and_disable_flag():
    a = _txn(*_shim_transfer(0, 64, 0, 0x100, _SHIM_MM2S_Q0, pre_offset=0))
    b = _txn(*_shim_transfer(0, 64, 0, 0x100, _SHIM_MM2S_Q0, pre_offset=0x100))

    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "EQUIVALENT"
    assert res.normalizations == ["N1-offset-word(1)"]

    res_no_n1 = ORC._compare_chunk_binary(a, b, use_n1=False)
    assert res_no_n1.status == "MISMATCH"


def test_n1_only_zeroes_preceding_blockwrite_on_reused_bd():
    bd0 = _SHIM_BD_BASE
    s = _txn(
        _blockwrite(bd0, _shim_bd_words(64, offset=0x100)),
        _ddr_patch(bd0 + 4, 0, 0x100),
        _write32(_SHIM_MM2S_Q0, 0 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
        _blockwrite(bd0, _shim_bd_words(64, offset=0x200)),
        _write32(_SHIM_MM2S_Q0, 0),
    )
    copy_s = list(s)
    changed = ORC.apply_n1(s, copy_s)
    # Only the first blockwrite's offset word on each copy is zeroed.
    assert changed == 2
    ops = ORC.parse_txn_body(s)
    second_bw = ops[4]
    assert s[second_bw.start + 4 + 1] == 0x200


def test_n2_token_bit_respects_tct_presence_and_direction():
    a = _txn(*_shim_transfer(0, 64, 0, 0, _SHIM_S2MM_Q0, token=True))
    b = _txn(*_shim_transfer(0, 64, 0, 0, _SHIM_S2MM_Q0, token=False))
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "EQUIVALENT"
    assert res.normalizations == ["N2-token-bit(1)"]

    res_no_n2 = ORC._compare_chunk_binary(a, b, use_n2=False)
    assert res_no_n2.status == "MISMATCH"

    # With a TCT on S2MM ch0, N2 must NOT mask the token bit.
    a_sync = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_S2MM_Q0, token=True),
        _tct(0, 0, 0, 0),
    )
    b_sync = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_S2MM_Q0, token=False),
        _tct(0, 0, 0, 0),
    )
    assert ORC._compare_chunk_binary(a_sync, b_sync).status == "MISMATCH"

    # A TCT on MM2S ch0 keeps MM2S ch0 token unmasked too.
    a_mm2s = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    b_mm2s = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=False),
        _tct(0, 0, 1, 0),
    )
    assert ORC._compare_chunk_binary(a_mm2s, b_mm2s).status == "MISMATCH"


# ---------------------------------------------------------------------------
# N3 positive cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_gen", [3, 4])
def test_n3_different_bd_id_with_n1_and_n2(dev_gen: int):
    a = _txn(
        *_shim_transfer(0, 64, 0, 0x80, _SHIM_S2MM_Q0, pre_offset=0, token=True),
        dev_gen=dev_gen,
    )
    b = _txn(
        *_shim_transfer(5, 64, 0, 0x80, _SHIM_S2MM_Q0, pre_offset=0x80, token=False),
        dev_gen=dev_gen,
    )
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "EQUIVALENT"
    assert res.normalizations == [
        "N1-offset-word(1)",
        "N2-token-bit(1)",
        "N3-bd-id-order(1)",
    ]

    assert ORC._compare_chunk_binary(a, b, use_n3=False).status == "MISMATCH"
    assert ORC._compare_chunk_binary(a, b, use_n1=False).status == "MISMATCH"
    assert ORC._compare_chunk_binary(a, b, use_n2=False).status == "MISMATCH"


def test_n3_batched_bd_writes_vs_interleaved():
    # Original: config BD0 -> push0 -> config BD1 -> push1
    a = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        *_shim_transfer(1, 128, 1, 0x100, _SHIM_S2MM_Q0, token=True),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 0, 0),
    )
    # Migrated: batch BD3 and BD7 configs + patches before both queue pushes
    bd3 = _SHIM_BD_BASE + 3 * 0x20
    bd7 = _SHIM_BD_BASE + 7 * 0x20
    b = _txn(
        _blockwrite(bd3, _shim_bd_words(64)),
        _ddr_patch(bd3 + 4, 0, 0),
        _blockwrite(bd7, _shim_bd_words(128)),
        _ddr_patch(bd7 + 4, 1, 0x100),
        _write32(_SHIM_MM2S_Q0, 3 | _TOKEN_BIT),
        _write32(_SHIM_S2MM_Q0, 7 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 0, 0),
    )
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "EQUIVALENT"
    assert res.normalizations == ["N3-bd-id-order(2)"]


def test_n3_inactive_bd_write_reordered_across_unrelated_tct():
    a = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    bd2 = _SHIM_BD_BASE + 2 * 0x20
    bd4 = _SHIM_BD_BASE + 4 * 0x20
    b = _txn(
        _blockwrite(bd2, _shim_bd_words(64)),
        _ddr_patch(bd2 + 4, 0, 0),
        _blockwrite(bd4, _shim_bd_words(128)),
        _ddr_patch(bd4 + 4, 0, 0x100),
        _write32(_SHIM_MM2S_Q0, 2 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
        _write32(_SHIM_MM2S_Q0, 4 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
    )
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "EQUIVALENT"
    assert res.normalizations == ["N3-bd-id-order(2)"]


def test_n3_bd_chains_and_cycles_renumbered():
    a = _txn(
        _blockwrite(_SHIM_BD_BASE + 0 * 0x20, _shim_bd_words(64, next_bd=1)),
        _ddr_patch(_SHIM_BD_BASE + 0 * 0x20 + 4, 0, 0),
        _blockwrite(_SHIM_BD_BASE + 1 * 0x20, _shim_bd_words(128)),
        _ddr_patch(_SHIM_BD_BASE + 1 * 0x20 + 4, 0, 0x100),
        _write32(_SHIM_MM2S_Q0, 0 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
    )
    b = _txn(
        _blockwrite(_SHIM_BD_BASE + 4 * 0x20, _shim_bd_words(64, next_bd=9)),
        _ddr_patch(_SHIM_BD_BASE + 4 * 0x20 + 4, 0, 0),
        _blockwrite(_SHIM_BD_BASE + 9 * 0x20, _shim_bd_words(128)),
        _ddr_patch(_SHIM_BD_BASE + 9 * 0x20 + 4, 0, 0x100),
        _write32(_SHIM_MM2S_Q0, 4 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
    )
    assert ORC._compare_chunk_binary(a, b).status == "EQUIVALENT"

    # Cyclic chain BD0 -> BD1 -> BD0 vs BD2 -> BD5 -> BD2
    a_cyc = _txn(
        _blockwrite(_SHIM_BD_BASE + 0 * 0x20, _shim_bd_words(64, next_bd=1)),
        _blockwrite(_SHIM_BD_BASE + 1 * 0x20, _shim_bd_words(64, next_bd=0)),
        _write32(_SHIM_MM2S_Q0, 0),
    )
    b_cyc = _txn(
        _blockwrite(_SHIM_BD_BASE + 2 * 0x20, _shim_bd_words(64, next_bd=5)),
        _blockwrite(_SHIM_BD_BASE + 5 * 0x20, _shim_bd_words(64, next_bd=2)),
        _write32(_SHIM_MM2S_Q0, 2),
    )
    assert ORC._compare_chunk_binary(a_cyc, b_cyc).status == "EQUIVALENT"


def test_n3_memtile_and_coretile_bds():
    mem_tile = _tile(0, 1)
    core_tile = _tile(0, 2)
    a = _txn(
        _blockwrite(mem_tile | (_MEM_BD_BASE + 0 * 0x20), _mem_bd_words(64, next_bd=1)),
        _blockwrite(mem_tile | (_MEM_BD_BASE + 1 * 0x20), _mem_bd_words(128)),
        _write32(mem_tile | _MEM_S2MM_Q0, 0),
        _blockwrite(mem_tile | (_MEM_BD_BASE + 24 * 0x20), _mem_bd_words(32)),
        _write32(mem_tile | _MEM_S2MM_Q1, 24),
        _blockwrite(
            core_tile | (_CORE_BD_BASE + 0 * 0x20), _core_bd_words(16, next_bd=1)
        ),
        _blockwrite(core_tile | (_CORE_BD_BASE + 1 * 0x20), _core_bd_words(32)),
        _write32(core_tile | _CORE_MM2S_Q0, 0),
    )
    b = _txn(
        _blockwrite(mem_tile | (_MEM_BD_BASE + 3 * 0x20), _mem_bd_words(64, next_bd=4)),
        _blockwrite(mem_tile | (_MEM_BD_BASE + 4 * 0x20), _mem_bd_words(128)),
        _write32(mem_tile | _MEM_S2MM_Q0, 3),
        _blockwrite(mem_tile | (_MEM_BD_BASE + 27 * 0x20), _mem_bd_words(32)),
        _write32(mem_tile | _MEM_S2MM_Q1, 27),
        _blockwrite(
            core_tile | (_CORE_BD_BASE + 5 * 0x20), _core_bd_words(16, next_bd=7)
        ),
        _blockwrite(core_tile | (_CORE_BD_BASE + 7 * 0x20), _core_bd_words(32)),
        _write32(core_tile | _CORE_MM2S_Q0, 5),
    )
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "EQUIVALENT"
    assert res.normalizations == ["N3-bd-id-order(3)"]


def test_n3_safe_bd_reuse_after_tct_or_idle_maskpoll():
    # Reuse BD0 after TCT retires it; compare against distinct BD2/BD3.
    a_tct = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        *_shim_transfer(0, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    b_tct = _txn(
        *_shim_transfer(2, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        *_shim_transfer(3, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    assert ORC._compare_chunk_binary(a_tct, b_tct).status == "EQUIVALENT"

    # Reuse BD0 after DMA_Status idle maskpoll drains the channel.
    idle_mask = (0x7 << 20) | (1 << 19) | 0x3C
    a_poll = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=False),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, idle_mask),
        *_shim_transfer(0, 128, 0, 0x100, _SHIM_MM2S_Q0, token=False),
    )
    b_poll = _txn(
        *_shim_transfer(1, 64, 0, 0, _SHIM_MM2S_Q0, token=False),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, idle_mask),
        *_shim_transfer(2, 128, 0, 0x100, _SHIM_MM2S_Q0, token=False),
    )
    assert ORC._compare_chunk_binary(a_poll, b_poll).status == "EQUIVALENT"


def test_n3_update_reg_scratchpad_on_bd_and_queue():
    bd0 = _SHIM_BD_BASE
    bd4 = _SHIM_BD_BASE + 4 * 0x20
    a = _txn(
        _blockwrite(bd0, _shim_bd_words(64)),
        _ddr_patch(bd0 + 4, 0, 0),
        _update_reg(0, 0, 4, bd0),
        _update_reg(1, 1, 0 | _TOKEN_BIT, _SHIM_MM2S_Q0),
        _tct(0, 0, 1, 0),
    )
    b = _txn(
        _blockwrite(bd4, _shim_bd_words(64)),
        _ddr_patch(bd4 + 4, 0, 0),
        _update_reg(0, 0, 4, bd4),
        _update_reg(1, 1, 4 | _TOKEN_BIT, _SHIM_MM2S_Q0),
        _tct(0, 0, 1, 0),
    )
    assert ORC._compare_chunk_binary(a, b).status == "EQUIVALENT"

    # Queue UPDATE_REG requires (start_bd_id & 3) == 0; bd_id=2 must be rejected.
    bd2 = _SHIM_BD_BASE + 2 * 0x20
    b_unaligned = _txn(
        _blockwrite(bd2, _shim_bd_words(64)),
        _ddr_patch(bd2 + 4, 0, 0),
        _update_reg(0, 0, 4, bd2),
        _update_reg(1, 1, 2 | _TOKEN_BIT, _SHIM_MM2S_Q0),
        _tct(0, 0, 1, 0),
    )
    res_unaligned = ORC._compare_chunk_binary(a, b_unaligned)
    assert res_unaligned.status == "MISMATCH"
    assert "unaligned update_reg" in res_unaligned.reason


def test_n3_maskwrite_after_update_reg_and_high_word_tracking():
    # CoreTile offset_parameter: BLOCKWRITE -> UPDATE_REG -> MASKWRITE on w0 and w1.
    core_tile = _tile(0, 2)
    bd0 = core_tile | (_CORE_BD_BASE + 0 * 0x20)
    bd3 = core_tile | (_CORE_BD_BASE + 3 * 0x20)
    a = _txn(
        _blockwrite(bd0, _core_bd_words(16)),
        _update_reg(0, 0, 4, bd0),
        _maskwrite(bd0, 0x10, 0x3FFF),
        _maskwrite(bd0 + 4, 0x20, 0xFF),
        _write32(core_tile | _CORE_MM2S_Q0, 0),
    )
    b = _txn(
        _blockwrite(bd3, _core_bd_words(16)),
        _update_reg(0, 0, 4, bd3),
        _maskwrite(bd3, 0x10, 0x3FFF),
        _maskwrite(bd3 + 4, 0x20, 0xFF),
        _write32(core_tile | _CORE_MM2S_Q0, 3),
    )
    assert ORC._compare_chunk_binary(a, b).status == "EQUIVALENT"

    # Changing the post-UPDATE_REG MASKWRITE value must fail.
    b_diff_mw = _txn(
        _blockwrite(bd3, _core_bd_words(16)),
        _update_reg(0, 0, 4, bd3),
        _maskwrite(bd3, 0x14, 0x3FFF),
        _maskwrite(bd3 + 4, 0x20, 0xFF),
        _write32(core_tile | _CORE_MM2S_Q0, 3),
    )
    assert ORC._compare_chunk_binary(a, b_diff_mw).status == "MISMATCH"

    # Overwriting w_idx + 1 after UPDATE_REG changes its modeled state.
    b_clobber_hi = _txn(
        _blockwrite(bd3, _core_bd_words(16)),
        _update_reg(0, 0, 4, bd3),
        _write32(bd3 + 4, 0),
        _maskwrite(bd3, 0x10, 0x3FFF),
        _maskwrite(bd3 + 4, 0x20, 0xFF),
        _write32(core_tile | _CORE_MM2S_Q0, 3),
    )
    assert ORC._compare_chunk_binary(a, b_clobber_hi).status == "MISMATCH"

    # UPDATE_REG whose w_idx + 1 hits next_bd_word (word 5 on core tile) makes
    # next_bd_word non-static and must be rejected.
    b_hit_next = _txn(
        _blockwrite(bd3, _core_bd_words(16)),
        _update_reg(0, 0, 4, bd3 + 4 * 4),
        _write32(core_tile | _CORE_MM2S_Q0, 3),
    )
    res_hit_next = ORC._compare_chunk_binary(a, b_hit_next)
    assert res_hit_next.status == "MISMATCH"
    assert "non-static next_bd word" in res_hit_next.reason


def test_n3_maskwrite_and_qsize_poll_partial_retire():
    # MASKWRITE modifying a BD word matches an equivalent BLOCKWRITE.
    bd0 = _SHIM_BD_BASE
    bd3 = _SHIM_BD_BASE + 3 * 0x20
    a_mw = _txn(
        _blockwrite(bd0, _shim_bd_words(64, pkt_id=1)),
        _maskwrite(bd0 + 8, 5 << 19, 0x1F << 19),
        _write32(_SHIM_MM2S_Q0, 0),
    )
    b_mw = _txn(
        _blockwrite(bd3, _shim_bd_words(64, pkt_id=5)),
        _write32(_SHIM_MM2S_Q0, 3),
    )
    assert ORC._compare_chunk_binary(a_mw, b_mw).status == "EQUIVALENT"

    # Polling Task_Queue_Size == 0 (without idle bits) proves all queued tasks
    # finished, keeping only the newest executing entry (keep = 1): BD0 can be
    # reused, whereas overwriting BD1 is still rejected.
    qsize_mask = 0x7 << 20
    a_qpoll = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, qsize_mask),
        *_shim_transfer(0, 256, 0, 0x200, _SHIM_MM2S_Q0),
    )
    b_qpoll = _txn(
        *_shim_transfer(2, 64, 0, 0, _SHIM_MM2S_Q0),
        *_shim_transfer(3, 128, 0, 0x100, _SHIM_MM2S_Q0),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, qsize_mask),
        *_shim_transfer(4, 256, 0, 0x200, _SHIM_MM2S_Q0),
    )
    assert ORC._compare_chunk_binary(a_qpoll, b_qpoll).status == "EQUIVALENT"

    b_qpoll_unsafe = _txn(
        *_shim_transfer(2, 64, 0, 0, _SHIM_MM2S_Q0),
        *_shim_transfer(3, 128, 0, 0x100, _SHIM_MM2S_Q0),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, qsize_mask),
        *_shim_transfer(3, 256, 0, 0x200, _SHIM_MM2S_Q0),
    )
    res_qpoll_unsafe = ORC._compare_chunk_binary(a_qpoll, b_qpoll_unsafe)
    assert res_qpoll_unsafe.status == "MISMATCH"
    assert "in-flight BD overwrite" in res_qpoll_unsafe.reason


# ---------------------------------------------------------------------------
# N3 negative cases (hazard & semantic safety)
# ---------------------------------------------------------------------------


def test_n3_rejects_early_free_inflight_bd_overwrite():
    # Safe original uses BD0 and BD1 before two TCTs.
    a = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 1, 0),
    )
    # Buggy migrated frees BD0 early and overwrites BD0 while still in flight.
    b = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        *_shim_transfer(0, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 1, 0),
    )
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "MISMATCH"
    assert "in-flight BD overwrite" in res.reason


def test_n3_rejects_overwrite_when_tct_only_retires_earlier_token():
    a = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0, token=False),
        _tct(0, 0, 1, 0),
        *_shim_transfer(2, 256, 0, 0x200, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    # Push 0 has token=True, Push 1 has token=False; TCT only retires Push 0,
    # so overwriting BD1 afterward is an in-flight overwrite hazard.
    b = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0, token=False),
        _tct(0, 0, 1, 0),
        *_shim_transfer(1, 256, 0, 0x200, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "MISMATCH"
    assert "in-flight BD overwrite" in res.reason


def test_n3_rejects_chained_tail_bd_overwrite_before_tct():
    a = _txn(
        _blockwrite(_SHIM_BD_BASE, _shim_bd_words(64, next_bd=1)),
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(64)),
        _write32(_SHIM_MM2S_Q0, 0 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
        _blockwrite(_SHIM_BD_BASE + 2 * 0x20, _shim_bd_words(128)),
        _write32(_SHIM_MM2S_Q0, 2 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
    )
    b = _txn(
        _blockwrite(_SHIM_BD_BASE, _shim_bd_words(64, next_bd=1)),
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(64)),
        _write32(_SHIM_MM2S_Q0, 0 | _TOKEN_BIT),
        # Overwrites tail BD1 before TCT
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(128)),
        _write32(_SHIM_MM2S_Q0, 1 | _TOKEN_BIT),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 1, 0),
    )
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "MISMATCH"
    assert "in-flight BD overwrite" in res.reason


def test_n3_rejects_bd_content_and_patch_mismatches():
    # Length mismatch
    a_len = _txn(*_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0))
    b_len = _txn(*_shim_transfer(1, 128, 0, 0, _SHIM_MM2S_Q0))
    assert ORC._compare_chunk_binary(a_len, b_len).status == "MISMATCH"

    # DDR_PATCH offset mismatch
    a_off = _txn(*_shim_transfer(0, 64, 0, 0x100, _SHIM_MM2S_Q0))
    b_off = _txn(*_shim_transfer(1, 64, 0, 0x200, _SHIM_MM2S_Q0))
    assert ORC._compare_chunk_binary(a_off, b_off).status == "MISMATCH"

    # Missing DDR_PATCH on migrated side
    a_patch = _txn(*_shim_transfer(0, 64, 0, 0x100, _SHIM_MM2S_Q0))
    b_nopatch = _txn(
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(64, offset=0x100)),
        _write32(_SHIM_MM2S_Q0, 1),
    )
    assert ORC._compare_chunk_binary(a_patch, b_nopatch).status == "MISMATCH"

    # Late DDR_PATCH after Start_Queue
    b_late = _txn(
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(64, offset=0)),
        _write32(_SHIM_MM2S_Q0, 1),
        _ddr_patch(_SHIM_BD_BASE + 0x20 + 4, 0, 0x100),
    )
    assert ORC._compare_chunk_binary(a_patch, b_late).status == "MISMATCH"


def test_n3_rejects_cross_tct_push_and_non_bd_reordering():
    # Push1 moved ahead of TCT0
    a_sync = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        *_shim_transfer(1, 64, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    b_sync = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        *_shim_transfer(1, 64, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 1, 0),
    )
    assert ORC._compare_chunk_binary(a_sync, b_sync).status == "MISMATCH"

    # Non-BD lock/control write moved past push
    lock_addr = _tile(0, 0) | 0x14000
    a_nonbd = _txn(
        _write32(lock_addr, 1),
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0),
    )
    b_nonbd = _txn(
        *_shim_transfer(1, 64, 0, 0, _SHIM_MM2S_Q0),
        _write32(lock_addr, 1),
    )
    assert ORC._compare_chunk_binary(a_nonbd, b_nonbd).status == "MISMATCH"


def test_n3_rejects_chain_topology_unwritten_bd_unpushed_bd_and_pool_errors():
    # Chain topology: linear BD0->BD1 vs self-loop BD0->BD1->BD1
    a_lin = _txn(
        _blockwrite(_SHIM_BD_BASE, _shim_bd_words(64, next_bd=1)),
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(64)),
        _write32(_SHIM_MM2S_Q0, 0),
    )
    b_loop = _txn(
        _blockwrite(_SHIM_BD_BASE, _shim_bd_words(64, next_bd=1)),
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(64, next_bd=1)),
        _write32(_SHIM_MM2S_Q0, 0),
    )
    assert ORC._compare_chunk_binary(a_lin, b_loop).status == "MISMATCH"

    # Unwritten BD push
    b_unwritten = _txn(_write32(_SHIM_MM2S_Q0, 3))
    assert ORC._compare_chunk_binary(a_lin, b_unwritten).status == "MISMATCH"

    # Unpushed extra BD write
    a_one = _txn(*_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0))
    b_extra_unpushed = _txn(
        *_shim_transfer(1, 64, 0, 0, _SHIM_MM2S_Q0),
        _blockwrite(_SHIM_BD_BASE + 2 * 0x20, _shim_bd_words(32)),
    )
    res_unpushed = ORC._compare_chunk_binary(a_one, b_extra_unpushed)
    assert res_unpushed.status == "MISMATCH"
    assert "unpushed BD" in res_unpushed.reason

    # MemTile even channel pushing BD from odd pool [24..48)
    mem_tile = _tile(0, 1)
    a_mem = _txn(
        _blockwrite(mem_tile | _MEM_BD_BASE, _mem_bd_words(64)),
        _write32(mem_tile | _MEM_S2MM_Q0, 0),
    )
    b_bad_pool = _txn(
        _blockwrite(mem_tile | (_MEM_BD_BASE + 24 * 0x20), _mem_bd_words(64)),
        _write32(mem_tile | _MEM_S2MM_Q0, 24),
    )
    assert ORC._compare_chunk_binary(a_mem, b_bad_pool).status == "MISMATCH"


def test_n3_conservative_on_unsupported_dev_gen_and_mixed_blockwrite():
    # AIE4 (dev_gen=42) must not apply AIE2/AIE2P BD normalization.
    a_aie4 = _txn(*_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0), dev_gen=42)
    b_aie4 = _txn(*_shim_transfer(1, 64, 0, 0, _SHIM_MM2S_Q0), dev_gen=42)
    res_aie4 = ORC._compare_chunk_binary(a_aie4, b_aie4)
    assert res_aie4.status == "MISMATCH"
    assert "unsupported dev_gen=42" in res_aie4.reason

    # Mixed BD + non-BD blockwrite must not normalize.
    a_core = _txn(
        _blockwrite(_tile(0, 2) | _CORE_BD_BASE, _core_bd_words(16)),
        _write32(_tile(0, 2) | _CORE_MM2S_Q0, 0),
    )
    b_mixed = _txn(
        _blockwrite(_tile(0, 2) | (_CORE_BD_BASE + 0x20), _core_bd_words(16) + [0, 0]),
        _write32(_tile(0, 2) | _CORE_MM2S_Q0, 1),
    )
    res_mixed = ORC._compare_chunk_binary(a_core, b_mixed)
    assert res_mixed.status == "MISMATCH"
    assert "mixed BD/non-BD" in res_mixed.reason

    # UPDATE_REG straddling end of BD or non-Incr on DMA queue must not normalize.
    a_ur = _txn(
        _blockwrite(_SHIM_BD_BASE, _shim_bd_words(64)),
        _write32(_SHIM_MM2S_Q0, 0),
    )
    b_ur_straddle = _txn(
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(64)),
        _update_reg(0, 0, 4, _SHIM_BD_BASE + 0x20 + 7 * 4),
        _write32(_SHIM_MM2S_Q0, 1),
    )
    res_ur_straddle = ORC._compare_chunk_binary(a_ur, b_ur_straddle)
    assert res_ur_straddle.status == "MISMATCH"
    assert "straddles end of BD" in res_ur_straddle.reason

    b_ur_badq = _txn(
        _blockwrite(_SHIM_BD_BASE + 0x20, _shim_bd_words(64)),
        _update_reg(0, 0, 1, _SHIM_MM2S_Q0),
    )
    res_ur_badq = ORC._compare_chunk_binary(a_ur, b_ur_badq)
    assert res_ur_badq.status == "MISMATCH"
    assert "unsupported update_reg func=0" in res_ur_badq.reason

    # TCT on MM2S ch0 must not retire S2MM ch0.
    a_cross = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_S2MM_Q0, token=True),
        _tct(0, 0, 1, 0),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_S2MM_Q0, token=True),
        _tct(0, 0, 0, 0),
        _tct(0, 0, 0, 0),
    )
    b_cross = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_S2MM_Q0, token=True),
        _tct(0, 0, 1, 0),
        *_shim_transfer(0, 128, 0, 0x100, _SHIM_S2MM_Q0, token=True),
        _tct(0, 0, 0, 0),
        _tct(0, 0, 0, 0),
    )
    res_cross = ORC._compare_chunk_binary(a_cross, b_cross)
    assert res_cross.status == "MISMATCH"
    assert "in-flight BD overwrite" in res_cross.reason


def test_n3_status_poll_preserves_unconsumed_tokens_for_later_tct():
    idle_mask = (0x7 << 20) | (1 << 19) | 0x3C
    # Push A (token=True) -> idle poll retires A's BD, leaving 1 unconsumed TCT.
    # Push B (token=True) -> single TCT consumes A's token, NOT B's.
    # Therefore overwriting B's BD right after the first TCT is an in-flight hazard.
    a_safe = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, idle_mask),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        *_shim_transfer(2, 256, 0, 0x200, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 1, 0),
    )
    b_unsafe = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, idle_mask),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        # Reuses BD1 while B is still in flight (first TCT only consumed A's token).
        *_shim_transfer(1, 256, 0, 0x200, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 1, 0),
    )
    res_unsafe = ORC._compare_chunk_binary(a_safe, b_unsafe)
    assert res_unsafe.status == "MISMATCH"
    assert "in-flight BD overwrite" in res_unsafe.reason

    # After a second TCT (consuming B's token), reusing BD1 is safe.
    a_two_tct = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, idle_mask),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 1, 0),
        *_shim_transfer(2, 256, 0, 0x200, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    b_two_tct = _txn(
        *_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0, token=True),
        _maskpoll(_SHIM_MM2S_STATUS0, 0, idle_mask),
        *_shim_transfer(1, 128, 0, 0x100, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
        _tct(0, 0, 1, 0),
        *_shim_transfer(1, 256, 0, 0x200, _SHIM_MM2S_Q0, token=True),
        _tct(0, 0, 1, 0),
    )
    assert ORC._compare_chunk_binary(a_two_tct, b_two_tct).status == "EQUIVALENT"


def test_compare_chunk_binary_validates_header_before_fast_path():
    a = _txn(*_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0), dev_gen=3)
    b = _txn(*_shim_transfer(0, 64, 0, 0, _SHIM_MM2S_Q0), dev_gen=4)
    assert a[4:] == b[4:]
    res = ORC._compare_chunk_binary(a, b)
    assert res.status == "MISMATCH"
    assert "headers differ" in res.reason

    res_short = ORC._compare_chunk_binary([0, 0], [0, 0])
    assert res_short.status == "MISMATCH"
    assert "shorter than 4-word header" in res_short.reason


def test_substitute_npudevice_ignores_comments():
    # NPUDEVICE only inside a comment should not trigger substitution.
    only_comment = "// NPUDEVICE\naie.device(npu1) {}\n"
    src: list[str] = []
    assert ORC._substitute_npudevice(only_comment, src) == only_comment
    assert src == []

    # Commented-out aie.tile(5, 0) must not inflate max_col to npu2.
    with_tile_comment = (
        "// aie.tile(5, 0)\n"
        "aie.device(NPUDEVICE) {\n"
        "  %t00 = aie.tile(0, 0)\n"
        "}\n"
    )
    src2: list[str] = []
    out = ORC._substitute_npudevice(with_tile_comment, src2)
    assert "aie.device(npu1_1col)" in out
    assert src2 == ["col-heuristic:npu1_1col"]


# ---------------------------------------------------------------------------
# CLI flags and reporting tests
# ---------------------------------------------------------------------------


def test_cli_flags_and_json_report_levels():
    parser = ORC._build_arg_parser()
    defaults = parser.parse_args(["--original", "a.mlir", "--migrated", "b.mlir"])
    assert defaults.use_n1 and defaults.use_n2 and defaults.use_n3

    disabled = parser.parse_args(
        [
            "--original",
            "a.mlir",
            "--migrated",
            "b.mlir",
            "--no-n1",
            "--no-n2",
            "--no-n3",
        ]
    )
    assert not disabled.use_n1 and not disabled.use_n2 and not disabled.use_n3

    results = [
        (
            "design.mlir",
            [
                ORC.ChunkResult(
                    status="EQUIVALENT",
                    normalizations=[
                        "N1-offset-word(2)",
                        "N2-token-bit(1)",
                        "N3-bd-id-order(3)",
                    ],
                )
            ],
        )
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = ORC._print_report(results, use_json=True)
    assert rc == 0
    report = json.loads(buf.getvalue())
    assert report["summary"]["pass"] is True
    assert report["summary"]["norm_levels"] == {
        "N1-offset-word": {"chunks": 1, "items": 2},
        "N2-token-bit": {"chunks": 1, "items": 1},
        "N3-bd-id-order": {"chunks": 1, "items": 3},
    }
