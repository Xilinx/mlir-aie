# test_target_model_addresses.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

# RUN: %pytest %s
"""The target model's tile address map, as the Python bindings expose it."""

import pytest

from aie.dialects.aie import AIEDevice, get_target_model

MIB = 0x100000


def _tiles(tm):
    return [(c, r) for c in range(tm.columns()) for r in range(tm.rows())]


@pytest.mark.parametrize("device", [AIEDevice.npu1, AIEDevice.npu2, AIEDevice.xcvc1902])
def test_one_address_row_per_tile(device):
    tm = get_target_model(device)
    for col, row in _tiles(tm):
        address = tm.get_tile_address(col, row)
        assert address == (col << tm.get_column_shift()) | (row << tm.get_row_shift())
        assert tm.get_column_from_address(address + 0x1D004) == col
        assert tm.get_row_from_address(address + 0x1D004) == row
        assert tm.get_data_memory_offset(col, row) == 0


@pytest.mark.parametrize(
    "device", [AIEDevice.npu3, AIEDevice.npu3_1col, AIEDevice.npu3_2col]
)
def test_aie4_address_map(device):
    # A memtile spans five 1 MiB address rows and its data memory starts
    # 1 MiB in; core row r sits at address row r + 4.
    tm = get_target_model(device)
    for col in range(tm.columns()):
        column = col << 25
        assert tm.get_tile_address(col, 0) == column
        assert tm.get_tile_address(col, 1) == column | MIB
        assert tm.get_data_memory_offset(col, 1) == MIB
        for row in range(2, tm.rows()):
            assert tm.get_tile_address(col, row) == column | (row + 4) * MIB
            assert tm.get_data_memory_offset(col, row) == 0
        for offset in (0, MIB, 4 * MIB + 0xFFFFC):
            address = tm.get_tile_address(col, 1) + offset
            assert tm.get_row_from_address(address) == 1
            assert tm.get_column_from_address(address) == col
        assert tm.get_row_from_address(tm.get_tile_address(col, 2)) == 2


@pytest.mark.parametrize(
    "device, address, tile, local",
    [
        (AIEDevice.npu1, 0x0221D004, (1, 2), 0x1D004),  # core
        (AIEDevice.npu1, 0x02180000, (1, 1), 0x80000),  # mem tile
        (AIEDevice.npu1, 0x0001D004, (0, 0), 0x1D004),  # shim
        (AIEDevice.npu2, 0x0201D004, (1, 0), 0x1D004),
        (AIEDevice.npu2, 0x021C0000, (1, 1), 0xC0000),
        (AIEDevice.npu2, 0x0E532000, (7, 5), 0x32000),
        (AIEDevice.npu3, 0x04000000, (2, 0), 0),  # shim
        (AIEDevice.npu3, 0x0401D004, (2, 0), 0x1D004),  # shim
        (AIEDevice.npu3, 0x02110000, (1, 1), 0x10000),  # mem tile, address row 1
        (AIEDevice.npu3, 0x02200000, (1, 1), 0x100000),  # mem tile, address row 2
        (AIEDevice.npu3, 0x02300040, (1, 1), 0x200040),  # mem tile, address row 3
        (AIEDevice.npu3, 0x02400000, (1, 1), 0x300000),  # mem tile, address row 4
        (AIEDevice.npu3, 0x045FFFFC, (2, 1), 0x4FFFFC),  # mem tile, address row 5
        (AIEDevice.npu3, 0x026AE000, (1, 2), 0xAE000),  # core (1, 2), address row 6
        (AIEDevice.npu3, 0x049AE000, (2, 5), 0xAE000),  # core (2, 5), address row 9
        (AIEDevice.xcvc1902, (40 << 23) | (3 << 18) | 0x1D000, (40, 3), 0x1D000),
        # Bit 31 is above the xcvc1902 column field and not part of the offset.
        (
            AIEDevice.xcvc1902,
            0x80000000 | (40 << 23) | (3 << 18) | 0x1D000,
            (40, 3),
            0x1D000,
        ),
    ],
)
def test_decode_address(device, address, tile, local):
    tm = get_target_model(device)
    assert tm.get_tile_from_address(address) == tile
    assert tm.get_local_address(address) == local


@pytest.mark.parametrize(
    "device", [AIEDevice.npu1, AIEDevice.npu2, AIEDevice.npu3, AIEDevice.xcvc1902]
)
def test_decode_round_trip(device):
    tm = get_target_model(device)
    row_size = 1 << tm.get_row_shift()
    for col, row in _tiles(tm):
        # An npu3 memtile spans five address rows.
        window = row_size
        if device == AIEDevice.npu3 and tm.is_mem_tile(col, row):
            window = 5 * row_size
        for offset in (0, 0x1D004, window - 4):
            address = tm.get_tile_address(col, row) + offset
            assert tm.get_tile_from_address(address) == (col, row)
            assert tm.get_local_address(address) == offset
