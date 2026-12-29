# test_migrate_npu_memcpy.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %pytest --noconftest %s
"""Pure-Python unit tests for python/utils/migrate_npu_memcpy.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "python" / "utils" / "migrate_npu_memcpy.py"
)


def _load_migrator() -> Any:
    spec = importlib.util.spec_from_file_location("migrate_npu_memcpy", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MIG = _load_migrator()


# ---------------------------------------------------------------------------
# P0-1: Deferred dma_free_task placement for freed_early and never_waited
# ---------------------------------------------------------------------------


def test_freed_early_deferred_after_paired_await() -> None:
    """Earlier memcpys on a waited symbol are freed after the paired await."""
    src = """\
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<192xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<192xi32>
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 64][1, 1, 1, 64][0, 0, 0, 1]) {id = 1 : i64, metadata = @alloc} : memref<192xi32>
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 128][1, 1, 1, 64][0, 0, 0, 1]) {id = 2 : i64, metadata = @alloc} : memref<192xi32>
    aiex.npu.dma_wait {symbol = @alloc}
  }
}
"""
    res = MIG.migrate_text(src, drop_bd_ids=True)
    assert res.findings == []
    assert res.migrated_count == 3

    out = res.migrated
    idx_start_0 = out.index("aiex.dma_start_task(%mcpy_task_0)")
    idx_start_1 = out.index("aiex.dma_start_task(%mcpy_task_1)")
    idx_start_2 = out.index("aiex.dma_start_task(%mcpy_task_2)")
    idx_await_2 = out.index("aiex.dma_await_task(%mcpy_task_2)")
    idx_free_0 = out.index("aiex.dma_free_task(%mcpy_task_0)")
    idx_free_1 = out.index("aiex.dma_free_task(%mcpy_task_1)")

    assert idx_start_0 < idx_start_1 < idx_start_2 < idx_await_2
    assert idx_await_2 < idx_free_0 < idx_free_1


def test_never_waited_deferred_after_next_await_in_block() -> None:
    """Never-waited tasks are freed after the next dma_await_task in the block."""
    src = """\
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in (%shim, MM2S, 0)
  aie.shim_dma_allocation @out0 (%shim, S2MM, 0)
  aie.shim_dma_allocation @out1 (%shim, S2MM, 1)
  aie.runtime_sequence(%a: memref<64xi32>, %b: memref<64xi32>, %c: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @in} : memref<64xi32>
    aiex.npu.dma_memcpy_nd(%b[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 1 : i64, metadata = @out0} : memref<64xi32>
    aiex.npu.dma_memcpy_nd(%c[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 2 : i64, metadata = @out1} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @out0}
    aiex.npu.dma_wait {symbol = @out1}
  }
}
"""
    res = MIG.migrate_text(src, drop_bd_ids=True)
    assert res.findings == []
    assert res.migrated_count == 3

    out = res.migrated
    idx_start_0 = out.index("aiex.dma_start_task(%mcpy_task_0)")
    idx_await_1 = out.index("aiex.dma_await_task(%mcpy_task_1)")
    idx_free_0 = out.index("aiex.dma_free_task(%mcpy_task_0)")
    idx_await_2 = out.index("aiex.dma_await_task(%mcpy_task_2)")

    assert idx_start_0 < idx_await_1 < idx_free_0 < idx_await_2


def test_never_waited_bd_id_reuse_across_dma_await() -> None:
    """Explicit bd_id reused across dma_wait is freed right after the first await."""
    src = """\
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @mem_in (%shim, MM2S, 0)
  aie.shim_dma_allocation @mem_out (%shim, S2MM, 0)
  aie.runtime_sequence(%xy: memref<128xi32>) {
    aiex.npu.dma_memcpy_nd(%xy[0, 0, 0, 0][1, 1, 1, 16][0, 0, 0, 1]) {id = 0 : i64, metadata = @mem_in} : memref<128xi32>
    aiex.npu.dma_memcpy_nd(%xy[0, 0, 0, 16][1, 1, 1, 16][0, 0, 0, 1]) {id = 2 : i64, metadata = @mem_out} : memref<128xi32>
    aiex.npu.dma_wait {symbol = @mem_out}
    aiex.npu.dma_memcpy_nd(%xy[0, 0, 0, 0][1, 1, 2, 16][0, 0, 16, 1]) {id = 0 : i64, metadata = @mem_in} : memref<128xi32>
    aiex.npu.dma_memcpy_nd(%xy[0, 0, 0, 32][1, 1, 1, 16][0, 0, 0, 1]) {id = 2 : i64, metadata = @mem_out} : memref<128xi32>
    aiex.npu.dma_wait {symbol = @mem_out}
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 4

    out = res.migrated
    idx_await_1 = out.index("aiex.dma_await_task(%mcpy_task_1)")
    idx_free_0 = out.index("aiex.dma_free_task(%mcpy_task_0)")
    idx_cfg_2 = out.index("%mcpy_task_2 = aiex.dma_configure_task_for @mem_in")
    idx_await_3 = out.index("aiex.dma_await_task(%mcpy_task_3)")
    idx_free_2 = out.index("aiex.dma_free_task(%mcpy_task_2)")

    assert idx_await_1 < idx_free_0 < idx_cfg_2 < idx_await_3 < idx_free_2


def test_never_waited_bd_id_reuse_across_npu_sync() -> None:
    """Explicit bd_id reused across aiex.npu.sync is freed right after the sync."""
    src = """\
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @ctrlin0 (%shim, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<8xi32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 2][0, 0, 0, 1]) {id = 6 : i64, metadata = @ctrlin0} : memref<8xi32>
    aiex.npu.sync(%c0, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 2][1, 1, 1, 2][0, 0, 0, 1]) {id = 6 : i64, metadata = @ctrlin0} : memref<8xi32>
    aiex.npu.sync(%c0, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 2

    out = res.migrated
    sync_stmt = (
        "aiex.npu.sync(%c0, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32"
    )
    idx_sync_1 = out.index(sync_stmt)
    idx_free_0 = out.index("aiex.dma_free_task(%mcpy_task_0)")
    idx_cfg_1 = out.index("%mcpy_task_1 = aiex.dma_configure_task_for @ctrlin0")
    idx_sync_2 = out.index(sync_stmt, idx_cfg_1)
    idx_free_1 = out.index("aiex.dma_free_task(%mcpy_task_1)")

    assert idx_sync_1 < idx_free_0 < idx_cfg_1 < idx_sync_2 < idx_free_1


def test_never_waited_no_await_in_block_deferred_to_last_dma() -> None:
    """With no await in the block, never-waited frees go after the last migrated DMA."""
    src = """\
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in0 (%shim, MM2S, 0)
  aie.shim_dma_allocation @in1 (%shim, MM2S, 1)
  aie.runtime_sequence(%a: memref<64xi32>, %b: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @in0} : memref<64xi32>
    aiex.npu.dma_memcpy_nd(%b[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 1 : i64, metadata = @in1} : memref<64xi32>
  }
}
"""
    res = MIG.migrate_text(src, drop_bd_ids=True)
    assert res.findings == []
    assert res.migrated_count == 2

    out = res.migrated
    idx_start_0 = out.index("aiex.dma_start_task(%mcpy_task_0)")
    idx_start_1 = out.index("aiex.dma_start_task(%mcpy_task_1)")
    idx_free_0 = out.index("aiex.dma_free_task(%mcpy_task_0)")
    idx_free_1 = out.index("aiex.dma_free_task(%mcpy_task_1)")

    assert idx_start_0 < idx_start_1 < idx_free_0 < idx_free_1


def test_never_waited_after_last_await_preserves_ssa_dominance() -> None:
    """A never-waited task started after the last await is freed after itself, not before."""
    src = """\
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @a (%shim, MM2S, 0)
  aie.shim_dma_allocation @b (%shim, MM2S, 1)
  aie.runtime_sequence(%x: memref<64xi32>, %y: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%x[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @a} : memref<64xi32>
    aiex.npu.dma_wait {symbol = @a}
    aiex.npu.dma_memcpy_nd(%y[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 1 : i64, metadata = @b} : memref<64xi32>
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []

    out = res.migrated
    idx_await_0 = out.index("aiex.dma_await_task(%mcpy_task_0)")
    idx_start_1 = out.index("aiex.dma_start_task(%mcpy_task_1)")
    idx_free_1 = out.index("aiex.dma_free_task(%mcpy_task_1)")

    assert idx_await_0 < idx_start_1 < idx_free_1


def test_never_waited_deferred_after_existing_dma_await_task() -> None:
    """Pre-existing aiex.dma_await_task in the same block anchors never-waited frees."""
    src = """\
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @in (%shim, MM2S, 0)
  aie.shim_dma_allocation @out (%shim, S2MM, 0)
  aie.runtime_sequence(%a: memref<64xi32>, %b: memref<64xi32>) {
    %t = aiex.dma_configure_task_for @out {
      aie.dma_bd(%b : memref<64xi32> offset = 0 len = 64)
      aie.end
    } {issue_token = true}
    aiex.dma_start_task(%t)
    aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @in} : memref<64xi32>
    aiex.dma_await_task(%t)
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []

    out = res.migrated
    idx_start_0 = out.index("aiex.dma_start_task(%mcpy_task_0)")
    idx_await_t = out.index("aiex.dma_await_task(%t)")
    idx_free_0 = out.index("aiex.dma_free_task(%mcpy_task_0)")

    assert idx_start_0 < idx_await_t < idx_free_0


# ---------------------------------------------------------------------------
# P0-2: 1-D len typing and 3D/4D _resolve_int
# ---------------------------------------------------------------------------


def test_1d_runtime_ssa_s0_avoids_invalid_i32_len() -> None:
    """Unresolved i64/index SSA s0 must not be emitted into bare `len = %n`."""
    src = """\
aie.device(npu2) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @a (%shim, MM2S, 0)
  aie.shim_dma_allocation @b (%shim, MM2S, 1)
  aie.runtime_sequence(%buf: memref<1024xi32>, %n64: i64, %nidx: index) {
    aiex.npu.dma_memcpy_nd(%buf[0, 0, 0, 0][1, 1, 1, %n64][0, 0, 0, 1]) {id = 0 : i64, metadata = @a} : memref<1024xi32>
    aiex.npu.dma_memcpy_nd(%buf[0, 0, 0, 0][1, 1, 1, %nidx : index][0, 0, 0, 1]) {id = 1 : i64, metadata = @b} : memref<1024xi32>
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 2

    out = res.migrated
    assert "len = %n64" not in out
    assert "len = %nidx" not in out
    assert (
        "aie.dma_bd(%buf : memref<1024xi32> offset = 0 sizes = [1, 1, %n64] strides = [0, 0, 1])"
        in out
    )
    assert (
        "aie.dma_bd(%buf : memref<1024xi32> offset = 0 sizes = [1, 1, %nidx : index] strides = [0, 0, 1])"
        in out
    )


def test_1d_const_ssa_s0_folds_to_static_len() -> None:
    """An arith.constant SSA s0 resolves to a static integer literal for len."""
    src = """\
aie.device(npu1_1col) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @a (%shim, MM2S, 0)
  aie.runtime_sequence(%buf: memref<128xi32>) {
    %c64 = arith.constant 64 : index
    aiex.npu.dma_memcpy_nd(%buf[0, 0, 0, 0][1, 1, 1, %c64 : index][0, 0, 0, 1]) {id = 0 : i64, metadata = @a} : memref<128xi32>
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert "aie.dma_bd(%buf : memref<128xi32> offset = 0 len = 64)" in res.migrated


def test_3d_4d_sizes_resolve_int_and_handle_unresolved_ssa() -> None:
    """3D/4D branches resolve arith.constant SSA sizes and omit len for dynamic SSA."""
    src = """\
aie.device(npu2) {
  %shim = aie.tile(0, 0)
  aie.shim_dma_allocation @a (%shim, MM2S, 0)
  aie.shim_dma_allocation @b (%shim, MM2S, 1)
  aie.shim_dma_allocation @c (%shim, S2MM, 0)
  aie.runtime_sequence(%buf: memref<8192xi32>, %dyn: i64) {
    %c8 = arith.constant 8 : i64
    // 3D with arith.constant SSA size: len = 4 * 8 * 32 = 1024
    aiex.npu.dma_memcpy_nd(%buf[0, 0, 0, 0][1, 4, %c8, 32][0, 512, 32, 1]) {id = 0 : i64, metadata = @a} : memref<8192xi32>
    // 4D non-zero outer stride with arith.constant SSA size: len = 2 * 8 * 16 = 256
    aiex.npu.dma_memcpy_nd(%buf[0, 0, 0, 0][2, 2, %c8, 16][2048, 256, 16, 1]) {id = 1 : i64, metadata = @b} : memref<8192xi32>
    // 3D with unresolved runtime SSA size: no ValueError, len omitted
    aiex.npu.dma_memcpy_nd(%buf[0, 0, 0, 0][1, %dyn, 8, 32][0, 512, 32, 1]) {id = 2 : i64, metadata = @c} : memref<8192xi32>
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 3

    out = res.migrated
    assert (
        "aie.dma_bd(%buf : memref<8192xi32> offset = 0 len = 1024 sizes = [4, %c8, 32] strides = [512, 32, 1])"
        in out
    )
    assert (
        "aie.dma_bd(%buf : memref<8192xi32> offset = 0 len = 256 sizes = [2, 2, %c8, 16] strides = [2048, 256, 16, 1])"
        in out
    )
    assert (
        "aie.dma_bd(%buf : memref<8192xi32> offset = 0 sizes = [%dyn, 8, 32] strides = [512, 32, 1])"
        in out
    )


# ---------------------------------------------------------------------------
# P1-4: Scoped arith.constant collection
# ---------------------------------------------------------------------------


def test_arith_constants_scoped_per_sequence_and_device() -> None:
    """Same-named arith.constant in different sequences/devices must not collide."""
    src = """\
module {
  aie.device(npu1_1col) @dev1 {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
    aie.runtime_sequence @seq1(%arg0: memref<256xi32>) {
      %c0 = arith.constant 16 : index
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, %c0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<256xi32>
      aiex.npu.dma_wait {symbol = @alloc}
    }
    aie.runtime_sequence @seq2(%arg0: memref<256xi32>) {
      %c0 = arith.constant 64 : index
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, %c0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<256xi32>
      aiex.npu.dma_wait {symbol = @alloc}
    }
  }
  aie.device(npu1_1col) @dev2 {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
    aie.runtime_sequence @seq3(%arg0: memref<256xi32>) {
      %c0 = arith.constant 128 : index
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, %c0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<256xi32>
      aiex.npu.dma_wait {symbol = @alloc}
    }
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 3

    out = res.migrated
    assert "offset = 16 len = 64" in out
    assert "offset = 64 len = 64" in out
    assert "offset = 128 len = 64" in out


def test_arith_constant_does_not_leak_from_sibling_or_later_def() -> None:
    """Constants from an earlier sibling sequence or later line are not in scope."""
    src = """\
module {
  aie.device(npu1_1col) {
    %shim = aie.tile(0, 0)
    aie.shim_dma_allocation @alloc (%shim, MM2S, 0)
    aie.runtime_sequence @seq1(%arg0: memref<256xi32>) {
      %c0 = arith.constant 16 : index
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, %c0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<256xi32>
      aiex.npu.dma_wait {symbol = @alloc}
    }
    aie.runtime_sequence @seq2(%arg0: memref<256xi32>, %c0: i64) {
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, %c0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @alloc} : memref<256xi32>
      aiex.npu.dma_wait {symbol = @alloc}
    }
  }
}
"""
    res = MIG.migrate_text(src)
    # seq1 migrates; seq2's %c0 is a runtime arg (not seq1's arith.constant) and must be refused.
    assert any("SSA offset '%c0'" in f.reason for f in res.findings)
    assert "offset = 16 len = 64" not in res.migrated.split("@seq2")[1]


# ---------------------------------------------------------------------------
# S2MM dma_memcpy_nd + raw aiex.npu.sync issue_token preservation
# ---------------------------------------------------------------------------


def test_s2mm_with_matching_attr_npu_sync_sets_issue_token() -> None:
    """S2MM memcpy followed by matching attr-dict aiex.npu.sync emits issue_token = true."""
    src = """\
aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @out0 (%tile_0_0, S2MM, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @out0} : memref<64xi32>
    aiex.npu.sync {channel = 0 : i32, column = 0 : i32, column_num = 1 : i32, direction = 0 : i32, row = 0 : i32, row_num = 1 : i32}
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 1
    assert "} {issue_token = true}" in res.migrated


def test_s2mm_with_multi_column_npu_sync_sets_issue_token() -> None:
    """S2MM memcpy on col 1 covered by column_num = 2 sync emits issue_token = true."""
    src = """\
aie.device(npu1) {
  %tile_1_0 = aie.tile(1, 0)
  aie.shim_dma_allocation @out1 (%tile_1_0, S2MM, 1)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @out1} : memref<64xi32>
    aiex.npu.sync {channel = 1 : i32, column = 0 : i32, column_num = 2 : i32, direction = 0 : i32, row = 0 : i32, row_num = 1 : i32}
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 1
    assert "} {issue_token = true}" in res.migrated


def test_s2mm_with_operand_form_npu_sync_sets_issue_token() -> None:
    """S2MM memcpy followed by operand-form aiex.npu.sync(col, row, dir, ch, col_num, row_num) emits issue_token = true."""
    src = """\
aie.device(npu1) {
  %tile_2_0 = aie.tile(2, 0)
  aie.shim_dma_allocation @out2 (%tile_2_0, S2MM, 1)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @out2} : memref<64xi32>
    %c_col = arith.constant 2 : i32
    %c_row = arith.constant 0 : i32
    %c_dir = arith.constant 0 : i32
    %c_ch = arith.constant 1 : i32
    %c_col_num = arith.constant 1 : i32
    %c_row_num = arith.constant 1 : i32
    aiex.npu.sync(%c_col, %c_row, %c_dir, %c_ch, %c_col_num, %c_row_num) : i32, i32, i32, i32, i32, i32
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 1
    assert "} {issue_token = true}" in res.migrated


def test_s2mm_with_different_channel_or_column_npu_sync_no_issue_token() -> None:
    """S2MM memcpy with sync on different channel or different column does not emit issue_token."""
    src = """\
aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  %tile_2_0 = aie.tile(2, 0)
  aie.shim_dma_allocation @out_ch0 (%tile_0_0, S2MM, 0)
  aie.shim_dma_allocation @out_col2 (%tile_2_0, S2MM, 1)
  aie.runtime_sequence(%a: memref<64xi32>, %b: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%a[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @out_ch0} : memref<64xi32>
    aiex.npu.dma_memcpy_nd(%b[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 1 : i64, metadata = @out_col2} : memref<64xi32>
    // Different channel (1 != 0) for @out_ch0; different column (0..1 does not cover 2) for @out_col2.
    aiex.npu.sync {channel = 1 : i32, column = 0 : i32, column_num = 2 : i32, direction = 0 : i32, row = 0 : i32, row_num = 1 : i32}
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 2
    assert "issue_token = true" not in res.migrated


def test_s2mm_with_mm2s_direction_npu_sync_no_issue_token() -> None:
    """S2MM memcpy followed only by an MM2S (direction = 1) sync does not emit issue_token."""
    src = """\
aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @out0 (%tile_0_0, S2MM, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @out0} : memref<64xi32>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    aiex.npu.sync(%c0, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 1
    assert "issue_token = true" not in res.migrated


def test_mm2s_with_matching_mm2s_npu_sync_no_issue_token() -> None:
    """MM2S memcpy without explicit issue_token does not gain issue_token from MM2S sync."""
    src = """\
aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @in0 (%tile_0_0, MM2S, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @in0} : memref<64xi32>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    aiex.npu.sync(%c0, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 1
    assert "issue_token = true" not in res.migrated


def test_s2mm_with_preceding_npu_sync_only_no_issue_token() -> None:
    """An aiex.npu.sync appearing BEFORE an S2MM memcpy does not trigger issue_token."""
    src = """\
aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @out0 (%tile_0_0, S2MM, 0)
  aie.runtime_sequence(%arg0: memref<64xi32>) {
    aiex.npu.sync {channel = 0 : i32, column = 0 : i32, column_num = 1 : i32, direction = 0 : i32, row = 0 : i32, row_num = 1 : i32}
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @out0} : memref<64xi32>
    // aiex.npu.sync {channel = 0 : i32, column = 0 : i32, column_num = 1 : i32, direction = 0 : i32, row = 0 : i32, row_num = 1 : i32}
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 1
    assert "issue_token = true" not in res.migrated


def test_s2mm_with_dynamic_npu_sync_sets_issue_token_unless_mm2s() -> None:
    """Dynamic-coordinate aiex.npu.sync conservatively sets issue_token unless direction is MM2S."""
    src = """\
aie.device(npu1) {
  %tile_0_0 = aie.tile(0, 0)
  aie.shim_dma_allocation @out0 (%tile_0_0, S2MM, 0)
  aie.runtime_sequence @seq_dyn(%arg0: memref<64xi32>, %dyn_col: i32) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @out0} : memref<64xi32>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    aiex.npu.sync(%dyn_col, %c0, %c0, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
  }
  aie.runtime_sequence @seq_dyn_mm2s(%arg0: memref<64xi32>, %dyn_col: i32) {
    aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1]) {id = 0 : i64, metadata = @out0} : memref<64xi32>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    aiex.npu.sync(%dyn_col, %c0, %c1, %c0, %c1, %c1) : i32, i32, i32, i32, i32, i32
  }
}
"""
    res = MIG.migrate_text(src)
    assert res.findings == []
    assert res.migrated_count == 2
    seq_dyn_out, seq_dyn_mm2s_out = res.migrated.split("@seq_dyn_mm2s")
    assert "} {issue_token = true}" in seq_dyn_out
    assert "issue_token = true" not in seq_dyn_mm2s_out
