# migrate_npu_memcpy.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Rewrite aiex.npu.dma_memcpy_nd / aiex.npu.dma_wait into the DMA-task syntax.

Usage:
  python migrate_npu_memcpy.py [--in-place | --check | --diff] [--drop-bd-ids]
                               [--report json|text] PATHS...

Directories are walked for *.mlir. Default: write migrated text to stdout for
a single file. Exit code 2 when any refusal occurred, 0 on clean success.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Bracket balancing and tokenisation helpers
# ---------------------------------------------------------------------------

_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}", "<": ">"}
_CLOSE_CHARS = set(_OPEN_TO_CLOSE.values())


def _balance(text: str, start: int, open_ch: str) -> int:
    """Return position just past the matching close for open_ch at start."""
    close_ch = _OPEN_TO_CLOSE[open_ch]
    depth = 0
    i = start
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i)
            i = n if end == -1 else end + 1
            continue
        if c == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == '"':
                    break
                i += 1
            i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t\n\r":
        pos += 1
    return pos


def _split_at_top_level(text: str, sep: str) -> list[str]:
    """Split text on sep characters not inside any brackets or quotes."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i)
            chunk = text[i : (n if end == -1 else end + 1)]
            cur.append(chunk)
            i = n if end == -1 else end + 1
            continue
        if c == '"':
            cur.append(c)
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    cur.append(text[i : i + 2])
                    i += 2
                    continue
                cur.append(text[i])
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if c in _OPEN_TO_CLOSE:
            depth += 1
        elif c in _CLOSE_CHARS:
            depth -= 1
        if c == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


# ---------------------------------------------------------------------------
# Chunk splitting on // -----
# ---------------------------------------------------------------------------

# MLIR's split-input-file marker: a line that is `// -----` with optional surrounding
# whitespace and at least 3 dashes.  Both tools use this same pattern.
_CHUNK_SEP = re.compile(r"^\s*//\s*-{3,}\s*$", re.MULTILINE)


def _split_chunks(text: str) -> list[tuple[int, str]]:
    segs: list[tuple[int, str]] = []
    prev = 0
    for m in _CHUNK_SEP.finditer(text):
        segs.append((prev, text[prev : m.start()]))
        prev = m.start()
    segs.append((prev, text[prev:]))
    return segs


# ---------------------------------------------------------------------------
# Bracket-list and attr-dict parsers
# ---------------------------------------------------------------------------


def _parse_bracket_list(text: str, pos: int) -> tuple[int, list[str]]:
    pos = _skip_ws(text, pos)
    if pos >= len(text) or text[pos] != "[":
        raise ValueError(f"expected '[' at pos {pos}")
    end = _balance(text, pos, "[")
    inner = text[pos + 1 : end - 1].strip()
    if not inner:
        return end, []
    return end, [x.strip() for x in _split_at_top_level(inner, ",")]


def _parse_attr_dict(text: str, pos: int) -> tuple[int, dict[str, str]]:
    pos = _skip_ws(text, pos)
    if pos >= len(text) or text[pos] != "{":
        return pos, {}
    end = _balance(text, pos, "{")
    inner = text[pos + 1 : end - 1].strip()
    attrs: dict[str, str] = {}
    if not inner:
        return end, attrs
    for part in _split_at_top_level(inner, ","):
        part = part.strip()
        if not part:
            continue
        eq = part.find("=")
        if eq == -1:
            attrs[part.strip()] = ""  # unit attribute
        else:
            attrs[part[:eq].strip()] = part[eq + 1 :].strip()
    return end, attrs


def _parse_memref_type(text: str, pos: int) -> tuple[int, str]:
    pos = _skip_ws(text, pos)
    if not text[pos:].startswith("memref<"):
        raise ValueError(f"expected memref< at pos {pos}")
    end = _balance(text, pos + 6, "<")
    return end, text[pos:end]


# ---------------------------------------------------------------------------
# Block-key computation (identifies nesting level for same-block checks)
# ---------------------------------------------------------------------------


def _block_key_at(text: str, pos: int) -> tuple:
    """Tuple of opening-brace char offsets that enclose pos."""
    stack: list[int] = []
    i = 0
    while i < pos:
        c = text[i]
        if c == "/" and i + 1 < len(text) and text[i + 1] == "/":
            end = text.find("\n", i)
            i = len(text) if end == -1 else end + 1
            continue
        if c == '"':
            i += 1
            while i < len(text):
                if text[i] == "\\" and i + 1 < len(text):
                    i += 2
                    continue
                if text[i] == '"':
                    break
                i += 1
            i += 1
            continue
        if c == "{":
            stack.append(i)
        elif c == "}" and stack:
            stack.pop()
        i += 1
    return tuple(stack)


def _containing_op_names(text: str, brace_pos: int) -> str:
    """Return the text of the statement that opens the region at brace_pos.

    Scans backward from the brace, skipping balanced parenthesised groups,
    to find the beginning of the enclosing statement (the previous `{` / `}`
    or start of text).  Unlike a fixed-length look-behind this correctly
    handles long scf.if / scf.for conditions that exceed 200 characters.
    """
    close_map: dict[str, str] = {")": "(", "]": "[", ">": "<"}
    p = brace_pos - 1
    while p >= 0:
        c = text[p]
        if c in " \t\n":
            p -= 1
            continue
        if c in close_map:
            # Walk backward through the matching open.
            open_c = close_map[c]
            depth = 1
            p -= 1
            while p >= 0 and depth > 0:
                if text[p] == c:
                    depth += 1
                elif text[p] == open_c:
                    depth -= 1
                p -= 1
            continue
        if c in "{":
            # Previous region boundary: statement starts after this.
            break
        if c == "}":
            # End of a previous block: statement starts after this.
            break
        p -= 1
    start = p + 1  # character after the boundary (or 0)
    # Strip leading whitespace/newlines before the keyword.
    while start < brace_pos and text[start] in " \t\n":
        start += 1
    return text[start:brace_pos]


# ---------------------------------------------------------------------------
# Packet operand parser  `, packet = <pkt_id = A, pkt_type = B>`
# ---------------------------------------------------------------------------


def _parse_packet_operand(text: str, pos: int) -> tuple[int, Optional[tuple[str, str]]]:
    p = _skip_ws(text, pos)
    if p >= len(text) or text[p] != ",":
        return pos, None
    p2 = _skip_ws(text, p + 1)
    if not text[p2:].startswith("packet"):
        return pos, None
    p2 += len("packet")
    p2 = _skip_ws(text, p2)
    if p2 >= len(text) or text[p2] != "=":
        return pos, None
    p2 = _skip_ws(text, p2 + 1)
    if p2 >= len(text) or text[p2] != "<":
        return pos, None
    end = _balance(text, p2, "<")
    inner = text[p2 + 1 : end - 1].strip()
    pkt_id = "0"
    pkt_type = "0"
    for part in _split_at_top_level(inner, ","):
        part = part.strip()
        if part.startswith("pkt_id"):
            pkt_id = part.split("=", 1)[1].strip()
        elif part.startswith("pkt_type"):
            pkt_type = part.split("=", 1)[1].strip()
    return end, (pkt_id, pkt_type)


# ---------------------------------------------------------------------------
# arith.constant SSA folding
# ---------------------------------------------------------------------------

_ARITH_CONST = re.compile(r"(%[A-Za-z0-9_$.]+)\s*=\s*arith\.constant\s+(-?[0-9]+)\s*:")


@dataclass
class _ScopedConst:
    pos: int
    block_key: tuple[int, ...]
    name: str
    value: int


def _collect_arith_consts(chunk: str) -> list[_ScopedConst]:
    """Collect arith.constant integer definitions with position and block scope.

    Skips occurrences inside // comments or string literals.
    """
    result: list[_ScopedConst] = []
    pos = 0
    n = len(chunk)
    stack: list[int] = []
    while pos < n:
        c = chunk[pos]
        if c == "/" and pos + 1 < n and chunk[pos + 1] == "/":
            end = chunk.find("\n", pos)
            pos = n if end == -1 else end + 1
            continue
        if c == '"':
            pos += 1
            while pos < n:
                if chunk[pos] == "\\" and pos + 1 < n:
                    pos += 2
                    continue
                if chunk[pos] == '"':
                    pos += 1
                    break
                pos += 1
            continue
        if c == "{":
            stack.append(pos)
            pos += 1
            continue
        if c == "}":
            if stack:
                stack.pop()
            pos += 1
            continue
        if c == "%":
            m = _ARITH_CONST.match(chunk, pos)
            if m:
                result.append(
                    _ScopedConst(
                        pos=pos,
                        block_key=tuple(stack),
                        name=m.group(1),
                        value=int(m.group(2)),
                    )
                )
                pos = m.end()
                continue
        pos += 1
    return result


def _consts_in_scope(
    scoped_consts: list[_ScopedConst],
    op_pos: int,
    op_block_key: tuple[int, ...],
) -> dict[str, int]:
    """Return SSA constant bindings visible at (op_pos, op_block_key).

    Only constants defined earlier in the same or an enclosing block are
    visible; inner scopes shadow outer scopes of the same name.
    """
    visible: dict[str, tuple[int, int, int]] = {}  # name -> (depth, pos, value)
    for sc in scoped_consts:
        if sc.pos >= op_pos:
            continue
        depth = len(sc.block_key)
        if depth <= len(op_block_key) and op_block_key[:depth] == sc.block_key:
            prev = visible.get(sc.name)
            if prev is None or (depth, sc.pos) > (prev[0], prev[1]):
                visible[sc.name] = (depth, sc.pos, sc.value)
    return {name: val for name, (_, _, val) in visible.items()}


def _resolve_int(val: str, consts: dict[str, int]) -> Optional[int]:
    val = val.strip()
    try:
        return int(val)
    except ValueError:
        ssa_name = val.split(":", 1)[0].strip()
        return consts.get(ssa_name)


# ---------------------------------------------------------------------------
# Offset computation:  offset = Σ o_i * t_i
# ---------------------------------------------------------------------------


def _compute_offset(
    offsets: list[str], strides: list[str], consts: dict[str, int]
) -> tuple[Optional[int], Optional[str]]:
    total = 0
    for o_s, t_s in zip(offsets, strides):
        o = _resolve_int(o_s, consts)
        if o is None:
            return None, f"SSA offset {o_s.strip()!r} not from arith.constant"
        if o == 0:
            continue
        t = _resolve_int(t_s, consts)
        if t is None:
            return None, f"SSA stride {t_s.strip()!r} not from arith.constant"
        total += o * t
    return total, None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class MemcpyOp:
    start: int
    end: int
    line: int
    mem_name: str
    offsets: list[str]
    sizes: list[str]
    strides: list[str]
    packet_operand: Optional[tuple[str, str]]
    attrs: dict[str, str]
    memref_type: str
    block_key: tuple


@dataclass
class WaitOp:
    start: int
    end: int
    line: int
    symbol: str
    block_key: tuple


_S2MM_DIR = 0
_MM2S_DIR = 1


@dataclass(frozen=True)
class _ShimAllocInfo:
    col: Optional[int]
    row: Optional[int]
    direction: str
    channel: int


@dataclass(frozen=True)
class _NpuSyncInfo:
    column: Optional[int]
    row: Optional[int]
    direction: Optional[int]
    channel: Optional[int]
    column_num: Optional[int]
    row_num: Optional[int]


@dataclass
class ExistingSyncOp:
    start: int
    end: int
    line: int
    block_key: tuple
    npu_sync: Optional[_NpuSyncInfo] = None


@dataclass
class Finding:
    line: int
    op: str
    reason: str


# ---------------------------------------------------------------------------
# Op parsers
# ---------------------------------------------------------------------------

_MEMCPY_PAT = re.compile(r"aiex\.npu\.dma_memcpy_nd\b")
_WAIT_PAT = re.compile(r"aiex\.npu\.dma_wait\b")
_EXISTING_AWAIT_PAT = re.compile(r"aiex\.dma_await_task\b")
_NPU_SYNC_PAT = re.compile(r"aiex\.npu\.sync\b")
_QUOTED_MEMCPY = re.compile(r'"aiex\.npu\.dma_memcpy_nd"')
_CHECK_LINE_OPS = re.compile(r"//\s*CHECK[^\n]*(?:dma_memcpy_nd|dma_wait)")

# Matches expected-* annotation lines, capturing the optional anchor.
# Group 1: anchor string, one of:  +N  -N  above  below  <bare-number>  absent
_EXPECTED_ANNOT_PAT = re.compile(
    r"//\s*expected-(?:error|warning|note|remark)" r"(?:\s*@([+-]?\d+|above|below))?"
)


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _parse_expected_annotations(
    chunk: str,
) -> list[tuple[int, int, bool]]:
    """Return (annot_line, target_line, is_absolute) for every expected-* comment.

    Anchors:
      none      → target == annot_line  (MLIR --verify-diagnostics: same line)
      @+N       → target == annot_line + N
      @-N       → target == annot_line - N
      @below    → target == annot_line + 1
      @above    → target == annot_line - 1
      @<number> → target == <number>; is_absolute = True
    Annotations inside string literals are skipped.
    """
    result: list[tuple[int, int, bool]] = []
    for m in _EXPECTED_ANNOT_PAT.finditer(chunk):
        # Skip if this match is not inside a // comment (e.g. inside a string).
        line_start = chunk.rfind("\n", 0, m.start()) + 1
        prefix = chunk[line_start : m.start()]
        if '"' in prefix:
            continue

        annot_line = _line_of(chunk, m.start())
        anchor = m.group(1)  # may be None

        if anchor is None:
            # No explicit anchor: targets the same line as the annotation.
            result.append((annot_line, annot_line, False))
        elif anchor == "below":
            result.append((annot_line, annot_line + 1, False))
        elif anchor == "above":
            result.append((annot_line, annot_line - 1, False))
        elif anchor.startswith("+"):
            result.append((annot_line, annot_line + int(anchor[1:]), False))
        elif anchor.startswith("-"):
            result.append((annot_line, annot_line - int(anchor[1:]), False))
        else:
            # Bare integer: absolute line number.
            result.append((annot_line, int(anchor), True))
    return result


def _parse_memcpy(
    chunk: str, pos: int
) -> tuple[int, Optional[MemcpyOp], Optional[str]]:
    orig_pos = pos
    pos += len("aiex.npu.dma_memcpy_nd")
    pos = _skip_ws(chunk, pos)
    if pos >= len(chunk) or chunk[pos] != "(":
        return pos, None, "unparseable: expected '('"

    p = _skip_ws(chunk, pos + 1)
    mm = re.match(r"(%[A-Za-z0-9_$.]+)", chunk[p:])
    if not mm:
        return _balance(chunk, pos, "("), None, "unparseable: expected SSA memref name"
    mem_name = mm.group(1)
    p += len(mem_name)

    try:
        p, offsets = _parse_bracket_list(chunk, p)
        p, sizes = _parse_bracket_list(chunk, p)
        p, strides = _parse_bracket_list(chunk, p)
    except ValueError as e:
        return p, None, f"unparseable: {e}"

    p, packet_op = _parse_packet_operand(chunk, p)
    p = _skip_ws(chunk, p)
    if p >= len(chunk) or chunk[p] != ")":
        return p, None, "unparseable: expected ')'"
    p += 1

    p = _skip_ws(chunk, p)
    p, attrs = _parse_attr_dict(chunk, p)

    p = _skip_ws(chunk, p)
    if p >= len(chunk) or chunk[p] != ":":
        return p, None, "unparseable: expected ':' before memref type"
    p += 1
    p = _skip_ws(chunk, p)
    try:
        p, memref_type = _parse_memref_type(chunk, p)
    except ValueError as e:
        return p, None, f"unparseable: {e}"

    bk = _block_key_at(chunk, orig_pos)
    return (
        p,
        MemcpyOp(
            start=orig_pos,
            end=p,
            line=_line_of(chunk, orig_pos),
            mem_name=mem_name,
            offsets=offsets,
            sizes=sizes,
            strides=strides,
            packet_operand=packet_op,
            attrs=attrs,
            memref_type=memref_type,
            block_key=bk,
        ),
        None,
    )


def _parse_wait(chunk: str, pos: int) -> tuple[int, Optional[WaitOp], Optional[str]]:
    orig_pos = pos
    pos += len("aiex.npu.dma_wait")
    pos = _skip_ws(chunk, pos)
    pos, attrs = _parse_attr_dict(chunk, pos)
    sym = attrs.get("symbol", "").strip()
    if not sym:
        return pos, None, "unparseable: dma_wait missing symbol"
    bk = _block_key_at(chunk, orig_pos)
    return (
        pos,
        WaitOp(
            start=orig_pos,
            end=pos,
            line=_line_of(chunk, orig_pos),
            symbol=sym,
            block_key=bk,
        ),
        None,
    )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _in_forbidden_region(chunk: str, block_key: tuple) -> Optional[str]:
    """Return reason if any enclosing brace belongs to scf.if or aiex.configure."""
    for brace_pos in block_key:
        snip = _containing_op_names(chunk, brace_pos)
        if re.search(r"\bscf\.if\b", snip):
            return "inside scf.if region"
        if re.search(r"\baiex\.configure\b", snip):
            return "inside aiex.configure region"
    return None


_SHIM_ALLOC_PAT = re.compile(r"aie\.shim_dma_allocation\s+(@[A-Za-z0-9_$.]+)")
# Additional declaration types that implicitly create or name a DMA channel:
# objectFifo, route_endpoint (pre-placement logical endpoints).
_OBJECTFIFO_DECL_PAT = re.compile(r"aie\.objectfifo\s+(@[A-Za-z0-9_$.]+)")
_ROUTE_ENDPOINT_PAT = re.compile(r"aie\.route_endpoint\s+(@[A-Za-z0-9_$.]+)")
# shareable_with = [@a, @b, ...] lists logical allocation names.
_SHAREABLE_WITH_PAT = re.compile(r"aie\.shareable_with\s*=\s*\[([^\]]*)\]")
_SYM_IN_LIST_PAT = re.compile(r"@[A-Za-z0-9_$.]+")

_RUNTIME_SEQ_PAT = re.compile(r"\baie\.runtime_sequence\b")
_AIE_DEVICE_PAT = re.compile(r"\baie\.device\s*\(")
_TILE_DEF_PAT = re.compile(
    r"(%[A-Za-z0-9_$.]+)\s*=\s*aie\.tile\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)"
)
_SHIM_ALLOC_DETAIL_PAT = re.compile(
    r"\baie\.shim_dma_allocation\s+(@[A-Za-z0-9_$.]+)\s*\(\s*"
    r"(%[A-Za-z0-9_$.]+)\s*,\s*([A-Za-z0-9_]+)\s*,\s*(-?\d+)\b"
)


def _strip_line_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text).strip()


def _parse_sync_attr_int(val: Optional[str], *, is_dir: bool = False) -> Optional[int]:
    if val is None:
        return None
    tok = _strip_line_comments(val).split(":", 1)[0].strip()
    if not tok:
        return None
    if is_dir:
        if tok == "S2MM":
            return _S2MM_DIR
        if tok == "MM2S":
            return _MM2S_DIR
    try:
        return int(tok)
    except ValueError:
        return None


def _collect_shim_allocs(body: str) -> dict[str, _ShimAllocInfo]:
    """Parse aie.tile and aie.shim_dma_allocation ops in a device body.

    Skips // comments and string literals.
    """
    tiles: dict[str, tuple[int, int]] = {}
    raw_allocs: list[tuple[str, str, str, int]] = []
    pos = 0
    n = len(body)
    while pos < n:
        c = body[pos]
        if c == "/" and pos + 1 < n and body[pos + 1] == "/":
            end = body.find("\n", pos)
            pos = n if end == -1 else end + 1
            continue
        if c == '"':
            pos += 1
            while pos < n:
                if body[pos] == "\\" and pos + 1 < n:
                    pos += 2
                    continue
                if body[pos] == '"':
                    pos += 1
                    break
                pos += 1
            continue
        if c == "%":
            tm = _TILE_DEF_PAT.match(body, pos)
            if tm:
                tiles[tm.group(1)] = (int(tm.group(2)), int(tm.group(3)))
                pos = tm.end()
                continue
        elif c == "a":
            am = _SHIM_ALLOC_DETAIL_PAT.match(body, pos)
            if am:
                raw_allocs.append(
                    (am.group(1), am.group(2), am.group(3), int(am.group(4)))
                )
                pos = am.end()
                continue
        pos += 1

    allocs: dict[str, _ShimAllocInfo] = {}
    for sym, tile_ssa, direction, channel in raw_allocs:
        coords = tiles.get(tile_ssa)
        allocs[sym] = _ShimAllocInfo(
            col=coords[0] if coords is not None else None,
            row=coords[1] if coords is not None else None,
            direction=direction,
            channel=channel,
        )
    return allocs


def _enclosing_runtime_sequence_brace(chunk: str, block_key: tuple) -> Optional[int]:
    """Return opening-brace offset of the innermost enclosing aie.runtime_sequence."""
    for brace_pos in reversed(block_key):
        snip = _containing_op_names(chunk, brace_pos)
        if _RUNTIME_SEQ_PAT.search(snip):
            return brace_pos
    return None


def _sync_matches_s2mm_alloc(sync: _NpuSyncInfo, alloc: _ShimAllocInfo) -> bool:
    """Return True if an aiex.npu.sync may wait on an S2MM shim allocation.

    Returns False when known direction, channel, column, or row bounds prove the
    sync targets a different channel/tile/direction.  Unknown/dynamic fields
    match conservatively unless another field disproves the match.
    """
    if sync.direction is not None and sync.direction != _S2MM_DIR:
        return False
    if sync.channel is not None and sync.channel != alloc.channel:
        return False
    if alloc.col is not None and sync.column is not None:
        if sync.column_num is not None:
            if not (sync.column <= alloc.col < sync.column + sync.column_num):
                return False
        elif alloc.col < sync.column:
            return False
    if alloc.row is not None and sync.row is not None:
        if sync.row_num is not None:
            if not (sync.row <= alloc.row < sync.row + sync.row_num):
                return False
        elif alloc.row < sync.row:
            return False
    return True


def _find_enclosing_device_body(chunk: str, op_start: int) -> Optional[tuple[int, int]]:
    """Return (body_open, body_end) for the innermost aie.device body that contains op_start.

    body_open is the position of the `{`; body_end is one past the closing `}`.
    Returns None if not inside any aie.device.
    """
    best: Optional[tuple[int, int]] = None
    for m in _AIE_DEVICE_PAT.finditer(chunk):
        # Verify it is not inside a comment.
        line_start = chunk.rfind("\n", 0, m.start()) + 1
        prefix = chunk[line_start : m.start()]
        if "//" in prefix:
            continue
        # Advance past the parenthesised argument and any other tokens to find '{'.
        # aie.device may have: (device_name) @sym_name {attr_dict} body_or {body}
        p = m.end() - 1  # position of '('
        p = _balance(chunk, p, "(")  # past the closing ')'
        # Scan forward skipping whitespace, symbol names (@...), and strings
        # to find the opening brace of the device body.
        body_open: Optional[int] = None
        while p < len(chunk):
            p = _skip_ws(chunk, p)
            if p >= len(chunk):
                break
            c = chunk[p]
            if c == "{":
                # This might be an attribute dict (e.g. {sym_name = "v"}) or the body.
                # We tentatively take the first '{' we find as the body open;
                # if the op is not inside it we keep looking.
                body_open = p
                break
            elif c == "@" or c == '"' or c == "(":
                # Symbol name, string, or nested parens; skip them.
                if c == "(":
                    p = _balance(chunk, p, "(")
                elif c == '"':
                    p += 1
                    while p < len(chunk):
                        if chunk[p] == "\\" and p + 1 < len(chunk):
                            p += 2
                            continue
                        if chunk[p] == '"':
                            p += 1
                            break
                        p += 1
                else:
                    # @identifier: skip word characters
                    p += 1
                    while p < len(chunk) and (chunk[p].isalnum() or chunk[p] in "_$."):
                        p += 1
            else:
                # Unexpected character; give up for this device.
                break
        if body_open is None:
            continue
        body_end = _balance(chunk, body_open, "{")
        if body_open < op_start < body_end:
            # This device encloses op_start; prefer the innermost (largest body_open).
            if best is None or body_open > best[0]:
                best = (body_open, body_end)
    return best


def _check_symbol_in_device(
    chunk: str, sym: str, op_start: int, block_key: tuple
) -> Optional[str]:
    """Refuse if sym is declared in a sibling device (cross-device reference).

    Returns a reason string on failure, None if OK.
    """
    bounds = _find_enclosing_device_body(chunk, op_start)
    if bounds is None:
        # Not inside an aie.device — skip check conservatively.
        return None

    dev_open, dev_end = bounds
    device_body = chunk[dev_open:dev_end]

    # Normalize namespaced symbol @outer::@inner → check @outer in the device body.
    outer_sym = sym.split("::")[0] if "::" in sym else sym

    def _sym_in_body(body: str, name: str) -> Optional[int]:
        """Return position of a non-comment declaration of name in body."""
        for pat in (
            _SHIM_ALLOC_PAT,
            _OBJECTFIFO_DECL_PAT,
            _ROUTE_ENDPOINT_PAT,
        ):
            for m in pat.finditer(body):
                if m.group(1) == name:
                    ls = body.rfind("\n", 0, m.start()) + 1
                    if "//" not in body[ls : m.start()]:
                        return m.start()
        # Check shareable_with = [@a, @b, ...] lists.
        for m in _SHAREABLE_WITH_PAT.finditer(body):
            ls = body.rfind("\n", 0, m.start()) + 1
            if "//" in body[ls : m.start()]:
                continue
            for sm in _SYM_IN_LIST_PAT.finditer(m.group(1)):
                if sm.group(0) == name:
                    return m.start()
        return None

    alloc_pos_in_body = _sym_in_body(device_body, outer_sym)

    if alloc_pos_in_body is None:
        # Symbol not found in this device via any known declaration type.
        # Only refuse if it IS explicitly declared in a DIFFERENT (sibling) device,
        # indicating a genuine cross-device reference.  If not found anywhere, allow
        # conservatively (it may be created by a placement/allocation pass).
        for m2 in _AIE_DEVICE_PAT.finditer(chunk):
            ls2 = chunk.rfind("\n", 0, m2.start()) + 1
            if "//" in chunk[ls2 : m2.start()]:
                continue
            # Find this device's body opening brace.
            p2 = m2.end() - 1
            p2 = _balance(chunk, p2, "(")
            while p2 < len(chunk):
                p2 = _skip_ws(chunk, p2)
                if p2 >= len(chunk):
                    break
                c2 = chunk[p2]
                if c2 == "{":
                    break
                elif c2 == "@" or c2 == '"' or c2 == "(":
                    if c2 == "(":
                        p2 = _balance(chunk, p2, "(")
                    elif c2 == '"':
                        p2 += 1
                        while p2 < len(chunk):
                            if chunk[p2] == "\\" and p2 + 1 < len(chunk):
                                p2 += 2
                                continue
                            if chunk[p2] == '"':
                                p2 += 1
                                break
                            p2 += 1
                    else:
                        p2 += 1
                        while p2 < len(chunk) and (
                            chunk[p2].isalnum() or chunk[p2] in "_$."
                        ):
                            p2 += 1
                else:
                    break
            if p2 >= len(chunk) or chunk[p2] != "{":
                continue
            sibling_body_open = p2
            sibling_body_end = _balance(chunk, sibling_body_open, "{")
            if not (sibling_body_open < op_start < sibling_body_end):
                # This is a sibling (different) device; check if sym is there.
                sibling_body = chunk[sibling_body_open:sibling_body_end]
                if _sym_in_body(sibling_body, outer_sym) is not None:
                    return (
                        f"symbol {outer_sym} defined outside the enclosing "
                        "aie.device (cross-device reference)"
                    )
        # Not found in any sibling device either; allow conservatively.
        return None

    return None


def _in_scf_for(chunk: str, block_key: tuple) -> bool:
    for brace_pos in block_key:
        snip = _containing_op_names(chunk, brace_pos)
        if re.search(r"\bscf\.for\b", snip):
            return True
    return False


def _check_zero_pads(attrs: dict[str, str]) -> Optional[str]:
    for k in [
        "d0_zero_before",
        "d1_zero_before",
        "d2_zero_before",
        "d0_zero_after",
        "d1_zero_after",
        "d2_zero_after",
    ]:
        if k not in attrs:
            continue
        v = attrs[k].strip()
        try:
            if int(v.split(":")[0].strip()) != 0:
                return f"nonzero {k} = {v}"
        except ValueError:
            return f"non-constant {k} = {v}"
    return None


# ---------------------------------------------------------------------------
# Output builder
# ---------------------------------------------------------------------------

_BD_PASSTHROUGH = [
    "burst_length",
    "axcache",
    "offset_parameter",
    "length_parameter",
    "length_unit",
    "length_core_encoded",
]
# npu.dma_memcpy_nd uses I64 for these; aie.dma_bd uses I32.
_I64_TO_I32_ATTRS = {"burst_length", "axcache", "length_unit"}


def _build_dma_bd(
    op: MemcpyOp,
    offset: int,
    drop_bd_ids: bool,
    indent: str,
    consts: dict[str, int],
) -> str:
    sizes = op.sizes  # [s3, s2, s1, s0] outermost first
    strides = op.strides

    s0 = sizes[3].strip()
    s1 = sizes[2].strip()
    s2 = sizes[1].strip()
    s3 = sizes[0].strip()
    t0 = strides[3].strip()
    s0_val = _resolve_int(s0, consts)
    s1_val = _resolve_int(s1, consts)
    s2_val = _resolve_int(s2, consts)
    s3_val = _resolve_int(s3, consts)
    t0_val = _resolve_int(t0, consts)
    t3_val = _resolve_int(strides[0], consts)  # None only if SSA (validation guards)

    # Only simplify to 1-D `len = <const>` when s0 resolves to a compile-time
    # integer.  An unresolved SSA s0 in dma_memcpy_nd defaults to i64 (or has an
    # explicit non-i32 type such as index), whereas `aie.dma_bd` `len = %v`
    # defaults to i32; falling through to `sizes = [1, 1, s0]` preserves the
    # exact TypedDynamicIndexList typing.
    simplified = (
        s3_val == 1
        and s2_val == 1
        and s1_val == 1
        and t0_val == 1
        and s0_val is not None
    )

    if simplified:
        len_str: Optional[str] = str(s0_val)
        sizes_str = ""
        strides_str = ""
    elif t3_val is not None and t3_val != 0:
        # Outer stride is non-zero: encode all 4 dimensions so the hardware
        # uses the iteration_size / iteration_stride fields (AIEDMATasksToNPU
        # maps sizes[0] to iteration_size).  len covers only the inner 3 dims.
        if s0_val is not None and s1_val is not None and s2_val is not None:
            len_str = str(s0_val * s1_val * s2_val)
        else:
            len_str = None
        sizes_str = f" sizes = [{s3}, {s2}, {s1}, {s0}]"
        strides_str = (
            f" strides = [{strides[0].strip()}, {strides[1].strip()},"
            f" {strides[2].strip()}, {t0}]"
        )
    else:
        if s0_val is not None and s1_val is not None and s2_val is not None:
            len_str = str(s0_val * s1_val * s2_val)
        else:
            len_str = None
        # Outer stride is 0 (or s3==1): encode inner-3 dims and rely on the
        # task-level repeat_count to run the BD s3 times.
        sizes_str = f" sizes = [{s2}, {s1}, {s0}]"
        strides_str = f" strides = [{strides[1].strip()}, {strides[2].strip()}, {t0}]"

    # bd_id
    bd_attrs: list[str] = []
    id_val = op.attrs.get("id", "").strip()
    if id_val and not drop_bd_ids:
        id_num = id_val.split(":")[0].strip()
        bd_attrs.append(f"bd_id = {id_num} : i32")

    # packet
    pkt_info: Optional[tuple[str, str]] = None
    if op.packet_operand is not None:
        pkt_info = op.packet_operand
    elif "packet" in op.attrs:
        raw = op.attrs["packet"].strip()
        m_id = re.search(r"pkt_id\s*=\s*(\d+)", raw)
        m_ty = re.search(r"pkt_type\s*=\s*(\d+)", raw)
        pkt_info = (m_id.group(1) if m_id else "0", m_ty.group(1) if m_ty else "0")

    if pkt_info is not None:
        pid, pty = pkt_info
        try:
            pty_int = int(pty)
        except ValueError:
            pty_int = 0
        if pty_int != 0:
            bd_attrs.append(
                f"packet = #aie.packet_info<pkt_type = {pty}, pkt_id = {pid}>"
            )
        else:
            bd_attrs.append(f"packet = #aie.packet_info<pkt_id = {pid}>")

    for attr in _BD_PASSTHROUGH:
        if attr not in op.attrs:
            continue
        v = op.attrs[attr]
        if v and attr in _I64_TO_I32_ATTRS:
            # npu.dma_memcpy_nd uses i64; aie.dma_bd uses i32.
            v = re.sub(r":\s*i64\b", ": i32", v)
        bd_attrs.append(f"{attr} = {v}" if v else attr)

    bd_attrs_str = (" {" + ", ".join(bd_attrs) + "}") if bd_attrs else ""
    len_part = f" len = {len_str}" if len_str is not None else ""

    return (
        f"{indent}  aie.dma_bd({op.mem_name} : {op.memref_type}"
        f" offset = {offset}{len_part}{sizes_str}{strides_str})"
        f"{bd_attrs_str}"
    )


def _build_configure_block(
    op: MemcpyOp,
    task_name: str,
    issue_token: bool,
    repeat_count: int,
    drop_bd_ids: bool,
    offset: int,
    indent: str,
    consts: dict[str, int],
) -> str:
    # NOTE: `indent` is for continuation lines only; the first line has no
    # leading indent because the original op's leading whitespace is already
    # in the surrounding text before op.start.
    sym = op.attrs.get("metadata", "").strip()
    bd_line = _build_dma_bd(op, offset, drop_bd_ids, indent, consts)

    task_attrs: list[str] = []
    if issue_token:
        task_attrs.append("issue_token = true")
    if repeat_count > 0:
        task_attrs.append(f"repeat_count = {repeat_count} : i32")
    attrs_str = (" {" + ", ".join(task_attrs) + "}") if task_attrs else ""

    return "\n".join(
        [
            f"{task_name} = aiex.dma_configure_task_for {sym} {{",
            bd_line,
            f"{indent}  aie.end",
            f"{indent}}}{attrs_str}",
            f"{indent}aiex.dma_start_task({task_name})",
        ]
    )


# ---------------------------------------------------------------------------
# Chunk-level migration
# ---------------------------------------------------------------------------


@dataclass
class ChunkResult:
    text: str
    findings: list[Finding]
    migrated_count: int


def _migrate_chunk(chunk: str, drop_bd_ids: bool) -> ChunkResult:
    findings: list[Finding] = []

    if _QUOTED_MEMCPY.search(chunk):
        findings.append(
            Finding(1, "chunk", "generic quoted form of dma_memcpy_nd present")
        )
        return ChunkResult(chunk, findings, 0)

    if _CHECK_LINE_OPS.search(chunk):
        findings.append(
            Finding(1, "chunk", "CHECK comment references dma_memcpy_nd or dma_wait")
        )
        return ChunkResult(chunk, findings, 0)

    # Parse expected-* annotations once; used for per-op and whole-chunk checks.
    annotations = _parse_expected_annotations(chunk)
    annot_target_lines: set[int] = {t for (_, t, _) in annotations}

    # Symbols already in dma_configure_task_for/dma_configure_task (skip comments).
    existing_task_syms: set[str] = set()
    for _m in re.finditer(
        r"aiex\.dma_configure_task(?:_for)?\s+(@[A-Za-z0-9_$.]+)", chunk
    ):
        # Only count if this match is not inside a // comment.
        line_start = chunk.rfind("\n", 0, _m.start()) + 1
        prefix = chunk[line_start : _m.start()]
        if "//" not in prefix:
            existing_task_syms.add(_m.group(1))

    scoped_consts = _collect_arith_consts(chunk)
    existing_names: set[str] = set(re.findall(r"%[A-Za-z0-9_$.]+", chunk))

    # Scan for all ops in document order, skipping comments and strings.
    memcpy_ops: list[MemcpyOp] = []
    wait_ops: list[WaitOp] = []
    existing_syncs: list[ExistingSyncOp] = []

    pos = 0
    n = len(chunk)
    while pos < n:
        c = chunk[pos]
        if c == "/" and pos + 1 < n and chunk[pos + 1] == "/":
            end = chunk.find("\n", pos)
            pos = n if end == -1 else end + 1
            continue
        if c == '"':
            i = pos + 1
            while i < n:
                if chunk[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if chunk[i] == '"':
                    break
                i += 1
            pos = i + 1
            continue

        mm = _MEMCPY_PAT.match(chunk, pos)
        if mm:
            end, op, reason = _parse_memcpy(chunk, pos)
            if reason:
                findings.append(Finding(_line_of(chunk, pos), "memcpy", reason))
            elif op is not None:
                memcpy_ops.append(op)
            pos = max(end, pos + 1)
            continue

        wm = _WAIT_PAT.match(chunk, pos)
        if wm:
            end, op, reason = _parse_wait(chunk, pos)
            if reason:
                findings.append(Finding(_line_of(chunk, pos), "wait", reason))
            elif op is not None:
                wait_ops.append(op)
            pos = max(end, pos + 1)
            continue

        em = _EXISTING_AWAIT_PAT.match(chunk, pos)
        if em:
            p_ea = _skip_ws(chunk, em.end())
            if p_ea < n and chunk[p_ea] == "(":
                end = _balance(chunk, p_ea, "(")
                existing_syncs.append(
                    ExistingSyncOp(
                        start=pos,
                        end=end,
                        line=_line_of(chunk, pos),
                        block_key=_block_key_at(chunk, pos),
                    )
                )
                pos = max(end, pos + 1)
                continue

        sm = _NPU_SYNC_PAT.match(chunk, pos)
        if sm:
            p_sy = _skip_ws(chunk, sm.end())
            end_sy: Optional[int] = None
            sync_bk = _block_key_at(chunk, pos)
            sync_info: Optional[_NpuSyncInfo] = None
            if p_sy < n and chunk[p_sy] == "(":
                paren_end = _balance(chunk, p_sy, "(")
                inner = chunk[p_sy + 1 : paren_end - 1]
                args = [
                    _strip_line_comments(a) for a in _split_at_top_level(inner, ",")
                ]
                if len(args) == 6:
                    sync_consts = _consts_in_scope(scoped_consts, pos, sync_bk)
                    sync_info = _NpuSyncInfo(
                        column=_resolve_int(args[0], sync_consts),
                        row=_resolve_int(args[1], sync_consts),
                        direction=_resolve_int(args[2], sync_consts),
                        channel=_resolve_int(args[3], sync_consts),
                        column_num=_resolve_int(args[4], sync_consts),
                        row_num=_resolve_int(args[5], sync_consts),
                    )
                else:
                    sync_info = _NpuSyncInfo(None, None, None, None, None, None)
                p_sy = _skip_ws(chunk, paren_end)
                if p_sy < n and chunk[p_sy] == "{":
                    p_sy = _balance(chunk, p_sy, "{")
                    p_sy = _skip_ws(chunk, p_sy)
                if p_sy < n and chunk[p_sy] == ":":
                    p_sy += 1
                    m_ty = re.match(
                        r"\s*[A-Za-z0-9_$.]+(?:\s*,\s*[A-Za-z0-9_$.]+)*",
                        chunk[p_sy:],
                    )
                    if m_ty:
                        p_sy += m_ty.end()
                end_sy = p_sy
            elif p_sy < n and chunk[p_sy] == "{":
                end_sy, sync_attrs = _parse_attr_dict(chunk, p_sy)
                sync_info = _NpuSyncInfo(
                    column=_parse_sync_attr_int(sync_attrs.get("column")),
                    row=_parse_sync_attr_int(sync_attrs.get("row")),
                    direction=_parse_sync_attr_int(
                        sync_attrs.get("direction"), is_dir=True
                    ),
                    channel=_parse_sync_attr_int(sync_attrs.get("channel")),
                    column_num=_parse_sync_attr_int(sync_attrs.get("column_num")),
                    row_num=_parse_sync_attr_int(sync_attrs.get("row_num")),
                )
            if end_sy is not None:
                existing_syncs.append(
                    ExistingSyncOp(
                        start=pos,
                        end=end_sy,
                        line=_line_of(chunk, pos),
                        block_key=sync_bk,
                        npu_sync=sync_info,
                    )
                )
                pos = max(end_sy, pos + 1)
                continue

        pos += 1

    # Per-op validation.
    refused_memcpy: set[int] = set()  # MemcpyOp.start
    refused_syms: set[str] = set()  # symbols where any memcpy was refused
    op_consts_map: dict[int, dict[str, int]] = {}  # MemcpyOp.start -> scoped consts

    def refuse_memcpy(op: MemcpyOp, reason: str) -> None:
        if op.start not in refused_memcpy:
            findings.append(Finding(op.line, "memcpy", reason))
            refused_memcpy.add(op.start)
        sym = op.attrs.get("metadata", "").strip()
        if sym:
            refused_syms.add(sym)

    for op in memcpy_ops:
        consts = _consts_in_scope(scoped_consts, op.start, op.block_key)
        op_consts_map[op.start] = consts
        # Refuse if any expected-* annotation directly targets this op's line.
        if op.line in annot_target_lines:
            refuse_memcpy(op, "expected-* annotation targets this op")
            continue
        sym = op.attrs.get("metadata", "").strip()
        if not sym:
            refuse_memcpy(op, "missing metadata attr")
            continue
        if sym in existing_task_syms:
            refuse_memcpy(op, f"symbol {sym} already in dma_configure_task")
            continue
        # Refuse if the allocation is declared in a different (sibling) device.
        sym_reason = _check_symbol_in_device(chunk, sym, op.start, op.block_key)
        if sym_reason:
            refuse_memcpy(op, sym_reason)
            continue
        reason = _in_forbidden_region(chunk, op.block_key)
        if reason:
            refuse_memcpy(op, reason)
            continue
        if len(op.offsets) != 4 or len(op.sizes) != 4 or len(op.strides) != 4:
            refuse_memcpy(op, "offsets/sizes/strides must have 4 elements")
            continue
        pad_reason = _check_zero_pads(op.attrs)
        if pad_reason:
            refuse_memcpy(op, pad_reason)
            continue
        # s3 must be a constant for repeat_count / 4-D iteration.
        s3_val = _resolve_int(op.sizes[0], consts)
        if s3_val is None:
            refuse_memcpy(
                op,
                f"SSA outer size {op.sizes[0].strip()!r}: cannot compute repeat_count",
            )
            continue
        # When s3 > 1 and the outer stride t3 is non-zero the BD uses the
        # hardware iteration fields (sizes[0]/strides[0] in aie.dma_bd).
        # We must resolve t3 to know which encoding to use; refuse if it is SSA.
        if s3_val > 1:
            t3_val = _resolve_int(op.strides[0], consts)
            if t3_val is None:
                refuse_memcpy(
                    op,
                    f"SSA outer stride {op.strides[0].strip()!r} with outer size"
                    f" {s3_val}: cannot determine whether to use BD iteration fields",
                )
                continue
        _, off_reason = _compute_offset(op.offsets, op.strides, consts)
        if off_reason:
            refuse_memcpy(op, off_reason)
            continue
        # pinned id inside scf.for.
        if op.attrs.get("id", "").strip() and _in_scf_for(chunk, op.block_key):
            refuse_memcpy(op, "pinned bd_id inside scf.for")
            continue

    # refused_syms may cause wait-side refusals — handled in two-pass below.

    # Two-pass wait pairing.
    # pending: (block_key, sym) -> list[MemcpyOp] in arrival order
    # awaited: set of MemcpyOp.start (the LAST in a pending group when wait fires)
    # wait_to_freed_early: wait.start -> list[MemcpyOp.start] (earlier tasks
    #   cleared by a wait; freed right after the paired dma_await_task)
    # wait_to_task: wait.start -> MemcpyOp.start (which task a wait pairs with)

    pending: dict[tuple, list[MemcpyOp]] = defaultdict(list)
    awaited: set[int] = set()
    wait_to_freed_early: dict[int, list[int]] = defaultdict(list)
    wait_to_task: dict[int, int] = {}  # wait.start -> memcpy.start
    refused_waits: set[int] = set()

    all_ops = sorted(
        [(op.start, "memcpy", op) for op in memcpy_ops]
        + [(op.start, "wait", op) for op in wait_ops],
        key=lambda x: x[0],
    )

    for _, kind, op in all_ops:
        if isinstance(op, MemcpyOp):
            if op.start in refused_memcpy:
                continue
            sym = op.attrs.get("metadata", "").strip()
            if sym in refused_syms:
                continue
            pending[(op.block_key, sym)].append(op)
        else:
            assert isinstance(op, WaitOp)
            sym = op.symbol
            if sym in refused_syms:
                # Leave the wait untouched.
                refused_waits.add(op.start)
                continue
            # Refuse if an expected-* annotation directly targets this wait's line;
            # also retroactively refuse any pending memcpy for the same symbol.
            if op.line in annot_target_lines:
                findings.append(
                    Finding(
                        op.line, "wait", "expected-* annotation targets this wait op"
                    )
                )
                refused_waits.add(op.start)
                refused_syms.add(sym)
                for m in memcpy_ops:
                    if m.attrs.get("metadata", "").strip() == sym:
                        if m.start not in refused_memcpy:
                            findings.append(
                                Finding(
                                    m.line,
                                    "memcpy",
                                    "paired wait has expected-* annotation",
                                )
                            )
                            refused_memcpy.add(m.start)
                continue
            key = (op.block_key, sym)
            if key not in pending or not pending[key]:
                # Check whether any valid memcpy exists for this sym (maybe in different block).
                valid_memcpys_for_sym = [
                    m
                    for m in memcpy_ops
                    if m.attrs.get("metadata", "").strip() == sym
                    and m.start not in refused_memcpy
                ]
                if valid_memcpys_for_sym:
                    reason = (
                        f"dma_wait for {sym} is in a different block from its memcpy"
                    )
                else:
                    reason = (
                        f"dma_wait for {sym} with no preceding memcpy in this block"
                    )
                findings.append(Finding(op.line, "wait", reason))
                refused_waits.add(op.start)
                refused_syms.add(sym)
                # retroactively refuse any pending memcpy for this sym (other blocks).
                for m in memcpy_ops:
                    if m.attrs.get("metadata", "").strip() == sym:
                        refused_memcpy.add(m.start)
                continue
            tasks = pending.pop(key)
            # Most recent (last) is awaited; earlier ones are freed right after
            # the paired dma_await_task completes.
            for t in tasks[:-1]:
                wait_to_freed_early[op.start].append(t.start)
            awaited.add(tasks[-1].start)
            wait_to_task[op.start] = tasks[-1].start

    # Identify migrated ops by block so never-waited tasks can defer their
    # dma_free_task until after the next synchronization point
    # (aiex.dma_await_task or aiex.npu.sync) in the same block — or, if no
    # later sync point exists in the block, after the last migrated DMA
    # statement in the same block.
    migrated_memcpys_by_block: dict[tuple, list[MemcpyOp]] = defaultdict(list)
    migrated_memcpy_starts: set[int] = set()
    for op in memcpy_ops:
        if op.start in refused_memcpy:
            continue
        sym = op.attrs.get("metadata", "").strip()
        if sym not in refused_syms:
            migrated_memcpys_by_block[op.block_key].append(op)
            migrated_memcpy_starts.add(op.start)

    migrated_waits_by_block: dict[tuple, list[WaitOp]] = defaultdict(list)
    for wop in wait_ops:
        if wop.start in refused_waits:
            continue
        paired_start = wait_to_task.get(wop.start)
        if paired_start is not None and paired_start in migrated_memcpy_starts:
            migrated_waits_by_block[wop.block_key].append(wop)

    existing_syncs_by_block: dict[tuple, list[ExistingSyncOp]] = defaultdict(list)
    for es in existing_syncs:
        existing_syncs_by_block[es.block_key].append(es)

    never_waited_ops: list[MemcpyOp] = []
    for tasks in pending.values():
        for t in tasks:
            if t.start in migrated_memcpy_starts:
                never_waited_ops.append(t)
    never_waited_ops.sort(key=lambda op: op.start)

    wait_to_never_waited: dict[int, list[int]] = defaultdict(list)
    existing_sync_to_never_waited: dict[int, list[int]] = defaultdict(list)
    memcpy_to_never_waited: dict[int, list[int]] = defaultdict(list)

    for t in never_waited_ops:
        # Prefer the next synchronization point (migrated dma_await_task,
        # pre-existing dma_await_task, or aiex.npu.sync) in the same block
        # after t so the DMA completes before its BD is freed and any later
        # explicit bd_id reuse across a sync point stays valid.
        next_wait: Optional[WaitOp] = None
        for wop in migrated_waits_by_block.get(t.block_key, []):
            if wop.start > t.start:
                next_wait = wop
                break
        next_existing: Optional[ExistingSyncOp] = None
        for es in existing_syncs_by_block.get(t.block_key, []):
            if es.start > t.start:
                next_existing = es
                break

        if next_wait is not None and (
            next_existing is None or next_wait.start < next_existing.start
        ):
            wait_to_never_waited[next_wait.start].append(t.start)
        elif next_existing is not None:
            existing_sync_to_never_waited[next_existing.start].append(t.start)
        else:
            # No sync point after t in this block: free after the last
            # migrated DMA statement in the same block.
            last_m = migrated_memcpys_by_block[t.block_key][-1]
            memcpy_to_never_waited[last_m.start].append(t.start)

    # Whole-chunk annotation safety check.
    # A memcpy rewrite (and any wait/sync that emits deferred dma_free_task
    # lines) expands 1 source line to multiple output lines, shifting all
    # subsequent line numbers.  Refuse the whole chunk if:
    #   (a) any expected-* annotation uses an absolute line anchor (@<number>), or
    #   (b) a relative annotation at line A targeting line T would have a
    #       line-shifting rewrite at line R strictly between A and T (the
    #       expansion would displace T in the output, breaking the annotation).
    line_shifting_lines: set[int] = set()
    for op in memcpy_ops:
        if op.start in migrated_memcpy_starts:
            line_shifting_lines.add(op.line)
    for wop in wait_ops:
        if wop.start in refused_waits:
            continue
        paired_start = wait_to_task.get(wop.start)
        if paired_start is None or paired_start not in migrated_memcpy_starts:
            continue
        if any(
            fs in migrated_memcpy_starts
            for fs in wait_to_freed_early.get(wop.start, [])
        ) or wait_to_never_waited.get(wop.start):
            line_shifting_lines.add(wop.line)
    for es in existing_syncs:
        if existing_sync_to_never_waited.get(es.start):
            line_shifting_lines.add(es.line)

    if line_shifting_lines and annotations:
        for annot_line, target_line, is_absolute in annotations:
            if is_absolute:
                findings.append(
                    Finding(
                        annot_line,
                        "chunk",
                        "absolute line anchor in expected-* annotation; "
                        "line shifts from memcpy rewrite would invalidate it",
                    )
                )
                return ChunkResult(chunk, findings, 0)
            lo = min(annot_line, target_line)
            hi = max(annot_line, target_line)
            for rline in line_shifting_lines:
                if lo < rline < hi:
                    findings.append(
                        Finding(
                            annot_line,
                            "chunk",
                            f"relative expected-* anchor spans across rewritten "
                            f"memcpy at line {rline}; line shifts would invalidate it",
                        )
                    )
                    return ChunkResult(chunk, findings, 0)

    # Generate task names.
    counter = [0]

    def new_task_name() -> str:
        while True:
            name = f"%mcpy_task_{counter[0]}"
            counter[0] += 1
            if name not in existing_names:
                existing_names.add(name)
                return name

    task_names: dict[int, str] = {}
    for op in memcpy_ops:
        if op.start not in refused_memcpy:
            sym = op.attrs.get("metadata", "").strip()
            if sym not in refused_syms:
                task_names[op.start] = new_task_name()

    # Build text replacements.
    replacements: list[tuple[int, int, str]] = []
    migrated_count = 0

    def _indent_of(pos: int) -> str:
        ls = chunk.rfind("\n", 0, pos)
        start = ls + 1 if ls != -1 else 0
        ind = []
        for ch in chunk[start:pos]:
            if ch in " \t":
                ind.append(ch)
            else:
                break
        return "".join(ind)

    # Index aiex.npu.sync ops by enclosing runtime_sequence (or block if outside
    # a runtime_sequence) and cache shim_dma_allocation metadata per enclosing
    # aie.device so S2MM memcpys followed by a matching raw aiex.npu.sync
    # preserve their implicit completion token (issue_token = true).
    def _seq_scope_key(block_key: tuple) -> tuple:
        seq_brace = _enclosing_runtime_sequence_brace(chunk, block_key)
        if seq_brace is not None:
            return ("seq", seq_brace)
        return ("blk", block_key)

    npu_syncs_by_scope: dict[tuple, list[ExistingSyncOp]] = defaultdict(list)
    for es in existing_syncs:
        if es.npu_sync is not None:
            npu_syncs_by_scope[_seq_scope_key(es.block_key)].append(es)

    device_alloc_cache: dict[Optional[tuple[int, int]], dict[str, _ShimAllocInfo]] = {}

    def _lookup_shim_alloc(op_start: int, sym: str) -> Optional[_ShimAllocInfo]:
        bounds = _find_enclosing_device_body(chunk, op_start)
        if bounds not in device_alloc_cache:
            body = chunk[bounds[0] : bounds[1]] if bounds is not None else chunk
            device_alloc_cache[bounds] = _collect_shim_allocs(body)
        return device_alloc_cache[bounds].get(sym)

    for op in memcpy_ops:
        if op.start in refused_memcpy:
            continue
        sym = op.attrs.get("metadata", "").strip()
        if sym in refused_syms:
            continue

        task_name = task_names[op.start]
        is_awaited = op.start in awaited
        consts = op_consts_map[op.start]

        issue_token_orig = (
            op.attrs.get("issue_token", "false").strip().lower() == "true"
        )
        s2mm_synced = False
        if not issue_token_orig and not is_awaited:
            alloc = _lookup_shim_alloc(op.start, sym)
            if alloc is not None and alloc.direction == "S2MM":
                for es in npu_syncs_by_scope.get(_seq_scope_key(op.block_key), []):
                    if (
                        es.start > op.start
                        and es.npu_sync is not None
                        and _sync_matches_s2mm_alloc(es.npu_sync, alloc)
                    ):
                        s2mm_synced = True
                        break
        issue_token = issue_token_orig or is_awaited or s2mm_synced

        s3_val = _resolve_int(op.sizes[0], consts)
        # "One push onto the task queue runs one iteration of a BD's iteration
        # dimension; only a push's repeat_count runs the rest."
        # (AIEDMATasksToNPU.cpp, rewriteSingleDMAConfigureTaskOp)
        # So repeat_count = s3-1 regardless of t3: for t3≠0 the 4-D BD encodes
        # the per-iteration stride in the hardware iteration fields; for t3==0
        # the 3-D BD leaves those fields zero and repeat_count drives all s3
        # pushes from the same base address.
        repeat_count = max(0, s3_val - 1) if s3_val is not None else 0

        offset, _ = _compute_offset(op.offsets, op.strides, consts)
        assert offset is not None

        indent = _indent_of(op.start)
        text = _build_configure_block(
            op,
            task_name,
            issue_token,
            repeat_count,
            drop_bd_ids,
            offset,
            indent,
            consts,
        )

        for f_start in memcpy_to_never_waited.get(op.start, []):
            if f_start in task_names:
                text += f"\n{indent}aiex.dma_free_task({task_names[f_start]})"
        # text replaces op.start..op.end; op.start already has indent before it.

        replacements.append((op.start, op.end, text))
        migrated_count += 1

    for op in wait_ops:
        if op.start in refused_waits:
            continue
        paired_start = wait_to_task.get(op.start)
        if paired_start is None:
            continue
        # paired_start may have been retroactively refused after pairing.
        if paired_start not in task_names:
            continue
        task_name = task_names[paired_start]
        wait_indent = _indent_of(op.start)
        text = f"aiex.dma_await_task({task_name})"
        for f_start in wait_to_freed_early.get(op.start, []):
            if f_start in task_names:
                text += f"\n{wait_indent}aiex.dma_free_task({task_names[f_start]})"
        for f_start in wait_to_never_waited.get(op.start, []):
            if f_start in task_names:
                text += f"\n{wait_indent}aiex.dma_free_task({task_names[f_start]})"
        replacements.append((op.start, op.end, text))

    for es in existing_syncs:
        deferred = existing_sync_to_never_waited.get(es.start, [])
        if not deferred:
            continue
        es_indent = _indent_of(es.start)
        insert_text = "".join(
            f"\n{es_indent}aiex.dma_free_task({task_names[f_start]})"
            for f_start in deferred
            if f_start in task_names
        )
        if insert_text:
            replacements.append((es.end, es.end, insert_text))

    # Apply replacements in forward order using offset tracking.
    replacements.sort(key=lambda r: r[0])
    result = chunk
    offset_adj = 0
    for start, end, repl in replacements:
        s = start + offset_adj
        e = end + offset_adj
        result = result[:s] + repl + result[e:]
        offset_adj += len(repl) - (end - start)

    return ChunkResult(result, findings, migrated_count)


# ---------------------------------------------------------------------------
# File-level migration
# ---------------------------------------------------------------------------


@dataclass
class FileResult:
    original: str
    migrated: str
    findings: list[Finding]
    migrated_count: int


def migrate_text(text: str, drop_bd_ids: bool = False) -> FileResult:
    chunks = _split_chunks(text)
    out_parts: list[str] = []
    all_findings: list[Finding] = []
    total_migrated = 0

    for chunk_offset, chunk_text in chunks:
        cr = _migrate_chunk(chunk_text, drop_bd_ids)
        out_parts.append(cr.text)
        base_line = text[:chunk_offset].count("\n")
        for f in cr.findings:
            all_findings.append(Finding(base_line + f.line, f.op, f.reason))
        total_migrated += cr.migrated_count

    return FileResult(
        original=text,
        migrated="".join(out_parts),
        findings=all_findings,
        migrated_count=total_migrated,
    )


def migrate_file(path: str, drop_bd_ids: bool = False) -> FileResult:
    # newline="" preserves the file's original line endings (important on Windows).
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    return migrate_text(text, drop_bd_ids=drop_bd_ids)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _collect_paths(paths: list[str]) -> list[str]:
    result: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fname in sorted(files):
                    if fname.endswith(".mlir"):
                        result.append(os.path.join(root, fname))
        else:
            result.append(p)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    # Ensure stdout/stderr emit UTF-8 regardless of the console code-page (Windows).
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    parser = argparse.ArgumentParser(
        description="Migrate aiex.npu.dma_memcpy_nd to DMA-task syntax"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--in-place", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--diff", action="store_true")
    parser.add_argument("--drop-bd-ids", action="store_true")
    parser.add_argument("--report", choices=["json", "text"], default=None)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)

    files = _collect_paths(args.paths)
    any_refusal = False
    any_would_change = False
    report_data: list[dict] = []

    for path in files:
        try:
            result = migrate_file(path, drop_bd_ids=args.drop_bd_ids)
        except Exception as e:
            print(f"ERROR: {path}: {e}", file=sys.stderr)
            return 1

        changed = result.migrated != result.original
        if changed:
            any_would_change = True
        if result.findings:
            any_refusal = True

        if args.report:
            report_data.append(
                {
                    "file": path,
                    "migrated_ops": result.migrated_count,
                    "refusals": [
                        {"line": f.line, "op": f.op, "reason": f.reason}
                        for f in result.findings
                    ],
                }
            )

        if args.in_place and changed:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(result.migrated)
        elif args.diff:
            diff = difflib.unified_diff(
                result.original.splitlines(keepends=True),
                result.migrated.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
            sys.stdout.writelines(diff)
        elif args.check:
            if changed:
                print(f"WOULD CHANGE: {path}")
        else:
            sys.stdout.write(result.migrated)

    if args.report == "text":
        for entry in report_data:
            status = "clean" if not entry["refusals"] else "refusals"
            print(
                f"=== {entry['file']}: {entry['migrated_ops']} migrated, "
                f"{len(entry['refusals'])} refusals ({status}) ===",
                file=sys.stderr,
            )
            for r in entry["refusals"]:
                print(
                    f"  line {r['line']}: REFUSE [{r['op']}] {r['reason']}",
                    file=sys.stderr,
                )
    elif args.report == "json":
        print(json.dumps(report_data, indent=2), file=sys.stderr)

    if args.check:
        return 1 if any_would_change else (2 if any_refusal else 0)

    return 2 if any_refusal else 0


if __name__ == "__main__":
    sys.exit(main())
