# verify_npu_memcpy_migration.py -*- Python -*-
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Equivalence oracle for aiex.npu.dma_memcpy_nd → task-syntax migration.

Proves (or disproves) that a migrated MLIR file lowers to the same NPU
instruction stream as the original.  For each // ----- chunk that contains a
runtime_sequence, both texts are lowered through the same NPU DMA pipeline and
the binary TXN outputs are compared, with two optional normalizations:

  N1 (offset-word): zero BD buffer-offset words subsequently overwritten by
  an address_patch on both sides before comparing.

  N2 (token-bit): mask the issue-token bit (bit 31) of push_queue writes
  for DMA channels that have no corresponding npu.sync anywhere in the stream.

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
TXN_OPC_UPDATE_SCRATCH = 0x0D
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


# ---------------------------------------------------------------------------
# TXN binary parser
# ---------------------------------------------------------------------------


@dataclass
class TxnOp:
    opc: int
    start: int  # word index in the binary word list
    size: int  # total words for this instruction


def parse_txn_body(words: list[int]) -> list[TxnOp]:
    """Parse TXN instructions from a word list (skips the 4-word header)."""
    ops: list[TxnOp] = []
    i = 4  # skip 4-word header
    while i < len(words):
        opc = words[i]
        if opc == TXN_OPC_WRITE:
            ops.append(TxnOp(opc, i, 6))
            i += 6
        elif opc == TXN_OPC_BLOCKWRITE:
            # size (bytes) at words[i+3]; includes 4-word header
            byte_size = words[i + 3]
            total = byte_size // 4
            ops.append(TxnOp(opc, i, total))
            i += total
        elif opc in (TXN_OPC_MASKWRITE, TXN_OPC_MASKPOLL, TXN_OPC_MASKPOLL_BUSY):
            ops.append(TxnOp(opc, i, 7))
            i += 7
        elif opc == TXN_OPC_PREEMPT:
            ops.append(TxnOp(opc, i, 1))
            i += 1
        elif opc == TXN_OPC_UPDATE_REG:
            ops.append(TxnOp(opc, i, 3))
            i += 3
        elif opc >= 0x80:
            # Custom ops: size (bytes) at words[i+1]
            byte_size = words[i + 1]
            total = byte_size // 4
            ops.append(TxnOp(opc, i, total))
            i += total
        else:
            # Unknown opcode with fixed 4-word size or size at words[i+3]
            # Try to advance safely using the size field at words[i+3]
            if i + 3 < len(words) and words[i + 3] >= 4:
                byte_size = words[i + 3]
                total = byte_size // 4
                ops.append(TxnOp(opc, i, total))
                i += total
            else:
                break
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
    blockwrite that covers X and zero the corresponding data word on both sides.
    Returns the number of words zeroed across both sides.
    """
    count = 0
    for words in (words_a, words_b):
        ops = parse_txn_body(words)
        # Build (bw_start_word_idx, bw_abs_addr, bw_data_count) for each BW
        bws = []
        for op in ops:
            if op.opc == TXN_OPC_BLOCKWRITE:
                bw_addr = words[op.start + 2]
                bw_byte_size = words[op.start + 3]
                bw_data_count = bw_byte_size // 4 - 4  # subtract 4-word header
                bws.append((op.start, bw_addr, bw_data_count))
        # For each AP, zero the covered BW data word
        for op in ops:
            if op.opc == TXN_OPC_DDR_PATCH:
                regaddr = words[op.start + 6]
                for bw_start, bw_addr, bw_count in bws:
                    if bw_addr <= regaddr < bw_addr + bw_count * 4:
                        rel = regaddr - bw_addr
                        if rel % 4 != 0:
                            continue
                        word_idx = rel // 4
                        data_word_pos = bw_start + 4 + word_idx
                        if words[data_word_pos] != 0:
                            words[data_word_pos] = 0
                            count += 1
    return count


def apply_n2(words_a: list[int], words_b: list[int]) -> int:
    """N2 token-bit normalization (in-place on both word lists).

    For DMA channels with no npu.sync (TCT) in the combined stream, mask bit 31
    (issue-token) of WRITE32 ops targeting that channel's task-queue register.
    Returns the number of values modified across both sides.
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
                chan = (w3 >> 24) & 0xFF
                syncs.add((col, row, dir_, chan))
        return syncs

    # A channel with a sync on EITHER side keeps its token bit.
    syncs = collect_syncs(words_a) | collect_syncs(words_b)

    count = 0
    for words in (words_a, words_b):
        for op in parse_txn_body(words):
            if op.opc == TXN_OPC_WRITE:
                addr = words[op.start + 2]
                val = words[op.start + 4]
                channel = _decode_dma_queue(addr)
                if channel is not None and (val & 0x80000000):
                    if channel not in syncs:
                        words[op.start + 4] = val & 0x7FFFFFFF
                        count += 1
    return count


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
    if "NPUDEVICE" not in mlir_text:
        return mlir_text
    # Try to extract from a RUN-line sed substitution.
    m = _RUN_SED_NPUDEVICE.search(mlir_text)
    if m:
        device = m.group(1)
        if source is not None:
            source.append(f"RUN-sed:{device}")
    else:
        cols = [int(mc.group(1)) for mc in re.finditer(r"aie\.tile\((\d+),", mlir_text)]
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
        with tempfile.NamedTemporaryFile(suffix=".mlir", mode="w", delete=False) as f:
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
            return f"{self.status}\n{excerpt}"
        if self.reason:
            return f"{self.status}({self.reason})"
        return self.status


def _hex_lines(words: list[int]) -> list[str]:
    return [f"{w:08X}" for w in words]


def _compare_chunk_binary(words_a: list[int], words_b: list[int]) -> ChunkResult:
    """Compare two TXN binary word lists with N1/N2 normalizations."""
    n1_count = apply_n1(words_a, words_b)
    n2_count = apply_n2(words_a, words_b)

    # Compare instruction bodies (skip the 4-word header whose op_count and
    # total_size fields legitimately differ when N1 zeros a word).
    if words_a[4:] == words_b[4:]:
        norms = []
        if n1_count:
            norms.append(f"N1-offset-word({n1_count})")
        if n2_count:
            norms.append(f"N2-token-bit({n2_count})")
        return ChunkResult(status="EQUIVALENT", normalizations=norms)

    diff = list(
        difflib.unified_diff(
            _hex_lines(words_a[4:]),
            _hex_lines(words_b[4:]),
            fromfile="original",
            tofile="migrated",
            lineterm="",
            n=3,
        )
    )
    return ChunkResult(status="MISMATCH", diff_excerpt=diff[:30])


def compare_chunk_pair(
    orig_text: str,
    mig_text: str,
    aie_opt: str,
    aie_translate: str,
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

    result = _compare_chunk_binary(orig_words, mig_words)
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
        return [compare_chunk_pair(o, m, aie_opt, aie_translate) for o, m in pairs]

    # Parallel chunk comparisons: subprocess-bound, so threads work fine.
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(compare_chunk_pair, o, m, aie_opt, aie_translate)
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
    return os.path.relpath(abs_path, root)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _print_report(
    results_by_file: list[tuple[str, list[ChunkResult]]],
    *,
    use_json: bool = False,
) -> int:
    """Print a human-readable or JSON report; return exit code (0=all equiv, 1=any mismatch)."""
    any_bad = False
    norm_totals: dict[str, int] = {}
    output: list[dict] = []

    for filepath, results in results_by_file:
        for i, r in enumerate(results):
            is_ok = r.status in ("EQUIVALENT", "SKIPPED", "BOTH_FAIL_SAME")
            if not is_ok:
                any_bad = True
            for norm in r.normalizations:
                norm_totals[norm] = norm_totals.get(norm, 0) + 1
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
        summary = {"norm_totals": norm_totals, "pass": not any_bad}
        json.dump({"chunks": output, "summary": summary}, sys.stdout, indent=2)
        print()
    else:
        if norm_totals:
            print("\nNormalization totals:")
            for k, v in sorted(norm_totals.items()):
                print(f"  {k}: {v} chunk(s)")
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

    if args.original:
        if not args.migrated:
            p.error("--migrated is required with --original")
        orig_text = Path(args.original).read_text()
        mig_text = Path(args.migrated).read_text()
        results = compare_file_pair(
            orig_text, mig_text, aie_opt, aie_translate, jobs=jobs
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
            mig_text = Path(mig_path).read_text()
            results = compare_file_pair(
                orig_text, mig_text, aie_opt, aie_translate, jobs=1
            )
            return mig_path, results

        if jobs <= 1:
            for mig_path in args.files:
                label, results = _process_one(mig_path)
                results_by_file.append((label, results))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = {pool.submit(_process_one, f): f for f in args.files}
                # Preserve order.
                for mig_path in args.files:
                    for fut, fp in futures.items():
                        if fp == mig_path:
                            label, results = fut.result()
                            results_by_file.append((label, results))
                            break
    else:
        p.error("one of --base-ref or --original/--migrated is required")

    return _print_report(results_by_file, use_json=args.json)


if __name__ == "__main__":
    sys.exit(main())
