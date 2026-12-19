#!/usr/bin/env python3

# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Budget (ratchet) check: prevent new uses of deprecated aiex.npu.dma_memcpy_nd / aiex.npu.dma_wait.

Fail CI when any file's count rises or a new file starts using the ops.
A count that falls (migration happened) passes with a short note; run --update
to lower the stored budget so the note no longer appears.

Usage:
    python utils/check_npu_dma_memcpy_budget.py          # check (CI/pre-commit)
    python utils/check_npu_dma_memcpy_budget.py --update # rewrite budget JSON
    python utils/check_npu_dma_memcpy_budget.py --root /path/to/repo
"""

import argparse
import json
import os
import re
import subprocess
import sys

# Single source of truth for all exemptions; these paths legitimately contain
# the old op (tool fixtures, migration helpers, the checker itself).
_EXCLUDED_PREFIXES = (
    "include/",
    "lib/",
    "tools/",
    "third_party/",
    "test/migrate-npu-memcpy/",
)
_EXCLUDED_EXACT = frozenset(
    {
        "python/dialects/aiex.py",
        "utils/check_npu_dma_memcpy_budget.py",
        "utils/test_check_npu_dma_memcpy_budget.py",
        "utils/npu_dma_memcpy_budget.json",
        "python/utils/migrate_npu_memcpy.py",
        "python/utils/verify_npu_memcpy_migration.py",
        "test/python/test_migrate_npu_memcpy.py",
        "test/python/test_verify_npu_memcpy_migration.py",
    }
)

_SCANNED_SUFFIXES = (".mlir", ".py", ".md")

_RE_MEMCPY_ANY = re.compile(r"aiex\.npu\.dma_memcpy_nd")
_RE_MEMCPY_PY = re.compile(r"\bnpu_dma_memcpy_nd\s*\(|\bNpuDmaMemcpyNd\s*\(")
_RE_WAIT_ANY = re.compile(r"aiex\.npu\.dma_wait\b")
# A standalone dma_wait( call in .py: not preceded by a word char or dot
# (which excludes npu_dma_wait and aiex.npu.dma_wait).
# Definition exclusion is done per-line in _count() so "def  dma_wait("
# (multiple spaces) and "async def dma_wait(" are also skipped.
_RE_WAIT_PY_CALL = re.compile(r"(?<![.\w])dma_wait\s*\(")
_RE_WAIT_PY_DEF = re.compile(r"^\s*(?:async\s+)?def\s+dma_wait\b")
_RE_WAIT_PY_NPU = re.compile(r"\bnpu_dma_wait\s*\(")

_BUDGET_FILENAME = os.path.join("utils", "npu_dma_memcpy_budget.json")

_DEPRECATION_MSG = (
    "aiex.npu.dma_memcpy_nd is deprecated; use the task syntax "
    "(aiex.dma_configure_task_for / aie.dma_bd / dma_start_task / dma_await_task). "
    "See programming_guide/section-2/section-2d/DMATasks.md and "
    "python/utils/migrate_npu_memcpy.py."
)
_UPDATE_HINT = "  python utils/check_npu_dma_memcpy_budget.py --update"


def _repo_root():
    r = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        sys.exit("error: not inside a git repository")
    return r.stdout.strip()


def _tracked_files(root):
    r = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        capture_output=True,
        text=True,
        errors="surrogateescape",
    )
    if r.returncode:
        sys.exit(r.stderr.strip())
    return r.stdout.splitlines()


def _excluded(path):
    if path in _EXCLUDED_EXACT:
        return True
    for prefix in _EXCLUDED_PREFIXES:
        if path.startswith(prefix):
            return True
    return False


def _count(path, content):
    """Return (memcpy_count, wait_count) for one file."""
    is_py = path.endswith(".py")
    memcpy = len(_RE_MEMCPY_ANY.findall(content))
    if is_py:
        memcpy += len(_RE_MEMCPY_PY.findall(content))
    wait = len(_RE_WAIT_ANY.findall(content))
    if is_py:
        # Count standalone dma_wait( calls, skipping definition lines.
        for line in content.splitlines():
            if _RE_WAIT_PY_DEF.match(line):
                continue
            wait += len(_RE_WAIT_PY_CALL.findall(line))
        wait += len(_RE_WAIT_PY_NPU.findall(content))
    return memcpy, wait


def scan(root):
    """Return {counter_name: {path: count}} for all scanned files with count > 0."""
    memcpy_counts = {}
    wait_counts = {}
    for rel in _tracked_files(root):
        if _excluded(rel) or not rel.endswith(_SCANNED_SUFFIXES):
            continue
        abs_path = os.path.join(root, rel)
        try:
            with open(abs_path, encoding="utf-8", errors="surrogateescape") as f:
                content = f.read()
        except OSError:
            continue
        m, w = _count(rel, content)
        if m:
            memcpy_counts[rel] = m
        if w:
            wait_counts[rel] = w
    return {
        "dma_memcpy_nd": dict(sorted(memcpy_counts.items())),
        "dma_wait": dict(sorted(wait_counts.items())),
    }


def _load_budget(root):
    path = os.path.join(root, _BUDGET_FILENAME)
    if not os.path.exists(path):
        return {"dma_memcpy_nd": {}, "dma_wait": {}}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_budget(root, data):
    path = os.path.join(root, _BUDGET_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def check(root):
    current = scan(root)
    budget = _load_budget(root)
    errors = []
    below_count = 0
    for counter in ("dma_memcpy_nd", "dma_wait"):
        cur = current[counter]
        bud = budget.get(counter, {})
        for path in sorted(set(cur) | set(bud)):
            c = cur.get(path, 0)
            b = bud.get(path, 0)
            if c > b:
                errors.append(f"  {counter} in {path}: budget {b}, current {c}")
            elif c < b:
                below_count += 1
    if errors:
        print(_DEPRECATION_MSG, file=sys.stderr)
        print("Budget exceeded (new deprecated uses added):", file=sys.stderr)
        for e in errors:
            print(e, file=sys.stderr)
        print(
            "If a file was renamed and the count is unchanged, run --update:",
            file=sys.stderr,
        )
        print(_UPDATE_HINT, file=sys.stderr)
        sys.exit(1)
    if below_count:
        print(
            f"{below_count} file(s) are below budget; run --update to lower it:",
            file=sys.stderr,
        )
        print(_UPDATE_HINT, file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--update", action="store_true")
    p.add_argument("--root", default=None)
    args = p.parse_args()

    root = args.root or _repo_root()
    if args.update:
        data = scan(root)
        _write_budget(root, data)
        total_m = sum(data["dma_memcpy_nd"].values())
        total_w = sum(data["dma_wait"].values())
        print(f"Budget updated: dma_memcpy_nd={total_m}, dma_wait={total_w}")
        return
    check(root)


if __name__ == "__main__":
    main()
