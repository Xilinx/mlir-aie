#!/usr/bin/env python3

# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for utils/check_npu_dma_memcpy_budget.py."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "check_npu_dma_memcpy_budget.py"
)

ENV = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT_"))}
ENV.update(
    GIT_CONFIG_GLOBAL=os.devnull,
    GIT_CONFIG_NOSYSTEM="1",
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@example.com",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@example.com",
)


def git(cwd, *args):
    return subprocess.run(
        ["git", *args], cwd=cwd, env=ENV, check=True, capture_output=True, text=True
    ).stdout.strip()


class BudgetCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        git(self.root, "init", "-q", "-b", "main")
        os.makedirs(os.path.join(self.root, "utils"), exist_ok=True)

    def _write(self, rel, content):
        abs_path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)
        git(self.root, "add", rel)

    def _write_budget(self, data):
        self._write(
            "utils/npu_dma_memcpy_budget.json", json.dumps(data, indent=2) + "\n"
        )

    def _run(self, *extra_args):
        return subprocess.run(
            [sys.executable, SCRIPT, "--root", self.root, *extra_args],
            env=ENV,
            capture_output=True,
            text=True,
        )

    def assert_passes(self, *args):
        r = self._run(*args)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def assert_fails(self, needle, *args):
        r = self._run(*args)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(needle, r.stderr)

    def test_exact_match_passes(self):
        self._write("test/foo.mlir", "aiex.npu.dma_memcpy_nd(...)\n")
        self._write_budget({"dma_memcpy_nd": {"test/foo.mlir": 1}, "dma_wait": {}})
        self.assert_passes()

    def test_added_use_in_existing_file_fails(self):
        self._write("test/foo.mlir", "aiex.npu.dma_memcpy_nd(...)\n" * 2)
        self._write_budget({"dma_memcpy_nd": {"test/foo.mlir": 1}, "dma_wait": {}})
        self.assert_fails("deprecated")

    def test_new_file_with_use_fails(self):
        self._write("test/foo.mlir", "aiex.npu.dma_memcpy_nd(...)\n")
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {}})
        self.assert_fails("deprecated")

    def test_decreased_count_passes_with_note(self):
        # Count went down (migration happened): exit 0, print a note.
        self._write("test/foo.mlir", "aiex.npu.dma_memcpy_nd(...)\n")
        self._write_budget({"dma_memcpy_nd": {"test/foo.mlir": 2}, "dma_wait": {}})
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("below budget", r.stderr)
        self.assertIn("--update", r.stderr)

    def test_file_drops_to_zero_passes_with_note(self):
        # File no longer uses the op at all: exit 0, print a note.
        self._write("test/foo.mlir", "// no deprecated ops\n")
        self._write_budget({"dma_memcpy_nd": {"test/foo.mlir": 1}, "dma_wait": {}})
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("below budget", r.stderr)

    def test_renamed_file_fails(self):
        # Old path disappears (count=0, budget=1) → passes with note.
        # New path appears (count=1, budget=0) → fails as new use.
        # Net result: the check fails because the new path is untracked.
        self._write("test/bar.mlir", "aiex.npu.dma_memcpy_nd(...)\n")
        self._write_budget({"dma_memcpy_nd": {"test/foo.mlir": 1}, "dma_wait": {}})
        r = self._run()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("deprecated", r.stderr)
        self.assertIn("--update", r.stderr)

    def test_excluded_path_prefixes_ignored(self):
        self._write("include/aie/foo.mlir", "aiex.npu.dma_memcpy_nd(...)\n")
        self._write("lib/foo.py", "npu_dma_memcpy_nd(x)\n")
        self._write("tools/foo.mlir", "aiex.npu.dma_wait baz\n")
        self._write("third_party/foo.mlir", "aiex.npu.dma_memcpy_nd(...)\n")
        self._write("test/migrate-npu-memcpy/foo.mlir", "aiex.npu.dma_memcpy_nd(...)\n")
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {}})
        self.assert_passes()

    def test_dma_await_task_not_counted(self):
        self._write("test/foo.py", "dma_await_task(task)\ndma_start_task(task)\n")
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {}})
        self.assert_passes()

    def test_python_npu_dma_memcpy_nd_counted(self):
        self._write("test/foo.py", "npu_dma_memcpy_nd(of, 0, buf, sizes=[1,1,1,32])\n")
        self._write_budget({"dma_memcpy_nd": {"test/foo.py": 1}, "dma_wait": {}})
        self.assert_passes()

    def test_python_npu_dma_memcpy_nd_class_counted(self):
        self._write("test/foo.py", "NpuDmaMemcpyNd(of, 0, buf, sizes=[1,1,1,32])\n")
        self._write_budget({"dma_memcpy_nd": {"test/foo.py": 1}, "dma_wait": {}})
        self.assert_passes()

    def test_def_dma_wait_not_counted(self):
        self._write("test/foo.py", "def dma_wait(*args): pass\n")
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {}})
        self.assert_passes()

    def test_def_dma_wait_double_space_not_counted(self):
        # `def  dma_wait(` (extra space) must not be mistaken for a call.
        self._write("test/foo.py", "def  dma_wait(*args): pass\n")
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {}})
        self.assert_passes()

    def test_async_def_dma_wait_not_counted(self):
        self._write("test/foo.py", "async def dma_wait(*args): pass\n")
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {}})
        self.assert_passes()

    def test_python_npu_dma_wait_counted(self):
        self._write("test/foo.py", 'npu_dma_wait("of_name")\n')
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {"test/foo.py": 1}})
        self.assert_passes()

    def test_update_writes_stable_json(self):
        self._write(
            "test/foo.mlir",
            "aiex.npu.dma_memcpy_nd(...)\naiex.npu.dma_wait baz\n",
        )
        self._run("--update")
        budget_path = os.path.join(self.root, "utils", "npu_dma_memcpy_budget.json")
        with open(budget_path, encoding="utf-8") as f:
            first = f.read()
        self._run("--update")
        with open(budget_path, encoding="utf-8") as f:
            second = f.read()
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["dma_memcpy_nd"]["test/foo.mlir"], 1)
        self.assertEqual(data["dma_wait"]["test/foo.mlir"], 1)

    def test_missing_budget_file_treated_as_zero_budget(self):
        self._write("test/foo.mlir", "aiex.npu.dma_memcpy_nd(...)\n")
        # No budget file: missing file → zero budget → new use → fail.
        self.assert_fails("deprecated")

    def test_check_passes_on_clean_repo(self):
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {}})
        self.assert_passes()

    def test_mlir_dma_wait_counted(self):
        self._write("test/foo.mlir", "aiex.npu.dma_wait %token\n")
        self._write_budget({"dma_memcpy_nd": {}, "dma_wait": {"test/foo.mlir": 1}})
        self.assert_passes()

    def test_generic_string_form_counted(self):
        # The op may appear as a quoted string in Python (e.g. in op builders).
        self._write("test/foo.py", '"aiex.npu.dma_memcpy_nd"\n')
        self._write_budget({"dma_memcpy_nd": {"test/foo.py": 1}, "dma_wait": {}})
        self.assert_passes()


if __name__ == "__main__":
    unittest.main()
