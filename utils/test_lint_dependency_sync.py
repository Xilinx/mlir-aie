#!/usr/bin/env python3

# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Regression tests for keeping CI lint tooling aligned with pre-commit."""

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRE_COMMIT_CONFIG = REPO_ROOT / ".pre-commit-config.yaml"
DEPENDABOT_CONFIG = REPO_ROOT / ".github" / "dependabot.yml"
LINT_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "lintAndFormat.yml"


def require(pattern, text, msg, flags=re.MULTILINE):
    match = re.search(pattern, text, flags)
    if not match:
        raise AssertionError(msg)
    return match


class LintDependencySyncTests(unittest.TestCase):
    def setUp(self):
        self.pre_commit = PRE_COMMIT_CONFIG.read_text()
        self.dependabot = DEPENDABOT_CONFIG.read_text()
        self.workflow = LINT_WORKFLOW.read_text()

    def test_ci_ruff_lint_runs_the_pre_commit_hook(self):
        require(
            r"^\s*- name: Lint Python \(ruff\)\n\s+run: pre-commit run ruff-check --hook-stage pre-push --all-files --color never$",
            self.workflow,
            "lintAndFormat.yml should lint Python via the pre-commit ruff hook",
        )

    def test_dependabot_updates_the_pre_commit_config(self):
        require(
            r'- package-ecosystem: "pre-commit"\n\s+directory: "/"',
            self.dependabot,
            "dependabot.yml should track pre-commit updates for the repository root",
        )

    def test_clang_format_hook_covers_td_files(self):
        self.assertIn(
            "- repo: https://github.com/pre-commit/mirrors-clang-format",
            self.pre_commit,
        )
        self.assertIn(r"files: \.(c|cc|cpp|cxx|h|hpp|td)$", self.pre_commit)
        self.assertIn("types_or: [text]", self.pre_commit)

    def test_ci_clang_format_runs_the_pre_commit_hook(self):
        self.assertIn("pre-commit run clang-format", self.workflow)
        self.assertIn(
            "CLANG_FORMAT_BASE_REF: ${{ github.base_ref || "
            "github.event.repository.default_branch || 'main' }}",
            self.workflow,
        )
        self.assertIn(
            'git fetch --no-recurse-submodules --depth=1 origin "refs/heads/${CLANG_FORMAT_BASE_REF}:$BASE_REF"',
            self.workflow,
        )
        self.assertIn(
            'git fetch --no-recurse-submodules --deepen="$depth" origin', self.workflow
        )
        self.assertIn('BASE_SHA="$(git merge-base HEAD "$BASE_REF")"', self.workflow)
        self.assertIn('--from-ref "$BASE_SHA"', self.workflow)
        self.assertIn("--to-ref HEAD", self.workflow)
        self.assertNotIn("git clang-format origin/main", self.workflow)
        self.assertNotIn("--from-ref origin/main", self.workflow)

    def test_pre_commit_pin_remains_the_clang_format_source_of_truth(self):
        self.assertNotIn("pip install clang-format", self.workflow)
        self.assertIsNotNone(
            re.search(
                r"repo: https://github\.com/pre-commit/mirrors-clang-format\n\s+rev: .*?# frozen: v([0-9][^\s]*)",
                self.pre_commit,
                re.MULTILINE,
            ),
            ".pre-commit-config.yaml should pin clang-format with a frozen version comment",
        )

    def test_npu_dma_memcpy_budget_hook_in_pre_commit(self):
        self.assertIn("check-npu-dma-memcpy-budget", self.pre_commit)
        self.assertIn("check_npu_dma_memcpy_budget.py", self.pre_commit)

    def test_npu_dma_memcpy_budget_check_in_license_compliance_job(self):
        require(
            r"Check deprecated DMA op budget",
            self.workflow,
            "lintAndFormat.yml license-compliance job should run check_npu_dma_memcpy_budget.py",
        )
        self.assertIn("check_npu_dma_memcpy_budget.py", self.workflow)

    def test_npu_dma_memcpy_budget_unit_tests_in_comment_slop_job(self):
        require(
            r"python utils/test_check_npu_dma_memcpy_budget\.py -v",
            self.workflow,
            "lintAndFormat.yml comment-slop job should run test_check_npu_dma_memcpy_budget.py -v",
        )


if __name__ == "__main__":
    unittest.main()
