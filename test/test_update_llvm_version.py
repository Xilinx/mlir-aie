# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# RUN: %pytest %s

"""Which MLIR wheel version utils/update_llvm_version.py pins for an LLVM commit."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "utils"))

import update_llvm_version as u  # noqa: E402

COMMIT = "0123abcd" + "0" * 32


@pytest.fixture
def releases(monkeypatch):
    """Set what each release holds for COMMIT."""
    held = {}

    def versions(tag, commit_hash):
        assert commit_hash == COMMIT
        return set(held.get(tag, ()))

    monkeypatch.setattr(u, "_release_wheel_versions", versions)
    return held


def test_needs_every_release(releases):
    releases["mlir-distro"] = {("24.0.0", "2026010100")}
    assert u.find_wheel_in_distro(COMMIT) is None


def test_takes_the_version_both_have(releases):
    # An older assertions-only build does not count.
    releases["mlir-distro"] = {("24.0.0", "2026010100"), ("24.0.0", "2026020200")}
    releases["mlir-distro-no-assert"] = {("24.0.0", "2026020200")}
    assert u.find_wheel_in_distro(COMMIT) == ("24.0.0", "2026020200")


def test_takes_the_newest_common_version(releases):
    both = {("24.0.0", "2026010100"), ("24.0.0", "2026030300")}
    releases["mlir-distro"] = both | {("24.0.0", "2026040400")}
    releases["mlir-distro-no-assert"] = set(both)
    assert u.find_wheel_in_distro(COMMIT) == ("24.0.0", "2026030300")


def test_lookup_error_means_no_wheel(monkeypatch):
    def fail(tag, commit_hash):
        raise OSError("rate limited")

    monkeypatch.setattr(u, "_release_wheel_versions", fail)
    assert u.find_wheel_in_distro(COMMIT) is None
