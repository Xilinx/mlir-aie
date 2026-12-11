#!/usr/bin/env bash
##===- utils/build-aiebu.sh ---------------------------------*- Script -*-===##
#
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
##===----------------------------------------------------------------------===##
#
# Build and install aiebu, the ELF assembler aiecc links in-process and lit
# runs as aiebu-asm. Every CI workflow that builds aiebu calls this script, so
# XRT_VERSION below is the one place that picks the aiebu version.
#
# aiebu is taken at the commit XRT pins as its aiebu submodule, so the ELFs
# aiecc writes match the aiebu-asm of that XRT release.
#
# Usage:
#   utils/build-aiebu.sh <install-prefix>   # build and install aiebu
#   utils/build-aiebu.sh --print-commit     # print the aiebu commit only
#
# Point aiecc at the result with -Daiebu_DIR=<install-prefix>/share/cmake/AIEBU.
# Building needs git, cmake, ninja, a C++ compiler and the Boost headers
# (libboost-dev). Set AIEBU_XRT_VERSION to override XRT_VERSION.
#
##===----------------------------------------------------------------------===##

set -euo pipefail

XRT_VERSION="${AIEBU_XRT_VERSION:-2.25.0}"

usage() {
  echo "usage: $0 <install-prefix> | --print-commit" >&2
  exit 2
}

[ $# -eq 1 ] || usage
case "$1" in --print-commit) ;; -*) usage ;; esac

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# The aiebu submodule commit at the XRT release tag. A shallow, blobless,
# no-checkout clone is enough to read the submodule entry from the tree.
git clone -q --depth 1 --branch "$XRT_VERSION" --filter=blob:none \
  --no-checkout https://github.com/Xilinx/XRT.git "$work/xrt"
commit=$(git -C "$work/xrt" ls-tree HEAD src/runtime_src/core/common/aiebu |
  awk '$2 == "commit" { print $3 }')
if [ -z "$commit" ]; then
  echo "error: XRT $XRT_VERSION has no aiebu submodule" >&2
  exit 1
fi

if [ "$1" = "--print-commit" ]; then
  echo "$commit"
  exit 0
fi
prefix="$1"

echo "Building aiebu $commit (XRT $XRT_VERSION) into $prefix" >&2
git clone -q --filter=blob:none https://github.com/Xilinx/aiebu.git "$work/src"
git -C "$work/src" checkout -q "$commit"
git -C "$work/src" submodule update -q --init --recursive --depth 1
cmake -S "$work/src" -B "$work/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$work/build" --target install
