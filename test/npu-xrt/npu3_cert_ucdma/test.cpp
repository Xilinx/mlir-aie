// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "../Inputs/cert_readback.h"

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  // Untouched words around the three destinations must remain zero.
  std::array<uint32_t, 512> expected{};
  std::fill_n(expected.begin() + 64, 256, 0xa5a5a501u);
  for (uint32_t i = 0; i < 16; ++i) {
    expected[320 + i] = 0x11110001 + i; // second descriptor in the async chain
    expected[384 + i] = 0x22220001 + i; // synchronous transfer
  }
  // The uC echoes the tail of each descriptor immediately after its wait.
  expected[0] = expected[319];
  expected[1] = expected[335];
  expected[2] = expected[399];
  return checkCertReadback(argv[1], expected);
}
