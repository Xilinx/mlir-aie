// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "../Inputs/cert_readback.h"

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  constexpr std::array<uint32_t, 16> expected = {
      // Source words followed by their direct and indirect readbacks.
      0x11112222,
      0x33334444,
      0x11112222,
      0x33334444,
      // Remaining WRITE_32_D operand modes, then the lock 1 readback.
      0x00600404,
      0x55556666,
      0x77778888,
      21,
      // Pointer table followed by four untouched words (zero-initialized).
      0x00600404,
      0x00600410,
      0x00600414,
      0x006ae010,
  };
  return checkCertReadback(argv[1], expected);
}
