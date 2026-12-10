// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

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
      // Pointer table, the MASK_WRITE_32 result, then three untouched words
      // (zero-initialized).
      0x00600404,
      0x00600410,
      0x00600414,
      0x006ae010,
      0x1bc45f08,
  };

  const char *elfPath = argv[1];
  xrt::device device(0);
  xrt::hw_context context(device, xrt::elf(elfPath));
  xrt::ext::kernel kernel(context, "main:sequence");
  xrt::ext::bo output(device, expected.size() * sizeof(uint32_t));
  auto *words = output.map<uint32_t *>();
  // Detect a skipped or partial readback, including in the zero-filled gaps.
  std::fill_n(words, expected.size(), 0xdeadbeefu);
  output.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto run = kernel(output);
  if (run.wait2(std::chrono::seconds(10)) == std::cv_status::timeout) {
    std::fprintf(stderr, "%s timed out waiting for CERT readback\n", elfPath);
    return 1;
  }
  output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (words[i] != expected[i]) {
      std::fprintf(stderr, "%s word %zu: got 0x%08x, expected 0x%08x\n",
                   elfPath, i, words[i], expected[i]);
      return 1;
    }
  }
  return 0;
}
