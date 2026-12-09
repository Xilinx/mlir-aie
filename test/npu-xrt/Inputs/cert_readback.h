// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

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

template <std::size_t N>
int checkCertReadback(const char *elfPath,
                      const std::array<uint32_t, N> &expected) {
  xrt::device device(0);
  xrt::hw_context context(device, xrt::elf(elfPath));
  xrt::ext::kernel kernel(context, "main:sequence");
  xrt::ext::bo output(device, N * sizeof(uint32_t));
  auto *words = output.map<uint32_t *>();
  // Detect a skipped or partial readback, including in the zero-filled gaps.
  std::fill_n(words, N, 0xdeadbeefu);
  output.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto run = kernel(output);
  if (run.wait2(std::chrono::seconds(10)) == std::cv_status::timeout) {
    std::fprintf(stderr, "%s timed out waiting for CERT readback\n", elfPath);
    return 1;
  }
  output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  for (std::size_t i = 0; i < N; ++i) {
    if (words[i] != expected[i]) {
      std::fprintf(stderr, "%s word %zu: got 0x%08x, expected 0x%08x\n",
                   elfPath, i, words[i], expected[i]);
      return 1;
    }
  }
  return 0;
}
