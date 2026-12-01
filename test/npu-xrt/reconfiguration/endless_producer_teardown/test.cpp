// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

constexpr size_t COUNT = 8;
constexpr int RUNS = 3;

int main(int argc, const char *argv[]) {
  auto device = xrt::device(0);
  xrt::elf elf{"aie.elf"};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  xrt::bo bo = xrt::ext::bo{device, COUNT * sizeof(int32_t)};
  const std::vector<int32_t> ref = {11, 22, 33, 44, 55, 66, 77, 88};

  bool correct = true;
  for (int r = 0; r < RUNS; r++) {
    int32_t *buf = bo.map<int32_t *>();
    std::memset(buf, 0xff, COUNT * sizeof(int32_t));
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto run = xrt::run(kernel);
    run.set_arg(0, bo);
    auto start = std::chrono::high_resolution_clock::now();
    run.start();
    run.wait2();
    auto stop = std::chrono::high_resolution_clock::now();
    bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<int32_t> out(buf, buf + COUNT);
    bool same = out == ref;
    correct &= same;
    std::cout << "run " << r << " ("
              << std::chrono::duration_cast<std::chrono::microseconds>(stop -
                                                                        start)
                     .count()
              << " us):";
    for (int32_t v : out)
      std::cout << " " << v;
    std::cout << (same ? "" : "  (expected 11 22 33 44 55 66 77 88)")
              << std::endl;
  }
  std::cout << (correct ? "PASS!" : "Fail.") << std::endl;
  return correct ? 0 : 1;
}
