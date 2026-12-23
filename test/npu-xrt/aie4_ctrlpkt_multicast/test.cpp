// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Dispatches main:sequence(in, out) N times back to back and checks that
// every word comes back plus 4, one per core. Every wait is bounded: a hung
// dispatch is reported as a timeout. Reports the median time per dispatch
// over runs 1..N-1.
//
//   test <full ELF> [N]

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

constexpr int COUNT = 256;
constexpr int ADD = 4;
constexpr int32_t POISON = -1;

[[noreturn]] static void failExit(const std::string &what, int code) {
  // Skip XRT destructors: they can block or throw on a hung context.
  std::cout << what << "\nFAIL\n" << std::flush;
  _exit(code);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <full ELF> [N]\n";
    return 2;
  }
  int n = argc > 2 ? std::max(1, std::atoi(argv[2])) : 4;
  auto device = xrt::device(0u);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  xrt::bo boIn = xrt::ext::bo{device, COUNT * sizeof(int32_t)};
  xrt::bo boOut = xrt::ext::bo{device, COUNT * sizeof(int32_t)};
  auto *in = boIn.map<int32_t *>();
  auto *out = boOut.map<int32_t *>();

  int failures = 0;
  std::vector<double> runUs;
  for (int r = 0; r < n; r++) {
    for (int i = 0; i < COUNT; i++)
      in[i] = 3 * i + 1 + r;
    std::fill(out, out + COUNT, POISON);
    boIn.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    boOut.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    try {
      xrt::run run(kernel);
      run.set_arg(0, boIn);
      run.set_arg(1, boOut);
      auto t0 = std::chrono::steady_clock::now();
      run.start();
      if (run.wait2(std::chrono::milliseconds(5000)) == std::cv_status::timeout)
        failExit("TIMEOUT: run " + std::to_string(r), 2);
      runUs.push_back(std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0)
                          .count());
    } catch (const std::exception &e) {
      failExit(std::string("EXCEPTION: ") + e.what(), 3);
    }
    boOut.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    int wrong = 0;
    for (int i = 0; i < COUNT; i++)
      wrong += out[i] != 3 * i + 1 + r + ADD;
    if (wrong) {
      std::cout << "run " << r << ": " << wrong << " wrong, out[0] = " << out[0]
                << ", expected " << 1 + r + ADD << "\n";
      failures++;
    }
  }
  std::cout << "time: run 0 " << (long)runUs[0] << " us";
  if (n > 1) {
    std::vector<double> rest(runUs.begin() + 1, runUs.end());
    std::sort(rest.begin(), rest.end());
    std::cout << ", runs 1.." << n - 1 << " median "
              << (long)rest[rest.size() / 2] << " us/dispatch";
  }
  std::cout << "\n" << (failures ? "FAIL" : "PASS") << "\n";
  return failures ? 1 : 0;
}
