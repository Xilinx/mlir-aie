// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Host side of aie4_ctrlpkt_reload: dispatch the A -> B sequence three times
// in each of two contexts and check both 16-word slices every time. The entry
// binds only the output buffer; the ELF carries its control packets.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  constexpr uint32_t poison = 0xdeadbeef;
  constexpr int count = 32;
  int failures = 0;
  try {
    auto device = xrt::device(0);
    for (int contextIndex = 0; contextIndex < 2; ++contextIndex) {
      xrt::elf elf{argv[1]};
      xrt::hw_context context(device, elf);
      xrt::bo bo = xrt::ext::bo{device, count * sizeof(uint32_t)};
      auto *data = bo.map<uint32_t *>();
      auto kernel = xrt::ext::kernel(context, "main:sequence");
      for (int repetition = 0; repetition < 3; ++repetition) {
        std::fill(data, data + count, poison);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        auto run = xrt::run(kernel);
        run.set_arg(0, bo);
        run.start();
        if (run.wait2(std::chrono::seconds(5)) == std::cv_status::timeout) {
          std::cerr << "TIMEOUT" << std::endl;
          // Avoid waiting indefinitely in XRT object destruction.
          std::_Exit(124);
        }
        bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        int wrong = 0;
        for (int i = 0; i < count; ++i)
          wrong += data[i] != (i < 16 ? 101u : 202u);
        std::cout << "context=" << contextIndex << " run=" << repetition
                  << " mismatches=" << wrong << " first=" << data[0]
                  << " second=" << data[16] << std::endl;
        failures += wrong != 0;
      }
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 2;
  }
  std::cout << (failures ? "FAIL" : "PASS") << std::endl;
  return failures ? 1 : 0;
}
