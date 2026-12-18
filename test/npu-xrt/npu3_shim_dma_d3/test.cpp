//===- test.cpp -------------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks both reorders of shim_dma_d3.mlir against the pattern computed here.
//
//===----------------------------------------------------------------------===//

#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

namespace {

constexpr size_t COUNT = 384;
constexpr size_t BYTES = COUNT * sizeof(uint32_t);
constexpr auto WAIT_TIMEOUT = std::chrono::seconds(5);

// The word addresses the pattern [2, 4, 3, 2, 8][192, 8, 32, 96, 1] visits, in
// order.
std::vector<size_t> patternAddresses() {
  std::vector<size_t> addresses;
  for (size_t frame = 0; frame < 2; ++frame)
    for (size_t c = 0; c < 4; ++c)
      for (size_t b = 0; b < 3; ++b)
        for (size_t a = 0; a < 2; ++a)
          for (size_t d = 0; d < 8; ++d)
            addresses.push_back(frame * 192 + c * 8 + a * 96 + b * 32 + d);
  return addresses;
}

int check(const char *name, const uint32_t *got,
          const std::vector<uint32_t> &expected) {
  int errors = 0;
  for (size_t i = 0; i < COUNT; ++i) {
    if (got[i] == expected[i])
      continue;
    if (errors++ < 8)
      std::cout << name << "[" << i << "] = 0x" << std::hex << got[i]
                << ", expected 0x" << expected[i] << std::dec << "\n";
  }
  if (errors)
    std::cout << name << ": " << errors << " mismatches\n";
  return errors;
}

} // namespace

int main() {
  try {
    auto device = xrt::device(0);
    xrt::elf elf{"shim_dma_d3.elf"};
    xrt::hw_context context{device, elf};
    auto kernel = xrt::ext::kernel(context, "main:sequence");
    xrt::bo in = xrt::ext::bo{device, BYTES};
    xrt::bo outA = xrt::ext::bo{device, BYTES};
    xrt::bo outB = xrt::ext::bo{device, BYTES};

    uint32_t *inData = in.map<uint32_t *>();
    for (size_t i = 0; i < COUNT; ++i)
      inData[i] = 0xd3000000u + static_cast<uint32_t>(i);
    uint32_t *outAData = outA.map<uint32_t *>();
    uint32_t *outBData = outB.map<uint32_t *>();
    for (size_t i = 0; i < COUNT; ++i)
      outAData[i] = outBData[i] = 0xdeadbeef;
    in.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    outA.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    outB.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto run = kernel(in, outA, outB);
    if (run.wait2(WAIT_TIMEOUT) == std::cv_status::timeout) {
      std::cout << "FAIL: command timed out\n";
      return 1;
    }
    outA.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    outB.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    // (a) gathers in pattern order; (b) scatters the linear stream to it.
    std::vector<size_t> addresses = patternAddresses();
    std::vector<uint32_t> expectedA(COUNT), expectedB(COUNT);
    for (size_t i = 0; i < COUNT; ++i) {
      expectedA[i] = inData[addresses[i]];
      expectedB[addresses[i]] = inData[i];
    }
    int errors = check("out_a", outAData, expectedA) +
                 check("out_b", outBData, expectedB);
    if (errors) {
      std::cout << "FAIL\n";
      return 1;
    }
    std::cout << "PASS: five-entry shim BDs reordered both frames\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 2;
  }
}
