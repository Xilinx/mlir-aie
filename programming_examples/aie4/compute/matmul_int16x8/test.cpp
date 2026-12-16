//===- test.cpp - XRT host for matmul_int16x8 -----------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// XRT host for matmul_int16x8: C[4x64] += A[4x128] * B[128x64], int16 * int8
// -> int32.
// A and B are K_outer-blocked to match the kernel:
//   A[ko * M * K_INNER + m * K_INNER + k]  row-major, int16
//   B[ko * N * K_INNER + n * K_INNER + k]  column-major, int8
//
//===----------------------------------------------------------------------===//

#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

constexpr unsigned M = 4;
constexpr unsigned N = 64;
constexpr unsigned K_INNER = 64;
constexpr unsigned K_OUTER = 2;

constexpr unsigned TOTAL_A = K_OUTER * M * K_INNER; // 512 int16
constexpr unsigned TOTAL_B = K_OUTER * N * K_INNER; // 8192 int8

int main(int argc, const char *argv[]) {
  const std::string elfFile = (argc > 1) ? argv[1] : "matmul_int16x8.elf";

  std::vector<int16_t> A(TOTAL_A);
  std::vector<int8_t> B(TOTAL_B);
  std::vector<int32_t> C_ref(M * N);

  std::mt19937 gen(42);
  std::uniform_int_distribution<int> dis_a(-127, 127);
  std::uniform_int_distribution<int> dis_b(-127, 127);

  for (unsigned i = 0; i < TOTAL_A; i++)
    A[i] = (int16_t)dis_a(gen);
  for (unsigned i = 0; i < TOTAL_B; i++)
    B[i] = (int8_t)dis_b(gen);

  memset(C_ref.data(), 0, C_ref.size() * sizeof(int32_t));
  for (unsigned ko = 0; ko < K_OUTER; ko++)
    for (unsigned m = 0; m < M; m++)
      for (unsigned n = 0; n < N; n++)
        for (unsigned k = 0; k < K_INNER; k++)
          C_ref[m * N + n] += (int32_t)A[ko * M * K_INNER + m * K_INNER + k] *
                              (int32_t)B[ko * N * K_INNER + n * K_INNER + k];

  auto device = xrt::device(0u);
  xrt::elf ctx_elf{elfFile};
  xrt::hw_context context = xrt::hw_context(device, ctx_elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");

  xrt::bo bo_a = xrt::ext::bo{device, TOTAL_A * sizeof(int16_t)};
  xrt::bo bo_b = xrt::ext::bo{device, TOTAL_B * sizeof(int8_t)};
  xrt::bo bo_c = xrt::ext::bo{device, M * N * sizeof(int32_t)};

  std::memcpy(bo_a.map<int16_t *>(), A.data(), TOTAL_A * sizeof(int16_t));
  std::memcpy(bo_b.map<int8_t *>(), B.data(), TOTAL_B);
  int32_t *C_hw = bo_c.map<int32_t *>();
  for (unsigned i = 0; i < M * N; i++)
    C_hw[i] = (int32_t)0xdeadbeef;

  bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  kernel(bo_a, bo_b, bo_c).wait2();

  bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  unsigned errs = 0;
  for (unsigned i = 0; i < M * N; i++) {
    if (C_hw[i] != C_ref[i]) {
      if (errs < 10)
        std::cout << "  mismatch @ [" << (i / N) << "][" << (i % N) << "]: got "
                  << C_hw[i] << ", expected " << C_ref[i] << "\n";
      errs++;
    }
  }

  if (errs) {
    std::cout << "FAIL (" << errs << " / " << (M * N) << " mismatches)"
              << std::endl;
    return 1;
  }
  std::cout << "PASS (all " << (M * N) << " outputs match host reference)"
            << std::endl;
  return 0;
}
