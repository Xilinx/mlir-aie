//===- test.cpp - XRT host for vmul_fp8 -----------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Runs the vmul_fp8 (E4M3) example on npu3 hardware through XRT.
// A and B (256 fp8 bytes each) are streamed to the compute tile over two shim
// MM2S channels; C (256 fp32) is drained back over one S2MM channel.
//
//===----------------------------------------------------------------------===//

#include <cmath>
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

#include "../cpu_ref/fp_types.h"

constexpr int VECTOR_SIZE = 256;

int main(int argc, const char *argv[]) {
  const std::string elfFile = (argc > 1) ? argv[1] : "vmul_fp8.elf";

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dis(-8.0f, 8.0f);

  std::vector<uint8_t> input_a(VECTOR_SIZE);
  std::vector<uint8_t> input_b(VECTOR_SIZE);
  std::vector<float> golden(VECTOR_SIZE);

  for (int i = 0; i < VECTOR_SIZE; i++) {
    float fa = dis(gen);
    float fb = dis(gen);
    input_a[i] = float_to_fp8_e4m3(fa);
    input_b[i] = float_to_fp8_e4m3(fb);
    float qa = fp8_e4m3_to_float(input_a[i]);
    float qb = fp8_e4m3_to_float(input_b[i]);
    golden[i] = qa * qb;
  }

  auto device = xrt::device(0u);
  xrt::elf ctx_elf{elfFile};
  xrt::hw_context context = xrt::hw_context(device, ctx_elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");

  xrt::bo bo_a = xrt::ext::bo{device, VECTOR_SIZE * sizeof(uint8_t)};
  xrt::bo bo_b = xrt::ext::bo{device, VECTOR_SIZE * sizeof(uint8_t)};
  xrt::bo bo_c = xrt::ext::bo{device, VECTOR_SIZE * sizeof(float)};

  std::memcpy(bo_a.map<uint8_t *>(), input_a.data(), VECTOR_SIZE);
  std::memcpy(bo_b.map<uint8_t *>(), input_b.data(), VECTOR_SIZE);
  float *buf_c = bo_c.map<float *>();
  for (int i = 0; i < VECTOR_SIZE; i++)
    buf_c[i] = NAN;

  bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  kernel(bo_a, bo_b, bo_c).wait2();

  bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  int errors = 0;
  float max_rel_err = 0.0f;
  for (int i = 0; i < VECTOR_SIZE; i++) {
    float diff = std::fabs(buf_c[i] - golden[i]);
    float ref_abs = std::fabs(golden[i]);
    float rel_err = (ref_abs > 1e-6f) ? diff / ref_abs : diff;
    max_rel_err = std::max(max_rel_err, rel_err);

    bool ok = (ref_abs < 1e-6f) ? (diff < 1e-4f) : (rel_err < 1e-3f);
    if (!ok) {
      if (errors < 16)
        std::cout << "  mismatch @" << i << " got=" << buf_c[i]
                  << " ref=" << golden[i] << " rel_err=" << rel_err
                  << " a=" << fp8_e4m3_to_float(input_a[i])
                  << " b=" << fp8_e4m3_to_float(input_b[i]) << "\n";
      errors++;
    }
  }

  std::cout << "Max relative error: " << max_rel_err << "\n";
  if (errors) {
    std::cout << "FAIL (" << errors << " / " << VECTOR_SIZE << " mismatches)"
              << std::endl;
    return 1;
  }
  std::cout << "PASS (all " << VECTOR_SIZE << " outputs match host reference)"
            << std::endl;
  return 0;
}
