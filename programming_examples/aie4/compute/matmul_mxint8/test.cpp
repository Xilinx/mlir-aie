//===- test.cpp - XRT host for matmul_mxint8 ------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// XRT host for matmul_mxint8: C[4x64] += A[4x256] * B[256x64], MXINT8 in, fp32
// out; A is 1056 bytes and B 16896 bytes of MX-packed data. The MX packing,
// the decoded reference matmul and the tolerance check are all in this file.
//
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <stdio.h>

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include "../cpu_ref/mx_types.h"

constexpr unsigned M = 4;
constexpr unsigned N = 64;
constexpr unsigned K = 256;
constexpr unsigned K_OUTER = 4;
constexpr unsigned K_INNER = 64;
constexpr unsigned BLOCK_SIZE = 32;
constexpr unsigned MX_VEC_BYTES = 132; // 4 blocks of (1 SF + 32 mantissa)
constexpr unsigned A_MX_BYTES = K_OUTER * (M / 2) * MX_VEC_BYTES; // 1056
constexpr unsigned B_MX_BYTES = K_OUTER * 32 * MX_VEC_BYTES;      // 16896

static void pack_mxint8_vector(const float *elements, uint8_t *packed) {
  unsigned pos = 0;
  for (unsigned b = 0; b < 4; b++) {
    float max_abs = 0.0f;
    for (unsigned i = 0; i < BLOCK_SIZE; i++) {
      float a = fabsf(elements[b * BLOCK_SIZE + i]);
      if (a > max_abs)
        max_abs = a;
    }
    uint8_t shared_exp = float_to_e8m0(max_abs);
    float inv_scale = exp2f(127.0f - (float)shared_exp);
    packed[pos++] = shared_exp;
    for (unsigned i = 0; i < BLOCK_SIZE; i++) {
      float scaled = elements[b * BLOCK_SIZE + i] * inv_scale * 64.0f;
      int val = (int)roundf(scaled);
      if (val > 127)
        val = 127;
      if (val < -128)
        val = -128;
      packed[pos++] = (uint8_t)(int8_t)val;
    }
  }
}

static void unpack_mxint8_vector(const uint8_t *packed, float *elements) {
  unsigned pos = 0;
  for (unsigned b = 0; b < 4; b++) {
    uint8_t shared_exp = packed[pos++];
    float scale = e8m0_to_scale(shared_exp);
    for (unsigned i = 0; i < BLOCK_SIZE; i++) {
      int8_t val = (int8_t)packed[pos++];
      elements[b * BLOCK_SIZE + i] = ((float)val / 64.0f) * scale;
    }
  }
}

int main(int argc, const char *argv[]) {
  const std::string elfFile = (argc > 1) ? argv[1] : "matmul_mxint8.elf";

  float A_float[M * K];
  float B_float[K * N];

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dis(-1.0f, 1.0f);

  for (unsigned i = 0; i < M * K; i++)
    A_float[i] = dis(gen);
  for (unsigned i = 0; i < K * N; i++)
    B_float[i] = dis(gen);

  uint8_t A_mx[A_MX_BYTES];
  uint8_t B_mx[B_MX_BYTES];
  memset(A_mx, 0, sizeof(A_mx));
  memset(B_mx, 0, sizeof(B_mx));

  for (unsigned k = 0; k < K_OUTER; k++) {
    for (unsigned v = 0; v < M / 2; v++) {
      float vec_elements[128];
      unsigned row0 = 2 * v, row1 = 2 * v + 1;
      unsigned k_start = k * K_INNER;
      for (unsigned j = 0; j < K_INNER; j++) {
        vec_elements[j] = A_float[row0 * K + k_start + j];
        vec_elements[K_INNER + j] = A_float[row1 * K + k_start + j];
      }
      unsigned offset = (k * (M / 2) + v) * MX_VEC_BYTES;
      pack_mxint8_vector(vec_elements, &A_mx[offset]);
    }
  }

  for (unsigned k = 0; k < K_OUTER; k++) {
    for (unsigned j = 0; j < 32; j++) {
      float vec_elements[128];
      unsigned col0 = 2 * j;
      unsigned col1 = 2 * j + 1;
      unsigned k_start = k * K_INNER;
      for (unsigned kk = 0; kk < K_INNER; kk++) {
        vec_elements[kk] = B_float[(k_start + kk) * N + col0];
        vec_elements[K_INNER + kk] = B_float[(k_start + kk) * N + col1];
      }
      unsigned offset = (k * 32 + j) * MX_VEC_BYTES;
      pack_mxint8_vector(vec_elements, &B_mx[offset]);
    }
  }

  float A_decoded[M * K], B_decoded[K * N];

  for (unsigned k = 0; k < K_OUTER; k++) {
    for (unsigned v = 0; v < M / 2; v++) {
      float vec_elements[128];
      unsigned offset = (k * (M / 2) + v) * MX_VEC_BYTES;
      unpack_mxint8_vector(&A_mx[offset], vec_elements);
      unsigned row0 = 2 * v, row1 = 2 * v + 1;
      unsigned k_start = k * K_INNER;
      for (unsigned j = 0; j < K_INNER; j++) {
        A_decoded[row0 * K + k_start + j] = vec_elements[j];
        A_decoded[row1 * K + k_start + j] = vec_elements[K_INNER + j];
      }
    }
  }

  for (unsigned k = 0; k < K_OUTER; k++) {
    for (unsigned j = 0; j < 32; j++) {
      float vec_elements[128];
      unsigned offset = (k * 32 + j) * MX_VEC_BYTES;
      unpack_mxint8_vector(&B_mx[offset], vec_elements);
      unsigned col0 = 2 * j;
      unsigned col1 = 2 * j + 1;
      unsigned k_start = k * K_INNER;
      for (unsigned kk = 0; kk < K_INNER; kk++) {
        B_decoded[(k_start + kk) * N + col0] = vec_elements[kk];
        B_decoded[(k_start + kk) * N + col1] = vec_elements[K_INNER + kk];
      }
    }
  }

  float C_ref[M * N];
  memset(C_ref, 0, sizeof(C_ref));
  for (unsigned m = 0; m < M; m++)
    for (unsigned n = 0; n < N; n++)
      for (unsigned k = 0; k < K; k++)
        C_ref[m * N + n] += A_decoded[m * K + k] * B_decoded[k * N + n];

  auto device = xrt::device(0u);
  xrt::elf ctx_elf{elfFile};
  xrt::hw_context context = xrt::hw_context(device, ctx_elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");

  xrt::bo bo_a = xrt::ext::bo{device, A_MX_BYTES};
  xrt::bo bo_b = xrt::ext::bo{device, B_MX_BYTES};
  xrt::bo bo_c = xrt::ext::bo{device, M * N * sizeof(float)};

  std::memcpy(bo_a.map<uint8_t *>(), A_mx, A_MX_BYTES);
  std::memcpy(bo_b.map<uint8_t *>(), B_mx, B_MX_BYTES);
  uint32_t *buf_c_words = bo_c.map<uint32_t *>();
  for (unsigned i = 0; i < M * N; i++)
    buf_c_words[i] = 0xdeadbeefu;

  bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  kernel(bo_a, bo_b, bo_c).wait2();

  bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  float C_hw[M * N];
  std::memcpy(C_hw, bo_c.map<void *>(), M * N * sizeof(float));

  uint32_t errs = 0;
  float max_rel_err = 0.0f;
  for (unsigned i = 0; i < M * N; i++) {
    float diff = fabsf(C_hw[i] - C_ref[i]);
    float ref_abs = fabsf(C_ref[i]);
    float rel_err = (ref_abs > 1e-6f) ? diff / ref_abs : diff;
    if (rel_err > max_rel_err)
      max_rel_err = rel_err;

    // Negated pass condition, so a NaN result counts as a mismatch.
    if (!(rel_err <= 0.05f || diff <= 0.1f)) {
      errs++;
      if (errs <= 10)
        printf("ERROR @ [%d][%d]: got %.6f, expected %.6f (rel=%.6f)\n", i / N,
               i % N, C_hw[i], C_ref[i], rel_err);
    }
  }

  printf("C[0][0] hw=%.6f ref=%.6f   C[3][63] hw=%.6f ref=%.6f\n", C_hw[0],
         C_ref[0], C_hw[M * N - 1], C_ref[M * N - 1]);
  printf("Max relative error: %.8f\n", max_rel_err);

  if (!errs) {
    printf("PASS (all %u outputs within tolerance)\n", M * N);
    return 0;
  }
  printf("FAIL (%u/%u errors)\n", errs, M * N);
  return 1;
}
