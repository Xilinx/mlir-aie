// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Host for the empty-transfer passthrough: for each tile count on the command
// line, build the instruction stream (generate_txn_main_sequence, from
// GEN_HDR), dispatch it and check that the first n tiles of the output are the
// input's and the rest still hold the sentinel. At n = 0 the dispatch must
// complete with the output untouched. argv: n...

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

#include "test_utils.h"

#include GEN_HDR

#ifndef XCLBIN
#define XCLBIN std::string("final.xclbin")
#endif

#ifndef KERNEL_NAME
#define KERNEL_NAME "MLIR_AIE"
#endif

constexpr int TILE_LEN = 256;
constexpr int TILES = 16;
constexpr int32_t SENTINEL = -12345;

int main(int argc, const char *argv[]) {
  xrt::device device = xrt::device(0);
  xrt::xclbin xclbin = xrt::xclbin(XCLBIN);
  std::vector<xrt::xclbin::kernel> xkernels = xclbin.get_kernels();
  xrt::xclbin::kernel xkernel = *std::find_if(
      xkernels.begin(), xkernels.end(), [](xrt::xclbin::kernel &k) {
        return k.get_name().rfind(KERNEL_NAME, 0) == 0;
      });
  device.register_xclbin(xclbin);
  xrt::hw_context context(device, xclbin.get_uuid());
  auto kernel = xrt::kernel(context, xkernel.get_name());

  auto bo_input = xrt::bo(device, TILES * TILE_LEN * sizeof(int32_t),
                          XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
  auto bo_output = xrt::bo(device, TILES * TILE_LEN * sizeof(int32_t),
                           XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
  int32_t *input = bo_input.map<int32_t *>();
  int32_t *output = bo_output.map<int32_t *>();

  bool pass = true;
  for (int arg = 1; arg < argc; arg++) {
    int64_t n = std::atoll(argv[arg]);
    std::optional<std::vector<uint32_t>> instr = generate_txn_main_sequence(n);
    if (!instr) {
      std::cout << "builder refused n=" << n << "\n";
      return 1;
    }
    auto bo_instr = xrt::bo(device, instr->size() * sizeof(int),
                            XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
    memcpy(bo_instr.map<void *>(), instr->data(), instr->size() * sizeof(int));
    for (int i = 0; i < TILES * TILE_LEN; i++) {
      input[i] = arg * 100000 + i;
      output[i] = SENTINEL;
    }
    bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_input.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    bo_output.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto run = kernel(3, bo_instr, instr->size(), bo_input, bo_output);
    ert_cmd_state r = run.wait();
    if (r != ERT_CMD_STATE_COMPLETED) {
      std::cout << "n=" << n << ": kernel did not complete, status " << r
                << "\n";
      return 1;
    }
    bo_output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    int mismatches = 0;
    for (int i = 0; i < TILES * TILE_LEN; i++) {
      int32_t want = i < n * TILE_LEN ? input[i] : SENTINEL;
      mismatches += output[i] != want;
    }
    std::cout << "n=" << n << ": " << instr->size() << " words, " << mismatches
              << " mismatches\n";
    pass &= mismatches == 0;
  }
  std::cout << (pass ? "PASS!" : "FAIL.") << "\n";
  return pass ? 0 : 1;
}
