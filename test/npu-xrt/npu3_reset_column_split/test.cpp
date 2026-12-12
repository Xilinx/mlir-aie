// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Host for npu3_reset_column_split: dispatches kernel main:seq(in, out_a,
// out_b, out_a2) N times back to back. Each dispatch configures A, B, then A
// again, so every configuration follows an in-line partition reset; A writes
// in + 1 and B in + 2. Each run gets its own input and poisoned outputs, and
// every wait is bounded: a hung dispatch is reported as a timeout. It also
// reports the median time per dispatch over runs 1..N-1 (run 0 also loads the
// ELF's first configuration).
//
//   test.exe --elf <full ELF> [--n N] [--timeout-ms T]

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

constexpr int COUNT = 1024;
constexpr size_t BYTES = COUNT * sizeof(int32_t);
constexpr int32_t POISON = (int32_t)0xdeadbeef;
// Every dispatch reconfigures the array three times; a wrong reset can leave
// the device needing a reset, so keep the runs few.
constexpr int MAX_RUNS = 8;
// The outputs of one run: A, B, then A again.
constexpr int NUM_OUT = 3;
constexpr int OUT_K[NUM_OUT] = {1, 2, 1};
constexpr const char *OUT_LABEL[NUM_OUT] = {"A", "B", "A again"};

static int32_t input_value(int run, int i) { return ((run + 1) << 16) | i; }

// Returns true if the output is exact; otherwise prints the first mismatch
// and, if it can tell, which run's input and element the wrong value came
// from.
static bool check_output(int run, int o, const int32_t *out) {
  int k = OUT_K[o];
  int first = -1, bad = 0;
  for (int i = 0; i < COUNT; i++)
    if (out[i] != input_value(run, i) + k) {
      if (first < 0)
        first = i;
      bad++;
    }
  if (!bad)
    return true;
  std::cout << "run " << run << " (" << OUT_LABEL[o] << "): FAIL " << bad << "/"
            << COUNT << " elements wrong, first at index " << first
            << " (got 0x" << std::hex << out[first] << ", expected 0x"
            << input_value(run, first) + k << std::dec << ")";
  if (out[first] == POISON) {
    std::cout << "; output never written\n";
    return false;
  }
  for (int kk : {k, 1, 2}) {
    int32_t v = (int32_t)((uint32_t)out[first] - (uint32_t)kk);
    int src = ((v >> 16) & 0xffff) - 1, elem = v & 0xffff;
    if (src >= 0 && elem < COUNT) {
      std::cout << "; looks like run " << src << " element " << elem << " + "
                << kk;
      break;
    }
  }
  std::cout << "\n";
  return false;
}

[[noreturn]] static void fail_exit(const std::string &what, int code) {
  // Skip XRT destructors: they can block or throw on a hung context.
  std::cout << what << "\nFAIL\n" << std::flush;
  _exit(code);
}

int main(int argc, char **argv) {
  std::string elf_name;
  int n = MAX_RUNS, timeout_ms = 5000;
  auto parse_int = [](const std::string &name, const char *s, long lo,
                      long hi) {
    char *end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end || v < lo || v > hi) {
      std::cerr << "bad value '" << s << "' for " << name << " (expected " << lo
                << ".." << hi << ")\n";
      std::exit(2);
    }
    return (int)v;
  };
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    bool has_val = i + 1 < argc;
    if (a == "--elf" && has_val)
      elf_name = argv[++i];
    else if (a == "--n" && has_val)
      n = parse_int(a, argv[++i], 1, MAX_RUNS);
    // 0 would mean "block forever" in XRT.
    else if (a == "--timeout-ms" && has_val)
      timeout_ms = parse_int(a, argv[++i], 1, 3600000);
    else {
      std::cerr << "usage: " << argv[0]
                << " --elf f [--n N] [--timeout-ms T]\n";
      return 2;
    }
  }
  if (elf_name.empty()) {
    std::cerr << "--elf is required\n";
    return 2;
  }
  std::chrono::milliseconds timeout(timeout_ms);

  auto device = xrt::device(0u);
  xrt::elf elf{elf_name};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:seq");

  std::vector<xrt::bo> bo_in;
  std::vector<std::vector<xrt::bo>> bo_out(NUM_OUT);
  for (int r = 0; r < n; r++) {
    bo_in.emplace_back(xrt::ext::bo{device, BYTES});
    auto *in = bo_in[r].map<int32_t *>();
    for (int i = 0; i < COUNT; i++)
      in[i] = input_value(r, i);
    bo_in[r].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (auto &outs : bo_out) {
      outs.emplace_back(xrt::ext::bo{device, BYTES});
      auto *out = outs[r].map<int32_t *>();
      for (int i = 0; i < COUNT; i++)
        out[i] = POISON;
      outs[r].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
  }

  std::vector<double> run_us;
  try {
    for (int r = 0; r < n; r++) {
      xrt::run run(kernel);
      run.set_arg(0, bo_in[r]);
      for (int o = 0; o < NUM_OUT; o++)
        run.set_arg(1 + o, bo_out[o][r]);
      auto t0 = std::chrono::steady_clock::now();
      run.start();
      if (run.wait2(timeout) == std::cv_status::timeout)
        fail_exit("TIMEOUT: run " + std::to_string(r) + " of " +
                      std::to_string(n) + " did not complete in " +
                      std::to_string(timeout_ms) + " ms",
                  2);
      run_us.push_back(std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - t0)
                           .count());
    }
  } catch (const std::exception &e) {
    fail_exit(std::string("EXCEPTION: ") + e.what(), 3);
  }

  int bad_runs = 0;
  for (int r = 0; r < n; r++) {
    bool ok = true;
    for (int o = 0; o < NUM_OUT; o++) {
      bo_out[o][r].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      if (!check_output(r, o, bo_out[o][r].map<int32_t *>()))
        ok = false;
    }
    if (!ok)
      bad_runs++;
  }
  std::cout << "time: run 0 " << (long)run_us[0] << " us";
  if (n > 1) {
    std::vector<double> rest(run_us.begin() + 1, run_us.end());
    std::sort(rest.begin(), rest.end());
    std::cout << ", runs 1.." << n - 1 << " median "
              << (long)rest[rest.size() / 2] << " us/dispatch";
  }
  std::cout << "\n"
            << n - bad_runs << "/" << n << " runs exact\n"
            << (bad_runs ? "FAIL" : "PASS") << "\n";
  return bad_runs ? 1 : 0;
}
