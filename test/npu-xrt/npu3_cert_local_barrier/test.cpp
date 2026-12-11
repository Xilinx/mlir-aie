// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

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

namespace {

struct Event {
  const char *name;
  uint32_t id;
  // Word that holds the id of the event logged just before this one.
  std::size_t link;
  bool afterBarrier;
};

constexpr std::array<Event, 6> events = {{
    {"A pre", 0xa1, 1, false},
    {"B pre", 0xb1, 2, false},
    {"C pre", 0xc1, 3, false},
    {"A post", 0xa2, 4, true},
    {"B post", 0xb2, 5, true},
    {"C post", 0xc2, 6, true},
}};
constexpr std::size_t numWords = 16;

const Event *findEvent(uint32_t id) {
  for (const Event &event : events)
    if (event.id == id)
      return &event;
  return nullptr;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;

  const char *elfPath = argv[1];
  xrt::device device(0);
  xrt::hw_context context(device, xrt::elf(elfPath));
  xrt::ext::kernel kernel(context, "main:sequence");
  // Hold the buffer as xrt::bo: older XRT releases pass an xrt::ext::bo kernel
  // argument as a scalar.
  xrt::bo output = xrt::ext::bo(device, numWords * sizeof(uint32_t));
  auto *words = output.map<uint32_t *>();
  // Detect a skipped or partial readback, including in the zero-filled gaps.
  std::fill_n(words, numWords, 0xdeadbeefu);
  output.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto run = kernel(output);
  if (run.wait2(std::chrono::seconds(10)) == std::cv_status::timeout) {
    std::fprintf(stderr, "%s timed out waiting for CERT readback\n", elfPath);
    return 1;
  }
  output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // Follow the links back from the latest event. A repeated event would loop,
  // so a walk that ends at 0 after six steps visited each event once.
  std::array<const Event *, events.size()> order{};
  std::size_t count = 0;
  uint32_t id = words[0];
  while (id != 0) {
    const Event *event = findEvent(id);
    if (!event || count == events.size()) {
      std::fprintf(stderr, "unexpected event id 0x%08x in the log\n", id);
      return 1;
    }
    order[events.size() - 1 - count++] = event;
    id = words[event->link];
  }
  if (count != events.size()) {
    std::fprintf(stderr, "the log holds %zu of %zu events\n", count,
                 events.size());
    return 1;
  }

  std::printf("event order:");
  for (const Event *event : order)
    std::printf(" [%s]", event->name);
  std::printf("\n");

  // Without the barrier, job A runs to completion before job B starts, so a
  // post-barrier event precedes B's and C's pre-barrier events.
  bool failed = false;
  bool afterBarrierSeen = false;
  for (const Event *event : order) {
    if (event->afterBarrier) {
      afterBarrierSeen = true;
    } else if (afterBarrierSeen) {
      std::fprintf(stderr, "%s ran after a post-barrier event\n", event->name);
      failed = true;
    }
  }
  for (std::size_t i = events.size() + 1; i < numWords; ++i) {
    if (words[i] != 0) {
      std::fprintf(stderr, "word %zu: got 0x%08x, expected 0\n", i, words[i]);
      failed = true;
    }
  }
  return failed ? 1 : 0;
}
