//===- cert_verify_remotebar.mlir ------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// G-uC / rendezvous: a cert.remote_barrier must actually rendezvous. Every uC
// in the party_mask must be present AND have a matching remote_barrier with the
// same id/mask; each participant sets its own bit.

// RUN: aie-opt --aie-cert-verify --split-input-file --verify-diagnostics %s

// Positive: uCs 0 and 1 both have remote_barrier(rb1, 0x3); masks agree, own bits
// set -> OK.
aie.device(xcve3858) {
  aiex.cert.attach_to_group(0) {
    aiex.cert.job(0) {
      aiex.cert.remote_barrier(rb1, 0x3)
    }
  }
  aiex.cert.attach_to_group(1) {
    aiex.cert.job(1) {
      aiex.cert.remote_barrier(rb1, 0x3)
    }
  }
}

// -----

// Negative: mask 0x5 references uC 2, which has no group -> error.
aie.device(xcve3858) {
  aiex.cert.attach_to_group(0) {
    aiex.cert.job(0) {
      // expected-error@+1 {{party_mask references uC 2 which is not present in the design}}
      aiex.cert.remote_barrier(rb1, 0x5)
    }
  }
  aiex.cert.attach_to_group(1) {
    aiex.cert.job(1) {
      aiex.cert.write32(0x2000, 43)
    }
  }
}

// -----

// Negative (the key rendezvous check): uC 0 waits on remote_barrier(rb1, 0x3) but
// uC 1 has no matching barrier -> uC 0 would wait forever.
aie.device(xcve3858) {
  aiex.cert.attach_to_group(0) {
    aiex.cert.job(0) {
      // expected-error@+1 {{party_mask includes uC 1 but that uC has no matching remote_barrier(rb1) to rendezvous with}}
      aiex.cert.remote_barrier(rb1, 0x3)
    }
  }
  aiex.cert.attach_to_group(1) {
    aiex.cert.job(1) {
      aiex.cert.write32(0x2000, 43)
    }
  }
}

// -----

// Negative: both uCs participate, but uC 0's own bit is not set in the mask.
aie.device(xcve3858) {
  aiex.cert.attach_to_group(0) {
    aiex.cert.job(0) {
      // expected-error@+1 {{on uC 0 excludes its own uC from party_mask}}
      aiex.cert.remote_barrier(rb1, 0x2)
    }
  }
  aiex.cert.attach_to_group(1) {
    aiex.cert.job(1) {
      aiex.cert.remote_barrier(rb1, 0x2)
    }
  }
}

// -----

// Positive: the shape the column split of an expanded partition reset
// generates, on uCs 0, 2 and 4. Each of two sites has a start and a join
// barrier of its own, and one page per site on uCs 2 and 4. The last site has
// no join.
aie.device(xcve3858) {
  aiex.cert.job(0) {
    aiex.cert.remote_barrier(rb6, 0x15)
    aiex.cert.write32(0x1000, 1)
    aiex.cert.remote_barrier(rb5, 0x15)
    aiex.cert.remote_barrier(rb4, 0x15)
    aiex.cert.write32(0x1004, 2)
  }
  aiex.cert.attach_to_group(2) {
    aiex.cert.page {
      aiex.cert.job(1) {
        aiex.cert.remote_barrier(rb6, 0x15)
        aiex.cert.write32(0x2001000, 1)
        aiex.cert.remote_barrier(rb5, 0x15)
      }
    }
    aiex.cert.page {
      aiex.cert.job(2) {
        aiex.cert.remote_barrier(rb4, 0x15)
        aiex.cert.write32(0x2001004, 2)
      }
    }
  }
  aiex.cert.attach_to_group(4) {
    aiex.cert.page {
      aiex.cert.job(3) {
        aiex.cert.remote_barrier(rb6, 0x15)
        aiex.cert.write32(0x4001000, 1)
        aiex.cert.remote_barrier(rb5, 0x15)
      }
    }
    aiex.cert.page {
      aiex.cert.job(4) {
        aiex.cert.remote_barrier(rb4, 0x15)
        aiex.cert.write32(0x4001004, 2)
      }
    }
  }
}
