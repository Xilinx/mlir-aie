//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt --verify-diagnostics --split-input-file %s

// 300 f32 = 1200 bytes into 256-byte objects: the last one never fills.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<300xf32>) {
      // expected-error@+1 {{moves 1200 bytes through objectFIFO @of, which is not a whole number of its 256-byte objects}}
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<300xf32> offset = 0 len = 300 sizes = [1, 1, 1, 300] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// 256 f32 = 1024 bytes is exactly 4 objects.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<256xf32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<256xf32> offset = 0 len = 256 sizes = [1, 1, 1, 256] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// Only the extent is compared, not the element type: 256 i8 is one object of
// 64 i32.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<256xi8>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<256xi8> offset = 0 len = 256 sizes = [1, 1, 1, 256] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// The repeat count multiplies the transfer: 4 issues of 64 bytes is one object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 16 sizes = [1, 1, 4, 4] strides = [0, 0, 4, 1])
        aie.end
      } {repeat_count = 3 : i32}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A sub-byte element counts as the whole byte it occupies on both sides:
// 3 i4 is 3 bytes against 2-byte objects.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<2xi4>>
    aie.runtime_sequence(%arg0: memref<3xi4>) {
      // expected-error@+1 {{moves 3 bytes through objectFIFO @of, which is not a whole number of its 2-byte objects}}
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<3xi4> offset = 0 len = 3 sizes = [1, 1, 1, 3] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A fill is measured against the consumer's object: 32 i32 is one 128-byte
// consumer object, though only half a producer object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>> -> !aie.objectfifo<memref<32xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A drain is measured against the producer's object, the unit the producer
// sends in.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t02, {%t00}, 2 : i32) : !aie.objectfifo<memref<64xi32>> -> !aie.objectfifo<memref<32xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>) {
      // expected-error@+1 {{moves 128 bytes through objectFIFO @of, which is not a whole number of its 256-byte objects}}
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A padding producer sends more than its object holds, so it is not checked.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    aie.objectfifo @of(%t01 dimensionsToStream [<size = 8, stride = 8>, <size = 8, stride = 1>], {%t00}, 2 : i32) {padDimensions = #aie<bd_pad_layout_array[<const_pad_before = 0, const_pad_after = 1>, <const_pad_before = 0, const_pad_after = 0>]>} : !aie.objectfifo<memref<64xi8>>
    aie.runtime_sequence(%arg0: memref<72xi8>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<72xi8> offset = 0 len = 72 sizes = [1, 1, 1, 72] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A runtime repeat count leaves nothing constant to compare.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<300xf32>, %n: i32) {
      %t = aiex.dma_configure_task_for @of repeat %n : i32 {
        aie.dma_bd(%arg0 : memref<300xf32> offset = 0 len = 300 sizes = [1, 1, 1, 300] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A repeat on dma_start_task re-runs the task: two starts of half an object
// are one whole object, so the task alone is not checked.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t) {repeat_count = 1 : i32}
    }
  }
}

// -----

// Two fills of half an object, from two host buffers, concatenate into one.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>, %arg1: memref<32xi32>) {
      %t0 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t0)
      %t1 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg1 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t1)
    }
  }
}

// -----

// Two drains of half an object split it across two host buffers.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t02, {%t00}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>, %arg1: memref<32xi32>) {
      %t0 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t0)
      %t1 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg1 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t1)
      aiex.dma_await_task(%t1)
    }
  }
}

// -----

// Half an object then a whole one leaves the second object half full. The
// first partial transfer reports, once.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>, %arg1: memref<64xi32>) {
      // expected-error@+1 {{moves 128 bytes through objectFIFO @of, which, with this runtime sequence's other transfers through it (384 bytes in all), is not a whole number of its 256-byte objects}}
      %t0 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t0)
      %t1 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg1 : memref<64xi32> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t1)
    }
  }
}

// -----

// A transfer in a loop has no static count to sum, so it is not checked.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %t = aiex.dma_configure_task_for @of {
          aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
          aie.end
        }
        aiex.dma_start_task(%t)
      }
    }
  }
}

// -----

// An omitted len implies the whole buffer, as DMABDOp::getLenInBytes()
// assumes: 300 f32 (1200 bytes) into 256-byte objects ends mid-object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<300xf32>) {
      // expected-error@+1 {{moves 1200 bytes through objectFIFO @of, which is not a whole number of its 256-byte objects}}
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<300xf32>)
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A linked fifo's far-end BD is sized by the link's shared pool rather than
// this fifo's own type: @of_out's larger 96-i32 objects own the pool, so 96
// i32 is whole, though not whole 64-i32 (256-byte) @of_in objects.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of_in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @of_out(%t01, {%t02}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// The link's owner side (@of_in, the larger of the two and so the pool's
// real size) is still checked even though the sizes differ: a transfer that
// doesn't cover its own 384-byte objects is rejected, not waved through just
// because @of_out is a different (smaller) size.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of_in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo @of_out(%t01, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      // expected-error@+1 {{moves 256 bytes through objectFIFO @of_in, which is not a whole number of its 384-byte objects}}
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A distribute link's single combined side owns the pool at its own declared
// size, unlike the several small sides whose segments are offset-derived: a
// transfer through @of_in that doesn't cover its own 512-byte objects is
// still rejected, even though @of_in and its smaller outputs are unequal
// sizes (which would otherwise defer the check entirely).
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @of_in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @of_out0(%t01, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @of_out1(%t01, {%t03}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out0, @of_out1]([] [0, 64])
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      // expected-error@+1 {{moves 384 bytes through objectFIFO @of_in, which is not a whole number of its 512-byte objects}}
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A start inside a loop may run more than once, so it is not summed as one
// execution: two issues of half an object (started lexically once, inside a
// two-iteration loop) are not flagged, though the configuring task itself
// stays in the sequence's entry block.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        aiex.dma_start_task(%t)
      }
    }
  }
}

// -----

// A cyclic BD chain runs indefinitely, so walking its body once isn't its
// true extent: this self-looping 32-i32 BD is not flagged, though 128 bytes
// alone is not a whole 256-byte object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.next_bd ^loop
      ^loop:
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.next_bd ^loop
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// Only the chain reachable from the entry is queued at a start: the
// disconnected self-looping block never streams, so 128 bytes is all that
// moves, not a whole 256-byte object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      // expected-error@+1 {{moves 128 bytes through objectFIFO @of, which is not a whole number of its 256-byte objects}}
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      ^orphan:
        aie.dma_bd(%arg0 : memref<64xi32> offset = 32 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.next_bd ^orphan
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// The same disconnected block doesn't count against a whole entry chain
// either: 256 bytes stream, not 384.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      ^orphan:
        aie.dma_bd(%arg0 : memref<96xi32> offset = 64 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.next_bd ^orphan
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A pinned next_bd_id chains outside the block successors, so the chain's
// extent can't be followed and is not checked.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1]) {bd_id = 0 : i32, next_bd_id = 1 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A scratchpad length_parameter lengthens the BD at run time, so its static
// len alone is not the transfer's extent and is not checked: 32 i32 plus
// n * 32-i32 units is unknown, though 32 i32 alone is not a whole object.
module {
  aiex.scratchpad_parameter @n : i32
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
            {length_parameter = @n, length_unit = 32 : i32}
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A negative repeat_count is rejected at its own op, rather than folding to a
// bogus negative byte count that happens to clear the modulus check below.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      // expected-error@+1 {{attribute 'repeat_count' failed to satisfy constraint: 32-bit signless integer attribute whose value is non-negative}}
      } {repeat_count = -2 : i32}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// An omitted len's implicit whole-buffer element count stays a true int64:
// past INT32_MAX elements it must not wrap into a garbled (and possibly
// falsely-whole) byte count.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<3000000001xi8>) {
      // expected-error@+1 {{moves 3000000001 bytes through objectFIFO @of, which is not a whole number of its 256-byte objects}}
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<3000000001xi8>)
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// An explicit len is unsigned, as DMABDOp::getLenInBytes() reads it: 3e9 i8
// is 2,500,000 whole 1200-byte objects, not a negative byte count.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<1200xi8>>
    aie.runtime_sequence(%arg0: memref<3000000000xi8>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<3000000000xi8> offset = 0 len = 3000000000)
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A byte count past INT64_MAX is not checked, rather than wrapping: 2.4e10
// bytes repeated 1e9 + 1 times is whole 300-byte objects, which a wrapped
// count is not.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<300xi8>>
    aie.runtime_sequence(%arg0: memref<3000000000xi64>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<3000000000xi64> offset = 0 len = 3000000000)
        aie.end
      } {repeat_count = 1000000000 : i32}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// With runtime sizes, an omitted len is their inner extent, not the whole
// 300-i32 buffer, so it is not checked: %n = 64 fills one whole object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<300xi32>, %n: i64) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<300xi32> offset = 0 sizes = [1, 1, 1, %n] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A plain link's pool owner is picked by element count, as createLinkPools
// does: @of_in's 128 i8 outnumber @of_out's 64 i32, so the pool (and the
// memtile BD @of_out drains from) holds 128 bytes, and a 128-byte drain is
// whole though @of_out declares 256-byte objects.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of_in(%t02, {%t01}, 2 : i32) : !aie.objectfifo<memref<128xi8>>
    aie.objectfifo @of_out(%t01, {%t00}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<32xi32>) {
      %t = aiex.dma_configure_task_for @of_out {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A linked fill lands in the link's pool, sized by its owner's declared type
// rather than the fill's consumerElemType: @of_in owns a 256-byte pool, so a
// 128-byte fill (one 32-i32 consumer object) leaves its BD incomplete.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of_in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<64xi32>> -> !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @of_out(%t01, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<32xi32>) {
      // expected-error@+1 {{moves 128 bytes through objectFIFO @of_in, which is not a whole number of its 256-byte objects}}
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A dma_memcpy_nd through the same fifo shares its objects too and counts
// toward the total: 128 bytes from the task plus 128 from the memcpy fill one
// 256-byte object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 32][1, 1, 1, 32][0, 0, 0, 1]) {id = 1 : i64, metadata = @of} : memref<64xi32>
    }
  }
}

// -----

// A task that is never started streams nothing, so it doesn't hide the other
// transfer's partial object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>, %arg1: memref<32xi32>) {
      // expected-error@+1 {{moves 128 bytes through objectFIFO @of, which is not a whole number of its 256-byte objects}}
      %t0 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t0)
      %t1 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg1 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
    }
  }
}

// -----

// A task value forwarded through scf.if is started again under another name,
// so its starts can't be counted: the two starts here move one whole object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>, %n: i32) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
      %c0 = arith.constant 0 : i32
      %again = arith.cmpi ne, %n, %c0 : i32
      %u = scf.if %again -> (index) {
        scf.yield %t : index
      } else {
        scf.yield %t : index
      }
      aiex.dma_start_task(%u)
    }
  }
}

// -----

// A broadcast fill reaches every consumer's BD: the memtile's lands in the
// 384-byte link pool @of_out owns, but the core's in its own pool of 256-byte
// @of_in objects, so 384 bytes leaves the core's second object incomplete.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @of_in(%t00, {%t01, %t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @of_out(%t01, {%t03}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      // expected-error@+1 {{moves 384 bytes through objectFIFO @of_in, which is not a whole number of its 256-byte objects}}
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// The same broadcast with 768 bytes completes both consumers' BDs: two
// 384-byte link-pool objects and three 256-byte core objects.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @of_in(%t00, {%t01, %t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @of_out(%t01, {%t03}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<192xi32>) {
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<192xi32> offset = 0 len = 192 sizes = [1, 1, 1, 192] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A broadcast drain's producer off the link's shared tile keeps its own pool of
// 256-byte @of_in objects, whatever the 384-byte link pool @of_out owns, so 384
// bytes leaves the core's second object incomplete.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @of_in(%t02, {%t01, %t00}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @of_out(%t01, {%t03}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      // expected-error@+1 {{moves 384 bytes through objectFIFO @of_in, which is not a whole number of its 256-byte objects}}
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A broadcast stalls on its slowest consumer, so the memtile receives only
// what the shim drains: 512 bytes completes two of the core's objects but
// leaves the second 384-byte link-pool object incomplete.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @of_in(%t02, {%t01, %t00}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @of_out(%t01, {%t03}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<128xi32>) {
      // expected-error@+1 {{moves 512 bytes through objectFIFO @of_in, which is not a whole number of its 384-byte objects}}
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<128xi32> offset = 0 len = 128 sizes = [1, 1, 1, 128] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// The same broadcast drain with 768 bytes completes three of the core's
// objects and two of the memtile's.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @of_in(%t02, {%t01, %t00}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @of_out(%t01, {%t03}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<192xi32>) {
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<192xi32> offset = 0 len = 192 sizes = [1, 1, 1, 192] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// The fifo verifier rejects a dynamically-shaped object type, which only the
// generic form can spell, before the link pool's owner is sized from it.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of_in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    // expected-error@+1 {{type should be static shaped memref, but got 'memref<?xi32>'}}
    "aie.objectfifo"(%t01, %t02) <{dimensionsFromStreamPerConsumer = #aie<bd_dim_layout_array_array[[]]>, dimensionsToStream = #aie<bd_dim_layout_array[]>, disable_synchronization = false, elemNumber = 2 : i32, elemType = !aie.objectfifo<memref<?xi32>>, plio = false, sym_name = "of_out", via_DMA = false}> : (index, index) -> ()
    aie.objectfifo.link [@of_in] -> [@of_out]([] [])
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      %t = aiex.dma_configure_task_for @of_in {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// An object whose byte size passes INT64_MAX is not checked, rather than
// wrapping: 2^61 + 1 i64 would wrap to an 8-byte object that 12 bytes misses.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<2305843009213693953xi64>>
    aie.runtime_sequence(%arg0: memref<3xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<3xi32> offset = 0 len = 3)
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A BD chain started for the fifo shares its objects too, so the sequence's
// total is unknown: 128 bytes from the task plus 128 from the chain fill one
// 256-byte object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.bd_chain @half(%buf: memref<32xi32>) {
      aie.dma_bd(%buf : memref<32xi32> offset = 0 len = 32)
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<32xi32>, %arg1: memref<32xi32>) {
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
      %c = aiex.dma_start_bd_chain_for @half(%arg1) : (memref<32xi32>) for @of
    }
  }
}

// -----

// A dma_channel_reset_for re-arms the fifo's far ends and drops a partly
// filled object, but it doesn't block, so which bytes land before it isn't
// static: half an object, a reset and a whole one are not summed to 384 bytes,
// and are not checked.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<32xi32>, %arg1: memref<64xi32>) {
      %t0 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      %t1 = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg1 : memref<64xi32> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t0)
      aiex.dma_await_task(%t0)
      aiex.dma_channel_reset_for(@of)
      aiex.dma_start_task(%t1)
      aiex.dma_await_task(%t1)
    }
  }
}

// -----

// A distribute's combined end is a chain of per-segment BDs, each with its
// own locks, not one BD over the pool object: 192 i32 ends on segment 0 of
// the second object, so it fills three whole 64-i32 segment BDs.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    aie.objectfifo @in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @out0(%t01, {%t00}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @out1(%t01, {%t00}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo.link [@in] -> [@out0, @out1]([] [0, 64])
    aie.runtime_sequence(%a: memref<192xi32>, %b: memref<128xi32>, %c: memref<64xi32>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<192xi32> offset = 0 len = 192 sizes = [1, 1, 1, 192] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
      %d0 = aiex.dma_configure_task_for @out0 {
        aie.dma_bd(%b : memref<128xi32> offset = 0 len = 128 sizes = [1, 1, 1, 128] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%d0)
      %d1 = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%c : memref<64xi32> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%d1)
      aiex.dma_await_task(%d0)
      aiex.dma_await_task(%d1)
    }
  }
}

// -----

// Unequal segments end at their ordered boundaries, not at multiples of a
// common divisor: segments of 96 and 32 i32 end at bytes 384 and 512 of each
// object, so 64 i32 stops inside segment 0, though 256 divides by 128.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @out0(%t01, {%t02}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo @out1(%t01, {%t03}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@in] -> [@out0, @out1]([] [0, 96])
    aie.runtime_sequence(%a: memref<64xi32>) {
      // expected-error@+1 {{moves 256 bytes through objectFIFO @in, which is not a whole number of its 512-byte objects and doesn't end on a segment boundary (segments of 384, 128 bytes)}}
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<64xi32> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A join's combined end steps through the same ordered segments: a 96-i32
// drain completes segment 0 of the first object.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    aie.objectfifo @in0(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo @in1(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @out(%t01, {%t00}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo.link [@in0, @in1] -> [@out]([0, 96] [])
    aie.runtime_sequence(%a: memref<96xi32>, %b: memref<32xi32>, %c: memref<96xi32>) {
      %f0 = aiex.dma_configure_task_for @in0 {
        aie.dma_bd(%a : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%f0)
      %f1 = aiex.dma_configure_task_for @in1 {
        aie.dma_bd(%b : memref<32xi32> offset = 0 len = 32 sizes = [1, 1, 1, 32] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%f1)
      %t = aiex.dma_configure_task_for @out {
        aie.dma_bd(%c : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
      aiex.dma_await_task(%t)
    }
  }
}

// -----

// A small end of a distribute is a chain over its own segment, so it is
// checked against the segment: 48 i32 is not a whole 32-i32 segment.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    aie.objectfifo @in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @out0(%t01, {%t00}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo @out1(%t01, {%t00}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@in] -> [@out0, @out1]([] [0, 96])
    aie.runtime_sequence(%a: memref<48xi32>) {
      // expected-error@+1 {{moves 192 bytes through objectFIFO @out1, which is not a whole number of its 128-byte objects}}
      %t = aiex.dma_configure_task_for @out1 {
        aie.dma_bd(%a : memref<48xi32> offset = 0 len = 48 sizes = [1, 1, 1, 48] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// Segment boundaries don't add up the way whole objects do: each 96-i32 fill
// ends on segment 0's boundary, but together they stop 256 bytes into the
// second object's segment 0. The first transfer reports.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @out0(%t01, {%t02}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo @out1(%t01, {%t03}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@in] -> [@out0, @out1]([] [0, 96])
    aie.runtime_sequence(%a: memref<96xi32>, %b: memref<96xi32>) {
      // expected-error@+1 {{moves 384 bytes through objectFIFO @in, which, with this runtime sequence's other transfers through it (768 bytes in all), is not a whole number of its 512-byte objects and doesn't end on a segment boundary (segments of 384, 128 bytes)}}
      %t0 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t0)
      %t1 = aiex.dma_configure_task_for @in {
        aie.dma_bd(%b : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t1)
    }
  }
}

// -----

// A link's repeat_count sends each of its output's segment BDs that many
// times in a row, so a repeated join's drain ends BDs at bytes 384, 768, 896
// and 1024 of each object: 512 bytes stops inside segment 0's second copy.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    aie.objectfifo @in0(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo @in1(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @out(%t01, {%t00}, 2 : i32) {repeat_count = 2 : i32} : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo.link [@in0, @in1] -> [@out]([0, 96] [])
    aie.runtime_sequence(%a: memref<128xi32>) {
      // expected-error@+1 {{moves 512 bytes through objectFIFO @out, which is not a whole number of its 1024-byte objects and doesn't end on a segment boundary (segments of 384, 128 bytes, each sent 2 times in a row)}}
      %t = aiex.dma_configure_task_for @out {
        aie.dma_bd(%a : memref<128xi32> offset = 0 len = 128 sizes = [1, 1, 1, 128] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// The same repeated join's 768-byte drain ends with segment 0's second copy.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    aie.objectfifo @in0(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo @in1(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo @out(%t01, {%t00}, 2 : i32) {repeat_count = 2 : i32} : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo.link [@in0, @in1] -> [@out]([0, 96] [])
    aie.runtime_sequence(%a: memref<192xi32>) {
      %t = aiex.dma_configure_task_for @out {
        aie.dma_bd(%a : memref<192xi32> offset = 0 len = 192 sizes = [1, 1, 1, 192] strides = [0, 0, 0, 1])
        aie.end
      } {issue_token = true}
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A link's repeat_count repeats only its outputs' BDs: a repeated
// distribute's combined fill still steps through each segment once, so 512
// bytes fills one whole object, though repeating segments 384 and 128 would
// end BDs at 384, 768, 896 and 1024 instead.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    %t03 = aie.tile(0, 3)
    aie.objectfifo @in(%t00, {%t01}, 2 : i32) : !aie.objectfifo<memref<128xi32>>
    aie.objectfifo @out0(%t01, {%t02}, 2 : i32) {repeat_count = 2 : i32} : !aie.objectfifo<memref<96xi32>>
    aie.objectfifo @out1(%t01, {%t03}, 2 : i32) {repeat_count = 2 : i32} : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@in] -> [@out0, @out1]([] [0, 96])
    aie.runtime_sequence(%a: memref<128xi32>) {
      %t = aiex.dma_configure_task_for @in {
        aie.dma_bd(%a : memref<128xi32> offset = 0 len = 128 sizes = [1, 1, 1, 128] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// @x is broadcast to joins on two mem tiles whose slots for it differ: one
// 16-i32 object on m0, two (32 i32) on m1. One object through @x leaves m1's
// 128-byte BD half full, whichever link comes first.
module {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    %t0 = aie.tile(0, 2)
    %t1 = aie.tile(1, 2)
    aie.objectfifo @x(%s0, {%m0, %m1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%s1, {%m0, %m1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%m0, {%t0}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@x, @y] -> [@a] ([0, 16] [])
    aie.objectfifo @b(%m1, {%t1}, 2 : i32) : !aie.objectfifo<memref<48xi32>>
    aie.objectfifo.link [@x, @y] -> [@b] ([0, 32] [])
    aie.runtime_sequence(%arg0: memref<16xi32>) {
      // expected-error@+1 {{moves 64 bytes through objectFIFO @x, which is not a whole number of its 128-byte objects}}
      %t = aiex.dma_configure_task_for @x {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16 sizes = [1, 1, 1, 16] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

module {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %s1 = aie.tile(1, 0)
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    %t0 = aie.tile(0, 2)
    %t1 = aie.tile(1, 2)
    aie.objectfifo @x(%s0, {%m0, %m1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @y(%s1, {%m0, %m1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @b(%m1, {%t1}, 2 : i32) : !aie.objectfifo<memref<48xi32>>
    aie.objectfifo.link [@x, @y] -> [@b] ([0, 32] [])
    aie.objectfifo @a(%m0, {%t0}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@x, @y] -> [@a] ([0, 16] [])
    aie.runtime_sequence(%arg0: memref<16xi32>) {
      // expected-error@+1 {{moves 64 bytes through objectFIFO @x, which is not a whole number of its 128-byte objects}}
      %t = aiex.dma_configure_task_for @x {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16 sizes = [1, 1, 1, 16] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// Two plain links read @x on two mem tiles, a 64-byte object on m0 and a
// 128-byte pool on m1: one 64-byte object leaves m1's BD half full.
module {
  aie.device(npu2) {
    %s0 = aie.tile(0, 0)
    %m0 = aie.tile(0, 1)
    %m1 = aie.tile(1, 1)
    %t0 = aie.tile(0, 2)
    %t1 = aie.tile(1, 2)
    aie.objectfifo @x(%s0, {%m0, %m1}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @a(%m0, {%t0}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo.link [@x] -> [@a] ([] [])
    aie.objectfifo @b(%m1, {%t1}, 2 : i32) : !aie.objectfifo<memref<32xi32>>
    aie.objectfifo.link [@x] -> [@b] ([] [])
    aie.runtime_sequence(%arg0: memref<16xi32>) {
      // expected-error@+1 {{moves 64 bytes through objectFIFO @x, which is not a whole number of its 128-byte objects}}
      %t = aiex.dma_configure_task_for @x {
        aie.dma_bd(%arg0 : memref<16xi32> offset = 0 len = 16 sizes = [1, 1, 1, 16] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A dma_memcpy_nd alone: 432 i32 into 1776-element objects never completes one.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 1 : i32) : !aie.objectfifo<memref<1776xi32>>
    aie.runtime_sequence(%arg0: memref<1776xi32>) {
      // expected-error @+1 {{moves 1728 bytes through objectFIFO @of, which is not a whole number of its 7104-byte objects}}
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 432][0, 0, 0, 1]) {id = 0 : i64, metadata = @of} : memref<1776xi32>
    }
  }
}

// -----

// A memcpy and a task, 128 bytes each, leave a 384-byte total mid-object; the
// first transfer through the fifo reports it.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      // expected-error @+1 {{with this runtime sequence's other transfers through it (384 bytes in all), is not a whole number of its 256-byte objects}}
      aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1]) {id = 0 : i64, metadata = @of} : memref<64xi32>
      %t = aiex.dma_configure_task_for @of {
        aie.dma_bd(%arg0 : memref<64xi32> offset = 0 len = 64 sizes = [1, 1, 1, 64] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A memcpy in a loop has no static count to sum, so the total isn't checked.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @of(%t00, {%t02}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.runtime_sequence(%arg0: memref<64xi32>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c0 to %c3 step %c1 {
        aiex.npu.dma_memcpy_nd(%arg0[0, 0, 0, 0][1, 1, 1, 32][0, 0, 0, 1]) {id = 0 : i64, metadata = @of} : memref<64xi32>
      }
    }
  }
}

// -----

// A link whose output walks the stream drains one output object per memtile
// BD: @kept takes rows {0, 1, 4, 5} of each 8-row @made object as a 4-row
// object, so a drain of three (384 bytes) ends on a BD, though it is not a
// whole number of @made's 256-byte objects.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @kept(%t01 dimensionsToStream [<size = 2, stride = 64>, <size = 2, stride = 32>, <size = 2, stride = 8>, <size = 8, stride = 1>], {%t00}, 2 : i32) : !aie.objectfifo<memref<4x8xi32>>
    aie.objectfifo @made(%t02, {%t01}, 1 : i32) : !aie.objectfifo<memref<8x8xi32>>
    aie.objectfifo.link [@made] -> [@kept]([] [0])
    aie.core(%t02) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c0 to %c3 step %c1 {
        %0 = aie.objectfifo.acquire @made(Produce, 1) : memref<8x8xi32>
        aie.objectfifo.release @made(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<96xi32>) {
      %t = aiex.dma_configure_task_for @kept {
        aie.dma_bd(%arg0 : memref<96xi32> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// A drain ending inside a forwarded object never completes its BD.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @kept(%t01 dimensionsToStream [<size = 2, stride = 64>, <size = 2, stride = 32>, <size = 2, stride = 8>, <size = 8, stride = 1>], {%t00}, 2 : i32) : !aie.objectfifo<memref<4x8xi32>>
    aie.objectfifo @made(%t02, {%t01}, 1 : i32) : !aie.objectfifo<memref<8x8xi32>>
    aie.objectfifo.link [@made] -> [@kept]([] [0])
    aie.core(%t02) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %0 = aie.objectfifo.acquire @made(Produce, 1) : memref<8x8xi32>
        aie.objectfifo.release @made(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<48xi32>) {
      // expected-error@+1 {{moves 192 bytes through objectFIFO @kept, which is not a whole number of its 128-byte buffer descriptors}}
      %t = aiex.dma_configure_task_for @kept {
        aie.dma_bd(%arg0 : memref<48xi32> offset = 0 len = 48 sizes = [1, 1, 1, 48] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// Each forwarded object's BD moves the walk's 32 elements of the pool's i32,
// 128 bytes, though @kept declares 32 i16 (64 bytes): a drain of 96 i16 (192
// bytes) ends inside the second BD, which the refusal names by the BD.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @kept(%t01 dimensionsToStream [<size = 2, stride = 64>, <size = 2, stride = 32>, <size = 2, stride = 8>, <size = 8, stride = 1>], {%t00}, 2 : i32) : !aie.objectfifo<memref<32xi16>>
    aie.objectfifo @made(%t02, {%t01}, 1 : i32) : !aie.objectfifo<memref<8x8xi32>>
    aie.objectfifo.link [@made] -> [@kept]([] [0])
    aie.core(%t02) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c0 to %c3 step %c1 {
        %0 = aie.objectfifo.acquire @made(Produce, 1) : memref<8x8xi32>
        aie.objectfifo.release @made(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<96xi16>) {
      // expected-error@+1 {{moves 192 bytes through objectFIFO @kept, which is not a whole number of its 128-byte buffer descriptors}}
      %t = aiex.dma_configure_task_for @kept {
        aie.dma_bd(%arg0 : memref<96xi16> offset = 0 len = 96 sizes = [1, 1, 1, 96] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}

// -----

// 128 i16 (256 bytes) end on the second BD.
module {
  aie.device(npu2_1col) {
    %t00 = aie.tile(0, 0)
    %t01 = aie.tile(0, 1)
    %t02 = aie.tile(0, 2)
    aie.objectfifo @kept(%t01 dimensionsToStream [<size = 2, stride = 64>, <size = 2, stride = 32>, <size = 2, stride = 8>, <size = 8, stride = 1>], {%t00}, 2 : i32) : !aie.objectfifo<memref<32xi16>>
    aie.objectfifo @made(%t02, {%t01}, 1 : i32) : !aie.objectfifo<memref<8x8xi32>>
    aie.objectfifo.link [@made] -> [@kept]([] [0])
    aie.core(%t02) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %0 = aie.objectfifo.acquire @made(Produce, 1) : memref<8x8xi32>
        aie.objectfifo.release @made(Produce, 1)
      }
      aie.end
    }
    aie.runtime_sequence(%arg0: memref<128xi16>) {
      %t = aiex.dma_configure_task_for @kept {
        aie.dma_bd(%arg0 : memref<128xi16> offset = 0 len = 128 sizes = [1, 1, 1, 128] strides = [0, 0, 0, 1])
        aie.end
      }
      aiex.dma_start_task(%t)
    }
  }
}
