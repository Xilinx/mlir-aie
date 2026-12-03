<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
-->

# Resident data

A full-ELF program can switch the array between several configurations in one
dispatch (see [reconfiguration](../reconfiguration)). Each switch replaces the
array's configuration, but it doesn't have to throw away the data the last one
computed or loaded. A `Resident` names data that one configuration leaves in a
tile's memory for a later one to read.

```python
weights = Resident(Weights, name="weights")
```

Every `Buffer` and `ObjectFifo` given the same `Resident` sits at one tile and
one address in every configuration. Configurations that don't use it keep
their own buffers off those bytes. The data survives the switch. Locks don't,
so a reader's configuration starts its own.

In `resident_data.py`:

- The `load` configuration copies the weights from the host into a mem tile
  `Buffer` resident for `weights`, and sends them back so the host can check
  them.
- The `apply` configuration reads them through an `ObjectFifo` given the same
  `Resident`. Its producer end is the mem tile. It starts full, holding what
  `load` left, and nothing fills it: the mem tile sends the weights to the core
  again on every call. The core adds them to each call's inputs.
- The coordinator runtime loads the weights once, then calls `apply` several
  times without moving the weights from the host again.

```python
def coordinator(src, ech, ins, outs):
    with load.configure():
        load_sequence.call(src, ech)
    with apply.configure():
        for call in range(calls):
            apply_sequence.call(ins.window(call * N, (N,)), outs.window(call * N, (N,)))
```

The data survives every way a configuration can be loaded. Choose one with
`--load`:

- `pdi`: a PDI load;
- `expand`: register writes;
- `expand-teardown`: register writes, each configuration undoing its own;
- `control-packets`: control packets.

```bash
python resident_data.py --load expand --calls 3
```

The script checks the echoed weights and every call's outputs against NumPy and
prints `PASS!`.
