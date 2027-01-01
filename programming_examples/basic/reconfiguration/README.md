<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
-->

# Reconfiguration

Many workloads, including large language models, execute a sequence of different
operations. A dataflow mapping can implement the whole workload as one design,
but such a design requires substantial integration work. A layer-by-layer
mapping implements each meaningful operation as a standalone operator and
dispatches the operators in sequence at run time.

Layer-by-layer mappings improve modularity because multiple workloads can reuse
the same operator implementations. They also let developers study one operation
at a time. However, they require quick reconfiguration. Slow device-image
replacement can make the layer-by-layer approach impractical.

This example compares seven modes for running or reconfiguring one NPU2 device image:

- `separate-dispatch`: compile xclbins and create one CPU-to-NPU dispatch for
  each device image.
- `load-pdi`: use one full-ELF dispatch and load each device image as a PDI.
- `expand-load-pdis`: use one full-ELF dispatch and expand each PDI into
  register writes at compile time.
- `expand-load-pdis-teardown`: as `expand-load-pdis`, but each configuration
  undoes its own register writes once it is done, in place of the reset before
  the next one.
- `control-packets-serial`: use one full-ELF dispatch and send configuration
  packets through one shim DMA channel at a time, without multicast.
- `control-packets-unicast`: send each column's configuration packets in
  parallel, without multicast.
- `control-packets`: send each column's configuration packets in parallel
  and multicast common packets to core tiles within each column.

All three control-packet modes use teardown. Each configuration undoes its
own writes once it is done; the control-packet routes stay in place.

Each benchmark iteration configures an empty design before it configures and
runs the measured design. `separate-dispatch` requires the CPU to create and
submit both dispatches. Each full-ELF mode uses one dispatch. Its runtime
sequence contains both reconfiguration commands, and the NPU command processor
executes those commands. `load-pdi` makes the command processor load and parse
each device image. The other full-ELF modes replace that work with register
writes or control packets during compilation.

`reconfiguration.py` contains measured and empty `@iron.jit` designs. One
`DeviceConfiguration` owns the workers and their runtime sequence. The xclbin
path dispatches the empty design and then the measured design. The full-ELF
paths compose both configurations and add one coordinator runtime; the
coordinator enters each `configure()` scope and calls the worker runtime.

The design accepts array dimensions, program-memory padding, switchbox padding,
and the number of configure-and-run operations per full-ELF dispatch.
`event(0)` instructions increase core program-memory use without changing the
result. Dummy bidirectional flows increase switchbox configuration-data size.
These controls measure how each reconfiguration path scales with both forms of
configuration data.

```bash
python reconfiguration.py --mode expand-load-pdis --cols 4 --rows 2 \
  --nops 2000 --switchboxes 12 --reconfigs 4 --warmup 2 --iters 10
```

The script validates the output and prints every critical-section runtime plus
mean, minimum, and maximum values. Add `--csv` for one row per timed iteration.
Add `--completion-cores` to hold the timing thread on an observed completion
CPU and prevent its core from entering deep idle during measurement on Linux.
The option performs one untimed call before the requested warmups.

## Control-Packet Flags

The three control-packet modes use the same design and host dispatch.
They pass these additional flags to `aiecc`:

| Mode | Additional compiler flags |
| --- | --- |
| `control-packets-serial` | `--load-pdi-to-ctrl-pkt --ctrlpkt-parallel-shims=false --ctrlpkt-multicast-span=0` |
| `control-packets-unicast` | `--load-pdi-to-ctrl-pkt --ctrlpkt-multicast-span=0` |
| `control-packets` | `--load-pdi-to-ctrl-pkt` |

`--load-pdi-to-ctrl-pkt` enables teardown, adaptive overlay routing, parallel
shim delivery, and multicast within each column by default. It also enables
address ordering, dead-write elimination, coalescing, and BD chaining.
Use it instead of `--expand-load-pdis`; the two flags are mutually exclusive.

```bash
python reconfiguration.py --mode control-packets-serial --cols 2 --rows 2 \
  --nops 2000 --reconfigs 4 --warmup 2 --iters 10
python reconfiguration.py --mode control-packets-unicast --cols 2 --rows 2 \
  --nops 2000 --reconfigs 4 --warmup 2 --iters 10
python reconfiguration.py --mode control-packets --cols 2 --rows 2 \
  --nops 2000 --reconfigs 4 --warmup 2 --iters 10
```

Two columns exercise parallel shim delivery. Two core rows per column provide
destinations for multicast. `--ctrlpkt-multicast-span=0` disables multicast;
the default span of one groups core tiles within each column.

## Benchmarks

`run_scaling.sh` invokes the same script for all modes while varying core
program-memory padding and switchbox configuration. It uses two columns and
two core rows per column, with completion-CPU controls enabled.
It concatenates the rows into one CSV:

```bash
ITERS=31 ./run_scaling.sh benchmark.csv
```

After benchmarking with `run_scaling.sh`, generate plots like the ones below by
selecting the X axis:

```bash
python plot.py --csv benchmark.csv --x nops --output progmem.png
python plot.py --csv benchmark.csv --x switchboxes --output switchbox.png
```

The results below use a Ryzen AI 9 HX 370 (Strix NPU2), XRT 2.26.0,
amdxdna 2.26.0_20261106, and firmware 1.1.2.64 on Linux. The compiler uses
main revision `73693c3e8ea` with Peano `22.0.0+4f5df13d`.
The measurements date from December 1, 2026.

Each point reports the median of 31 samples after five warmups and one
completion-CPU discovery call. Each iteration configures the empty design,
then configures and runs the two-column, two-row design once. The script
checks the output. Compilation is outside the measurement.

| Mode | No padding (us) | 4,000 padding instructions/core (us) | 20 padding switchboxes (us) |
| --- | ---: | ---: | ---: |
| Separate dispatches | 486.4 | 564.1 | 696.7 |
| Load PDI | 355.7 | 369.5 | 562.4 |
| Expanded writes | 191.7 | 282.5 | 219.5 |
| Expanded writes + teardown | 119.9 | 213.9 | 177.3 |
| Control packets, serial unicast | 150.1 | 175.2 | 179.2 |
| Control packets, parallel unicast | 116.0 | 126.9 | 136.4 |
| Control packets, parallel multicast | 125.0 | 143.3 | 144.1 |

The no-padding column uses the program-memory sweep. The switchbox sweep
measures its own no-padding point. Host timing can vary between runs;
the program-memory plot includes one slower parallel-unicast point.
Parallel delivery reduces the endpoint times relative to serial delivery.
Multicast takes more time than parallel unicast at these endpoints.
The choice depends on the configuration payload and multicast setup cost.

These are host-timed dispatch durations, including configuration, execution,
and completion. They do not isolate configuration latency. The separate-dispatch
mode reports the sum of its two dispatch durations, excluding the host work
between those dispatches.

![Dispatch time by program-memory padding](progmem.png)

![Dispatch time by switchbox padding](switchbox.png)
