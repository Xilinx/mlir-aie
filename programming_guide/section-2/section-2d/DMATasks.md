<!---//===- README.md ---------------------------------------*- Markdown -*-===//
//
// Copyright (C) 2024-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//-->

# Section 2d - Runtime Data Movement

* [Section 2 - Data Movement (ObjectFifos)](../../section-2/README.md)
    * [Section 2a - Introduction](../section-2a/README.md)
    * [Section 2b - Key ObjectFifo Patterns](../section-2b/README.md)
    * [Section 2c - Data Layout Transformations](../section-2c/README.md)
    * Section 2d - Runtime Data Movement
    * [Section 2e - Programming for multiple cores](../section-2e/README.md)
    * [Section 2f - Practical Examples](../section-2f/README.md)
    * [Section 2g - Data Movement Without ObjectFifos](../section-2g/README.md)

-----

#### **Efficient Data Movement with `npu_dma_memcpy_nd`**

The `npu_dma_memcpy_nd` function is key for enabling non-blocking, multi-dimensional data transfers between different memory regions between the AI Engine array and external memory. This function is essential in developing real applications like signal processing, machine learning, and video processing.

**Function Signature and Parameters**:
```python
npu_dma_memcpy_nd(metadata, bd_id, mem, offsets=None, sizes=None, strides=None)
```
- **`metadata`**: This is a reference to the ObjectFifo or the string name of an ObjectFifo that records a Shim Tile and one of its DMA channels allocated for the host-side memory transfer. In order to associate the memcpy operation with an ObjectFifo, this metadata string needs to match the ObjectFifo name string.
- **`bd_id`**: Identifier integer for the particular Buffer Descriptor control registers used for this memcpy. A buffer descriptor contains all information needed for a DMA transfer described in the parameters below.
- **`mem`**: Reference to a host buffer, given as an argument to the sequence function, that this transfer will read from or write to.
- **`tap`** (optional): A `TensorAccessPattern` is an alternative method of specifying `offset`/`sizes`/`strides` for determining an access pattern over the `mem` buffer.
- **`offsets`** (optional): Start points for data transfer in each dimension. There is a maximum of four offset dimensions.
- **`sizes`**: The extent of data to be transferred across each dimension. There is a maximum of four size dimensions.
- **`strides`** (optional): Interval steps between data points in each dimension, useful for striding-across and reshaping data.
- **`burst_length`** (optional): The configuration of the burst length for the DMA task. If `0`, defaults to the highest available value.

The strides and sizes express data transformations analogously to those described in [Section 2C](../section-2c/README.md).

**Example Usage**:
```python
npu_dma_memcpy_nd(of_in, 0, input_buffer, sizes=[1, 1, 1, 30])
```

The example above describes a linear transfer of 30 data elements, or 120 Bytes, from the `input_buffer` in host memory into an ObjectFifo with matching metadata labeled "of_in". The `size` dimensions are expressed right to left where the right is dimension 0 and the left dimension 3. Higher dimensions not used should be set to `1`.


#### **Advanced Techniques for Multi-dimensional `npu_dma_memcpy_nd`**

For high-performance computing applications on AMD's AI Engine, mastering the `npu_dma_memcpy_nd` function for complex data movements is crucial. Here, we focus on using the `sizes`, `strides`, and `offsets` parameters to effectively manage intricate data transfers.

##### **Tiling a Large Matrix**

A common tasks such as tiling a 2D matrix can be implemented using the `npu_dma_memcpy_nd` operation. Here’s a simplified example that demonstrates the description.

**Scenario**: Tiling a 2D matrix from shape [100, 200] to [20, 20] and the data type `int16`. With the convention [row, col].

**1. Configuration to transfer one tile**:
```python
metadata = of_in
bd_id = 3
mem = matrix_memory  # Memory object for the matrix

# Sizes define the extent of the tile to copy
sizes = [1, 1, 20, 10]

# Strides set to '0' in the higher (unused) dimensions and to '100' (length of a row in 4B or "i32s") in the minor dimension
strides = [0, 0, 0, 100]

# Offsets set to zero since we start from the beginning
offsets = [0, 0, 0, 0]

npu_dma_memcpy_nd(metadata, bd_id, mem, offsets, sizes, strides)
```

**2. Configuration to tile the whole matrix**:
```python
metadata = of_in
bd_id = 3
mem = matrix_memory  # Memory object for the matrix

# Sizes define the extent of the tile to copy.
# Dimension 0 is 10 to transfer 20 int16s for one row of the tile,
# Dimension 1 repeats that row transfer 20 times to complete a [20, 20] tile,
# Dimension 2 repeats that tile transfer 10 times along a row,
# Dimension 3 repeats the row of tiles transfer 5 times to complete.
sizes = [5, 10, 20, 10]

# Strides set to '0' in the highest (unused) dimension,
# '2000' for the next row of tile below the last (200 x 20 x 2B / 4B),
# '10' for the next tile to the 'right' of the last [20, 20] tile,
# and '100' (length of a row in 4B or "i32s") in dimension 0.
strides = [0, 2000, 10, 100]

# Offsets set to zero since we start from the beginning
offsets = [0, 0, 0, 0]

npu_dma_memcpy_nd(metadata, bd_id, mem, offsets, sizes, strides)
```

#### **Host Synchronization with `dma_wait` after one or more `npu_dma_memcpy_nd` operations**

Synchronization between DMA channels and the host is facilitated by the `dma_wait` operation, ensuring data consistency and proper execution order. The `dma_wait` operation waits until the BD associated with the ObjectFifo is complete, issuing a task complete token.

**Function Signature**:
```python
dma_wait(metadata)
```
- **`metadata`: The ObjectFifo python object or the name of the ObjectFifo associated with the DMA option we will wait on.

**Example Usage**:

Waiting on DMAs associated with one ObjectFifo:
```python
# Waits for the output data to transfer from the output ObjectFifo to the host
dma_wait(of_out)
```

Waiting on DMAs associated with more than one ObjectFifo:
```python
dma_wait(of_in, of_out)
```

##### **Automatic Linearization of Contiguous Accesses**

A contiguous row-major access—one where `strides[0] == 1` and each outer stride equals the product of the inner sizes—is automatically folded to canonical linear form by the compiler. This means you can always write the natural multidimensional form and let the compiler handle it.

For example, transferring a `height × width` image or a `H × W × C` activation tensor:
```python
# 2D image: naturally expressed, compiler linearizes to [1,1,1,height*width]
npu_dma_memcpy_nd(of_in, 0, buf, sizes=[1, 1, height, width], strides=[0, 0, width, 1])

# 3D activation tensor: naturally expressed, compiler linearizes to [1,1,1,H*W*C]
npu_dma_memcpy_nd(of_in, 0, buf, sizes=[1, H, W, C], strides=[0, W*C, C, 1])
```

The linearized form uses a wider hardware buffer-length register, so the total transfer size is not subject to the hardware d0 dimension size limit that applies to ND transfers.

#### **Best Practices for Data Movement and Synchronization with `npu_dma_memcpy_nd`**

- **Sync to Reuse Buffer Descriptors**: Each `npu_dma_memcpy_nd` is assigned a `bd_id`. There are a maximum of `16` BDs available to use in each Shim Tile. It is "safe" to reuse BDs once all transfers are complete, this can be managed by properly synchronizing taking into account the BDs that must have completed to transfer data into the array to complete a compute operation. And then sync on the BD that receives the data produced by the compute operation to write it back to host memory.
- **Note Non-blocking Transfers**: Overlap data transfers with computation by leveraging the non-blocking nature of `npu_dma_memcpy_nd`.
- **Minimize Synchronization Overhead**: Synchronize/wait judiciously to avoid excessive overhead that might degrade performance.

#### **Efficient Data Movement with `dma_task` Operations**

As an alternative to `npu_dma_memcpy_nd` and `dma_wait`, there is a series of operations around **DMA tasks** that can serve a similar purpose.

There are two advantages of using the DMA task operations over using `npu_dma_memcpy_nd`:
* The user does not have to specify a BD number
* DMA task operations are capable of *chaining* BD operations; however, this is an advance use-case beyond the scope of this guide.

The dialect-direct lowering used by DMA task operations can be inspected for any `@iron.jit`-decorated design via `design.as_mlir(...)` (or by examining `aiecc`'s intermediate `input_with_addresses.mlir` under the build's `.prj/` directory).

**Function Signature and Parameters**:
```python
def shim_dma_single_bd_task(
    alloc,
    mem,
    tap: TensorAccessPattern | None = None,
    offset: int | None = None,
    sizes: MixedValues | None = None,
    strides: MixedValues | None = None,
    transfer_len: int | None = None,
    issue_token: bool = False,
)
```
- **`alloc`**: The `alloc` argument associates the DMA task with an ObjectFifo. This argument is called `alloc` because the shim-side end of a data transfer (specifically a channel on a shim tile) is referenced through a so-called "shim DMA allocation". When an ObjectFifo is created with a Shim Tile endpoint, an allocation with the same name as the ObjectFifo is automatically generated.
- **`mem`**: Reference to a host buffer, given as an argument to the sequence function, that this transfer will read from or write to.
- **`tap`** (optional): A `TensorAccessPattern` is an alternative method of specifying `offset`/`sizes`/`strides` for determining an access pattern over the `mem` buffer.
- **`offset`** (optional): Starting point for the data transfer. Default values is `0`.
- **`sizes`**: The extent of data to be transferred across each dimension. A buffer descriptor holds four; when `sizes` and `strides` are all constant, more may be given, and the compiler splits the extra ones off into further tasks.
- **`strides`** (optional): Interval steps between data points in each dimension, useful for striding-across and reshaping data.
- **`transfer_len`** (optional): The number of elements to transfer. Defaults to the extent of the inner three `sizes`, which one execution of the BD moves.
- **`issue_token`** (optional): If a token is issued, one may call `dma_await_task` on the returned task. Default is `False`.
- **`burst_length`** (optional): The configuration of the burst length for the DMA task. If `0`, defaults to the highest available value.

The strides and sizes express data transformations analogously to those described in [Section 2C](../section-2c/README.md).

**Example Usage**:
```python
out_task = shim_dma_single_bd_task(of_out, C, sizes=[1, 1, 1, N], issue_token=True)
```

The example above describes a linear transfer of `N` data elements from the `C` buffer in host memory into an ObjectFifo with matching metadata labeled "of_out". The `sizes` dimensions are expressed right to left where the right is dimension 0 and the left dimension 3. Higher dimensions not used should be set to `1`.

The leftmost dimension, and with more than four every dimension left of the innermost three, is iterated: the BD runs once per index of it, and the task's repeat count is set to match. A transfer of `[2, 3, 4, 8, 16]` therefore runs a `[4, 8, 16]` BD 6 times. Where its outer two dimensions merge into one, it stays one task; otherwise the compiler issues one task per index of the outermost dimension, and only the last of them issues the token.

#### **Host Synchronization with `dma_await_task`**

Synchronization between DMA channels and the host is facilitated by the `dma_await_task` operations, ensuring data consistency and proper execution order. The `dma_await_task` operation waits until all the BDs associated with a task have completed.

**Function Signature**:
```python
def dma_await_task(*args: DMAConfigureTaskForOp)
```
- `args`: One or more `dma_task` objects, where `dma_task` objects are the value returned by `shim_dma_single_bd_task`.

**Example Usage**:

Waiting on task completion of one DMA task:
```python
# Waits for the output task to complete
dma_await_task(out_task)
```

Waiting on task completion of more than one DMA task:
```python
# Waits for the input task and then the output task to complete
dma_await_task(in_task, out_task)
```

#### **Free BDs without Waiting with `dma_free_task`**

`dma_await_task` can only be called on a task created with `issue_token=True`. If `issue_token=False` (which is default), then `dma_free_task` should be called when the programmer knows that task if complete. `dma_free_task` allows the compiler to reuse the BDs of a task without synchronization. Using `dma_free_task(X)` before task `X` has completed will lead to a race condition and unpredictable behavior. Only use `dma_free_task(X)` in conjunction with some other means of synchronization. For example, you may issue `dma_free_task(X)` after a call to `dma_await_task(Y)` if you can reason that task `Y` can only complete after task `X` has completed.

`aiecc` warns about unsafe BD reuse by default: a `dma_free_task(X)` whose BD id is reused before anything on the same tile, direction and channel proves `X` complete. It covers both the straight-line sequences the static allocator handles and the runtime-bound loops the dynamic BD pool handles. The analysis can only reason about completion within the runtime sequence itself, so a design that proves `X` complete through the compute core or another tile will still be flagged. Use `aiecc --warn-unsafe-bd-reuse=false` to disable these warnings, or `warn-unsafe-bd-reuse=false` on either `aie-assign-runtime-sequence-bd-ids` or `aie-lower-dynamic-bd-pool` when invoking `aie-opt` directly.

The dynamic analysis also warns conservatively when its per-channel ownership-state or analysis-work budget is exhausted. It then continues queue-depth enforcement without tracking task identities, treating subsequent frees as unproven. A queue-space poll cannot establish completion from attempted-push counts after a potentially dropped push.

On the dynamic pool path, the check follows the task selected by branch yields and loop-carried values. Task starts, raw queue pushes and `npu.dma_memcpy_nd` share the same channel FIFO, as do task awaits, `npu.sync` and `npu.dma_wait`: a wait may consume an older transfer's token instead of the named task's. A queue-space poll does not by itself prove the oldest tracked task complete, because queue occupancy excludes the running task. If the bounded analysis loses track of outstanding tokens, it conservatively warns rather than assuming a later wait completed the freed task.

**Function Signature**:
```python
def dma_free_task(*args: DMAConfigureTaskForOp)
```
- `args`: One or more `dma_task` objects, where `dma_task` objects are the value returned by `shim_dma_single_bd_task`.

**Example Usage**:

Release BDs belonging to DMAs associated with one task:
```python
# Allow compiler to reuse BDs of a a task. Should only be called if the programmer is sure the task is completed.
dma_free_task(out_task)
```

Release BDs belonging to DMAs associated with more than one task:
```python
# Allow compiler to reuse BDs of more than one task. Should only be called if the programmer is sure all tasks are completed.
dma_free_task(in_task, out_task)
```

#### **Best Practices for Data Movement and Synchronization with `dma_task` Operations**

- **Await or Free to Reuse Buffer Descriptors**: While the exact buffer descriptor (BD) used for each operation is not visible to the user with the `dma_task` operations, there are still a finite number (maximum of `16` on a Shim Tile). `dma_await_task` and `dma_free_task` return a task's BDs for reuse. Where a sequence does neither, the compiler can take BDs back from started tasks it can prove finished, if you ask it to (see [Running Out of Buffer Descriptors](#running-out-of-buffer-descriptors)).
- **Note Non-blocking Transfers**: Overlap data transfers with computation by leveraging the non-blocking nature of `dma_start_task`.
- **Minimize Synchronization Overhead**: Synchronize/wait judiciously to avoid excessive overhead that might degrade performance.

#### **Conclusion**

#### **The DMA Task Queue**

Each DMA channel has a *task queue* holding a bounded number of outstanding transfers -- 4 on AIE2, read in IRON as `dev.dma_task_queue_depth`. Starting a task pushes onto that channel's queue; the transfer leaves the queue as the DMA runs it.

The queue does **not** backpressure. A push that arrives when the queue is full is dropped, the transfer never runs, and anything waiting on it (a `dma_await_task`, or a downstream receive) blocks forever. Nothing reports this at the time it happens.

Whether it happens depends on how fast the consumer drains, not on the program. Measured on a Strix NPU, 14 back-to-back pushes on one shim channel time out every run, while the same 14 pushes behind a faster consumer complete -- identical instructions, opposite outcomes. Eight pushes of 1KB are fine; eight of 8KB behind a slow consumer overflow.

Two things follow. First, keep the number of started-but-not-awaited tasks on any one channel at or below the queue depth; a `dma_await_task` on a channel consumes the oldest outstanding completion token and retires its task and everything queued ahead of it, not necessarily the task named by its operand. Second, where you cannot bound it by construction, the compiler does it for you: by default it inserts a poll of the channel's live queue occupancy before any push that could find it full, so the sequence waits for a free slot instead of racing.

That wait costs nothing where the queue was going to drain anyway -- the occupancy check passes immediately -- and it only stalls where the alternative is a dropped transfer. To turn it off and get a warning instead:

```
aiecc --no-enforce-dma-queue-depth
```

The relevant passes take an `enforce-queue-depth` option directly, should you need it: `aie-assign-runtime-sequence-bd-ids` for static `dma_start_task` sequences, `aie-lower-dynamic-bd-pool` for dynamic-pool tasks (including runtime-bound loops), and `aie-dma-to-npu` for the final combined queue accounting of task pushes and `npu_dma_memcpy_nd`.

Enforcement needs a pollable occupancy register, and not every target reports one. Where it cannot be applied the compiler warns and the build succeeds, with a note saying so.

#### **Running Out of Buffer Descriptors**

When a task needs more BDs than a tile has free, compilation fails with "Too many simultaneously active buffer descriptors". With `aiecc --reclaim-runtime-bds` (the `reclaim-bds` option of `aie-assign-runtime-sequence-bd-ids`), the compiler instead takes BDs back from a task that was started earlier and never awaited or freed. It only takes BDs from a task it can prove finished, and it proves that from the channel's status register, the same one the queue-depth polls read:

- If a poll already in the sequence proves the task finished, no new instruction is added. For example, a queue-depth poll that leaves at most 4 tasks unfinished on a channel proves every older task on it finished.
- Otherwise the compiler inserts a poll just before the task that needs the BDs. It picks the oldest task that has other tasks queued behind it on its channel, and waits until the channel's queue is short enough that this task must have finished. Only if every candidate is the last task on its channel does it wait for that channel to go idle.

A task that is started again later in the sequence keeps its BDs; the compiler never takes them. A `dma_free_task` of a task whose BDs were taken is a no-op, and a `dma_await_task` of it still waits for its completion token. Sequences that fit in the BD pool compile the same with or without the option; it only changes sequences that would otherwise fail. Each poll the compiler inserts is reported as a remark naming the tile and the task it waits for.

Every such poll waits for one specific task on one channel. The compiler can see the order of the pushes, but it cannot see what else a transfer depends on: a core, another tile, or data a later push brings in. So the rule for a design is that **a task the compiler may have to wait on must not depend on anything started after it.** If a fill can only finish once a drain issued later in the sequence makes room, and the compiler has to reuse that fill's BDs before the drain is issued, the poll waits forever. Issue the pushes a transfer depends on before the pushes queued behind it, as a fill-then-drain loop does. Or await the task yourself at the point that is safe.

That rule is why reclaiming is off by default: a design that breaks it compiles and then hangs, where without the option it fails to compile. `test/npu-xrt/runtime_bd_reclaim` runs 160 tasks through one Shim Tile's 16 BDs, none freed.

A transfer whose access pattern does not fit one BD is split by the compiler (`aie-decompose-large-dma-bd`). If it splits into more pieces than the channel's queue holds, each piece becomes a task of its own, so that with `--reclaim-runtime-bds` the BDs of finished pieces can be taken back. A transfer may split into at most 1024 pieces. Only the last piece issues the completion token, so a `dma_await_task` of the transfer still waits for all of it. The compiler interleaves the pieces with the transfers started alongside it, in proportion to how far through each is. That way a transfer started earlier in the sequence cannot use up the BDs its counterpart, started after it, needs to make progress. The pieces only move past other tasks' configures and starts, RTP writes and lock sets. They never move ahead of their own start, nor past a `dma_await_task`, a sync, a poll or a register write.

A task whose repeat count is larger than one queue push carries (`dev.max_repeat_count`) is split into several pushes by `aie-split-long-repeats`, so a task can run any number of times.

#### **Tasks on Mem and Compute Tiles**

The tasks above move data between host memory and a Shim Tile. The same `dma_configure_task` / `dma_start_task` / `dma_await_task` / `dma_free_task` ops also drive the DMA of a mem or compute tile, which a `TileDma` (see [Section 2g](../section-2g/README.md)) otherwise configures once, when the design loads. Driven from the sequence, a descriptor can change from one call to the next, for example to re-read an operand held in a mem tile with a size only known at dispatch time.

In IRON, a task lives on a `DmaEndpoint`: one DMA channel of one tile. `flow.endpoint(tile)` is the end of a `Flow` on `tile`, whose direction comes from the route and whose channel the compiler may assign. `DmaEndpoint(tile, direction, channel)` pins a channel by index.

| Call | What it does |
|------|--------------|
| `end.task(*bds, runs=1, wait=False, out_of_order=False)` | Configures a `TileDmaTask` that walks the `Bd`s in order, `runs` times per start (`dma_configure_task`). A bare `Buffer` stands for `Bd(buffer)` |
| `task.start(repeat_count=None)` | Pushes the task onto its channel queue (`dma_start_task`), optionally with a different repeat count. A task can be started again |
| `task.await_()` | Waits for a task built with `wait=True` (`dma_await_task`) |
| `task.free()` | Returns the task's BDs after its last start (`dma_free_task`) |
| `lock.set(value)` | Overwrites a `Lock`'s value from the host (`aiex.set_lock`) |

The `Bd`s are the class a `TileDma` uses, so locks, packet headers and access patterns are written the same way, and a `Bd`'s offset, length, sizes and strides may be dispatch-time values. Three things differ: a task runs its `Bd`s in order, so `next` is not allowed; `iteration` is taken from the outermost `sizes` / `strides` dimension instead; and a `Bd` takes both an acquire and a release or neither. With `out_of_order=True`, an S2MM channel is armed as `DmaChannel.out_of_order` arms it, a `Bd` with no `bd_id` takes its position, and `runs` counts packets.

A task is configured where `task()` is called, and each start only pushes it, so building a task before a loop leaves the loop body only the pushes:

```python
def sequence(a, c):
    load = into.endpoint(mem).task(
        Bd(resident, acquires=[Acquire(empty)], releases=[Release(full)])
    )
    for _ in range_(4):
        into.fill(a)
        load.start()
        ...
    load.free()
```

With `wait=True`, a mem or compute tile reports completion over a route back to the shim that the compiler adds, so `await_()` works on any tile. A tile's DMA can only address buffers on that tile; only a Shim Tile reaches host memory, which is what `fill` / `drain` are for. [`test/npu-xrt/flow_endpoints`](../../../test/npu-xrt/flow_endpoints/flow_endpoints.py) and [`test/python/npu-xrt/test_tile_dma_task_dispatch.py`](../../../test/python/npu-xrt/test_tile_dma_task_dispatch.py) are hardware-tested designs that use them.

Use `shim_dma_single_bd_task`/`dma_start_task`/`dma_await_task`/`dma_free_task` for all new designs. The older `npu_dma_memcpy_nd`/`dma_wait` interface is deprecated; see the migration guide below.

-----

## Migrating from `npu_dma_memcpy_nd`

`npu_dma_memcpy_nd` and `dma_wait` are deprecated in favour of the DMA task API.
Run `python python/utils/migrate_npu_memcpy.py <file.mlir>` to auto-migrate an MLIR file,
or use `--check` / `--diff` / `--in-place` / `--drop-bd-ids` for different modes.
Any call the tool refuses (noted as `REFUSE:` in output) requires manual attention —
typically a pinned `bd_id` inside an `scf.for` loop that the tool cannot safely handle.

### Mapping table

| `npu_dma_memcpy_nd` field | Task-API equivalent |
|--------------------------|---------------------|
| `metadata` | first argument to `shim_dma_single_bd_task(alloc, ...)` |
| `mem` | second argument to `shim_dma_single_bd_task` |
| `bd_id` | dropped — BD IDs are assigned dynamically by the compiler |
| `offsets=[0,0,0,off]` | `offset=off` (linear element offset; `sum(off_i * stride_i)`) |
| `sizes=[s3,s2,s1,s0]` | `sizes=[s3,s2,s1,s0]`; outer dims become `repeat_count` |
| `strides=[st3,st2,st1,st0]` | `strides=[st3,st2,st1,st0]` |
| `tap=tap` | `tap=tap` (unchanged) |
| `issue_token=True` | `issue_token=True` on `shim_dma_single_bd_task` |
| `issue_token=False` (default) | omit or `issue_token=False` |
| `burst_length=N` | `burst_length=N` |
| `axcache=N` | `axcache=N` |

### Wait → await / free rule

A `dma_wait(fifo)` covering one or more memcpy ops must be replaced:

- If the **memcpy had `issue_token=True`** or was **covered by `dma_wait`** (either condition):
  set `issue_token=True` on the task; replace `dma_wait` with `dma_await_task(task)`.
- If the **memcpy was never waited** (no `dma_wait`):
  defer `dma_free_task(task)` until after a synchronization point proves the task has completed (e.g., right after the next `dma_await_task` or `aiex.npu.sync` in the same block, or after the last DMA start in the block if there is no later synchronization point) — never immediately after `dma_start_task` while the transfer is still in flight.
- If **`dma_wait` covers several memcpys on one symbol**:
  await the last one, and emit `dma_free_task` for the earlier ones right after that `dma_await_task`.

### Complete example

Before:
```python
npu_dma_memcpy_nd(metadata=of_in,  bd_id=1, mem=A, sizes=[1, 1, 1, N])
npu_dma_memcpy_nd(metadata=of_out, bd_id=0, mem=C, sizes=[1, 1, 1, N])
dma_wait(of_out)
```

After:
```python
in_task  = shim_dma_single_bd_task(of_in,  A, sizes=[1, 1, 1, N])
out_task = shim_dma_single_bd_task(of_out, C, sizes=[1, 1, 1, N], issue_token=True)
dma_start_task(in_task, out_task)
dma_await_task(out_task)
dma_free_task(in_task)
```

### Note on `issue_token`

`issue_token` is `False` by default on `shim_dma_single_bd_task` (unlike `S2MM`
channels in `npu_dma_memcpy_nd`, which always issued a token). Set it explicitly
whenever you intend to call `dma_await_task` on the returned task.

-----
[Up](./README.md)
