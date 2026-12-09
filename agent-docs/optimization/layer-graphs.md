# Decoder layer CUDA graphs

A small batch on one GPU can be host-bound. On `qwen3-4b-sft-1gpu` at the base commit the step took about the same time at 1,024 and 2,048 tokens (142.8 and 147.8 ms on one H200), because Python and autograd launched each layer's kernels more slowly than the GPU ran them; the faster the GPU, the more of a small step this costs. `HALO_LAYER_GRAPHS` (on by default) captures each dense Qwen3 decoder layer whole with `torch.cuda.make_graphed_callables` and replays it forward and backward, so a step launches one graph per layer and direction instead of a few dozen kernels each. The embedding, the rotary tables, the final norm and the loss stay eager around the layers. The code is `halo/models/decoder_layer_graphs.py`; the families it binds are listed in its `GRAPHED_LAYERS`.

## What a replay computes

A replay launches the kernels the eager call launched, with the arguments it launched them with, so it computes the eager call's bits. Each layer runs eagerly for its first two calls at a geometry (`WARMUP_CALLS`), so its kernels compile and autotune there, and is captured on the third. With the reference kit measuring from step 6, the capture stays outside the clock. A geometry is the shapes, strides and dtypes of the layer's tensor inputs, which include the rotary `position_embeddings` and the varlen `cu_seq_lens` set of a single-document row, together with its scalar keyword arguments (`max_length_q`). Another geometry warms up and captures on its own.

The weight gradients come out of each layer's backward graph in static buffers, so autograd copies them into `.grad` once per step, about one extra pass over the gradients. Each layer's graphs hold their own memory pool: the saved activations take what they take eagerly, and the backward's temporaries are held per layer rather than reused across layers.

## When a layer stays eager

A call runs its eager forward when the graph could not repeat it:

- more than 4,096 tokens (`MAX_TOKENS`), where a step is no longer launch-bound enough to repay the memory;
- more than one process, or a layer FSDP2 wraps: FSDP2 re-gathers a layer's parameters between its forward and its backward at other addresses;
- evaluation, no gradients, CPU tensors, or `torch.compile` tracing;
- gradient checkpointing, a cache, dropout or attention dropout;
- a hook on a module inside the layer, or a global module hook (a hook on the layer itself still runs, around the graph);
- a positional argument, or a keyword argument that is neither a tensor, a tuple of tensors nor a plain scalar.

A trainer whose forwards vary in length can hold its bound layers to one call it pads to a few fixed lengths (`scope_layer_graphs` and `graph_scope`): outside that call a layer runs eager for `outside its graph scope` and counts no geometry, and its geometries share one CUDA graph memory pool, which holds because the caller runs each scoped forward's backward before the next scoped forward. Offline GRPO does so for a training row of one ([offline.md](../training-methods/grpo/offline.md#packed-scoring-and-the-checkpointing-budget)), capturing every bucket before it scores, largest first so each smaller bucket reuses the pool's memory, with one `gc.collect()` per bucket (`capture_without_collecting`) instead of one per layer.

A layer whose parameters moved since its capture, whose capture failed, or that has seen more than eight input geometries (`MAX_GEOMETRIES`: each captured one holds its own memory, and a scalar argument that changes every call would never capture) runs eager for the rest of the run. Every reason is logged once at INFO, so a run whose layers never capture says why. A capture needs every earlier step's autograd graph gone: a loss the caller keeps into the next step holds each parameter's AccumulateGrad node, made on the default stream, so the backward capture accumulates outside its stream and is invalidated (the 1x H200 gate on 76ed6da4 hit this at 1,024 tokens in the GPU test, not in the trainer, which keeps only `loss.detach()`). The manager runs `gc.collect()` before each capture for graphs a reference cycle holds, and a capture that fails after torch's stale-node warning says to drop the loss. `HALO_LAYER_GRAPHS=0` leaves every layer eager.

## Tests

`tests/cpu/models/test_decoder_layer_graphs.py` runs the manager on CPU with the capture replaced by the module it would capture: a bound tiny Qwen3 trains bit for bit as an unbound copy through warm-up, capture and replay, and each refusal above keeps the eager forward. `tests/gpu/models/test_qwen3_layer_graphs.py` captures a four-layer Qwen3 at Qwen3-4B's head width on the row's kernel stack (FA4 on Blackwell, Liger's patches, the single-document varlen set) at 1,024 and 4,096 tokens, and holds the losses and weights of six steps to eager's bits, or within eager's own run-to-run difference where eager does not repeat itself.

## The companion lever

The same row clips through accelerate's `clip_grad_norm_` unless Halo installs its own: about 360 launches a step and a pass over every gradient. A run on one process takes Halo's global-norm clip instead (`HALO_SINGLE_PROCESS_CLIP`, [Trainer architecture](../reference/trainer-architecture.md#ep-aware-gradient-clipping)).
