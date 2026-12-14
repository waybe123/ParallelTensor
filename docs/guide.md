Compare explicit reductions and instrumented PyTorch DDP using local CPU processes.

```mermaid
flowchart LR
Permutation --> Shards --> Microbatches --> Gradients
Gradients --> AllReduce --> Optimizer --> Validation
```

On Windows install the tested build first with `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`. Run `paralleltensor train --config local.json` with `{"world_size":2,"bucket_bytes":100000,"accumulation":3}`. In Python pass a top-level model factory and an (inputs, labels) tuple to DistributedTrainer.fit from a guarded main block. The last fifth is validation. Only use trusted local workers.

The reference MLP has 48 hidden units, three epochs, global batches of 128 and no sampler padding. Local losses are summed and divided by the actual global count. DDP compensates for averaging and uses a blocking profiling hook. Bucket reconstruction follows parameter order. Maximum parameter deviations must stay below 1e-5 versus single process and 1e-6 between ranks.

**Limitations.** Timing covers the training loop with epoch barriers, excluding spawn, optimizer construction and evaluation. Memory and communication are for rank zero. Payload excludes protocol overhead. Four workers reached 36,250 samples/s in a separate run (benchmarks/four.json). Every parallel variant was slower than single process. Compression helpers are offline experiments. GPipe and ring estimates are simulations. Batch normalization and dropout can change equivalence. No multi-GPU claims.
