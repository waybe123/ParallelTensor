![Mark](docs/logo.svg)
# ParallelTensor

Compare explicit reductions and instrumented PyTorch DDP using local CPU processes.

```mermaid
flowchart LR
Permutation --> Shards --> Microbatches --> Gradients
Gradients --> AllReduce --> Optimizer --> Validation
```

On Windows install the tested build first with `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`. Run `paralleltensor train --config local.json` with `{"world_size":2,"bucket_bytes":100000,"accumulation":3}`. In Python pass a top-level model factory and an (inputs, labels) tuple to DistributedTrainer.fit from a guarded main block. The last fifth is validation. Only use trusted local workers.

The reference MLP has 48 hidden units, three epochs, global batches of 128 and no sampler padding. Local losses are summed and divided by the actual global count. DDP compensates for averaging and uses a blocking profiling hook. Bucket reconstruction follows parameter order. Maximum parameter deviations must stay below 1e-5 versus single process and 1e-6 between ranks.

**Limitations.** Timing covers the training loop with epoch barriers, excluding spawn, optimizer construction and evaluation. Memory and communication are for rank zero. Payload excludes protocol overhead. Four workers reached 36,250 samples/s in a separate run (benchmarks/four.json). Every parallel variant was slower than single process. Compression helpers are offline experiments. GPipe and ring estimates are simulations. Batch normalization and dropout can change equivalence. No multi-GPU claims.


## Install and reproduce

Python 3.12.16 tested. Install a matching PyTorch build first for CUDA.

```sh
pip install git+https://github.com/waybe123/ParallelTensor.git@v1.0.0
paralleltensor --version
paralleltensor benchmark
```

```python
from paralleltensor import benchmark

if __name__ == "__main__":
    print(benchmark(seed=42))
```

CLI commands take keyword arguments via `--config path.json`. See [API](docs/API.md), [data](docs/DATA.md) and [development notes](DEVELOPMENT_STATUS.md).

## Reference run

Windows 11 x64, i7-12700H, 16 GB, CPU, Python 3.12.16, Torch 2.7.1+cpu, seed 42. Process high-water RAM includes earlier trials. No GPU benchmark. Single run, timing includes cold starts.

| Method | samples_s | Train s | Peak MB |
|---|---:|---:|---:|
| single | 116232.35688 | 0.037 | 297.8 |
| explicit | 43680.42267 | 0.099 | 299.9 |
| bucket | 88541.19607 | 0.049 | 299.7 |
| accumulate | 48053.87921 | 0.090 | 299.6 |
| ddp | 81518.50192 | 0.053 | 299.9 |


![Comparison](benchmarks/comparison.png)

Local pytest result with statement coverage

```
TOTAL                              276     77    72%
3 passed in 10.86s
```
