# Public interfaces

## resources

`resources()`




## main

`main()`




## digits

`digits(seed=42)`




## DistributedConfig

`DistributedConfig(world_size: int = 2, backend: str = 'gloo', device: str = 'cpu', mode: str = 'explicit', batch: int = 128, accumulation: int = 1, bucket_bytes: int = 0, epochs: int = 3, seed: int = 42, threads: int = 1, timeout: int = 120, lr: float = 0.15, optimizer: str = 'sgd', clip: float = 5.0, checkpoint: str = '', resume: bool = False) -> None`

DistributedConfig(world_size: int = 2, backend: str = 'gloo', device: str = 'cpu', mode: str = 'explicit', batch: int = 128, accumulation: int = 1, bucket_bytes: int = 0, epochs: int = 3, seed: int = 42, threads: int = 1, timeout: int = 120, lr: float = 0.15, optimizer: str = 'sgd', clip: float = 5.0, checkpoint: str = '', resume: bool = False)


## GradientBucket

`GradientBucket()`




## CommunicationProfiler

`CommunicationProfiler(communication_s: float = 0.0, operations: int = 0, payload_bytes: int = 0, barrier_s: float = 0.0) -> None`

CommunicationProfiler(communication_s: float = 0.0, operations: int = 0, payload_bytes: int = 0, barrier_s: float = 0.0)
- `reduce(self, tensor)`
- `wait(self)`

## GradientAggregator

`GradientAggregator(profiler, limit=0)`


- `sync(self, model)`

## GradientCompressor

`GradientCompressor()`


- `topk(self, x, k)`

## mlp

`mlp()`




## cnn

`cnn()`




## shard

`shard(ids, rank, world)`




## hook

`hook(state, bucket)`




## DistributedEvaluator

`DistributedEvaluator()`




## train_rank

`train_rank(rank, c, factory, data, folder)`




## worker

`worker(rank, c, factory, data, folder)`




## ProcessManager

`ProcessManager()`


- `run(self, c, factory, data, folder)`

## DistributedTrainer

`DistributedTrainer(config)`


- `fit(self, model_factory=<function mlp at 0x000001D2AD5B7CE0>, dataset=None)`

## PipelineSimulator

`PipelineSimulator()`


- `run(self, stages=(1, 2, 1), microbatches=4, communication=0.1)`

## ClusterSimulator

`ClusterSimulator()`


- `run(self, compute=(1, 1.2), bandwidth=1000000000.0, latency=0.001, payload=1000000)`

## train

`train(model='mlp', **kw)`




## benchmark

`benchmark(seed=42, four=False)`


