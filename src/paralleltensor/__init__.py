import argparse
import json
import logging
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn


def resources():
    info = psutil.Process().memory_info()
    return {
        "peak_ram_mb": round(getattr(info, "peak_wset", info.rss) / 1e6, 2),
        "cuda_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2)
        if torch.cuda.is_initialized()
        else None,
    }


def main():
    parser = argparse.ArgumentParser(prog="paralleltensor")
    parser.add_argument("--version", action="version", version="1.0.0")
    parser.add_argument("command", choices=commands)
    parser.add_argument("--config", type=Path, help="JSON keyword arguments")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    print(
        json.dumps(
            commands[args.command](
                **(json.loads(args.config.read_text()) if args.config else {})
            ),
            default=str,
            indent=2,
        )
    )


def digits(seed=42):
    import numpy as np

    a = torch.tensor(
        np.loadtxt(Path(__file__).with_name("digits.csv.gz"), delimiter=","),
        dtype=torch.float32,
    )
    a = a[torch.randperm(len(a), generator=torch.Generator().manual_seed(seed))]
    return a[:, :64].reshape(-1, 1, 8, 8) / 16, a[:, 64].long()


from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import timedelta
from tempfile import TemporaryDirectory

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel


@dataclass
class DistributedConfig:
    world_size: int = 2
    backend: str = "gloo"
    device: str = "cpu"
    mode: str = "explicit"
    batch: int = 128
    accumulation: int = 1
    bucket_bytes: int = 0
    epochs: int = 3
    seed: int = 42
    threads: int = 1
    timeout: int = 120
    lr: float = 0.15
    optimizer: str = "sgd"
    clip: float = 5.0
    checkpoint: str = ""
    resume: bool = False

    def __post_init__(self):
        if (
            self.backend != "gloo"
            or self.world_size not in range(1, 9)
            or min(
                self.batch, self.accumulation, self.epochs, self.threads, self.timeout
            )
            < 1
            or self.mode not in ["ddp", "explicit"]
            or (self.device != "cpu" and self.world_size > 1)
        ):
            raise ValueError("Invalid configuration")


class GradientBucket:
    @staticmethod
    def groups(tensors, limit):
        parts = []
        size = 0
        for g in tensors:
            if parts and size + g.nbytes > limit:
                yield parts
                parts = []
                size = 0
            parts.append(g)
            size += g.nbytes
        if parts:
            yield parts


@dataclass
class CommunicationProfiler:
    communication_s: float = 0.0
    operations: int = 0
    payload_bytes: int = 0
    barrier_s: float = 0.0

    def reduce(self, tensor):
        start = time.perf_counter()
        dist.all_reduce(tensor)
        self.communication_s += time.perf_counter() - start
        self.operations += 1
        self.payload_bytes += tensor.nbytes

    def wait(self):
        t = time.perf_counter()
        dist.barrier()
        self.barrier_s += time.perf_counter() - t


class GradientAggregator:
    def __init__(self, profiler, limit=0):
        self.profiler = profiler
        self.limit = limit

    def sync(self, model):
        for group in GradientBucket.groups(
            [p.grad for p in model.parameters() if p.requires_grad], self.limit
        ):
            flat = torch.cat([g.flatten() for g in group])
            self.profiler.reduce(flat)
            for g, v in zip(group, flat.split([g.numel() for g in group])):
                g.copy_(v.view_as(g))

    @staticmethod
    def weighted(means, counts):
        if len(means) != len(counts) or sum(counts) <= 0:
            raise ValueError("Invalid counts")
        return sum(x * n for x, n in zip(means, counts)) / sum(counts)


class GradientCompressor:
    def __init__(self):
        self.error = 0

    def topk(self, x, k):
        v = x.flatten() + self.error
        ids = v.abs().topk(k).indices
        vals = v[ids]
        self.error = (v - torch.zeros_like(v).scatter_(0, ids, vals)).detach()
        return vals, ids, (vals.nbytes + ids.nbytes) / v.nbytes

    @staticmethod
    def fp16(x):
        return x.half()


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 10))


def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(128, 10),
    )


def shard(ids, rank, world):
    return ids[rank::world]


def hook(state, bucket):
    buf = bucket.buffer()
    state.reduce(buf)
    buf.div_(dist.get_world_size())
    fut = torch.futures.Future()
    fut.set_result(buf)
    return fut


class DistributedEvaluator:
    @staticmethod
    @torch.no_grad()
    def accuracy(model, x, y):
        return (model.eval()(x).argmax(1) == y).float().mean().item()


def train_rank(rank, c, factory, data, folder):
    torch.set_num_threads(c.threads)
    torch.manual_seed(c.seed)
    w = c.world_size
    x, y = digits(c.seed) if data is None else data
    x, y = x.to(c.device), y.to(c.device)
    n = int(len(x) * 0.8)
    if n < 1:
        raise ValueError("At least two samples required")
    raw = factory().to(c.device)
    opt = {
        "sgd": lambda: torch.optim.SGD(raw.parameters(), c.lr),
        "momentum": lambda: torch.optim.SGD(raw.parameters(), c.lr, momentum=0.9),
        "adamw": lambda: torch.optim.AdamW(raw.parameters(), c.lr),
    }[c.optimizer]()
    first = 0
    if c.resume:
        payload = load_file(c.checkpoint)
        first = int(payload.pop("epoch"))
        raw.load_state_dict(
            {k[2:]: v for k, v in payload.items() if k.startswith("m.")}
        )
        for i, p in enumerate(raw.parameters()):
            for k, v in payload.items():
                if k.startswith(f"o.{i}."):
                    opt.state[p][k.split(".")[-1]] = (
                        v.to(p.device) if not k.endswith("step") else v
                    )
    prof = CommunicationProfiler()
    ddp = w > 1 and c.mode == "ddp"
    if w > 1:
        for p in raw.parameters():
            dist.broadcast(p.data, 0)
    m = DistributedDataParallel(raw) if ddp else raw
    if ddp:
        m.register_comm_hook(prof, hook)
    agg = GradientAggregator(prof, c.bucket_bytes)
    steps = 0
    total = 0.0
    if w > 1:
        dist.barrier()
    start = time.perf_counter()
    for epoch in range(first, first + c.epochs):
        order = torch.randperm(
            n, generator=torch.Generator().manual_seed(c.seed + epoch)
        )
        for ids in order.split(c.batch):
            local = shard(ids, rank, w)
            opt.zero_grad()
            chunks = local.chunk(c.accumulation)
            for j, b in enumerate(chunks):
                with m.no_sync() if ddp and j < len(chunks) - 1 else nullcontext():
                    loss = F.cross_entropy(m(x[b]), y[b], reduction="sum")
                    total += loss.item()
                    (loss * ((w if ddp else 1) / len(ids))).backward()
            if w > 1 and not ddp:
                agg.sync(raw)
            nn.utils.clip_grad_norm_(raw.parameters(), c.clip)
            opt.step()
            steps += 1
        if w > 1:
            prof.wait()
    duration = time.perf_counter() - start
    loss = torch.tensor(total, dtype=torch.double)
    flat = nn.utils.parameters_to_vector(raw.parameters()).detach()
    delta = torch.zeros(1)
    if w > 1:
        dist.all_reduce(loss)
        ref = flat.clone()
        dist.broadcast(ref, 0)
        delta = (flat - ref).abs().max()
        dist.all_reduce(delta, op=dist.ReduceOp.MAX)
    if rank == 0:
        if c.checkpoint:
            payload = {
                "epoch": torch.tensor(first + c.epochs),
                **{"m." + k: v for k, v in raw.state_dict().items()},
            }
            for i, p in enumerate(raw.parameters()):
                for k, v in opt.state[p].items():
                    payload[f"o.{i}.{k}"] = v
            save_file(payload, c.checkpoint)
        save_file({"params": flat}, str(folder / "params"))
        result = dict(
            seconds=duration,
            samples_s=n * c.epochs / duration,
            step_ms=duration * 1000 / steps,
            loss=loss.item() / n / c.epochs,
            accuracy=DistributedEvaluator.accuracy(raw, x[n:], y[n:]),
            sync_error=delta.item(),
            compute_and_optimizer_s=duration - prof.barrier_s - prof.communication_s,
            duplicates=0,
            **asdict(prof),
            **resources(),
        )
        (folder / "metrics").write_text(json.dumps(result))


def worker(rank, c, factory, data, folder):
    try:
        if c.world_size > 1:
            dist.init_process_group(
                "gloo",
                init_method=(folder / "store").as_uri(),
                world_size=c.world_size,
                rank=rank,
                timeout=timedelta(seconds=c.timeout),
            )
        train_rank(rank, c, factory, data, folder)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class ProcessManager:
    def run(self, c, factory, data, folder):
        if c.world_size == 1:
            return worker(0, c, factory, data, folder)
        ctx = mp.spawn(
            worker, args=(c, factory, data, folder), nprocs=c.world_size, join=False
        )
        start = time.monotonic()
        try:
            while not ctx.join(timeout=1):
                if time.monotonic() - start > c.timeout:
                    raise TimeoutError("Local worker deadline")
        finally:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.terminate()
                proc.join(5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()


class DistributedTrainer:
    def __init__(self, config):
        self.config = config

    def fit(self, model_factory=mlp, dataset=None):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            ProcessManager().run(self.config, model_factory, dataset, path)
            self.parameters = load_file(str(path / "params"))["params"]
            return json.loads((path / "metrics").read_text())


class PipelineSimulator:
    def run(self, stages=(1, 2, 1), microbatches=4, communication=0.1):
        ready = [0.0] * len(stages)
        finish = {}
        events = []
        for direction in [1, -1]:
            for b in range(microbatches):
                for i in (
                    range(len(stages))
                    if direction == 1
                    else reversed(range(len(stages)))
                ):
                    prev = finish.get((direction, b, i - direction))
                    t = max(ready[i], prev + communication if prev is not None else 0.0)
                    ready[i] = t + stages[i]
                    finish[direction, b, i] = ready[i]
                    events.append([direction, b, i, t, ready[i]])
        span = max(ready)
        return {
            "simulation": True,
            "events": events,
            "duration": span,
            "utilization": 2 * sum(stages) * microbatches / (len(stages) * span),
        }


class ClusterSimulator:
    def run(self, compute=(1, 1.2), bandwidth=1e9, latency=0.001, payload=1000000):
        n = len(compute)
        ring = 2 * (n - 1) * (latency + payload / n / bandwidth)
        return {
            "simulation": True,
            "ring_s": ring,
            "step_s": max(compute) + ring,
            "wait_s": [max(compute) - x for x in compute],
        }


def train(model="mlp", **kw):
    return DistributedTrainer(DistributedConfig(**kw)).fit(
        {"mlp": mlp, "cnn": cnn}[model]
    )


def benchmark(seed=42, four=False):
    rows = []
    cases = [
        ("single", 1, 1, 0),
        ("explicit", 2, 1, 0),
        ("bucket", 2, 1, 100000),
        ("accumulate", 2, 3, 100000),
        ("ddp", 2, 1, 0),
    ]
    if four:
        cases.append(("four", 4, 1, 100000))
    for name, w, a, b in cases:
        c = DistributedConfig(
            world_size=w,
            mode="ddp" if name == "ddp" else "explicit",
            accumulation=a,
            bucket_bytes=b,
            seed=seed,
        )
        trainer = DistributedTrainer(c)
        metrics = trainer.fit()
        if w == 1:
            ref = trainer.parameters
            baseline = metrics["seconds"]
        diff = (ref - trainer.parameters).abs().max().item()
        if diff > 1e-5 or metrics["sync_error"] > 1e-6:
            raise ArithmeticError(diff)
        speed = baseline / metrics["seconds"]
        rows.append(
            dict(
                model=name,
                config=asdict(c),
                speedup=speed,
                efficiency=speed / w,
                max_error=diff,
                **metrics,
            )
        )
    return rows


commands = {
    "inspect": lambda: asdict(DistributedConfig()),
    "train": train,
    "profile": train,
    "simulate": ClusterSimulator().run,
    "pipeline": PipelineSimulator().run,
    "compare": benchmark,
    "benchmark": benchmark,
}

