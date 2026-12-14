import pytest

from paralleltensor import *


def test_math():
    ids = torch.arange(13)
    assert torch.equal(
        torch.cat([shard(ids, i, 3) for i in range(3)]).sort().values, ids
    )
    assert GradientAggregator.weighted([1.0, 4.0], [2, 1]) == 2
    g = GradientCompressor()
    x = torch.arange(12.0)
    v, i, r = g.topk(x, 2)
    assert torch.equal(torch.zeros_like(x).scatter_(0, i, v) + g.error, x) and r == 0.5
    assert PipelineSimulator().run()["utilization"] <= 1
    assert ClusterSimulator().run()["ring_s"] > 0
    with pytest.raises(ValueError):
        DistributedConfig(timeout=0)


def test_checkpoint(tmp_path):
    p = str(tmp_path / "m")
    x, y = digits()

    def fit(epochs, resume=False, w=1):
        t = DistributedTrainer(
            DistributedConfig(
                world_size=w,
                epochs=epochs,
                checkpoint=p,
                resume=resume,
                bucket_bytes=100000,
                optimizer="momentum",
                accumulation=3,
            )
        )
        r = t.fit(mlp, (x[:201], y[:201]))
        assert r["sync_error"] < 1e-6
        return t.parameters

    ref = fit(2)
    fit(1, w=2)
    assert torch.allclose(ref, fit(1, True), atol=1e-5)


def test_gradient():
    x, y = digits()
    m = mlp()
    F.cross_entropy(m(x[:13]), y[:13]).backward()
    ref = m[1].weight.grad.clone()
    m.zero_grad()
    for ids in torch.arange(13).split(4):
        (F.cross_entropy(m(x[ids]), y[ids], reduction="sum") / 13).backward()
    assert torch.allclose(ref, m[1].weight.grad, atol=1e-6)
