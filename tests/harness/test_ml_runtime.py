"""Optional CPU acceptance of sandboxed tensor IPC and host-owned updates (no GPU discovery)."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


def verify(root):
    import numpy as np
    from safetensors.numpy import save_file
    from evolve_harness.ml.runtime import FitLimits, TorchTrial
    from evolve_harness.ml.training import TrainingExposure

    x = np.array([1], dtype=np.float32)
    train, probe = root / "train.st", root / "probe.st"
    save_file({"x": x, "target": x / 4}, str(train))
    save_file({"x": x}, str(probe))
    source = """import torch
from pathlib import Path
def build_model():
    model = torch.nn.Linear(1,1,bias=False)
    with torch.no_grad(): model.weight.zero_()
    return model
def optimizer_spec(): return dict(name="sgd",weight_decay=0.,momentum=0.)
def learning_rate(step,total_steps): return 0.5
def loss(m, a, gen, ctx):
    Path('/scratch/train-only').touch()
    return (m(torch.tensor(a['x']))-torch.tensor(a['target'])).square().mean()
def predict(m, a):
    assert set(a)=={'x'} and not Path('/scratch/train-only').exists()
    assert not Path('/scratch/earlier-probe').exists()
    Path('/scratch/earlier-probe').touch()
    return {'y':m(torch.tensor(a['x']))}
"""
    trial = TorchTrial(
        root, {"pipeline.py": source}, 16000, sys.prefix, FitLimits(1, 16384, 40), [None, None]
    )
    plan = TrainingExposure.for_batch(3, 2, data_parallel_ranks=2, max_examples=6)
    result = trial.fit(plan, 42, [iter([train] * 3), iter([train] * 3)])
    assert (result["parameters"], result["updates"], result["examples"]) == (1, 2, 6)
    predictions = trial.predict(
        42, [(probe, {"y": (1,)}, lambda out: float(out["y"][0])) for _ in range(3)]
    )
    assert predictions == [0.25] * 3


@unittest.skipUnless(
    os.environ.get("EVOLVE_TEST_TORCH_VENV"), "set EVOLVE_TEST_TORCH_VENV to a compatible ML venv"
)
def test_isolated_fit(tmp_path):
    venv = Path(os.environ["EVOLVE_TEST_TORCH_VENV"]).resolve()
    subprocess.run(
        [str(venv / "bin/python"), "-B", __file__, str(tmp_path)],
        check=True,
        timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
