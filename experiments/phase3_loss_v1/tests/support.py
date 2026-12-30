"""Small handmade fixtures. No test trains on real data or starts a timed search."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

import numpy as np

from experiments.phase3_loss_v1 import data
from experiments.r2_r5_r8.tests import support as r5  # noqa: F401


def temporary(case):
    folder = Path(tempfile.mkdtemp(prefix="ssp-phase3-test-")).resolve()
    case.addCleanup(shutil.rmtree, folder, ignore_errors=True)
    return folder


def state(costs, *, key="k", instance="i", pi=0, features=31, seed=0, x=None):
    n = len(costs)
    rng = np.random.default_rng(seed)
    return data.students().State(key, instance, "Family", "0" * 64, [90, 91, 92], list(range(n)), pi, np.array(costs, dtype=np.int64),
                                 rng.normal(size=(n, features)) if x is None else x)


def splits(train=300, validation=40, seed=5):
    rng = np.random.default_rng(seed)

    def make(count, tag):
        rows = []
        for i in range(count):
            n = int(rng.integers(1, 9))
            costs = rng.integers(1, 60, size=n)
            rows.append(state(costs, key=f"{tag}{i:04d}", instance=f"{tag}{i % 7}", pi=int(rng.integers(n)), seed=int(rng.integers(1 << 30))))
        return rows
    return dict(train=make(train, "t"), validation=make(validation, "v"))


def record(policy, instance, rep, *, charged=1., proof=True, status="PROVEN", threshold="always_pi"):
    return dict(policy=policy, instance_id=instance, rep=rep, charged_seconds=charged, proof=proof, status=status, threshold=threshold)
