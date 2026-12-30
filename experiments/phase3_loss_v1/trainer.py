"""One training fit. Started by campaign.py as a new process: python -m experiments.phase3_loss_v1.trainer ..."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import random
import sys
import time
import warnings

from .protocol import FIT_SECONDS, TRAINING, check_root, read, require, save, sha, utc


class FitFailed(RuntimeError):
    """The fit failed by itself. It is not repeated."""


def set_seeds(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def deterministic():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def weights_sha(state):
    total = hashlib.sha256()
    for key, tensor in state.items():
        total.update(key.encode() + tensor.detach().numpy().tobytes())
    return total.hexdigest()


def fit(rows, scaler, family, coefficient, seed, *, max_epochs=TRAINING["max_epochs"], deadline=math.inf, record=None):
    """The old training loop with another loss. Extra logging reads values and never feeds back."""
    import torch
    from . import losses
    from .data import students

    set_seeds(seed)
    model = students().make_mlp(torch, scaler.n_features_in_)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING["learning_rate"], weight_decay=TRAINING["weight_decay"])
    size = max(len(s.q) for split in ("train", "validation") for s in rows[split])
    train, val = (losses.tensors(rows[name], scaler, size) for name in ("train", "validation"))
    batch_size = TRAINING["batch_states"]

    def forward(batch):
        score = model(batch[0]).squeeze(-1)
        return losses.per_state(family, coefficient, score, *batch[1:]).mean(), score

    def parts(score, batch):
        with torch.no_grad():
            return [v.mean().item() for v in losses.components(score, *batch[1:])]

    rng = torch.Generator().manual_seed(seed)
    info = dict(initial_weights_sha256=weights_sha(model.state_dict()), first_order_sha256=None)
    log, best_loss, best, best_epoch = [], math.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train[0]), generator=rng)
        if epoch == 1:
            info["first_order_sha256"] = hashlib.sha256(order.numpy().tobytes()).hexdigest()
        sums, norms = [0.] * 4, []
        for batch in order.split(batch_size):
            if time.monotonic() > deadline:
                raise FitFailed(f"TIME_LIMIT in epoch {epoch}")
            optimizer.zero_grad()
            data = tuple(x[batch] for x in train)
            value, score = forward(data)
            value.backward()
            norm = math.sqrt(sum(p.grad.pow(2).sum().item() for p in model.parameters()))
            if not (math.isfinite(value.item()) and math.isfinite(norm)):
                log.append(dict(epoch=epoch, nonfinite="training loss or gradient"))
                if record:
                    record(log, info)
                raise FitFailed(f"NONFINITE training loss or gradient in epoch {epoch}")
            optimizer.step()
            norms.append(norm)
            for i, v in enumerate([value.item(), *parts(score.detach(), data)]):
                sums[i] += v * len(batch)
        model.eval()
        total, held = 0., [0.] * 3
        with torch.inference_mode():
            for i in range(0, len(val[0]), batch_size):
                data = tuple(x[i:i + batch_size] for x in val)
                weight = min(batch_size, len(val[0]) - i)
                value, score = forward(data)
                total += value.item() * weight
                for k, v in enumerate(parts(score, data)):
                    held[k] += v * weight
        value = total / len(val[0])
        n = len(train[0])
        row = dict(epoch=epoch, train_loss=sums[0] / n, train_O=sums[1] / n, train_A=sums[2] / n, train_R=sums[3] / n,
                   gradient_norm_mean=math.fsum(norms) / len(norms), gradient_norm_max=max(norms), nonfinite=None)
        held = [v / len(val[0]) for v in held]
        if all(map(math.isfinite, (value, *held))):
            row.update(validation_loss=value, validation_O=held[0], validation_A=held[1], validation_R=held[2])
        else:
            row.update(validation_loss=None, nonfinite="validation loss")
        log.append(row)
        if row["validation_loss"] is not None and value < best_loss:
            best_epoch, best_loss = epoch, value
            best = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        if record:
            record(log, info)
        if epoch - best_epoch >= TRAINING["patience"]:
            break
    if best is None:
        raise FitFailed("NONFINITE validation loss in every epoch")
    model.load_state_dict(best)
    return model.eval(), log, best_epoch, info


def run(root, plan_path, name, folder):
    """Train, export and check one planned model."""
    began = time.monotonic()
    deterministic()
    import joblib
    import torch
    from . import data, native_adapter

    folder = Path(folder)
    plan = read(plan_path)
    spec = next(f for f in plan["fits"] if f["id"] == name)
    result = dict(id=name, spec=spec, started_utc=utc(), status="FAILED", reason=None)

    def record(log, info):
        save(folder / "history.json", dict(epochs=log, **info))

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            splits = data.load_clean()
            require(sha(root / "scaler.joblib") == plan["scaler_sha256"], "The shared scaler changed")
            scaler = joblib.load(root / "scaler.joblib")
            fit_began = time.monotonic()
            model, log, best, info = fit(splits, scaler, spec["family"], spec["coefficient"], spec["seed"],
                                         deadline=began + FIT_SECONDS, record=record)
            seconds = time.monotonic() - fit_began
        native_adapter.export(model, scaler, folder)
        parity = native_adapter.check_export(folder, splits, model, scaler)
        result.update(status="COMPLETE", best_epoch=best, epochs=len(log), training_seconds=seconds,
                      stopped_early=len(log) < TRAINING["max_epochs"], best_validation_loss=log[best - 1]["validation_loss"],
                      gradient_norm_max=max(r["gradient_norm_max"] for r in log),
                      gradient_norm_mean=math.fsum(r["gradient_norm_mean"] for r in log) / len(log),
                      warnings=sorted({str(w.message) for w in caught}), export_check=parity, **info,
                      training=TRAINING, torch=torch.__version__)
    except Exception as error:  # every failure of the fit itself is final
        result["reason"] = f"{type(error).__name__}: {error}"
    result.update(process_seconds=time.monotonic() - began, finished_utc=utc())
    if result["status"] == "COMPLETE" and result["process_seconds"] > FIT_SECONDS:
        result.update(status="FAILED", reason="TIME_LIMIT")
    result["outputs"] = {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*"))
                         if p.is_file() and p.name not in ("result.json", "log.txt", "started.json")}
    save(folder / "result.json", result)
    print(name, result["status"], result["reason"] or f"best epoch {result['best_epoch']}", flush=True)
    return 0 if result["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "plan", "id", "folder"):
        parser.add_argument(f"--{key}", required=True)
    a = parser.parse_args()
    sys.exit(run(check_root(a.root), a.plan, a.id, a.folder))
