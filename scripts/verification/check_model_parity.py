"""Compare final native and framework predictions on a small deterministic fixture."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import torch
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "PI-B&B/scripts"))
from pi_mlp_training import features  # noqa: E402
from run_pi_depth1_students_v1 import make_mlp, pick  # noqa: E402


def check(executable, method):
    seed = ROOT / f"results/deployment_aware_pi_v1/models/deployment_aware/{method}/seed_42"
    attempt = json.loads((seed / "complete.json").read_bytes())["attempt"]
    files = seed / attempt / "models"
    instance = ROOT / "PI-B&B/tests/fixtures/repeated_tools.ssp"
    _, dims, *rows = instance.read_text().splitlines()
    _, m, c = map(int, dims.split())
    jobs = [{i for i, value in enumerate(row.split()) if value == "1"} for row in rows]
    prefixes = [[0], [0, 1], [1, 3], [1, 0, 3]]
    request = dict(instance=str(instance), mode="student_validate", branching_policy=method, states=prefixes,
                   model_path=str(files / f"{method}.sspmodel"), seconds=10)
    run = subprocess.run([str(executable.resolve())], input=json.dumps(request) + "\n",
                         text=True, capture_output=True, timeout=15, check=True)
    result = json.loads(run.stdout)
    if result.get("status") != "COMPLETE" or result["synthetic_ties"] != [5] * 5:
        raise RuntimeError(result)
    if method == "mlp":
        model = make_mlp(torch, 31)
        model.load_state_dict(torch.load(files / "mlp.pt", weights_only=True, map_location="cpu"))
        model.eval()
        scaler = joblib.load(files / "mlp_scaler.joblib")

        def predict(values):
            with torch.inference_mode():
                return model(torch.from_numpy(scaler.transform(values))).detach().numpy().ravel()
    else:
        model = XGBRegressor(n_jobs=1)
        model.load_model(files / "xgboost.xgb.json")
        predict = model.predict
    for prefix, state in zip(prefixes, result["states"], strict=True):
        independent = np.asarray(features(jobs, m, c, prefix))
        remaining = [j for j in range(len(jobs)) if j not in prefix]
        if state["remaining"] != remaining:
            raise RuntimeError(f"Candidate order differs: {method}, {prefix}")
        np.testing.assert_allclose(independent, state["features"], rtol=1e-12, atol=1e-12)
        scores = predict(independent)
        tolerance = 1e-9 if method == "mlp" else 1e-6
        np.testing.assert_allclose(scores, state["scores"], rtol=tolerance, atol=tolerance)
        if state["chosen"] != pick(remaining, state["PI_job"], scores, maximize=method == "mlp"):
            raise RuntimeError(f"Action differs: {method}, {prefix}")
    print(f"{method}: feature, score, action and tie parity on {len(prefixes)} fixed states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    for policy in ("mlp", "xgboost"):
        check(args.native, policy)
