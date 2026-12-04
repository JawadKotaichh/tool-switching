"""Display a frozen case's recorded policies and matched proof fields without invoking the solver."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results/deployment_aware_pi_v1/evaluation"


def show(name):
    if Path(name).name != name or any(c in name for c in ("/", "\\", ":")):
        raise SystemExit("Use a canonical original ID")
    matches = [f for f in ROOT.glob("timing_corrected/*/reconstructed.json")
               if any(record["original"] == name for record in json.loads(f.read_bytes()))]
    if len(matches) != 1:
        raise SystemExit(f"Expected one archived original for {name}")
    table = matches[0]
    records = json.loads(table.read_bytes())
    folder = table.parent / name
    if not (folder / "correction.json").exists():
        folder = ROOT / table.parent.name / name
    pre = json.loads((folder / "preprocess.json").read_bytes())
    snapshot = pre["snapshot"]
    print(name, "|", table.parent.name, "| preprocess:", pre["native"]["status"])
    if snapshot:
        print("Verified preprocessing bounds:", snapshot["LB"], snapshot["UB"])
    for method, threshold in (("C0", 4), ("C0", 1), ("C3", 1)):
        record = next(r for r in records if (r["original"], r["config"], r["threshold"]) == (name, method, threshold))
        print(f"{method}@{threshold}: {record['arm'] or 'preprocessing'}, {record['status']}, "
              f"{record['charged_seconds']:.6f}s charged")
        if record["arm"] and record["status"] == "PROVEN":
            arm = json.loads((folder / f"{record['arm']}.json").read_bytes())["native"]
            print("  certified objective:", arm["optimal_objective"], "| feasible witness:", arm["witness"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original")
    show(parser.parse_args().original)
