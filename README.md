# Learning to Branch for the Single-Machine Tool Switching Problem

EECE 490 research project at the American University of Beirut. A limited-capacity magazine makes some job orders expensive because they require repeated tool insertions. We study whether learned job selection reduces the effort of exact branch-and-bound and whether its standalone gains survive preprocessing and routing in the complete solver.

Start with the [paper](paper/main.pdf), [project presentation (PDF)](presentation/tool-switching-presentation.pdf), [archived comparison table](paper/tables/archived-comparisons.csv), or the [research rubric evidence](docs/RUBRIC_EVIDENCE.md).

The primary comparison uses all 100 E11 instances. The final paper also reports a retrospective Yanasse subgroup analysis of the same runs. Pooled results for all 170 originals remain in the archive.

| Comparison | Aggregate charged reduction | Optimality proofs |
|---|---:|---:|
| Full E11 (100 instances), published threshold 4 vs learned threshold 1 | 23.98% | 99 → 100 |
| Full E11, threshold 1 for both | 13.83% | 100 → 100 |
| E11-Y (83 Yanasse instances), published threshold 4 vs deployment-aware MLP threshold 1 | 31.82% | 83 → 83 |
| E11-Y, threshold 1 for both | 31.28% | 83 → 83 |
| All 125 retained Yanasse originals, published threshold 4 vs learned threshold 1 | 6.05% | 106 → 107 |

The Yanasse subset was selected after inspecting performance. The threshold-4 reference comparison changes both routing and branching. Common-threshold comparisons hold the routing rule fixed. The only full-E11 proof gain comes from routing. Learned PE increased aggregate time in the standalone evaluation, so the deployed configuration uses published PE. [Protocol](docs/EXPERIMENTAL_PROTOCOL.md) · [Limitations](docs/LIMITATIONS.md)

## Verify the evidence

Use Python 3.11 or newer, a C++17 compiler and CMake 3.16 or newer. Tectonic builds the paper. A Windows build can use MSYS2 UCRT64 GCC and Ninja. On Linux, CMake's default generator works. Run from the repository root.

```sh
python -m pip install -r requirements.txt
```

### Rebuild and inspect archived results

`rebuild_tables.py` regenerates the comparison table from saved measurements. Both `inspect_case.py` commands read saved instance records without launching a solver.

```sh
python scripts/verification/verify_artifacts.py
python scripts/verification/rebuild_tables.py --output build/archived-comparisons.csv
python scripts/verification/rebuild_yanasse_tables.py --output build/yanasse-comparisons.csv
python scripts/verification/inspect_case.py Catanzaro__Tabela1__datA10
python scripts/verification/inspect_case.py Catanzaro__Tabela1__datB4
```

The first case reports objective 8 in all three configurations. In the difficult datB4 case, PE times out at threshold 4 and both PI policies prove optimality at threshold 1. Table generation should print `23.98% 99 100`, `13.83% 100 100` and pooled `0.76% 133 133` for the specified pairs.

The [Yanasse subgroup table](paper/tables/yanasse-comparisons.csv) is a retrospective analysis of the same archived runs. The subgroup command also reports the concentration checks and the two contrasting PI cases.

### Run the live C-B&B smoke test

```sh
python -B router/run_cbb.py smoke --require-published-fidelity
```

This builds and runs a native worker on deterministic synthetic fixtures. Expect `PREPROCESS_PROVEN` with objective 2 and an HGS check with status `COMPLETE`. The smoke test checks pipeline behavior. Benchmark results are reconstructed using the archived verification commands above. [Implementation and fixture details](router/IMPLEMENTATION_REPORT.md#correctness-checks)

### Build and test the native solvers

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
python -m unittest discover -s results/deployment_aware_pi_v1 -p test_continuation.py -v
```

For Windows Ninja, configure with `-G Ninja` from a shell where CMake and UCRT64 GCC are visible. For framework parity, install `requirements-models.txt` and pass `build/pi/ssp_paper` (or `build/pi/ssp_paper.exe`) to `scripts/verification/check_model_parity.py`. The fixture checks scores, selected jobs, ties and features. It adds no benchmark measurements.

## What is in the repository

- `PI-B&B/`, `PE-B&B/`, `router/` contain the canonical source, training and inference interfaces and existing tests. [Algorithms](docs/ALGORITHMS.md)
- `results/deployment_aware_pi_v1/` contains experiment code, models, manifests and primary evidence. [Models](models/MODEL_MANIFEST.md)
- `data/` holds checksum-indexed archives for selected labels and native records. [Data](data/README.md) · [Benchmark catalog](PI-B%26B/data/catalog.csv) · [Archive index](data/ARCHIVE_CONTENTS.csv)
- `investigation/` and the historical paths hold protocol-specific evidence and negative results. [Historical index](experiments/README.md)
- `paper/`, `docs/` and `provenance/` contain the paper, acceptance evidence and source checksums. [Reproducibility](docs/REPRODUCIBILITY.md) · [Clean-checkout verification](docs/CLEAN_CLONE_VERIFICATION.md)

The implementation uses the published solver design with local preprocessing conventions. Deployment-aware labels come from matched post-preprocessing PI trajectories, and routing is selected on original-level validation. The fresh holdout and repeats show weaker effects than E11. [Research overview](RESEARCH_OVERVIEW.md) · [Decision log](docs/RESEARCH_DECISION_LOG.md)

Individual and shared team responsibilities are listed in [Contributions](CONTRIBUTIONS.md). Cite the project with [CITATION.cff](CITATION.cff) and the underlying solver with the [Locatelli, Côté and Coelho preprint](https://arxiv.org/html/2609.03219v1).
