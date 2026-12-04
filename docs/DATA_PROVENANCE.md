# Data provenance

Public SSP benchmark requirements are normalized into SSP1 matrices. The [catalog](../PI-B%26B/data/catalog.csv) records source, normalized path, size, raw digest and canonical digest. [Data restore and counts](../data/README.md)

Deployment study rosters group by canonical original ID and digest. The 800 training roster originals yielded 41,000 accepted states from 432 contributors. The 102 validation originals yielded 3,635 accepted states from 68. The 170 test originals have mutually distinct canonical identifiers and no overlap with either roster. The audit excludes known protected originals and the superseded contaminated pilot. [Rosters](../results/deployment_aware_pi_v1/manifests/rosters-v1.json)

Keep the historic 39,373-state union, the expanded 26,162/5,209/6,359 standalone splits, the PE offline labels and the deployment-aware data separate. Incomplete teacher vectors are saved separately where available and excluded from the training manifests. Archive members retain the original solver and dataset path names. [Evidence reconciliation](../paper/EVIDENCE_RECONCILIATION.md)
