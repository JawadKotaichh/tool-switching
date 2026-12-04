# Source and artifact provenance

The [file manifest](../provenance/SOURCE_FILE_MANIFEST.csv) records SHA-256 for the source and evidence distributed here. The [package checksums](../provenance/SHA256SUMS.txt) bind the manuscript, data archives, figures and result tables. The [runtime environment](../provenance/ENVIRONMENT_MANIFEST.json) records the original platform and package versions.

The canonical solvers use the relative paths expected by CMake, native inference and experiment scripts. Benchmark rosters and model manifests bind measurements to their dataset and model identities. The archive index binds each member's path and content digest. Diagnostic paths and revision labels use neutral identifiers. Numeric measurements, proof outcomes, sample identities and model weights remain available for independent verification.

The distribution excludes generated binaries, build caches, alternative implementation snapshots and oversized optional historical Extra Trees models. Saved results for those models are included. [Source audit](SOURCE_AUDIT.md) · [Experiments](../experiments/README.md)
