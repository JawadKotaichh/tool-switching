# Archived data

Normalized SSP1 inputs are in [PI-B&B/data](../PI-B%26B/data). Their CSV links to the public HGS-SSP benchmark source and stores raw and canonical SHA-256. The reviewer workflow consumes the normalized data.

The four [indexed archives](ARCHIVE_CONTENTS.csv) contain 44,635 selected deployment train/validation vectors, historical PI committed label streams, and native evaluation outputs and repeats from the corrected handoff. Complete primary arm JSONs and the correction overlay are also directly browsable in [evaluation](../results/deployment_aware_pi_v1/evaluation). No original handoff ZIP is duplicated in the submission.

From the repository root, run `python scripts/verification/verify_artifacts.py` or `python scripts/verification/verify_artifacts.py --extract-to /path/to/separate/folder`. The second command restores original path names to a separate folder after validating each archive member. It rejects a file with mismatched contents if it already exists there. Original manifest path aliases are documented in [Source audit](../docs/SOURCE_AUDIT.md).
