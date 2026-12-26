# Hadj Salem 2025 V3, Set-III as classical SSP instances

These are 720 classical SSP instances derived deterministically from the public SSP-NPM Set-III. They are not original single-machine data, and this project did not generate the underlying data.

**Final test only.** Never use these files for training, labels, features, tuning, threshold selection, model choice or trial runs. No solver has been run on them.

## Source

- Khadija Alice Hadj Salem, Arthur Kramer and Alexis Robbes. *Instances for the Job Sequencing and Tool Switching Problem with Non-identical Parallel Machines (SSP-NPM)*. Mendeley Data, V3, 2025. [doi:10.17632/6vxr354dpk.3](https://doi.org/10.17632/6vxr354dpk.3)
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files here are adapted from the original.
- Related paper: *Job sequencing and tool switching problem with non-identical parallel machines: mathematical formulations and modeling improvements*, European Journal of Operational Research 330(2), 416-426, 2026. [doi:10.1016/j.ejor.2025.09.026](https://doi.org/10.1016/j.ejor.2025.09.026)
- The archive SHA-256 and all source details are in [source.json](source.json). The ZIP and Sets I and II are not stored in git.

## What was changed

1. The tools-by-jobs matrix was transposed to jobs by tools.
2. C is the smallest original machine capacity that fits every job.
3. Machine assignment, processing times and switching times were dropped.
4. All jobs, tools and their order were kept. Files are stored as `SSP1`.

The objective is the classical number of tool switches, not the makespan used in the source paper.

## Counts

| Item | Count |
|---|---:|
| Instances | 720 |
| Nontrivial (C is smaller than the number of used tools) | 713 |
| Trivial, kept in the data | 7 |
| Same reduced structure as any of the 1,730 classical instances | 0 |
| Distinct reduced structures | 720 |
| C equals the largest job | 543 |

Later reports must show both groups: all 720 and the 713 nontrivial instances. The 713 group was fixed before any run and is for reporting only.

## Files

- `normalized/`: the instances
- `manifest.csv`, `manifest.json`: identity, source, hashes and sizes
- `structure_groups.csv`: exact structure groups for these and the classical instances
- `audit.json`: all counts and the expected values
- `manifest.sha256`: checksums of the files above. Each instance hash is in the manifest.

Check everything from the repository root:

```powershell
python -m experiments.r2_r5_r8 verify-external
```
