# Fidelity to the published C-B&B

- Total limit 1200 s per original, threshold 4, 1 ms for each short stage, original stage order: as published (Algorithm 2, sections 7 and 8).
- Compared with `router/PAPER_FIDELITY_MATRIX.md`. The solver is the project's own implementation of the published description. It is not the authors' program, and no parity with it is claimed.
- HGS settings {"seed": 42, "population": 20, "offspring_batch": 40, "elite": 10, "closest": 3, "no_improvement": 0} (0 means the native default of 20 times n offspring without improvement) are project conventions. The paper does not report them. The R5 protocol uses the same values, so nothing was overridden.
- The memo limit of 10,000,000 entries is a project convention.
- Memory ceiling 16,000,000,000 bytes per process tree is a local safety ceiling, the same for all configurations. The R5 launch check needs about 1.25 times the ceiling as free memory, which this host can never have, so it is replaced by monitoring and a Windows job limit. The owner approved this.
- Preprocessing runs once per original. Its full time is charged to each of the six configurations. These are matched estimates, not six cold end-to-end runs.
- R5's 120 s preprocessing cap, its size-dependent final caps and Phase 3's 2 GiB memory are not used.
- The native limit ends min(0.25 s, 10%) before the outer deadline so that the answer still arrives in time. This reserve is inside the 1200 s.
- The launch, input reading, search, model loading and result checks are all inside the measured time. Saving results is outside.
- Hardware: AMD Ryzen 7 7730U with Radeon Graphics, 15.4 GiB RAM, Windows-11-10.0.26300-SP0. The paper used an Apple M3 with 16 GB. Times are not comparable with the paper.
- The raw source files are not in the repository. Their hashes come from the catalog and were not checked again. The normalized files were hashed and match the appendix.
- The first preflight was blocked by one R5 test about killed processes. The cause was the Python launcher used by the test, not the solver. The evidence is in `preflight_attempts/`. That suite now runs without the launcher, and a new test checks the real solver.
- The Hadj Salem data was not used. R2 and R8 tooling tests that parse it were not run.
