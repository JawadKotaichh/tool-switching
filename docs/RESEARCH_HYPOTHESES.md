# Research questions and tests

| Research question | Test and competing explanations | Supported interpretation |
|---|---|---|
| Can learned branching accelerate standalone exact SSP solvers? | Use published and learned PI or PE under matched solver conventions within each standalone campaign. Count proofs and compare aggregate charged time. Contrast offline hit rate with net time and inference cost. | Expanded MLP PI improves aggregate time with the same proof count. Learned PE increases aggregate time despite better teacher agreement. |
| Can deployment-aware learning and routing accelerate C-B&B? | Compare C3 at threshold 1 against published C0 at 4, against validation-selected C0 at 1, and at the common threshold 4. Compare C1/C2 with deployment-aware counterparts on common saved preprocessing states. | E11 responds to the joint policy. A large routing-only effect and a small, uncertain pooled same-threshold effect limit the case for general learned acceleration. |
| Where do policies generalize by instance size and visited state? | Compare E11, cross-size, historical independent and fresh cohorts. Track preprocessing proofs, unroutable snapshots and final PI separately. Report teacher agreement by remaining jobs. | Stronger E11 effects and sparse large-state exposure limit claims. A missing route provides evidence about the pipeline boundary under the measured caps. |

The relevant community is researchers and engineers building exact combinatorial optimizers. The practical decision is whether to pay for learned scoring in a complete solver. [Historical analysis](../experiments/historical_results/REPORT.md) · [Paper](../paper/main.pdf)
