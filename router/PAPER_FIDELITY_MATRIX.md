# C-B&B paper-to-code fidelity matrix

This audit covers C0, the published-policy reference used in the submitted study. It traces the [C-B&B specification][spec] to the [paper solver core][core], the [canonical router][router] and the separate [instrumented benchmark worker][benchmark]. The tests below identify which path they exercise. The [implementation report][implementation], [snapshot schema][snapshot] and [algorithms overview][algorithms] provide supporting detail.

## Why this is the strongest feasible comparator

The research asks whether learned PI branching and a validation-selected threshold improve the C-B&B pipeline. The published PI policy and threshold embedded in that pipeline are the most directly relevant reference. Standalone HGS can supply an incumbent but does not certify optimality or exercise the PI/PE router. LSS04 is a relevant exact solver and the precursor of PE's branching scheme. Substituting it, or a different exact formulation, also changes the search framework and therefore cannot isolate the interventions studied here. In §8.2 the C-B&B authors reimplemented LSS04 and controlled environment, time limit and the HGS upper bound. This illustrates the value of an aligned comparison. [C-B&B §§5, 7 and 8.2][spec]

The C-B&B paper links HGS-SSP for benchmark instances. The linked public project contains the standalone HGS source, benchmark instances and a CLI reporting heuristic objective and CPU time. The reviewed paper and linked resources did not supply the full author C-B&B executable with PI, PE, PI-H and routing. The independently implemented specification is the strongest feasible reference for this intervention. It permits a comparison in the same worker environment, with independent checks of objectives, bounds and proof propagation. [C-B&B §8.1][spec] · [Public HGS-SSP][hgs-repo] · [Experiment protocol][protocol]

## Current paper-to-code matrix

The benchmark worker uses the paper solver core through its [instrumented search adapter][bench-search]. Its [direct end-to-end entry point][direct] supports parity checks on selected cases. The canonical router has its own [native adapter][router-search] and [Python interface][cli]. The [optimized standalone PE solver][standalone-pe] is a separate implementation of PE with additional rule-level fixtures.

### SSP objective and PI-B&B

| Published requirement | Original paper section | Actual implementation | Repository file/function | Independent verification | Residual difference and its effect |
|---|---|---|---|---|---|
| SSP objective and fixed-order tool replacement | §3 | Charge insertions between successive magazines with free initial loading. IGA returns the scalar and KTNS constructs a covering magazine sequence. | [Core][core] `Model::iga`, `Model::ktns`, `verify_incumbent` | [Paper tests][paper-tests] compare fixed-order costs with independent magazine-state dynamic programming and check magazine capacity and coverage. | Equal-cost magazine traces can differ. HGS's raw IGA trace is discussed below. |
| Two-job root and reversal symmetry | §4.2 | Choose the unordered pair maximizing tool-set symmetric difference and retain its increasing-ID orientation. Insertion preserves that pair's order, keeping one orientation from each reversal class. | [Core][core] `Model::seed`, `Engine::dfs`; [benchmark adapter][bench-search] `search` | [Paper tests][paper-tests] count the permutations consistent with the seed orientation on the recurrence fixture and check exact solver objectives. | The first maximizing pair in a fixed scan wins ties. Pair and orientation choices can affect traversal and capped runtime. |
| Published maximin selection | §4.2 | Choose the remaining job whose smallest tool-union size with an already scheduled job is largest. Keep the smallest job ID on a tie. | [Core][core] `Model::rest`, `Model::job`, `union_size` | [Paper tests][paper-tests] compare fixed-policy traversal with the recurrence and check objective agreement. | Deterministic tie resolution can affect tree size. The learned PI policy replaces this selection during final PI only. |
| L1 | §4.1, Prop. 1 | Add the smaller of the unseen required-tool count and the nonnegative excess of the required-tool universe over capacity to the partial objective. | [Core][core] `Engine::bounds` | Independent L1 values and admissibility across partial sequences. [Paper tests][paper-tests] | Use the actual required-tool union. The formula agrees when all declared tools are needed and avoids overcharging unused tools. |
| L2 | §4.1, Prop. 2 | For every pivot and subset of at most two remaining jobs, minimize the three tool interactions over before/after assignments, include the shared-tool correction and maximize the resulting bound. | [Core][core] `Engine::bounds` | Independent L2 and comparison with optimal compatible completions. [Paper tests][paper-tests] | Local caching and polling affect work per node. |
| L3 and MST | §4.1, Prop. 3, Algorithm 1 | Weight edges by nonnegative tool-union excess. Exclude edges between nonconsecutive scheduled jobs and use Kruskal. Iteratively remove a remaining job incident to the largest count of cheapest eligible tree edges and retain the highest tree bound. | [Core][core] `Engine::mst`, `Engine::l3` | Separately coded spanning-tree bound and admissibility checks. [Paper tests][paper-tests] | Ties can change the deletion path and bound strength. Each computed tree still provides a valid bound. |
| DFS and complete insertion enumeration | §4.2 | Use the maximum of L1–L3. At an unfathomed node visit each insertion position of the selected job from left to right in depth-first order. | [Core][core] `Engine::bounds`, `Engine::dfs`, `insert` | Exhaustive objective checks, an independent branching recurrence and native tests that change the ordering hook. [Paper tests][paper-tests] · [Stage tests][stage-tests] | Learned selection changes traversal and may change which proofs fit the budget. It retains every insertion position. |

### PE-B&B

| Published requirement | Original paper section | Actual implementation | Repository file/function | Independent verification | Residual difference and its effect |
|---|---|---|---|---|---|
| Append branching and fixed DFS order | §5 | Append one remaining job per child. Recurse in an order fixed from the incumbent or input order at stage start. | [Core][core] `Engine::dfs`; [benchmark adapter][bench-search] `search` | Reversed forced-route order and standalone reference-order fixtures. [Router tests][router-tests] · [PE tests][pe-tests] | Without an incumbent, short PE also evaluates the input-order permutation under its cap. |
| L4 | §5.1, Prop. 4 | Add to the KTNS prefix cost the number of active tools, less the number that could already be loaded, capped by capacity. Active tools come from the last job and unscheduled jobs. The empty prefix uses required-tool excess. | [Core][core] `Engine::l4` | L4 checked against the best compatible prefix completion and an independent formula check. [Paper tests][paper-tests] · [PE tests][pe-tests] | The empty-prefix convention supplies a valid root bound. |
| Identical-magazine dominance | §5.2, Prop. 5 | Prune a descending final pair if both jobs share the same KTNS magazine. | [Core][core] `Engine::dominated` | PE objective checks with dominance off and on, plus positive and negative fixtures. [Paper tests][paper-tests] · [PE tests][pe-tests] | KTNS tie resolution can affect which nodes trigger the rule. |
| Suffix-supported adjacent swap | §5.2, Prop. 6 | For a descending adjacent pair, require that the earlier job's tools are both in the later magazine and needed at or after that job in the prefix. | [Core][core] `Engine::dominated`; [standalone PE][standalone-pe] | Check predicates and compatible completion costs for dominance swaps. [PE tests][pe-tests] | The suffix condition certifies this PE rule. PI-H's heuristic uses a different predicate. |

### PI-B&B-H, preprocessing and routing

| Published requirement | Original paper section | Actual implementation | Repository file/function | Independent verification | Residual difference and its effect |
|---|---|---|---|---|---|
| PI-H job choice and first insertion | §6.1 | Reuse maximin. Prioritize the earliest position minimizing the smaller union size with the neighboring KTNS magazines. The remaining positions stay in increasing order. | [Core][core] `Model::job`, `Engine::dfs` in `paper_pi_h` mode | Source comparison and a safely exhausted PI-H fixture. [Stage tests][stage-tests] | Remaining sibling order is local. The endpoint sentinel uses the required-tool universe, which can change the priority with unused tool IDs. |
| Completion pruning | §6.2 | If every remaining job fits an existing KTNS magazine, insert each beside a job with a covering magazine and score the full witness by IGA. The partial objective lower-bounds all completions, so this closes the node. | [Core][core] `Engine::dfs` | Coverage and objective invariants are exercised by the fixed-order and safe PI-H fixtures. [Paper tests][paper-tests] · [Stage tests][stage-tests] | Choosing the first covering magazine fixes a witness convention. |
| Almost-exact fathoming and LB gate | §§6.3, 7, Alg. 2 lines 5–7 | Count prunes triggered by a descending pair whose later magazine covers the earlier job. Retain feasible incumbent improvements but withhold the entire PI-H stage's LB if any such prune occurred. | [Core][core] `Engine::dfs`; [router adapter][router-search] and [benchmark adapter][bench-search] `search`, `Preprocessing::accept` | Original §6.3 counterexample and separate proof-promotion rejection. [Stage tests][stage-tests] · [Router tests][router-tests] | The heuristic can miss an optimal completion. The withheld LB cannot certify a result. |
| Start at L3(empty) with unbounded UB | §7, Alg. 2 line 1 | Compute the empty-root L3, initialize an empty incumbent and represent infinity internally by the integer maximum. A usable finite UB requires a verified witness. | [Router][router] and [benchmark worker][benchmark] `preprocess`; [router adapter][router-search] `Incumbent` | Replay fixtures use an independently calculated root bound, and an expired stage test checks witness/certificate absence. [Router tests][router-tests] · [Stage tests][stage-tests] | A watchdog can interrupt before a routable snapshot exists. |
| Short PE and short PI-H | §§7–8, Alg. 2 lines 2–7 | Run PE under the preliminary cap, then PI-H under the same cap if still unresolved and execution can continue. The input-order first PE candidate is timed inside its stage. | [Router][router] and [benchmark worker][benchmark] `preprocess`; [benchmark adapter][bench-search] `search` | Timed candidate, safe PI-H and early PE proof fixtures. [Stage tests][stage-tests] · [Router tests][router-tests] | The 1 ms configuration is shared. Hardware and cooperative polling can change the work completed in that interval. |
| Enriched HGS trigger and injection | §7, Alg. 2 lines 8–11 | Attempt HGS after a PI-H timeout if unresolved, with remaining budget, no prior error and a verified incumbent. Inject the incumbent retained after PI-H, including any improvement it produced. | [Router][router] and [benchmark worker][benchmark] `preprocess`, `enrich`; [HGS][hgs] `Solver::run` | Seed-injection, feasibility and population checks plus reported native diagnostics. [HGS tests][hgs-tests] · [Implementation report][implementation] | Missing seed or exhausted budget can prevent HGS. Local heuristic choices affect incumbent quality and routing. |
| Certified LB promotion and stopping | §7, Alg. 2 lines 3–11 | Keep the strongest accepted bound. Safe tree exhaustion can certify the witnessed objective. Incomplete safe search may retain its root LB. Proof requires an independently certified LB matching a verified UB. HGS contributes solely a feasible UB. | [Router adapter][router-search] and [benchmark adapter][bench-search] `Preprocessing::accept`, `proven` | Safe proof propagation, unsafe LB rejection and an HGS-style improvement without a proof. [Stage tests][stage-tests] | A better HGS witness may close an existing certified gap. The HGS score supplies no lower bound. |
| Threshold rule and published value | §§7–8, Alg. 2 lines 12–15 | Route to PE when `UB - (m - c) <= Delta`, otherwise PI. The published configuration uses 4. This routing statistic uses declared `m`, while proving uses a certified bound. | [Router CLI][cli] `threshold`, `PAPER_DELTA`; [benchmark adapter][bench-search] `threshold_route`; [evaluation][evaluate] | Tests cover equality, either side and the calibrated configuration. [Router tests][router-tests] · [Stage tests][stage-tests] | With unused declared tools the statistic can differ from the certified gap. This affects route, not the proof condition. |
| Final exact PI or PE | §7, Alg. 2 lines 13–17 | Run the selected exact solver from the verified snapshot in fresh search state. The learned hook changes final PI's legal job choice. A capped run can have a feasible witness without proof. | [Benchmark worker][benchmark], [benchmark adapter][bench-search] `search`, [router CLI][cli] `run_exact_from_snapshot` | Forced native routes match an exhaustive oracle on small fixtures. Selected direct runs check the instrumented reconstruction. [Router tests][router-tests] · [Direct parity record][parity] | Search order, inference cost and time limits affect elapsed time and proof coverage. |

## Independent correctness evidence

| Evidence | What the tests establish | Scope |
|---|---|---|
| [PI/PE paper tests][paper-tests] | Thirty seeded generated instances compare fixed-order IGA/KTNS with independent magazine-state dynamic programming and both exact solvers with the exhaustive permutation optimum. A separate fixture checks all partial sequences, independently computes L1/L2 and the L3 spanning-tree bound, and checks L4 against compatible prefix completions. A naive independent branching recurrence checks the returned node value and candidate vector given the solver's reported bounds. The separate Python KTNS calculation is also used to check route witnesses in the router suite. | Small-instance objective, bound and enumeration checks. |
| [Router tests][router-tests] | Force PI and PE from each of three snapshots in both execution orders. Both prove the exhaustive permutation/magazine-state optimum. The worker receives the original witness and UB, the timeout case retains them, and each route returns the same witness and node count when the run order is reversed. The suite checks snapshot validation, rejects a forged witness objective and an invalid non-exact proof claim, and prevents routing a genuine preprocessing proof. | Replay, independent objective and certificate-boundary checks for the tested fixtures. |
| [Native C-B&B stage tests][stage-tests] | Check timely short-PE incumbent creation, safe PI-H proof propagation, the original §6.3 non-exact counterexample, suppression of an unsafe stage's LB, HGS-style upper-bound improvement without a proof, and the threshold boundary. | Small native and targeted certificate-state fixtures. |
| [Native HGS tests][hgs-tests] | 72 generated instances × 12 sequences yield 864 IGA/KTNS scalar comparisons. Checks cover required tools and trace capacity, counted transitions in the full KTNS schedule, hand-calculated bounded 0-blocks, OX, all three neighborhood moves, clone handling, survivor count and elite preservation. Fixed-seed runs compare witnesses, scores and work counters. | Independent scalar and invariant checks. The author's enriched-HGS rankings and traces are unverified. |
| [Clean-clone checks][clean] and [retained benchmark evidence][stop-report] | The clean clone recorded six native suites passing. The study retained 35 selected direct native comparisons, all reporting the same snapshot as the reconstruction. The archived measurements trace runtime and proof results to their measured arms. | Selected project parity checks and archive reconstruction. [Direct parity record][parity] · [Reproducibility guide][reproduction] |

## Matched-comparison fairness

| Configuration | Final PI policy |
|---|---|
| C0 | Published maximin |
| C1 / C2 | Historical standalone MLP / XGBoost |
| C3 / C4 | Deployment-aware MLP / XGBoost |

| Control | Application in the benchmark | Remaining difference |
|---|---|---|
| Data | Each pair uses identical normalized originals from the same frozen cohorts. The roster binds original IDs to content hashes. The recorded split audit excludes protected test identities from training and validation and excludes a superseded overlapping pilot. | The identity checks cover the documented canonical fingerprint and do not establish invariance to every isomorphic relabeling. [Rosters][rosters] · [Data provenance][data] · [Reconstruction code][rebuild] |
| Preprocessing and exact search | Reuse one verified snapshot per original, with shared incumbent, UB and certified LB. All configurations share implemented preprocessing, the published PE arm, the exact PI engine and its certified bounds. Final arms start in fresh search state. | The headline threshold change can select a different exact solver. At a common threshold the route on each snapshot is fixed. [Snapshot schema][snapshot] · [Benchmark evaluation][evaluate] |
| Information | C0 uses deterministic maximin. The MLP computes 31 standardized features per candidate from the instance and current search state, including published policy scores. Offline continuation labels supervise training. Evaluation uses frozen weights and no test labels or future continuation outcomes. | The MLP consumes richer current-state features and incurs inference costs. The two policies have distinct inputs by design. [Model manifest][models] · [Native model code][students] · [Manuscript][paper] |
| Tuning | Hold C0 at the published threshold of 4 for the headline comparison. Select C3 at 1 on 102 validation originals. Also tune C0 on that same roster with the same frozen rule, maximizing proofs, then minimizing aggregate charge, then breaking ties by stored threshold order. This selects C0 at 1. | C0@4 versus C3@1 measures both changes. C0@1 versus C3@1 measures the final-PI policy replacement under the same routing rule, including inference overhead. Historical models also differ in training recipe and data. [Frozen test gate][gate] · [Frozen thresholds][thresholds] |
| Resources and accounting | Timed arms use isolated single-arm execution on the same Windows workstation and compiled benchmark configuration. Each arm has an 8 GiB process ceiling and a 10,000,000-entry memo limit. Preliminary stages each have 1 ms and preprocessing has a 60 s watchdog. Final caps are 60 s through 15 jobs, 180 s through 20, 300 s through 25 and 600 s above 25. Charged time includes load, preprocessing, routing and the chosen final arm. Censored costs are floored at the applicable cap under shared rules. | Inference and different search work contribute to measured runtime. Timing corrections preserve the original and replacement records. [Campaign protocol][campaign] · [Timing audit][timing] · [Benchmark evaluation][evaluate] |

## Residual implementation differences

| Difference | What the paper specifies | What the project does | Why | Possible impact | Exactness |
|---|---|---|---|---|---|
| Root-pair ties and orientation | Maximize symmetric difference and keep one reversal orientation. | Pick the first maximizing increasing-ID pair. | Make choice and orientation repeatable. | Tree and capped performance can change. | Each reversal class retains a representative. |
| Job-selection ties | Maximize the minimum tool-union score. | Choose the smallest maximizing remaining job ID. | Stable deterministic enumeration. | Branch order and node counts can change. | All insertion positions remain covered. |
| First PE-short candidate | Use input order without an incumbent. Algorithm 2 starts with an unbounded UB. | Evaluate input order before DFS and accept it as a first candidate only within PE's time budget. | Produce a feasible witness without untimed initialization. | Early stopping, the incumbent and the route can change. | The first candidate is a feasible UB. |
| PI-H siblings | Specify DFS and the first prioritized insertion. | Try the other insertion positions in increasing order. | Specify the remaining traversal deterministically. | May produce a different witness within one millisecond. | The certificate gate separately handles heuristic prunes. |
| Enriched HGS | Use IGA and inject the PI-H incumbent. Standalone HGS describes OX, local search and diversity management. | Implement seeded circular OX, randomized first-improvement 2-opt, relocate and swap, and biased-fitness survival with clone and elite handling. | Supply an incumbent-generation stage within the independent exact framework. | Ranking and operator conventions can change incumbent quality and routing. | HGS contributes only a verified feasible UB. |
| Population parameters | HGS §4.2 calibrates 20 initial members, 40 offspring, ten elites and three closest neighbors. | Adopt those four values from the standalone HGS settings. | Keep documented common defaults in preprocessing. | Equal parameters alone do not establish the same trajectory. | The certified lower bound is independent. |
| Fixed seed | Public HGS accepts a seed. C-B&B does not report one for the corresponding comparison. | Fix HGS seed 42. | Make the tested heuristic behavior reproducible with the same completed work and toolchain. | RNG and interruption can produce different trajectories. | The feasibility check applies to any seed. |
| Stopping rule | Standalone HGS allows a limit on consecutive non-improving offspring. C-B&B does not specify a 20n calibration. | Default to 20n offspring without lexicographic improvement, under the outer deadline. | Bound heuristic work explicitly. | Changes effort, incumbent quality and possibly proof coverage. | Supplies no certified LB. |
| 0-block tie-break | HGS §3.1 scores bounded zero runs in the KTNS-loaded matrix. C-B&B replaces evaluation with IGA and leaves the secondary trace convention unspecified. | Use the raw IGA trace and apply the sum of square roots of bounded zero-run lengths. Its columns contain required tools and inserted pipes, with unused slots unfilled. | Reuse the IGA trace without completing the tool-loading schedule for each candidate. | Equal-switch candidates may rank differently, changing HGS transitions, the incumbent, and routing. | The secondary score is heuristic. HGS can close a gap only against an existing certified LB. Final proofs come from certified bounds and exact search. |
| Hardware and budgets | C-B&B §8 uses Apple M3, 16 GB RAM, macOS 26 and a 1,200-second per-instance cap. | Use the Windows benchmark protocol and size-specific caps. Retain the published one-millisecond preliminary-stage settings. | Match conditions across the project's comparison. | Absolute runtimes and the amount of work completed within limits can differ. | Resource limits censor proofs and cannot supply one. |
| Author executable and node-level parity | The paper describes the algorithms and benchmark results. | Verify the specification against independent small-instance oracles, native tests and selected traces from the project's own instrumented worker. | The reviewed resources provide the algorithm specification, standalone HGS and benchmark data. | Author-executable behavior, search traces and speed parity remain unverified. | The correctness evidence applies to the implemented search and certificate rules on the documented tests. |

The HGS details come from the [original HGS methodology and calibration][hgs-paper], the [C-B&B specification][spec], the [enriched HGS implementation][hgs] and the [router configuration][cli]. The router's published-fidelity flag checks the configured variant and parameters. Author parity is a separate field. [Snapshot schema][snapshot]

## Effect on the research conclusion

The exact final searches retain their branching partitions and certified pruning. A learned PI choice can change traversal, and PI-H and HGS can change the incumbent and search trajectory. A heuristic incumbent with a matching certified lower bound can close the proof gap. [Certificate contract][certificate]

On E11, C0@4 versus C3@1 reduces aggregate charged time by 23.98% with 99 → 100 proofs. This measures the combined routing and branching change. C0@1 versus C3@1 holds routing fixed and measures the replacement of final PI, including inference costs. Its E11 estimate is 13.83% with 100 → 100 proofs and a paired 95% interval of −12.11% to 39.27%. Across all 170 originals the equal-threshold estimate is 0.76% with a paired interval of −1.02% to 2.94% and one proof gained and one lost. The evidence supports within-implementation comparisons under the tested conditions. It does not establish a uniform speedup across cohorts or reproduce the author executable's absolute runtimes. [Archived comparison table][comparisons] · [Manuscript][paper]

## Criterion 3 evidence verdict

| Five-point requirement | Evidence in this project |
|---|---|
| Strongest relevant feasible comparator | C-B&B directly supports the intervention. The reviewed paper-linked resources provide the specification, standalone HGS and instances. [C-B&B paper][spec] · [Public HGS release][hgs-repo] |
| Matched data | Frozen original-level cohorts and canonical content fingerprints. [Rosters][rosters] · [Reconstruction and input checks][rebuild] |
| Controlled tuning | Published threshold reference, matched validation for the tuned reference, and equal-threshold contrasts. [Frozen gate][gate] · [Comparisons][comparisons] |
| Controlled information | Deterministic maximin and frozen current-state learned inference. No test-time continuation oracle or held-out labels. [Model manifest][models] · [Native inference][students] |
| Controlled resources | Matched machine, build, execution, budgets and charged-time rules within the study. [Campaign protocol][campaign] |
| Residual differences explained | Initialization, HGS conventions, platform and budget differences are traced above to their effects on search and certificates. |
| Comparator correctness | Independent objective and bound calculations, exact-route oracle checks and native proof gates. [Paper tests][paper-tests] · [Router tests][router-tests] · [Stage tests][stage-tests] · [HGS tests][hgs-tests] |

**Verdict.** The published-specification C-B&B comparator was independently implemented and validated on the documented correctness tests. Author-executable equivalence remains unverified. The study supports controlled within-implementation comparisons under the disclosed conditions.

[spec]: https://arxiv.org/html/2609.03219v1
[hgs-paper]: https://arxiv.org/html/1910.10021
[hgs-repo]: https://github.com/jordanamecler/HGS-SSP
[core]: ../PI-B%26B/src/paper_ssp/core.hpp
[paper-tests]: ../PI-B%26B/tests/test_paper_ssp.py
[students]: ../PI-B%26B/src/paper_ssp/students.hpp
[standalone-pe]: ../PE-B%26B/src/pe_bb.cpp
[pe-tests]: ../PE-B%26B/tests/test_pe_bb.cpp
[router]: native/main.cpp
[router-search]: native/cbb.hpp
[hgs]: native/enriched_hgs.hpp
[stage-tests]: native/test_cbb.cpp
[hgs-tests]: native/test_hgs.cpp
[router-tests]: tests/test_router.py
[cli]: run_cbb.py
[implementation]: IMPLEMENTATION_REPORT.md
[snapshot]: POST_PREPROCESS_SCHEMA.md
[algorithms]: ../docs/ALGORITHMS.md
[protocol]: ../docs/EXPERIMENTAL_PROTOCOL.md
[reproduction]: ../docs/REPRODUCIBILITY.md
[clean]: ../docs/CLEAN_CLONE_VERIFICATION.md
[certificate]: ../docs/solver_remediation/SOLVER_CERTIFICATE_CONTRACT.md
[data]: ../docs/DATA_PROVENANCE.md
[paper]: ../paper/main.tex
[comparisons]: ../paper/tables/archived-comparisons.csv
[rebuild]: ../scripts/verification/rebuild_tables.py
[models]: ../models/MODEL_MANIFEST.md
[benchmark]: ../results/deployment_aware_pi_v1/native/instrumented/main.cpp
[bench-search]: ../results/deployment_aware_pi_v1/native/instrumented/cbb.hpp
[direct]: ../results/deployment_aware_pi_v1/native/end_to_end.cpp
[evaluate]: ../results/deployment_aware_pi_v1/evaluate.py
[campaign]: ../results/deployment_aware_pi_v1/EXPERIMENT_PROTOCOL.md
[stop-report]: ../results/deployment_aware_pi_v1/REPORT_AT_CONTINUATION_STOP.md
[parity]: ../results/deployment_aware_pi_v1/evaluation/native_parity/complete.json
[rosters]: ../results/deployment_aware_pi_v1/manifests/rosters-v1.json
[gate]: ../results/deployment_aware_pi_v1/evaluation/validation/frozen-test-gate.json
[thresholds]: ../results/deployment_aware_pi_v1/evaluation/validation/thresholds.json
[timing]: ../results/deployment_aware_pi_v1/verification/continuation-timing/INVESTIGATION.md
