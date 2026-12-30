**Main findings**

- **No loss is a proven improvement over M0.** M2, M3 and M4 were faster than M0 at seeds 42 and 43 and slower at seed 44, with both routings.
- With `always_pi`, the mean time was 51.4 s for M2, 50.3 s for M3, 51.5 s for M4 and 61.6 s for M0. M3 had the best mean. These gaps come mostly from a few hard instances.
- **M1 (absolute regret alone) was slower than M0 at all three seeds**, with both routings.
- The seed matters more than the loss. M0 alone ranged from 45.5 to 80.0 s with `always_pi`. M2, M3 and M4 together ranged from 47.6 to 56.0 s, so they were steadier over these three seeds.
- One instance, `Crama__Tabela1__s2n006`, takes 52% of the classical `always_pi` time. Without the 3 largest instances, the mean gains of M2, M3 and M4 shrink to between -1.8% and 2.1%.
- All 14,076 runs ended with a proof, so the losses differ in time only, not in instances solved.
- Every new model beat classical PI in total time at every seed and with both routings.
- Lower offline regret did not reliably mean less solver time.

<!-- details -->

### Overall

- **Evidence for changing the loss:** M2, M3 and M4 have lower mean times than M0 with both routings. M3 stays ahead of M0 at every seed once the 3 largest instances are removed (0.5% to 4.5% with `always_pi`, 0.5% to 2.7% with threshold 4).
- **Evidence against:** the direction changes with the seed, and the gains without the 3 largest instances are small. On the 34 instances solved in preprocessing, where the models do no work, totals still differ by about 4% between configurations. Gains of that size cannot be told apart from noise.
- **Coefficients:** M3 and M4 were tuned at seed 42 on the same 102 instances, which favours them at that seed. The M3 choice was close (52.67 s for k2, 52.90 s for k1). The M4 choice changes from k3 to k2 without the 3 largest instances.
- **Offline against timing:** they disagree often. M1 had lower absolute regret than M0 at all three seeds and was slower every time with `always_pi`. M4 had the best share of optimal choices and the lowest relative regret on average, but was not faster at every seed.
- **Old models:** they are not a fair control, because they were trained on the 24 removed originals too. `hist44` was slower than classical PI with `always_pi` (120.5 s against 89.5 s), which also shows how much one seed can change the result.
- **Answer to the question:** changing only the loss can change the solver time a lot, but this experiment does not show a dependable gain. M3 and M2 are the most reasonable candidates for a further test. M1 is not.
