# Experimental protocol

C0 uses published PI. C1/C2 use expanded historical standalone MLP/XGBoost. C3/C4 use their deployment-aware counterparts. All retain the same published PE arm and matched preprocessing. The baseline uses published threshold 4 for the headline. The stronger reference selects its own threshold on the same 102-original validation roster. The frozen rule maximizes proofs, minimizes aggregate charges, and breaks exact ties by stored threshold order.

The four test cohorts contain 100, 14, 16 and 40 distinct originals. Aggregate charged time includes load, matched preprocessing, routing and final search. Unproved arms are floored at their applicable cap. Double timeouts cannot identify a preferred solver. The first-run and corrected measurements remain available. [Detailed protocol](../results/deployment_aware_pi_v1/EXPERIMENT_PROTOCOL.md) · [Timing corrections](../results/deployment_aware_pi_v1/verification/continuation-timing/INVESTIGATION.md)

Historical standalone and integrated results have separate training scopes, limits and, in some cases, platforms. Their saved tables retain provenance. [Historical runs](../experiments/README.md)
