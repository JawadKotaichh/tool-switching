# Mathematical formulation

For jobs J and tool set T, each job j requires tools T_j. A job permutation σ and magazine sets M_i are feasible when each M_i contains T_{σ_i} and has size c. A feasible sequence minimizes the sum of the numbers of additions to M_i from M_{i−1} for i from 2 to n. The initial M_1 is free. KTNS evaluates fixed-order tool replacement, leaving the NP-hard sequencing decision for exact search.

With unused tool IDs, the valid used-tool bound is max(0, |⋃ T_j| − c). The published routing quantity uses declared m in UB − (m − c). Branch-and-bound maintains feasible witnesses and valid lower bounds, and prunes subproblems that cannot improve the incumbent. [Paper formulation](../paper/main.pdf) · [Certificate contract](solver_remediation/SOLVER_CERTIFICATE_CONTRACT.md)
