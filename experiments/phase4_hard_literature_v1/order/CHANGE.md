# Change of run order, 1 January 2027

The owner asked for the unfinished instances to run from the fewest jobs to the most, without repeating finished work.

- New order: 20 jobs (40 instances), 25 jobs (10), then the unfinished 30-job instances. Ties keep the original order.
- Only the order of the instances changes. The roster, models, limits, solver, and the order of C1 to C6 inside an instance stay the same. The frozen files were not edited.
- The protocol fixed another order (30 jobs first) and says to finish an instance before starting the next. This is a deviation from both rules. The instance that was half finished at the change keeps its results and is completed first in the 30-job group.
- The change was made after the first 23 instances. None of their runs had proved an optimum.
- Until the 30-job group is finished, the primary comparison (80 instances) is partial.

The `ORDER` event in `campaign/events.jsonl` lists the waiting instances at each start.

    python -B -m experiments.phase4_hard_literature_v1.order.by_size resume
    python -B -m experiments.phase4_hard_literature_v1.order.by_size status

Stop, verify and report use the original `run` commands. `run resume` would go back to the original order.
