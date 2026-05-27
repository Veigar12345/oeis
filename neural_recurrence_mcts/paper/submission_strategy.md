# Submission Strategy

## Positioning

Do not position the work as a universal symbolic regression solver. The defensible position is narrower:

> A hybrid neural-search method for interpretable recurrence synthesis from integer sequence prefixes.

This makes the paper easier to defend because the method is evaluated on the problem it was designed for.

## Minimum Bar Before Submission

The current code is a research prototype. Before submission, the following should be completed:

1. Run `OEIS-Easy-Top10K Prefix15-to-Target10` with fixed seed 1.
2. Add at least one strong external baseline if dependency installation is possible, preferably PySR, MCTS-4-SR, or a recurrence Transformer baseline.
3. Include all hyperparameters in an appendix.
4. Release code and benchmark splits.

## Suggested Journal Type

Target broad applied AI or computational intelligence journals that accept algorithm-engineering papers with reproducible experiments. The work should not be submitted until the OEIS-Easy-10K experiment shows an advantage over strong baselines, not only weak random or enumerative baselines.

## Claims to Avoid

- Do not claim guaranteed discovery of true formulas.
- Do not claim state-of-the-art over all symbolic regression systems.
- Do not claim SCI acceptance is guaranteed.
- Do not imply that synthetic gains alone prove real OEIS performance.

## Claims That Are Defensible If Experiments Support Them

- The method improves fixed-budget recurrence synthesis on bounded integer DSL tasks.
- Neural operator priors reduce expression complexity or time-to-solution.
- Evolutionary jumps improve exploration in deeper recurrence search spaces.
- Extreme-bandit selection is better aligned with best-expression discovery than mean-reward UCT in this setting.
