# Algorithm Pseudocode

## Neural-Guided Evolutionary MCTS

```text
Input:
  prefix sequence x[0:p]
  recurrence degree d
  search budget B
  trained policy network pi_theta

Initialize:
  root expression e0 from recurrence seed templates
  archive A = {e0}
  root node v0 = Node(e0)

for t = 1 ... B:
  v = Select(v0)
      repeatedly choose child c maximizing:
        max_reward(c) + C * sqrt(log(visits(parent)) / visits(c))

  r ~ Uniform(0, 1)
  if r < p_crossover and archive is non-empty:
      e' = crossover(v.expr, sample_top_archive(A))
  else if r < p_crossover + p_seed:
      e' = sample_seed_template()
  else if r < p_crossover + p_seed + p_random:
      e' = random_expr(operator_weights=pi_theta(prefix))
  else:
      e' = mutate(v.expr, operator_weights=pi_theta(prefix))

  reward = EvaluatePrefixReward(e', prefix, d)
  add child Node(e') under v
  backpropagate reward through ancestors
  update archive with e'

return expression in archive with largest reward
```

## Prefix Reward

```text
EvaluatePrefixReward(e, prefix, d):
  roll forward e from prefix[0:d]
  if invalid arithmetic or overflow:
      return very negative reward
  exact = exact-match accuracy on prefix[d:]
  mae_score = 1 / (1 + scaled_mae)
  return 0.65 * exact + 0.35 * mae_score - lambda * expression_size(e)
```
