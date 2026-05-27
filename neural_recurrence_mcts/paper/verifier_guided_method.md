# Verifier-Guided Candidate Generation and Repair

## Motivation

The Transformer-only recurrence inference approach in `2201.04600` treats sequence understanding mainly as a direct generation problem:

```text
prefix sequence -> recurrence expression
```

This is fast, but brittle on real OEIS data because a generated expression may be almost correct yet fail extrapolation, and because many common OEIS families are better handled by exact mathematical routines.

Our improved framework uses:

```text
candidate generation -> symbolic verification -> evolutionary repair
```

## Candidate Generators

The current implementation includes deterministic generators that play the role of high-precision symbolic proposers:

1. Finite-difference polynomial generator
   - detects integer-valued polynomials through finite differences
   - covers squares, cubes, polygonal numbers, binomial-like low-degree sequences

2. Linear recurrence generator
   - solves constant-coefficient linear recurrences
   - covers Fibonacci, Lucas, Pell, Jacobsthal, powers, and related families

3. Periodic generator
   - detects simple periodic and repeated patterns

These candidates are evaluated by the same recurrence verifier used for MCTS.

## Verifier and Fallback

Each candidate is rolled forward from the prefix and must exactly reproduce the known prefix. If a deterministic candidate passes verification, it is used for extrapolation. If no verified candidate is found, the system falls back to Neural-Evo-MCTS.

## Relation to Transformer Guidance

The implementation now supports a Transformer proposal model following the idea of `2201.04600`. The search architecture remains the same:

```text
Transformer or deterministic proposer -> verifier -> repair/search fallback
```

This makes the method an extension of Transformer-only recurrence discovery rather than a separate direct-prediction model.

The Transformer proposer generates prefix-formula tokens. It never directly emits the target numeric values. A generated candidate must be parsed into an executable expression and verified on the observed prefix before being used for extrapolation.
