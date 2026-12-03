# Prompt optimization

Written by `optimize/evaluate.py` (Stage 8). Synthetic eval data only. A tuned prompt is adopted only if it beats the current one on the held-out test split (mean gain of at least 0.05, no run below the current mean) and the live gate passes with it. Timings are informational (R48).

## route

Metric `routing_accuracy` on the test split, 3 runs each.

| Prompt | Runs | Mean | Fixed tokens | Median s per case |
|---|---|---|---|---|
| current | 0.933, 0.933, 0.933 | 0.933 | 756 | 2.7 |
| candidate | 0.933, 0.933, 0.933 | 0.933 | 756 | 2.7 |

**Decision: not adopted.**
mean gain +0.000 is below +0.05.

## parse_answers

Metric `answer_mapping_v2` on the test split, 3 runs each.

| Prompt | Runs | Mean | Fixed tokens | Median s per case |
|---|---|---|---|---|
| current | 0.812, 0.812, 0.812 | 0.812 | 942 | 8.3 |
| candidate | 0.812, 0.812, 0.812 | 0.812 | 942 | 8.6 |

**Decision: not adopted.**
mean gain +0.000 is below +0.05.
