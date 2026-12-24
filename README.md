# Grokking with hidden answers

If a small transformer never sees certain answers during training, can it still
work them out? If not, how many examples of each does it need?

Status: in progress. The main sweep has not been run yet.

## Prediction

Written on December 23, 2026, before running the sweep. A small one-seed pilot
of this question had already been seen.

1. Accuracy on hidden answers at k = 0 (no training examples of them): 85%
2. As k grows, accuracy will: "climb slowly"
