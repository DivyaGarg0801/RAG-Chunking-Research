# Preliminary Results and Analysis

The authoritative baseline run is `20261115T113239215880Z`. Publication-safe
aggregates are in [results/baseline_20261115/](../results/baseline_20261115/).
The full original outputs remain in the ignored `experiments/results/` directory.

## Source-to-chunk containment

| Strategy | Chunks | Single-chunk containment |
|---|---:|---:|
| Fixed-size | 93 | 88.46% |
| Recursive | 98 | 92.31% |
| Semantic | 1599 | 11.54% |
| Structure-based | 51 | 100.00% |
| Logical-unit-based | 70 | 100.00% |

All 26 evidence passages have 100% union coverage for all five strategies.
Single-chunk containment and union coverage measure different properties:
union coverage can improve when evidence is divided across multiple chunks.

## Initial retrieval at K=5

| Strategy | Coverage@5 | Hit@5 | MRR@5 |
|---|---:|---:|---:|
| Fixed-size | 98.25% | 100.00% | 87.50% |
| Recursive | 95.00% | 95.00% | 83.75% |
| Semantic | 44.56% | 40.00% | 66.42% |
| Structure-based | 85.00% | 85.00% | 81.25% |
| Logical-unit-based | 87.34% | 85.00% | 83.50% |

These observations suggest that fixed-size retrieval performed strongly in this
particular draft baseline, and that the logical-unit baseline did not improve
all retrieval metrics above fixed-size or structure-based methods. This is not
proof of general superiority for any strategy.

## Interpretation cautions

- The result set contains only one source manual.
- The draft relevance annotations are not a large benchmark.
- Semantic chunking produces many short chunks, so Hit@K and MRR@K reflect
  retrieval ranking as well as chunk granularity.
- Structure and logical-unit chunking have meaningful context but may contain
  more text than a focused evidence window.
- No statistical-significance claim is made.
