# Curated Historical Baseline Results: 20261115

This directory contains publication-safe aggregate artifacts for baseline run
`20261115T113239215880Z`. It does not contain extracted manual text, evidence
passage text, or source-page text.

This is the earlier, single-manual Computer Networks baseline, not the current
controlled four-manual experiment. Current controlled-run configuration and
execution instructions are in the [root README](../../README.md); its full
Git-ignored outputs are under `experiments/results/controlled_four_manual/`.

## Dataset

- Source: one local Computer Networks laboratory manual
- Questions: 20
- Evidence passages: 26
- Annotation status: draft
- Embedding model:
  `sentence-transformers/all-MiniLM-L6-v2`
- Retrieval: cosine similarity
- Top-K values: 1, 3, 5, 10

## Chunking and retrieval configuration

| Strategy | Baseline settings |
|---|---|
| Fixed-size | 1,000-character chunks, 150-character overlap |
| Recursive | 1,000-character maximum, no overlap |
| Semantic | Similarity threshold 0.5, 1,000-character maximum, batch size 32, CPU |
| Structure-based | No configured maximum in this historical run |
| Logical-unit-based | 1,500-character maximum |

Retrieval used original physical chunk embeddings, cosine similarity, a
0.10 chunk-relevance threshold, and a 0.50 evidence-hit threshold. The model
revision was not pinned for this historical run. These settings differ from the
later controlled four-manual run, which caps structure-based chunks at 1,500
characters and pins a model revision.

## Preliminary findings

All strategies achieved 100 percent union evidence coverage in exact
source-to-chunk mapping. This is distinct from retrieval-time evidence coverage:
it measures whether matching chunks exist, not whether retrieval ranks them.

The original local retrieval artifacts report the following values at K=5:

| Strategy | Chunks | Single-chunk containment | Coverage@5 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|---:|
| Fixed-size | 93 | 88.46% | 98.25% | 100.00% | 87.50% |
| Recursive | 98 | 92.31% | 95.00% | 95.00% | 83.75% |
| Semantic | 1599 | 11.54% | 44.56% | 40.00% | 66.42% |
| Structure-based | 51 | 100.00% | 85.00% | 85.00% | 81.25% |
| Logical-unit-based | 70 | 100.00% | 87.34% | 85.00% | 83.50% |

These are preliminary observations from one draft evaluation dataset. They do
not establish general superiority or statistical significance.
No inferential significance analysis was run for this one-manual baseline.

## Metric definitions

- **Single-chunk evidence containment:** At least one mapped chunk fully contains
  the evidence passage.
- **Union evidence coverage:** Character coverage obtained by merging intervals
  across all chunks mapped to an evidence passage.
- **Evidence Coverage@K:** Mean proportion of annotated evidence characters
  covered by the top-K retrieved chunks.
- **Evidence Hit@K:** Mean proportion of questions for which at least one
  retrieved chunk meets the evidence-hit threshold.
- **MRR@K:** Reciprocal rank of the first chunk meeting the relevance threshold,
  averaged over questions.
- **nDCG@K:** Ranking quality computed with continuous graded evidence
  coverage.
- **GNCDCG@K (coverage-aware greedy-normalized DCG):** Marginal source-evidence
  gain under DCG, normalized by a greedy reference ranking. It is a heuristic
  ranking baseline and may exceed 1.

## Files

- `chunk_statistics.json`: source and chunk statistics for all strategies
- `evidence_mapping_summary.json`: aggregate exact-mapping audit
- `evidence_coverage_summary.json`: source-to-chunk coverage metrics
- `retrieval_metrics.json`: retrieval rankings and standard retrieval metrics
- `coverage_aware_metrics.json`: coverage-aware aggregate ranking audit
- `comparison.csv`: compact baseline comparison

The source artifacts for this baseline are under
`experiments/results/` and are excluded from GitHub. The export utility is
[`scripts/create_publishable_baseline.py`](../../scripts/create_publishable_baseline.py);
it requires those source artifacts and refuses to run if this curated output
directory already exists. The directory is already present in this checkout,
so do not run the utility in place.
