# Research Methodology

## Research objective

This is an offline comparison of five chunking strategies for laboratory
manuals. The research question asks whether treating an entire experiment as a
logical unit, when it fits the size limit, affects retrieval relative to
fixed-size, recursive, semantic, and structure-based chunking. It does not
propose a hierarchical RAG or parent-aware retrieval system.

## Data

The baseline uses one Computer Networks laboratory manual. It contains 87
pages and 78,531 cleaned source characters. The draft evaluation dataset has 20
questions and 26 evidence passages.

## Compared strategies

The same source document and exact source-character evidence annotations are
used for fixed-size, recursive, semantic, structure-based, and logical-unit
chunking. Each generated chunk retains source offsets and, where available,
page provenance.

## Evaluation stages

1. Extract PDF pages while retaining page boundaries.
2. Apply conservative text preprocessing.
3. Generate chunks with each strategy.
4. Map annotated evidence passages to exact source offsets.
5. Determine source-to-chunk intersection coverage.
6. Embed chunks with `sentence-transformers/all-MiniLM-L6-v2`.
7. Embed each query with the same model.
8. Rank chunks with cosine similarity.
9. Calculate retrieval metrics at K = 1, 3, 5, and 10.
10. Audit rankings using marginal source-evidence coverage.

There is a separate local window pipeline:

1. Split each original chunk into exact 250-token windows with 30-token overlap.
2. Add model special tokens and forward exact token IDs to the embedding model.
3. Retain the original chunk metadata and chunk index in each window record.
4. Audit token coverage, overlap, model-input limits, and embedding dimensions.

The window pipeline is not yet connected to `run_retrieval_evaluation.py`; the
verified retrieval run embeds and ranks original physical chunks. This is
auxiliary diagnostic infrastructure, not a parent-aware retrieval design.

## Source-to-chunk coverage

Union coverage merges overlapping source intervals and measures how much of an
evidence passage is represented across matching chunks. Single-chunk containment
asks whether one chunk contains the complete passage.

## Retrieval metrics

Evidence coverage at K is the mean proportion of unique evidence characters
covered by retrieved chunks. Evidence Hit@K is the proportion of questions with
at least one retrieved chunk meeting the evidence-hit threshold. MRR@K reports
the first relevant result position. nDCG@K uses continuous graded evidence
coverage.

## Coverage-aware ranking audit

The coverage-aware audit calculates marginal evidence characters gained by each
ranked chunk, discounts gains by rank, and normalizes against a greedy reference
ranking. The reference is heuristic, not a globally optimal ranking.

## Limitations

The sample size is small, annotations are draft, heading detection is heuristic,
and the embedding model can truncate long inputs. Findings describe this baseline
only and do not establish statistical significance or generalisation.
