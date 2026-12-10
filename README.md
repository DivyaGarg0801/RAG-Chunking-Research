# Experiment-Level Logical-Unit Chunking for RAG in College Laboratory Manuals

This project studies document chunking for retrieval-augmented generation
(RAG) over college laboratory manuals. Its central research question is:

> Does preserving a domain-specific logical unit—an entire experiment in a
> CSE laboratory manual—improve retrieval compared with general-purpose
> chunking strategies?

This is an offline chunking-strategy design and evaluation project. It is not a
hierarchical RAG or parent-aware retrieval system.

## Research Motivation

A laboratory experiment can contain connected sections such as Aim, Theory,
Algorithm, Procedure, Program, Output, and Result. General-purpose chunking may
split these sections among multiple chunks. The logical-unit strategy attempts
to keep an experiment together when it fits the configured maximum, and to split
oversized experiments at useful text boundaries without losing source text.

## Compared Chunking Strategies

The baseline compares five strategies on the same manual and annotated evidence:

1. **Fixed-size:** character-based chunks with configurable size and overlap.
   The baseline uses 1,000 characters and 150 characters of overlap.
2. **Recursive:** recursively splits on paragraph, line, sentence, word, then
   character boundaries. The baseline uses 1,000 characters and no overlap.
3. **Semantic:** uses sentence/line segmentation and local embedding similarity
   to determine boundaries. The baseline uses
   `sentence-transformers/all-MiniLM-L6-v2`, threshold 0.5, and a 1,000-character
   maximum.
4. **Structure-based:** detects headings and creates section-oriented chunks.
   The authoritative baseline had no configured maximum for this strategy.
5. **Logical-unit-based:** detects experiment appearances and groups the text
   through the next experiment boundary. It uses a 1,500-character maximum and
   no overlap.

## Logical-Unit Algorithm

`src/chunking/logical.py` implements the logical-unit strategy.

1. It scans extracted text line by line for recognized experiment headings.
2. Each heading appearance starts a distinct unit; repeated experiment numbers
   are not merged.
3. Sections such as Aim and Procedure remain part of the current experiment;
   they are not independent units.
4. Content between experiment headings remains with the preceding unit.
5. Text before the first recognized experiment is a preamble. If no experiment
   heading is recognized, the text is retained as unclassified content.
6. If a unit exceeds the maximum, it is split using the latest fitting
   subsection, paragraph, sentence, line, or word boundary, with exact character
   splitting as a final fallback.
7. Split pieces retain the same logical-unit ID and metadata. Exact source text
   reconstruction is validated.

The detector is heuristic. An outer heading followed by titled experiment
headings may be represented as an `experiment_context` unit plus separate
experiment units. This is chunk classification and metadata; retrieval does not
perform parent expansion or context reconstruction.

The detailed algorithm and limitations are in
[docs/logical_unit_chunking.md](docs/logical_unit_chunking.md).

## Verified Preliminary Baseline

The curated baseline is run `20261115T113239215880Z`. It uses one local
Computer Networks laboratory manual, 20 questions, and 26 evidence passages.
Annotations are marked draft. Retrieval uses
`sentence-transformers/all-MiniLM-L6-v2`, cosine similarity, the original
physical chunks, and K values 1, 3, 5, and 10.

### Source-to-chunk mapping

| Strategy | Chunks | Single-chunk evidence containment |
|---|---:|---:|
| Fixed-size | 93 | 88.46% |
| Recursive | 98 | 92.31% |
| Semantic | 1599 | 11.54% |
| Structure-based | 51 | 100.00% |
| Logical-unit-based | 70 | 100.00% |

All five strategies achieved 100% union coverage of the annotated evidence in
the source-to-chunk mapping analysis.

### Original-chunk retrieval at K=5

| Strategy | Evidence Coverage@5 | Evidence Hit@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Fixed-size | 98.25% | 100.00% | 87.50% | 86.20% |
| Recursive | 95.00% | 95.00% | 83.75% | 85.18% |
| Semantic | 44.56% | 40.00% | 66.42% | 40.62% |
| Structure-based | 85.00% | 85.00% | 81.25% | 81.67% |
| Logical-unit-based | 87.34% | 85.00% | 83.50% | 82.38% |

These are preliminary results from one source manual and a draft, small dataset.
They do not establish that one strategy is generally superior or statistically
significant. Source-to-chunk union coverage measures whether evidence exists in
the generated chunks; retrieval-time coverage measures whether ranking returns
that evidence.

Publication-safe aggregate results are in
[results/baseline_20261115/](results/baseline_20261115/). The full local run
remains under the Git-ignored `experiments/results/`.

## Evaluation Metrics

- **Chunk statistics:** chunk count and character-length distribution.
- **Single-chunk evidence containment:** whether one chunk contains an entire
  annotated evidence passage.
- **Union evidence coverage:** source-character evidence covered across all
  chunks mapped to a passage.
- **Evidence Coverage@K:** proportion of annotated evidence characters covered
  by the top-K retrieved chunks, averaged over questions.
- **Evidence Hit@K:** proportion of questions whose retrieved chunks cover at
  least 50% of their annotated evidence.
- **MRR@K:** reciprocal rank of the first retrieved chunk whose graded
  relevance is at least 0.10, averaged over questions.
- **nDCG@K:** ranking quality using graded evidence coverage.
- **Coverage-aware ranking audit:** discounted marginal evidence-character gain
  normalized against a greedy reference ranking. The greedy reference is
  heuristic, not a guaranteed optimum.

## Auxiliary Token-Window Experiment

The later-added `experiments/generate_window_embeddings.py` creates 250-token
windows with 30-token overlap from chunks produced by each strategy. It embeds
exact token IDs and retains the original chunk record and chunk index. Its
coverage and embedding-equivalence scripts are experimental diagnostics for
model input limits and smaller text windows.

This auxiliary experiment does not change the logical-unit algorithm. The
authoritative retrieval evaluation uses original physical chunk embeddings, not
these token-window embeddings. Window-level retrieval has not been evaluated.

## Repository Layout

```text
RAG-Chunking-Research/
├── data/
│   ├── raw/                     # Local source PDF; ignored
│   └── processed/               # Local extraction and evaluation data; ignored
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── chunking/                # Five compared chunkers
│   └── evaluation/
├── scripts/                     # Previews, validation, and data preparation
├── experiments/                 # Embedding, mapping, retrieval, and audit scripts
│   └── results/                 # Full local results; ignored
├── tests/
├── docs/
├── results/
│   └── baseline_20261115/       # Curated publication-safe aggregates
├── requirements.txt
└── README.md
```

## Setup and Reproduction

The detailed Windows setup is in [docs/SETUP.md](docs/SETUP.md).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place an authorized local copy of the manual at:

```text
data\raw\computer_networks_lab_manual.pdf
```

The PDF and extracted text are excluded from Git. Do not redistribute them
without permission.

Run the unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Reproduce the logical-unit preview:

```powershell
.\.venv\Scripts\python.exe -m scripts.preview_logical
```

The embedding, evidence mapping, coverage analysis, and original-chunk retrieval
scripts are in `experiments/`. They use the run identifier and generated inputs
described in the saved experiment artifacts. Generated full outputs are written
under the ignored `experiments/results/` directory.

Recreate the publication-safe aggregate results from the existing verified run:

```powershell
.\.venv\Scripts\python.exe scripts\create_publishable_baseline.py
```

## Limitations and Next Steps

- The baseline uses one manual, 20 questions, and 26 draft evidence passages.
- Experiment-heading detection and subsection detection are heuristic.
- Unrecognized or missing experiment headings may leave content in the preamble
  or unclassified unit.
- Oversized units are split and therefore may not be represented by one complete
  physical chunk.
- The logical chunker preserves exact text and page metadata, but current
  retrieval evaluates physical chunks rather than a separate window retrieval
  strategy.
- The window embedding experiment has not been evaluated as a retrieval method.
- No generalization or statistical-significance claims are supported.

Next, review and validate the annotations, extend the evaluation set if
appropriate, and evaluate all five strategies with unchanged queries, evidence,
embedding model, retrieval configuration, and metrics. Keep any token-window
comparison as a separately identified experiment rather than changing the
logical-unit method.
