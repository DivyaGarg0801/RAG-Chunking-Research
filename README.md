# Experiment-Level Logical-Unit Chunking for RAG in College Laboratory Manuals

This project studies document chunking for retrieval-augmented generation
(RAG) over college laboratory manuals. Its central research question is:

> Does preserving a domain-specific logical unit—an entire experiment in a
> laboratory manual—improve retrieval compared with general-purpose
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

The current controlled experiment applies these five strategies to the same
four manuals and their annotated evidence:

1. **Fixed-size:** character-based chunks with configurable size and overlap.
   The controlled run uses 1,000 characters and 150 characters of overlap.
2. **Recursive:** recursively splits on paragraph, line, sentence, word, then
   character boundaries. The controlled run uses 1,000 characters and no
   overlap.
3. **Semantic:** uses sentence/line segmentation and local embedding similarity
   to determine boundaries. The controlled run uses
   `sentence-transformers/all-MiniLM-L6-v2`, cosine threshold 0.5, a
   1,000-character maximum, and batch size 32.
4. **Structure-based:** detects headings and creates section-oriented chunks,
   with a 1,500-character maximum in the controlled run.
5. **Proposed logical-unit-based:** detects experiment appearances and groups
   the text through the next experiment boundary. It uses a 1,500-character
   maximum and no overlap. It is a hypothesis to test, not an assumed winner.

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

## Current Controlled Four-Manual Experiment

The controlled run covers four laboratory manuals:

- Computer Networks: 20 questions and 26 evidence passages
- Information Security: 20 questions and 24 evidence passages
- Linear IC Applications (LICA): 20 questions and 20 evidence passages
- VLSI Design: 20 questions and 20 evidence passages

That is 80 questions and 90 annotated evidence passages total. Retrieval uses
cosine similarity over the original physical chunks, with K = 1, 3, 5, and 10.
The model is `sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, run locally on CPU. The chunk
relevance threshold is 0.10 and the evidence-hit threshold is 0.50. The
machine-readable configuration is saved at
`experiments/results/controlled_four_manual/config/standardized_chunking_config.json`.

### Evaluation and statistical analysis

- Retrieval metrics are Evidence Coverage@K, Evidence Hit@K, MRR@K, nDCG@K,
  and GNCDCG@K (coverage-aware greedy-normalized discounted cumulative gain).
  Evidence Coverage@K is the mean proportion of evidence characters covered by
  retrieved chunks; Evidence Hit@K is the proportion of questions with at least
  50% of their evidence covered; MRR uses the first chunk with relevance at
  least 0.10; nDCG uses graded evidence coverage. GNCDCG discounts marginal
  evidence-character gain against a heuristic greedy reference and can exceed
  1. Chunk statistics and evidence mapping/coverage are also recorded.
- The inferential analysis uses a matched Friedman test per manual, metric, and
  K; post-hoc paired Wilcoxon signed-rank tests when the corresponding raw
  Friedman p-value is below 0.05; Holm corrections; and Kendall's W. Global
  Holm correction covers 80 Friedman tests; pairwise Holm correction covers
  the ten strategy pairs within each manual/metric/K group.
- These are per-manual analyses of 20 questions each, not one pooled test over
  all 80 questions. A pairwise result is confirmatory only if it passes its
  within-group Holm correction and its Friedman group passes global Holm.
  The output files are `inferential_friedman_results.csv`,
  `inferential_wilcoxon_pairwise.csv`, and
  `inferential_statistical_summary.md` under
  `experiments/results/controlled_four_manual/`.

These findings describe the observed datasets and do not establish universal
superiority. The coverage-aware greedy reference is heuristic, not a guaranteed
optimum.

## Earlier One-Manual Baseline

The curated baseline in [results/baseline_20261115/](results/baseline_20261115/)
is a separate, earlier Computer Networks run with 20 questions and 26 draft
evidence passages. Its settings and results are not those of the four-manual
controlled experiment. See its [README](results/baseline_20261115/README.md)
for the historical baseline metrics and files.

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
│   ├── raw/                     # Local source PDFs; ignored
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

For the one-manual preview, place an authorized local copy of the Computer
Networks manual at:

```text
data\raw\computer_networks_lab_manual.pdf
```

Source PDFs, extracted text, and processed evaluation data are excluded from
Git. Do not redistribute source documents or extracted text without permission.

The controlled run needs authorized copies of all four source manuals:

```text
data\raw\computer_networks_lab_manual.pdf
data\raw\IS Lab Manual.pdf
data\raw\LICA Lab Manual.pdf
data\raw\VLSI Lab manual.pdf
```

It also reads prepared local question data for Computer Networks and
Information Security at
`data\processed\evaluation\questions_with_line_numbers.json` and
`data\processed\is_lab_manual\evaluation\is_questions_final_with_line_numbers.json`.
For Information Security, it also uses
`data\processed\is_lab_manual\source_verified_pages.json`.
The LICA and VLSI question/evidence specifications are currently defined in the
controlled-run script. These local data files are not included in Git; follow
[docs/question_dataset_guidelines.md](docs/question_dataset_guidelines.md) when
preparing annotations.

Run the unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the logical-unit preview:

```powershell
.\.venv\Scripts\python.exe -m scripts.preview_logical
```

Run the controlled four-manual experiment from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\run_controlled_four_manual_experiment.py
```

This writes under `experiments/results/controlled_four_manual/` and overwrites
same-named outputs there. Preserve existing results before rerunning.

After a successful controlled run, calculate inferential statistics:

```powershell
.\.venv\Scripts\python.exe scripts\run_inferential_statistical_analysis.py
```

The statistical script writes two CSV files and a summary Markdown file into
the same result directory. The experiment's optional coverage plot uses
Matplotlib, which is not pinned in `requirements.txt`; without it, the runner
prints a warning and continues without the plot.

To generate that optional PNG, install Matplotlib in the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib
```

The older baseline export utility,
`scripts\create_publishable_baseline.py`, requires the full historical source
run under `experiments/results/` and refuses to run if
`results/baseline_20261115/` already exists.

## Limitations and Next Steps

- The earlier baseline uses one manual and draft annotations. The controlled
  experiment covers four manuals, but has only 20 questions per manual.
- Experiment-heading detection and subsection detection are heuristic.
- Unrecognized or missing experiment headings may leave content in the preamble
  or unclassified unit.
- Oversized units are split and therefore may not be represented by one complete
  physical chunk.
- The logical chunker preserves exact text and page metadata, but current
  retrieval evaluates physical chunks rather than a separate window retrieval
  strategy.
- The window embedding experiment has not been evaluated as a retrieval method.
- Statistical tests describe the observed per-manual datasets; they do not
  establish generalization to other manuals or a universally superior method.

Review the inferential results and limitations without changing queries,
evidence, or configurations to favor a strategy. Keep any token-window
comparison as a separately identified experiment rather than changing the
logical-unit method.
