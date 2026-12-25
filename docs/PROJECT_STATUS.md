# Project Status

## Current status (2026-12-22)

- Current branch: `feature/logical-unit-v2-bge-embeddings`, created from
  `origin/master` at `7234c80a961f889b0ddd4acfbce84c0838599769`. The worktree
  was clean at branch creation. Current changes and results are unstaged; no
  commit or push was made.
- Current experiment: the controlled four-manual run covers 80 questions and
  90 annotated evidence passages: Computer Networks 20/26, Information Security
  20/24, LICA 20/20, and VLSI Design 20/20.
- The five chunkers, shared configuration, local embedding/retrieval run, and
  inferential analysis are implemented. The run uses
  `sentence-transformers/all-MiniLM-L6-v2` revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, CPU execution, cosine retrieval,
  and K values 1, 3, 5, and 10. Full local outputs are under
  `experiments/results/controlled_four_manual/` and are Git-ignored.
- Inferential tests are performed per manual, metric, and K, not as one pooled
  test over all 80 questions. The Friedman, pairwise Wilcoxon, Holm-corrected,
  and Kendall's W results are summarized in
  `experiments/results/controlled_four_manual/inferential_statistical_summary.md`.
  These results do not establish generalization or universal superiority.
- README review is complete for `README.md` and
  `results/baseline_20261115/README.md`. The root README distinguishes the
  current controlled run from the historical one-manual baseline; the nested
  README documents that baseline's settings and results.
- Validation on this date: `.\.venv\Scripts\python.exe -m unittest discover -s tests -q`
  passed all 242 tests. README links and documented targets were checked, and
  `git diff --check` passed. No experiment was rerun for the README/status
  documentation updates.
- Current `requirements.txt` pins PyMuPDF, Requests, Sentence Transformers,
  and SciPy. It does not include pytest or Matplotlib; tests use `unittest`, and
  Matplotlib is optional for the controlled runner's coverage plot.
- Source PDFs, processed inputs, and full experiment outputs are local and
  excluded from Git. A clean clone needs authorized source documents and the
  required prepared local question/source artifacts before running the
  controlled experiment.
- Next step: review the inferential report and its limitations before deciding
  on further annotation or evaluation work. Keep queries, relevance labels, and
  configurations unchanged when interpreting strategy comparisons.

## Eight-manual dataset review and finalization (2026-12-24)

- Reviewed all 80 draft questions and evidence annotations for DSP, Electrical
  Circuits, MDPrototyping, and MPMC. Each manual contains 20 questions with
  unique IDs, and all evidence pages exist in the corresponding extraction
  artifact.
- Created the approved final dataset convention for each new manual:
  `*_questions_final.json` and `*_questions_final_with_line_numbers.json`.
  The original draft files remain unchanged. The final files retain
  `annotation_status: draft` to match the existing repository schema; the
  file names distinguish them from drafts.
- Applied the approved corrections: MDPrototyping Q005 now has evidence from
  pages 9 and 10; Electrical Q015/Q016 preserve the extracted `Л` and `Π`
  symbols; MPMC experiment IDs now map to source EXPT numbers, Q006 is
  identified as a rotate-right example, Q007 no longer says Experiment 3,
  and the source typo `STKRING` is preserved in Q016. DSP page 37's
  Chebyshev-title/Butterworth-aim contradiction remains explicitly
  represented rather than silently corrected.
- Custom Python validation confirmed 20 questions per manual, 80 unique
  combined IDs, valid evidence pages and normalized evidence text, and valid
  line-number mappings. The complete unittest suite passed all 250 tests.
- The eight final dataset files are local and Git-ignored under
  `data/processed/`. The worktree remains clean, and no commit or push was
  made.
- Next step: inspect and extend the existing eight-manual experiment runner
  and configuration without overwriting the four-manual BGE-v2 outputs.

## Eight-manual BGE-small v2 experiment and statistics (2026-12-24)

- Added `experiments/run_controlled_eight_manual_bge_v2.py`. It reuses the
  existing four-manual BGE-v2 outputs and executes the six canonical
  strategies for the four newly approved manuals, then combines them into a
  separate eight-manual output namespace.
- Added `scripts/run_eight_manual_bge_statistical_analysis.py`. It pairs
  `manual_id:question_id` across six strategies and runs Friedman, paired
  Wilcoxon, Holm correction, and Kendall's W for every metric/K group.
- The eight-manual output is under `results/bge_small_v2_eight_manual/`:
  `embedding_artifact.json`, `retrieval_results.json`,
  `evaluation_results.json`, and `experiment_config.json`.
- Validation confirmed eight manuals, 160 questions, 171 evidence passages,
  six strategies per manual, K values 1/3/5/10, 960 per-question metric
  records, 960 top-10 rankings, and 11,709 chunk embedding records.
- Statistical output is under
  `results/bge_small_v2_eight_manual/statistical_analysis/`:
  `friedman_results.json`, `wilcoxon_results.json`, and
  `statistical_summary.md`. It contains 20 Friedman tests and 300 pairwise
  Wilcoxon tests. All 20 Friedman omnibus tests were significant after global
  Holm correction. The review-corrected all-300 pairwise Holm policy leaves
  99 pairwise comparisons significant.
- The previous `results/bge_small_v2/` files were read only and were not
  overwritten. The original four-manual BGE results were reused because their
  local controlled input artifacts are not present in this worktree.
- Full unittest validation passed all 250 tests. `git diff --check` passed.
  Hugging Face unauthenticated-request and Windows cache-symlink warnings were
  emitted; model loading completed. Semantic chunking also emitted the
  existing over-length MiniLM warning, but the run completed and output
  validation passed.
- Remaining limitation: the original four-manual source artifacts were not
  rerun in this environment; their existing BGE-v2 outputs are reused.

## Pre-merge review fixes (2026-12-26)

- Corrected the eight-manual pairwise policy to one Holm family across all
  300 pairwise comparisons. The raw `p_value` fields remain unchanged;
  the all-300 correction leaves 99 pairwise comparisons significant.
- Added configurable `--output-directory` and `--old-output-directory`
  arguments to the eight-manual runner. Added `--evaluation-path` and
  `--output-directory` to the statistical runner. Both runners stage outputs
  and refuse existing directories, preserving committed results.
- Separated cosine retrieval, rank ordering, metric calculation, and result
  construction timing in the eight-manual evaluation output.
- Pinned `BAAI/bge-small-en-v1.5` revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` and recorded the semantic
  model revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` in the
  experiment configuration.
- Added Logical-unit v2 `Program` and `Output` heading detection with a
  focused reconstruction test.
- Added focused tests for runner CLI/output handling and the 300-comparison
  Holm policy.
- Added `docs/DATASET_REPRODUCIBILITY.md` and a lightweight
  `data/DATA_MANIFEST.json`. Original PDFs and extracted artifacts remain
  excluded from Git; the manifest records available hashes and missing inputs.
- Removed the trailing whitespace from `.gitignore`.
- Validation: the complete unittest suite passed all 262 tests, and
  `git diff --check` passed. The full eight-manual experiment was not rerun;
  only the derived statistical analysis was regenerated to apply the all-300
  Holm policy.
- Corrected the four locally available source-PDF manifest entries and
  verified their actual SHA-256 hashes.
- Preserved missing historical phase timings as explicit null values through
  aggregation and serialization. Documented that legacy combined retrieval
  timing is not directly comparable to future cosine-only retrieval timing.
- Added focused tests for staging cleanup after write failure, successful
  custom-output main() invocation, null historical timing aggregation, and
  oversized Program/Output section splitting.

## Controlled four-manual BGE-small v2 run (2026-12-22)

- Added `src/chunking/logical.py` Logical-unit v2 independently of v1.
  V2 groups complete recognized sections under BGE's token limit, splits
  oversized sections at subsections, numbered steps, paragraphs, and sentences
  before using tokenizer offsets, and validates exact source reconstruction.
- Added `experiments/run_controlled_four_manual_bge_v2.py`. It reused the
  existing four-manual question/evidence datasets, five canonical chunkers,
  saved source mappings, and evaluation helpers. No MiniLM artifact or
  historical result was overwritten.
- BGE-small uses 384-dimensional vectors, a 512-token limit, the existing BGE
  query instruction on questions only, and cosine retrieval. Twenty canonical
  chunks exceeded 512 tokens. To preserve the five existing chunk strategies
  and avoid truncation, the runner split only those embedding inputs into
  non-overlapping tokenizer-offset windows and averaged their vectors back to
  one vector per original chunk; it recorded the window count and original
  token count.
- All 24 manual-strategy combinations completed: 6,331 chunk vectors,
  80 question vectors, 480 top-10 retrieval rankings, and per-question metric
  records for K=1, 3, 5, and 10. Existing Evidence Coverage, Evidence Hit, MRR,
  nDCG, GNCDCG, and single-chunk evidence-containment implementations were
  reused.
- Exactly four output files were written to `results/bge_small_v2/`:
  `embedding_artifact.json`, `retrieval_results.json`,
  `evaluation_results.json`, and `experiment_config.json`. Chunk text,
  extracted documents, question text, and evidence text are referenced from
  the existing local artifacts rather than copied into the new outputs.
- Validation confirmed four manuals, six strategies per manual, 80 questions,
  90 evidence passages, finite 384-dimensional vectors, BGE token limits for
  every encoded input, unique embedding-to-chunk IDs, and correctly scoped
  retrieval/evaluation references. No extra intermediate output remained.
- Commands run:
  `.\.venv\Scripts\python.exe experiments\run_controlled_four_manual_bge_v2.py`;
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -q`
  (247 tests passed); `git diff --check` passed.
- Model loading emitted the Hugging Face unauthenticated-request notice and
  tokenizer length warnings while inspecting original over-limit chunks. The
  model loaded successfully; inputs were windowed and checked before encoding.
- No known incomplete work. Review actual metrics and limitations before
  drawing conclusions; do not treat this experiment alone as evidence of
  general superiority.

## Controlled four-manual experiment (2026-12-11)

- Added `scripts/run_controlled_four_manual_experiment.py` and isolated outputs
  under `experiments/results/controlled_four_manual/`.
- Processed 87-page Computer Networks, 51-page Information Security, 46-page
  LICA, and 98-page VLSI manuals. The existing CN and IS datasets were
  remapped to controlled source artifacts; LICA and VLSI contain 20 questions
  and 20 evidence passages each.
- Used the same local `sentence-transformers/all-MiniLM-L6-v2` model and
  immutable revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` for semantic
  chunking and retrieval embeddings.
- Chunk counts: CN fixed/recursive/semantic/structure/logical =
  93/98/1599/82/70; IS = 52/56/974/70/34; LICA = 51/55/1074/65/29;
  VLSI = 70/72/1502/63/40.
- All 20 questions and 26 CN, 24 IS, 20 LICA, and 20 VLSI evidence passages
  passed controlled dataset validation; all chunk runs passed reconstruction
  and size validation.
- Final test verification: 221 tests and 87 subtests passed.
- At that experiment's closeout, the recorded Git status listed
  `requirements.txt` and `scripts/run_controlled_four_manual_experiment.py` as
  local changes. This is a historical snapshot, not the current worktree
  status. Historical datasets and experiment directories were preserved; no
  commit or push was made.

## IS Lab Manual evaluation run (Milestone 3 complete)

- The approved IS-specific dataset contains 20 questions and 24 evidence
  passages. Final dataset files:
  `data/processed/is_lab_manual/evaluation/is_questions_final.json` and
  `data/processed/is_lab_manual/evaluation/is_questions_final_with_line_numbers.json`.
  The original IS draft files remain unchanged.
- Existing annotation and audit implementations validated all 24 passages.
  `scripts/validate_question_dataset.py` is empty and was not treated as a
  working validator. The dataset's `annotation_status` remains `draft`, matching
  the existing repository schema; the question/evidence content was approved
  before Milestone 3 execution.
- The separate run is saved under
  `experiments/results/is_lab_manual_m3_source_verified/`. It uses
  `data/processed/is_lab_manual/source_verified_pages.json`, containing 51
  pages and 43,652 characters. This source adds only manually verified evidence
  excerpts for printed pages 24, 28, and 32; it is not full-page OCR.
  The original 42,423-character extraction artifact and all Milestone 1
  outputs remain separate and unchanged. The source-corrected input was
  necessary because the original text extraction omitted image-only evidence
  needed for exact source-offset mapping.
- Existing chunking implementations and parameters were reused. The new
  source-verified run produced 52 fixed-size, 56 recursive, 974 semantic,
  70 structure-based, and 34 logical-unit chunks. All five embedding
  artifacts use `sentence-transformers/all-MiniLM-L6-v2`, have 384
  dimensions, and passed the existing embedding validator.
- Per-chunk text-length statistics (average, minimum, maximum characters):
  fixed-size 986.58 / 302 / 1,000; recursive 779.50 / 80 / 997; semantic
  44.82 / 3 / 339; structure-based 623.60 / 16 / 1,488; logical-unit
  1,283.88 / 49 / 1,500.
- All 24 evidence passages mapped successfully for each strategy. Retrieval
  rankings were generated for all 20 questions at K=1, 3, 5, and 10.
  Existing evidence coverage, Evidence Hit@K, MRR@K, nDCG@K, and
  coverage-aware greedy-normalized DCG implementations were retained.
  Union evidence coverage is 100% for every strategy. Single-chunk evidence
  containment is 91.67% fixed-size, 87.50% recursive, 12.50% semantic,
  87.50% structure-based, and 87.50% logical-unit.
- Results are kept in separate `embeddings/`, `evidence_mapping/`,
  `retrieval/`, `evidence_coverage/`, and `retrieval_metric_audit/`
  directories under the IS run directory. The scripts were executed with
  paths redirected in memory; no shared experiment implementation or
  chunking algorithm was changed.
- Validation: all 221 repository `unittest` tests passed with
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -q`.
  Independent output checks confirmed chunk/embedding text alignment,
  384-dimensional finite vectors, 24 validated mappings per strategy, and
  20 rankings with ten results per question and strategy.
- Known limitation: manual transcription was limited to cited evidence
  excerpts on pages 24, 28, and 32, not full-page OCR. The retrieval results
  therefore describe this source-verified text artifact and should be
  interpreted with that limitation.
- During earlier annotation setup, the Computer Manual line-number file was
  deterministically regenerated after an invocation used default paths. Its
  current bytes match an isolated deterministic regeneration (SHA-256
  `24c4379b24bd4862250431d59e39287c592df9bdc1efbeed3760b40b48f173a2`);
  no pre-run hash exists, so its prior byte identity cannot be independently
  proven. No later IS workflow used or wrote that file.
- No commit or push was made. Await user review before any further evaluation

## Controlled-experiment discrepancy audit (2026-12-11)

- Confirmed and corrected: flattened controlled evidence records did not
  include `question_id`. The runner now adds the owning question ID to every
  flattened evidence record.
- Confirmed and corrected: fixed-size overlap metadata was inferred only from
  chunk position. Fixed-size chunks now persist `overlap_length`, and runner
  reconstruction validation uses that recorded value.
- Confirmed and corrected: cosine ranking accepted non-finite or zero vectors
  and mismatched embedding dimensions. The runner now validates these inputs
  before similarity calculation.
- Confirmed and corrected: chunk-embedding time did not include question
  embedding time, and retrieval timing did not include cosine-similarity
  matrix construction. The runner now records query embedding time separately
  and starts retrieval timing before similarity construction.
- Potential defect requiring manual review: LICA Q013 evidence text occurs
  twice on the annotated page. The runner can locate both occurrences but does
  not yet reject ambiguous evidence; no evidence annotation was changed.
- Potential defect requiring manual review: VLSI Q007 and Q008 share the same
  evidence span. It is not necessarily duplicate ground truth, but these
  questions should be reviewed for whether independent evidence support is
  required.
- No existing controlled chunk, embedding, ranking, mapping, metric, or report
  artifact was modified or regenerated during this audit. A future run using
  the corrected runner would require a separately identified output directory.
- Added `tests/test_controlled_four_manual_runner.py`.
- Regression and complete-suite verification:
  143 targeted tests and 57 subtests passed; the complete suite passed
  226 tests and 87 subtests. `git diff --check` passed. Await user review before any further evaluation
  work.

## Historical status snapshot (2026-11-28)

- Repository: `feature/evidence-to-chunk-mapping`
- Research scope: an offline design and evaluation of experiment-level
  logical-unit chunking against fixed-size, recursive, semantic, and
  structure-based strategies. Hierarchical RAG and parent-aware retrieval are
  outside the research scope.
- Implemented: page-preserving extraction, conservative preprocessing, five
  chunkers, exact source provenance, evidence mapping and coverage, local
  embeddings, original-chunk cosine retrieval, and initial retrieval metric
  auditing.
- Auxiliary experiment: token-window generation and direct token-ID embedding
  were added later for input-length and smaller-window diagnostics. They preserve
  original chunk metadata, but are not part of the logical-unit algorithm and
  have not been evaluated through window retrieval.
- Authoritative baseline: run `20261115T113239215880Z`, using one laboratory
  manual, 20 questions, 26 draft evidence passages, and
  `sentence-transformers/all-MiniLM-L6-v2`.
- Verified preliminary K=5 results show fixed-size Coverage/Hit/MRR of
  98.25%/100%/87.50%, recursive 95.00%/95.00%/83.75%, semantic
  44.56%/40.00%/66.42%, structure-based 85.00%/85.00%/81.25%, and
  logical-unit-based 87.34%/85.00%/83.50%.
- All strategies have 100% union evidence coverage in exact source-to-chunk
  mapping, while only 88.46%, 92.31%, 11.54%, 100%, and 100% of passages are
  respectively contained in a single chunk.
- These values are preliminary and do not establish general superiority.
- Full generated results remain local under `experiments/results/` and are
  excluded from GitHub. A curated publication-safe baseline may be generated
  under `results/baseline_20261115/` by
  `scripts/create_publishable_baseline.py`.

## Historical status at the logical-unit milestone (2026-11-15)

Logical-unit-based chunking is implemented, previewed, and validated on the
existing `feature/logical-unit-chunking` branch. The changes remain local,
unstaged, and uncommitted. Retrieval evaluation is still pending.

## Logical-unit-based chunking (2026-11-15)

- Added `src/chunking/logical.py` as an independent fifth chunking strategy.
  Experiment appearances receive sequence-based logical-unit IDs; repeated
  experiment numbers are not merged. When titled child experiments follow an
  explicit outer heading, the heading and any pre-child text form a separate
  `experiment_context` unit; each child starts at its own heading and records
  the outer heading as parent metadata.
- In the initial implementation, units above 1,500 characters split using a
  strict subsection/paragraph/sentence/line/word priority before character
  fallback. The boundary selection was refined later in this log to avoid
  unnecessarily early cuts while retaining exact text and logical-unit IDs.
- Added source document and page-number metadata, plus sequential indices,
  character counts, section context, split status, and boundary reasons.
  Runtime validation checks exact reconstruction, actual character counts,
  chunk sizes, page ordering and uniqueness, valid metadata, and per-unit
  consistency and contiguity.
- Added `tests/test_logical.py` with 40 tests covering experiment hierarchy,
  pre-child context, repeated headings, preamble and unheaded input, procedures
  and code, size fallbacks, whitespace, sentence abbreviations and measurement
  units, page provenance, invalid metadata, and preview safeguards.
- Added `scripts/preview_logical.py`. It uses the existing PDF extraction and
  cleaning pipeline, does not load an embedding model, refuses an existing
  output directory, supports an optional separate output path, and removes
  partial outputs if writing fails.
- Ran the corrected preview on the 87-page Computer Networks manual. It
  extracted no empty pages and reconstructed all 78,531 cleaned characters.
  It produced 39 logical units (29 experiments, 9 experiment contexts, and
  one preamble), 84 chunks, and 21 split units. Chunk lengths averaged 934.89
  characters (minimum 34, maximum 1,495); all respected the 1,500-character
  limit.
- Saved the corrected run under
  `experiments/results/logical_preview_reviewed/`. The original
  `experiments/results/logical_preview/` outputs were not regenerated.
- Updated `README.md` and added `docs/logical_unit_chunking.md` with the
  hierarchy rules, measured results, reproduction command, and limitations.
- Focused logical tests pass all 40 tests after the final-review corrections.
- The complete requested command,
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`, passed all
  204 tests. Python compilation of `src/chunking/logical.py`,
  `scripts/preview_logical.py`, and `tests/test_logical.py` succeeded;
  `git diff --check` succeeded.
- Independently re-extracted the source PDF and verified that the corrected
  metadata text reconstructs all 78,531 cleaned characters, indices and
  character counts are correct, every chunk is within 1,500 characters, and
  source-page metadata is ordered, unique, and in range. SHA-256 hashes for
  all three files in the prior `logical_preview/` directory match the recorded
  pre-review values.
- The fixed-size, recursive, semantic, and structure-based chunker
  implementations and tests were not modified. All work remains unstaged on
  `feature/logical-unit-chunking`.
- Known limitations: heading detection is line-based and heuristic; missing
  or unconventional headings may be classified as preamble or remain attached
  to the current unit. Large experiments still require multiple physical
  chunks. No retrieval-quality experiment has been run.
- Next step: standardize the five chunker interfaces and compare their
  structural statistics before beginning retrieval evaluation.

## Logical-unit final review corrections (2026-11-15)

- Selected and tested the hierarchy policy that pre-child material forms its
  own outer `experiment_context`; child units begin at their titled heading.
- Optimized abbreviation checks to inspect only a bounded suffix, preserving
  decimal and measurement handling, and added long-text regressions.
- Added page-provenance tests for exact page ends, empty intermediate pages,
  and leading/trailing empty pages. The separator is attributed to the
  preceding page; page metadata remains ordered and unique.
- Expanded validation for sequential indices, actual text lengths, valid
  experiment metadata, source-document consistency, page metadata, and
  logical-unit ID reuse. Preview validation also checks page bounds.
- Added `--output-directory` for a fresh preview destination; the default
  destination still refuses overwrite. Corrected outputs were written
  separately and the prior preview hashes were recorded for final comparison.

## Logical-unit heading and boundary refinement (2026-11-15)

- Added the dotted title form `Experiment 1. Packet Delay`, while retaining
  previously supported OCR and punctuation variants. Added checks against
  common sentence-like titles and regression cases for numbered prose.
- Narrowed generic colon-heading recognition to concise title-like labels and
  rejects common command openings, code syntax, and sentence clauses. The
  real-manual inspection showed examples of both headings and colon-terminated
  instructions, so recognition remains heuristic.
- Chunk splitting now uses the latest fitting natural boundary, with
  subsection/paragraph/sentence/line/word preference when boundaries tie.
  Added protection against cutting immediately after a subsection label.
  Character fallback remains available only when no natural boundary fits;
  exact reconstruction and the configured maximum remain enforced.
- Added five focused regression tests. The complete suite passed all 209
  tests; Python compilation and `git diff --check` also passed.
- Generated `experiments/results/logical_preview_refined_v2/` without touching
  prior outputs. Independent validation confirmed 87 pages, 78,531 cleaned
  characters, 39 logical units, 70 chunks, average size 1,121.87, minimum 3,
  maximum 1,500, and exact reconstruction. The minimum-size chunk is an
  isolated page-number line at a logical-unit boundary; no minimum chunk-size
  rule was introduced.
- The prior `logical_preview/` files still match their recorded SHA-256 hashes.
  Fixed-size, recursive, semantic, and structure-based implementations and
  tests remain untouched. No retrieval-quality conclusion is drawn.

## Structure hierarchy and whitespace correction (2026-11-04)

- Outer-experiment detection now uses separators before the experiment number,
  bare-number headings, trailing-separator context, and OCR spelling variants.
  This distinguishes manual-level `Experiment-2` headings from nested
  `Experiment 1:` headings in the actual manual; a new outer heading clears
  nested context.
- Whitespace-only input and whitespace-only sections now produce chunks rather
  than being discarded. Empty input still produces no chunks. Leading,
  trailing, and internal source characters remain exactly reconstructable.
- The preview validator now checks chunk indices and sizes, exact reconstruction,
  valid heading levels, hierarchy and parent/path consistency, consistent
  metadata across split occurrences, and unique heading appearances.
- Regression coverage was added for OCR and punctuation variants, nested and
  independent experiments, heading-keyword prose, exact whitespace retention,
  tiny maximum sizes, long paragraphs and lines, blank-line runs, and invalid
  occurrence metadata.
- A fresh corrected preview is saved at
  `experiments/results/structure_based_preview_v2_corrected/`. The prior
  `experiments/results/structure_preview/` directory was not modified.
- The corrected run extracted 87 pages (0 empty), reconstructed 78,531 cleaned
  characters exactly, and produced 82 chunks (average 957.70, minimum 14,
  maximum 1,495). It detected 37 unique headings and 50 heading occurrences;
  chunk counts by level 0/1/2/3 are 4/10/67/1.
- An initial, separate in-session run at
  `experiments/results/structure_based_preview_v2/` preceded discovery of the
  trailing-separator case. It remains unchanged; the
  `structure_based_preview_v2_corrected` output is authoritative.
- The complete requested suite,
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`, passed all 164
  tests.
- `git diff --check` exited successfully. Git emitted only its existing
  line-ending notice for `src/chunking/structure.py` (LF will be converted to
  CRLF on a future Git write).

## Structure heading hierarchy refinement (2026-11-03)

- Heading recognition now accepts `Experiment: 1`, `Experiment 1`,
  `Experiment.2:`, `Experiment1:`, and the OCR form `Experimet-10`.
- The classifier uses heading syntax and active document context: outer
  experiment headings reset the hierarchy, nested experiment titles are level
  2, and their subsections are level 3. Subsections under an outer experiment
  remain level 2 and inherit that experiment as their parent.
- Every heading occurrence has a stable occurrence ID shared by its split
  chunks. The preview summary reports unique headings, heading occurrences,
  occurrence and chunk counts by heading, unheaded chunks, and chunk-size
  statistics separately.
- Chunk text is still concatenated exactly to reconstruct the cleaned source;
  no overlap was introduced and the maximum remains 1,500 characters.
- Regression tests cover heading variants, OCR, nested hierarchy and resets,
  repeated subsections, split metadata, occurrence statistics, size limits,
  and exact reconstruction.
- The complete requested command,
  `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`, passed all 153
  tests.
- Regenerated the structure preview from the local 87-page
  `computer_networks_lab_manual.pdf`; all three generated outputs were
  inspected and published under `experiments/results/structure_preview/`.
- The pre-change baseline was replayed from `HEAD` with the same PDF,
  extraction, cleaning, and 1,500-character limit. The older saved preview
  summary reported 80 chunks, but the committed pre-change code reproducibly
  generated 82; the before/after comparison below therefore uses the replayed
  baseline rather than that stale summary.

| Statistic | Before (replayed `HEAD`) | After |
|---|---:|---:|
| Extracted pages | 87 | 87 |
| Cleaned characters | 78,531 | 78,531 |
| Total chunks | 82 | 82 |
| Unique detected headings (case-insensitive) | 37 | 37 |
| Heading occurrences | 50 | 50 |
| Unheaded chunks | 4 | 4 |
| Average chunk size | 957.70 | 957.70 |
| Minimum chunk size | 14 | 14 |
| Maximum chunk size | 1,495 | 1,495 |

Chunk counts and sizes did not change: the refinement corrected hierarchy
metadata, not text boundaries. The generated summary now records the heading
statistics that were previously unavailable.

## Completed

- Repaired `requirements.txt` by removing the unresolved merge markers and
  keeping the exact direct dependency pins required for the project baseline:
  `PyMuPDF==2.0`, `requests==2.32.5`, and `sentence-transformers==5.2.0`.
- Verified the active interpreter in the existing project `.venv` before any
  installation step; it is Python 3.12.3, not a recreated environment.
- Installed the pinned dependencies with
  `\.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt`
  and confirmed it completed successfully.
- Verified the runtime imports and versions using the project `.venv`:
  `PyMuPDF 2.0`, `requests 2.32.5`, and `sentence_transformers 5.2.0`.
- Ran the complete project test suite with
  `\.\.venv\Scripts\python.exe -m unittest discover -s tests -v` and it
  completed successfully with exit code 0.
- Added the structure-aware chunking implementation in `src/chunking/structure.py`.
- Added synthetic tests in `tests/test_structure.py` covering heading detection,
  exact text preservation, multi-level structure, oversized sections, and
  unheaded fallback text.
- Added `scripts/preview_structure.py` to run the structure-based preview on the
  lab manual and save chunk metadata and summary outputs.
- Kept the repo on the local feature branch `feature/structure-based-chunking`,
  left all changes uncommitted, and did not stage, push, merge, or create a PR.
- Ran the structure preview and recorded actual manual statistics for the local
  laboratory manual.

## Structure-based chunking notes

- The implementation uses conservative heading recognition instead of treating
  every shared word such as "Aim" or "Result" as a heading.
- A heading must match a strict line-level pattern involving numbering,
  punctuation, line length, and context before it is treated as a section.
- Every generated chunk is meant to reconstruct the original source exactly by
  joining chunk texts without dropping whitespace or blank lines.
- The chunker preserves section hierarchy using metadata such as heading,
  heading level, and parent heading, but it does not merge whole experiments:
  that behaviour is reserved for the later logical-unit-based milestone.
- The original saved preview summary reported 80 chunks from 78,531 cleaned
  characters, with an average length of 981.64, a minimum of 14, and a maximum
  of 1495. This did not match a replay of the committed pre-change code; see
  the structure refinement section above for the verified before/after
  comparison and regenerated output.

- Confirmed that Python 3.13.14 is available.
- Created the project `.venv` virtual environment.
- Initialized Git in the project root.
- Created and checked the project-root `.gitignore`.
- Created the initial project directories and starter documentation/configuration files.
- Installed PyMuPDF 2.0 in the project `.venv` and verified its import and location.
- Implemented page-by-page PDF text extraction with source filenames, one-based page numbers, and explicit reporting of text-free pages.
- Added unit tests that generate small synthetic PDFs and check extraction metadata and error handling.
- Implemented conservative text cleaning that trims outer blank lines, reduces repeated internal blank lines, and preserves nonblank content lines.
- Added synthetic-string tests for whitespace, structure, code indentation, punctuation, and mathematical symbols.
- Implemented configurable character-based fixed-size chunking with validated size and overlap parameters.
- Added synthetic-string tests for chunk boundaries, overlap, parameter validation, content preservation, and complete source coverage.
- Implemented recursive chunking with paragraph, line, sentence, word, and character-level fallback separators.
- Added boundary-aware overlap: the earliest valid natural boundary within the requested range is selected, yielding the largest natural-boundary overlap no greater than the requested maximum. Each chunk reports its actual overlap character count.
- Added recursive chunker tests and a structural comparison against fixed-size chunking using the same synthetic input and configuration.
- Added tests for every adjacent overlap suffix, maximum-sized natural overlap, sentence punctuation edge cases, whitespace preservation, single-character input, and zero-overlap multi-chunk output.
- Investigated whether overlap could include characters absent from the previous chunk; no mismatch was found in 50,000 randomized synthetic cases, and a multi-chunk test now checks the invariant for every adjacent pair.
- Added and ran `scripts/preview_fixed_size.py` on `computer_networks_lab_manual.pdf` with a 1,000-character chunk size and 150-character overlap.
- Saved the generated chunks, summary statistics, and per-chunk metadata under `experiments/results/fixed_size_preview/`.
- Implemented local sentence-embedding-based semantic chunking with rule-based sentence-like segmentation, cosine similarity between adjacent segment embeddings, a configurable threshold, maximum character size, and CPU default.
- Added model-token-limit protection: sentence-like source spans are counted with the loaded model tokenizer without truncation and split at whitespace where possible, or at character boundaries otherwise, before encoding. These token limits are separate from the final character-based chunk-size limit; all split spans retain their exact source text.
- Recorded each token-safe embedding input's original sentence-like segment ID. Similarity boundaries are suppressed between artificial pieces of the same original segment, while the configured maximum character chunk size can still split them with size boundaries.
- Replaced the binary-search prefix assumption with a token-count estimate followed by direct, truncation-disabled verification of each candidate. The verified fitting prefix does not depend on token counts being monotonic as characters are added.
- Distinguished `original_segment_count` from `embedding_input_count` in semantic metadata and the preview summary. The latter includes additional pieces introduced by token-limit splitting.
- Improved segmentation so ordinary indented prose can be sentence-split while its indentation remains on the first sentence. Numbered procedure lines and clearly code-like indented lines remain intact before token-safe splitting.
- Added an optional model revision to the Sentence Transformers loader and semantic preview settings. The preview records the requested revision and the Transformers configuration commit hash when exposed by the loaded model; unresolved revisions are recorded as `null`.
- Added semantic chunk tests using deterministic fake embeddings; tests do not initialize Sentence Transformers or download model weights.
- Added a semantic preview script and synthetic integration tests. The script processes pages in order, avoids model loading for empty or whitespace-only text, preserves empty-page reporting, verifies reconstruction and size limits, records runtime versions and chunk statistics, refuses to overwrite output files, and removes files created by an incomplete output write.
- Ran the semantic preview on the 87-page Computer Networks laboratory manual. It produced 1,599 chunks at threshold 0.5 from 78,531 cleaned characters; the existing preview outputs were preserved during later diagnostics.
- Added `scripts/analyze_semantic_thresholds.py` and `docs/semantic_chunking_diagnostics.md`. The diagnostic ran offline, generated embeddings once, reused that matrix for thresholds 0.3–0.7, and verified the threshold-0.5 result against the saved preview.
- The diagnostic measured 1,832 adjacent similarities: mean 0.2534, median 0.2148, and 87.23% below the current 0.5 threshold. No threshold change was made.
- Investigated the current semantic input segmentation on the same 78,531-character, 87-page manual. The existing segmenter produces 1,833 segments (mean 42.84 characters; minimum 2; maximum 117); 360 segments are at most 10 characters and 550 are at most 20. Exact reconstruction is preserved.
- Confirmed wrapped prose on page 6, including the Experiment 1 Aim and ping explanation, as well as headings, list markers, blank paragraphs, page numbers, and inline commands that should not be indiscriminately joined. A possible page 41–42 continuation has an extracted page-number line between its text, so the variant preserves that number as a hard boundary.
- Implemented the separate, non-default `paragraph_aware_v2` in `src/chunking/semantic_segmentation.py`, with page-aware line grouping, heading/section handling, list-item grouping, conservative code preservation, and exact reconstruction checks. The existing segmenter and semantic chunker remain unchanged.
- Compared both segmenters on the same cleaned document using `scripts/compare_semantic_segmenters.py`. The new variant produced 996 segments (mean 78.85 characters; minimum 2; maximum 643), with 107 at most 10 characters and 151 at most 20. Both methods reconstructed all 78,531 characters exactly.
- Extended `semantic_chunk()` with an optional, validated caller-supplied segment list and segmenter label. Existing calls keep the original segmenter and behavior; custom segments must be nonempty strings that reconstruct the full source exactly.
- Ran two semantic pipelines offline, using the same cached model object and identical semantic settings. Embeddings were generated independently for the 1,833 original segments and 996 paragraph-aware segments.
- At threshold 0.5, the original segmentation produced 1,599 chunks; paragraph-aware produced 713. Both reconstructed the source exactly and stayed within 1,000 characters. Short-chunk counts (<=10 / <=20 / <=50 characters) were 336 / 508 / 960 for the original and 101 / 140 / 299 for paragraph-aware.
- The original preview's chunk text and boundary labels matched the rerun exactly. SHA-256 verification before and after the experiment confirmed its three files were unchanged. New chunk outputs were saved separately under `experiments/results/semantic_segmentation_comparison/`.
- Added `scripts/compare_semantic_chunking_segmenters.py` and updated `docs/semantic_segmentation_comparison.md` with the semantic results, timing definitions, examples, model revision status, and limitations. The original 0.5 threshold remains unchanged; no retrieval evaluation was performed.
- Added five deterministic tests for caller-supplied semantic segments, exact reconstruction validation, invalid segment values, and unchanged default metadata. Together with 17 paragraph-aware tests, these cover wrapped prose, headings, section labels, list/code blocks, punctuation, page transitions, invalid offsets, whitespace, and reconstruction.
- Added a narrow `.gitignore` rule for the new generated semantic comparison directory.
- Added a narrow ignore rule for generated semantic preview outputs.
- Added `sentence-transformers==5.2.0` and `requests==2.32.5` to the project requirements after checking Python 3.13 compatibility and verifying the runtime imports.

## Files created or modified for this milestone

- `src/ingestion/pdf_loader.py` - page-level PDF text extraction.
- `tests/test_pdf_loader.py` - tests for multiple pages, text-free pages, missing paths, and invalid PDF content.
- `requirements.txt` - records the verified direct dependency `PyMuPDF==2.0`.
- `src/preprocessing/text_cleaner.py` - conservative text-cleaning function.
- `tests/test_text_cleaner.py` - tests for text-cleaner behavior and preservation rules.
- `src/chunking/fixed_size.py` - configurable fixed-size character chunker.
- `tests/test_fixed_size.py` - fixed-size chunker tests.
- `src/chunking/recursive.py` - recursive separator-based chunker with overlap metadata.
- `tests/test_recursive.py` - recursive chunking tests and synthetic structural comparison.
- `src/chunking/semantic.py` - local sentence-embedding-based semantic chunker and metadata records.
- `tests/test_semantic.py` - semantic segmentation, token-limit splitting, fake-model, validation, size, preservation, and metadata tests.
- `scripts/preview_semantic.py` - reproducible local semantic preview pipeline; run on the manual.
- `scripts/compare_semantic_chunking_segmenters.py` - offline controlled semantic chunking comparison of both segmenters.
- `scripts/analyze_semantic_thresholds.py` - offline threshold-sensitivity diagnostic using one embedding pass.
- `docs/semantic_chunking_diagnostics.md` - real-document similarity, threshold, fragmentation, and next-step analysis.
- `src/chunking/semantic_segmentation.py` - separate page-aware paragraph segmentation variant.
- `tests/test_semantic_segmentation.py` - deterministic tests for the alternative segmenter.
- `scripts/compare_semantic_segmenters.py` - same-document segmentation comparison, with no model loading.
- `experiments/results/semantic_segmentation_comparison/` - ignored comparison JSON and per-variant chunk previews.
- `docs/semantic_segmentation_design.md` - reviewed rules and trade-offs for the alternative variant.
- `docs/semantic_segmentation_comparison.md` - measured real-document comparison and limitations.
- `tests/test_semantic_preview.py` - synthetic integration tests for output generation, revision metadata, whitespace-only input, overwrite/missing-source safeguards, and failed-write cleanup.
- `.gitignore` - excludes `experiments/results/semantic_preview/`.
- `requirements.txt` - pins Sentence Transformers and the Requests runtime dependency.
- `README.md` - reflects the implemented chunkers and outstanding research components.
- `scripts/preview_fixed_size.py` - runs extraction, per-page cleaning, and fixed-size chunking for the selected manual.
- `experiments/results/fixed_size_preview/chunks.txt` - ordered chunk text with headings and character counts.
- `experiments/results/fixed_size_preview/summary.json` - run configuration, page information, chunk statistics, and derived overlap statistics.
- `experiments/results/fixed_size_preview/chunk_metadata.json` - ordered chunk text and character counts.
- `docs/PROJECT_STATUS.md` - this progress record.

## Implementation and testing

- PDF ingestion, conservative text preprocessing, fixed-size, recursive, and semantic chunking are implemented.
- The complete suite was run with `.venv\Scripts\python.exe -m unittest discover -s tests -q`.
- All 114 tests passed: 40 existing PDF/preprocessing/fixed/recursive tests, 51 semantic chunker tests, six semantic preview integration tests, and 17 paragraph-aware segmentation tests.
- Sentence Transformers was installed in `.venv` at version 5.2.0 with CPU PyTorch 2.15.0, Transformers 5.22.1, NumPy 2.5.4, and Requests 2.32.5. Runtime imports were verified; the diagnostic loaded model weights from the existing local cache in offline mode, with no network download.
- An initial runtime import exposed that Sentence Transformers 5.2.0 did not declare `requests` in its installed dependency metadata although its import path uses it. The dependency is now explicitly pinned in `requirements.txt`.
- Semantic preview tests used a synthetic page and deterministic fake embeddings. They verified chunk text reconstruction, output statistics, reporting flags, missing-source handling, and refusal to overwrite existing output.
- `scripts/preview_semantic.py` was run on `computer_networks_lab_manual.pdf`; its saved summary reports 87 pages, 78,531 cleaned characters, and 1,599 chunks at threshold 0.5.
- The preview's `MODEL_REVISION` defaults to `None`, so it does not pin a repository revision. The offline diagnostic could not obtain a resolved commit hash from the loaded model configuration; the report records this as unavailable.
- The threshold diagnostic found that 1,598 of 1,832 adjacent pairs (87.23%) fall below 0.5. The tested threshold results and representative fragmentation causes are documented in `docs/semantic_chunking_diagnostics.md`; no default threshold change was made.
- The diagnostic confirmed that the cleaned text and segment counts match the saved preview and that the recalculated 0.5 chunk text and boundary labels are identical. Existing preview outputs were read only and were not modified.
- Semantic chunking uses a rule-based sentence-like segmenter, not a language-aware parser. It recognizes a small set of common abbreviations, decimals, closing punctuation, numbered procedure lines, and code-like indentation, but other abbreviations, unusual punctuation, and ambiguous code/prose formatting may still produce imperfect boundaries.
- Before encoding, each sentence-like span is token-counted using the loaded model tokenizer with truncation disabled. Oversized spans are sliced at whitespace where possible and otherwise at character boundaries; those exact slices are then passed to the encoder. The sequence-token ceiling prevents model truncation, while `maximum_chunk_size` independently limits final chunks by characters.
- Artificial token-safe pieces keep their original segment identity. The chunker does not use similarities between pieces of the same source segment to add semantic boundaries, because those boundaries were introduced only to respect the model input limit. Size-driven splits still apply independently.
- Token counts can change non-monotonically when a tokenizer re-tokenizes a longer character prefix. Prefix selection therefore uses a proportional estimate and verifies each candidate directly. It returns a fitting prefix, not necessarily the longest possible fitting prefix; in unusual tokenization cases this can create smaller embedding inputs than strictly necessary.
- Semantic similarity boundaries are heuristic and depend on the embedding model and threshold. No retrieval or answer-quality evaluation has been implemented.
- The synthetic structural comparison used the same 298-character input, 100-character maximum chunk size, and zero overlap for both methods. Fixed-size produced three chunks with two internal chunk ends outside paragraph or sentence boundaries; recursive produced four chunks with zero such internal ends.
- This comparison measures structural boundary alignment only and is not a retrieval-quality result.
- The preview script was run with `.venv\Scripts\python.exe -m scripts.preview_fixed_size`.
- Preview output verification confirmed that all 93 chunk records agree with their text, lengths, ordering, and summary statistics.
- The 87 extracted pages produced no pages with empty extracted text.
- The combined cleaned text was 78,531 characters; the 93 chunks averaged 992.81 characters, with a minimum of 331 and maximum of 1,000 characters.
- The chunks contain 92,331 characters in total. The derived repeated-character count was 13,800, calculated as total chunk characters minus combined cleaned text characters.
- The manual was processed for this exploratory preview; the generated statistics are not retrieval or quality evaluation results.
- No evaluation datasets or retrieval experiment results have been added.

## Qualitative analysis of the fixed-size baseline

The saved preview provides examples of structure being divided at character-based chunk boundaries:

- Chunk 42 ends with `Experiment-5 / Aim: To learn about Wi-fi`, while Chunk 43 begins with the continuation `ace 2 as well...`. The experiment heading and Aim are separated from the continuation of the title.
- Chunks 27 and 28 divide the DropTail and RED discussion at an awkward point. The boundary falls within the transition from the DropTail explanation to the RED explanation; the configured overlap repeats some text between the chunks.
- Chunks 67 and 68 split the Experiment 8 TCP flow-control procedure and question content, with procedure instructions continuing in the next chunk.

Fixed-size chunking uses character positions and does not understand document structure. Therefore it can split words, sentences, headings, and procedures. These observations describe the chunk boundaries only; retrieval evaluation has not been implemented, so they do not establish that fixed-size chunking has worse retrieval performance.

The preview also contains extracted-text formatting artifacts, including separated letters in figure labels and merged words. Those are extraction or source-text formatting issues, not errors introduced by the chunk-boundary algorithm. The examples above are qualitative observations, not measured retrieval results.

## Decisions

- Build the project incrementally, following the milestone order in `.github/copilot-instructions.md`.
- Use the already-installed PyMuPDF version, pinned as a direct dependency for reproducibility.
- Use Python's built-in `unittest` for these tests because `pytest` is not installed and no extra package was requested.
- Preserve every nonblank line exactly; normalize CRLF/CR line endings to LF, remove outer blank lines, and keep at most one blank line between content.
- Treat chunk size and overlap as character counts; advance each chunk start by `chunk_size - overlap` and stop when the final source character is covered.
- Recursive chunking tries paragraph breaks, line breaks, sentence endings, and word whitespace in order, then uses character splitting when no larger separator can keep a piece within the size limit. Adjacent pieces are greedily merged while they fit.
- Recursive overlap is a requested maximum. It chooses the earliest valid paragraph, sentence, or word boundary within the requested range, producing the largest natural-boundary overlap that does not exceed the maximum. If no such boundary exists, it uses exact character overlap. `RecursiveChunk.overlap_length` records the actual repeated character count.
- The overlap search begins no earlier than the previous chunk's start; tests verify that every recorded overlap exactly matches the previous chunk's suffix.
- Recursive boundary recognition uses simple regular expressions. The edge-case tests confirm text preservation for abbreviations, decimals, and closing quotation marks, but do not make sentence detection linguistically complete. For example, `Dr.` may be treated as a sentence ending; decimal punctuation is not split unless followed by whitespace, and punctuation before a closing quote is not recognized as a sentence boundary by the current sentence pattern.
- Semantic sentence segmentation is likewise heuristic and preserves input text exactly; it does not guarantee linguistically correct sentences. Size-driven splits prefer whitespace and fall back to character boundaries when needed.
- Semantic chunking embeds each sentence-like segment in batches, compares adjacent normalized vectors using cosine similarity, and places a semantic boundary when similarity is below the configured threshold. It adds no overlap; concatenating chunk text reconstructs the source exactly.
- The semantic preview configuration uses `sentence-transformers/all-MiniLM-L6-v2`, a 0.5 cosine-similarity threshold, a 1,000-character maximum, batch size 32, and CPU. These are exploratory settings, not research conclusions.
- Tests use fake embeddings and do not establish that the real model performs better or worse than another chunking strategy.
- Clean each extracted page separately and join page texts in order with one newline before chunking. Chunks may cross page boundaries; page-level provenance for individual chunks is not available.
- The preview script refuses to overwrite existing output files.
- Keep source documents and results out of the repository unless their inclusion is deliberately reviewed.

## Next recommended step

Review `experiments/results/controlled_four_manual/inferential_statistical_summary.md`
and its limitations before planning further annotation or evaluation. Do not
change queries, evidence labels, or configurations to favor a chunking strategy.
Any future token-window retrieval comparison should remain a separately
identified experiment; window-level retrieval has not yet been evaluated.
