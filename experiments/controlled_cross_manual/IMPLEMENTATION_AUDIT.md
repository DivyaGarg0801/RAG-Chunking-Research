# Chunking Implementation Audit

## Scope and preservation

This was a read-only audit of the existing code and saved run artifacts. No chunker, dataset, source artifact, embedding, mapping, ranking, metric, or existing report was changed. The new proposal files are isolated under `experiments/controlled_cross_manual/`.

The initial Git state was:

```text
## feature/is-lab-manual-chunking
 M docs/PROJECT_STATUS.md
A  experiments/run_bge_small_experiment.py
?? scripts/run_is_lab_milestone1.py
```

Those pre-existing changes were preserved. The audit was performed at `HEAD` `1fde931591e2505ba715338fa4f2b75ae7c5c769`. The Computer Networks statistics run is timestamped 2026-11-15, while the current preview implementation commit is dated 2026-11-17. Neither run records a source-code commit hash. Therefore, the current shared module paths are verifiable, but the exact historical code revision for either saved run is **NOT VERIFIED**.

## Current implementations

| Strategy | Current implementation and signature | Important internal behavior |
|---|---|---|
| Fixed-size | [`fixed_size_chunk`](../../src/chunking/fixed_size.py#L4): `fixed_size_chunk(text: str, chunk_size: int, overlap: int = 0) -> list[str]` | Character slicing with step `chunk_size - overlap`; no separator hierarchy or minimum size. The caller must report/undo overlap to reconstruct the source. |
| Recursive | [`recursive_chunk`](../../src/chunking/recursive.py#L109): `recursive_chunk(text: str, chunk_size: int, overlap: int = 0) -> list[RecursiveChunk]` | Uses `_split_recursively`, `_split_after_matches`, `_merge_pieces`, and `_find_overlap_start`. Separator order is blank-line, newline, sentence-ending whitespace, general whitespace, then character fallback. Overlap is a requested maximum and may begin at a natural boundary; the audited runs request zero. |
| Semantic | [`semantic_chunk`](../../src/chunking/semantic.py#L494): `semantic_chunk(text, chunk_size=1000, similarity_threshold=0.5, batch_size=32, model_name=DEFAULT_MODEL_NAME, device="cpu", model=None, input_segments=None, segmentation_approach=None) -> SemanticChunkingResult` | Calls [`segment_text`](../../src/chunking/semantic.py#L203) when `input_segments` is not supplied; token-limit splitting uses `_prepare_model_segments` and `_split_for_model_limit`; embeddings are L2-normalized and adjacent cosine similarities create semantic boundaries. Size boundaries use whitespace when possible and characters otherwise. No overlap. |
| Structure-based | [`structure_chunk`](../../src/chunking/structure.py#L228): `structure_chunk(text: str, max_chunk_size: int | None = None) -> list[StructureChunk]` | `_detect_heading` identifies conservative line-level headings; `_split_section_text` tries paragraph, then line, then character boundaries. `None` means no maximum. |
| Logical-unit | [`logical_unit_chunk`](../../src/chunking/logical.py#L660): `logical_unit_chunk(text, max_chunk_size=DEFAULT_MAX_CHUNK_SIZE, *, page_break_offsets=(), source_document=None) -> list[LogicalChunk]` | `_find_units` and `_parse_experiment_heading` identify experiment appearances; `_section_heading` and `_split_unit` split oversized units at subsection, paragraph, sentence, line, word, then character boundaries. Page-break offsets support page metadata; they do not themselves force chunk boundaries. |

`src/chunking/semantic_segmentation.py::segment_text_paragraph_aware` is an alternative segmenter used by comparison/diagnostic scripts. It is **not** called by `semantic_chunk` or the two audited primary runner patterns. The production semantic chunker calls `src/chunking/semantic.py::segment_text`.

## Source preprocessing and runner paths

The shared extraction implementation is [`create_extraction_artifact`](../../src/ingestion/extraction_artifact.py#L190), which extracts pages, calls [`clean_text`](../../src/preprocessing/text_cleaner.py#L4) on each page, and joins cleaned pages with one newline. The artifact loader and page/span mapping are in [`load_extraction_artifact`](../../src/ingestion/extraction_artifact.py#L263) and `PagePreservingText`.

### Computer Networks

- The selected source artifact is [`extracted_pages.json`](../../data/processed/extracted/extracted_pages.json).
- [`create_extraction_artifact.py`](../../scripts/create_extraction_artifact.py) creates that artifact from the PDF.
- The current strategy-specific entry points are [`preview_fixed_size.py`](../../scripts/preview_fixed_size.py), [`preview_recursive.py`](../../scripts/preview_recursive.py), [`preview_semantic.py`](../../scripts/preview_semantic.py), [`preview_structure.py`](../../scripts/preview_structure.py), and [`preview_logical.py`](../../scripts/preview_logical.py). They load the shared artifact and call the shared modules above.
- The saved combined run is `20261115T113239215880Z`. Its [`summary.json`](../results/chunk_statistics/20261115T113239215880Z/summary.json) records the configuration for each strategy. No retained common-runner file ties every output in this run to a single invocation.
- The saved structure configuration is `max_chunk_size: null`, with maximum observed chunk length 5,827. The current [`preview_structure.py`](../../scripts/preview_structure.py) passes 1,500 explicitly, and its source commit postdates the saved run. It is not evidence that the dated run used that preview entry point.

### IS Lab Manual

- The original extraction is [`extracted_pages.json`](../../data/processed/is_lab_manual/extracted_pages.json).
- The selected M3 source is [`source_verified_pages.json`](../../data/processed/is_lab_manual/source_verified_pages.json), not the original extraction.
- The pre-existing, untracked [`run_is_lab_milestone1.py`](../../scripts/run_is_lab_milestone1.py) creates/loads the original extraction and writes to `experiments/results/is_lab_manual/`. It does not read `source_verified_pages.json` and does not write `is_lab_manual_m3_source_verified`.
- The M3 run's [`chunk_statistics/summary.json`](../results/is_lab_manual_m3_source_verified/chunk_statistics/summary.json) records the five argument configurations, but no retained M3 runner was found that consumes the source-verified artifact and writes that run directory. The actual M3 entry point and exact code revision are **NOT VERIFIED**.
- The M1 runner uses the same five current chunking modules and sets 1,000/150 fixed-size, 1,000/0 recursive, 1,000/.5/32/CPU semantic, 1,500 structure, and 1,500 logical-unit. These values match the M3 saved metadata; that does not prove that the M1 runner generated M3.

## Current runner arguments versus saved run metadata

| Strategy | Computer Networks saved run | IS M3 saved run | Run-time entry point status |
|---|---|---|---|
| Fixed-size | 1,000 characters, overlap 150 | 1,000 characters, overlap 150 | Values are in both run records. Current preview and IS M1 runner pass them explicitly. |
| Recursive | 1,000 characters, overlap 0 | 1,000 characters, overlap 0; hierarchy is recorded | Values are in both run records. Current preview and IS M1 runner pass them explicitly. |
| Semantic | 1,000 max, cosine threshold .5, batch 32, CPU, all-MiniLM-L6-v2; line/sentence segmenter recorded | Same values and `rule_based_line_and_sentence_v1` | Same current function. Model revision is not pinned in CN metadata and is absent from IS M3 metadata. Exact weights are **NOT VERIFIED**. |
| Structure-based | `max_chunk_size: null`; unbounded | Maximum 1,500 | **DIFFERENT**. CN run metadata explicitly records the API default; IS records the cap. |
| Logical-unit | Maximum 1,500; 86 page-break offsets | Maximum 1,500; the selected source has 50 page-break offsets | Same parameter; page counts/offsets differ with each document. |

## Findings

1. The repository currently has one shared implementation module for each strategy, and both sets of current runner code import those modules. No distinct Computer Networks-only or IS-only chunking algorithm was found.
2. The historical runs do not include code commit hashes, and the IS M3 producer is not present. Consequently, "same exact implementation revision was executed for both runs" is **NOT VERIFIED**.
3. Structure-based chunking has a verified parameter difference: unbounded for Computer Networks and capped at 1,500 for IS. The current API default is `None`; the preview script explicitly supplies 1,500.
4. The selected source texts differ by design and by manual source repair. IS M3 uses 43,652 characters, including manually transcribed evidence-only excerpts, rather than the 42,423-character original extraction.
5. The Computer Networks recursive chunk JSON omits `chunk_index`; list position and source spans are used. The IS chunk JSON includes sequential `chunk_index`. This is a serialized metadata difference, not evidence of a different recursive algorithm.
6. The Computer Networks fixed, recursive, semantic, and structure chunk records do not persist `source_page_numbers`; their page provenance can be derived from the verified extraction artifact. All five IS M3 chunk files persist page lists.
7. All chunks reconstruct their selected source exactly when the configured fixed-size overlap is handled correctly. Evidence offsets, evidence text under the existing whitespace normalization, page references, mapped chunk spans, embedding text, ranking positions, and run IDs were checked. Details are in [`SOURCE_TEXT_INTEGRITY_AUDIT.md`](./SOURCE_TEXT_INTEGRITY_AUDIT.md).

## Conclusion

The current source code can support a shared, controlled run, but the historical retrieval comparison is not fully controlled: its structure-based cap differs, source text versions differ, run-time code revisions are not recorded, and the IS M3 producer is absent. Use the proposed explicit shared configuration and provenance gates before any rerun. No rerun was performed.
