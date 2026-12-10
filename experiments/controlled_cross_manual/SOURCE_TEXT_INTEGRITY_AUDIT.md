# Source-Text Integrity Audit

## Source artifacts and hashes

Hashes below were calculated read-only during this audit. `text_sha256` hashes the exact `PagePreservingText.text` joined with the repository's newline page separator. File hashes cover the serialized JSON artifact.

| Manual/source version | Artifact | Pages | Joined characters | Text SHA-256 | Artifact SHA-256 |
|---|---|---:|---:|---|---|
| Computer Networks run source | [`extracted_pages.json`](../../data/processed/extracted/extracted_pages.json) | 87 | 78,531 | `ed166f1a01ca3d4b051cd99c62b69250bacf1fab5dadd23c4a5c9a02ec3d0f52` | `c0e85d2657dd11b2612e2dac1fcb7b46ddcbd07684d018acbb4d033ca6c187ab` |
| IS original extraction | [`extracted_pages.json`](../../data/processed/is_lab_manual/extracted_pages.json) | 51 | 42,423 | `7f9614246d1cce8ade0f8b522e2069f96abe0445307a4e1abf59d9da5b4a3193` | `5feea5c7eb0bac4e498d748673e5c775b8409ced02344549f75f8dcfffce66d7` |
| IS source-verified M3 source | [`source_verified_pages.json`](../../data/processed/is_lab_manual/source_verified_pages.json) | 51 | 43,652 | `d6b3a928b2d9c7fbfefc6b3e8860f7212601208ff67ea4250cfd2fd5c145d3ff` | `bc5e11c2f75d607ea76d43f21adc3eb7165f1c165dd8c77ef8b90ce145407ad3` |

The Computer Networks run summary records PDF SHA-256 `0cc14569aeb7be478d80ed048ba25d5845a2dc0c3432e5b2fe4fc559d5de0126`; the current PDF hash matched. The IS PDF hash calculated during the audit is `b88aa1819ca7726ec5e79fa823bd2d36b7a24cb58494027bf71be6b573d05bec`, but the IS M3 summary does not store a PDF hash.

## Which text each saved run used

### Computer Networks

The run `20261115T113239215880Z` records 87 pages, 78,531 characters, and text hash `ed166...`. This exactly matches the current Computer Networks extraction artifact and the source reconstruction of all five saved chunk files. The selected source version is therefore verified by content. The run did not retain the executing code commit hash or one common runner invocation.

### IS Lab Manual

The M3 run `is_lab_manual_m3_source_verified` records 51 pages and 43,652 characters. All five chunk files reconstruct [`source_verified_pages.json`](../../data/processed/is_lab_manual/source_verified_pages.json) exactly; they do not reconstruct the 42,423-character original extraction. The selected source text is verified by content.

Page-by-page comparison found changes only on extraction pages 24, 28, and 32:

| Extraction page | Original chars | Source-verified chars | Net change |
|---:|---:|---:|---:|
| 24 | 42 | 322 | +280 |
| 28 | 25 | 495 | +470 |
| 32 | 42 | 521 | +479 |
| **Total** |  |  | **+1,229** |

These are manually transcribed evidence-only excerpts, not full-page OCR replacements. The source-verified JSON contains no edit manifest that records the transcribed text's provenance or the editing process. Preserve this limitation in any publication.

The pre-existing [`run_is_lab_milestone1.py`](../../scripts/run_is_lab_milestone1.py) points to the 42,423-character original extraction and writes to `experiments/results/is_lab_manual/`. It is not the producer for the source-verified M3 run. The exact M3 runner is **NOT VERIFIED**.

## Chunk-to-source checks

The audit used the existing page-preserving span logic. Fixed-size chunks used the saved 150-character overlap for every chunk after the first; recursive chunks used their recorded `overlap_length`; other strategies used zero overlap.

| Run | Strategy | Chunks | Source reconstruction | Saved page metadata |
|---|---|---:|---|---|
| Computer Networks | Fixed-size | 93 | PASS | Not persisted in chunk JSON |
| Computer Networks | Recursive | 98 | PASS | Not persisted in chunk JSON |
| Computer Networks | Semantic | 1,599 | PASS | Not persisted in chunk JSON |
| Computer Networks | Structure-based | 51 | PASS | Not persisted in chunk JSON |
| Computer Networks | Logical-unit | 70 | PASS | Persisted |
| IS M3 | Fixed-size | 52 | PASS | Persisted |
| IS M3 | Recursive | 56 | PASS | Persisted |
| IS M3 | Semantic | 974 | PASS | Persisted |
| IS M3 | Structure-based | 70 | PASS | Persisted |
| IS M3 | Logical-unit | 34 | PASS | Persisted |

All persisted chunk page numbers were within the source artifact's page range. Computer Networks page numbers can be derived exactly from the extraction artifact and chunk offsets, but four strategies do not store them in their chunk JSON. The CN recursive records also omit `chunk_index`; their stable position is the JSON list order. The IS M3 records store sequential chunk indices and source pages for all five strategies.

## Evidence mapping, embeddings, ranking, and metric checks

The mapping files use half-open offsets `[start_offset, end_offset)`. Evidence annotations are compared under the existing whitespace normalization (`re.sub(r"\s+", " ", text).strip()`); literal equality is not expected because source line breaks can collapse to spaces in annotation text.

| Check | Computer Networks | IS M3 |
|---|---:|---:|
| Questions / evidence passages | 20 / 26 | 20 / 24 |
| Evidence text matches selected source after whitespace normalization | 26/26 | 24/24 |
| Evidence page references match source extraction pages | 26/26 | 24/24 |
| Mapped chunk spans match exact chunk text at recorded offsets | 0 errors | 0 errors |
| Embedding chunk text equals its chunk JSON text, all strategies | PASS | PASS |
| Retrieval ranking positions within each strategy's chunk count | PASS | PASS |
| Run IDs consistent among chunk, mapping summary, rankings, and metrics | PASS | PASS |

The IS mapping contents match [`is_questions_final_with_line_numbers.json`](../../data/processed/is_lab_manual/evaluation/is_questions_final_with_line_numbers.json): 20 questions, 24 evidence passages, and all page/line annotations match. Its metadata still says `annotation_status: draft`; this audit did not edit it.

The CN mapping producer, [`generate_evidence_mapping.py`](../../experiments/generate_evidence_mapping.py), is hard-coded to the CN extraction, dataset, and run ID. No corresponding retained IS M3 mapping or retrieval runner was found. Consequently, the saved IS output contents have been validated against the source, but the exact production invocation is not reproducible from the current source tree alone.

## Provenance gaps and likely consequences

1. The IS M3 chunk summary does not include the source text hash, and the IS mapping/embedding/ranking files do not bind themselves to a source-artifact hash. The current selected artifact was verified by full chunk reconstruction and evidence offset checks, but future runs should record the source hash in every stage manifest.
2. Neither historical chunk run records a source-code commit hash. The CN run timestamp predates the current preview commit; the exact historical implementation revision is not independently recoverable from the outputs.
3. The IS source-verified text has no in-file change log. The 1,229-character net increase is localized to pages 24, 28, and 32, but the artifact alone cannot prove who transcribed it or the exact transcript review process.
4. Exact semantic model weights are not pinned: CN records requested/resolved model revision as null, and IS M3 records the model name but no revision or package versions. The model alias matches; exact weights/runtime equivalence is **NOT VERIFIED**.
5. The CN structure run is unbounded while the IS run is capped at 1,500. Both files reconstruct their respective sources, but the differing segmentation changes context size and chunk count; direct performance attribution to manual structure is not valid.

No artifact was regenerated, repaired, or overwritten during this audit.
