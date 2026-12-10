# Controlled Cross-Manual Experiment Plan

## Status

Plan only. No chunking, embedding, mapping, retrieval, or metric computation was run for a new controlled experiment. Existing output directories remain untouched. This plan requires explicit approval before implementation or execution.

## 1. Shared configuration

Use the explicit, machine-readable settings in [`config/standardized_chunking_config.json`](./config/standardized_chunking_config.json). In particular, both manuals must use the structure-based 1,500-character cap. Do not rely on the current `structure_chunk()` default, which is `None`.

Use the shared `clean_text` page policy and one newline between pages. Do not replace the IS source-verified artifact with the original 42,423-character extraction: the current approved M3 evidence mappings are aligned to the source-verified 43,652-character version. Record the manually transcribed evidence-only pages as a limitation.

## 2. Shared implementations

One future runner must import the same function for each manual:

| Strategy | Shared callable |
|---|---|
| Fixed-size | `src.chunking.fixed_size.fixed_size_chunk` |
| Recursive | `src.chunking.recursive.recursive_chunk` |
| Semantic | `src.chunking.semantic.semantic_chunk` |
| Structure-based | `src.chunking.structure.structure_chunk` |
| Logical-unit | `src.chunking.logical.logical_unit_chunk` |

The runner is not created in this task. It must explicitly pass the standardized parameters rather than relying on per-manual defaults or separate adapters that change behavior.

## 3. Source text and provenance

Read-only verified inputs:

| Manual | Artifact | Text hash |
|---|---|---|
| Computer Networks | `data/processed/extracted/extracted_pages.json` | `ed166f1a01ca3d4b051cd99c62b69250bacf1ab5dadd23c4a5c9a02ec3d0f52` |
| IS Lab Manual | `data/processed/is_lab_manual/source_verified_pages.json` | `d6b3a928b2d9c7fbfefc6b3e8860f7212601208ff67ea4250cfd2fd5c145d3ff` |

Before any run, load each artifact with `load_extraction_artifact`, recompute its joined-text hash, confirm its page count and text length, and refuse to proceed if the expected hash differs. Record the current Git commit and hashes of all chunker modules. Re-evaluate the evidence offsets against exactly those source versions with the project's whitespace-normalized evidence rule.

## 4. Proposed procedure

1. Select a new unique run identifier and verify that the final output path does not exist.
2. Load both source artifacts read-only and record path, file hash, joined-text hash, page count, character count, and page-break offsets.
3. For each manual, call each shared chunker using the exact same configuration in the JSON file.
4. Persist every chunk in source order with a unique sequential `chunk_index`, text, character count, strategy metadata, source-document identifier, source page numbers, and relevant logical/heading fields.
5. Validate each chunk list against its source. For fixed-size, supply the known overlap vector `[0, 150, ...]`; for recursive, use each returned `overlap_length`; all other strategies must use zero overlap.
6. Save per-strategy chunk JSON and a run manifest only after that strategy's reconstruction, size, metadata, ID, and page validation succeeds.
7. Generate per-strategy statistics using one definition: `len(text)` in Unicode code points; record count, mean, median, min, max, population standard deviation, empty chunks, sum of chunk text characters, configured max, and time.
8. Validate existing approved evidence datasets independently against the corresponding selected source artifact. Recreate mappings only in the new controlled-run output namespace, never over the historical files.
9. Confirm every mapping's `[start_offset, end_offset)` source slice matches evidence under the existing whitespace normalization, the extraction page reference agrees, and every mapped chunk span reproduces the saved chunk text.
10. Stop after chunk generation/statistics and evidence mapping validation unless a later explicit approval authorizes embeddings and retrieval.

## 5. Reconstruction and source checks

- Fixed-size: verify each chunk against exact source slices with 150-character repeated prefixes after the first chunk; removing repeated prefixes must reconstruct the source.
- Recursive: use the chunker's returned overlap lengths and `PagePreservingText.chunk_spans_for_chunks`.
- Semantic, structure, and logical-unit: concatenation of ordered chunk text must equal the selected source text exactly.
- All strategies: no dropped, duplicated, reordered, or rewritten characters; chunk indices must be exactly `1..N`; IDs must be unique; page references must be ordered, unique, and in range.
- Maximum lengths: fixed/recursive/semantic at most 1,000; structure/logical-unit at most 1,500.
- Check that embedding text, if authorized later, equals the exact chunk text and that all downstream output manifests carry the source hash and run ID.

## 6. Expected output namespace

This is a plan only; the directory below was not created.

```text
experiments/results/controlled_cross_manual/<unique_run_id>/
  run_manifest.json
  sources/
    computer_networks_source_reference.json
    is_lab_manual_source_reference.json
  chunks/
    computer_networks/
      fixed_size_chunks.json
      recursive_chunks.json
      semantic_chunks.json
      structure_chunks.json
      logical_unit_chunks.json
    is_lab_manual/
      fixed_size_chunks.json
      recursive_chunks.json
      semantic_chunks.json
      structure_chunks.json
      logical_unit_chunks.json
  statistics/
    computer_networks/
      summary.json
      comparison.csv
    is_lab_manual/
      summary.json
      comparison.csv
  validation/
    source_and_reconstruction.json
    evidence_mapping_validation.json
  evidence_mapping/
    computer_networks/
      <strategy>_evidence_mapping.json
    is_lab_manual/
      <strategy>_evidence_mapping.json
```

Embeddings, rankings, or metrics should only be added in a later approved milestone and must use distinct subfolders beneath the same unique run.

## 7. Prevent overwrites

Do not write to either existing manual result directory. At runtime, construct a fresh ID from UTC time plus a short source-hash prefix, check the exact destination with `Path.exists()`, and create the run directory with `exist_ok=False`. If it already exists, abort and require a new ID; never use `--force`, replace files, or delete an old run. Use exclusive file creation (`open("x")`) and preserve partial-run failure details rather than silently reusing paths.

## 8. Current known blockers

- The historical Computer Networks structure run was unbounded; it is not a fair comparison with the capped IS structure run.
- No historical run stores the executing code commit; the IS M3 producer is missing from the source tree.
- The current IS M3 source is manually augmented and does not have a persisted transcription audit log.
- The exact semantic model revision is not pinned.
- Computer Networks recursive chunk records have no explicit chunk ID, and four Computer Networks strategy files omit persisted page lists.

Resolve these as reproducibility/provenance requirements in the controlled runner and run manifest. Do not alter historical artifacts.
