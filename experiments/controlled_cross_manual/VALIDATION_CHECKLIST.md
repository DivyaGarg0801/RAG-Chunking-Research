# Controlled Experiment Validation Checklist

This is a pre-run gate. A checked audit finding does not authorize a controlled rerun. The full gate remains **BLOCKED** until every required item is satisfied for newly generated isolated outputs.

## Implementation and configuration

- [x] Current source tree has one shared Python implementation module for each of the five strategies.
- [ ] Record and verify the exact Git commit and source-file hashes used by both runs; historical run revisions are not recorded.
- [ ] Both manuals call the same future common runner and the same function for each strategy.
- [x] Proposed shared values are explicit in `config/standardized_chunking_config.json`.
- [ ] Runner passes every setting explicitly and rejects missing or unexpected settings.
- [x] Recursive separator hierarchy is shared in the current implementation.
- [x] Semantic uses the same current `semantic.py::segment_text` implementation in the primary runner pattern.
- [ ] Pin and record one immutable semantic model revision and matching package versions for both manuals.
- [ ] No strategy has an unbounded chunk-size setting. Existing CN structure output fails this condition; proposed setting is 1,500.

## Source and annotation integrity

- [x] Selected source artifacts are identified and content hashes recorded in the proposal.
- [x] Existing chunks reconstruct the selected source text exactly when overlap is handled correctly.
- [x] Existing IS evidence mappings align with the source-verified artifact, not the original 42,423-character extraction.
- [x] Existing evidence passages match source under the project's established whitespace normalization.
- [x] Existing mapping page references and relevant chunk source spans were checked.
- [ ] New run manifests record source file hash, joined-text hash, page count, preprocessing policy, and page separator at every stage.
- [ ] Preserve the IS manual transcriptions as explicit source provenance; add a reviewed edit manifest before public release.

## Chunk records and provenance

- [x] All existing chunk records are in source order and the full source is covered.
- [ ] Persist unique sequential chunk IDs for every strategy. Existing CN recursive JSON lacks `chunk_index`.
- [ ] Persist valid source page numbers for every chunk. Existing CN fixed/recursive/semantic/structure JSONs omit page lists.
- [ ] Verify chunk IDs are exactly `1..N`, unique, and in order.
- [ ] Verify every page reference is ordered, unique, and in range.
- [ ] Enforce maximum lengths: fixed/recursive/semantic <= 1,000; structure/logical-unit <= 1,500.
- [ ] Record statistics using one definition, including empty chunks, median, population standard deviation, and total chunk characters.

## Evidence and output safety

- [x] Existing evidence offsets and mappings are internally consistent with the currently selected source artifacts.
- [ ] Rebuild controlled-run mappings only in the new run namespace and verify offsets against each exact run source.
- [ ] Verify every mapping's evidence normalization, page, chunk offsets, and source hash.
- [ ] Use a new run ID, confirm it does not exist, and create directories/files exclusively.
- [ ] Confirm no existing experiment output is opened for writing or replaced.
- [ ] Stop before embeddings/retrieval unless a later explicit authorization is received.

## Current readiness

**BLOCKED.** The current evidence confirms the main existing artifacts' content alignment, but the old Computer Networks structure run is unbounded, the IS M3 producer and historical code revision are unverified, the semantic model revision is not pinned, and the Computer Networks recursive/page-provenance metadata gaps must be addressed in the new isolated run.
