# Configuration Comparison

## Classification meanings

- **IDENTICAL**: same algorithmic rule or saved parameter for both runs.
- **DIFFERENT**: an observed parameter, preprocessing input/version, or serialized behavior differs.
- **DOCUMENT-DEPENDENT**: the same rule is applied, but its detected boundaries/content naturally depend on the manual.
- **NOT VERIFIED**: the saved artifacts do not establish the fact requested.
- **NOT APPLICABLE**: the property is not used by that strategy.

Values below distinguish current source behavior from saved run configuration. Exact IS M3 producer code and both historical source revisions are not retained, so configuration metadata is not treated as proof of the precise past invocation.

## Run settings by strategy

### Fixed-size

| Property | Computer Networks | IS Lab Manual M3 | Identical? |
|---|---|---|---|
| Python implementation | [`fixed_size_chunk`](../../src/chunking/fixed_size.py#L4) | Same shared module/function in current runner | IDENTICAL (current source); historical revision NOT VERIFIED |
| Function arguments | `chunk_size=1000`, `overlap=150` in saved summary | `chunk_size=1000`, `overlap=150` in saved summary | IDENTICAL |
| Defaults | `overlap=0`; size is required | Same | IDENTICAL |
| Preprocessing | Cleaned page text joined with `\n`, 78,531 chars | Source-verified cleaned page text joined with `\n`, 43,652 chars | DIFFERENT source content/version |
| Boundary logic | Exact character slices; step is size minus overlap | Same current function | IDENTICAL algorithm |
| Separator hierarchy | None | None | NOT APPLICABLE |
| Overlap | 150 | 150 | IDENTICAL |
| Maximum/minimum size | Max 1,000; no minimum configured | Max 1,000; no minimum configured | IDENTICAL |
| Sentence segmentation | None | None | NOT APPLICABLE |
| Heading detection | None | None | NOT APPLICABLE |
| Page-break treatment | `\n` is ordinary source text; chunks may cross pages | Same; page list is persisted | IDENTICAL algorithm; metadata persistence DIFFERENT |
| Dependencies/model | Python only | Python only | NOT APPLICABLE |

### Recursive

| Property | Computer Networks | IS Lab Manual M3 | Identical? |
|---|---|---|---|
| Python implementation | [`recursive_chunk`](../../src/chunking/recursive.py#L109) | Same shared module/function in current runner | IDENTICAL (current source); historical revision NOT VERIFIED |
| Function arguments | `chunk_size=1000`, `overlap=0` | Same | IDENTICAL |
| Defaults | `overlap=0`; size is required | Same | IDENTICAL |
| Preprocessing | Cleaned page text joined with `\n`, 78,531 chars | Source-verified cleaned page text joined with `\n`, 43,652 chars | DIFFERENT source content/version |
| Boundary logic | Recursive split, then greedily merge pieces that fit | Same current function | IDENTICAL algorithm |
| Separator hierarchy | Blank line, newline, sentence whitespace, whitespace, character fallback | Same order; labels also appear in M3 config | IDENTICAL |
| Overlap | 0 | 0 | IDENTICAL |
| Maximum/minimum size | Maximum 1,000; no minimum configured | Maximum 1,000; no minimum configured | IDENTICAL |
| Sentence segmentation | Regex separator `(?<=[.!?])\s+`; not a separate sentence-model stage | Same | IDENTICAL |
| Heading detection | None | None | NOT APPLICABLE |
| Page-break treatment | Page separator is an ordinary newline boundary; it is not a hard page fence | Same; page metadata is persisted in IS | IDENTICAL algorithm; metadata persistence DIFFERENT |
| Dependencies/model | Python standard library | Python standard library | IDENTICAL |
| Serialized chunk ID | `chunk_index` absent; list order is used | Sequential `chunk_index` is present | DIFFERENT output metadata |

### Semantic

| Property | Computer Networks | IS Lab Manual M3 | Identical? |
|---|---|---|---|
| Python implementation | [`semantic_chunk`](../../src/chunking/semantic.py#L494) and internal [`segment_text`](../../src/chunking/semantic.py#L203) | Same current function/segmenter | IDENTICAL (current source); historical revision NOT VERIFIED |
| Function arguments | Size 1,000; threshold .5; batch 32; CPU; all-MiniLM-L6-v2 | Same values | IDENTICAL recorded settings |
| Defaults | 1,000, .5, 32, all-MiniLM-L6-v2, CPU | Same values in current module | IDENTICAL |
| Preprocessing | Shared cleaned page artifact, 78,531 chars | Source-verified cleaned page artifact, 43,652 chars | DIFFERENT source content/version |
| Boundary logic | Boundary when adjacent normalized embeddings have cosine similarity below .5, or when size requires a split | Same saved rule | IDENTICAL recorded rule |
| Separator hierarchy | Not recursive; uses line/sentence segmentation | Same | NOT APPLICABLE |
| Overlap | 0 | 0 | IDENTICAL |
| Maximum/minimum size | Maximum 1,000; no minimum configured | Maximum 1,000; no minimum configured | IDENTICAL |
| Sentence segmentation | `rule_based_line_and_sentence_v1` | Same label in M3 summary | IDENTICAL recorded label; run-time code revision NOT VERIFIED |
| Heading detection | None | None | NOT APPLICABLE |
| Page-break treatment | Page separator is a newline; it affects line segmentation but is not a hard chunk boundary | Same | IDENTICAL algorithm; page metadata persistence DIFFERENT |
| Dependencies/model | Sentence Transformers and NumPy; model name recorded; model revision unresolved/null | Same model name and settings; no immutable revision recorded | NOT VERIFIED for exact model weights/package versions |

The alternative [`semantic_segmentation.py`](../../src/chunking/semantic_segmentation.py) segmenter is used by segmenter-comparison scripts, not by the primary `semantic_chunk` call.

### Structure-based

| Property | Computer Networks | IS Lab Manual M3 | Identical? |
|---|---|---|---|
| Python implementation | [`structure_chunk`](../../src/chunking/structure.py#L228) | Same shared module/function in current runner | IDENTICAL (current source); historical revision NOT VERIFIED |
| Function arguments | Saved run records `max_chunk_size=None` (API default) | Saved run records `max_chunk_size=1500` | DIFFERENT |
| Defaults | `max_chunk_size=None` means unbounded | Same API default exists, but M3 records an explicit cap | DIFFERENT actual setting |
| Preprocessing | Cleaned page text, 78,531 chars | Source-verified cleaned page text, 43,652 chars | DIFFERENT source content/version |
| Boundary logic | Heading-led sections; no size split when max is `None` | Heading-led sections with paragraph/line/character size splitting | DIFFERENT due to max setting |
| Separator hierarchy | Heading lines define sections; paragraph, line, then character fallback when capped | Same current code | IDENTICAL implementation; setting differs |
| Overlap | 0 | 0 | IDENTICAL |
| Maximum/minimum size | Unbounded; observed maximum 5,827; no minimum | Maximum 1,500; observed maximum 1,488; no minimum | DIFFERENT |
| Sentence segmentation | None | None | NOT APPLICABLE |
| Heading detection | Current shared `_detect_heading`, conservative line-based | Same current shared detector | IDENTICAL implementation; actual headings DOCUMENT-DEPENDENT |
| Page-break treatment | Newline-delimited text; no page-aware chunk fence | Same | IDENTICAL algorithm; page metadata persistence DIFFERENT |
| Dependencies/model | Python standard library | Python standard library | IDENTICAL |

The saved Computer Networks run is explicitly unbounded. The current [`preview_structure.py`](../../scripts/preview_structure.py) uses 1,500, but that file's recorded commit date is 2026-11-17, after the 2026-11-15 run. The existing run is therefore not a capped structure-based comparison.

### Logical-unit

| Property | Computer Networks | IS Lab Manual M3 | Identical? |
|---|---|---|---|
| Python implementation | [`logical_unit_chunk`](../../src/chunking/logical.py#L660) | Same shared module/function in current runner | IDENTICAL (current source); historical revision NOT VERIFIED |
| Function arguments | Maximum 1,500; 86 page-break offsets; source document name supplied | Maximum 1,500; 50 page-break offsets; source document name supplied | IDENTICAL algorithm/settings; document metadata differs |
| Defaults | Maximum 1,500; no overlap setting in function | Same | IDENTICAL |
| Preprocessing | Cleaned page text, 78,531 chars | Source-verified cleaned page text, 43,652 chars | DIFFERENT source content/version |
| Boundary logic | Experiment appearances form logical units; oversized units split at meaningful boundaries | Same current function | IDENTICAL algorithm; detected units DOCUMENT-DEPENDENT |
| Separator hierarchy | Not recursive | Not recursive | NOT APPLICABLE |
| Overlap | 0 | 0 | IDENTICAL |
| Maximum/minimum size | Maximum 1,500; no minimum configured | Maximum 1,500; no minimum configured | IDENTICAL |
| Sentence segmentation | Conservative sentence-boundary helper is used only when an oversized unit must split | Same | IDENTICAL implementation |
| Heading detection | `_parse_experiment_heading` and `_section_heading` | Same current parser | IDENTICAL implementation; matches DOCUMENT-DEPENDENT |
| Page-break treatment | Offsets support page-number metadata, not automatic splitting | Same | IDENTICAL algorithm; page lists persisted in both |
| Dependencies/model | Python standard library | Python standard library | IDENTICAL |

## Cross-strategy property matrix

| Property | Computer Networks | IS Lab Manual M3 | Classification |
|---|---|---|---|
| Python implementation | Shared current modules in `src/chunking/` | Same shared current modules | IDENTICAL current source; historical run revision NOT VERIFIED |
| Function called | Five functions listed above | Same five functions according to current M1 runner and saved M3 metadata | IDENTICAL current API; M3 producer invocation NOT VERIFIED |
| Function arguments | Same except structure max is `None` | Same except structure max is 1,500 | DIFFERENT |
| Default parameters | Current module defaults are shared; structure default is unbounded | M3 explicitly supplies the 1,500 structure cap | DIFFERENT effective structure configuration |
| Preprocessing | 87-page, 78,531-character cleaned artifact | 51-page, 43,652-character source-verified artifact with transcriptions | DIFFERENT source version |
| Boundary logic | Shared code; data-dependent detected boundaries | Shared code; data-dependent detected boundaries | IDENTICAL implementation / DOCUMENT-DEPENDENT boundaries |
| Separator hierarchy | Recursive strategy uses shared hierarchy | Same hierarchy | IDENTICAL |
| Overlap | Fixed 150; recursive 0; other strategies 0 | Same | IDENTICAL |
| Maximum chunk size | 1,000 / 1,000 / 1,000 / **unbounded** / 1,500 | 1,000 / 1,000 / 1,000 / **1,500** / 1,500 | DIFFERENT for structure |
| Sentence segmentation | Semantic uses `semantic.py::segment_text` | Same recorded method label | IDENTICAL current source; historical revision NOT VERIFIED |
| Heading detection | Structure/logical shared parsers | Same current parsers | IDENTICAL implementation; detected headings DOCUMENT-DEPENDENT |
| Page-break treatment | Newline joined text; no universal hard page split | Same | IDENTICAL algorithm; stored per-chunk provenance DIFFERENT |
| Dependencies/model | Semantic model name same; runtime versions recorded for CN | Semantic model name same; M3 runtime versions/model revision not recorded | NOT VERIFIED for exact versions/weights |

## Proposed shared settings

The proposal sets every value explicitly, including `structure.max_chunk_size=1500`, and is stored in [`standardized_chunking_config.json`](./config/standardized_chunking_config.json). It is not connected to any existing runner.
