"""Create sanitized, publication-safe artifacts for the authoritative baseline run."""

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261115T113239215880Z"
EXPERIMENT_RESULTS = PROJECT_ROOT / "experiments" / "results"
OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "baseline_20261115"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def main() -> None:
    if OUTPUT_DIRECTORY.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing directory: {OUTPUT_DIRECTORY}"
        )

    chunk_path = (
        EXPERIMENT_RESULTS
        / "chunk_statistics"
        / RUN_ID
        / "summary.json"
    )
    mapping_path = (
        EXPERIMENT_RESULTS
        / "evidence_mapping"
        / RUN_ID
        / "summary.json"
    )
    coverage_path = (
        EXPERIMENT_RESULTS
        / "evidence_coverage"
        / RUN_ID
        / "evidence_coverage_summary.json"
    )
    retrieval_path = (
        EXPERIMENT_RESULTS
        / "retrieval"
        / RUN_ID
        / "retrieval_metrics.json"
    )
    coverage_dcg_path = (
        EXPERIMENT_RESULTS
        / "retrieval_metric_audit"
        / RUN_ID
        / "coverage_aware_metrics.json"
    )

    chunk_data = load_json(chunk_path)
    mapping_data = load_json(mapping_path)
    coverage_data = load_json(coverage_path)
    retrieval_data = load_json(retrieval_path)
    coverage_dcg_data = load_json(coverage_dcg_path)

    if chunk_data["run_id"] != RUN_ID:
        raise ValueError("Chunk-statistics run ID mismatch")
    if mapping_data["run_id"] != RUN_ID:
        raise ValueError("Evidence-mapping run ID mismatch")
    if coverage_data["run_id"] != RUN_ID:
        raise ValueError("Evidence-coverage run ID mismatch")
    if retrieval_data["run_id"] != RUN_ID:
        raise ValueError("Retrieval-metrics run ID mismatch")
    if coverage_dcg_data["run_id"] != RUN_ID:
        raise ValueError("Coverage-aware-metrics run ID mismatch")

    OUTPUT_DIRECTORY.mkdir(parents=True)

    write_json(OUTPUT_DIRECTORY / "chunk_statistics.json", chunk_data)

    mapping_public = {
        "run_id": mapping_data["run_id"],
        "source_document": mapping_data["source_document"],
        "dataset_name": mapping_data["dataset_name"],
        "dataset_version": mapping_data["dataset_version"],
        "annotation_status": mapping_data["annotation_status"],
        "total_questions": mapping_data["total_questions"],
        "total_evidence_passages": mapping_data["total_evidence_passages"],
        "validated_evidence_passages": (
            mapping_data["validated_evidence_passages"]
        ),
        "failed_evidence_passages": (
            mapping_data["failed_evidence_passages"]
        ),
        "strategies": mapping_data["strategies"],
        "metric_definition": {
            "evidence_passage": (
                "A manually reviewed source passage associated with a question."
            ),
            "mapping_status": (
                "Each passage must map to exact source offsets and at least "
                "one source-preserving chunk."
            ),
        },
    }
    write_json(
        OUTPUT_DIRECTORY / "evidence_mapping_summary.json",
        mapping_public,
    )

    coverage_public = dict(coverage_data)
    coverage_public["metric_definitions"] = {
        "union_evidence_coverage": (
            "Unique evidence characters covered by all matching chunks "
            "for that passage."
        ),
        "single_chunk_containment": (
            "Whether one matching chunk contains the complete evidence passage."
        ),
        "fully_covered_passage": (
            "Whether the union of matching chunks covers 100 percent "
            "of the evidence passage."
        ),
    }
    write_json(
        OUTPUT_DIRECTORY / "evidence_coverage_summary.json",
        coverage_public,
    )
    write_json(
        OUTPUT_DIRECTORY / "retrieval_metrics.json",
        retrieval_data,
    )

    coverage_dcg_public = {
        "run_id": coverage_dcg_data["run_id"],
        "model_name": coverage_dcg_data["model_name"],
        "metric": coverage_dcg_data["metric"],
        "description": coverage_dcg_data["description"],
        "normalization_note": coverage_dcg_data["normalization_note"],
        "k_values": coverage_dcg_data["k_values"],
        "strategies": {},
    }
    for strategy, strategy_data in coverage_dcg_data["strategies"].items():
        coverage_dcg_public["strategies"][strategy] = {
            "question_count": strategy_data["question_count"],
            "averages": strategy_data["averages"],
        }
    write_json(
        OUTPUT_DIRECTORY / "coverage_aware_metrics.json",
        coverage_dcg_public,
    )

    comparison_rows = []
    chunk_by_strategy = {
        item["strategy"]: item
        for item in chunk_data["strategies"]
    }
    coverage_by_strategy = {
        item["strategy"]: item
        for item in coverage_data["strategies"]
    }
    retrieval_by_strategy = retrieval_data["strategies"]

    for strategy in (
        "fixed_size",
        "recursive",
        "semantic",
        "structure",
        "logical_unit",
    ):
        chunk = chunk_by_strategy[strategy]
        coverage = coverage_by_strategy[strategy]
        retrieval = retrieval_by_strategy[strategy]
        at_five = retrieval["metrics_at_k"]["5"]
        comparison_rows.append({
            "strategy": strategy,
            "chunks": chunk["statistics"]["total_chunks"],
            "average_chunk_characters": (
                chunk["statistics"]["average_chunk_length_characters"]
            ),
            "single_chunk_containment_rate": (
                coverage["single_chunk_containment_rate"]
            ),
            "union_evidence_coverage": (
                coverage["average_union_evidence_coverage"]
            ),
            "coverage_at_5": at_five["evidence_coverage_at_k"],
            "evidence_hit_at_5": at_five["evidence_hit_rate_at_k"],
            "mrr_at_5": at_five["mrr_at_k"],
            "ndcg_at_5": at_five["ndcg_at_k"],
        })

    csv_path = OUTPUT_DIRECTORY / "comparison.csv"
    fieldnames = list(comparison_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison_rows)

    readme = """# Curated Baseline Results: 20261115

This directory contains publication-safe aggregate artifacts for baseline run
`20261115T113239215880Z`. It does not contain extracted manual text, evidence
passage text, or source-page text.

## Dataset

- Source: one local Computer Networks laboratory manual
- Questions: 20
- Evidence passages: 26
- Annotation status: draft
- Embedding model:
  `sentence-transformers/all-MiniLM-L6-v2`
- Retrieval: cosine similarity
- Top-K values: 1, 3, 5, 10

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
- **Coverage-aware greedy-normalized coverage DCG:** Marginal source-evidence
  gain under DCG, normalized by a greedy reference ranking. It is a heuristic
  ranking baseline and may exceed 1.

## Files

- `chunk_statistics.json`: source and chunk statistics for all strategies
- `evidence_mapping_summary.json`: aggregate exact-mapping audit
- `evidence_coverage_summary.json`: source-to-chunk coverage metrics
- `retrieval_metrics.json`: retrieval rankings and standard retrieval metrics
- `coverage_aware_metrics.json`: coverage-aware aggregate ranking audit
- `comparison.csv`: compact baseline comparison

The authoritative full local run remains under
`experiments/results/` and is excluded from GitHub. Rebuild the curated
directory with:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\create_publishable_baseline.py
```
"""
    (OUTPUT_DIRECTORY / "README.md").write_text(
        readme,
        encoding="utf-8",
    )

    print(f"Created publication-safe baseline: {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
