"""Run paired statistical analysis for the eight-manual BGE experiment."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.inferential_statistics import (
    friedman_test,
    holm_bonferroni,
    interpret_kendalls_w,
    kendalls_w,
    match_question_scores,
    wilcoxon_signed_rank,
)


EXPERIMENT_DIRECTORY = ROOT / "results" / "bge_small_v2_eight_manual"
EVALUATION_PATH = EXPERIMENT_DIRECTORY / "evaluation_results.json"
OUTPUT_DIRECTORY = EXPERIMENT_DIRECTORY / "statistical_analysis"
STRATEGIES = (
    "fixed_size",
    "recursive",
    "semantic",
    "structure",
    "logical_unit",
    "logical_unit_v2",
)
METRICS = (
    "Evidence Coverage@K",
    "Evidence Hit@K",
    "MRR@K",
    "nDCG@K",
    "GNCDCG@K",
)
K_VALUES = (1, 3, 5, 10)
ALPHA = 0.05


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _apply_pairwise_holm(
    pairwise_rows: list[dict[str, Any]],
) -> None:
    """Apply one Holm family across all 300 pairwise comparisons."""
    raw_pvalues = [row["p_value"] for row in pairwise_rows]
    adjusted = holm_bonferroni(raw_pvalues)
    for row, corrected in zip(pairwise_rows, adjusted):
        row["holm_adjusted_p_value"] = corrected
        row["significant_after_holm"] = corrected < ALPHA
        row["holm_family_size"] = len(pairwise_rows)


def _score_records(
    per_question_metrics: list[dict[str, Any]],
    metric: str,
    k: int,
) -> list[dict[str, Any]]:
    return [
        {
            "question_id": (
                f"{record['manual_id']}:{record['question_id']}"
            ),
            "strategy": record["strategy"],
            metric: record["metrics_at_k"][str(k)][metric],
        }
        for record in per_question_metrics
    ]


def _analysis_rows(
    evaluation: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_question = evaluation["per_question_metrics"]
    expected_question_ids = sorted({
        f"{record['manual_id']}:{record['question_id']}"
        for record in per_question
    })
    if len(expected_question_ids) != 160:
        raise ValueError("Expected 160 paired question IDs.")

    friedman_rows = []
    pairwise_rows = []
    for metric in METRICS:
        for k in K_VALUES:
            records = _score_records(per_question, metric, k)
            paired = match_question_scores(
                records,
                expected_question_ids,
                STRATEGIES,
                metric,
            )
            friedman = friedman_test(paired.scores, STRATEGIES)
            w_value = (
                kendalls_w(
                    friedman.statistic,
                    len(paired.question_ids),
                    len(STRATEGIES),
                )
                if friedman.statistic is not None
                else None
            )
            friedman_rows.append({
                "metric": metric,
                "k": k,
                "n_paired_questions": len(paired.question_ids),
                "n_excluded_questions": len(paired.exclusions),
                "question_ids": list(paired.question_ids),
                "exclusions": list(paired.exclusions),
                "friedman_statistic": friedman.statistic,
                "degrees_of_freedom": friedman.degrees_of_freedom,
                "p_value": friedman.pvalue,
                "status": friedman.status,
                "kendalls_w": w_value,
                "kendalls_w_interpretation": (
                    interpret_kendalls_w(w_value)
                    if w_value is not None
                    else None
                ),
            })

            for strategy_a, strategy_b in combinations(STRATEGIES, 2):
                result = wilcoxon_signed_rank(
                    paired.scores[strategy_a],
                    paired.scores[strategy_b],
                )
                row = {
                    "metric": metric,
                    "k": k,
                    "strategy_a": strategy_a,
                    "strategy_b": strategy_b,
                    "n_paired_questions": len(paired.question_ids),
                    "n_nonzero_differences": result.nonzero_differences,
                    "wilcoxon_statistic": result.statistic,
                    "p_value": result.pvalue,
                    "method": result.method,
                    "significant_at_0_05": result.pvalue < ALPHA,
                }
                pairwise_rows.append(row)

    _apply_pairwise_holm(pairwise_rows)

    friedman_pvalues = [
        row["p_value"] for row in friedman_rows
        if row["p_value"] is not None
    ]
    if len(friedman_pvalues) != len(friedman_rows):
        raise ValueError("Every Friedman row must have a finite p-value.")
    global_holm = holm_bonferroni(friedman_pvalues)
    for row, corrected in zip(friedman_rows, global_holm):
        row["global_holm_adjusted_p_value"] = corrected
        row["significant_after_global_holm"] = corrected < ALPHA
    return friedman_rows, pairwise_rows


def _summary_markdown(
    friedman_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# Eight-manual BGE statistical analysis",
        "",
        "## Test design",
        "",
        "- Paired blocks: 160 unique question IDs across eight manuals.",
        "- Strategies: fixed_size, recursive, semantic, structure, logical_unit, and logical_unit_v2.",
        "- Metrics: Evidence Coverage@K, Evidence Hit@K, MRR@K, nDCG@K, and GNCDCG@K.",
        "- K values: 1, 3, 5, and 10.",
        "- Friedman test: six matched strategy columns.",
        "- Post-hoc tests: two-sided paired Wilcoxon signed-rank tests for all 15 strategy pairs.",
        "- Holm correction: one family covers all 300 pairwise p-values; a separate family covers the 20 Friedman omnibus p-values.",
        "- Kendall's W: calculated from each Friedman statistic.",
        "",
        "## Friedman results",
        "",
        "| Metric | K | Statistic | Raw p | Holm p | Kendall W | Significant after Holm |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in friedman_rows:
        lines.append(
            "| {metric} | {k} | {stat:.6g} | {raw:.6g} | "
            "{holm:.6g} | {w:.6g} | {sig} |".format(
                metric=row["metric"],
                k=row["k"],
                stat=row["friedman_statistic"],
                raw=row["p_value"],
                holm=row["global_holm_adjusted_p_value"],
                w=row["kendalls_w"],
                sig=(
                    "yes"
                    if row["significant_after_global_holm"]
                    else "no"
                ),
            )
        )

    significant_pairs = [
        row for row in pairwise_rows if row["significant_after_holm"]
    ]
    lines.extend([
        "",
        "## Significant pairwise comparisons",
        "",
    ])
    if not significant_pairs:
        lines.append("No pairwise comparison remained significant after Holm correction.")
    else:
        lines.extend([
            "| Metric | K | Strategy A | Strategy B | Wilcoxon W | Raw p | Holm p |",
            "|---|---:|---|---|---:|---:|---:|",
        ])
        for row in significant_pairs:
            lines.append(
                "| {metric} | {k} | {a} | {b} | {stat:.6g} | "
                "{raw:.6g} | {holm:.6g} |".format(
                    metric=row["metric"],
                    k=row["k"],
                    a=row["strategy_a"],
                    b=row["strategy_b"],
                    stat=row["wilcoxon_statistic"],
                    raw=row["p_value"],
                    holm=row["holm_adjusted_p_value"],
                )
            )

    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "- These are paired results for the observed 160-question set.",
        "- The tests do not establish universal strategy superiority.",
        "- Kendall's W interpretation bands are heuristic.",
        "- Wilcoxon results can be affected by ties and many zero differences.",
        "",
    ])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run paired statistics for the eight-manual BGE experiment.",
    )
    parser.add_argument(
        "--evaluation-path",
        type=Path,
        default=EVALUATION_PATH,
        help="Eight-manual evaluation_results.json path.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=OUTPUT_DIRECTORY,
        help="Analysis output directory. Existing directories are refused.",
    )
    return parser


def _validate_output_directory(output_directory: Path) -> None:
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing analysis output: "
            f"{output_directory}"
        )


def _write_analysis_output_directory(
    output_directory: Path,
    output: dict[str, Any],
    wilcoxon_output: dict[str, Any],
    summary: str,
) -> None:
    """Write analysis files to staging, then atomically rename the directory."""
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".eight_manual_statistical_staging_",
        dir=output_directory.parent,
    ) as temporary_directory:
        staging = Path(temporary_directory)
        _write_json(staging / "friedman_results.json", output)
        _write_json(staging / "wilcoxon_results.json", wilcoxon_output)
        (staging / "statistical_summary.md").write_text(
            summary,
            encoding="utf-8",
        )
        _validate_output_directory(output_directory)
        staging.rename(output_directory)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    evaluation_path = args.evaluation_path.expanduser().resolve()
    output_directory = args.output_directory.expanduser().resolve()
    if not evaluation_path.is_file():
        raise FileNotFoundError(
            f"Eight-manual evaluation output is required: {evaluation_path}"
        )
    _validate_output_directory(output_directory)

    evaluation = _read_json(evaluation_path)
    if (
        evaluation["manual_count"] != 8
        or evaluation["question_count"] != 160
        or len(evaluation["per_question_metrics"]) != 960
    ):
        raise ValueError("Eight-manual evaluation output is incomplete.")

    friedman_rows, pairwise_rows = _analysis_rows(evaluation)
    if len(friedman_rows) != 20 or len(pairwise_rows) != 300:
        raise ValueError("Statistical analysis result counts are incomplete.")

    output = {
        "experiment": "controlled_eight_manual_bge_small_logical_unit_v2",
        "alpha": ALPHA,
        "n_paired_questions": 160,
        "strategies": list(STRATEGIES),
        "metrics": list(METRICS),
        "k_values": list(K_VALUES),
        "pairwise_holm_family_size": 300,
        "pairwise_holm_correction": "all_300",
        "friedman": friedman_rows,
        "pairwise_wilcoxon": pairwise_rows,
    }
    _write_analysis_output_directory(
        output_directory,
        output,
        {
            "experiment": output["experiment"],
            "alpha": ALPHA,
            "pairwise_holm_family_size": 300,
            "pairwise_holm_correction": "all_300",
            "pairwise_wilcoxon": pairwise_rows,
        },
        _summary_markdown(friedman_rows, pairwise_rows),
    )
    print(
        f"Completed 20 Friedman tests and 300 pairwise Wilcoxon tests: "
        f"{output_directory}"
    )


if __name__ == "__main__":
    main()
