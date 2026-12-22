"""Run paired inferential tests on the saved controlled-experiment scores."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import scipy

from src.evaluation.inferential_statistics import (
    annotate_pairwise_rows,
    apply_global_holm,
    friedman_test,
    holm_bonferroni,
    interpret_kendalls_w,
    kendalls_w,
    match_question_scores,
    wilcoxon_signed_rank,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "experiments" / "results" / "controlled_four_manual"
MANUALS = (
    "computer_networks",
    "information_security",
    "lica",
    "vlsi",
)
STRATEGIES = (
    "fixed_size",
    "recursive",
    "semantic",
    "structure",
    "logical_unit",
)
K_VALUES = (1, 3, 5, 10)
METRICS = {
    "coverage": "Evidence Coverage",
    "hit": "Evidence Hit",
    "mrr": "MRR",
    "ndcg": "nDCG",
    "gncdcg": "GNCDCG",
}
ALPHA = 0.05


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _is_score(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def load_inputs() -> tuple[dict[str, list[str]], dict[str, list[dict]], list[dict[str, Any]]]:
    question_ids_by_manual: dict[str, list[str]] = {}
    rows_by_manual: dict[str, list[dict]] = {}
    audits: list[dict[str, Any]] = []

    for manual in MANUALS:
        manual_root = OUTPUT_ROOT / manual
        dataset = _read_json(manual_root / "question_dataset.json")
        questions = dataset.get("questions")
        if not isinstance(questions, list):
            raise ValueError(f"{manual}: question dataset has no questions list.")
        question_ids = [question.get("question_id") for question in questions]
        if (
            len(question_ids) != 20
            or any(not isinstance(question_id, str) or not question_id for question_id in question_ids)
            or len(set(question_ids)) != 20
        ):
            raise ValueError(f"{manual}: expected exactly 20 unique non-empty question IDs.")

        retrieval_data = _read_json(manual_root / "retrieval_per_question.json")
        rows = retrieval_data.get("rows")
        if not isinstance(rows, list):
            raise ValueError(f"{manual}: retrieval file has no rows list.")
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"{manual}: retrieval file contains a non-object row.")

        expected_cells = {
            (strategy, question_id, k)
            for strategy in STRATEGIES
            for question_id in question_ids
            for k in K_VALUES
        }
        counts: Counter[tuple[str, str, int]] = Counter()
        unexpected_rows = 0
        invalid_metric_values = 0
        for row in rows:
            strategy = row.get("strategy")
            question_id = row.get("question_id")
            k = row.get("k")
            cell_is_valid = (
                isinstance(strategy, str)
                and strategy in STRATEGIES
                and isinstance(question_id, str)
                and question_id in set(question_ids)
                and isinstance(k, int)
                and not isinstance(k, bool)
                and k in K_VALUES
            )
            if row.get("manual_id") != manual or not cell_is_valid:
                unexpected_rows += 1
            else:
                counts[(strategy, question_id, k)] += 1
            invalid_metric_values += sum(not _is_score(row.get(metric)) for metric in METRICS)

        audits.append({
            "manual": manual,
            "question_count": len(question_ids),
            "score_rows": len(rows),
            "unique_expected_cells": sum(count > 0 for count in counts.values()),
            "missing_cells": len(expected_cells - set(counts)),
            "duplicate_rows": sum(max(count - 1, 0) for count in counts.values()),
            "unexpected_rows": unexpected_rows,
            "invalid_metric_values": invalid_metric_values,
        })
        question_ids_by_manual[manual] = question_ids
        rows_by_manual[manual] = rows

    return question_ids_by_manual, rows_by_manual, audits


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _excluded_expected_questions(exclusions: tuple[dict[str, str], ...], expected_ids: set[str]) -> int:
    return len({
        item["question_id"]
        for item in exclusions
        if item["question_id"] in expected_ids
    })


def run_analysis() -> dict[str, Any]:
    question_ids_by_manual, rows_by_manual, audits = load_inputs()
    friedman_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []

    for manual in MANUALS:
        expected_question_ids = question_ids_by_manual[manual]
        expected_id_set = set(expected_question_ids)
        manual_rows = rows_by_manual[manual]
        for metric, metric_label in METRICS.items():
            for k in K_VALUES:
                group_rows = [
                    row for row in manual_rows
                    if row.get("manual_id") == manual and row.get("k") == k
                ]
                paired = match_question_scores(
                    group_rows,
                    expected_question_ids,
                    STRATEGIES,
                    metric,
                )
                result = friedman_test(paired.scores, STRATEGIES)
                n_paired = len(paired.question_ids)
                statistic = result.statistic
                pvalue = result.pvalue
                w_value = (
                    kendalls_w(statistic, n_paired, len(STRATEGIES))
                    if statistic is not None and n_paired > 0
                    else None
                )
                significant = pvalue < ALPHA if pvalue is not None else None
                exclusion_json = json.dumps(paired.exclusions, ensure_ascii=True)
                excluded_count = _excluded_expected_questions(
                    paired.exclusions,
                    expected_id_set,
                )
                friedman_rows.append({
                    "manual": manual,
                    "metric": metric_label,
                    "k": k,
                    "n_paired_questions": n_paired,
                    "degrees_of_freedom": result.degrees_of_freedom,
                    "friedman_statistic": statistic,
                    "p_value": pvalue,
                    "significant_at_0_05": significant,
                    "kendalls_w": w_value,
                    "kendalls_w_interpretation": (
                        interpret_kendalls_w(w_value) if w_value is not None else ""
                    ),
                    "status": result.status,
                    "n_excluded_questions": excluded_count,
                    "exclusions": exclusion_json,
                })

                if pvalue is None or pvalue >= ALPHA:
                    continue

                pair_results = []
                for strategy_a, strategy_b in combinations(STRATEGIES, 2):
                    pair_result = wilcoxon_signed_rank(
                        paired.scores[strategy_a],
                        paired.scores[strategy_b],
                    )
                    pair_results.append((strategy_a, strategy_b, pair_result))
                adjusted_pvalues = holm_bonferroni([
                    item[2].pvalue for item in pair_results
                ])
                for (strategy_a, strategy_b, pair_result), adjusted in zip(
                    pair_results,
                    adjusted_pvalues,
                ):
                    pairwise_rows.append({
                        "manual": manual,
                        "metric": metric_label,
                        "k": k,
                        "strategy_a": strategy_a,
                        "strategy_b": strategy_b,
                        "n_paired_observations": n_paired,
                        "n_nonzero_differences": pair_result.nonzero_differences,
                        "wilcoxon_statistic": pair_result.statistic,
                        "raw_p_value": pair_result.pvalue,
                        "holm_adjusted_p_value": adjusted,
                        "significant_after_holm": adjusted < ALPHA,
                        "holm_family_size": len(pair_results),
                        "wilcoxon_method": pair_result.method,
                        "n_excluded_questions": excluded_count,
                        "exclusions": exclusion_json,
                    })

    expected_friedman_count = len(MANUALS) * len(METRICS) * len(K_VALUES)
    if len(friedman_rows) != expected_friedman_count:
        raise ValueError(
            f"Expected {expected_friedman_count} Friedman groups, got {len(friedman_rows)}."
        )
    friedman_rows = apply_global_holm(friedman_rows, ALPHA)
    pairwise_rows = annotate_pairwise_rows(pairwise_rows, friedman_rows)

    output_paths = {
        "friedman": OUTPUT_ROOT / "inferential_friedman_results.csv",
        "wilcoxon": OUTPUT_ROOT / "inferential_wilcoxon_pairwise.csv",
        "summary": OUTPUT_ROOT / "inferential_statistical_summary.md",
    }
    _write_csv(
        output_paths["friedman"],
        [
            "manual", "metric", "k", "n_paired_questions", "degrees_of_freedom",
            "friedman_statistic", "p_value", "significant_at_0_05",
            "holm_adjusted_p_value", "significant_after_global_holm", "kendalls_w",
            "kendalls_w_interpretation", "status", "n_excluded_questions", "exclusions",
        ],
        friedman_rows,
    )
    _write_csv(
        output_paths["wilcoxon"],
        [
            "manual", "metric", "k", "strategy_a", "strategy_b",
            "n_paired_observations", "n_nonzero_differences", "wilcoxon_statistic",
            "raw_p_value", "holm_adjusted_p_value", "significant_after_holm",
            "omnibus_significant_after_global_holm", "pairwise_interpretation",
            "holm_family_size", "wilcoxon_method", "n_excluded_questions", "exclusions",
        ],
        pairwise_rows,
    )

    written_friedman_rows = _read_csv(output_paths["friedman"])
    written_pairwise_rows = _read_csv(output_paths["wilcoxon"])
    significant_friedman = [
        row for row in written_friedman_rows
        if float(row["p_value"]) < ALPHA
    ]
    globally_significant_friedman = [
        row for row in written_friedman_rows
        if row["significant_after_global_holm"].lower() == "true"
    ]
    significant_pairwise = [
        row for row in written_pairwise_rows
        if row["significant_after_holm"].lower() == "true"
    ]
    confirmatory_pairwise = [
        row for row in significant_pairwise
        if row["omnibus_significant_after_global_holm"].lower() == "true"
    ]
    exploratory_significant_pairwise = [
        row for row in significant_pairwise
        if row["omnibus_significant_after_global_holm"].lower() != "true"
    ]
    w_rows = [
        row for row in written_friedman_rows
        if row["kendalls_w"] not in ("", "None")
    ]
    paired_counts = [int(row["n_paired_questions"]) for row in written_friedman_rows]
    excluded_group_questions = sum(
        int(row["n_excluded_questions"]) for row in written_friedman_rows
    )
    all_tied_count = sum(row["status"] == "all_tied" for row in written_friedman_rows)
    insufficient_count = sum(
        row["status"] == "insufficient_paired_questions" for row in written_friedman_rows
    )
    undefined_count = sum(
        row["status"] == "undefined_test_result" for row in written_friedman_rows
    )

    counts_by_manual = []
    for manual in MANUALS:
        omnibus_count = sum(row["manual"] == manual for row in significant_friedman)
        global_count = sum(
            row["manual"] == manual for row in globally_significant_friedman
        )
        confirmatory_count = sum(
            row["manual"] == manual for row in confirmatory_pairwise
        )
        exploratory_count = sum(
            row["manual"] == manual for row in exploratory_significant_pairwise
        )
        counts_by_manual.append(
            f"| {manual} | {omnibus_count} / 20 | {global_count} / 20 | "
            f"{confirmatory_count} | {exploratory_count} |"
        )

    w_values = [float(row["kendalls_w"]) for row in w_rows]
    w_min = min(w_values) if w_values else None
    w_median = (
        sorted(w_values)[len(w_values) // 2]
        if w_values and len(w_values) % 2
        else (
            sum(sorted(w_values)[len(w_values) // 2 - 1:len(w_values) // 2 + 1]) / 2
            if w_values else None
        )
    )
    w_max = max(w_values) if w_values else None
    top_w_rows = sorted(
        w_rows,
        key=lambda row: float(row["kendalls_w"]),
        reverse=True,
    )[:5]
    top_w_lines = [
        f"| {row['manual']} | {row['metric']} | {row['k']} | "
        f"{float(row['kendalls_w']):.4f} | {row['kendalls_w_interpretation']} |"
        for row in top_w_rows
    ]
    audit_lines = [
        f"| {row['manual']} | {row['question_count']} | {row['score_rows']} | "
        f"{row['unique_expected_cells']} | {row['missing_cells']} | "
        f"{row['duplicate_rows']} | {row['unexpected_rows']} | "
        f"{row['invalid_metric_values']} |"
        for row in audits
    ]
    summary = f"""# Inferential statistical analysis

## Input validation

Source: the original question-level `retrieval_per_question.json` and `question_dataset.json` files in the unsuffixed `controlled_four_manual` directory. Descriptive aggregate CSVs were not used as test input.

| Manual | Questions | Score rows | Unique expected cells | Missing cells | Duplicate rows | Unexpected rows | Invalid metric values |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(audit_lines)}

Expected design: 20 questions per manual and 400 score rows for each manual (5 strategies x 20 questions x 4 K values). Every metric is checked for finiteness and the expected [0, 1] range. A question is paired only when exactly one valid score exists for every strategy. An incomplete or malformed question is excluded as a whole within that manual/metric/K group, never filled with zero; reasons are recorded in the Friedman CSV. Exclusions counted across test groups: {excluded_group_questions}.

## Methods

- **Friedman:** SciPy {scipy.__version__} `friedmanchisquare`; five strategies are matched within question ID. Statistic uses SciPy's tie correction, with the chi-square approximation and 4 degrees of freedom. Alpha is 0.05.
- **Degenerate cases:** fewer than two complete paired questions is marked insufficient with blank test results. If every question has the same score for all five strategies, the result is reported as statistic 0 and p=1 (status `all_tied`), rather than relying on SciPy's undefined tied-rank calculation.
- **Post-hoc Wilcoxon:** run only when the corresponding Friedman p-value is below 0.05. Tests are two-sided and paired by question ID. SciPy `wilcoxon` uses Pratt zero handling, average ranks for tied absolute differences, the normal approximation, and continuity correction. All-zero differences are explicitly reported as statistic 0 and p=1. The signed-rank test assumes roughly symmetric paired differences; approximation quality can be limited with n=20, many ties, or few nonzero differences.
- **Global omnibus Holm-Bonferroni:** applied once across all 80 raw Friedman p-values (four manuals x five metrics x four K values). Sorted raw p-values are multiplied by descending family sizes, adjusted values are made non-decreasing in sorted order, and capped at 1. Raw `p_value` values are preserved. `significant_at_0_05` is unadjusted; `significant_after_global_holm` is the family-wise adjusted decision.
- **Pairwise Holm-Bonferroni:** a separate correction family of ten pairwise p-values within each manual/metric/K group. `significant_after_holm` refers only to this within-group family. Pairwise rows are retained for transparency when their Friedman group fails global Holm, but are labeled exploratory; only within-group significant pairs whose omnibus test passes global Holm are confirmatory.
- **Kendall's W:** calculated as the tie-corrected Friedman statistic divided by n x (5-1). Magnitude labels in the CSV are heuristic descriptive bands, not universal cutoffs. Effect size is distinct from statistical significance.
- No bootstrap confidence intervals were calculated; they were optional and are separate from these hypothesis tests.

## Results

Counts below are read back from the generated Friedman and pairwise CSV files.

- Friedman tests: {len(written_friedman_rows)}; significant before global correction: {len(significant_friedman)}; significant after global Holm: {len(globally_significant_friedman)}.
- Pairwise Wilcoxon comparisons retained: {len(written_pairwise_rows)}; significant after their within-group Holm correction: {len(significant_pairwise)}.
- Of those within-group significant pairwise results: {len(confirmatory_pairwise)} are confirmatory (their Friedman group passes global Holm) and {len(exploratory_significant_pairwise)} are exploratory (their Friedman group fails global Holm).
- All-tied groups: {all_tied_count}; insufficient groups: {insufficient_count}; undefined test results: {undefined_count}.
- Paired question count across Friedman groups: minimum {min(paired_counts)}, maximum {max(paired_counts)}.
- Kendall's W across {len(w_rows)} groups: min {w_min:.4f}, median {w_median:.4f}, max {w_max:.4f}.

| Manual | Unadjusted Friedman significant (of 20) | Global-Holm Friedman significant (of 20) | Confirmatory significant pairs | Exploratory significant pairs |
|---|---:|---:|---:|---:|
{chr(10).join(counts_by_manual)}

Largest Kendall's W values (effect sizes; not a ranking of universally best strategies):

| Manual | Metric | K | Kendall's W | Interpretation |
|---|---|---:|---:|---|
{chr(10).join(top_w_lines)}

These are within-manual analyses, not a pooled 80-question test. Pairwise rows with `pairwise_interpretation=exploratory` are not confirmatory, even if their within-group adjusted p-value is below 0.05. Confirmatory pairwise findings require both a globally significant Friedman group and a significant within-group Holm-adjusted pairwise result. Findings apply to the observed question sets and do not establish that one strategy is universally superior.

## Output files

- `inferential_friedman_results.csv`
- `inferential_wilcoxon_pairwise.csv`
- `inferential_statistical_summary.md`
"""

    output_paths["summary"].write_text(summary, encoding="utf-8")
    return {
        "outputs": output_paths,
        "friedman_rows": friedman_rows,
        "pairwise_rows": pairwise_rows,
        "audits": audits,
        "significant_friedman": len(significant_friedman),
        "significant_pairwise": len(significant_pairwise),
        "all_tied": all_tied_count,
        "excluded_group_questions": excluded_group_questions,
    }


def main() -> None:
    results = run_analysis()
    print(
        "Completed: "
        f"{len(results['friedman_rows'])} Friedman groups, "
        f"{results['significant_friedman']} significant; "
        f"{len(results['pairwise_rows'])} pairwise tests, "
        f"{results['significant_pairwise']} Holm-significant; "
        f"{results['excluded_group_questions']} excluded group-question observations."
    )
    for path in results["outputs"].values():
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
