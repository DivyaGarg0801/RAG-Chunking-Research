"""Paired nonparametric tests for chunking-strategy retrieval scores."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping, Sequence

from scipy.stats import friedmanchisquare, wilcoxon


ScoreRecord = Mapping[str, object]


@dataclass(frozen=True)
class PairedObservations:
    question_ids: tuple[str, ...]
    scores: dict[str, tuple[float, ...]]
    exclusions: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class FriedmanResult:
    statistic: float | None
    pvalue: float | None
    degrees_of_freedom: int
    status: str


@dataclass(frozen=True)
class WilcoxonResult:
    statistic: float
    pvalue: float
    nonzero_differences: int
    method: str


def _valid_score(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
        and 0.0 <= value <= 1.0
    )


def match_question_scores(
    records: Iterable[ScoreRecord],
    expected_question_ids: Sequence[str],
    strategies: Sequence[str],
    metric: str,
) -> PairedObservations:
    """Keep only questions with one valid score for every strategy."""
    if not strategies or len(set(strategies)) != len(strategies):
        raise ValueError("Strategies must be non-empty and unique.")
    if len(set(expected_question_ids)) != len(expected_question_ids):
        raise ValueError("Expected question IDs must be unique.")
    if any(not isinstance(question_id, str) or not question_id for question_id in expected_question_ids):
        raise ValueError("Expected question IDs must be non-empty strings.")

    expected_ids = set(expected_question_ids)
    strategy_set = set(strategies)
    grouped: dict[str, dict[str, list[object]]] = {
        question_id: {strategy: [] for strategy in strategies}
        for question_id in expected_question_ids
    }
    anomalies: dict[str, list[str]] = defaultdict(list)
    exclusions: list[dict[str, str]] = []

    for record in records:
        question_id = record.get("question_id")
        strategy = record.get("strategy")
        if not isinstance(question_id, str) or question_id not in expected_ids:
            exclusions.append({
                "question_id": str(question_id) if question_id is not None else "<missing>",
                "reason": "question ID is not in the expected dataset",
            })
            continue
        if not isinstance(strategy, str) or strategy not in strategy_set:
            anomalies[question_id].append(f"unexpected strategy {strategy!r}")
            continue
        grouped[question_id][strategy].append(record.get(metric))

    paired_ids: list[str] = []
    paired_scores: dict[str, list[float]] = {strategy: [] for strategy in strategies}
    for question_id in expected_question_ids:
        reasons = list(anomalies[question_id])
        values_by_strategy: dict[str, float] = {}
        for strategy in strategies:
            values = grouped[question_id][strategy]
            if not values:
                reasons.append(f"missing score for {strategy}")
            elif len(values) > 1:
                reasons.append(f"duplicate scores for {strategy}")
            elif not _valid_score(values[0]):
                reasons.append(f"invalid score value for {strategy} (metric {metric})")
            else:
                values_by_strategy[strategy] = float(values[0])

        if reasons:
            exclusions.append({
                "question_id": question_id,
                "reason": "; ".join(reasons),
            })
            continue

        paired_ids.append(question_id)
        for strategy in strategies:
            paired_scores[strategy].append(values_by_strategy[strategy])

    return PairedObservations(
        question_ids=tuple(paired_ids),
        scores={strategy: tuple(values) for strategy, values in paired_scores.items()},
        exclusions=tuple(exclusions),
    )


def friedman_test(
    scores: Mapping[str, Sequence[float]],
    strategies: Sequence[str],
) -> FriedmanResult:
    """Run a tie-corrected Friedman chi-square test on matched blocks."""
    if len(strategies) < 3 or len(set(strategies)) != len(strategies):
        raise ValueError("Friedman testing requires at least three unique strategies.")
    if any(strategy not in scores for strategy in strategies):
        raise ValueError("Scores are missing one or more requested strategies.")

    columns = [tuple(scores[strategy]) for strategy in strategies]
    lengths = {len(column) for column in columns}
    if len(lengths) != 1:
        raise ValueError("All strategy score columns must have equal lengths.")
    if any(not _valid_score(value) for column in columns for value in column):
        raise ValueError("Friedman scores must be finite values in [0, 1].")

    n_blocks = len(columns[0])
    degrees_of_freedom = len(strategies) - 1
    if n_blocks < 2:
        return FriedmanResult(None, None, degrees_of_freedom, "insufficient_paired_questions")

    if all(
        len({column[block] for column in columns}) == 1
        for block in range(n_blocks)
    ):
        return FriedmanResult(0.0, 1.0, degrees_of_freedom, "all_tied")

    result = friedmanchisquare(*columns)
    statistic = float(result.statistic)
    pvalue = float(result.pvalue)
    if not isfinite(statistic) or not isfinite(pvalue):
        return FriedmanResult(None, None, degrees_of_freedom, "undefined_test_result")
    return FriedmanResult(statistic, pvalue, degrees_of_freedom, "tested")


def kendalls_w(statistic: float, n_blocks: int, n_strategies: int) -> float:
    """Calculate Kendall's W from the tie-corrected Friedman statistic."""
    if n_blocks < 1 or n_strategies < 2:
        raise ValueError("Kendall's W requires at least one block and two strategies.")
    if not isfinite(statistic) or statistic < 0:
        raise ValueError("Friedman statistic must be finite and non-negative.")
    value = statistic / (n_blocks * (n_strategies - 1))
    if value > 1.0 + 1e-12:
        raise ValueError("Friedman statistic implies Kendall's W greater than 1.")
    return min(value, 1.0)


def interpret_kendalls_w(value: float) -> str:
    """Return descriptive magnitude bands; thresholds are heuristic, not universal."""
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Kendall's W must be within [0, 1].")
    if value < 0.1:
        return "negligible (heuristic)"
    if value < 0.3:
        return "small (heuristic)"
    if value < 0.5:
        return "moderate (heuristic)"
    return "large (heuristic)"


def wilcoxon_signed_rank(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> WilcoxonResult:
    """Run a two-sided paired Wilcoxon test with Pratt zero handling."""
    if len(scores_a) != len(scores_b):
        raise ValueError("Wilcoxon score sequences must have equal lengths.")
    if len(scores_a) < 2:
        raise ValueError("Wilcoxon testing requires at least two paired observations.")
    if any(not _valid_score(value) for value in (*scores_a, *scores_b)):
        raise ValueError("Wilcoxon scores must be finite values in [0, 1].")

    differences = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    nonzero_differences = sum(difference != 0.0 for difference in differences)
    if nonzero_differences == 0:
        return WilcoxonResult(0.0, 1.0, 0, "all_zero_differences")

    result = wilcoxon(
        scores_a,
        scores_b,
        zero_method="pratt",
        correction=True,
        alternative="two-sided",
        method="approx",
    )
    statistic = float(result.statistic)
    pvalue = float(result.pvalue)
    if not isfinite(statistic) or not isfinite(pvalue):
        raise ValueError("Wilcoxon test returned a non-finite result.")
    return WilcoxonResult(
        statistic,
        pvalue,
        nonzero_differences,
        "normal approximation (Pratt zeros, average tied ranks, continuity correction)",
    )


def holm_bonferroni(pvalues: Sequence[float]) -> list[float]:
    """Return Holm-adjusted p-values in the same order as the input family."""
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not isfinite(value)
        or not 0.0 <= value <= 1.0
        for value in pvalues
    ):
        raise ValueError("P-values must be finite values in [0, 1].")
    family_size = len(pvalues)
    if family_size == 0:
        return []

    ordered_indices = sorted(range(family_size), key=lambda index: (pvalues[index], index))
    adjusted = [0.0] * family_size
    running_maximum = 0.0
    for rank, index in enumerate(ordered_indices):
        candidate = (family_size - rank) * pvalues[index]
        running_maximum = max(running_maximum, candidate)
        adjusted[index] = min(running_maximum, 1.0)
    return adjusted


def apply_global_holm(
    rows: Sequence[Mapping[str, object]],
    alpha: float = 0.05,
) -> list[dict[str, object]]:
    """Add global Holm results while preserving each raw p-value."""
    if not isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("Alpha must be finite and strictly between 0 and 1.")
    raw_pvalues = [row.get("p_value") for row in rows]
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in raw_pvalues):
        raise ValueError("Every omnibus row must have a numeric raw p-value.")
    adjusted_pvalues = holm_bonferroni([float(value) for value in raw_pvalues])
    return [
        {
            **row,
            "holm_adjusted_p_value": adjusted,
            "significant_after_global_holm": adjusted < alpha,
        }
        for row, adjusted in zip(rows, adjusted_pvalues)
    ]


def annotate_pairwise_rows(
    pairwise_rows: Sequence[Mapping[str, object]],
    friedman_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Map omnibus global decisions to pairwise rows and label their status."""
    global_decisions: dict[tuple[object, object, object], bool] = {}
    for row in friedman_rows:
        key = (row.get("manual"), row.get("metric"), row.get("k"))
        decision = row.get("significant_after_global_holm")
        if not isinstance(decision, bool):
            raise ValueError("Friedman rows must contain a Boolean global Holm decision.")
        if key in global_decisions:
            raise ValueError(f"Duplicate Friedman result group: {key!r}.")
        global_decisions[key] = decision

    annotated: list[dict[str, object]] = []
    for row in pairwise_rows:
        key = (row.get("manual"), row.get("metric"), row.get("k"))
        if key not in global_decisions:
            raise ValueError(f"Pairwise row has no matching Friedman group: {key!r}.")
        pairwise_significant = row.get("significant_after_holm")
        if not isinstance(pairwise_significant, bool):
            raise ValueError("Pairwise rows must contain a Boolean within-family decision.")
        omnibus_significant = global_decisions[key]
        if not omnibus_significant:
            interpretation = "exploratory"
        elif pairwise_significant:
            interpretation = "confirmatory_significant"
        else:
            interpretation = "not_significant"
        annotated.append({
            **row,
            "omnibus_significant_after_global_holm": omnibus_significant,
            "pairwise_interpretation": interpretation,
        })
    return annotated
