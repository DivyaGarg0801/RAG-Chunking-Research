"""Tests for paired inferential statistics helpers."""

import unittest

from src.evaluation.inferential_statistics import (
    annotate_pairwise_rows,
    apply_global_holm,
    friedman_test,
    holm_bonferroni,
    kendalls_w,
    match_question_scores,
    wilcoxon_signed_rank,
)


class PairedMatchingTests(unittest.TestCase):
    def test_questions_are_matched_and_missing_scores_are_not_zero_filled(self) -> None:
        rows = [
            {"question_id": "q1", "strategy": "a", "score": 0.8},
            {"question_id": "q1", "strategy": "b", "score": 0.6},
            {"question_id": "q1", "strategy": "c", "score": 0.5},
            {"question_id": "q2", "strategy": "a", "score": 1.0},
            {"question_id": "q2", "strategy": "c", "score": 0.4},
            {"question_id": "q3", "strategy": "a", "score": 0.2},
            {"question_id": "q3", "strategy": "b", "score": 0.3},
            {"question_id": "q3", "strategy": "c", "score": 0.4},
        ]

        paired = match_question_scores(rows, ("q1", "q2", "q3"), ("a", "b", "c"), "score")

        self.assertEqual(paired.question_ids, ("q1", "q3"))
        self.assertEqual(paired.scores["a"], (0.8, 0.2))
        self.assertEqual(paired.scores["b"], (0.6, 0.3))
        self.assertIn("missing score for b", paired.exclusions[0]["reason"])

    def test_duplicate_and_out_of_range_scores_exclude_the_whole_question(self) -> None:
        rows = [
            {"question_id": "q1", "strategy": "a", "score": 0.2},
            {"question_id": "q1", "strategy": "a", "score": 0.2},
            {"question_id": "q1", "strategy": "b", "score": 0.4},
            {"question_id": "q1", "strategy": "c", "score": 0.5},
            {"question_id": "q2", "strategy": "a", "score": 0.2},
            {"question_id": "q2", "strategy": "b", "score": 1.1},
            {"question_id": "q2", "strategy": "c", "score": 0.5},
        ]

        paired = match_question_scores(rows, ("q1", "q2"), ("a", "b", "c"), "score")

        self.assertEqual(paired.question_ids, ())
        reasons = {item["question_id"]: item["reason"] for item in paired.exclusions}
        self.assertIn("duplicate scores for a", reasons["q1"])
        self.assertIn("invalid score value for b", reasons["q2"])


class InferentialTestTests(unittest.TestCase):
    def test_friedman_all_tied_blocks_have_defined_neutral_result(self) -> None:
        result = friedman_test(
            {"a": (0.4, 0.2), "b": (0.4, 0.2), "c": (0.4, 0.2)},
            ("a", "b", "c"),
        )

        self.assertEqual(result.status, "all_tied")
        self.assertEqual(result.statistic, 0.0)
        self.assertEqual(result.pvalue, 1.0)
        self.assertEqual(result.degrees_of_freedom, 2)

    def test_friedman_and_kendalls_w_are_finite_for_tied_ranks(self) -> None:
        result = friedman_test(
            {
                "a": (0.0, 0.2, 0.5, 0.5),
                "b": (0.0, 0.4, 0.5, 0.3),
                "c": (0.1, 0.2, 0.5, 0.1),
            },
            ("a", "b", "c"),
        )

        self.assertEqual(result.status, "tested")
        self.assertIsNotNone(result.statistic)
        self.assertIsNotNone(result.pvalue)
        expected_w = result.statistic / (4 * 2)
        self.assertAlmostEqual(kendalls_w(result.statistic, 4, 3), expected_w)

    def test_kendalls_w_is_one_for_perfect_rank_agreement(self) -> None:
        result = friedman_test(
            {
                "a": (0.1, 0.2, 0.3),
                "b": (0.2, 0.3, 0.4),
                "c": (0.3, 0.4, 0.5),
            },
            ("a", "b", "c"),
        )

        self.assertEqual(result.statistic, 6.0)
        self.assertEqual(kendalls_w(result.statistic, 3, 3), 1.0)

    def test_friedman_marks_too_few_paired_observations_insufficient(self) -> None:
        result = friedman_test(
            {"a": (0.1,), "b": (0.2,), "c": (0.3,)},
            ("a", "b", "c"),
        )

        self.assertEqual(result.status, "insufficient_paired_questions")
        self.assertIsNone(result.statistic)
        self.assertIsNone(result.pvalue)

    def test_wilcoxon_handles_zero_differences_and_tied_ranks(self) -> None:
        result = wilcoxon_signed_rank(
            (0.1, 0.2, 0.3, 0.4),
            (0.1, 0.1, 0.2, 0.2),
        )

        self.assertEqual(result.nonzero_differences, 3)
        self.assertEqual(result.method, "normal approximation (Pratt zeros, average tied ranks, continuity correction)")
        self.assertEqual(result.statistic, 0.0)
        self.assertGreaterEqual(result.pvalue, 0.0)
        self.assertLessEqual(result.pvalue, 1.0)

    def test_wilcoxon_all_zero_differences_returns_neutral_result(self) -> None:
        result = wilcoxon_signed_rank((0.2, 0.5), (0.2, 0.5))

        self.assertEqual(result.statistic, 0.0)
        self.assertEqual(result.pvalue, 1.0)
        self.assertEqual(result.nonzero_differences, 0)

    def test_holm_adjustment_is_monotone_and_returns_original_order(self) -> None:
        adjusted = holm_bonferroni((0.01, 0.04, 0.03))

        self.assertEqual(adjusted, [0.03, 0.06, 0.06])

    def test_global_holm_adjusts_all_80_values_with_bounds_and_monotonicity(self) -> None:
        pvalues = [((index % 17) + 1) / 100 for index in range(80)]
        rows = [{"p_value": value, "significant_at_0_05": value < 0.05} for value in pvalues]

        adjusted_rows = apply_global_holm(rows)
        adjusted_values = [row["holm_adjusted_p_value"] for row in adjusted_rows]
        sorted_pairs = sorted(zip(pvalues, adjusted_values))

        self.assertEqual(len(adjusted_rows), 80)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in adjusted_values))
        self.assertTrue(all(
            left[1] <= right[1]
            for left, right in zip(sorted_pairs, sorted_pairs[1:])
        ))
        self.assertEqual([row["p_value"] for row in adjusted_rows], pvalues)
        self.assertEqual(
            [row["significant_after_global_holm"] for row in adjusted_rows],
            [value < 0.05 for value in adjusted_values],
        )

    def test_holm_tied_p_values_receive_equal_adjusted_values(self) -> None:
        adjusted = holm_bonferroni((0.01, 0.01, 0.5))

        self.assertEqual(adjusted, [0.03, 0.03, 0.5])

    def test_global_holm_uses_raw_p_values_not_existing_adjusted_values(self) -> None:
        rows = [
            {"p_value": 0.01, "holm_adjusted_p_value": 0.9, "significant_at_0_05": True},
            {"p_value": 0.04, "holm_adjusted_p_value": 0.9, "significant_at_0_05": True},
            {"p_value": 0.03, "holm_adjusted_p_value": 0.9, "significant_at_0_05": True},
        ]

        adjusted = apply_global_holm(rows)

        self.assertEqual([row["p_value"] for row in adjusted], [0.01, 0.04, 0.03])
        self.assertEqual(
            [row["holm_adjusted_p_value"] for row in adjusted],
            [0.03, 0.06, 0.06],
        )
        self.assertEqual(
            [row["significant_after_global_holm"] for row in adjusted],
            [True, False, False],
        )
        self.assertTrue(all(row["significant_at_0_05"] for row in adjusted))

    def test_pairwise_rows_map_global_omnibus_decisions(self) -> None:
        friedman_rows = [
            {
                "manual": "m1", "metric": "Coverage", "k": 1,
                "significant_after_global_holm": True,
            },
            {
                "manual": "m1", "metric": "Coverage", "k": 3,
                "significant_after_global_holm": False,
            },
        ]
        pairwise_rows = [
            {
                "manual": "m1", "metric": "Coverage", "k": 1,
                "significant_after_holm": True,
            },
            {
                "manual": "m1", "metric": "Coverage", "k": 3,
                "significant_after_holm": True,
            },
            {
                "manual": "m1", "metric": "Coverage", "k": 3,
                "significant_after_holm": False,
            },
        ]

        annotated = annotate_pairwise_rows(pairwise_rows, friedman_rows)

        self.assertTrue(annotated[0]["omnibus_significant_after_global_holm"])
        self.assertEqual(annotated[0]["pairwise_interpretation"], "confirmatory_significant")
        self.assertFalse(annotated[1]["omnibus_significant_after_global_holm"])
        self.assertEqual(annotated[1]["pairwise_interpretation"], "exploratory")
        self.assertEqual(annotated[2]["pairwise_interpretation"], "exploratory")

    def test_holm_rejects_invalid_p_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "P-values"):
            holm_bonferroni((0.01, float("nan")))


if __name__ == "__main__":
    unittest.main()
