"""Regression tests for controlled four-manual runner safeguards."""

import unittest

import numpy as np

from scripts.run_controlled_four_manual_experiment import (
    calculate_retrieval_metrics,
    cosine_rank,
    locate_evidence,
    validate_chunks,
)


class ControlledRunnerTests(unittest.TestCase):
    def test_retrieval_metric_helper_preserves_existing_definitions(self) -> None:
        metrics = calculate_retrieval_metrics(
            [2, 1, 3],
            {
                "total_evidence_characters": 10,
                "chunk_intervals": {
                    1: [(0, 5)],
                    2: [(0, 2)],
                    3: [(5, 10)],
                },
            },
            number_of_chunks=3,
            k=2,
        )

        self.assertEqual(metrics["Evidence Coverage@K"], 0.5)
        self.assertEqual(metrics["Evidence Hit@K"], 1.0)
        self.assertEqual(metrics["MRR@K"], 1.0)
        self.assertIn("nDCG@K", metrics)
        self.assertIn("GNCDCG@K", metrics)

    def test_evidence_locator_rejects_ambiguous_page_matches(self) -> None:
        class Page:
            page_number = 1
            text = "IC555.\nOther text.\nIC555."

        class Span:
            page_number = 1
            start_offset = 0
            end_offset = 24

        class Document:
            pages = (Page(),)
            page_spans = (Span(),)
            text = "IC555.\nOther text.\nIC555."

        located = locate_evidence(
            Document(),
            {"evidence_text": "IC555.", "pdf_page": 1},
            1,
        )

        self.assertIsNone(located)

    def test_evidence_locator_maps_unique_match(self) -> None:
        class Page:
            page_number = 1
            text = "Equipment: IC555."

        class Span:
            page_number = 1
            start_offset = 0
            end_offset = 18

        class Document:
            pages = (Page(),)
            page_spans = (Span(),)
            text = "Equipment: IC555."

        located = locate_evidence(
            Document(),
            {"evidence_text": "IC555.", "pdf_page": 1},
            1,
        )

        self.assertIsNotNone(located)
        self.assertEqual(located["start_offset"], 11)
        self.assertEqual(located["end_offset"], 17)

    def test_cosine_rank_is_normalized_and_deterministic(self) -> None:
        queries = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        chunks = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

        similarities = cosine_rank(queries, chunks)

        np.testing.assert_allclose(
            similarities,
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        )

    def test_cosine_rank_rejects_dimension_mismatch(self) -> None:
        queries = np.asarray([[1.0, 0.0]], dtype=np.float64)
        chunks = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float64)

        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            cosine_rank(queries, chunks)

    def test_cosine_rank_rejects_zero_and_nonfinite_vectors(self) -> None:
        with self.assertRaisesRegex(ValueError, "zero vector"):
            cosine_rank(
                np.asarray([[0.0, 0.0]], dtype=np.float64),
                np.asarray([[1.0, 0.0]], dtype=np.float64),
            )

        with self.assertRaisesRegex(ValueError, "finite"):
            cosine_rank(
                np.asarray([[np.nan, 0.0]], dtype=np.float64),
                np.asarray([[1.0, 0.0]], dtype=np.float64),
            )

    def test_fixed_chunk_reconstruction_uses_recorded_overlap(self) -> None:
        text = "abcdefghij"
        records = [
            {
                "chunk_index": 1,
                "text": "abcdef",
                "start_offset": 0,
                "end_offset": 6,
                "overlap_length": 0,
            },
            {
                "chunk_index": 2,
                "text": "efghij",
                "start_offset": 4,
                "end_offset": 10,
                "overlap_length": 2,
            },
        ]

        class Document:
            pass

        result = validate_chunks(
            text,
            Document(),
            "fixed_size",
            records,
            max_size=6,
            overlap=2,
        )

        self.assertTrue(result["passed"], result["critical_errors"])

    def test_fixed_chunk_reconstruction_rejects_invalid_overlap(self) -> None:
        text = "abcdefghij"
        records = [
            {
                "chunk_index": 1,
                "text": "abcdef",
                "start_offset": 0,
                "end_offset": 6,
                "overlap_length": 0,
            },
            {
                "chunk_index": 2,
                "text": "efghij",
                "start_offset": 4,
                "end_offset": 10,
                "overlap_length": 99,
            },
        ]

        class Document:
            pass

        result = validate_chunks(
            text,
            Document(),
            "fixed_size",
            records,
            max_size=6,
            overlap=2,
        )

        self.assertFalse(result["passed"])
        self.assertTrue(
            any("reconstruction" in error for error in result["critical_errors"])
        )


if __name__ == "__main__":
    unittest.main()
