"""Focused tests for eight-manual statistical runner policy."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_eight_manual_bge_statistical_analysis as statistical_runner
from scripts.run_eight_manual_bge_statistical_analysis import (
    _apply_pairwise_holm,
    _validate_output_directory,
    build_parser,
)


class EightManualStatisticalRunnerTests(unittest.TestCase):
    def test_parser_accepts_custom_evaluation_and_output_paths(self) -> None:
        args = build_parser().parse_args([
            "--evaluation-path",
            "evaluation.json",
            "--output-directory",
            "analysis",
        ])

        self.assertEqual(args.evaluation_path, Path("evaluation.json"))
        self.assertEqual(args.output_directory, Path("analysis"))

    def test_output_directory_refuses_existing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(FileExistsError, "Refusing"):
                _validate_output_directory(Path(temporary_directory))

    def test_pairwise_holm_uses_one_family_of_300(self) -> None:
        rows = [
            {"p_value": (index + 1) / 1000}
            for index in range(300)
        ]
        raw_pvalues = [row["p_value"] for row in rows]

        _apply_pairwise_holm(rows)

        self.assertEqual(
            [row["p_value"] for row in rows],
            raw_pvalues,
        )
        self.assertEqual(
            rows[0]["holm_adjusted_p_value"],
            0.3,
        )
        self.assertTrue(
            all(row["holm_family_size"] == 300 for row in rows)
        )

    def test_output_writing_failure_cleans_temporary_staging(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_directory = root / "analysis"
            with patch.object(
                statistical_runner,
                "_write_json",
                side_effect=RuntimeError("simulated write failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    statistical_runner._write_analysis_output_directory(
                        output_directory,
                        {},
                        {},
                        "",
                    )

            self.assertFalse(output_directory.exists())
            self.assertEqual(
                list(root.glob(".eight_manual_statistical_staging_*")),
                [],
            )


if __name__ == "__main__":
    unittest.main()
