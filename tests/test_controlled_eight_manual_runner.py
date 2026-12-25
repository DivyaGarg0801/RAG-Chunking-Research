"""Focused tests for eight-manual runner configuration."""

import json
import tempfile
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

fake_sentence_transformers = types.ModuleType("sentence_transformers")
fake_sentence_transformers.SentenceTransformer = object
sys.modules.setdefault("sentence_transformers", fake_sentence_transformers)

from experiments import run_controlled_eight_manual_bge_v2 as eight_runner
from experiments.run_controlled_eight_manual_bge_v2 import (
    MODEL_REVISION,
    SEMANTIC_MODEL_REVISION,
    build_parser,
    _validate_output_directory,
)


class ControlledEightManualRunnerTests(unittest.TestCase):
    def test_parser_accepts_custom_input_and_output_directories(self) -> None:
        args = build_parser().parse_args([
            "--old-output-directory",
            "old-results",
            "--output-directory",
            "new-results",
        ])

        self.assertEqual(args.old_output_directory, Path("old-results"))
        self.assertEqual(args.output_directory, Path("new-results"))

    def test_output_directory_refuses_existing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(FileExistsError, "Refusing"):
                _validate_output_directory(Path(temporary_directory))

    def test_model_revisions_are_pinned(self) -> None:
        self.assertEqual(
            MODEL_REVISION,
            "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        )
        self.assertEqual(
            SEMANTIC_MODEL_REVISION,
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        )

    def test_output_writing_failure_cleans_temporary_staging(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_directory = root / "new-results"
            with patch.object(
                eight_runner,
                "_write_json",
                side_effect=RuntimeError("simulated write failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    eight_runner._write_output_directory(
                        output_directory,
                        {"evaluation_results.json": {}},
                    )

            self.assertFalse(output_directory.exists())
            self.assertEqual(
                list(root.glob(".bge_small_v2_eight_manual_staging_*")),
                [],
            )

    def test_main_success_uses_custom_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            old_directory = root / "old-results"
            output_directory = root / "custom-results"
            old_directory.mkdir()
            old_evaluation = {
                "manual_count": 4,
                "question_count": 80,
                "per_question_metrics": [{} for _ in range(480)],
            }
            for filename, data in {
                "embedding_artifact.json": {},
                "retrieval_results.json": {},
                "evaluation_results.json": old_evaluation,
                "experiment_config.json": {},
            }.items():
                (old_directory / filename).write_text(
                    json.dumps(data),
                    encoding="utf-8",
                )

            class FakeSentenceTransformer:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    self.max_seq_length = 0
                    self.tokenizer = SimpleNamespace(is_fast=True)

                def get_sentence_embedding_dimension(self) -> int:
                    return 384

            combined_outputs = (
                {},
                {},
                {},
                {"runtime": {}},
            )
            with (
                patch.object(
                    fake_sentence_transformers,
                    "SentenceTransformer",
                    FakeSentenceTransformer,
                ),
                patch.object(
                    eight_runner,
                    "_load_new_manual_inputs",
                    return_value={},
                ),
                patch.object(
                    eight_runner,
                    "_run_new_manuals",
                    return_value=combined_outputs,
                ),
                patch.object(
                    eight_runner,
                    "_combine_outputs",
                    return_value=combined_outputs,
                ),
                patch.object(eight_runner, "_validate_combined"),
                patch.object(
                    eight_runner,
                    "load_sentence_model",
                    return_value=object(),
                ),
            ):
                eight_runner.main([
                    "--old-output-directory",
                    str(old_directory),
                    "--output-directory",
                    str(output_directory),
                ])

            self.assertTrue(output_directory.is_dir())
            self.assertEqual(
                sorted(path.name for path in output_directory.iterdir()),
                [
                    "embedding_artifact.json",
                    "evaluation_results.json",
                    "experiment_config.json",
                    "retrieval_results.json",
                ],
            )

    def test_missing_historical_phase_timings_remain_null(self) -> None:
        metric_names = (
            "Evidence Coverage@K",
            "Evidence Hit@K",
            "MRR@K",
            "nDCG@K",
            "GNCDCG@K",
        )
        evaluation = {
            "per_question_metrics": [{
                "strategy": "fixed_size",
                "metrics_at_k": {
                    "1": {name: 0.5 for name in metric_names},
                },
            }],
            "manuals": {
                "manual": {
                    "strategies": {
                        "fixed_size": {
                            "chunk_count": 1,
                            "chunk_generation_seconds": 0.1,
                            "embedding_seconds": 0.2,
                            "retrieval_seconds": 0.3,
                            "single_chunk_evidence_containment": {
                                "contained_passages": 1,
                                "total_passages": 1,
                            },
                            "metrics_at_k": {
                                "1": {name: 0.5 for name in metric_names},
                            },
                        },
                    },
                },
            },
        }
        embedding = {
            "manuals": {
                "manual": {
                    "strategies": {
                        "fixed_size": {
                            "chunks": [{
                                "source_start_offset": 0,
                                "source_end_offset": 10,
                            }],
                        },
                    },
                },
            },
        }

        with (
            patch.object(eight_runner, "STRATEGIES", ("fixed_size",)),
            patch.object(eight_runner, "K_VALUES", (1,)),
        ):
            eight_runner._mark_unavailable_phase_timings(evaluation)
            overall = eight_runner._build_overall(evaluation, embedding)

        strategy = overall["strategies"]["fixed_size"]
        self.assertEqual(strategy["retrieval_seconds"], 0.3)
        self.assertIsNone(strategy["ranking_seconds"])
        self.assertIsNone(strategy["metric_calculation_seconds"])
        self.assertIsNone(strategy["result_construction_seconds"])
        serialized = json.loads(json.dumps(overall))
        self.assertIsNone(serialized["strategies"]["fixed_size"]["ranking_seconds"])


if __name__ == "__main__":
    unittest.main()
