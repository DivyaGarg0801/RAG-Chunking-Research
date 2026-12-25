"""Run the controlled eight-manual BGE-small experiment with logical-unit v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import run_controlled_four_manual_bge_v2 as bge
from scripts import run_controlled_four_manual_experiment as controlled
from src.chunking.logical import logical_unit_chunk_v2
from src.chunking.semantic import load_sentence_model
from src.ingestion.extraction_artifact import load_extraction_artifact


MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
SEMANTIC_MODEL_REVISION = controlled.MODEL_REVISION
MODEL_MAX_TOKENS = 512
EXPECTED_DIMENSIONS = 384
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 32
STRATEGIES = (
    "fixed_size",
    "recursive",
    "semantic",
    "structure",
    "logical_unit",
    "logical_unit_v2",
)
K_VALUES = controlled.K_VALUES
MAX_K = max(K_VALUES)
PHASE_TIMING_FIELDS = (
    "ranking_seconds",
    "metric_calculation_seconds",
    "result_construction_seconds",
)
TIMING_SEMANTICS = {
    "historical_retrieval_seconds": (
        "Legacy combined retrieval/ranking/metric/result-construction timing."
    ),
    "future_retrieval_seconds": (
        "Cosine similarity computation only."
    ),
    "comparison": "not_directly_comparable",
    "unavailable_phase_timings": "null",
}
OLD_OUTPUT_DIRECTORY = ROOT / "results" / "bge_small_v2"
OUTPUT_DIRECTORY = ROOT / "results" / "bge_small_v2_eight_manual"
NEW_MANUALS = {
    "dsp": {
        "source_document": "DSP Lab Manual.pdf",
        "pdf": ROOT / "data" / "raw" / "DSP Lab Manual.pdf",
        "extraction": (
            ROOT
            / "data"
            / "processed"
            / "dsp_lab_manual"
            / "extracted_pages.json"
        ),
        "dataset": (
            ROOT
            / "data"
            / "processed"
            / "dsp_lab_manual"
            / "evaluation"
            / "dsp_questions_final_with_line_numbers.json"
        ),
    },
    "electrical_circuits": {
        "source_document": "Electrical Circuits Lab Manual.pdf",
        "pdf": (
            ROOT
            / "data"
            / "raw"
            / "Electrical Circuits Lab Manual.pdf"
        ),
        "extraction": (
            ROOT
            / "data"
            / "processed"
            / "electrical_circuits_lab_manual"
            / "extracted_pages.json"
        ),
        "dataset": (
            ROOT
            / "data"
            / "processed"
            / "electrical_circuits_lab_manual"
            / "evaluation"
            / "electrical_circuits_questions_final_with_line_numbers.json"
        ),
    },
    "mdprototyping": {
        "source_document": "MDPrototyping Lab Manual.pdf",
        "pdf": (
            ROOT
            / "data"
            / "raw"
            / "MDPrototyping Lab Manual.pdf"
        ),
        "extraction": (
            ROOT
            / "data"
            / "processed"
            / "mdprototyping_lab_manual"
            / "extracted_pages.json"
        ),
        "dataset": (
            ROOT
            / "data"
            / "processed"
            / "mdprototyping_lab_manual"
            / "evaluation"
            / "mdprototyping_questions_final_with_line_numbers.json"
        ),
    },
    "mpmc": {
        "source_document": "MPMC Lab manual.pdf",
        "pdf": ROOT / "data" / "raw" / "MPMC Lab manual.pdf",
        "extraction": (
            ROOT
            / "data"
            / "processed"
            / "mpmc_lab_manual"
            / "extracted_pages.json"
        ),
        "dataset": (
            ROOT
            / "data"
            / "processed"
            / "mpmc_lab_manual"
            / "evaluation"
            / "mpmc_questions_final_with_line_numbers.json"
        ),
    },
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_controlled_dataset(
    manual_id: str,
    document: Any,
    dataset_path: Path,
) -> dict[str, Any]:
    source = _read_json(dataset_path)
    questions = []
    for source_question in source["questions"]:
        evidence_records = []
        for evidence_index, source_evidence in enumerate(
            source_question["evidence"],
            start=1,
        ):
            located = controlled.locate_evidence(
                document,
                source_evidence,
                source_evidence.get("pdf_page"),
            )
            if located is None:
                raise ValueError(
                    f"Could not locate evidence: "
                    f"{source_question['question_id']}/{evidence_index}"
                )
            evidence_records.append({
                "evidence_id": (
                    f"{source_question['question_id']}_E{evidence_index:03d}"
                ),
                "pdf_page": located["pdf_page"],
                "extracted_text_page": located["extracted_text_page"],
                "start_offset": located["start_offset"],
                "end_offset": located["end_offset"],
                "evidence_text": located["evidence_text"],
                "relevance": source_evidence.get("relevance", "primary"),
                "annotation_status": source.get(
                    "annotation_status",
                    "draft",
                ),
                "provenance": "controlled_extracted_text",
                "validation_status": "validated",
            })
        questions.append({
            "question_id": source_question["question_id"],
            "experiment_id": source_question.get("experiment_id"),
            "question": source_question["question"],
            "question_type": source_question.get("question_type", "unknown"),
            "expected_answer": source_question.get("expected_answer", ""),
            "evidence": evidence_records,
        })
    return {
        "dataset_name": source.get(
            "dataset_name",
            f"{manual_id} controlled dataset",
        ),
        "version": "1.0",
        "source_document": source["source_document"],
        "manual_id": manual_id,
        "annotation_status": source.get("annotation_status", "draft"),
        "questions": questions,
    }


def _load_new_manual_inputs(
    tokenizer: Any,
    semantic_model: Any,
) -> dict[str, dict[str, Any]]:
    manual_inputs = {}
    for manual_id, spec in NEW_MANUALS.items():
        document = load_extraction_artifact(spec["extraction"])
        dataset = _load_controlled_dataset(
            manual_id,
            document,
            spec["dataset"],
        )
        validation = controlled.validate_dataset(dataset, document)
        if not validation["passed"] or validation["question_count"] != 20:
            raise ValueError(
                f"Dataset validation failed for {manual_id}: "
                f"{validation['critical_errors']}"
            )

        previous_manual = controlled.MANUALS.get(manual_id)
        controlled.MANUALS[manual_id] = {
            "pdf": spec["source_document"],
        }
        try:
            chunk_runs = controlled.chunk_document(
                manual_id,
                document,
                semantic_model,
            )
        finally:
            if previous_manual is None:
                del controlled.MANUALS[manual_id]
            else:
                controlled.MANUALS[manual_id] = previous_manual

        logical_started = time.perf_counter()
        logical_v2 = logical_unit_chunk_v2(
            document.text,
            MODEL_MAX_TOKENS,
            token_counter=lambda text: bge._token_count(tokenizer, text),
            token_offsets=lambda text: bge._token_offsets(tokenizer, text),
            page_break_offsets=document.page_break_offsets,
            source_document=spec["source_document"],
        )
        logical_elapsed = time.perf_counter() - logical_started
        logical_chunks = []
        for chunk in logical_v2:
            if bge._token_count(tokenizer, chunk.text) != chunk.token_count:
                raise ValueError(
                    f"BGE token count mismatch: {manual_id}/{chunk.chunk_index}"
                )
            record = asdict(chunk)
            record["source_page_numbers"] = list(chunk.source_page_numbers)
            record["section_headings"] = list(chunk.section_headings)
            logical_chunks.append(record)
        chunk_runs["logical_unit_v2"] = {
            "chunks": logical_chunks,
            "elapsed_seconds": logical_elapsed,
            "source_chunk_artifact": str(spec["extraction"].relative_to(ROOT)),
        }

        maximum_sizes = {
            "fixed_size": 1000,
            "recursive": 1000,
            "semantic": 1000,
            "structure": 1500,
            "logical_unit": 1500,
        }
        overlaps = {
            "fixed_size": 150,
            "recursive": 0,
            "semantic": 0,
            "structure": 0,
            "logical_unit": 0,
        }
        for strategy in STRATEGIES:
            chunks = chunk_runs[strategy]["chunks"]
            chunk_runs[strategy]["source_chunk_artifact"] = str(
                spec["extraction"].relative_to(ROOT)
            )
            validation_result = controlled.validate_chunks(
                document.text,
                document,
                strategy,
                chunks,
                maximum_sizes.get(strategy),
                overlaps.get(strategy, 0),
            )
            if not validation_result["passed"]:
                raise ValueError(
                    f"Chunk validation failed for {manual_id}/{strategy}: "
                    f"{validation_result['critical_errors']}"
                )

        mappings = controlled.map_evidence(
            document,
            dataset,
            chunk_runs,
        )
        for strategy in STRATEGIES:
            bge._validate_mapping(
                manual_id,
                strategy,
                mappings[strategy],
                dataset,
                chunk_runs[strategy]["chunks"],
            )

        source_manifest = {
            "source_pdf": spec["source_document"],
            "source_pdf_sha256": _sha256_file(spec["pdf"]),
            "extracted_text_sha256": _sha256_text(document.text),
        }
        input_hashes = {
            "extracted_text": _sha256_file(spec["extraction"]),
            "question_dataset": _sha256_file(spec["dataset"]),
            "source_pdf": _sha256_file(spec["pdf"]),
        }
        manual_inputs[manual_id] = {
            "document": document,
            "dataset": dataset,
            "validation": validation,
            "source_manifest": source_manifest,
            "chunk_runs": chunk_runs,
            "mappings": mappings,
            "input_hashes": input_hashes,
        }
    return manual_inputs


def _run_new_manuals(
    model: Any,
    tokenizer: Any,
    manual_inputs: dict[str, dict[str, Any]],
    model_load_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    embedding_metadata = bge._embedding_metadata(model)
    resolved_model_revision = embedding_metadata["model_revision"]
    embedding_metadata["model_revision"] = MODEL_REVISION
    embedding_metadata["resolved_model_revision"] = resolved_model_revision
    embedding_metadata["model_revision_source"] = "pinned_argument"
    run_id = datetime.now(timezone.utc).strftime(
        "bge_small_v2_eight_manual_%Y%m%dT%H%M%SZ"
    )
    embedding_artifact = {
        "run_id": run_id,
        "model": embedding_metadata,
        "manuals": {},
    }
    retrieval_output = {
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "top_k": MAX_K,
        "manuals": {},
    }
    evaluation_output = {
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "k_values": list(K_VALUES),
        "manual_count": len(manual_inputs),
        "question_count": sum(
            len(data["dataset"]["questions"])
            for data in manual_inputs.values()
        ),
        "evidence_passage_count": sum(
            data["validation"]["evidence_count"]
            for data in manual_inputs.values()
        ),
        "model_load_seconds": model_load_seconds,
        "manuals": {},
        "per_question_metrics": [],
    }
    query_embedding_seconds = {}

    for manual_id, data in manual_inputs.items():
        dataset = data["dataset"]
        questions = dataset["questions"]
        query_texts = [
            QUERY_INSTRUCTION + question["question"]
            for question in questions
        ]
        query_counts = [
            bge._token_count(tokenizer, text) for text in query_texts
        ]
        if any(count > MODEL_MAX_TOKENS for count in query_counts):
            raise ValueError(f"Query exceeds BGE limit: {manual_id}")

        query_started = time.perf_counter()
        query_vectors = model.encode(
            query_texts,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
            device="cpu",
        )
        query_embedding_seconds[manual_id] = (
            time.perf_counter() - query_started
        )
        if (
            query_vectors.shape != (len(questions), EXPECTED_DIMENSIONS)
            or not np.isfinite(query_vectors).all()
        ):
            raise ValueError(f"Invalid query embeddings: {manual_id}")

        manual_embeddings = {
            "questions": [
                {
                    "question_id": question["question_id"],
                    "token_count": token_count,
                    "embedding": vector.astype(np.float32).tolist(),
                }
                for question, token_count, vector in zip(
                    questions,
                    query_counts,
                    query_vectors,
                )
            ],
            "strategies": {},
        }
        manual_retrieval = {"strategies": {}}
        manual_evaluation = {
            "question_count": len(questions),
            "evidence_passage_count": data["validation"]["evidence_count"],
            "query_embedding_seconds": query_embedding_seconds[manual_id],
            "strategies": {},
        }

        for strategy in STRATEGIES:
            run = data["chunk_runs"][strategy]
            chunks = run["chunks"]
            mapping = data["mappings"][strategy]
            embedding_started = time.perf_counter()
            chunk_vectors, token_audits = bge._encode_chunks(
                model,
                tokenizer,
                chunks,
            )
            embedding_seconds = time.perf_counter() - embedding_started
            chunk_ids = [
                f"{manual_id}:{strategy}:{chunk['chunk_index']:05d}"
                for chunk in chunks
            ]
            embedding_records = []
            for chunk, chunk_id, vector, audit in zip(
                chunks,
                chunk_ids,
                chunk_vectors,
                token_audits,
            ):
                metadata = {
                    key: value
                    for key, value in chunk.items()
                    if key not in {
                        "text",
                        "chunk_index",
                        "start_offset",
                        "end_offset",
                        "source_page_numbers",
                    }
                }
                embedding_records.append({
                    "chunk_id": chunk_id,
                    "chunk_index": chunk["chunk_index"],
                    "source_start_offset": chunk["start_offset"],
                    "source_end_offset": chunk["end_offset"],
                    "source_page_numbers": chunk["source_page_numbers"],
                    "chunk_metadata": metadata,
                    **audit,
                    "embedding": vector,
                })

            matrix = np.asarray(chunk_vectors, dtype=np.float32)
            interval_data = controlled.build_question_chunk_intervals(mapping)
            if matrix.shape != (len(chunks), EXPECTED_DIMENSIONS):
                raise ValueError(
                    f"Embedding/chunk alignment failed: {manual_id}/{strategy}"
                )

            retrieval_started = time.perf_counter()
            similarities = controlled.cosine_rank(query_vectors, matrix)
            retrieval_seconds = time.perf_counter() - retrieval_started
            strategy_rankings = []
            metric_observations = {
                k: {
                    "Evidence Coverage@K": [],
                    "Evidence Hit@K": [],
                    "MRR@K": [],
                    "nDCG@K": [],
                    "GNCDCG@K": [],
                }
                for k in K_VALUES
            }
            ranking_seconds = 0.0
            metric_calculation_seconds = 0.0
            result_construction_seconds = 0.0
            for question_index, question in enumerate(questions):
                ranking_started = time.perf_counter()
                ranked_positions = (
                    np.argsort(
                        -similarities[question_index],
                        kind="stable",
                    ) + 1
                ).tolist()
                ranking_seconds += time.perf_counter() - ranking_started

                result_started = time.perf_counter()
                evidence_ids = [
                    evidence["evidence_id"]
                    for evidence in question["evidence"]
                ]
                top_results = [
                    {
                        "rank": rank,
                        "chunk_id": chunk_ids[position - 1],
                        "chunk_index": chunks[position - 1]["chunk_index"],
                        "cosine_similarity": float(
                            similarities[question_index, position - 1]
                        ),
                    }
                    for rank, position in enumerate(
                        ranked_positions[:MAX_K],
                        start=1,
                    )
                ]
                strategy_rankings.append({
                    "question_id": question["question_id"],
                    "evidence_ids": evidence_ids,
                    "results": top_results,
                })
                result_construction_seconds += (
                    time.perf_counter() - result_started
                )

                question_metrics = {
                    "manual_id": manual_id,
                    "strategy": strategy,
                    "question_id": question["question_id"],
                    "metrics_at_k": {},
                }
                for k in K_VALUES:
                    metric_started = time.perf_counter()
                    metrics = controlled.calculate_retrieval_metrics(
                        ranked_positions,
                        interval_data[question["question_id"]],
                        len(chunks),
                        k,
                    )
                    metric_calculation_seconds += (
                        time.perf_counter() - metric_started
                    )
                    question_metrics["metrics_at_k"][str(k)] = metrics
                    for metric_name, value in metrics.items():
                        metric_observations[k][metric_name].append(value)
                evaluation_output["per_question_metrics"].append(
                    question_metrics
                )
            aggregate_metrics = {
                str(k): {
                    name: float(np.mean(values))
                    for name, values in metric_observations[k].items()
                }
                for k in K_VALUES
            }
            character_lengths = [len(chunk["text"]) for chunk in chunks]
            contained = mapping["single_chunk_containment_count"]
            total_evidence = mapping["total_evidence_passages"]
            manual_embeddings["strategies"][strategy] = {
                "source_chunk_artifact": run["source_chunk_artifact"],
                "chunk_count": len(chunks),
                "chunks": embedding_records,
            }
            manual_retrieval["strategies"][strategy] = {
                "question_count": len(questions),
                "top_k": MAX_K,
                "rankings": strategy_rankings,
            }
            manual_evaluation["strategies"][strategy] = {
                "chunk_count": len(chunks),
                "mean_chunk_characters": float(np.mean(character_lengths)),
                "min_chunk_characters": int(np.min(character_lengths)),
                "max_chunk_characters": int(np.max(character_lengths)),
                "std_chunk_characters": float(np.std(character_lengths)),
                "single_chunk_evidence_containment": {
                    "contained_passages": contained,
                    "total_passages": total_evidence,
                    "rate": contained / total_evidence if total_evidence else 0.0,
                },
                "chunk_generation_seconds": run["elapsed_seconds"],
                "embedding_seconds": embedding_seconds,
                "retrieval_seconds": retrieval_seconds,
                "retrieval_seconds_per_question": (
                    retrieval_seconds / len(questions) if questions else 0.0
                ),
                "ranking_seconds": ranking_seconds,
                "ranking_seconds_per_question": (
                    ranking_seconds / len(questions) if questions else 0.0
                ),
                "metric_calculation_seconds": metric_calculation_seconds,
                "result_construction_seconds": result_construction_seconds,
                "over_limit_canonical_chunks": sum(
                    audit["embedding_window_count"] > 1
                    for audit in token_audits
                ),
                "maximum_canonical_chunk_tokens": max(
                    (audit["token_count"] for audit in token_audits),
                    default=0,
                ),
                "metrics_at_k": aggregate_metrics,
            }

        embedding_artifact["manuals"][manual_id] = manual_embeddings
        retrieval_output["manuals"][manual_id] = manual_retrieval
        evaluation_output["manuals"][manual_id] = manual_evaluation

    evaluation_output["embedding_metadata"] = embedding_metadata
    evaluation_output["query_embedding_seconds_by_manual"] = (
        query_embedding_seconds
    )
    source_inputs = {
        manual_id: {
            "source_pdf": data["source_manifest"]["source_pdf"],
            "source_pdf_sha256": data["source_manifest"][
                "source_pdf_sha256"
            ],
            "extracted_text_sha256": data["source_manifest"][
                "extracted_text_sha256"
            ],
            "question_count": data["validation"]["question_count"],
            "evidence_count": data["validation"]["evidence_count"],
            "artifact_sha256": data["input_hashes"],
        }
        for manual_id, data in manual_inputs.items()
    }
    config_output = {
        "experiment": "controlled_eight_manual_bge_small_logical_unit_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "model": embedding_metadata,
        "retrieval": {
            "similarity": "cosine",
            "k_values": list(K_VALUES),
            "chunk_relevance_threshold": controlled.CHUNK_RELEVANCE_THRESHOLD,
            "evidence_hit_threshold": controlled.EVIDENCE_HIT_THRESHOLD,
            "query_count": evaluation_output["question_count"],
            "evidence_passage_count": evaluation_output[
                "evidence_passage_count"
            ],
        },
        "source_inputs": source_inputs,
        "runtime": {
            "device": "cpu",
            "model_load_seconds": model_load_seconds,
        },
        "model_revisions": {
            "bge_embedding": {
                "model_name": MODEL_NAME,
                "revision": MODEL_REVISION,
            },
            "semantic_chunking": {
                "model_name": controlled.MODEL_NAME,
                "revision": SEMANTIC_MODEL_REVISION,
            },
        },
        "timing_semantics": TIMING_SEMANTICS,
    }
    return embedding_artifact, retrieval_output, evaluation_output, config_output


def _augment_old_chunk_statistics(
    evaluation: dict[str, Any],
    embedding: dict[str, Any],
) -> None:
    for manual_id, manual_data in evaluation["manuals"].items():
        for strategy, strategy_data in manual_data["strategies"].items():
            chunks = embedding["manuals"][manual_id]["strategies"][strategy]["chunks"]
            lengths = [
                chunk["source_end_offset"] - chunk["source_start_offset"]
                for chunk in chunks
            ]
            strategy_data["min_chunk_characters"] = int(np.min(lengths))
            strategy_data["max_chunk_characters"] = int(np.max(lengths))
            strategy_data["std_chunk_characters"] = float(np.std(lengths))


def _mark_unavailable_phase_timings(evaluation: dict[str, Any]) -> None:
    """Record unavailable legacy phase timings explicitly as null."""
    for manual_data in evaluation["manuals"].values():
        for strategy_data in manual_data["strategies"].values():
            for field in PHASE_TIMING_FIELDS:
                strategy_data.setdefault(field, None)


def _aggregate_phase_timing(values: list[float | None]) -> float | None:
    """Sum measured phase times; retain null when any phase is unavailable."""
    if any(value is None for value in values):
        return None
    return float(sum(values))


def _build_overall(
    evaluation: dict[str, Any],
    embedding: dict[str, Any],
) -> dict[str, Any]:
    overall = {"strategies": {}}
    for strategy in STRATEGIES:
        records = [
            record
            for record in evaluation["per_question_metrics"]
            if record["strategy"] == strategy
        ]
        metrics_at_k = {}
        for k in K_VALUES:
            metrics_at_k[str(k)] = {
                metric: float(np.mean([
                    record["metrics_at_k"][str(k)][metric]
                    for record in records
                ]))
                for metric in (
                    "Evidence Coverage@K",
                    "Evidence Hit@K",
                    "MRR@K",
                    "nDCG@K",
                    "GNCDCG@K",
                )
            }

        chunk_lengths = []
        chunk_counts = 0
        chunk_generation = 0.0
        embedding_seconds = 0.0
        retrieval_seconds = 0.0
        ranking_seconds_values: list[float | None] = []
        metric_calculation_seconds_values: list[float | None] = []
        result_construction_seconds_values: list[float | None] = []
        contained = 0
        total_evidence = 0
        for manual_id, manual_data in evaluation["manuals"].items():
            strategy_data = manual_data["strategies"][strategy]
            chunk_counts += strategy_data["chunk_count"]
            chunk_generation += strategy_data["chunk_generation_seconds"]
            embedding_seconds += strategy_data["embedding_seconds"]
            retrieval_seconds += strategy_data["retrieval_seconds"]
            ranking_seconds_values.append(
                strategy_data.get("ranking_seconds")
            )
            metric_calculation_seconds_values.append(
                strategy_data.get("metric_calculation_seconds")
            )
            result_construction_seconds_values.append(
                strategy_data.get("result_construction_seconds")
            )
            containment = strategy_data["single_chunk_evidence_containment"]
            contained += containment["contained_passages"]
            total_evidence += containment["total_passages"]
            chunk_lengths.extend(
                chunk["source_end_offset"] - chunk["source_start_offset"]
                for chunk in embedding["manuals"][manual_id]["strategies"][
                    strategy
                ]["chunks"]
            )
        overall["strategies"][strategy] = {
            "question_count": len(records),
            "chunk_count": chunk_counts,
            "mean_chunk_characters": float(np.mean(chunk_lengths)),
            "min_chunk_characters": int(np.min(chunk_lengths)),
            "max_chunk_characters": int(np.max(chunk_lengths)),
            "std_chunk_characters": float(np.std(chunk_lengths)),
            "single_chunk_evidence_containment": {
                "contained_passages": contained,
                "total_passages": total_evidence,
                "rate": contained / total_evidence if total_evidence else 0.0,
            },
            "chunk_generation_seconds": chunk_generation,
            "embedding_seconds": embedding_seconds,
            "retrieval_seconds": retrieval_seconds,
            "retrieval_seconds_per_question": (
                retrieval_seconds / len(records) if records else 0.0
            ),
            "ranking_seconds": _aggregate_phase_timing(
                ranking_seconds_values
            ),
            "metric_calculation_seconds": _aggregate_phase_timing(
                metric_calculation_seconds_values
            ),
            "result_construction_seconds": _aggregate_phase_timing(
                result_construction_seconds_values
            ),
            "metrics_at_k": metrics_at_k,
        }
    return overall


def _combine_outputs(
    old_embedding: dict[str, Any],
    old_retrieval: dict[str, Any],
    old_evaluation: dict[str, Any],
    old_config: dict[str, Any],
    new_embedding: dict[str, Any],
    new_retrieval: dict[str, Any],
    new_evaluation: dict[str, Any],
    new_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    _mark_unavailable_phase_timings(old_evaluation)
    _augment_old_chunk_statistics(old_evaluation, old_embedding)
    run_id = datetime.now(timezone.utc).strftime(
        "bge_small_v2_eight_manual_%Y%m%dT%H%M%SZ"
    )
    embedding = {
        "run_id": run_id,
        "model": old_embedding["model"],
        "manuals": {
            **old_embedding["manuals"],
            **new_embedding["manuals"],
        },
    }
    retrieval = {
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "top_k": MAX_K,
        "manuals": {
            **old_retrieval["manuals"],
            **new_retrieval["manuals"],
        },
    }
    evaluation = {
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "k_values": list(K_VALUES),
        "manual_count": 8,
        "question_count": (
            old_evaluation["question_count"]
            + new_evaluation["question_count"]
        ),
        "evidence_passage_count": (
            old_evaluation["evidence_passage_count"]
            + new_evaluation["evidence_passage_count"]
        ),
        "model_load_seconds": (
            old_evaluation["model_load_seconds"]
            + new_evaluation["model_load_seconds"]
        ),
        "manuals": {
            **old_evaluation["manuals"],
            **new_evaluation["manuals"],
        },
        "per_question_metrics": (
            old_evaluation["per_question_metrics"]
            + new_evaluation["per_question_metrics"]
        ),
        "embedding_metadata": old_embedding["model"],
        "query_embedding_seconds_by_manual": {
            **old_evaluation["query_embedding_seconds_by_manual"],
            **new_evaluation["query_embedding_seconds_by_manual"],
        },
    }
    evaluation["overall"] = _build_overall(evaluation, embedding)

    combined_model = dict(old_embedding["model"])
    combined_model["model_revision"] = MODEL_REVISION
    combined_model["requested_model_revision"] = MODEL_REVISION
    combined_model["resolved_model_revision"] = (
        old_embedding["model"].get("model_revision")
    )
    combined_model["model_revision_source"] = "pinned_argument"

    config = {
        "experiment": "controlled_eight_manual_bge_small_logical_unit_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "model": combined_model,
        "retrieval": {
            "similarity": "cosine",
            "k_values": list(K_VALUES),
            "chunk_relevance_threshold": controlled.CHUNK_RELEVANCE_THRESHOLD,
            "evidence_hit_threshold": controlled.EVIDENCE_HIT_THRESHOLD,
            "query_count": evaluation["question_count"],
            "evidence_passage_count": evaluation[
                "evidence_passage_count"
            ],
        },
        "chunking": {
            **old_config["chunking"],
            "new_manual_generation": "in_memory",
            "new_manual_semantic_model": controlled.MODEL_NAME,
            "new_manual_semantic_model_revision": (
                SEMANTIC_MODEL_REVISION
            ),
        },
        "source_inputs": {
            **old_config["source_inputs"],
            **new_config["source_inputs"],
        },
        "runtime": {
            "device": "cpu",
            "previous_four_manual_model_load_seconds": (
                old_evaluation["model_load_seconds"]
            ),
            "new_four_manual_model_load_seconds": (
                new_evaluation["model_load_seconds"]
            ),
            "combined_model_load_seconds": evaluation[
                "model_load_seconds"
            ],
        },
        "model_revisions": {
            "bge_embedding": {
                "model_name": MODEL_NAME,
                "revision": MODEL_REVISION,
            },
            "semantic_chunking": {
                "model_name": controlled.MODEL_NAME,
                "revision": SEMANTIC_MODEL_REVISION,
            },
        },
        "timing_semantics": TIMING_SEMANTICS,
    }
    return embedding, retrieval, evaluation, config


def _validate_combined(
    embedding: dict[str, Any],
    retrieval: dict[str, Any],
    evaluation: dict[str, Any],
) -> None:
    if len(embedding["manuals"]) != 8:
        raise ValueError("Expected eight embedding manuals.")
    if len(retrieval["manuals"]) != 8:
        raise ValueError("Expected eight retrieval manuals.")
    if len(evaluation["manuals"]) != 8:
        raise ValueError("Expected eight evaluation manuals.")
    if evaluation["question_count"] != 160:
        raise ValueError("Expected 160 questions.")
    if len(evaluation["per_question_metrics"]) != 960:
        raise ValueError("Expected 960 per-question metric records.")
    ranking_count = sum(
        len(strategy["rankings"])
        for manual in retrieval["manuals"].values()
        for strategy in manual["strategies"].values()
    )
    if ranking_count != 960:
        raise ValueError("Expected 960 question-level rankings.")
    for manual in embedding["manuals"].values():
        if set(manual["strategies"]) != set(STRATEGIES):
            raise ValueError("A manual does not contain all six strategies.")
    if evaluation["k_values"] != list(K_VALUES):
        raise ValueError("K values differ from the required values.")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the controlled eight-manual BGE experiment.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=OUTPUT_DIRECTORY,
        help="New experiment output directory. Existing directories are refused.",
    )
    parser.add_argument(
        "--old-output-directory",
        type=Path,
        default=OLD_OUTPUT_DIRECTORY,
        help="Directory containing the existing four-manual BGE outputs.",
    )
    return parser


def _validate_output_directory(output_directory: Path) -> None:
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {output_directory}"
        )


def _write_output_directory(
    output_directory: Path,
    output_files: dict[str, dict[str, Any]],
) -> None:
    """Write all files to staging, then atomically rename the directory."""
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".bge_small_v2_eight_manual_staging_",
        dir=output_directory.parent,
    ) as temporary_directory:
        staging = Path(temporary_directory)
        for filename, data in output_files.items():
            _write_json(staging / filename, data)
        _validate_output_directory(output_directory)
        staging.rename(output_directory)


def main(argv: list[str] | None = None) -> None:
    from sentence_transformers import SentenceTransformer

    args = build_parser().parse_args(argv)
    output_directory = args.output_directory.expanduser().resolve()
    old_output_directory = args.old_output_directory.expanduser().resolve()
    _validate_output_directory(output_directory)
    required = [
        old_output_directory / "embedding_artifact.json",
        old_output_directory / "retrieval_results.json",
        old_output_directory / "evaluation_results.json",
        old_output_directory / "experiment_config.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Existing four-manual BGE outputs are required: {missing}"
        )

    old_embedding = _read_json(required[0])
    old_retrieval = _read_json(required[1])
    old_evaluation = _read_json(required[2])
    old_config = _read_json(required[3])
    if (
        old_evaluation["manual_count"] != 4
        or old_evaluation["question_count"] != 80
        or len(old_evaluation["per_question_metrics"]) != 480
    ):
        raise ValueError("Existing four-manual BGE outputs are incomplete.")

    model_started = time.perf_counter()
    model = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu",
    )
    model_load_seconds = time.perf_counter() - model_started
    model.max_seq_length = MODEL_MAX_TOKENS
    if (
        model.max_seq_length != MODEL_MAX_TOKENS
        or model.get_sentence_embedding_dimension() != EXPECTED_DIMENSIONS
        or not getattr(model.tokenizer, "is_fast", False)
    ):
        raise ValueError("BGE model configuration failed validation.")

    semantic_started = time.perf_counter()
    semantic_model = load_sentence_model(
        controlled.MODEL_NAME,
        device="cpu",
        revision=SEMANTIC_MODEL_REVISION,
    )
    semantic_model_load_seconds = time.perf_counter() - semantic_started
    manual_inputs = _load_new_manual_inputs(
        model.tokenizer,
        semantic_model,
    )
    new_outputs = _run_new_manuals(
        model,
        model.tokenizer,
        manual_inputs,
        model_load_seconds,
    )
    new_embedding, new_retrieval, new_evaluation, new_config = new_outputs
    combined = _combine_outputs(
        old_embedding,
        old_retrieval,
        old_evaluation,
        old_config,
        new_embedding,
        new_retrieval,
        new_evaluation,
        new_config,
    )
    embedding, retrieval, evaluation, config = combined
    config["runtime"]["semantic_chunking_model_load_seconds"] = (
        semantic_model_load_seconds
    )
    _validate_combined(embedding, retrieval, evaluation)

    _write_output_directory(
        output_directory,
        {
            "embedding_artifact.json": embedding,
            "retrieval_results.json": retrieval,
            "evaluation_results.json": evaluation,
            "experiment_config.json": config,
        },
    )

    del model
    del semantic_model
    print(
        f"Completed eight manuals and all six strategies: "
        f"{output_directory}"
    )


if __name__ == "__main__":
    main()
