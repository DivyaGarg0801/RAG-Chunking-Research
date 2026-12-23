"""Run the controlled four-manual BGE-small experiment with logical-unit v2."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_controlled_four_manual_experiment as controlled
from src.chunking.logical import logical_unit_chunk_v2, token_aware_ranges
from src.ingestion.extraction_artifact import load_extraction_artifact


MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_MAX_TOKENS = 512
EXPECTED_DIMENSIONS = 384
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 32
MANUAL_IDS = (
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
    "logical_unit_v2",
)
K_VALUES = controlled.K_VALUES
MAX_K = max(K_VALUES)
INPUT_ROOT = ROOT / "experiments" / "results" / "controlled_four_manual"
INPUT_CONFIG_PATH = INPUT_ROOT / "config" / "standardized_chunking_config.json"
OUTPUT_DIRECTORY = ROOT / "results" / "bge_small_v2"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _token_count(tokenizer: Any, text: str) -> int:
    return len(tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
    )["input_ids"])


def _token_offsets(tokenizer: Any, text: str) -> list[tuple[int, int]]:
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "BGE-small requires a fast tokenizer for lossless token offsets."
        )
    result = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    return [
        (int(start), int(end))
        for start, end in result["offset_mapping"]
        if end > start
    ]


def _validate_mapping(
    manual_id: str,
    strategy: str,
    mapping: dict[str, Any],
    dataset: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> None:
    expected = {
        evidence["evidence_id"]: (
            question["question_id"],
            evidence["start_offset"],
            evidence["end_offset"],
        )
        for question in dataset["questions"]
        for evidence in question["evidence"]
    }
    records = mapping.get("evidence_records")
    if (
        mapping.get("strategy") != strategy
        or mapping.get("total_evidence_passages") != len(expected)
        or not isinstance(records, list)
        or len(records) != len(expected)
    ):
        raise ValueError(f"Evidence mapping is incomplete: {manual_id}/{strategy}")
    if mapping.get("unmapped_passages") != 0:
        raise ValueError(f"Unmapped evidence exists: {manual_id}/{strategy}")

    observed_ids = set()
    for record in records:
        evidence_id = record.get("evidence_id")
        observed_ids.add(evidence_id)
        if evidence_id not in expected:
            raise ValueError(
                f"Unexpected evidence ID in {manual_id}/{strategy}: {evidence_id}"
            )
        question_id, start, end = expected[evidence_id]
        if (
            record.get("manual_id") != manual_id
            or record.get("question_id") != question_id
            or record.get("start_offset") != start
            or record.get("end_offset") != end
        ):
            raise ValueError(
                f"Evidence reference mismatch in {manual_id}/{strategy}: "
                f"{evidence_id}"
            )
        for relevant in record.get("relevant_chunks", []):
            position = relevant.get("chunk_position")
            if (
                not isinstance(position, int)
                or not 1 <= position <= len(chunks)
            ):
                raise ValueError(
                    f"Invalid mapped chunk position in {manual_id}/{strategy}"
                )
            chunk = chunks[position - 1]
            if (
                relevant.get("chunk_start_offset") != chunk["start_offset"]
                or relevant.get("chunk_end_offset") != chunk["end_offset"]
                or relevant.get("chunk_index") not in (None, chunk["chunk_index"])
            ):
                raise ValueError(
                    f"Evidence mapping no longer aligns with chunks: "
                    f"{manual_id}/{strategy}/{position}"
                )
    if observed_ids != set(expected):
        raise ValueError(f"Evidence IDs differ in {manual_id}/{strategy}")


def _load_manual_inputs(
    manual_id: str,
    tokenizer: Any,
    chunking_config: dict[str, Any],
) -> dict[str, Any]:
    manual_dir = INPUT_ROOT / manual_id
    extraction_path = manual_dir / "extracted_text.json"
    dataset_path = manual_dir / "question_dataset.json"
    document = load_extraction_artifact(extraction_path)
    dataset = _read_json(dataset_path)
    validation = controlled.validate_dataset(dataset, document)
    if not validation["passed"]:
        raise ValueError(
            f"Dataset validation failed for {manual_id}: "
            f"{validation['critical_errors']}"
        )
    if validation["question_count"] != 20:
        raise ValueError(
            f"Expected 20 questions for {manual_id}, "
            f"found {validation['question_count']}"
        )

    chunk_runs: dict[str, dict[str, Any]] = {}
    mappings: dict[str, dict[str, Any]] = {}
    input_hashes: dict[str, str] = {
        "extracted_text": _sha256_file(extraction_path),
        "question_dataset": _sha256_file(dataset_path),
    }
    source_manifest_path = manual_dir / "source_manifest.json"
    source_manifest = _read_json(source_manifest_path)

    for strategy in STRATEGIES[:-1]:
        chunk_path = manual_dir / "chunks" / f"{strategy}_chunks.json"
        mapping_path = (
            manual_dir
            / "evidence_mapping"
            / f"{strategy}_evidence_mapping.json"
        )
        chunk_data = _read_json(chunk_path)
        chunks = chunk_data.get("chunks")
        if (
            chunk_data.get("manual_id") != manual_id
            or chunk_data.get("strategy") != strategy
            or chunk_data.get("source_text_sha256")
            != source_manifest["extracted_text_sha256"]
            or not isinstance(chunks, list)
        ):
            raise ValueError(f"Canonical chunk artifact mismatch: {manual_id}/{strategy}")
        settings = chunking_config["strategies"][strategy]
        maximum_size = settings.get(
            "chunk_size",
            settings.get("maximum_chunk_size"),
        )
        overlap = settings.get("overlap", 0)
        validation_result = controlled.validate_chunks(
            document.text,
            document,
            strategy,
            chunks,
            maximum_size,
            overlap,
        )
        if not validation_result["passed"]:
            raise ValueError(
                f"Chunk validation failed for {manual_id}/{strategy}: "
                f"{validation_result['critical_errors']}"
            )

        mapping = _read_json(mapping_path)
        _validate_mapping(manual_id, strategy, mapping, dataset, chunks)
        chunk_runs[strategy] = {
            "chunks": chunks,
            "elapsed_seconds": chunk_data["execution_time_seconds"],
            "source_chunk_artifact": str(chunk_path.relative_to(ROOT)),
        }
        mappings[strategy] = mapping
        input_hashes[f"{strategy}_chunks"] = _sha256_file(chunk_path)
        input_hashes[f"{strategy}_evidence_mapping"] = _sha256_file(mapping_path)

    logical_started = time.perf_counter()
    logical_v2 = logical_unit_chunk_v2(
        document.text,
        MODEL_MAX_TOKENS,
        token_counter=lambda text: _token_count(tokenizer, text),
        token_offsets=lambda text: _token_offsets(tokenizer, text),
        page_break_offsets=document.page_break_offsets,
        source_document=controlled.MANUALS[manual_id]["pdf"],
    )
    logical_elapsed = time.perf_counter() - logical_started
    logical_chunks = []
    for chunk in logical_v2:
        if _token_count(tokenizer, chunk.text) != chunk.token_count:
            raise ValueError(
                f"BGE token count mismatch in {manual_id}/logical_unit_v2/"
                f"{chunk.chunk_index}"
            )
        chunk_record = asdict(chunk)
        chunk_record["source_page_numbers"] = list(chunk.source_page_numbers)
        chunk_record["section_headings"] = list(chunk.section_headings)
        logical_chunks.append(chunk_record)

    v2_validation = controlled.validate_chunks(
        document.text,
        document,
        "logical_unit_v2",
        logical_chunks,
        None,
        0,
    )
    if (
        not v2_validation["passed"]
        or "".join(chunk["text"] for chunk in logical_chunks) != document.text
    ):
        raise ValueError(
            f"Logical-unit v2 failed source reconstruction for {manual_id}"
        )
    v2_mapping = controlled.map_evidence(
        document,
        dataset,
        {"logical_unit_v2": {"chunks": logical_chunks}},
    )["logical_unit_v2"]
    _validate_mapping(
        manual_id,
        "logical_unit_v2",
        v2_mapping,
        dataset,
        logical_chunks,
    )
    chunk_runs["logical_unit_v2"] = {
        "chunks": logical_chunks,
        "elapsed_seconds": logical_elapsed,
        "source_chunk_artifact": str(extraction_path.relative_to(ROOT)),
    }
    mappings["logical_unit_v2"] = v2_mapping
    input_hashes["source_manifest"] = _sha256_file(source_manifest_path)

    return {
        "document": document,
        "dataset": dataset,
        "validation": validation,
        "source_manifest": source_manifest,
        "chunk_runs": chunk_runs,
        "mappings": mappings,
        "input_hashes": input_hashes,
    }


def _passage_windows(
    text: str,
    tokenizer: Any,
) -> tuple[int, list[str]]:
    count = _token_count(tokenizer, text)
    if count <= MODEL_MAX_TOKENS:
        return count, [text]

    ranges = token_aware_ranges(
        text,
        MODEL_MAX_TOKENS,
        lambda part: _token_count(tokenizer, part),
        lambda part: _token_offsets(tokenizer, part),
    )
    windows = [text[start:end] for start, end in ranges]
    if (
        "".join(windows) != text
        or not windows
        or any(_token_count(tokenizer, part) > MODEL_MAX_TOKENS for part in windows)
    ):
        raise ValueError("Oversized passage was not split losslessly.")
    return count, windows


def _encode_chunks(
    model: SentenceTransformer,
    tokenizer: Any,
    chunks: list[dict[str, Any]],
) -> tuple[list[list[float]], list[dict[str, int]]]:
    windows_by_chunk = []
    all_windows = []
    audits = []
    for chunk in chunks:
        token_count, windows = _passage_windows(chunk["text"], tokenizer)
        windows_by_chunk.append(windows)
        all_windows.extend(windows)
        audits.append({
            "token_count": token_count,
            "embedding_window_count": len(windows),
        })

    for window in all_windows:
        if _token_count(tokenizer, window) > MODEL_MAX_TOKENS:
            raise ValueError("An embedding input exceeds BGE's token limit.")
    window_vectors = model.encode(
        all_windows,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
        device="cpu",
    )
    if (
        window_vectors.shape != (len(all_windows), EXPECTED_DIMENSIONS)
        or not np.isfinite(window_vectors).all()
    ):
        raise ValueError("BGE returned invalid chunk embedding vectors.")

    vectors = []
    offset = 0
    for windows in windows_by_chunk:
        vector = np.mean(
            window_vectors[offset:offset + len(windows)],
            axis=0,
        )
        vectors.append(vector.astype(np.float32).tolist())
        offset += len(windows)
    if offset != len(all_windows):
        raise RuntimeError("Embedding-window alignment failed.")
    return vectors, audits


def _embedding_metadata(model: SentenceTransformer) -> dict[str, Any]:
    first_module = model._first_module()
    model_config = getattr(first_module.auto_model, "config", None)
    return {
        "model_name": MODEL_NAME,
        "model_revision": getattr(model_config, "_commit_hash", None),
        "device": "cpu",
        "maximum_sequence_length": MODEL_MAX_TOKENS,
        "embedding_dimensions": EXPECTED_DIMENSIONS,
        "batch_size": BATCH_SIZE,
        "normalize_embeddings": False,
        "query_instruction": QUERY_INSTRUCTION,
        "query_instruction_applied_to": "questions_only",
        "passage_instruction": None,
        "oversized_passage_policy": (
            "Split by fast-tokenizer character offsets into non-overlapping "
            "lossless inputs of at most 512 tokens. Average window vectors "
            "to retain one embedding per original chunk."
        ),
        "token_count_policy": (
            "Count BGE tokenizer tokens including special tokens, without "
            "truncation. Every encode input is checked before model.encode."
        ),
        "software_versions": {
            "python": platform.python_version(),
            "sentence_transformers": importlib.metadata.version(
                "sentence-transformers"
            ),
            "transformers": importlib.metadata.version("transformers"),
            "torch": importlib.metadata.version("torch"),
            "numpy": importlib.metadata.version("numpy"),
        },
    }


def run_experiment(
    model: SentenceTransformer,
    tokenizer: Any,
    manual_inputs: dict[str, dict[str, Any]],
    model_load_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    embedding_metadata = _embedding_metadata(model)
    embedding_artifact: dict[str, Any] = {
        "run_id": datetime.now(timezone.utc).strftime(
            "bge_small_v2_%Y%m%dT%H%M%SZ"
        ),
        "model": embedding_metadata,
        "manuals": {},
    }
    retrieval_output: dict[str, Any] = {
        "run_id": embedding_artifact["run_id"],
        "model_name": MODEL_NAME,
        "top_k": MAX_K,
        "manuals": {},
    }
    evaluation_output: dict[str, Any] = {
        "run_id": embedding_artifact["run_id"],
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
    query_embedding_seconds: dict[str, float] = {}

    for manual_id, data in manual_inputs.items():
        dataset = data["dataset"]
        questions = dataset["questions"]
        query_texts = [
            QUERY_INSTRUCTION + question["question"]
            for question in questions
        ]
        query_token_counts = [
            _token_count(tokenizer, query_text) for query_text in query_texts
        ]
        if any(count > MODEL_MAX_TOKENS for count in query_token_counts):
            raise ValueError(f"An instructed query exceeds BGE's limit: {manual_id}")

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
            raise ValueError(f"Invalid BGE query embeddings: {manual_id}")

        manual_embeddings = {
            "questions": [
                {
                    "question_id": question["question_id"],
                    "token_count": token_count,
                    "embedding": vector.astype(np.float32).tolist(),
                }
                for question, token_count, vector in zip(
                    questions,
                    query_token_counts,
                    query_vectors,
                )
            ],
            "strategies": {},
        }
        manual_retrieval: dict[str, Any] = {"strategies": {}}
        manual_evaluation: dict[str, Any] = {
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
            chunk_vectors, token_audits = _encode_chunks(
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
            if matrix.shape != (len(chunks), EXPECTED_DIMENSIONS):
                raise ValueError(f"Embedding/chunk alignment failed: {manual_id}/{strategy}")
            interval_data = controlled.build_question_chunk_intervals(mapping)
            if set(interval_data) != {
                question["question_id"] for question in questions
            }:
                raise ValueError(
                    f"Question/evidence references mismatch: {manual_id}/{strategy}"
                )

            retrieval_started = time.perf_counter()
            similarities = controlled.cosine_rank(query_vectors, matrix)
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

            for question_index, question in enumerate(questions):
                ranked_positions = (
                    np.argsort(
                        -similarities[question_index],
                        kind="stable",
                    ) + 1
                ).tolist()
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

                question_metrics = {
                    "manual_id": manual_id,
                    "strategy": strategy,
                    "question_id": question["question_id"],
                    "metrics_at_k": {},
                }
                for k in K_VALUES:
                    metrics = controlled.calculate_retrieval_metrics(
                        ranked_positions,
                        interval_data[question["question_id"]],
                        len(chunks),
                        k,
                    )
                    question_metrics["metrics_at_k"][str(k)] = metrics
                    for metric_name, value in metrics.items():
                        metric_observations[k][metric_name].append(value)
                evaluation_output["per_question_metrics"].append(
                    question_metrics
                )

            retrieval_seconds = time.perf_counter() - retrieval_started
            aggregate_metrics = {
                str(k): {
                    name: float(np.mean(values))
                    for name, values in metric_observations[k].items()
                }
                for k in K_VALUES
            }
            total_evidence = mapping["total_evidence_passages"]
            contained = mapping["single_chunk_containment_count"]
            character_lengths = [len(chunk["text"]) for chunk in chunks]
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
    config_output = {
        "experiment": "controlled_four_manual_bge_small_logical_unit_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": embedding_artifact["run_id"],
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
        "chunking": {
            "canonical_chunk_configuration": str(
                INPUT_CONFIG_PATH.relative_to(ROOT)
            ),
            "canonical_chunk_configuration_sha256": _sha256_file(
                INPUT_CONFIG_PATH
            ),
            "logical_unit_v2": {
                "maximum_chunk_tokens": MODEL_MAX_TOKENS,
                "group_consecutive_complete_sections": True,
                "oversized_section_split_order": [
                    "subsection",
                    "numbered_procedure_step",
                    "paragraph",
                    "sentence",
                    "token_offsets",
                ],
            },
        },
        "source_inputs": {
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
        },
        "runtime": {
            "device": "cpu",
            "model_load_seconds": model_load_seconds,
        },
    }
    return embedding_artifact, retrieval_output, evaluation_output, config_output


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    if OUTPUT_DIRECTORY.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing experiment output: "
            f"{OUTPUT_DIRECTORY}"
        )
    if not INPUT_ROOT.is_dir() or not INPUT_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "The validated controlled four-manual input artifacts are required."
        )

    chunking_config = _read_json(INPUT_CONFIG_PATH)
    model_started = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model_load_seconds = time.perf_counter() - model_started
    model.max_seq_length = MODEL_MAX_TOKENS
    if (
        model.max_seq_length != MODEL_MAX_TOKENS
        or model.get_sentence_embedding_dimension() != EXPECTED_DIMENSIONS
        or not getattr(model.tokenizer, "is_fast", False)
    ):
        raise ValueError("BGE model configuration failed validation.")
    tokenizer = model.tokenizer

    manual_inputs = {
        manual_id: _load_manual_inputs(
            manual_id,
            tokenizer,
            chunking_config,
        )
        for manual_id in MANUAL_IDS
    }
    total_questions = sum(
        len(data["dataset"]["questions"])
        for data in manual_inputs.values()
    )
    total_evidence = sum(
        data["validation"]["evidence_count"]
        for data in manual_inputs.values()
    )
    if total_questions != 80 or total_evidence != 90:
        raise ValueError(
            f"Expected 80 questions and 90 evidence passages; got "
            f"{total_questions} questions and {total_evidence} passages."
        )

    print(
        f"Validated {len(manual_inputs)} manuals, {total_questions} questions, "
        f"and {total_evidence} evidence passages."
    )
    for manual_id, data in manual_inputs.items():
        for strategy in STRATEGIES:
            print(
                f"Embedding {manual_id}/{strategy}: "
                f"{len(data['chunk_runs'][strategy]['chunks'])} chunks"
            )

    outputs = run_experiment(
        model,
        tokenizer,
        manual_inputs,
        model_load_seconds,
    )
    embedding_artifact, retrieval_output, evaluation_output, config_output = (
        outputs
    )
    if (
        len(embedding_artifact["manuals"]) != 4
        or any(
            len(data["strategies"]) != len(STRATEGIES)
            for data in embedding_artifact["manuals"].values()
        )
    ):
        raise ValueError("Not all manual-strategy combinations were embedded.")

    OUTPUT_DIRECTORY.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".bge_small_v2_staging_",
        dir=OUTPUT_DIRECTORY.parent,
    ) as temporary_directory:
        staging = Path(temporary_directory)
        write_json(staging / "embedding_artifact.json", embedding_artifact)
        write_json(staging / "retrieval_results.json", retrieval_output)
        write_json(staging / "evaluation_results.json", evaluation_output)
        write_json(staging / "experiment_config.json", config_output)
        if OUTPUT_DIRECTORY.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing experiment output: "
                f"{OUTPUT_DIRECTORY}"
            )
        staging.rename(OUTPUT_DIRECTORY)

    del model
    print(f"Completed all 24 manual-strategy combinations: {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
