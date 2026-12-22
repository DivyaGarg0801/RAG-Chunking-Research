"""Generate and evaluate isolated BGE-small embeddings for the baseline run."""

import gc
import hashlib
import importlib.metadata
import json
import math
import platform
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

import audit_retrieval_metrics as coverage_audit
import run_retrieval_evaluation as retrieval


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261115T113239215880Z"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
BASELINE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_MAX_SEQ_LENGTH = 512
EXPECTED_DIMENSIONS = 384
QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)
EXPECTED_AUDIT_METRIC = "greedy_normalized_coverage_dcg"
BATCH_SIZE = 32

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
CHUNK_DIR = RESULTS_DIR / "chunk_statistics" / RUN_ID
MAPPING_DIR = RESULTS_DIR / "evidence_mapping" / RUN_ID
BASELINE_EMBEDDING_DIR = RESULTS_DIR / "embeddings" / RUN_ID
BASELINE_RETRIEVAL_DIR = RESULTS_DIR / "retrieval" / RUN_ID
BASELINE_AUDIT_PATH = (
    RESULTS_DIR
    / "retrieval_metric_audit"
    / RUN_ID
    / "coverage_aware_metrics.json"
)
BGE_EMBEDDING_DIR = RESULTS_DIR / "embeddings_bge_small" / RUN_ID
BGE_RETRIEVAL_DIR = RESULTS_DIR / "retrieval_bge_small" / RUN_ID

STRATEGIES = [
    "fixed_size",
    "recursive",
    "semantic",
    "structure",
    "logical_unit",
]
K_VALUES = [1, 3, 5, 10]
MAX_K = max(K_VALUES)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def tokenizer_length(tokenizer, text):
    """Count model input tokens including special tokens, without truncation."""

    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
    )
    return len(encoded["input_ids"])


def summarize_token_lengths(token_counts, sequence_limit):
    over_limit = [
        {"position": position, "token_count": token_count}
        for position, token_count in enumerate(token_counts, start=1)
        if token_count > sequence_limit
    ]
    return {
        "chunk_count": len(token_counts),
        "sequence_limit": sequence_limit,
        "over_limit_chunk_count": len(over_limit),
        "over_limit_chunks": over_limit,
        "maximum_token_count": max(token_counts, default=0),
        "average_token_count": (
            float(np.mean(token_counts)) if token_counts else 0.0
        ),
    }


def collect_reproducibility_metadata(model):
    first_module_getter = getattr(model, "_first_module", None)
    first_module = (
        first_module_getter()
        if callable(first_module_getter)
        else None
    )
    model_config = getattr(
        getattr(first_module, "auto_model", None),
        "config",
        None,
    )
    return {
        "huggingface_model_revision": getattr(
            model_config, "_commit_hash", None
        ),
        "model_revision_source": (
            "transformers config._commit_hash; null if unavailable"
        ),
        "software_versions": {
            "python": platform.python_version(),
            "pytorch": importlib.metadata.version("torch"),
            "sentence_transformers": importlib.metadata.version(
                "sentence-transformers"
            ),
            "transformers": importlib.metadata.version("transformers"),
            "numpy": importlib.metadata.version("numpy"),
        },
    }


def validate_mapping_positions(strategy, mapping_data, chunk_data):
    chunks = chunk_data["chunks"]
    if mapping_data.get("strategy") != strategy:
        raise ValueError(f"Mapping strategy mismatch for {strategy}")
    if mapping_data.get("run_id") != RUN_ID:
        raise ValueError(f"Mapping run ID mismatch for {strategy}")

    for record in mapping_data["evidence_records"]:
        for relevant_chunk in record["relevant_chunks"]:
            position = relevant_chunk["chunk_position"]
            if not isinstance(position, int) or not 1 <= position <= len(chunks):
                raise ValueError(
                    f"Invalid mapped chunk position for {strategy}: {position}"
                )
            if relevant_chunk.get("chunk_index") != chunks[position - 1].get(
                "chunk_index"
            ):
                raise ValueError(
                    f"Mapping no longer aligns with canonical chunk position "
                    f"{position} for {strategy}"
                )


def validate_embedding_artifact(strategy, artifact, original_chunk_data):
    original_chunks = original_chunk_data["chunks"]
    embedded_chunks = artifact["chunks"]
    config = artifact.get("embedding_config")
    token_audit = artifact.get("token_limit_audit")

    if artifact.get("strategy") != strategy:
        raise ValueError(f"Embedding strategy mismatch for {strategy}")
    if artifact.get("model_name") != MODEL_NAME:
        raise ValueError(f"Embedding model mismatch for {strategy}")
    if artifact.get("embedding_dimensions") != EXPECTED_DIMENSIONS:
        raise ValueError(f"Recorded dimension mismatch for {strategy}")
    if artifact.get("total_chunks") != len(original_chunks):
        raise ValueError(f"Recorded chunk count mismatch for {strategy}")
    if len(embedded_chunks) != len(original_chunks):
        raise ValueError(f"Embedding count mismatch for {strategy}")
    if not isinstance(config, dict):
        raise ValueError(f"Missing embedding configuration for {strategy}")
    if (
        config.get("model_name") != MODEL_NAME
        or config.get("maximum_sequence_length") != MODEL_MAX_SEQ_LENGTH
        or config.get("embedding_dimensions") != EXPECTED_DIMENSIONS
        or config.get("query_instruction") != QUERY_INSTRUCTION
        or config.get("query_instruction_applied_to") != "questions_only"
    ):
        raise ValueError(f"Invalid embedding configuration for {strategy}")
    if (
        not isinstance(token_audit, dict)
        or token_audit.get("chunk_count") != len(original_chunks)
        or token_audit.get("sequence_limit") != MODEL_MAX_SEQ_LENGTH
        or token_audit.get("over_limit_chunk_count")
        != len(token_audit.get("over_limit_chunks", []))
    ):
        raise ValueError(f"Invalid token-limit audit for {strategy}")
    for over_limit in token_audit["over_limit_chunks"]:
        if (
            not 1 <= over_limit.get("position", 0) <= len(original_chunks)
            or over_limit.get("token_count", 0) <= MODEL_MAX_SEQ_LENGTH
        ):
            raise ValueError(
                f"Invalid over-limit chunk record for {strategy}"
            )

    vectors = []
    for position, (original, embedded) in enumerate(
        zip(original_chunks, embedded_chunks), start=1
    ):
        if embedded.get("embedding") is None:
            raise ValueError(f"Missing vector at {strategy}, position {position}")
        if {
            key: value
            for key, value in embedded.items()
            if key != "embedding"
        } != original:
            raise ValueError(
                f"Chunk text or metadata changed at {strategy}, "
                f"position {position}"
            )
        if original.get("chunk_index") != position:
            raise ValueError(
                f"Canonical chunk order/index mismatch for {strategy} "
                f"at position {position}"
            )
        vectors.append(embedded["embedding"])

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(original_chunks), EXPECTED_DIMENSIONS):
        raise ValueError(
            f"Vector shape mismatch for {strategy}: {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite embedding value in {strategy}")

    return matrix


def validate_question_vectors(question_artifact, expected_questions):
    config = question_artifact.get("embedding_config")
    if question_artifact.get("model_name") != MODEL_NAME:
        raise ValueError("Question embedding model mismatch")
    if question_artifact.get("query_instruction") != QUERY_INSTRUCTION:
        raise ValueError("Question embedding instruction mismatch")
    if (
        question_artifact.get("maximum_sequence_length")
        != MODEL_MAX_SEQ_LENGTH
        or question_artifact.get("embedding_dimensions")
        != EXPECTED_DIMENSIONS
        or not isinstance(config, dict)
        or config.get("model_name") != MODEL_NAME
        or config.get("maximum_sequence_length") != MODEL_MAX_SEQ_LENGTH
        or config.get("embedding_dimensions") != EXPECTED_DIMENSIONS
        or config.get("query_instruction") != QUERY_INSTRUCTION
        or config.get("query_instruction_applied_to") != "questions_only"
    ):
        raise ValueError("Question embedding configuration mismatch")
    questions = question_artifact["questions"]
    if len(questions) != len(expected_questions):
        raise ValueError("Question embedding count mismatch")
    for actual, expected in zip(questions, expected_questions):
        if (
            actual.get("question_id") != expected["question_id"]
            or actual.get("question") != expected["question"]
            or actual.get("query_text")
            != QUERY_INSTRUCTION + expected["question"]
        ):
            raise ValueError(
                f"Question embedding input mismatch: "
                f"{expected['question_id']}"
            )
    vectors = np.asarray(
        [question["embedding"] for question in questions],
        dtype=np.float32,
    )
    if vectors.shape != (len(expected_questions), EXPECTED_DIMENSIONS):
        raise ValueError(f"Question vector shape mismatch: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("Question embeddings contain non-finite values")
    return vectors


def load_original_chunks_and_mappings():
    chunk_data_by_strategy = {}
    mapping_data_by_strategy = {}

    for strategy in STRATEGIES:
        chunk_path = CHUNK_DIR / f"{strategy}_chunks.json"
        mapping_path = MAPPING_DIR / f"{strategy}_evidence_mapping.json"
        chunk_data = load_json(chunk_path)
        mapping_data = load_json(mapping_path)

        if chunk_data.get("strategy") != strategy:
            raise ValueError(f"Canonical chunk strategy mismatch: {strategy}")
        validate_mapping_positions(strategy, mapping_data, chunk_data)

        chunk_data_by_strategy[strategy] = chunk_data
        mapping_data_by_strategy[strategy] = mapping_data

    return chunk_data_by_strategy, mapping_data_by_strategy


def build_bge_artifacts(chunk_data_by_strategy, questions, model):
    model.max_seq_length = MODEL_MAX_SEQ_LENGTH
    if model.max_seq_length != MODEL_MAX_SEQ_LENGTH:
        raise ValueError("Could not set BGE maximum sequence length to 512")

    dimensions = model.get_sentence_embedding_dimension()
    if dimensions != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSIONS} dimensions, got {dimensions}"
        )
    reproducibility = collect_reproducibility_metadata(model)

    embedding_config = {
        "model_name": MODEL_NAME,
        "device": "cpu",
        "maximum_sequence_length": MODEL_MAX_SEQ_LENGTH,
        "embedding_dimensions": EXPECTED_DIMENSIONS,
        "batch_size": BATCH_SIZE,
        "normalize_embeddings": False,
        "query_instruction": QUERY_INSTRUCTION,
        "query_instruction_applied_to": "questions_only",
        "reproducibility": reproducibility,
        "document_text_policy": (
            "Canonical chunk text is unchanged. Token lengths are measured "
            "without truncation; Sentence Transformers truncates any "
            "over-limit model input at the configured sequence limit."
        ),
        "token_count_policy": (
            "Tokenizer count includes special tokens and uses truncation=False."
        ),
    }

    artifacts = {}
    token_audits = {}
    for strategy in STRATEGIES:
        chunk_data = chunk_data_by_strategy[strategy]
        original_chunks = chunk_data["chunks"]
        texts = [chunk["text"] for chunk in original_chunks]
        token_counts = [
            tokenizer_length(model.tokenizer, text) for text in texts
        ]
        token_audits[strategy] = summarize_token_lengths(
            token_counts, MODEL_MAX_SEQ_LENGTH
        )

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        if embeddings.shape != (len(original_chunks), EXPECTED_DIMENSIONS):
            raise ValueError(
                f"Unexpected vector shape for {strategy}: {embeddings.shape}"
            )
        if not np.isfinite(embeddings).all():
            raise ValueError(f"Non-finite generated vectors for {strategy}")

        embedded_chunks = []
        for chunk, vector in zip(original_chunks, embeddings):
            embedded_chunks.append({
                **chunk,
                "embedding": vector.tolist(),
            })

        artifacts[strategy] = {
            "strategy": strategy,
            "run_id": RUN_ID,
            "model_name": MODEL_NAME,
            "embedding_dimensions": EXPECTED_DIMENSIONS,
            "total_chunks": len(embedded_chunks),
            "embedding_config": embedding_config,
            "token_limit_audit": token_audits[strategy],
            "chunks": embedded_chunks,
        }

    query_texts = [
        QUERY_INSTRUCTION + question["question"]
        for question in questions
    ]
    query_vectors = model.encode(
        query_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    question_artifact = {
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "embedding_dimensions": EXPECTED_DIMENSIONS,
        "maximum_sequence_length": MODEL_MAX_SEQ_LENGTH,
        "query_instruction": QUERY_INSTRUCTION,
        "embedding_config": embedding_config,
        "questions": [
            {
                "question_id": question["question_id"],
                "question": question["question"],
                "query_text": query_text,
                "embedding": vector.tolist(),
            }
            for question, query_text, vector in zip(
                questions, query_texts, query_vectors
            )
        ],
    }
    return artifacts, question_artifact, token_audits


def run_bge_retrieval(
    embedding_artifacts,
    question_artifact,
    questions,
    chunk_data_by_strategy,
    mapping_data_by_strategy,
):
    query_vectors = validate_question_vectors(question_artifact, questions)
    ordered_questions = questions

    retrieval_results = {
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "query_count": len(ordered_questions),
        "k_values": K_VALUES,
        "embedding_config": question_artifact["embedding_config"],
        "strategies": {},
    }
    metrics_output = {
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "query_count": len(ordered_questions),
        "configuration": {
            "k_values": K_VALUES,
            "similarity": "cosine_similarity",
            "chunk_relevance_threshold": retrieval.CHUNK_RELEVANCE_THRESHOLD,
            "evidence_hit_threshold": retrieval.EVIDENCE_HIT_THRESHOLD,
            "embedding_experiment": "bge_small_canonical_chunk_embeddings",
            "embedding_config": question_artifact["embedding_config"],
        },
        "strategies": {},
    }

    for strategy in STRATEGIES:
        artifact = embedding_artifacts[strategy]
        chunk_vectors = validate_embedding_artifact(
            strategy,
            artifact,
            chunk_data_by_strategy[strategy],
        )
        mapping_data = mapping_data_by_strategy[strategy]
        chunk_evidence = retrieval.build_chunk_evidence_intervals(
            mapping_data
        )
        similarity_matrix = retrieval.cosine_similarity_matrix(
            query_vectors, chunk_vectors
        )

        strategy_results = []
        observations = {
            k: {"coverage": [], "hit": [], "mrr": [], "ndcg": []}
            for k in K_VALUES
        }
        chunks = artifact["chunks"]

        for question_index, question in enumerate(ordered_questions):
            question_id = question["question_id"]
            similarities = similarity_matrix[question_index]
            ranked_positions = (
                np.argsort(-similarities, kind="stable") + 1
            ).tolist()
            relevance_scores = retrieval.calculate_chunk_relevance_scores(
                question,
                len(chunks),
                chunk_evidence[question_id],
            )

            top_results = []
            for rank, position in enumerate(ranked_positions[:MAX_K], start=1):
                chunk = chunks[position - 1]
                top_results.append({
                    "rank": rank,
                    "chunk_position": position,
                    "chunk_index": chunk["chunk_index"],
                    "cosine_similarity": float(similarities[position - 1]),
                    "chunk_relevance_score": relevance_scores[position],
                    "text": chunk["text"],
                })

            for k in K_VALUES:
                selected_positions = ranked_positions[:k]
                coverage = retrieval.calculate_evidence_coverage(
                    question,
                    selected_positions,
                    chunk_evidence[question_id],
                )
                observations[k]["coverage"].append(coverage)
                observations[k]["hit"].append(
                    int(coverage >= retrieval.EVIDENCE_HIT_THRESHOLD)
                )
                observations[k]["mrr"].append(
                    retrieval.calculate_mrr_at_k(
                        ranked_positions, relevance_scores, k
                    )
                )
                observations[k]["ndcg"].append(
                    retrieval.calculate_ndcg_at_k(
                        ranked_positions, relevance_scores, k
                    )
                )

            strategy_results.append({
                "question_id": question_id,
                "question": question["question"],
                "expected_answer": question["expected_answer"],
                "total_evidence_characters": (
                    question["total_evidence_characters"]
                ),
                "top_results": top_results,
            })

        retrieval_results["strategies"][strategy] = strategy_results
        strategy_metrics = {
            "question_count": len(ordered_questions),
            "total_chunks": len(chunks),
            "metrics_at_k": {},
        }
        for k in K_VALUES:
            values = observations[k]
            strategy_metrics["metrics_at_k"][str(k)] = {
                "evidence_coverage_at_k": float(np.mean(values["coverage"])),
                "evidence_hit_rate_at_k": float(np.mean(values["hit"])),
                "mrr_at_k": float(np.mean(values["mrr"])),
                "ndcg_at_k": float(np.mean(values["ndcg"])),
            }
        metrics_output["strategies"][strategy] = strategy_metrics

    return retrieval_results, metrics_output


def calculate_bge_coverage_audit(retrieval_results, mapping_data_by_strategy):
    output = {
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "metric": "greedy_normalized_coverage_dcg",
        "description": (
            "DCG based on marginal source-evidence characters, normalized "
            "by the existing greedy reference ranking."
        ),
        "normalization_note": (
            "The greedy reference is a heuristic, not a guaranteed globally "
            "optimal ranking. Scores may exceed 1."
        ),
        "k_values": K_VALUES,
        "strategies": {},
    }
    for strategy in STRATEGIES:
        question_evidence = coverage_audit.build_question_evidence(
            mapping_data_by_strategy[strategy]
        )
        output["strategies"][strategy] = coverage_audit.evaluate_strategy(
            strategy,
            retrieval_results["strategies"][strategy],
            question_evidence,
            K_VALUES,
        )
    return output


def count_model_over_limit(model_name, chunk_data_by_strategy):
    model = SentenceTransformer(model_name, device="cpu")
    sequence_limit = model.max_seq_length
    counts = {}
    for strategy in STRATEGIES:
        texts = [
            chunk["text"]
            for chunk in chunk_data_by_strategy[strategy]["chunks"]
        ]
        token_counts = [
            tokenizer_length(model.tokenizer, text) for text in texts
        ]
        counts[strategy] = summarize_token_lengths(
            token_counts, sequence_limit
        )
    del model
    gc.collect()
    return sequence_limit, counts


def load_baseline_artifacts():
    metrics_path = BASELINE_RETRIEVAL_DIR / "retrieval_metrics.json"
    baseline_metrics = load_json(metrics_path)
    baseline_audit = load_json(BASELINE_AUDIT_PATH)
    first_embedding = load_json(
        BASELINE_EMBEDDING_DIR / "fixed_size_embeddings.json"
    )
    if baseline_metrics.get("model_name") != BASELINE_MODEL_NAME:
        raise ValueError("Unexpected MiniLM model in baseline metrics")
    if baseline_metrics.get("run_id") != RUN_ID:
        raise ValueError(
            "MiniLM retrieval metrics run ID mismatch: "
            f"expected {RUN_ID}, got {baseline_metrics.get('run_id')!r}"
        )
    if baseline_audit.get("model_name") != BASELINE_MODEL_NAME:
        raise ValueError("Unexpected MiniLM model in baseline audit")
    if baseline_audit.get("run_id") != RUN_ID:
        raise ValueError(
            "MiniLM audit run ID mismatch: "
            f"expected {RUN_ID}, got {baseline_audit.get('run_id')!r}"
        )
    if baseline_audit.get("metric") != EXPECTED_AUDIT_METRIC:
        raise ValueError(
            "Unexpected MiniLM audit metric: "
            f"expected {EXPECTED_AUDIT_METRIC!r}, "
            f"got {baseline_audit.get('metric')!r}"
        )
    if first_embedding.get("model_name") != BASELINE_MODEL_NAME:
        raise ValueError("Unexpected MiniLM model in baseline embeddings")
    if baseline_metrics.get("configuration", {}).get("k_values") != K_VALUES:
        raise ValueError("Baseline K values differ from this experiment")
    if baseline_audit.get("k_values") != K_VALUES:
        raise ValueError("Baseline coverage audit K values differ")
    return baseline_metrics, baseline_audit


def validate_baseline_chunk_alignment(baseline_metrics, chunk_data_by_strategy):
    if baseline_metrics.get("query_count") != 20:
        raise ValueError("MiniLM baseline does not contain 20 questions")

    for strategy in STRATEGIES:
        artifact = load_json(
            BASELINE_EMBEDDING_DIR / f"{strategy}_embeddings.json"
        )
        canonical_chunks = chunk_data_by_strategy[strategy]["chunks"]
        baseline_chunks = artifact.get("chunks", [])
        if artifact.get("model_name") != BASELINE_MODEL_NAME:
            raise ValueError(f"MiniLM embedding model mismatch: {strategy}")
        if artifact.get("embedding_dimensions") != EXPECTED_DIMENSIONS:
            raise ValueError(f"MiniLM dimensions mismatch: {strategy}")
        if len(baseline_chunks) != len(canonical_chunks):
            raise ValueError(f"MiniLM chunk count mismatch: {strategy}")
        if (
            baseline_metrics["strategies"][strategy]["total_chunks"]
            != len(canonical_chunks)
        ):
            raise ValueError(
                f"MiniLM metrics are not aligned to canonical chunks: "
                f"{strategy}"
            )
        for position, (baseline_chunk, canonical_chunk) in enumerate(
            zip(baseline_chunks, canonical_chunks), start=1
        ):
            if (
                baseline_chunk.get("chunk_index") != position
                or baseline_chunk.get("chunk_index")
                != canonical_chunk.get("chunk_index")
                or baseline_chunk.get("text") != canonical_chunk.get("text")
            ):
                raise ValueError(
                    f"MiniLM chunk text/order mismatch: {strategy}, "
                    f"position {position}"
                )


def metric_comparison(baseline, bge):
    if math.isclose(baseline, bge, rel_tol=0.0, abs_tol=1e-12):
        winner = "tie"
    elif bge > baseline:
        winner = "BGE-small"
    else:
        winner = "MiniLM"
    return {
        "minilm": baseline,
        "bge_small": bge,
        "higher_is_better": True,
        "better_model": winner,
    }


def build_comparison_report(
    baseline_metrics,
    baseline_audit,
    bge_metrics,
    bge_audit,
    minilm_token_limit,
    minilm_token_audits,
    bge_token_audits,
    mapping_hashes,
):
    reproducibility = bge_metrics["configuration"]["embedding_config"][
        "reproducibility"
    ]
    report = {
        "run_id": RUN_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproducibility": reproducibility,
        "models": {
            "minilm": {
                "model_name": BASELINE_MODEL_NAME,
                "maximum_sequence_length": minilm_token_limit,
                "embedding_dimensions": 384,
                "query_instruction": None,
            },
            "bge_small": {
                "model_name": MODEL_NAME,
                "maximum_sequence_length": MODEL_MAX_SEQ_LENGTH,
                "embedding_dimensions": EXPECTED_DIMENSIONS,
                "query_instruction": QUERY_INSTRUCTION,
                "query_instruction_applied_to": "questions_only",
                "huggingface_model_revision": (
                    reproducibility["huggingface_model_revision"]
                ),
            },
        },
        "dataset": {
            "question_count": baseline_metrics["query_count"],
            "evidence_passage_count": 26,
            "k_values": K_VALUES,
            "mapping_sha256_by_strategy": mapping_hashes,
        },
        "token_limit_audit": {
            "minilm": minilm_token_audits,
            "bge_small": bge_token_audits,
        },
        "strategies": {},
    }
    metric_fields = [
        ("evidence_coverage_at_k", "evidence_coverage_at_k"),
        ("evidence_hit_rate_at_k", "evidence_hit_rate_at_k"),
        ("mrr_at_k", "mrr_at_k"),
        ("ndcg_at_k", "ndcg_at_k"),
    ]
    for strategy in STRATEGIES:
        strategy_report = {"metrics_at_k": {}}
        for k in K_VALUES:
            key = str(k)
            standard_metrics = {}
            for output_name, source_name in metric_fields:
                standard_metrics[output_name] = metric_comparison(
                    baseline_metrics["strategies"][strategy]["metrics_at_k"][
                        key
                    ][source_name],
                    bge_metrics["strategies"][strategy]["metrics_at_k"][key][
                        source_name
                    ],
                )
            standard_metrics[
                "greedy_normalized_coverage_dcg"
            ] = metric_comparison(
                baseline_audit["strategies"][strategy]["averages"][key][
                    "mean_greedy_normalized_coverage_dcg"
                ],
                bge_audit["strategies"][strategy]["averages"][key][
                    "mean_greedy_normalized_coverage_dcg"
                ],
            )
            strategy_report["metrics_at_k"][key] = standard_metrics
        strategy_report["over_limit_chunk_counts"] = {
            "minilm": minilm_token_audits[strategy][
                "over_limit_chunk_count"
            ],
            "bge_small": bge_token_audits[strategy][
                "over_limit_chunk_count"
            ],
        }
        report["strategies"][strategy] = strategy_report
    return report


def render_comparison_markdown(report):
    lines = [
        "# MiniLM vs BGE-small retrieval comparison",
        "",
        f"- Run: `{report['run_id']}`",
        f"- Questions: {report['dataset']['question_count']}",
        f"- Annotated evidence passages: "
        f"{report['dataset']['evidence_passage_count']}",
        "- Metrics are computed with the unchanged baseline retrieval "
        "formulas and evidence mappings.",
        "- Higher values are better; ties use an absolute tolerance of "
        "`1e-12`.",
        "- Over-limit chunks are truncated by the model tokenizer at the "
        "reported sequence limit; their canonical source text remains "
        "unchanged in the artifacts.",
        "",
        "| Strategy | Metric | K | MiniLM | BGE-small | Better |",
        "|---|---|---:|---:|---:|---|",
    ]
    metric_labels = {
        "evidence_coverage_at_k": "Evidence Coverage",
        "evidence_hit_rate_at_k": "Evidence Hit",
        "mrr_at_k": "MRR",
        "ndcg_at_k": "nDCG",
        "greedy_normalized_coverage_dcg": "GN-CG",
    }
    for strategy in STRATEGIES:
        values = report["strategies"][strategy]
        for k in K_VALUES:
            for metric, result in values["metrics_at_k"][str(k)].items():
                lines.append(
                    f"| {strategy} | {metric_labels[metric]} | {k} | "
                    f"{result['minilm']:.4f} | {result['bge_small']:.4f} | "
                    f"{result['better_model']} |"
                )
    lines.extend([
        "",
        "## Chunks exceeding model sequence limits",
        "",
        "| Strategy | MiniLM over limit | BGE-small over limit |",
        "|---|---:|---:|",
    ])
    for strategy in STRATEGIES:
        counts = report["strategies"][strategy]["over_limit_chunk_counts"]
        lines.append(
            f"| {strategy} | {counts['minilm']} | {counts['bge_small']} |"
        )
    lines.extend([
        "",
        "Full per-strategy token counts and the model configuration are "
        "recorded in `comparison_report.json` and the embedding artifacts.",
        "",
    ])
    return "\n".join(lines)


def run_staged_experiment(
    chunk_data_by_strategy,
    mapping_data_by_strategy,
    questions,
    baseline_metrics,
    baseline_audit,
    mapping_hashes,
    staged_embedding_dir,
    staged_retrieval_dir,
):
    print(f"Loading {MODEL_NAME} on CPU...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    embedding_artifacts, question_artifact, bge_token_audits = (
        build_bge_artifacts(chunk_data_by_strategy, questions, model)
    )
    del model
    gc.collect()

    for strategy in STRATEGIES:
        write_json(
            staged_embedding_dir / f"{strategy}_embeddings.json",
            embedding_artifacts[strategy],
        )
    write_json(
        staged_embedding_dir / "embedding_manifest.json",
        {
            "run_id": RUN_ID,
            "model_name": MODEL_NAME,
            "embedding_config": embedding_artifacts["fixed_size"][
                "embedding_config"
            ],
            "strategies": bge_token_audits,
        },
    )
    write_json(
        staged_retrieval_dir / "question_embeddings.json",
        question_artifact,
    )

    embedding_artifacts = {
        strategy: load_json(
            staged_embedding_dir / f"{strategy}_embeddings.json"
        )
        for strategy in STRATEGIES
    }
    question_artifact = load_json(
        staged_retrieval_dir / "question_embeddings.json"
    )
    for strategy in STRATEGIES:
        validate_embedding_artifact(
            strategy,
            embedding_artifacts[strategy],
            chunk_data_by_strategy[strategy],
        )
    validate_question_vectors(question_artifact, questions)

    bge_retrieval_results, bge_metrics = run_bge_retrieval(
        embedding_artifacts,
        question_artifact,
        questions,
        chunk_data_by_strategy,
        mapping_data_by_strategy,
    )
    bge_audit = calculate_bge_coverage_audit(
        bge_retrieval_results, mapping_data_by_strategy
    )

    print(f"Measuring {BASELINE_MODEL_NAME} token limits...")
    minilm_token_limit, minilm_token_audits = count_model_over_limit(
        BASELINE_MODEL_NAME, chunk_data_by_strategy
    )
    report = build_comparison_report(
        baseline_metrics,
        baseline_audit,
        bge_metrics,
        bge_audit,
        minilm_token_limit,
        minilm_token_audits,
        bge_token_audits,
        mapping_hashes,
    )

    write_json(
        staged_retrieval_dir / "retrieval_results.json",
        bge_retrieval_results,
    )
    write_json(
        staged_retrieval_dir / "retrieval_metrics.json",
        bge_metrics,
    )
    write_json(
        staged_retrieval_dir / "coverage_aware_metrics.json",
        bge_audit,
    )
    write_json(
        staged_retrieval_dir / "comparison_report.json",
        report,
    )
    (staged_retrieval_dir / "comparison_report.md").write_text(
        render_comparison_markdown(report),
        encoding="utf-8",
    )
    return bge_token_audits


def publish_staged_outputs(staged_embedding_dir, staged_retrieval_dir):
    for output_dir in (BGE_EMBEDDING_DIR, BGE_RETRIEVAL_DIR):
        if output_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing BGE output: {output_dir}"
            )

    BGE_EMBEDDING_DIR.parent.mkdir(parents=True, exist_ok=True)
    BGE_RETRIEVAL_DIR.parent.mkdir(parents=True, exist_ok=True)
    staged_embedding_dir.rename(BGE_EMBEDDING_DIR)
    try:
        staged_retrieval_dir.rename(BGE_RETRIEVAL_DIR)
    except OSError:
        BGE_EMBEDDING_DIR.rename(staged_embedding_dir)
        raise


def main():
    for output_dir in (BGE_EMBEDDING_DIR, BGE_RETRIEVAL_DIR):
        if output_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing BGE output: {output_dir}"
            )

    chunk_data_by_strategy, mapping_data_by_strategy = (
        load_original_chunks_and_mappings()
    )
    questions_by_id = retrieval.load_questions()
    questions = list(questions_by_id.values())
    if len(questions) != 20:
        raise ValueError(f"Expected 20 questions, found {len(questions)}")
    evidence_passage_count = len(
        mapping_data_by_strategy["fixed_size"]["evidence_records"]
    )
    if evidence_passage_count != 26:
        raise ValueError(
            f"Expected 26 evidence passages, found {evidence_passage_count}"
        )
    retrieval.validate_mapping_consistency(questions_by_id)
    for strategy in STRATEGIES:
        if len(mapping_data_by_strategy[strategy]["evidence_records"]) != 26:
            raise ValueError(f"Evidence passage count mismatch: {strategy}")

    mapping_hashes = {
        strategy: hashlib.sha256(
            (MAPPING_DIR / f"{strategy}_evidence_mapping.json").read_bytes()
        ).hexdigest()
        for strategy in STRATEGIES
    }
    baseline_metrics, baseline_audit = load_baseline_artifacts()
    validate_baseline_chunk_alignment(
        baseline_metrics, chunk_data_by_strategy
    )

    with TemporaryDirectory(
        prefix=".bge_small_staging_",
        dir=RESULTS_DIR,
    ) as temporary_directory:
        staging_root = Path(temporary_directory)
        staged_embedding_dir = (
            staging_root / "embeddings_bge_small" / RUN_ID
        )
        staged_retrieval_dir = (
            staging_root / "retrieval_bge_small" / RUN_ID
        )
        staged_embedding_dir.mkdir(parents=True)
        staged_retrieval_dir.mkdir(parents=True)

        bge_token_audits = run_staged_experiment(
            chunk_data_by_strategy,
            mapping_data_by_strategy,
            questions,
            baseline_metrics,
            baseline_audit,
            mapping_hashes,
            staged_embedding_dir,
            staged_retrieval_dir,
        )
        publish_staged_outputs(
            staged_embedding_dir,
            staged_retrieval_dir,
        )

    print("\nBGE-small experiment completed.")
    print(f"Embeddings: {BGE_EMBEDDING_DIR}")
    print(f"Retrieval and report: {BGE_RETRIEVAL_DIR}")
    for strategy in STRATEGIES:
        print(
            f"{strategy}: "
            f"{bge_token_audits[strategy]['over_limit_chunk_count']} "
            f"chunks exceed BGE's {MODEL_MAX_SEQ_LENGTH}-token limit"
        )


if __name__ == "__main__":
    main()
