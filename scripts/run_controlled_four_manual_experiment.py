"""Run a controlled, reproducible experiment across four laboratory manuals."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingestion.extraction_artifact import (
    create_extraction_artifact,
    load_extraction_artifact,
)
from src.chunking.fixed_size import fixed_size_chunk
from src.chunking.recursive import recursive_chunk
from src.chunking.semantic import load_sentence_model, semantic_chunk
from src.chunking.structure import structure_chunk
from src.chunking.logical import logical_unit_chunk


OUTPUT_ROOT = ROOT / "experiments" / "results" / "controlled_four_manual"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BATCH_SIZE = 32
K_VALUES = (1, 3, 5, 10)
CHUNK_RELEVANCE_THRESHOLD = 0.10
EVIDENCE_HIT_THRESHOLD = 0.50

MANUALS = {
    "computer_networks": {
        "pdf": "computer_networks_lab_manual.pdf",
        "department": "Computer Science & Engineering (CSE)",
        "dataset": ROOT / "data" / "processed" / "evaluation" / "questions_with_line_numbers.json",
    },
    "information_security": {
        "pdf": "IS Lab Manual.pdf",
        "department": "Information Technology (IT)",
        "dataset": ROOT / "data" / "processed" / "is_lab_manual" / "evaluation" / "is_questions_final_with_line_numbers.json",
    },
    "lica": {
        "pdf": "LICA Lab Manual.pdf",
        "department": "Electronics and Communication Engineering (ECE)",
        "dataset": None,
    },
    "vlsi": {
        "pdf": "VLSI Lab manual.pdf",
        "department": "Electronics and Communication Engineering (ECE)",
        "dataset": None,
    },
}


LICA_SPECS = [
    ("LICA_Q001", "EXP01", "conceptual", "What is the aim of the inverting and non-inverting amplifier experiment?", "It verifies amplifier functionality for sine and square wave inputs.", 3, "To verify the functionality"),
    ("LICA_Q002", "EXP01", "procedural", "What waveform inputs are used in the inverting and non-inverting amplifier experiment?", "Sine and square wave inputs are used.", 3, "Sine and Square"),
    ("LICA_Q003", "EXP02", "conceptual", "What is the purpose of the adder and subtractor experiment?", "The experiment realizes summing and subtractor circuits using an operational amplifier.", 7, "To realize Adder"),
    ("LICA_Q004", "EXP02", "procedural", "How is the summing amplifier output determined by its input signals?", "The summing amplifier output is formed as the sum of several input signals, based on the circuit configuration.", 7, "sum of several input"),
    ("LICA_Q005", "EXP03", "conceptual", "What circuit behavior is studied in Experiment 3?", "The experiment studies differentiator and integrator circuits for various input waveforms.", 10, "Differentiator and Integrator"),
    ("LICA_Q006", "EXP03", "procedural", "What input adjustment is made while testing differentiator and integrator circuits?", "The function generator frequency is adjusted and calculated values are compared with observed results.", 12, "frequency at which"),
    ("LICA_Q007", "EXP04", "conceptual", "What are the aims of the low-pass and high-pass filter experiment?", "The experiment designs first-order low-pass and high-pass filters and plots their frequency-response curves.", 15, "Low pass filter"),
    ("LICA_Q008", "EXP04", "formula", "What pass-band gain is specified for the first-order low-pass and high-pass filters?", "The specified pass-band gain is A_v = 5.", 15, "pass band gain"),
    ("LICA_Q009", "EXP05", "conceptual", "What quantity is calculated in addition to plotting the band-pass filter response?", "The Q-factor is calculated.", 19, "Q-factor"),
    ("LICA_Q010", "EXP05", "procedural", "What procedure is followed to verify the band-pass filter response?", "The circuit is designed using the specifications, connected as shown, and its frequency response is observed.", 21, "Design the circuit"),
    ("LICA_Q011", "EXP06", "conceptual", "What does Experiment 6 generate using an operational amplifier?", "It generates a square wave using an op-amp astable multivibrator.", 22, "Astable Multivibrator"),
    ("LICA_Q012", "EXP06", "comparative", "What values are compared in the astable multivibrator experiment?", "Theoretical frequency and practical frequency are compared.", 22, "theoretical frequency"),
    ("LICA_Q013", "EXP07", "conceptual", "Which IC is used for the monostable multivibrator pulse generator?", "The experiment uses a 555 timer-based monostable multivibrator.", 25, "IC555."),
    ("LICA_Q014", "EXP07", "formula", "What expression-related quantity is measured for the monostable circuit?", "The pulse width is calculated and compared with the theoretical value.", 27, "pulse width"),
    ("LICA_Q015", "EXP08", "conceptual", "What two threshold values are measured in the Schmitt trigger experiment?", "Upper threshold point (UTP) and lower threshold point (LTP) are measured.", 29, "UTP and LTP"),
    ("LICA_Q016", "EXP09", "formula", "Which quantities are determined for the 555 astable multivibrator?", "The duty cycle and frequency are determined.", 33, "Duty cycle"),
    ("LICA_Q017", "EXP10", "conceptual", "Which oscillators are studied in Experiment 10?", "RC phase-shift and Wien bridge oscillators are studied.", 34, "Phase shift and Wien"),
    ("LICA_Q018", "EXP11", "conceptual", "What time-varying waveforms are generated in the function-generator experiment?", "Square and triangular waveforms are generated.", 37, "Square wave and"),
    ("LICA_Q019", "EXP12", "conceptual", "How many stable states are present in a monostable multivibrator?", "A monostable multivibrator has one stable state and one quasi-stable state.", 43, "How many stable states"),
    ("LICA_Q020", "EXP13", "conceptual", "Which two DAC construction methods are specified in Experiment 13?", "It uses R-2R ladder and binary-weighted resistor methods.", 44, "R-2R ladder"),
]


VLSI_SPECS = [
    ("VLSI_Q001", "EXP01", "conceptual", "What is the objective of the carry-look-ahead adder experiment?", "It designs and simulates a carry-look-ahead adder using Xilinx Vivado and implements it on a Zed board.", 3, "carry-look"),
    ("VLSI_Q002", "EXP01", "theory", "Which signals are generated in the carry-look-ahead adder?", "The carry propagator P and carry generator G signals are generated.", 3, "carry propagator"),
    ("VLSI_Q003", "EXP02", "conceptual", "What is the aim of the array-multiplier experiment?", "It designs and simulates a 4 by 4 array multiplier using Vivado and implements it on a Zed board.", 19, "4 X 4 Array"),
    ("VLSI_Q004", "EXP02", "theory", "What design principle does the array multiplier use?", "It uses a regular add-and-shift-based array structure.", 19, "add shift"),
    ("VLSI_Q005", "EXP03", "conceptual", "What operations does the ALU perform?", "It performs arithmetic and logic operations.", 25, "arithmetic operations"),
    ("VLSI_Q006", "EXP03", "procedural", "Which tools and language are used for the 4-bit ALU experiment?", "Xilinx Vivado is used with Verilog on a Zed-board target.", 25, "Preferred language"),
    ("VLSI_Q007", "EXP04", "conceptual", "What does the zero/one detector experiment detect?", "It detects whether a wide N-bit word contains all zeroes or all ones.", 29, "all ones or all zeros"),
    ("VLSI_Q008", "EXP04", "theory", "Why does zero/one detection require large fan-in gates?", "Detecting all ones or all zeros across a wide word requires large fan-in AND or NOR gates.", 29, "large fan-in"),
    ("VLSI_Q009", "EXP05", "conceptual", "Which flip-flops are designed in the Verilog experiment?", "SR, D, JK, and T flip-flops are designed.", 33, "SR, D, JK, T"),
    ("VLSI_Q010", "EXP05", "theory", "What is a flip-flop used for?", "A flip-flop is an electronic circuit with two stable states used to store binary data.", 33, "two stable states"),
    ("VLSI_Q011", "EXP05", "procedural", "What implementation output is reported for the flip-flop experiment?", "The flip-flops are designed and implemented on a Zed board using Xilinx tools.", 41, "Zed board"),
    ("VLSI_Q012", "EXP06", "conceptual", "What is varied when analyzing an NMOS inverter?", "VDD and transistor width are varied while minimum lengths and widths are maintained.", 47, "VDDs"),
    ("VLSI_Q013", "EXP07", "conceptual", "Which power and delay quantities are used to analyze the CMOS inverter?", "The experiment analyzes power and delay for varied VDD and transistor widths.", 49, "Power and Delay"),
    ("VLSI_Q014", "EXP08", "conceptual", "What transistor widths are varied in the CMOS NOR experiment?", "Widths of NMOS and PMOS transistors are varied under different VDD values.", 51, "Widths of NMOS"),
    ("VLSI_Q015", "EXP09", "conceptual", "What is the purpose of the CMOS NAND gate experiment?", "It verifies CMOS NAND behavior using different VDD and transistor width settings.", 53, "NAND"),
    ("VLSI_Q016", "EXP10", "conceptual", "What circuit topology is implemented for the D flip-flop?", "A CMOS D flip-flop is implemented and analyzed for power and delay.", 55, "CMOS D-Flip"),
    ("VLSI_Q017", "EXP11", "procedural", "What is the purpose of synthesis in the ASIC flow?", "Synthesis converts RTL inputs into gate-level and block-level netlists.", 64, "Gate Level Netlist"),
    ("VLSI_Q018", "EXP12", "procedural", "What factors are specified during floorplanning?", "Aspect ratio, core utilization, and channel spacing are specified.", 70, "Aspect Ratio"),
    ("VLSI_Q019", "EXP13", "procedural", "What is the purpose of placement in physical design?", "Placement positions standard cells and pins before subsequent optimization and routing.", 80, "standard cells"),
    ("VLSI_Q020", "EXP14", "procedural", "What is the purpose of routing in the physical-design flow?", "Routing replaces logical connectivity with metal connections while avoiding opens, shorts, and signal integrity violations.", 90, "net connections"),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(intervals)
    if not ordered:
        return []
    merged: list[list[int]] = []
    for start, end in ordered:
        if start >= end:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def interval_length(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(end - start for start, end in merge_intervals(intervals))


def normalized_positions(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    positions: list[int] = []
    for index, char in enumerate(text):
        if char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                positions.append(index)
        else:
            chars.append(char)
            positions.append(index)
    if chars and chars[-1] == " ":
        chars.pop()
        positions.pop()
    return "".join(chars), positions


def locate_evidence(document, evidence: dict, page_hint: int | None = None) -> dict | None:
    evidence_text = evidence.get("evidence_text")
    if not isinstance(evidence_text, str) or not evidence_text.strip():
        return None

    page_numbers = []
    hinted = evidence.get("pdf_page")
    if isinstance(hinted, int) and not isinstance(hinted, bool):
        page_numbers.append(hinted)
    if isinstance(page_hint, int):
        page_numbers.append(page_hint)
    page_numbers.extend(p.page_number for p in document.pages)
    page_numbers = list(dict.fromkeys(page_numbers))

    expected, _ = normalized_positions(evidence_text)
    expected = expected.casefold()

    for page_number in page_numbers:
        if page_number < 1 or page_number > len(document.pages):
            continue
        page = document.pages[page_number - 1]
        normalized, positions = normalized_positions(page.text)
        matches: list[int] = []
        search_from = 0
        casefolded_page = normalized.casefold()
        while True:
            match = casefolded_page.find(expected, search_from)
            if match < 0:
                break
            matches.append(match)
            search_from = match + 1

        if len(matches) != 1:
            continue

        match = matches[0]
        local_start = positions[match]
        local_end = positions[match + len(expected) - 1] + 1
        span = document.page_spans[page_number - 1]
        start = span.start_offset + local_start
        end = span.start_offset + local_end
        if (
            document.text[start:end]
            and re.sub(r"\s+", " ", document.text[start:end]).strip().casefold()
            in re.sub(r"\s+", " ", evidence_text).strip().casefold()
        ):
            return {
                "pdf_page": page_number,
                "extracted_text_page": page_number,
                "start_offset": start,
                "end_offset": end,
                "evidence_text": document.text[start:end],
                "provenance": "controlled_extracted_text",
                "validation_status": "validated",
            }
    return None


def find_evidence_line(document, page_number: int, keyword: str) -> str:
    page = document.pages[page_number - 1]
    for line in page.text.splitlines():
        if keyword.casefold() in line.casefold() and line.strip():
            return line.strip()
    for paragraph in re.split(r"\n\s*\n+", page.text):
        if keyword.casefold() in paragraph.casefold():
            return re.sub(r"\s+", " ", paragraph).strip()
    raise ValueError(f"Evidence keyword not found: page={page_number}, keyword={keyword}")


def create_new_dataset(manual_id: str, document) -> dict:
    specs = LICA_SPECS if manual_id == "lica" else VLSI_SPECS
    questions = []
    for question_id, experiment_id, question_type, question, answer, page_number, keyword in specs:
        evidence_text = find_evidence_line(document, page_number, keyword)
        located = locate_evidence(
            document,
            {"evidence_text": evidence_text, "pdf_page": page_number},
            page_number,
        )
        if located is None:
            raise ValueError(f"Could not locate generated evidence: {question_id}")
        questions.append({
            "question_id": question_id,
            "experiment_id": experiment_id,
            "question": question,
            "question_type": question_type,
            "expected_answer": answer,
            "evidence": [{
                "evidence_id": f"{question_id}_E001",
                "pdf_page": page_number,
                "extracted_text_page": page_number,
                "start_offset": located["start_offset"],
                "end_offset": located["end_offset"],
                "evidence_text": located["evidence_text"],
                "relevance": "primary",
                "annotation_status": "draft",
                "provenance": "controlled_extracted_text",
                "validation_status": "validated",
            }],
        })
    name = "Linear IC Applications" if manual_id == "lica" else "VLSI Design"
    return {
        "dataset_name": f"{name} Lab Question and Evidence Dataset",
        "version": "1.0",
        "source_document": MANUALS[manual_id]["pdf"],
        "manual_id": manual_id,
        "annotation_status": "draft",
        "questions": questions,
    }


def controlled_dataset(manual_id: str, document) -> dict:
    source_path = MANUALS[manual_id]["dataset"]
    if manual_id in {"lica", "vlsi"}:
        return create_new_dataset(manual_id, document)
    dataset = json.loads(source_path.read_text(encoding="utf-8"))
    questions = []
    for source_question in dataset["questions"]:
        evidence_records = []
        for evidence_index, source_evidence in enumerate(source_question["evidence"], start=1):
            evidence_text = source_evidence.get("evidence_text")
            page_hint = source_evidence.get("pdf_page")
            located = locate_evidence(
                document,
                {"evidence_text": evidence_text, "pdf_page": page_hint},
                page_hint,
            )
            if located is None:
                raise ValueError(
                    f"Could not locate historical evidence: "
                    f"{source_question['question_id']}/{evidence_index}"
                )
            evidence_records.append({
                "evidence_id": f"{source_question['question_id']}_E{evidence_index:03d}",
                "pdf_page": located["pdf_page"],
                "extracted_text_page": located["extracted_text_page"],
                "start_offset": located["start_offset"],
                "end_offset": located["end_offset"],
                "evidence_text": located["evidence_text"],
                "relevance": source_evidence.get("relevance", "primary"),
                "annotation_status": dataset.get("annotation_status", "draft"),
                "provenance": "historical_dataset_mapped_to_controlled_source",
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
        "dataset_name": dataset.get("dataset_name", f"{manual_id} controlled dataset"),
        "version": "1.0",
        "source_document": MANUALS[manual_id]["pdf"],
        "manual_id": manual_id,
        "annotation_status": "draft",
        "questions": questions,
    }


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def extract_controlled_document(manual_id: str) -> object:
    manual_dir = OUTPUT_ROOT / manual_id
    artifact_path = manual_dir / "extracted_text.json"
    if manual_id == "information_security":
        source = json.loads(
            (ROOT / "data" / "processed" / "is_lab_manual" / "source_verified_pages.json").read_text(encoding="utf-8")
        )
        write_json(artifact_path, source)
        document = load_extraction_artifact(artifact_path)
    else:
        pdf_path = ROOT / "data" / "raw" / MANUALS[manual_id]["pdf"]
        document = create_extraction_artifact(pdf_path, artifact_path, overwrite=True)
    return document


def chunk_document(manual_id: str, document, model) -> dict:
    text = document.text
    runs = {}

    fixed_started = time.perf_counter()
    fixed_chunks = fixed_size_chunk(text, 1000, 150)
    fixed_spans = document.chunk_spans_for_chunks(fixed_chunks, [150 if i > 0 else 0 for i in range(len(fixed_chunks))])
    runs["fixed_size"] = {
        "chunks": [
            {
                "chunk_index": i + 1,
                "text": chunk,
                "start_offset": span.start_offset,
                "end_offset": span.end_offset,
                "source_page_numbers": list(span.source_page_numbers),
                "overlap_length": 150 if i > 0 else 0,
            }
            for i, (chunk, span) in enumerate(zip(fixed_chunks, fixed_spans))
        ],
        "elapsed_seconds": time.perf_counter() - fixed_started,
    }

    recursive_started = time.perf_counter()
    recursive_chunks = recursive_chunk(text, 1000, 0)
    recursive_text = [chunk.text for chunk in recursive_chunks]
    recursive_spans = document.chunk_spans_for_chunks(recursive_text)
    runs["recursive"] = {
        "chunks": [
            {
                "chunk_index": i + 1,
                "text": chunk.text,
                "start_offset": span.start_offset,
                "end_offset": span.end_offset,
                "source_page_numbers": list(span.source_page_numbers),
                "overlap_length": chunk.overlap_length,
            }
            for i, (chunk, span) in enumerate(zip(recursive_chunks, recursive_spans))
        ],
        "elapsed_seconds": time.perf_counter() - recursive_started,
    }

    semantic_started = time.perf_counter()
    semantic_result = semantic_chunk(
        text,
        chunk_size=1000,
        similarity_threshold=0.5,
        batch_size=32,
        model_name=MODEL_NAME,
        device="cpu",
        model=model,
    )
    semantic_text = [chunk.text for chunk in semantic_result.chunks]
    semantic_spans = document.chunk_spans_for_chunks(semantic_text)
    runs["semantic"] = {
        "chunks": [
            {
                "chunk_index": i + 1,
                "text": chunk.text,
                "start_offset": span.start_offset,
                "end_offset": span.end_offset,
                "source_page_numbers": list(span.source_page_numbers),
                "boundary_before": chunk.boundary_before,
            }
            for i, (chunk, span) in enumerate(zip(semantic_result.chunks, semantic_spans))
        ],
        "elapsed_seconds": time.perf_counter() - semantic_started,
        "metadata": semantic_result.metadata,
    }

    structure_started = time.perf_counter()
    structure_chunks = structure_chunk(text, max_chunk_size=1500)
    structure_text = [chunk.text for chunk in structure_chunks]
    structure_spans = document.chunk_spans_for_chunks(structure_text)
    runs["structure"] = {
        "chunks": [
            {
                "chunk_index": i + 1,
                "text": chunk.text,
                "start_offset": span.start_offset,
                "end_offset": span.end_offset,
                "source_page_numbers": list(span.source_page_numbers),
                "heading": chunk.heading,
                "heading_level": chunk.heading_level,
                "parent_heading": chunk.parent_heading,
                "section_path": list(chunk.section_path),
            }
            for i, (chunk, span) in enumerate(zip(structure_chunks, structure_spans))
        ],
        "elapsed_seconds": time.perf_counter() - structure_started,
    }

    logical_started = time.perf_counter()
    logical_chunks = logical_unit_chunk(
        text,
        max_chunk_size=1500,
        page_break_offsets=document.page_break_offsets,
        source_document=MANUALS[manual_id]["pdf"],
    )
    logical_spans = document.chunk_spans_for_chunks([chunk.text for chunk in logical_chunks])
    runs["logical_unit"] = {
        "chunks": [
            {
                "chunk_index": i + 1,
                "text": chunk.text,
                "start_offset": span.start_offset,
                "end_offset": span.end_offset,
                "source_page_numbers": list(span.source_page_numbers),
                "logical_unit_id": chunk.logical_unit_id,
                "logical_unit_title": chunk.logical_unit_title,
                "experiment_number": chunk.experiment_number,
                "parent_heading": chunk.parent_heading,
                "logical_unit_type": chunk.logical_unit_type,
                "section_heading": chunk.section_heading,
                "is_split": chunk.is_split,
                "boundary_reason": chunk.boundary_reason,
            }
            for i, (chunk, span) in enumerate(zip(logical_chunks, logical_spans))
        ],
        "elapsed_seconds": time.perf_counter() - logical_started,
    }
    return runs


def validate_dataset(dataset: dict, document) -> dict:
    errors = []
    warnings = []
    question_ids = []
    evidence_ids = []
    for question in dataset["questions"]:
        question_id = question.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            errors.append("Missing question_id")
        elif question_id in question_ids:
            errors.append(f"Duplicate question_id: {question_id}")
        question_ids.append(question_id)
        evidence = question.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"{question_id}: missing evidence")
            continue
        for record in evidence:
            evidence_id = record.get("evidence_id")
            if not evidence_id:
                errors.append(f"{question_id}: missing evidence_id")
            elif evidence_id in evidence_ids:
                errors.append(f"Duplicate evidence_id: {evidence_id}")
            evidence_ids.append(evidence_id)
            start = record.get("start_offset")
            end = record.get("end_offset")
            evidence_text = record.get("evidence_text")
            if not isinstance(start, int) or not isinstance(end, int):
                errors.append(f"{evidence_id}: invalid offsets")
                continue
            if start < 0 or end <= start or end > len(document.text):
                errors.append(f"{evidence_id}: offsets outside source")
                continue
            actual = document.text[start:end]
            if re.sub(r"\s+", " ", actual).strip() != re.sub(r"\s+", " ", evidence_text or "").strip():
                errors.append(f"{evidence_id}: source substring mismatch")
    if len(question_ids) != len(set(question_ids)):
        warnings.append("Duplicate question IDs were found")
    return {
        "critical_errors": errors,
        "warnings": warnings,
        "question_count": len(question_ids),
        "evidence_count": len(evidence_ids),
        "passed": not errors,
    }


def validate_chunks(text: str, document, strategy: str, records: list[dict], max_size: int | None, overlap: int) -> dict:
    errors = []
    for index, record in enumerate(records, start=1):
        if record["chunk_index"] != index:
            errors.append(f"{strategy}: chunk index not sequential at position {index}")
        chunk_text = record["text"]
        if not chunk_text:
            errors.append(f"{strategy}: empty chunk at position {index}")
        if max_size is not None and len(chunk_text) > max_size:
            errors.append(
                f"{strategy}: chunk {index} has {len(chunk_text)} characters, "
                f"exceeding {max_size}"
            )
        start = record["start_offset"]
        end = record["end_offset"]
        if text[start:end] != chunk_text:
            errors.append(f"{strategy}: chunk {index} source offset mismatch")
    reconstructed = "".join(record["text"] for record in records)
    if strategy in {
        "fixed_size",
        "recursive",
        "semantic",
        "structure",
        "logical_unit",
        "logical_unit_v2",
    }:
        if strategy == "fixed_size" and overlap > 0:
            reconstructed = []
            for index, record in enumerate(records):
                chunk_text = record["text"]
                actual_overlap = record.get("overlap_length", overlap if index > 0 else 0)
                if (
                    not isinstance(actual_overlap, int)
                    or actual_overlap < 0
                    or (index == 0 and actual_overlap != 0)
                ):
                    errors.append(
                        f"{strategy}: chunk {index + 1} has an invalid overlap length"
                    )
                    break
                reconstructed.append(
                    chunk_text
                    if index == 0
                    else chunk_text[actual_overlap:]
                )
            reconstructed_text = "".join(reconstructed)
        else:
            reconstructed_text = "".join(record["text"] for record in records)
        if reconstructed_text != text:
            errors.append(f"{strategy}: reconstruction contract failed")
    lengths = [len(record["text"]) for record in records]
    return {
        "passed": not errors,
        "critical_errors": errors,
        "chunk_count": len(records),
        "mean_chunk_length": float(np.mean(lengths)) if lengths else 0.0,
        "min_chunk_length": int(np.min(lengths)) if lengths else 0,
        "max_chunk_length": int(np.max(lengths)) if lengths else 0,
        "std_chunk_length": float(np.std(lengths)) if lengths else 0.0,
    }


def map_evidence(document, dataset: dict, chunk_runs: dict) -> dict:
    mapping_by_strategy = {}
    for strategy, run in chunk_runs.items():
        records = []
        for question in dataset["questions"]:
            for evidence in question["evidence"]:
                evidence_start = evidence["start_offset"]
                evidence_end = evidence["end_offset"]
                relevant = []
                single_chunk_count = 0
                for chunk in run["chunks"]:
                    chunk_start = chunk["start_offset"]
                    chunk_end = chunk["end_offset"]
                    intersection_start = max(evidence_start, chunk_start)
                    intersection_end = min(evidence_end, chunk_end)
                    if intersection_start < intersection_end:
                        relevant.append({
                            "chunk_position": chunk["chunk_index"],
                            "chunk_start_offset": chunk_start,
                            "chunk_end_offset": chunk_end,
                            "intersection_start_offset": intersection_start,
                            "intersection_end_offset": intersection_end,
                            "covered_characters": intersection_end - intersection_start,
                        })
                        if intersection_start == evidence_start and intersection_end == evidence_end:
                            single_chunk_count += 1
                covered = merge_intervals(
                    (item["intersection_start_offset"], item["intersection_end_offset"])
                    for item in relevant
                )
                records.append({
                    "evidence_id": evidence["evidence_id"],
                    "question_id": question["question_id"],
                    "question": question["question"],
                    "expected_answer": question["expected_answer"],
                    "manual_id": dataset["manual_id"],
                    "evidence_text": evidence["evidence_text"],
                    "start_offset": evidence_start,
                    "end_offset": evidence_end,
                    "pdf_page": evidence["pdf_page"],
                    "relevance": evidence["relevance"],
                    "relevant_chunks": relevant,
                    "single_chunk_containment": single_chunk_count > 0,
                    "union_evidence_coverage": (
                        interval_length(covered) / (evidence_end - evidence_start)
                        if evidence_end > evidence_start
                        else 0.0
                    ),
                })
        mapping_by_strategy[strategy] = {
            "strategy": strategy,
            "total_evidence_passages": len(records),
            "successfully_mapped_passages": sum(bool(r["relevant_chunks"]) for r in records),
            "unmapped_passages": sum(not bool(r["relevant_chunks"]) for r in records),
            "single_chunk_containment_count": sum(r["single_chunk_containment"] for r in records),
            "mean_union_evidence_coverage": (
                float(np.mean([r["union_evidence_coverage"] for r in records]))
                if records else 0.0
            ),
            "evidence_records": records,
        }
    return mapping_by_strategy


def build_question_chunk_intervals(mapping: dict) -> dict:
    questions = {}
    for record in mapping["evidence_records"]:
        question_id = record["question_id"]
        if question_id not in questions:
            questions[question_id] = {
                "evidence_intervals": [],
                "chunk_intervals": defaultdict(list),
            }
        evidence_interval = (record["start_offset"], record["end_offset"])
        questions[question_id]["evidence_intervals"].append(evidence_interval)
        for chunk in record["relevant_chunks"]:
            position = chunk["chunk_position"]
            start = max(record["start_offset"], chunk["chunk_start_offset"])
            end = min(record["end_offset"], chunk["chunk_end_offset"])
            if start < end:
                questions[question_id]["chunk_intervals"][position].append((start, end))
    for question in questions.values():
        question["evidence_intervals"] = merge_intervals(question["evidence_intervals"])
        question["total_evidence_characters"] = interval_length(question["evidence_intervals"])
        question["chunk_intervals"] = {
            position: merge_intervals(intervals)
            for position, intervals in question["chunk_intervals"].items()
        }
    return questions


def calculate_ndcg(ranked_positions: list[int], relevance_scores: dict[int, float], k: int) -> float:
    def dcg(scores):
        return sum(
            (2 ** score_value - 1) / math.log2(rank + 1)
            for rank, score_value in enumerate(scores, start=1)
        )
    actual = [relevance_scores.get(position, 0.0) for position in ranked_positions[:k]]
    ideal = sorted(relevance_scores.values(), reverse=True)[:k]
    denominator = dcg(ideal)
    return dcg(actual) / denominator if denominator else 0.0


def calculate_gncdcg(ranked_positions: list[int], chunk_intervals: dict[int, list], total_evidence: int, k: int) -> float:
    def marginal_gain(covered, intervals):
        combined = merge_intervals(list(covered) + list(intervals))
        return interval_length(combined) - interval_length(covered)

    def dcg_from_positions(positions):
        covered = []
        value = 0.0
        for rank, position in enumerate(positions[:k], start=1):
            gain = marginal_gain(covered, chunk_intervals.get(position, [])) / total_evidence
            value += gain / math.log2(rank + 1)
            covered = merge_intervals(list(covered) + list(chunk_intervals.get(position, [])))
        return value

    actual_dcg = dcg_from_positions(ranked_positions)
    selected = set()
    covered = []
    reference = []
    for _ in range(k):
        best_position = None
        best_gain = 0
        for position, intervals in chunk_intervals.items():
            if position in selected:
                continue
            gain = marginal_gain(covered, intervals)
            if gain > best_gain:
                best_gain = gain
                best_position = position
        if best_position is None:
            break
        selected.add(best_position)
        reference.append(best_position)
        covered = merge_intervals(list(covered) + list(chunk_intervals[best_position]))
    reference_dcg = dcg_from_positions(reference)
    return actual_dcg / reference_dcg if reference_dcg else 0.0


def calculate_retrieval_metrics(
    ranked_positions: list[int],
    question_data: dict,
    number_of_chunks: int,
    k: int,
) -> dict[str, float]:
    total_evidence = question_data["total_evidence_characters"]
    chunk_intervals = question_data["chunk_intervals"]
    relevance_scores = {}
    for position in range(1, number_of_chunks + 1):
        covered = interval_length(chunk_intervals.get(position, []))
        relevance_scores[position] = (
            min(covered / total_evidence, 1.0) if total_evidence else 0.0
        )

    covered_intervals = []
    for position in ranked_positions[:k]:
        covered_intervals.extend(chunk_intervals.get(position, []))
    coverage = (
        interval_length(merge_intervals(covered_intervals)) / total_evidence
        if total_evidence
        else 0.0
    )
    mrr = 0.0
    for rank, position in enumerate(ranked_positions[:k], start=1):
        if relevance_scores[position] >= CHUNK_RELEVANCE_THRESHOLD:
            mrr = 1.0 / rank
            break

    return {
        "Evidence Coverage@K": coverage,
        "Evidence Hit@K": (
            1.0 if coverage >= EVIDENCE_HIT_THRESHOLD else 0.0
        ),
        "MRR@K": mrr,
        "nDCG@K": calculate_ndcg(ranked_positions, relevance_scores, k),
        "GNCDCG@K": calculate_gncdcg(
            ranked_positions,
            chunk_intervals,
            total_evidence,
            k,
        ),
    }


def cosine_rank(query_vectors: np.ndarray, chunk_vectors: np.ndarray) -> np.ndarray:
    if query_vectors.ndim != 2 or chunk_vectors.ndim != 2:
        raise ValueError("Embedding matrices must be two-dimensional.")
    if query_vectors.shape[1] != chunk_vectors.shape[1]:
        raise ValueError(
            "Query and chunk embedding dimensions must match."
        )
    if not np.isfinite(query_vectors).all() or not np.isfinite(chunk_vectors).all():
        raise ValueError("Embedding matrices must contain only finite values.")
    if np.any(np.linalg.norm(query_vectors, axis=1) == 0):
        raise ValueError("Query embedding matrix contains a zero vector.")
    if np.any(np.linalg.norm(chunk_vectors, axis=1) == 0):
        raise ValueError("Chunk embedding matrix contains a zero vector.")
    query_norm = query_vectors / np.maximum(np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-12)
    chunk_norm = chunk_vectors / np.maximum(np.linalg.norm(chunk_vectors, axis=1, keepdims=True), 1e-12)
    return query_norm @ chunk_norm.T


def generate_embeddings_and_retrieval(manual_id: str, dataset: dict, chunk_runs: dict, mappings: dict, model) -> tuple[dict, dict]:
    question_texts = [question["question"] for question in dataset["questions"]]
    query_embedding_started = time.perf_counter()
    question_vectors = model.encode(
        question_texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        device="cpu",
    )
    query_embedding_elapsed = time.perf_counter() - query_embedding_started
    per_question_rows = []
    aggregate = {}
    embedding_elapsed = {}
    retrieval_elapsed_by_strategy = {}

    for strategy, run in chunk_runs.items():
        started = time.perf_counter()
        chunks = run["chunks"]
        chunk_vectors = model.encode(
            [chunk["text"] for chunk in chunks],
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device="cpu",
        )
        embedding_elapsed[strategy] = time.perf_counter() - started
        write_json(
            OUTPUT_ROOT / manual_id / "embeddings" / f"{strategy}_embeddings.json",
            {
                "strategy": strategy,
                "model_name": MODEL_NAME,
                "model_revision": MODEL_REVISION,
                "embedding_dimensions": 384,
                "device": "cpu",
                "total_chunks": len(chunks),
                "chunks": [
                    {
                        "chunk_index": chunk["chunk_index"],
                        "text": chunk["text"],
                        "embedding": chunk_vectors[index].tolist(),
                    }
                    for index, chunk in enumerate(chunks)
                ],
            },
        )

        retrieval_started = time.perf_counter()
        similarity_matrix = cosine_rank(question_vectors, chunk_vectors)
        question_chunk_intervals = build_question_chunk_intervals(mappings[strategy])
        metric_totals = {k: {"coverage": [], "hit": [], "mrr": [], "ndcg": [], "gncdcg": []} for k in K_VALUES}

        for question_index, question in enumerate(dataset["questions"]):
            question_id = question["question_id"]
            ranked_positions = (np.argsort(-similarity_matrix[question_index], kind="stable") + 1).tolist()
            question_data = question_chunk_intervals[question_id]

            for k in K_VALUES:
                metrics = calculate_retrieval_metrics(
                    ranked_positions,
                    question_data,
                    len(chunks),
                    k,
                )
                metric_totals[k]["coverage"].append(
                    metrics["Evidence Coverage@K"]
                )
                metric_totals[k]["hit"].append(metrics["Evidence Hit@K"])
                metric_totals[k]["mrr"].append(metrics["MRR@K"])
                metric_totals[k]["ndcg"].append(metrics["nDCG@K"])
                metric_totals[k]["gncdcg"].append(metrics["GNCDCG@K"])
                per_question_rows.append({
                    "manual_id": manual_id,
                    "strategy": strategy,
                    "question_id": question_id,
                    "k": k,
                    "coverage": metrics["Evidence Coverage@K"],
                    "hit": metrics["Evidence Hit@K"],
                    "mrr": metrics["MRR@K"],
                    "ndcg": metrics["nDCG@K"],
                    "gncdcg": metrics["GNCDCG@K"],
                })

        retrieval_elapsed = time.perf_counter() - retrieval_started

        aggregate[strategy] = {
            str(k): {
                "Evidence Coverage@K": float(np.mean(metric_totals[k]["coverage"])) if metric_totals[k]["coverage"] else 0.0,
                "Evidence Hit@K": float(np.mean(metric_totals[k]["hit"])) if metric_totals[k]["hit"] else 0.0,
                "MRR@K": float(np.mean(metric_totals[k]["mrr"])) if metric_totals[k]["mrr"] else 0.0,
                "nDCG@K": float(np.mean(metric_totals[k]["ndcg"])) if metric_totals[k]["ndcg"] else 0.0,
                "GNCDCG@K": float(np.mean(metric_totals[k]["gncdcg"])) if metric_totals[k]["gncdcg"] else 0.0,
            }
            for k in K_VALUES
        }
        retrieval_elapsed_by_strategy[strategy] = {
            "mean_seconds_per_question": (
                retrieval_elapsed / len(dataset["questions"])
                if dataset["questions"] else 0.0
            ),
            "total_seconds": retrieval_elapsed,
        }

    write_json(
        OUTPUT_ROOT / manual_id / "retrieval_per_question.json",
        {"manual_id": manual_id, "rows": per_question_rows},
    )
    write_json(
        OUTPUT_ROOT / manual_id / "retrieval_aggregate.json",
        {"manual_id": manual_id, "strategies": aggregate},
    )
    return (
        {"per_question": per_question_rows, "aggregate": aggregate},
        {
            "embedding_seconds": embedding_elapsed,
            "query_embedding_seconds": query_embedding_elapsed,
            "retrieval_seconds": retrieval_elapsed_by_strategy,
        },
    )


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def python_environment() -> dict:
    import importlib.metadata

    packages = {}
    for name in ("pymupdf", "sentence-transformers", "numpy", "pandas", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": packages,
    }


def write_summary_reports(all_manual_data: dict) -> None:
    serializable_manuals = {}
    for manual_id, manual_data in all_manual_data.items():
        serializable_manuals[manual_id] = {
            "source_manifest": manual_data["source_manifest"],
            "dataset_validation": manual_data["dataset_validation"],
            "chunk_statistics": {
                strategy: {
                    key: value
                    for key, value in manual_data["chunk_validation"][strategy].items()
                }
                for strategy in manual_data["chunk_validation"]
            },
            "evidence_mapping_summary": {
                strategy: {
                    key: value
                    for key, value in mapping.items()
                    if key != "evidence_records"
                }
                for strategy, mapping in manual_data["mappings"].items()
            },
            "retrieval": manual_data["retrieval"],
            "cost": manual_data["cost"],
        }
    experiment_summary = {
        "experiment": "controlled_four_manual",
        "model_name": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "k_values": list(K_VALUES),
        "chunk_relevance_threshold": CHUNK_RELEVANCE_THRESHOLD,
        "evidence_hit_threshold": EVIDENCE_HIT_THRESHOLD,
        "manuals": serializable_manuals,
    }
    write_json(OUTPUT_ROOT / "experiment_summary.json", experiment_summary)

    aggregate_rows = []
    per_question_rows = []
    chunk_rows = []
    for manual_id, manual_data in all_manual_data.items():
        for strategy, metrics in manual_data["retrieval"]["aggregate"].items():
            for k, values in metrics.items():
                aggregate_rows.append({
                    "manual_id": manual_id,
                    "strategy": strategy,
                    "k": int(k),
                    **values,
                })
        per_question_rows.extend(manual_data["retrieval"]["per_question"])
        for strategy, run in manual_data["chunk_runs"].items():
            lengths = [len(chunk["text"]) for chunk in run["chunks"]]
            chunk_rows.append({
                "manual_id": manual_id,
                "strategy": strategy,
                "chunk_count": len(lengths),
                "mean_chunk_length": float(np.mean(lengths)) if lengths else 0.0,
                "min_chunk_length": int(np.min(lengths)) if lengths else 0,
                "max_chunk_length": int(np.max(lengths)) if lengths else 0,
                "std_chunk_length": float(np.std(lengths)) if lengths else 0.0,
                "chunk_generation_seconds": run["elapsed_seconds"],
            })

    write_csv(
        OUTPUT_ROOT / "aggregate_metric_results.csv",
        ["manual_id", "strategy", "k", "Evidence Coverage@K", "Evidence Hit@K", "MRR@K", "nDCG@K", "GNCDCG@K"],
        aggregate_rows,
    )
    write_csv(
        OUTPUT_ROOT / "per_question_metric_results.csv",
        ["manual_id", "strategy", "question_id", "k", "coverage", "hit", "mrr", "ndcg", "gncdcg"],
        per_question_rows,
    )
    write_csv(
        OUTPUT_ROOT / "chunk_statistics.csv",
        ["manual_id", "strategy", "chunk_count", "mean_chunk_length", "min_chunk_length", "max_chunk_length", "std_chunk_length", "chunk_generation_seconds"],
        chunk_rows,
    )

    report_headers = [
        "FOUR_MANUAL_EXPERIMENT_REPORT.md",
        "QUESTION_EVIDENCE_DATASET_REPORT.md",
        "CHUNKING_CONFIGURATION_REPORT.md",
        "CHUNK_STATISTICS_COMPARISON.md",
        "EVIDENCE_FRAGMENTATION_REPORT.md",
        "RETRIEVAL_METRICS_REPORT.md",
        "COMPUTATIONAL_COST_REPORT.md",
        "CROSS_MANUAL_ANALYSIS.md",
        "ARTIFACT_INVENTORY.md",
        "FINAL_RESULTS_SUMMARY.md",
    ]

    lines = [
        "# Four-Manual Controlled Chunking Experiment",
        "",
        f"- Model: `{MODEL_NAME}`",
        f"- Immutable model revision: `{MODEL_REVISION}`",
        f"- K values: {', '.join(map(str, K_VALUES))}",
        "",
        "## Processed manuals",
        "",
    ]
    for manual_id, manual_data in all_manual_data.items():
        source = manual_data["source_manifest"]
        lines.append(
            f"- {manual_id}: {source['page_count']} pages, "
            f"{manual_data['dataset_validation']['question_count']} questions, "
            f"{manual_data['dataset_validation']['evidence_count']} evidence passages"
        )
    lines.extend(["", "## Retrieval aggregate", ""])
    for manual_id, manual_data in all_manual_data.items():
        lines.append(f"### {manual_id}")
        for strategy, metrics in manual_data["retrieval"]["aggregate"].items():
            values = ", ".join(
                f"K={k}: coverage={metrics[str(k)]['Evidence Coverage@K']:.4f}, "
                f"hit={metrics[str(k)]['Evidence Hit@K']:.4f}"
                for k in K_VALUES
            )
            lines.append(f"- {strategy}: {values}")
    write_text_reports(report_headers[0], "\n".join(lines) + "\n")

    dataset_lines = ["# Question and Evidence Dataset Report", ""]
    for manual_id, manual_data in all_manual_data.items():
        validation = manual_data["dataset_validation"]
        dataset_lines.append(
            f"- {manual_id}: {validation['question_count']} questions, "
            f"{validation['evidence_count']} evidence passages, "
            f"validation={'PASSED' if validation['passed'] else 'FAILED'}"
        )
    write_text_reports(report_headers[1], "\n".join(dataset_lines) + "\n")

    config_lines = [
        "# Chunking Configuration Report",
        "",
        "- Fixed-size: 1000 characters, overlap 150",
        "- Recursive: 1000 characters, overlap 0",
        "- Semantic: all-MiniLM-L6-v2, cosine threshold 0.5, maximum 1000, batch 32, CPU",
        "- Structure: maximum 1500 characters",
        "- Logical-unit: maximum 1500 characters, overlap 0",
    ]
    write_text_reports(report_headers[2], "\n".join(config_lines) + "\n")

    chunk_lines = ["# Chunk Statistics Comparison", ""]
    for row in chunk_rows:
        chunk_lines.append(
            f"- {row['manual_id']} / {row['strategy']}: "
            f"{row['chunk_count']} chunks, mean={row['mean_chunk_length']:.1f}, "
            f"min={row['min_chunk_length']}, max={row['max_chunk_length']}"
        )
    write_text_reports(report_headers[3], "\n".join(chunk_lines) + "\n")

    fragment_lines = ["# Evidence Fragmentation Report", ""]
    for manual_id, manual_data in all_manual_data.items():
        fragment_lines.append(f"## {manual_id}")
        for strategy, mapping in manual_data["mappings"].items():
            fragment_lines.append(
                f"- {strategy}: mapped={mapping['successfully_mapped_passages']}/{mapping['total_evidence_passages']}, "
                f"unmapped={mapping['unmapped_passages']}, "
                f"single-chunk={mapping['single_chunk_containment_count']}, "
                f"union mean={mapping['mean_union_evidence_coverage']:.4f}"
            )
    write_text_reports(report_headers[4], "\n".join(fragment_lines) + "\n")

    retrieval_lines = ["# Retrieval Metrics Report", ""]
    for row in aggregate_rows:
        retrieval_lines.append(
            f"- {row['manual_id']} / {row['strategy']} / K={row['k']}: "
            f"coverage={row['Evidence Coverage@K']:.4f}, hit={row['Evidence Hit@K']:.4f}, "
            f"MRR={row['MRR@K']:.4f}, nDCG={row['nDCG@K']:.4f}, GNCDCG={row['GNCDCG@K']:.4f}"
        )
    write_text_reports(report_headers[5], "\n".join(retrieval_lines) + "\n")

    cost_lines = ["# Computational Cost Report", ""]
    for manual_id, manual_data in all_manual_data.items():
        cost_lines.append(
            f"- {manual_id}: query embedding "
            f"{manual_data['cost']['query_embedding_seconds']:.4f}s"
        )
    for row in chunk_rows:
        cost_lines.append(
            f"- {row['manual_id']} / {row['strategy']}: chunk generation "
            f"{row['chunk_generation_seconds']:.4f}s"
        )
    for manual_id, manual_data in all_manual_data.items():
        for strategy, timing in manual_data["cost"]["retrieval_seconds"].items():
            cost_lines.append(
                f"- {manual_id} / {strategy}: retrieval "
                f"{timing['total_seconds']:.4f}s total, "
                f"{timing['mean_seconds_per_question']:.6f}s mean per question"
            )
    write_text_reports(report_headers[6], "\n".join(cost_lines) + "\n")

    cross_lines = ["# Cross-Manual Analysis", ""]
    cross_lines.append("This is an exploratory analysis across four manuals; the four-manual sample is not a population estimate.")
    cross_lines.append("")
    cross_lines.append("## Strategy totals")
    for strategy in ("fixed_size", "recursive", "semantic", "structure", "logical_unit"):
        cross_lines.append(f"- {strategy}")
    cross_lines.append("")
    cross_lines.append("## Paired K=5 Evidence Coverage comparisons")
    cross_lines.append("Fixed-size is the reference. Differences are paired within each manual. Bootstrap intervals are exploratory and use 10,000 resamples.")
    statistic_rows = []
    for manual_id in all_manual_data:
        fixed_by_question = {
            row["question_id"]: row["coverage"]
            for row in per_question_rows
            if row["manual_id"] == manual_id
            and row["strategy"] == "fixed_size"
            and row["k"] == 5
        }
        for strategy in ("recursive", "semantic", "structure", "logical_unit"):
            strategy_by_question = {
                row["question_id"]: row["coverage"]
                for row in per_question_rows
                if row["manual_id"] == manual_id
                and row["strategy"] == strategy
                and row["k"] == 5
            }
            common = sorted(set(fixed_by_question) & set(strategy_by_question))
            differences = np.asarray([
                strategy_by_question[q] - fixed_by_question[q]
                for q in common
            ], dtype=float)
            if differences.size == 0:
                continue
            rng = np.random.default_rng(20261211)
            bootstrap_means = np.asarray([
                rng.choice(differences, size=differences.size, replace=True).mean()
                for _ in range(10000)
            ])
            ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])
            sd = float(np.std(differences, ddof=1)) if differences.size > 1 else 0.0
            effect_size = float(differences.mean() / sd) if sd else 0.0
            statistic_row = {
                "manual_id": manual_id,
                "reference_strategy": "fixed_size",
                "comparison_strategy": strategy,
                "k": 5,
                "metric": "Evidence Coverage",
                "paired_question_count": int(differences.size),
                "mean_difference": float(differences.mean()),
                "bootstrap_ci_low": float(ci_low),
                "bootstrap_ci_high": float(ci_high),
                "effect_size_mean_over_sd": effect_size,
                "bonferroni_adjusted_alpha": 0.0125,
            }
            statistic_rows.append(statistic_row)
            cross_lines.append(
                f"- {manual_id}: {strategy} minus fixed-size mean difference "
                f"{differences.mean():.4f}, 95% bootstrap CI "
                f"[{ci_low:.4f}, {ci_high:.4f}], effect size {effect_size:.3f}"
            )
    write_csv(
        OUTPUT_ROOT / "paired_strategy_statistics_k5.csv",
        [
            "manual_id",
            "reference_strategy",
            "comparison_strategy",
            "k",
            "metric",
            "paired_question_count",
            "mean_difference",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "effect_size_mean_over_sd",
            "bonferroni_adjusted_alpha",
        ],
        statistic_rows,
    )
    write_text_reports(report_headers[7], "\n".join(cross_lines) + "\n")

    inventory_lines = ["# Artifact Inventory", ""]
    inventory_lines.append("- Controlled source manifests and extracted text")
    inventory_lines.append("- Controlled question/evidence datasets")
    inventory_lines.append("- 20 chunking runs (four manuals x five strategies)")
    inventory_lines.append("- Evidence mappings and embedding artifacts")
    inventory_lines.append("- Per-question and aggregate metric CSV files")
    write_text_reports(report_headers[8], "\n".join(inventory_lines) + "\n")

    final_lines = ["# Final Results Summary", ""]
    final_lines.append("## Processed manuals")
    for manual_id, manual_data in all_manual_data.items():
        source = manual_data["source_manifest"]
        final_lines.append(
            f"- {MANUALS[manual_id]['department']} — {manual_id}: "
            f"{source['page_count']} pages, "
            f"{manual_data['dataset_validation']['question_count']} questions"
        )
    final_lines.extend(["", "## Main metric results", ""])
    for manual_id, manual_data in all_manual_data.items():
        final_lines.append(f"### {manual_id}")
        for k in K_VALUES:
            leaders = []
            for metric_name in ("Evidence Coverage@K", "Evidence Hit@K", "MRR@K", "nDCG@K", "GNCDCG@K"):
                best_strategy = max(
                    manual_data["retrieval"]["aggregate"].items(),
                    key=lambda item: item[1][str(k)][metric_name],
                )
                leaders.append(f"{metric_name}={best_strategy[0]} ({best_strategy[1][str(k)][metric_name]:.4f})")
            final_lines.append(f"- K={k}: " + "; ".join(leaders))
    final_lines.extend([
        "",
        "## Limitations",
        "- Only four manuals are sampled; cross-manual claims are exploratory.",
        "- Historical CN and IS annotations are reused after controlled source-offset remapping.",
        "- No population-wide statistical claim is made.",
    ])
    write_text_reports(report_headers[9], "\n".join(final_lines) + "\n")

    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
        for axis, manual_id in zip(axes, all_manual_data):
            metrics = all_manual_data[manual_id]["retrieval"]["aggregate"]
            strategies = list(metrics)
            coverage = [metrics[s]["5"]["Evidence Coverage@5"] if "Evidence Coverage@5" in metrics[s]["5"] else metrics[s]["5"]["Evidence Coverage@K"] for s in strategies]
            axis.bar(strategies, coverage)
            axis.set_title(manual_id)
            axis.set_xticks(range(len(strategies)))
            axis.set_xticklabels(strategies, rotation=30, ha="right")
            axis.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(OUTPUT_ROOT / "retrieval_coverage_k5.png", dpi=150)
        plt.close(fig)
    except Exception as error:
        print(f"Figure generation warning: {error}")


def write_text_reports(filename: str, content: str) -> None:
    (OUTPUT_ROOT / filename).write_text(content, encoding="utf-8")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    config = {
        "schema_version": "1.0",
        "experiment": "controlled_four_manual",
        "model_name": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "embedding_dimensions": 384,
        "device": "cpu",
        "k_values": list(K_VALUES),
        "chunk_relevance_threshold": CHUNK_RELEVANCE_THRESHOLD,
        "evidence_hit_threshold": EVIDENCE_HIT_THRESHOLD,
        "strategies": {
            "fixed_size": {"chunk_size": 1000, "overlap": 150},
            "recursive": {"chunk_size": 1000, "overlap": 0},
            "semantic": {
                "model_name": MODEL_NAME,
                "model_revision": MODEL_REVISION,
                "similarity": "cosine",
                "threshold": 0.5,
                "maximum_chunk_size": 1000,
                "batch_size": 32,
                "device": "cpu",
            },
            "structure": {"maximum_chunk_size": 1500},
            "logical_unit": {"maximum_chunk_size": 1500, "overlap": 0},
        },
    }
    write_json(OUTPUT_ROOT / "config" / "standardized_chunking_config.json", config)
    write_json(
        OUTPUT_ROOT / "config" / "run_environment.json",
        {"git_commit": git_commit(), **python_environment()},
    )

    print("Loading embedding model...")
    model = load_sentence_model(MODEL_NAME, device="cpu", revision=MODEL_REVISION)
    all_manual_data = {}

    for manual_id in ("computer_networks", "information_security", "lica", "vlsi"):
        print(f"\nProcessing: {manual_id}")
        manual_dir = OUTPUT_ROOT / manual_id
        manual_dir.mkdir(parents=True, exist_ok=True)

        document = extract_controlled_document(manual_id)
        pdf_path = ROOT / "data" / "raw" / MANUALS[manual_id]["pdf"]
        source_manifest = {
            "manual_id": manual_id,
            "department": MANUALS[manual_id]["department"],
            "source_pdf": MANUALS[manual_id]["pdf"],
            "source_pdf_sha256": sha256_file(pdf_path),
            "page_count": len(document.pages),
            "extracted_text_sha256": sha256_bytes(document.text.encode("utf-8")),
            "extracted_character_count": len(document.text),
            "empty_pages": list(document.empty_pages),
            "page_spans": [
                {
                    "page_number": span.page_number,
                    "start_offset": span.start_offset,
                    "end_offset": span.end_offset,
                }
                for span in document.page_spans
            ],
            "page_character_counts": [
                {"page_number": page.page_number, "character_count": len(page.text)}
                for page in document.pages
            ],
            "source_artifact": "source_verified_pages.json" if manual_id == "information_security" else "new_controlled_extraction",
        }
        write_json(manual_dir / "source_manifest.json", source_manifest)

        dataset = controlled_dataset(manual_id, document)
        write_json(manual_dir / "question_dataset.json", dataset)
        evidence_records = [
            {**evidence, "question_id": question["question_id"]}
            for question in dataset["questions"]
            for evidence in question["evidence"]
        ]
        write_json(
            manual_dir / "evidence_dataset.json",
            {
                "manual_id": manual_id,
                "source_document": dataset["source_document"],
                "evidence_records": evidence_records,
            },
        )

        dataset_validation = validate_dataset(dataset, document)
        write_json(manual_dir / "validation_report.json", {
            "dataset_validation": dataset_validation,
            "chunk_validation": {},
        })
        if not dataset_validation["passed"]:
            raise ValueError(
                f"Critical dataset validation errors for {manual_id}: "
                f"{dataset_validation['critical_errors']}"
            )

        chunk_runs = chunk_document(manual_id, document, model)
        chunk_validation = {}
        for strategy, run in chunk_runs.items():
            if strategy == "fixed_size":
                max_size, overlap = 1000, 150
            elif strategy == "recursive":
                max_size, overlap = 1000, 0
            elif strategy == "semantic":
                max_size, overlap = 1000, 0
            elif strategy == "structure":
                max_size, overlap = 1500, 0
            else:
                max_size, overlap = 1500, 0
            validation = validate_chunks(
                document.text,
                document,
                strategy,
                run["chunks"],
                max_size,
                overlap,
            )
            chunk_validation[strategy] = validation
            if not validation["passed"]:
                raise ValueError(
                    f"Critical chunk validation errors for {manual_id}/{strategy}: "
                    f"{validation['critical_errors']}"
                )
            write_json(
                manual_dir / "chunks" / f"{strategy}_chunks.json",
                {
                    "status": "completed",
                    "manual_id": manual_id,
                    "strategy": strategy,
                    "source_document": MANUALS[manual_id]["pdf"],
                    "source_text_sha256": sha256_bytes(document.text.encode("utf-8")),
                    "configuration": config["strategies"][strategy],
                    "chunks": run["chunks"],
                    "execution_time_seconds": run["elapsed_seconds"],
                },
            )
        write_json(
            manual_dir / "chunk_statistics.json",
            chunk_validation,
        )
        write_json(
            manual_dir / "validation_report.json",
            {
                "dataset_validation": dataset_validation,
                "chunk_validation": chunk_validation,
            },
        )

        mappings = map_evidence(document, dataset, chunk_runs)
        for strategy, mapping in mappings.items():
            write_json(
                manual_dir / "evidence_mapping" / f"{strategy}_evidence_mapping.json",
                mapping,
            )
        write_json(
            manual_dir / "evidence_mapping_summary.json",
            {
                strategy: {
                    key: value
                    for key, value in mapping.items()
                    if key != "evidence_records"
                }
                for strategy, mapping in mappings.items()
            },
        )

        retrieval, cost = generate_embeddings_and_retrieval(
            manual_id,
            dataset,
            chunk_runs,
            mappings,
            model,
        )
        write_json(
            manual_dir / "run_metadata.json",
            {
                "manual_id": manual_id,
                "git_commit": git_commit(),
                "model_name": MODEL_NAME,
                "model_revision": MODEL_REVISION,
                "embedding_dimensions": 384,
                "environment": python_environment(),
                "configuration": config,
                "chunk_generation_seconds": {
                    strategy: run["elapsed_seconds"]
                    for strategy, run in chunk_runs.items()
                },
                "embedding_generation_seconds": cost["embedding_seconds"],
                "query_embedding_generation_seconds": cost["query_embedding_seconds"],
                "retrieval_latency_seconds": cost["retrieval_seconds"],
            },
        )

        all_manual_data[manual_id] = {
            "source_manifest": source_manifest,
            "dataset_validation": dataset_validation,
            "chunk_runs": chunk_runs,
            "chunk_validation": chunk_validation,
            "mappings": mappings,
            "retrieval": retrieval,
            "cost": cost,
        }
        print(
            f"{manual_id}: {dataset_validation['question_count']} questions, "
            f"{dataset_validation['evidence_count']} evidence passages"
        )

    write_summary_reports(all_manual_data)
    print(f"\nControlled experiment completed: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
