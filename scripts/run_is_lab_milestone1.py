"""Run Milestone 1 chunking for the IS Lab Manual."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking.fixed_size import fixed_size_chunk
from src.chunking.logical import logical_unit_chunk
from src.chunking.recursive import recursive_chunk
from src.chunking.semantic import DEFAULT_MODEL_NAME, semantic_chunk
from src.chunking.structure import structure_chunk
from src.ingestion.extraction_artifact import (
    create_extraction_artifact,
    load_extraction_artifact,
)


SOURCE_PDF = PROJECT_ROOT / "data" / "raw" / "IS Lab Manual.pdf"
ARTIFACT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "is_lab_manual"
    / "extracted_pages.json"
)
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "results"
    / "is_lab_manual"
)
CHUNK_SIZE = 1000
OVERLAP = 150
RECURSIVE_CHUNK_SIZE = 1000
RECURSIVE_OVERLAP = 0
SEMANTIC_CHUNK_SIZE = 1000
SEMANTIC_THRESHOLD = 0.5
SEMANTIC_BATCH_SIZE = 32
STRUCTURE_MAX_SIZE = 1500
LOGICAL_MAX_SIZE = 1500


def write_preview(
    strategy: str,
    source_document,
    chunks: list[dict],
    summary: dict,
) -> Path:
    preview_directory = OUTPUT_ROOT / "previews" / strategy
    preview_directory.mkdir(parents=True, exist_ok=False)

    chunks_text = "\n\n".join(
        f"CHUNK {chunk['chunk_index']} "
        f"(characters: {chunk['character_count']})\n"
        f"{chunk['text']}"
        for chunk in chunks
    )
    (preview_directory / "chunks.txt").write_text(
        chunks_text,
        encoding="utf-8",
        newline="\n",
    )
    (preview_directory / "chunk_metadata.json").write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (preview_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return preview_directory


def chunk_lengths(chunks: list[dict]) -> list[int]:
    return [chunk["character_count"] for chunk in chunks]


def make_chunk_statistics(
    strategy: str,
    source_document,
    chunks: list[dict],
    extra_configuration: dict,
) -> dict:
    lengths = chunk_lengths(chunks)
    return {
        "run_id": "is_lab_manual_milestone1",
        "chunking_strategy": strategy,
        "source_document": source_document.source_document,
        "number_of_pages_extracted": len(source_document.pages),
        "number_of_empty_pages": len(source_document.empty_pages),
        "empty_page_numbers": list(source_document.empty_pages),
        "cleaned_document_characters": len(source_document.text),
        "number_of_chunks": len(chunks),
        "average_chunk_length_characters": (
            sum(lengths) / len(lengths) if lengths else 0
        ),
        "minimum_chunk_length_characters": min(lengths, default=None),
        "maximum_chunk_length_characters": max(lengths, default=None),
        "text_preserved_exactly": "".join(
            chunk["text"] for chunk in chunks
        ) == source_document.text
        or strategy == "fixed_size",
        "configuration": extra_configuration,
    }


def main() -> None:
    if not SOURCE_PDF.is_file():
        raise FileNotFoundError(f"IS Lab Manual PDF not found: {SOURCE_PDF}")
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"IS Milestone 1 output already exists and was not overwritten: "
            f"{OUTPUT_ROOT}"
        )

    document = create_extraction_artifact(
        SOURCE_PDF,
        ARTIFACT_PATH,
        overwrite=False,
    )
    document = load_extraction_artifact(ARTIFACT_PATH)

    preview_locations: dict[str, Path] = {}

    fixed_texts = fixed_size_chunk(
        document.text,
        CHUNK_SIZE,
        OVERLAP,
    )
    fixed_overlap_lengths = (
        [0] + [OVERLAP] * (len(fixed_texts) - 1)
        if fixed_texts
        else []
    )
    fixed_pages = document.page_numbers_for_chunks(
        fixed_texts,
        fixed_overlap_lengths,
    )
    fixed_chunks = [
        {
            "chunk_index": index,
            "character_count": len(text),
            "overlap_length": fixed_overlap_lengths[index - 1],
            "source_page_numbers": list(fixed_pages[index - 1]),
            "text": text,
        }
        for index, text in enumerate(fixed_texts, start=1)
    ]

    fixed = make_chunk_statistics(
        "fixed_size",
        document,
        fixed_chunks,
        {
            "chunk_size_characters": CHUNK_SIZE,
            "overlap_characters": OVERLAP,
        },
    )
    reconstructed_fixed = (
        fixed_texts[0]
        + "".join(text[OVERLAP:] for text in fixed_texts[1:])
        if fixed_texts
        else ""
    )
    if reconstructed_fixed != document.text:
        raise RuntimeError("Fixed-size chunks did not reconstruct the IS text.")
    fixed["text_preserved_exactly"] = True
    preview_locations["fixed_size"] = write_preview(
        "fixed_size",
        document,
        fixed_chunks,
        fixed,
    )

    recursive_parts = recursive_chunk(
        document.text,
        RECURSIVE_CHUNK_SIZE,
        RECURSIVE_OVERLAP,
    )
    recursive_texts = [part.text for part in recursive_parts]
    recursive_overlaps = [part.overlap_length for part in recursive_parts]
    recursive_pages = document.page_numbers_for_chunks(
        recursive_texts,
        recursive_overlaps,
    )
    recursive_chunks = [
        {
            "chunk_index": index,
            "character_count": len(part.text),
            "overlap_length": part.overlap_length,
            "source_page_numbers": list(recursive_pages[index - 1]),
            "text": part.text,
        }
        for index, part in enumerate(recursive_parts, start=1)
    ]
    recursive = make_chunk_statistics(
        "recursive",
        document,
        recursive_chunks,
        {
            "chunk_size_characters": RECURSIVE_CHUNK_SIZE,
            "overlap_characters": RECURSIVE_OVERLAP,
            "separator_hierarchy": [
                "blank_line",
                "newline",
                "sentence",
                "whitespace",
                "character",
            ],
        },
    )
    preview_locations["recursive"] = write_preview(
        "recursive",
        document,
        recursive_chunks,
        recursive,
    )

    semantic_result = semantic_chunk(
        document.text,
        chunk_size=SEMANTIC_CHUNK_SIZE,
        similarity_threshold=SEMANTIC_THRESHOLD,
        batch_size=SEMANTIC_BATCH_SIZE,
        model_name=DEFAULT_MODEL_NAME,
        device="cpu",
    )
    semantic_pages = document.page_numbers_for_chunks(
        [chunk.text for chunk in semantic_result.chunks]
    )
    semantic_chunks = [
        {
            "chunk_index": chunk.chunk_index,
            "character_count": chunk.character_count,
            "boundary_before": chunk.boundary_before,
            "source_page_numbers": list(
                semantic_pages[chunk.chunk_index - 1]
            ),
            "text": chunk.text,
        }
        for chunk in semantic_result.chunks
    ]
    semantic = make_chunk_statistics(
        "semantic",
        document,
        semantic_chunks,
        {
            "chunk_size_characters": SEMANTIC_CHUNK_SIZE,
            "similarity_threshold": SEMANTIC_THRESHOLD,
            "similarity_method": "cosine_similarity",
            "model_name": DEFAULT_MODEL_NAME,
            "batch_size": SEMANTIC_BATCH_SIZE,
            "device": "cpu",
            "sentence_segmentation_approach":
                semantic_result.metadata.sentence_segmentation_approach,
        },
    )
    preview_locations["semantic"] = write_preview(
        "semantic",
        document,
        semantic_chunks,
        semantic,
    )

    structure_parts = structure_chunk(
        document.text,
        max_chunk_size=STRUCTURE_MAX_SIZE,
    )
    structure_pages = document.page_numbers_for_chunks(
        [chunk.text for chunk in structure_parts]
    )
    structure_chunks = [
        {
            "chunk_index": chunk.chunk_index,
            "character_count": len(chunk.text),
            "heading": chunk.heading,
            "heading_level": chunk.heading_level,
            "parent_heading": chunk.parent_heading,
            "section_path": list(chunk.section_path),
            "heading_occurrence": chunk.heading_occurrence,
            "source_page_numbers": list(
                structure_pages[chunk.chunk_index - 1]
            ),
            "text": chunk.text,
        }
        for chunk in structure_parts
    ]
    structure = make_chunk_statistics(
        "structure",
        document,
        structure_chunks,
        {
            "maximum_chunk_size_characters": STRUCTURE_MAX_SIZE,
            "heading_detection": "conservative_line_based",
        },
    )
    preview_locations["structure"] = write_preview(
        "structure",
        document,
        structure_chunks,
        structure,
    )

    logical_parts = logical_unit_chunk(
        document.text,
        max_chunk_size=LOGICAL_MAX_SIZE,
        page_break_offsets=document.page_break_offsets,
        source_document=document.source_document,
    )
    logical_chunks = [
        {
            "chunk_index": chunk.chunk_index,
            "character_count": chunk.character_count,
            "logical_unit_id": chunk.logical_unit_id,
            "logical_unit_title": chunk.logical_unit_title,
            "experiment_number": chunk.experiment_number,
            "parent_heading": chunk.parent_heading,
            "logical_unit_type": chunk.logical_unit_type,
            "section_heading": chunk.section_heading,
            "is_split": chunk.is_split,
            "boundary_reason": chunk.boundary_reason,
            "source_document": chunk.source_document,
            "source_page_numbers": list(chunk.source_page_numbers),
            "text": chunk.text,
        }
        for chunk in logical_parts
    ]
    logical = make_chunk_statistics(
        "logical_unit",
        document,
        logical_chunks,
        {
            "maximum_chunk_size_characters": LOGICAL_MAX_SIZE,
            "overlap_characters": 0,
        },
    )
    preview_locations["logical_unit"] = write_preview(
        "logical_unit",
        document,
        logical_chunks,
        logical,
    )

    chunk_directory = OUTPUT_ROOT / "chunk_statistics"
    chunk_directory.mkdir(parents=True)

    strategy_chunks = {
        "fixed_size": fixed_chunks,
        "recursive": recursive_chunks,
        "semantic": semantic_chunks,
        "structure": structure_chunks,
        "logical_unit": logical_chunks,
    }
    strategy_summaries = {
        "fixed_size": fixed,
        "recursive": recursive,
        "semantic": semantic,
        "structure": structure,
        "logical_unit": logical,
    }

    for strategy, chunks in strategy_chunks.items():
        payload = {
            "run_id": "is_lab_manual_milestone1",
            "status": "completed",
            "source_document": document.source_document,
            "strategy": strategy,
            "model_name": (
                DEFAULT_MODEL_NAME if strategy == "semantic" else None
            ),
            "chunks": chunks,
        }
        (chunk_directory / f"{strategy}_chunks.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    (chunk_directory / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "is_lab_manual_milestone1",
                "source_document": document.source_document,
                "number_of_pages": len(document.pages),
                "cleaned_document_characters": len(document.text),
                "strategies": strategy_summaries,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(f"Source document: {document.source_document}")
    print(f"Pages processed: {len(document.pages)}")
    print(f"Cleaned characters: {len(document.text)}")
    print(f"Extraction artifact: {ARTIFACT_PATH}")
    for strategy in strategy_chunks:
        summary = strategy_summaries[strategy]
        print(
            f"{strategy}: {summary['number_of_chunks']} chunks, "
            f"average={summary['average_chunk_length_characters']:.2f}, "
            f"min={summary['minimum_chunk_length_characters']}, "
            f"max={summary['maximum_chunk_length_characters']}"
        )
    print("Preview directories:")
    for strategy, location in preview_locations.items():
        print(f"  {strategy}: {location}")


if __name__ == "__main__":
    main()
