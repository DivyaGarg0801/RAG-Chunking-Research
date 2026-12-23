"""Create a page-preserving cleaned-text artifact from any PDF."""

import argparse
import re
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.extraction_artifact import create_extraction_artifact  # noqa: E402


def default_artifact_path(source_pdf: Path) -> Path:
    """Derive the existing manual-directory artifact location from a PDF name."""
    manual_id = re.sub(r"[^a-z0-9]+", "_", source_pdf.stem.lower()).strip("_")
    if not manual_id:
        raise ValueError("The input PDF filename must contain a usable name.")
    return (
        PROJECT_ROOT
        / "data"
        / "processed"
        / manual_id
        / "extracted_pages.json"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract and clean a source PDF into a reusable JSON artifact."
    )
    parser.add_argument(
        "input_pdf",
        type=Path,
        help="PDF to extract.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help=(
            "Artifact JSON path. If omitted, use "
            "data/processed/<manual-id>/extracted_pages.json."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate and replace an existing extraction artifact.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source_pdf = args.input_pdf
    artifact_path = args.output or default_artifact_path(source_pdf)

    document = create_extraction_artifact(
        source_pdf,
        artifact_path,
        overwrite=args.force,
    )
    print(f"Source document: {document.source_document}")
    print(f"Pages saved: {len(document.pages)}")
    print(f"Pages with no cleaned text: {list(document.empty_pages)}")
    print(f"Cleaned characters: {len(document.text)}")
    print(f"Artifact: {artifact_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
