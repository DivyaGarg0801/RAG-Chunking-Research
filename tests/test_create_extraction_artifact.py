"""Tests for the generic extraction-artifact command."""

import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.create_extraction_artifact import (
    default_artifact_path,
    main,
)
from src.ingestion.extraction_artifact import PagePreservingText
from src.ingestion.pdf_loader import PdfPage


class CreateExtractionArtifactCommandTests(unittest.TestCase):
    def test_default_output_path_is_derived_from_arbitrary_pdf_name(self) -> None:
        path = default_artifact_path(Path("DSP Lab Manual.pdf"))

        self.assertEqual(path.name, "extracted_pages.json")
        self.assertEqual(path.parent.name, "dsp_lab_manual")

    def test_explicit_output_and_no_overwrite_are_used_for_arbitrary_pdf(
        self,
    ) -> None:
        source_pdf = Path("data/raw/Electrical Circuits Lab Manual.pdf")
        output = Path("temporary/electrical.json")
        document = PagePreservingText(
            source_document=source_pdf.name,
            pages=(PdfPage(source_pdf.name, 1, "Page text"),),
            text="Page text",
            page_spans=(),
            page_break_offsets=(),
            empty_pages=(),
        )

        with patch(
            "scripts.create_extraction_artifact.create_extraction_artifact",
            return_value=document,
        ) as create_artifact:
            exit_code = main(
                [str(source_pdf), "--output", str(output)]
            )

        self.assertEqual(exit_code, 0)
        create_artifact.assert_called_once_with(
            source_pdf,
            output,
            overwrite=False,
        )

    def test_force_is_forwarded_to_the_extraction_implementation(self) -> None:
        source_pdf = Path("data/raw/MPMC Lab manual.pdf")
        output = Path("temporary/mpmc.json")
        document = PagePreservingText(
            source_document=source_pdf.name,
            pages=(PdfPage(source_pdf.name, 1, "Page text"),),
            text="Page text",
            page_spans=(),
            page_break_offsets=(),
            empty_pages=(),
        )

        with patch(
            "scripts.create_extraction_artifact.create_extraction_artifact",
            return_value=document,
        ) as create_artifact:
            main(
                [
                    str(source_pdf),
                    "--output",
                    str(output),
                    "--force",
                ]
            )

        create_artifact.assert_called_once_with(
            source_pdf,
            output,
            overwrite=True,
        )


if __name__ == "__main__":
    unittest.main()
