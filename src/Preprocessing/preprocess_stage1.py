"""
Stage-1 preprocessing

1. Read PDFs
2. Clean text
3. Extract metadata
4. Save outputs
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import fitz  # PyMuPDF

from src.Preprocessing.cleaner import DocumentCleaner
from src.Preprocessing.metadata_extractor import MetadataExtractor
from utils.logging_config import setup_logging

logger = logging.getLogger(__name__)

class Stage1Preprocessor:

    def __init__(self):

        self.cleaner = DocumentCleaner()
        self.metadata = MetadataExtractor()
        self.data_dir = Path("data")
        self.cleaned_dir = Path("output/cleaned")
        self.metadata_dir = Path("output/metadata")
        self.cleaned_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        self.metadata_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def run(self):

        pdf_files = sorted(
            self.data_dir.glob("*.pdf")
        )
        logger.info("Found %d PDF files.", len(pdf_files))
        for pdf in pdf_files:

            self.process_pdf(pdf)

    def process_pdf(
        self,
        pdf_path: Path,
    ):

        logger.info("Processing PDF: %s", pdf_path.name)

        raw_text = self.extract_text(pdf_path)
        logger.debug("Extracted %d characters from %s.", len(raw_text), pdf_path.name)

        cleaned_text = self.cleaner.clean(raw_text)
        logger.debug("Cleaned text length: %d characters.", len(cleaned_text))

        metadata = self.metadata.extract(pdf_path, cleaned_text)
        logger.debug("Metadata extracted successfully.")

        self.save_text(pdf_path.stem, cleaned_text)
        logger.debug("Saved cleaned text to %s.", self.cleaned_dir / f"{pdf_path.stem}.txt")

        self.save_metadata(pdf_path.stem, metadata)
        logger.debug("Saved metadata to %s.", self.metadata_dir / f"{pdf_path.stem}.json")

        logger.info("Finished processing %s.", pdf_path.name)

    def extract_text(
        self,
        pdf_path: Path,
    ) -> str:
        doc = fitz.open(pdf_path)
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n".join(pages)

    def save_text(
        self,
        name: str,
        text: str,
    ):
        out = self.cleaned_dir / f"{name}.txt"
        with open(
            out,
            "w",
            encoding="utf-8",
        ) as f:
            f.write(text)

    def save_metadata(
        self,
        name: str,
        metadata: dict,
    ):
        out = self.metadata_dir / f"{name}.json"
        with open(
            out,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                metadata,
                f,
                indent=4,
                ensure_ascii=False,
            )

if __name__ == "__main__":

    Stage1Preprocessor().run()