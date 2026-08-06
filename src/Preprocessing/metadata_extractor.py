"""
Metadata extraction.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime


class MetadataExtractor:

    def extract(
        self,
        pdf_path: Path,
        text: str,
    ) -> dict:

        stat = pdf_path.stat()

        metadata = {
            "document_id": pdf_path.stem,
            "title": pdf_path.stem.replace("_", " "),
            "file_name": pdf_path.name,
            "source": "Encyclopedia",
            "file_type": ".pdf",
            "file_size_bytes": stat.st_size,
            "created_time": datetime.fromtimestamp(
                stat.st_ctime
            ).isoformat(),
            "modified_time": datetime.fromtimestamp(
                stat.st_mtime
            ).isoformat(),
            "character_count": len(text),
            "word_count": len(text.split()),
            "language": "English",
        }

        return metadata