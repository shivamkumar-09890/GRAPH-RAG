"""
Document cleaning utilities.
"""

from __future__ import annotations

import re


class DocumentCleaner:

    def clean(self, text: str) -> str:
        """
        Clean extracted PDF text.
        """

        if not text:
            return ""
        text = re.sub(r"\[\d+\]", "", text)
        text = re.sub(
            r"\[citation needed\]",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(
            r"\n\s*\d+\s*\n",
            "\n",
            text,
        )
        text = text.replace("\xa0", " ")
        text = text.strip()

        return text