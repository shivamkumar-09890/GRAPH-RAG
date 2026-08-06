import json
import re

from typing import List

from src.llm.manager import LLM

from ..entity import Entity

from .base import BaseEntityTyper


class LLMEntityTyper(BaseEntityTyper):

    def __init__(self, model="qwen3:8b"):

        self.llm = LLM(model)

    def assign(
        self,
        text: str,
        entities: List[Entity]
    ) -> List[Entity]:

        for entity in entities:

            prompt = f"""
You are an expert knowledge graph construction system.

Determine the MOST SPECIFIC semantic type of the entity.

Return ONLY JSON.

Example

Entity
Harvard University
Context
Albert Einstein later joined Harvard University.
Output

{{
    "fine_type":"University"
}}

Example

Entity
Albert Einstein
Output

{{
    "fine_type":"Physicist"
}}

Example

Entity
Nobel Prize
Output
{{
    "fine_type":"Award"
}}

Entity

{entity.text}

NER Label

{entity.ner_label}

Context

{text}

Return JSON only.
"""

            response = self.llm.generate(prompt)

            try:

                json_text = re.search(
                    r"\{.*\}",
                    response,
                    re.DOTALL
                ).group()

                data = json.loads(json_text)

                entity.fine_type = data["fine_type"]

            except Exception:

                entity.fine_type = entity.ner_label

        return entities