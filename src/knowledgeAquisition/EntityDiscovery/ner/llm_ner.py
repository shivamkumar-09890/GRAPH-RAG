import json
import re
from typing import List

from src.llm.manager import LLM
from src.models.comnEntity import Entity
from src.knowledgeAquisition.EntityDiscovery.ner.base import BaseNER

class LLMNER(BaseNER):

    def __init__(self, model="qwen3:8b"):

        self.llm = LLM(model)

    def extract(self, text: str) -> List[Entity]:

        prompt = f"""
You are an expert Knowledge Graph Construction system.

Your goal is NOT Named Entity Recognition.

Your goal is to discover every possible node that should appear in a knowledge graph.

For every sentence, identify ALL meaningful entities.

Include:

• People
• Organizations
• Countries
• Cities
• Locations
• Universities
• Companies
• Awards
• Books
• Movies
• Scientific Fields
• Technologies
• Events
• Positions
• Occupations
• Titles
• Offices
• Nationalities
• Religions
• Languages
• Products
• Laws
• Dates
• Time Periods

IMPORTANT
Extract BOTH named entities and conceptual entities.
For example,
Input text: "Barack Obama was the 44th President of the United States."
Output:

[
  {{
    "text":"Barack Obama",
    "label":"PERSON"
  }},
  {{
    "text":"President",
    "label":"POSITION"
  }},
  {{
    "text":"United States",
    "label":"COUNTRY"
  }},
  {{
    "text":"44th",
    "label":"ORDINAL"
  }}
]

DO NOT extract pronouns. Return ONLY valid JSON.

Format:

[
    {{
        "text": "...",
        "label": "..."
    }}
    {{
        "text": "...",
        "label": "..."
    }}
]

Text:

{text}
"""

        response = self.llm.generate(prompt)

        entities = []

        try:

            json_text = re.search(
                r"\[.*\]",
                response,
                re.DOTALL
            ).group()

            data = json.loads(json_text)

            for item in data:

                entity_text = item["text"]

                start = text.find(entity_text)

                if start == -1:
                    continue

                entities.append(
                    Entity(
                        text=entity_text,
                        start=start,
                        end=start + len(entity_text),
                        ner_label=item["label"],
                        confidence=1.0,
                    )
                )

        except Exception as e:

            print("LLM NER Parsing Error:", e)

        return entities

text = """
Barack Obama was born in Hawaii.
He later became the president of the United States.
"""

ner = LLMNER("qwen3:8b")

entities = ner.extract(text)

for e in entities:
    print(e)