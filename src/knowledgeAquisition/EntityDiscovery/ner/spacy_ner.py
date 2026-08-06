from typing import List

import spacy

from src.models.comnEntity import Entity
from src.knowledgeAquisition.EntityDiscovery.ner.base import BaseNER


class SpacyNER(BaseNER):
    """
    Named Entity Recognition using spaCy Transformer.
    """

    def __init__(self):

        self.nlp = spacy.load("en_core_web_trf")

    def extract(self, text: str) -> List[Entity]:

        doc = self.nlp(text)

        entities = []

        for ent in doc.ents:

            entities.append(
                Entity(
                    text=ent.text,
                    start=ent.start_char,
                    end=ent.end_char,
                    ner_label=ent.label_,
                    confidence=1.0,
                    context=ent.sent.text
                )
            )

        return entities


# text = """
# Barack Obama was the 44th President of the United States.
# He was born in Hawaii.
# He graduated from Harvard University and received the Nobel Peace Prize in 2009.
# """

# ner = SpacyNER()

# entities = ner.extract(text)

# print("=" * 80)
# print("Detected Entities")
# print("=" * 80)

# for entity in entities:
#     print(
#         f"{entity.text:<35}"
#         f"{entity.ner_label:<20}"
#         f"[{entity.start}, {entity.end}]"
#     )