import logging
from typing import List

import spacy

from src.knowledgeAquisition.EntityDiscovery.ner.base import BaseNER
from src.models.comnEntity import Entity

logger = logging.getLogger(__name__)


class SpacyNER(BaseNER):
    """
    Named Entity Recognition using spaCy Transformer.
    """

    def __init__(self):

        logger.info("Loading spaCy model: en_core_web_trf")
        self.nlp = spacy.load("en_core_web_trf")
        logger.info("spaCy model loaded successfully.")

    def extract(
        self,
        text: str,
        document_id: str,
    ) -> List[Entity]:

        logger.info("Starting NER for document '%s'.", document_id)
        logger.debug("Input text length: %d characters.", len(text))

        doc = self.nlp(text)

        entities = []

        for ent in doc.ents:

            entities.append(
                Entity(
                    text=ent.text,
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=1.0,
                    context=ent.sent.text,
                    document_id=document_id,
                    ner_type=ent.label_,
                )
            )

        logger.info(
            "Extracted %d entities from document '%s'.",
            len(entities),
            document_id,
        )

        logger.debug(
            "Entity Preview: %s",
            [entity.text for entity in entities[:10]],
        )

        return entities