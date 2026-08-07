import json
import logging
from typing import Dict

from src.knowledgeAquisition.RelationshipExtraction.base import RelationExtractor
from src.models.SPO_Triplet import Triplet
from src.models.comnEntity import Entity
from src.prompts.Triplet_prompt import RELATION_EXTRACTION_PROMPT
from src.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class LLMRelationExtractor(RelationExtractor):
    """
    LLM-based Subject-Predicate-Object (SPO) relation extractor.
    """

    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def extract(
        self,
        text: str,
        entities: list[Entity],
        document_id: str,
    ) -> list[Triplet]:
        """
        Extract SPO triplets using an LLM.
        """

        if not entities:
            return []

        entity_lookup: Dict[str, Entity] = {
            entity.text: entity for entity in entities
        }

        entity_payload = [
            {
                "text": entity.text,
                "type": entity.ner_type
            }
            for entity in entities
        ]

        prompt = RELATION_EXTRACTION_PROMPT.format(
            document=text,
            entities=json.dumps(entity_payload, indent=2),
        )

        logger.info("Calling LLM for relation extraction...")

        response = self.llm.generate(prompt)

        try:
            extracted = json.loads(response)
        except json.JSONDecodeError:
            logger.exception("Failed to parse LLM response.")
            logger.debug(response)
            return []

        triplets: list[Triplet] = []

        for relation in extracted:

            subject_name = relation.get("subject")
            predicate = relation.get("predicate")
            object_name = relation.get("object")

            if (
                subject_name not in entity_lookup
                or object_name not in entity_lookup
            ):
                logger.warning(
                    "Skipping relation because entity not found: %s",
                    relation,
                )
                continue

            triplets.append(
                Triplet(
                    subject=entity_lookup[subject_name],
                    predicate=predicate,
                    object=entity_lookup[object_name],
                    sentence=text,
                    document_id=document_id,
                    extractor=self.llm.__class__.__name__,
                    confidence=1.0,
                )
            )

        logger.info("Extracted %d triplets.", len(triplets))

        return triplets