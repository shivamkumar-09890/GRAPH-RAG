import json
import logging
import re
from typing import List

from prompts.ner_prompt import LLM_NER_PROMPT
from src.knowledgeAquisition.EntityDiscovery.ner.base import BaseNER
from src.llm.manager import LLM
from src.models.comnEntity import Entity

logger = logging.getLogger(__name__)

class LLMNER(BaseNER):

    def __init__(self, model="qwen3:8b"):

        self.llm = LLM(model)
        logger.info("Initialized LLMNER with model: %s", model)

    def extract(self, text: str) -> List[Entity]:

        logger.info("Starting entity extraction.")
        logger.debug("Input text length: %d characters.", len(text))

        prompt = LLM_NER_PROMPT.format(text=text)

        logger.debug("Sending prompt to LLM.")
        response = self.llm.generate(prompt)
        logger.debug("Received response from LLM.")

        entities = []

        try:

            json_text = re.search(
                r"\[.*\]",
                response,
                re.DOTALL,
            ).group()

            data = json.loads(json_text)
            logger.debug("Parsed %d entities from LLM response.", len(data))

            for item in data:

                entity_text = item["text"]

                start = text.find(entity_text)

                if start == -1:
                    logger.warning(
                        "Entity '%s' not found in source text.",
                        entity_text,
                    )
                    continue

                entities.append(
                    Entity(
                        text=entity_text,
                        start=start,
                        end=start + len(entity_text),
                        confidence=1.0,
                    )
                )

            logger.info("Extracted %d entities.", len(entities))

        except Exception:

            logger.exception("Failed to parse LLM response.")

        return entities