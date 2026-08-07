import json
import logging
import re
from typing import Dict, List

from src.knowledgeAquisition.EntityDiscovery.typing.base import BaseEntityTyper
from src.llm.manager import LLM
from src.models.comnEntity import Entity
from src.prompts.typing_prompt import LLM_TYPING_PROMPT

logger = logging.getLogger(__name__)


class LLMEntityTyper(BaseEntityTyper):

    def __init__(
        self,
        model: str = "qwen3:8b",
        batch_size: int = 20,
    ):
        self.llm = LLM(model)
        self.batch_size = batch_size

        # Cache survives across multiple assign() calls
        self.cache: Dict[str, str] = {}

        logger.info(
            "Initialized LLMEntityTyper (model=%s, batch_size=%d)",
            model,
            batch_size,
        )

    def assign(
        self,
        entities: List[Entity],
    ) -> List[Entity]:

        logger.info(
            "Assigning fine types to %d entities.",
            len(entities),
        )

        # ----------------------------------------------------
        # Step 1: Remove duplicates and use cache
        # ----------------------------------------------------

        unique_entities = {}
        pending = []

        for entity in entities:

            key = entity.text.strip().lower()

            if key in self.cache:
                entity.fine_type = self.cache[key]
                continue

            if key not in unique_entities:
                unique_entities[key] = entity
                pending.append(entity)

        logger.info(
            "%d unique uncached entities require LLM typing.",
            len(pending),
        )

        # ----------------------------------------------------
        # Step 2: Batch LLM calls
        # ----------------------------------------------------

        for start in range(0, len(pending), self.batch_size):

            batch = pending[start : start + self.batch_size]

            payload = [
                {
                    "id": idx,
                    "entity": entity.text,
                    "context": entity.context,
                }
                for idx, entity in enumerate(batch)
            ]

            prompt = LLM_TYPING_PROMPT.format(
                entities=json.dumps(payload, indent=2)
            )

            try:

                response = self.llm.generate(prompt)

                match = re.search(
                    r"\[.*\]",
                    response,
                    re.DOTALL,
                )

                if match is None:
                    raise ValueError("No JSON array found.")

                results = json.loads(match.group())

                for item in results:

                    idx = item.get("id")

                    if (
                        idx is None
                        or not isinstance(idx, int)
                        or idx >= len(batch)
                    ):
                        continue

                    fine_type = item.get(
                        "fine_type",
                        "NA",
                    )

                    entity = batch[idx]
                    entity.fine_type = fine_type

                    self.cache[
                        entity.text.strip().lower()
                    ] = fine_type

            except Exception:

                logger.exception(
                    "Failed to process entity typing batch."
                )

                for entity in batch:
                    entity.fine_type = "NA"

        # ----------------------------------------------------
        # Step 3: Propagate results to duplicates
        # ----------------------------------------------------

        for entity in entities:

            key = entity.text.strip().lower()

            if key in self.cache:
                entity.fine_type = self.cache[key]

            elif entity.fine_type is None:
                entity.fine_type = "NA"

        assigned = sum(
            entity.fine_type != "NA"
            for entity in entities
        )

        logger.info(
            "Successfully assigned %d/%d entities.",
            assigned,
            len(entities),
        )

        logger.info(
            "Cache size: %d",
            len(self.cache),
        )

        return entities