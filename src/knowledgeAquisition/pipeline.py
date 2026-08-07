import logging
import time
from typing import List, Optional

from src.knowledgeAquisition.CorefrnceResolution.base import BaseCoreferenceResolver
from src.knowledgeAquisition.EntityDiscovery.linking.base import (
    BaseEntityLinker,
)
from src.knowledgeAquisition.EntityDiscovery.ner.base import (
    BaseNER,
)
from src.knowledgeAquisition.EntityDiscovery.typing.base import (
    BaseEntityTyper,
)
from src.models.comnEntity import Entity

logger = logging.getLogger(__name__)


class EntityDiscoveryPipeline:
    """
    Complete Entity Discovery Pipeline

    Text
      ↓
    NER
      ↓
    Entity Typing (optional)
      ↓
    Coreference Resolution (optional)
      ↓
    Entity Linking (optional)
      ↓
    List[Entity]
    """

    def __init__(
        self,
        ner: BaseNER,
        typer: Optional[BaseEntityTyper] = None,
        coreference: Optional[BaseCoreferenceResolver] = None,
        linker: Optional[BaseEntityLinker] = None,
    ):

        self.ner = ner
        self.typer = typer
        self.coreference = coreference
        self.linker = linker

        logger.info("Initialized EntityDiscoveryPipeline.")

    def run(
        self,
        text: str,
        document_id: str = "doc1",
    ) -> List[Entity]:

        logger.info(
            "Starting Entity Discovery Pipeline for document '%s'.",
            document_id,
        )

        start_time = time.time()

        # --------------------------------------------------
        # Stage 1: NER
        # --------------------------------------------------

        logger.info("Stage 1: Named Entity Recognition")

        entities = self.ner.extract(
            text=text,
            document_id=document_id,
        )

        logger.info(
            "NER completed. %d entities extracted.",
            len(entities),
        )

        # --------------------------------------------------
        # Stage 2: Entity Typing (Optional)
        # --------------------------------------------------

        if self.typer is not None:

            logger.info("Stage 2: Entity Typing")

            entities = self.typer.assign(
                entities=entities,
            )

            logger.info("Entity Typing completed.")

        else:

            logger.info("Skipping Entity Typing.")

        # --------------------------------------------------
        # Stage 3: Coreference Resolution (Optional)
        # --------------------------------------------------

        if self.coreference is not None:

            logger.info("Stage 3: Coreference Resolution")

            entities = self.coreference.resolve(
                text=text,
                entities=entities,
            )

            logger.info("Coreference Resolution completed.")

        else:

            logger.info("Skipping Coreference Resolution.")

        # --------------------------------------------------
        # Stage 4: Entity Linking (Optional)
        # --------------------------------------------------

        if self.linker is not None:

            logger.info("Stage 4: Entity Linking")

            entities = self.linker.link(
                entities=entities,
            )

            logger.info("Entity Linking completed.")

        else:

            logger.info("Skipping Entity Linking.")

        elapsed = time.time() - start_time

        logger.info(
            "Entity Discovery Pipeline completed in %.2f seconds.",
            elapsed,
        )

        return entities