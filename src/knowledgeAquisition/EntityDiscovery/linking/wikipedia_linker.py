import logging
from typing import List

import wikipedia

from src.knowledgeAquisition.EntityDiscovery.linking.base import BaseEntityLinker
from src.models.comnEntity import Entity

logger = logging.getLogger(__name__)


class WikipediaEntityLinker(BaseEntityLinker):

    def __init__(self):

        wikipedia.set_lang("en")
        logger.info("Initialized WikipediaEntityLinker.")

    def link(
        self,
        entities: List[Entity],
    ) -> List[Entity]:

        logger.info("Linking %d entities to Wikipedia.", len(entities))

        for entity in entities:

            logger.debug("Linking entity: '%s'", entity.text)

            try:

                page = wikipedia.page(
                    entity.text,
                    auto_suggest=False,
                )

                entity.canonical_name = page.title
                entity.entity_id = page.pageid
                entity.kb_source = "Wikipedia"
                entity.linking_score = 1.0
                entity.wiki_url = page.url
                entity.entity_description = page.summary

                logger.debug(
                    "Linked '%s' -> '%s' (Page ID: %s)",
                    entity.text,
                    page.title,
                    page.pageid,
                )

            except wikipedia.DisambiguationError as e:

                logger.warning(
                    "Disambiguation for '%s'. Trying first candidate '%s'.",
                    entity.text,
                    e.options[0],
                )

                try:

                    page = wikipedia.page(e.options[0])

                    entity.canonical_name = page.title
                    entity.entity_id = page.pageid
                    entity.kb_source = "Wikipedia"
                    entity.linking_score = 0.5
                    entity.wiki_url = page.url
                    entity.entity_description = page.summary

                    logger.debug(
                        "Resolved '%s' -> '%s' (Page ID: %s)",
                        entity.text,
                        page.title,
                        page.pageid,
                    )

                except Exception:

                    logger.exception(
                        "Failed to resolve disambiguation for '%s'.",
                        entity.text,
                    )

            except wikipedia.PageError:

                logger.warning(
                    "Wikipedia page not found for '%s'.",
                    entity.text,
                )

            except Exception:

                logger.exception(
                    "Unexpected error while linking '%s'.",
                    entity.text,
                )

        linked = sum(
            entity.canonical_name is not None
            for entity in entities
        )

        logger.info(
            "Successfully linked %d/%d entities.",
            linked,
            len(entities),
        )

        return entities