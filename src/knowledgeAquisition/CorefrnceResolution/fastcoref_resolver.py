from __future__ import annotations

import logging
from typing import Dict, List, Tuple

from fastcoref import FCoref
from fastcoref.modeling import FCorefModel

from src.knowledgeAquisition.CorefrnceResolution.base import BaseCoreferenceResolver
from src.models.comnEntity import Entity

# from src.models.entity import Entity

# from .base import BaseCoreferenceResolver

logger = logging.getLogger(__name__)


def _patch_transformers_compatibility() -> None:
    """Bridge FastCoref to newer Transformers model-loading APIs."""
    if not hasattr(FCorefModel, "all_tied_weights_keys"):
        FCorefModel.all_tied_weights_keys = property(  # type: ignore[attr-defined]
            lambda model: getattr(model, "_tied_weights_keys", {}) or {}
        )


class FastCorefResolver(BaseCoreferenceResolver):
    """
    Coreference resolver based on FastCoref.

    Responsibilities
    ----------------
    1. Run FastCoref inference.
    2. Extract mention clusters.
    3. Match mentions with existing entities.
    4. Create missing mention entities.
    5. Assign coreference cluster IDs.

    Only steps (1) and (2) are implemented in Part 1.
    """

    def __init__(
        self,
        model_name: str = "biu-nlp/f-coref",
        device: str = "cpu",
    ):

        logger.info("Loading FastCoref model...")
        _patch_transformers_compatibility()

        self.model = FCoref(
            model_name_or_path=model_name,
            device=device,
        )

        logger.info("FastCoref model loaded.")

    ####################################################################
    # PRIVATE HELPERS
    ####################################################################

    @staticmethod
    def _span_text(
        text: str,
        span: Tuple[int, int],
    ) -> str:
        """
        Convert character span into text.
        """

        start, end = span
        return text[start:end]

    @staticmethod
    def _cluster_to_mentions(
        text: str,
        cluster: List[Tuple[int, int]],
    ) -> List[Dict]:
        """
        Convert one FastCoref cluster into a list of mention dictionaries.

        Example

        [
            (0,13),
            (35,37)
        ]

        becomes

        [
            {
                "text":"Barack Obama",
                "start":0,
                "end":13
            },
            {
                "text":"He",
                "start":35,
                "end":37
            }
        ]
        """

        mentions = []

        for start, end in cluster:

            mentions.append(
                {
                    "text": text[start:end],
                    "start": start,
                    "end": end,
                }
            )

        return mentions

    @staticmethod
    def _span_overlap(
        start1: int,
        end1: int,
        start2: int,
        end2: int,
    ) -> int:
        """
        Number of overlapping characters between two spans.
        """

        return max(
            0,
            min(end1, end2) - max(start1, start2)
        )

    @staticmethod
    def _span_iou(
        start1: int,
        end1: int,
        start2: int,
        end2: int,
    ) -> float:
        """
        Intersection over Union of two character spans.

        Returns
        -------
        0.0 → no overlap

        1.0 → identical spans
        """

        intersection = FastCorefResolver._span_overlap(
            start1,
            end1,
            start2,
            end2,
        )

        if intersection == 0:
            return 0.0

        union = max(end1, end2) - min(start1, start2)

        return intersection / union

    ####################################################################
    # FASTCOREF INFERENCE
    ####################################################################

    def _predict(
        self,
        text: str,
    ) -> List[List[Dict]]:
        """
        Run FastCoref and return parsed clusters.

        Returns
        -------
        [
            [
                {
                    "text":"Barack Obama",
                    "start":0,
                    "end":13
                },
                {
                    "text":"He",
                    "start":42,
                    "end":44
                }
            ],
            ...
        ]
        """

        prediction = self.model.predict(
            texts=[text],
        )

        raw_clusters = prediction[0].get_clusters(as_strings=False)

        parsed_clusters = []

        for cluster in raw_clusters:

            parsed_clusters.append(
                self._cluster_to_mentions(
                    text=text,
                    cluster=cluster,
                )
            )

        logger.info(
            "FastCoref found %d clusters.",
            len(parsed_clusters),
        )

        return parsed_clusters


    def _find_existing_entity(
        self,
        mention: Dict,
        entities: List[Entity],
        threshold: float = 0.30,
    ) -> Entity | None:
        """
        Match a FastCoref mention to an existing NER entity.

        Priority
        --------
        1. Exact span match.
        2. Largest span overlap.
        3. Text equality.
        """

        ##########################################################
        # Exact match
        ##########################################################

        for entity in entities:

            if (
                entity.start == mention["start"]
                and entity.end == mention["end"]
            ):
                return entity

        ##########################################################
        # Best overlap
        ##########################################################

        best_entity = None
        best_score = 0.0

        for entity in entities:

            score = self._span_iou(
                entity.start,
                entity.end,
                mention["start"],
                mention["end"],
            )

            if score > best_score:

                best_score = score
                best_entity = entity

        if best_score >= threshold:

            return best_entity

        ##########################################################
        # Exact text match
        ##########################################################

        mention_text = mention["text"].strip().lower()

        for entity in entities:

            if entity.text.lower() == mention_text:

                return entity

        return None

    def _create_entity(
        self,
        mention: Dict,
        document_id: str,
    ) -> Entity:

        text = mention["text"]

        lower = text.lower()

        if lower in {
            "he",
            "she",
            "it",
            "they",
            "him",
            "her",
            "them",
            "his",
            "their",
            "its",
        }:
            mention_type = "pronoun"

        else:
            mention_type = "nominal"

        return Entity(

            text=text,

            start=mention["start"],
            end=mention["end"],

            document_id=document_id,

            mention_type=mention_type,

            confidence=1.0,

        )

    def _select_canonical(
        self,
        cluster_entities: List[Entity],
    ) -> Entity:

        non_pronouns = [

            e

            for e in cluster_entities

            if e.mention_type != "pronoun"

        ]

        if non_pronouns:

            return max(
                non_pronouns,
                key=lambda x: len(x.text),
            )

        return cluster_entities[0]

    ####################################################################
    # PUBLIC API
    ####################################################################

    def resolve(
        self,
        text: str,
        entities: List[Entity],
    ) -> List[Entity]:

        clusters = self._predict(text)

        document_id = ""

        if entities:
            document_id = entities[0].document_id

        next_cluster = 0

        ####################################################################
        # Iterate over FastCoref clusters
        ####################################################################

        for cluster in clusters:

            cluster_entities = []

            ###############################################################

            for mention in cluster:

                entity = self._find_existing_entity(
                    mention,
                    entities,
                )

                if entity is None:

                    entity = self._create_entity(
                        mention,
                        document_id,
                    )

                    entities.append(entity)

                cluster_entities.append(entity)

            ###############################################################

            canonical = self._select_canonical(
                cluster_entities
            )

            ###############################################################

            for entity in cluster_entities:

                entity.coref_cluster = next_cluster

                entity.is_canonical = (
                    entity is canonical
                )

                if entity is canonical:

                    entity.mention_type = "named"

            next_cluster += 1

        ####################################################################
        # Remaining entities
        ####################################################################

        for entity in entities:

            if entity.coref_cluster is None:

                entity.coref_cluster = next_cluster

                entity.is_canonical = True

                if entity.mention_type is None:

                    entity.mention_type = "named"

                next_cluster += 1

        logger.info(
            "Assigned %d coreference clusters.",
            next_cluster,
        )

        return entities