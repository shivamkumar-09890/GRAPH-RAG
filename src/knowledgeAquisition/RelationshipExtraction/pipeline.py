import json
import logging
from dataclasses import asdict
from pathlib import Path
from src.knowledgeAquisition.RelationshipExtraction.llm_relation_extractor import LLMRelationExtractor
from src.models.comnEntity import Entity
from src.llm.factory import LLMFactory
from utils.logging_config import setup_logging

# src.knowledgeAquisition.RelationshipExtraction.pipeline
# ------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------

setup_logging()

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------

TEXT_DIR = Path("output/cleaned")
ENTITY_DIR = Path("output/cleaned_entity")
OUTPUT_DIR = Path("output/cleaned_triplets")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# LLM
# ------------------------------------------------------------------

llm = LLMFactory.create(
    model_name="qwen3:8b",
)

extractor = LLMRelationExtractor(llm=llm)

# ------------------------------------------------------------------
# Process all documents
# ------------------------------------------------------------------

for text_file in sorted(TEXT_DIR.glob("*.txt")):

    document_id = text_file.stem

    entity_file = ENTITY_DIR / f"{document_id}.json"

    if not entity_file.exists():
        logger.warning(
            "Skipping %s because entity file not found.",
            document_id,
        )
        continue

    logger.info("Processing %s", document_id)

    # --------------------------------------------------------------
    # Read document
    # --------------------------------------------------------------

    text = text_file.read_text(
        encoding="utf-8"
    )

    # --------------------------------------------------------------
    # Read entities
    # --------------------------------------------------------------

    with entity_file.open(
        "r",
        encoding="utf-8",
    ) as f:

        entity_data = json.load(f)

    entities = [
        Entity(**entity)
        for entity in entity_data
    ]

    # --------------------------------------------------------------
    # Relation extraction
    # --------------------------------------------------------------

    triplets = extractor.extract(
        text=text,
        entities=entities,
        document_id=document_id,
    )

    # --------------------------------------------------------------
    # Save
    # --------------------------------------------------------------

    output_file = OUTPUT_DIR / f"{document_id}.json"

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            [asdict(t) for t in triplets],
            f,
            indent=4,
            ensure_ascii=False,
        )

    logger.info(
        "Saved %d triplets to %s",
        len(triplets),
        output_file,
    )

logger.info("Relation extraction completed.")