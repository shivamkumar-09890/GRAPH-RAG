import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from src.Preprocessing.preprocess_stage1 import Stage1Preprocessor
from src.graph.neo4j_triplet_loader import run_neo4j_triplet_pipeline
from src.ontology.ontoparser.rdf_parser import RDFParser

from src.knowledgeAquisition.CorefrnceResolution.fastcoref_resolver import (
    FastCorefResolver,
)
from src.knowledgeAquisition.EntityDiscovery.ner.spacy_ner import (
    SpacyNER,
)
from src.knowledgeAquisition.pipeline import (
    EntityDiscoveryPipeline,
)
from utils.logging_config import setup_logging
from src.knowledgeAquisition.RelationshipExtraction.llm_relation_extractor import (
    LLMRelationExtractor,
)
from src.models.comnEntity import Entity
from src.llm.factory import LLMFactory
from src.graph.semantic_schema_projector import (
    run_schema_alignment,
)


logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

ONTOLOGY_INPUT_PATH = Path("data/20140114.rdf")
ONTOLOGY_OUTPUT_PATH = Path("output/ontology.json")

CLEANED_DOCUMENTS_DIR = Path("output/cleaned")
ENTITY_OUTPUT_DIR = Path("output/cleaned_entity")
TRIPLET_OUTPUT_DIR = Path("output/cleaned_triplets")

# Set to None to process all documents.
MAX_DOCS: Optional[int] = None

# ------------------------------------------------------------------
# Stage 1: Ontology parsing
# ------------------------------------------------------------------

def run_ontology_parsing() -> None:
    """
    Parse the RDF ontology and save its JSON representation.
    """

    logger.info("=" * 80)
    logger.info("Stage 1: Ontology Parsing")
    logger.info("=" * 80)

    if not ONTOLOGY_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Ontology file not found: {ONTOLOGY_INPUT_PATH}"
        )

    ONTOLOGY_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    parser = RDFParser()

    parser.parse(str(ONTOLOGY_INPUT_PATH))
    parser.summary()
    parser.save(
        output_path=str(ONTOLOGY_OUTPUT_PATH),
    )

    logger.info(
        "Ontology saved to: %s",
        ONTOLOGY_OUTPUT_PATH,
    )


# ------------------------------------------------------------------
# Stage 2: Document preprocessing
# ------------------------------------------------------------------

def run_document_preprocessing() -> None:
    """
    Clean and preprocess the source documents.
    """

    logger.info("=" * 80)
    logger.info("Stage 2: Document Preprocessing")
    logger.info("=" * 80)

    preprocessor = Stage1Preprocessor()
    preprocessor.run()

    logger.info(
        "Document preprocessing completed. Output directory: %s",
        CLEANED_DOCUMENTS_DIR,
    )


# ------------------------------------------------------------------
# Stage 3: Entity discovery and coreference resolution
# ------------------------------------------------------------------

def run_entity_discovery() -> None:
    """
    Run NER and coreference resolution on cleaned documents.
    """

    logger.info("=" * 80)
    logger.info("Stage 3: Entity Discovery and Coreference Resolution")
    logger.info("=" * 80)

    if not CLEANED_DOCUMENTS_DIR.exists():
        raise FileNotFoundError(
            f"Cleaned document directory not found: "
            f"{CLEANED_DOCUMENTS_DIR}"
        )

    ENTITY_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger.info("Initializing Entity Discovery Pipeline.")

    pipeline = EntityDiscoveryPipeline(
        ner=SpacyNER(),
        typer=None,
        coreference=FastCorefResolver(),
        linker=None,
    )

    txt_files = sorted(
        CLEANED_DOCUMENTS_DIR.glob("*.txt")
    )

    if MAX_DOCS is not None:
        txt_files = txt_files[:MAX_DOCS]

    logger.info(
        "Found %d cleaned documents to process.",
        len(txt_files),
    )

    if not txt_files:
        logger.warning(
            "No text documents found in %s.",
            CLEANED_DOCUMENTS_DIR,
        )
        return

    successful_documents = 0
    failed_documents = 0
    total_entities = 0

    for document_number, txt_file in enumerate(
        txt_files,
        start=1,
    ):
        logger.info(
            "Processing document %d/%d: %s",
            document_number,
            len(txt_files),
            txt_file.name,
        )

        try:
            text = txt_file.read_text(
                encoding="utf-8",
                errors="ignore",
            )

            if not text.strip():
                logger.warning(
                    "Skipping empty document: %s",
                    txt_file.name,
                )
                continue

            document_id = txt_file.stem

            entities = pipeline.run(
                text=text,
                document_id=document_id,
            )

            entity_data = [
                asdict(entity)
                for entity in entities
            ]

            output_file = (
                ENTITY_OUTPUT_DIR
                / f"{document_id}.json"
            )

            with output_file.open(
                mode="w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    entity_data,
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

            successful_documents += 1
            total_entities += len(entity_data)

            logger.info(
                "Saved %d entities to %s.",
                len(entity_data),
                output_file,
            )

        except Exception:
            failed_documents += 1

            logger.exception(
                "Failed to process document: %s",
                txt_file.name,
            )

    logger.info(
        "Entity discovery completed: "
        "successful=%d, failed=%d, total_entities=%d.",
        successful_documents,
        failed_documents,
        total_entities,
    )

def run_relationship_extraction() -> None:
    """
    Extract relationships from cleaned documents and discovered entities.
    """

    logger.info("=" * 80)
    logger.info("Stage 4: Relationship Extraction")
    logger.info("=" * 80)

    TRIPLET_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    llm = LLMFactory.create(
        model_name="qwen3:8b",
    )

    extractor = LLMRelationExtractor(
        llm=llm,
    )

    text_files = sorted(
        CLEANED_DOCUMENTS_DIR.glob("*.txt")
    )

    # Apply the same document limit used during entity discovery.
    if MAX_DOCS is not None:
        text_files = text_files[:MAX_DOCS]

    successful_documents = 0
    failed_documents = 0
    total_triplets = 0

    for text_file in text_files:
        document_id = text_file.stem

        entity_file = (
            ENTITY_OUTPUT_DIR
            / f"{document_id}.json"
        )

        if not entity_file.exists():
            logger.warning(
                "Skipping '%s' because its entity file was not found.",
                document_id,
            )
            continue

        logger.info(
            "Extracting relationships from: %s",
            document_id,
        )

        try:
            text = text_file.read_text(
                encoding="utf-8",
                errors="ignore",
            )

            with entity_file.open(
                mode="r",
                encoding="utf-8",
            ) as file:
                entity_data = json.load(file)

            entities = [
                Entity(**entity)
                for entity in entity_data
            ]

            triplets = extractor.extract(
                text=text,
                entities=entities,
                document_id=document_id,
            )

            output_file = (
                TRIPLET_OUTPUT_DIR
                / f"{document_id}.json"
            )

            with output_file.open(
                mode="w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    [asdict(triplet) for triplet in triplets],
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

            successful_documents += 1
            total_triplets += len(triplets)

            logger.info(
                "Saved %d triplets to %s.",
                len(triplets),
                output_file,
            )

        except Exception:
            failed_documents += 1

            logger.exception(
                "Relationship extraction failed for: %s",
                document_id,
            )

    logger.info(
        "Relationship extraction completed: "
        "successful=%d, failed=%d, total_triplets=%d.",
        successful_documents,
        failed_documents,
        total_triplets,
    )


# ------------------------------------------------------------------
# Complete pipeline
# ------------------------------------------------------------------

def main() -> None:
    """
    Execute the complete knowledge acquisition pipeline.

    RDF ontology
        -> Ontology JSON

    Source documents
        -> Preprocessing
        -> Cleaned text
        -> Named Entity Recognition
        -> Coreference Resolution
        -> Entity JSON
    """

    logger.info("=" * 80)
    logger.info("Starting Complete Knowledge Acquisition Pipeline")
    logger.info("=" * 80)

    try:
        run_ontology_parsing()
        run_document_preprocessing()
        run_entity_discovery()
        run_relationship_extraction()
        run_neo4j_triplet_pipeline()
        run_schema_alignment()

    except Exception:
        logger.exception(
            "The knowledge acquisition pipeline failed."
        )
        raise

    logger.info("=" * 80)
    logger.info(
        "Complete Knowledge Acquisition Pipeline Finished Successfully"
    )
    logger.info("=" * 80)

    



if __name__ == "__main__":
    setup_logging(
        log_level=logging.DEBUG,
        console_level=logging.DEBUG,
    )

    main()