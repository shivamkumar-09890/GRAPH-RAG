import json
import logging
from dataclasses import asdict
from pathlib import Path

from src.knowledgeAquisition.CorefrnceResolution.fastcoref_resolver import FastCorefResolver
from src.knowledgeAquisition.pipeline import EntityDiscoveryPipeline
from src.knowledgeAquisition.EntityDiscovery.ner.spacy_ner import (
    SpacyNER,
)

from utils.logging_config import setup_logging
#src.knowledgeAquisition.testing
logger = logging.getLogger(__name__)

INPUT_DIR = Path("output/cleaned")
OUTPUT_DIR = Path("output/cleaned_entity")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_DOCS = 3


def main():

    logger.info("Initializing Entity Discovery Pipeline.")

    pipeline = EntityDiscoveryPipeline(
        ner=SpacyNER(),
        typer=None,                    # Skip entity typing
        coreference=FastCorefResolver(),  # Run coreference
        linker=None,                   # Skip entity linking
    )

    txt_files = sorted(INPUT_DIR.glob("*.txt"))[:MAX_DOCS]

    logger.info(
        "Found %d documents to process (limit=%d).",
        len(txt_files),
        MAX_DOCS,
    )

    for txt_file in txt_files:

        logger.info("Processing document: %s", txt_file.name)

        try:

            text = txt_file.read_text(
                encoding="utf-8",
                errors="ignore",
            )

            document_id = txt_file.stem

            entities = pipeline.run(
                text=text,
                document_id=document_id,
            )

            output = [asdict(entity) for entity in entities]

            output_file = OUTPUT_DIR / f"{document_id}.json"

            with open(
                output_file,
                "w",
                encoding="utf-8",
            ) as f:

                json.dump(
                    output,
                    f,
                    indent=4,
                    ensure_ascii=False,
                )

            logger.info(
                "Saved %d entities to %s.",
                len(output),
                output_file.name,
            )

        except Exception:

            logger.exception(
                "Failed to process document '%s'.",
                txt_file.name,
            )

    logger.info("Entity discovery completed successfully.")


if __name__ == "__main__":

    setup_logging(
        log_level=logging.DEBUG,
        console_level=logging.DEBUG,
    )

    logger.info("Starting Entity Discovery.")

    main()

    logger.info("Finished.")