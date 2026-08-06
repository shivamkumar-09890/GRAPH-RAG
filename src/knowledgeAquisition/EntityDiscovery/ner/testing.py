from pathlib import Path
from collections import Counter
import time

from src.knowledgeAquisition.EntityDiscovery.ner.spacy_ner import SpacyNER


DATA_DIR = Path("output/cleaned")
NUM_FILES = 2


def main():

    ner = SpacyNER()

    txt_files = sorted(DATA_DIR.glob("*.txt"))[:NUM_FILES]

    print(f"Testing on {len(txt_files)} documents\n")

    for file in txt_files:

        print("=" * 100)
        print(f"Document : {file.name}")
        print("=" * 100)

        text = file.read_text(encoding="utf-8")

        start = time.time()

        entities = ner.extract(text)

        end = time.time()

        print(f"Processing Time : {end-start:.2f} sec")
        print(f"Total Entities  : {len(entities)}")

        # ------------------------------------------------
        # Label statistics
        # ------------------------------------------------

        label_counter = Counter(e.ner_label for e in entities)

        print("\nEntity Types")

        for label, count in label_counter.most_common():
            print(f"{label:<20} {count}")

        # ------------------------------------------------
        # Most frequent entities
        # ------------------------------------------------

        entity_counter = Counter(e.text for e in entities)

        print("\nTop 40 Entities")

        for entity, count in entity_counter.most_common(40):
            print(f"{entity:<45} {count}")

        # ------------------------------------------------
        # Sample output
        # ------------------------------------------------

        print("\nFirst 50 Extracted Entities")

        for entity in entities[:50]:

            print(
                f"{entity.text:<40}"
                f"{entity.ner_label:<18}"
                f"({entity.start}, {entity.end})"
            )

        print("\n")


if __name__ == "__main__":
    main()