import json
from dataclasses import asdict
from src.ontology.Parser.owl_parser import OwlParser
from src.ontology.Normalizer.normalizer import OntologyNormalizer

parser = OwlParser("data/20140114.rdf")

parsed = parser.parse()

normalizer = OntologyNormalizer()

ontology = normalizer.normalize(parsed)

with open("output/ontology.json", "w", encoding="utf-8") as f:
    json.dump(
        asdict(ontology),
        f,
        indent=4,
        ensure_ascii=False
    )

print("Ontology saved to output/ontology.json")