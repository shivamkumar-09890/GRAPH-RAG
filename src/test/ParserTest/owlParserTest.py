from pprint import pprint

from ontology.Parser.owl_parser import OwlParser


def main():
    parser = OwlParser("data/20140114.rdf")

    ontology = parser.parse()

    print("\n========== METADATA ==========")
    pprint(ontology["metadata"])

    print("\n========== CLASSES ==========")
    pprint(ontology["classes"][:10])   # first 10

    print("\n========== OBJECT PROPERTIES ==========")
    pprint(ontology["object_properties"][:10])

    print("\n========== DATA PROPERTIES ==========")
    pprint(ontology["data_properties"][:10])

    print("\n========== RELATIONSHIPS ==========")
    pprint(ontology["relationships"][:10])

    print("\n========== INDIVIDUALS ==========")
    pprint(ontology["individuals"][:10])


if __name__ == "__main__":
    main()