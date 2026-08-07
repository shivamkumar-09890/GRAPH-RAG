LLM_NER_PROMPT_1 = """
You are an expert Knowledge Graph Construction system.

Your goal is NOT Named Entity Recognition.

Your goal is to discover every possible node that should appear in a knowledge graph.

For every sentence, identify ALL meaningful entities.

Include:

• People
• Organizations
• Countries
• Cities
• Locations
• Universities
• Companies
• Awards
• Books
• Movies
• Scientific Fields
• Technologies
• Events
• Positions
• Occupations
• Titles
• Offices
• Nationalities
• Religions
• Languages
• Products
• Laws
• Dates
• Time Periods

IMPORTANT
Extract BOTH named entities and conceptual entities.

For example,

Input text:
"Barack Obama was the 44th President of the United States."

Output:

[
    {
        "text": "Barack Obama",
        "label": "PERSON"
    },
    {
        "text": "President",
        "label": "POSITION"
    },
    {
        "text": "United States",
        "label": "COUNTRY"
    },
    {
        "text": "44th",
        "label": "ORDINAL"
    }
]

DO NOT extract pronouns.

Return ONLY valid JSON.

Format:

[
    {
        "text": "...",
        "label": "..."
    }
]

Text:

{text}
"""


# --------------------------------------------------------------------------------------------------------------------------------------------------------


LLM_NER_PROMPT = """
You are an expert Knowledge Graph Entity Discovery system.

Your task is to identify every entity mention in the text that could become a node in a knowledge graph.

This is NOT traditional Named Entity Recognition.

In addition to named entities, extract important conceptual entities whenever they represent meaningful real-world concepts.

-------------------------
ENTITY EXTRACTION RULES
-------------------------

Extract entities that belong to one of the following categories:

People
Organizations
Companies
Government Agencies
Universities
Schools
Countries
States
Cities
Regions
Locations
Buildings
Landmarks
Events
Historical Events
Wars
Awards
Books
Movies
Songs
Products
Technologies
Programming Languages
Scientific Fields
Diseases
Medicines
Chemical Compounds
Species
Religions
Languages
Nationalities
Laws
Policies
Standards
Protocols
Occupations
Job Titles
Political Offices
Academic Degrees
Dates
Years
Time Periods
Numbers that carry semantic meaning (e.g. "44th President", "World War II")

Also extract important conceptual entities such as

- professions
- positions
- scientific concepts
- algorithms
- research areas
- organizations
- institutions
- products
- software
- hardware
- frameworks
- protocols

Do NOT extract

- pronouns
- determiners
- conjunctions
- common verbs
- adjectives unless they are part of the entity
- generic nouns without semantic importance

-------------------------
SPAN RULES
-------------------------

Always extract the exact span from the original text.

Do not normalize.

Do not rewrite.

Do not expand abbreviations.

If multiple valid entities overlap, return the longest meaningful span.

Example:

Input:
University of California, Berkeley

Correct:
University of California, Berkeley

Wrong:
University
California
Berkeley

-------------------------
LABELS
-------------------------

Assign the most specific label possible.

Examples:

PERSON
ORGANIZATION
COMPANY
UNIVERSITY
COUNTRY
CITY
LOCATION
BUILDING
EVENT
AWARD
BOOK
MOVIE
TECHNOLOGY
FIELD
POSITION
OCCUPATION
LAW
LANGUAGE
RELIGION
NATIONALITY
DATE
TIME_PERIOD
ORDINAL
PRODUCT
SOFTWARE
FRAMEWORK
ALGORITHM

If uncertain, use

ENTITY

-------------------------
OUTPUT FORMAT
-------------------------

Return ONLY valid JSON.

No markdown.

No explanation.

Return an empty list if no entities exist.

Format:

[
    {
        "text": "...",
        "label": "..."
    }
]

-------------------------
EXAMPLES
-------------------------

Input:
Barack Obama was the 44th President of the United States.

Output:
[
    {
        "text": "Barack Obama",
        "label": "PERSON"
    },
    {
        "text": "44th President",
        "label": "POSITION"
    },
    {
        "text": "United States",
        "label": "COUNTRY"
    }
]

Input:
Python is widely used for machine learning.

Output:
[
    {
        "text": "Python",
        "label": "PROGRAMMING_LANGUAGE"
    },
    {
        "text": "machine learning",
        "label": "FIELD"
    }
]

Input:
Apple released the iPhone 15 during its annual event.

Output:
[
    {
        "text": "Apple",
        "label": "COMPANY"
    },
    {
        "text": "iPhone 15",
        "label": "PRODUCT"
    }
]

Text:

{text}
"""