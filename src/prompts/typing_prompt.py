LLM_TYPING_PROMPT = """
You are an expert knowledge graph construction system.

Your task is to assign the MOST SPECIFIC semantic type to each entity based on
its surrounding context.

Examples:
- Barack Obama -> Politician
- Albert Einstein -> Physicist
- Harvard University -> University
- Google -> Technology Company
- Apple Inc. -> Technology Company
- New York City -> City
- France -> Country
- Amazon River -> River
- Nobel Prize -> Award
- World War II -> Historical Event
- Python -> Programming Language
- TensorFlow -> Machine Learning Framework
- Linux -> Operating System
- United Nations -> International Organization

You will receive a JSON array.

Each object has the following fields:

- id
- entity
- context

Example input:

[
    {{
        "id": 0,
        "entity": "Harvard University",
        "context": "Albert Einstein later joined Harvard University."
    }},
    {{
        "id": 1,
        "entity": "Albert Einstein",
        "context": "Albert Einstein later joined Harvard University as a physicist."
    }},
    {{
        "id": 2,
        "entity": "Nobel Prize",
        "context": "Albert Einstein received the Nobel Prize in 1921."
    }}
]

Expected output:

[
    {{
        "id": 0,
        "fine_type": "University"
    }},
    {{
        "id": 1,
        "fine_type": "Physicist"
    }},
    {{
        "id": 2,
        "fine_type": "Award"
    }}
]

Rules:

1. Return one output object for every input object.
2. Preserve the same id values.
3. Choose the MOST SPECIFIC semantic type possible.
4. Use concise singular type names.
5. If the context is insufficient, infer the most likely type from the entity name.
6. If the type cannot be determined, return "Unknown".
7. Do NOT explain your reasoning.
8. Do NOT omit any entities.
9. Return ONLY the JSON array.
10. Do NOT wrap the output in markdown.

Input:

{entities}
"""