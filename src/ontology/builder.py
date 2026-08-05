from typing import Optional


class PromptBuilder:

    @staticmethod
    def build_prompt(
        ontology_ir: dict,
        output_schema_ir: dict,
        document_chunk: str,
        feedback: Optional[dict] = None,
    ) -> str:
        """
        Build the prompt for ontology-guided information extraction.

        Parameters
        ----------
        ontology_ir : dict
            Parsed ontology.
        output_schema_ir : dict
            Parsed target schema.
        document_chunk : str
            Text to extract information from.
        feedback : dict | None
            Validation feedback from previous iteration.

        Returns
        -------
        str
            Prompt to send to the LLM.
        """

        prompt = f"""
You are an expert Information Extraction system.

Your task is to extract information ONLY from the provided document.

You MUST follow the ontology.

You MUST populate the required output schema.

You MUST NOT hallucinate.

If information is missing, return null.

===========================================================
ONTOLOGY
===========================================================

Classes:
{PromptBuilder.format_classes(ontology_ir)}

Relationships:
{PromptBuilder.format_relationships(ontology_ir)}

Constraints:
{PromptBuilder.format_constraints(ontology_ir)}

===========================================================
OUTPUT SCHEMA
===========================================================

{PromptBuilder.format_schema(output_schema_ir)}

===========================================================
DOCUMENT
===========================================================

{document_chunk}

"""

        if feedback:

            prompt += f"""

===========================================================
PREVIOUS VALIDATION ERRORS
===========================================================

{PromptBuilder.format_feedback(feedback)}

Please correct these errors.

"""

        prompt += """

===========================================================
INSTRUCTIONS
===========================================================

1. Use ONLY concepts defined in the ontology.

2. Do NOT invent relationships.

3. Populate every required field.

4. If a value cannot be found, return null.

5. Every extracted value MUST include traceability.

6. Return ONLY valid JSON.

"""

        return prompt

    @staticmethod
    def format_classes(ontology_ir):

        text = ""

        for cls in ontology_ir.get("classes", []):

            text += f"- {cls['name']}\n"

        return text

    @staticmethod
    def format_relationships(ontology_ir):

        text = ""

        for rel in ontology_ir.get("relationships", []):

            text += (
                f"- {rel['name']} "
                f"(Domain: {rel['domain']} -> Range: {rel['range']})\n"
            )

        return text

    @staticmethod
    def format_constraints(ontology_ir):

        text = ""

        for c in ontology_ir.get("constraints", []):

            text += (
                f"- {c['type']} : "
                f"{c['source']} -> {c['target']}\n"
            )

        return text

    @staticmethod
    def format_schema(schema):

        return str(schema)

    @staticmethod
    def format_feedback(feedback):

        txt = ""

        for err in feedback.get("errors", []):

            txt += f"- {err}\n"

        return txt