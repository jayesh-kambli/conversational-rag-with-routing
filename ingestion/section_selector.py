
import json


# Sections that must always be included
MANUAL_INCLUDE = []

# Sections that must always be excluded
MANUAL_EXCLUDE = []


def select_relevant_sections(client, sections, batch_size=15):
    """
    Ask the LLM to identify relevant IPL sections.

    Python retains the original section content.
    The LLM only returns section IDs.
    """

    selected_ids = set()

    for start in range(0, len(sections), batch_size):

        batch = sections[start:start + batch_size]

        section_catalog = []

        for section in batch:
            section_catalog.append({
                "id": section["id"],
                "heading": section["heading"],
                "preview": section["text"][:1500]
            })

        system_prompt = """
You are an expert document analyst building a Retrieval-Augmented
Generation (RAG) knowledge base for Indian Premier League (IPL) information.

Your task is to identify sections useful for answering questions
about the IPL.

INCLUDE sections containing:
- IPL history, background and organization
- Teams, players, squads and player acquisitions
- Auctions, trades and contracts
- Tournament rules and formats
- Season results, standings and rankings
- Player and team records and statistics
- Other factual IPL information useful for answering questions

EXCLUDE sections containing:
- Navigation or table-of-contents content
- Purely decorative or image-only content
- Empty sections
- Duplicate content
- Content unrelated to the IPL

IMPORTANT:
- Evaluate the actual section heading and preview.
- Do not exclude a section merely because it is short.
- Include useful statistical tables.
- Do not rewrite or summarize the source content.
- Return only valid JSON.

Expected JSON format:
{
    "selected_ids": ["section_0", "section_1"]
}
"""

        user_prompt = f"""
Evaluate these IPL document sections:

{json.dumps(section_catalog, ensure_ascii=False, indent=2)}

Return the IDs of all sections that should be included.
"""

        response = client.chat.completions.create(
            model="gpt-6-luna",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )

        result = json.loads(response.choices[0].message.content)

        valid_ids = {section["id"] for section in batch}

        for section_id in result.get("selected_ids", []):
            if section_id in valid_ids:
                selected_ids.add(section_id)

    # Apply manual overrides
    selected_ids.update(MANUAL_INCLUDE)
    selected_ids.difference_update(MANUAL_EXCLUDE)

    return selected_ids
