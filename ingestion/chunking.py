
import re
import tiktoken


MIN_TOKENS = 500
TARGET_TOKENS = 1000
MAX_TOKENS = 1500

encoding = tiktoken.get_encoding("cl100k_base")

def clean_text(text):
    if not isinstance(text, str):
        return text

    # Remove standard and malformed image comments
    text = re.sub(
        r'<\s*!?\s*--.*?--\s*>',
        '',
        text,
        flags=re.DOTALL
    )

    # Remove excessive blank lines
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)

    return text.strip()

def count_tokens(text):
    return len(encoding.encode(text))


def split_oversized_text(text, max_tokens=MAX_TOKENS):
    """Split a large paragraph into smaller pieces."""

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces = []
    current = ""

    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()

        if count_tokens(candidate) <= max_tokens:
            current = candidate
        else:
            if current:
                pieces.append(current)

            # Handle an exceptionally long sentence.
            if count_tokens(sentence) > max_tokens:
                words = sentence.split()
                current = ""

                for word in words:
                    candidate = f"{current} {word}".strip()

                    if count_tokens(candidate) <= max_tokens:
                        current = candidate
                    else:
                        if current:
                            pieces.append(current)
                        current = word
            else:
                current = sentence

    if current:
        pieces.append(current)

    return pieces


def split_table(table, max_tokens=MAX_TOKENS):
    """Split a Markdown table by rows and repeat its header."""

    lines = table.splitlines()

    if len(lines) < 3:
        return split_oversized_text(table, max_tokens)

    header = lines[0]
    separator = lines[1]
    rows = lines[2:]

    parts = []
    current_rows = []

    for row in rows:
        candidate = "\n".join(
            [header, separator] + current_rows + [row]
        )

        if current_rows and count_tokens(candidate) > max_tokens:
            parts.append(
                "\n".join([header, separator] + current_rows)
            )
            current_rows = [row]
        else:
            current_rows.append(row)

        # A single row can itself be oversized.
        single_row = "\n".join([header, separator, row])

        if count_tokens(single_row) > max_tokens:
            raise ValueError(
                "A single Markdown table row exceeds MAX_TOKENS. "
                "Review this row manually: " + row[:150]
            )

    if current_rows:
        parts.append(
            "\n".join([header, separator] + current_rows)
        )

    return parts


def section_to_units(section):
    """Convert a section into manageable content blocks."""

    text = clean_text(section["text"])

    # Remove the original heading because create_chunks()
    # adds it separately to preserve section context.
    text = re.sub(
        r"^##\s+.*?(?:\n|$)",
        "",
        text,
        count=1
    ).strip()

    # Split into paragraphs / Markdown blocks.
    blocks = re.split(r"\n\s*\n", text)

    units = []

    for block in blocks:
        block = block.strip()

        if not block:
            continue

        # Detect Markdown table blocks.
        if block.startswith("|") and "\n|" in block:
            if count_tokens(block) > MAX_TOKENS:
                units.extend(split_table(block))
            else:
                units.append(block)

        elif count_tokens(block) > MAX_TOKENS:
            units.extend(
                split_oversized_text(block)
            )

        else:
            units.append(block)

    return units


def create_chunks(sections):

    units = []

    for section in sections:
        heading = section["heading"]

        blocks = section_to_units(section)

        for block in blocks:
            units.append({
                "section": heading,
                "text": block
            })

    chunks = []
    current_text = ""
    current_sections = []

    for unit in units:

        heading = unit["section"]
        content = unit["text"]

        # Add section heading to preserve context.
        section_prefix = f"## {heading}\n\n"

        if not current_text or (
            heading not in current_sections
        ):
            addition = section_prefix + content
        else:
            addition = content

        candidate = (
            current_text + "\n\n" + addition
        ).strip()

        if current_text and count_tokens(candidate) > MAX_TOKENS:
            chunks.append({
                "text": current_text,
                "sections": list(dict.fromkeys(current_sections)),
                "tokens": count_tokens(current_text)
            })

            current_text = section_prefix + content
            current_sections = [heading]

        else:
            current_text = candidate

            if heading not in current_sections:
                current_sections.append(heading)

        # Flush around target size when minimum is reached.
        if count_tokens(current_text) >= TARGET_TOKENS:
            chunks.append({
                "text": current_text,
                "sections": list(dict.fromkeys(current_sections)),
                "tokens": count_tokens(current_text)
            })

            current_text = ""
            current_sections = []

    if current_text.strip():
        chunks.append({
            "text": current_text,
            "sections": list(dict.fromkeys(current_sections)),
            "tokens": count_tokens(current_text)
        })

    # Final safety validation.
    for index, chunk in enumerate(chunks):
        if chunk["tokens"] > MAX_TOKENS:
            raise ValueError(
                f"Chunk {index + 1} exceeds MAX_TOKENS: "
                f"{chunk['tokens']} tokens"
            )

    return [
        {
            "id": f"chunk_{index + 1}",
            **chunk
        }
        for index, chunk in enumerate(chunks)
    ]
