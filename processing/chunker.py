import re


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 180) -> list[str]:
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("overlap must be non-negative and smaller than max_chars")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for paragraph in paragraphs:
        while len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            cut = paragraph.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            chunks.append(paragraph[:cut].strip())
            paragraph = paragraph[max(0, cut - overlap):].strip()
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) > max_chars and current:
            chunks.append(current)
            room = max_chars - len(paragraph) - 2
            prefix = current[-min(overlap, room):] if overlap and room > 0 else ""
            current = (prefix + "\n\n" if prefix else "") + paragraph
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [chunk for chunk in chunks if chunk]
