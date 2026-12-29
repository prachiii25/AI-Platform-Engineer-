from io import BytesIO
import re

from docx import Document
from pypdf import PdfReader


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r", "\n")
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def label_travel_rows(text: str) -> str:
    if "Hotel (INR)" not in text or "Grade and city tier" not in text:
        return text
    row = re.compile(r"^(G\d+,\s*Tier\s*\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
    lines = []
    for line in text.splitlines():
        match = row.match(line.strip())
        if match:
            grade, hotel, meals, local = match.groups()
            line = f"\n\nGrade and city tier: {grade} | Hotel (INR): {hotel} | Meals (INR): {meals} | Local travel (INR): {local}\n\n"
        lines.append(line)
    return "\n".join(lines)


def parse_document(name: str, content: bytes, mime_type: str = "") -> str:
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if mime_type == "application/pdf" or suffix == "pdf":
        text = label_travel_rows("\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages))
    elif suffix == "docx":
        doc = Document(BytesIO(content))
        sections = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            if not rows:
                continue
            header = rows[0]
            if len(rows) > 1 and any(header):
                sections.extend(
                    " | ".join(
                        f"{('Earned leave days' if label.lower() == 'earned' and header[0].lower() == 'employment type' else label)}: {value}"
                        for label, value in zip(header, row) if label or value
                    )
                    for row in rows[1:]
                )
            else:
                sections.extend(" | ".join(row) for row in rows)
        text = "\n\n".join(sections)
    else:
        text = content.decode("utf-8-sig", errors="replace")
    return clean_text(text)
