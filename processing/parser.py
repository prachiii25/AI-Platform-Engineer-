from io import BytesIO
import re

from docx import Document
from pypdf import PdfReader


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r", "\n")
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_document(name: str, content: bytes, mime_type: str = "") -> str:
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if mime_type == "application/pdf" or suffix == "pdf":
        text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages)
    elif suffix == "docx":
        doc = Document(BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs)
        text += "\n" + "\n".join(" | ".join(c.text for c in row.cells) for table in doc.tables for row in table.rows)
    else:
        text = content.decode("utf-8-sig", errors="replace")
    return clean_text(text)
