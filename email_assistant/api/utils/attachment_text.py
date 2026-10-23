"""Extract attachments (and readable text from PDF, Word, Excel, CSV, text files) from a message."""

import base64
import csv
import io
import logging
from email.header import decode_header, make_header

logger = logging.getLogger(__name__)

MAX_TEXT_PER_ATTACHMENT = 8000


def _pdf(data: bytes) -> str:
    import fitz  # PyMuPDF

    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.is_encrypted:
            return ""
        return "\n".join(page.get_text() for page in doc)


def _docx(data: bytes) -> str:
    from docx import Document

    return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs if p.text.strip())


def _xlsx(data: bytes) -> str:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    lines = []
    for sheet in workbook.worksheets:
        lines.append(f"[Sheet: {sheet.title}]")
        for row in sheet.iter_rows(values_only=True):
            cells = ["" if cell is None else str(cell) for cell in row]
            if any(cells):
                lines.append(" | ".join(cells))
    workbook.close()
    return "\n".join(lines)


def _csv(data: bytes) -> str:
    return "\n".join(" | ".join(row) for row in csv.reader(io.StringIO(data.decode("utf-8", errors="replace"))))


def _plain(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


_EXTRACTORS = {
    "application/pdf": _pdf,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": _docx,
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": _xlsx,
    "text/plain": _plain,
    "text/csv": _csv,
    "text/calendar": _plain,
    "application/ics": _plain,
}


def _filename(part) -> str:
    raw = part.get_filename()
    if not raw:
        return "unnamed"
    try:
        return str(make_header(decode_header(raw))).strip() or "unnamed"
    except Exception:
        return raw


def extract_text(content_type: str, data: bytes) -> str:
    extractor = _EXTRACTORS.get(content_type.lower().split(";")[0].strip())
    if not extractor:
        return ""
    try:
        return extractor(data)[:MAX_TEXT_PER_ATTACHMENT]
    except Exception as exc:
        logger.info("Could not extract %s attachment text: %s", content_type, exc)
        return ""


def extract_attachments_from_message(msg) -> list[dict]:
    """Return [{filename, content_type, size, text, data_b64, content_id}] for every attachment part."""
    attachments = []
    if not msg.is_multipart():
        return attachments
    for part in msg.walk():
        disposition = part.get_content_disposition()
        content_type = part.get_content_type() or "application/octet-stream"
        if disposition not in ("attachment", "inline"):
            continue
        if disposition == "inline" and (content_type.startswith("image/") or not part.get_filename()):
            continue  # inline images are embedded in the HTML body instead
        payload = part.get_payload(decode=True)
        if not payload:
            continue
        attachments.append({
            "filename": _filename(part),
            "content_type": content_type,
            "size": len(payload),
            "text": extract_text(content_type, payload),
            "data_b64": base64.b64encode(payload).decode("ascii"),
            "content_id": (part.get("Content-ID") or "").strip().strip("<>").strip(),
        })
    return attachments
