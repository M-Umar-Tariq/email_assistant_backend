"""Extract attachments, and readable text from PDF, Word, Excel, CSV and text files."""

import base64
import csv
import io
import logging
import os
from email.header import decode_header, make_header

logger = logging.getLogger(__name__)

MAX_TEXT_PER_ATTACHMENT = 16000
MAX_FILENAME_LENGTH = 200
PATH_SEPARATORS = "/" + chr(92)


def _format_markdown_table(rows: list[list[str]]) -> str:
    """Format a 2D matrix of strings into a clean Markdown table."""
    if not rows:
        return ""

    # Filter out completely empty rows
    clean_rows = []
    for row in rows:
        cells = ["" if cell is None else str(cell).replace("\n", " ").strip() for cell in row]
        if any(cells):
            clean_rows.append(cells)

    if not clean_rows:
        return ""

    # Normalize row lengths
    max_cols = max(len(row) for row in clean_rows)
    normalized = [row + [""] * (max_cols - len(row)) for row in clean_rows]

    header = normalized[0]
    separator = ["---"] * max_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _pdf(data: bytes) -> str:
    """Deep extraction from PDF: layout text + structured table recognition."""
    import fitz  # PyMuPDF

    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.is_encrypted:
            return ""

        output_parts = []
        for page_idx, page in enumerate(doc):
            page_content = []

            # 1. Structured table extraction (invoices, financial statements, schedules)
            has_tables = False
            try:
                if hasattr(page, "find_tables"):
                    tabs = page.find_tables()
                    for tab_idx, tab in enumerate(tabs):
                        raw_table = tab.extract()
                        formatted_table = _format_markdown_table(raw_table)
                        if formatted_table:
                            has_tables = True
                            page_content.append(f"[Table {tab_idx + 1}]\n{formatted_table}")
            except Exception as e:
                logger.debug("PDF table extraction skipped on page %d: %s", page_idx, e)

            # 2. Text layout extraction
            page_text = page.get_text().strip()
            if page_text:
                page_content.append(page_text)

            if page_content:
                output_parts.append("\n\n".join(page_content))

        return "\n\n--- Page Break ---\n\n".join(output_parts)


def _docx(data: bytes) -> str:
    """Deep extraction from DOCX: paragraphs + embedded tables."""
    from docx import Document

    doc = Document(io.BytesIO(data))
    lines = []

    # Extract regular paragraphs
    for p in doc.paragraphs:
        if p.text.strip():
            lines.append(p.text.strip())

    # Deep extract all tables (quotes, line items, contracts)
    for table_idx, table in enumerate(doc.tables):
        table_rows = []
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells]
            table_rows.append(row_cells)

        formatted_table = _format_markdown_table(table_rows)
        if formatted_table:
            lines.append(f"\n[Table {table_idx + 1}]\n{formatted_table}\n")

    return "\n".join(lines)


def _xlsx(data: bytes) -> str:
    """Deep extraction from XLSX: sheet structures with formatted tables."""
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    lines = []
    for sheet in workbook.worksheets:
        lines.append(f"[Sheet: {sheet.title}]")
        rows = []
        for row in sheet.iter_rows(values_only=True):
            cells = ["" if cell is None else str(cell) for cell in row]
            if any(cells):
                rows.append(cells)
        if rows:
            formatted = _format_markdown_table(rows)
            lines.append(formatted)
    workbook.close()
    return "\n\n".join(lines)


def _csv(data: bytes) -> str:
    raw_lines = list(csv.reader(io.StringIO(data.decode("utf-8", errors="replace"))))
    formatted = _format_markdown_table(raw_lines)
    return formatted or "\n".join(" | ".join(row) for row in raw_lines)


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

_EXT_TO_MIME = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".csv": "text/csv",
    ".txt": "text/plain",
    ".log": "text/plain",
    ".json": "text/plain",
    ".xml": "text/plain",
    ".md": "text/plain",
    ".ics": "text/calendar",
}


def safe_filename(raw: str | None) -> str:
    """A filename safe to store, show, and put in a Content-Disposition header.

    The sender chooses this value and it ends up in a response header, so control
    characters (newlines above all) and path separators are replaced.
    """
    if not raw:
        return "unnamed"
    cleaned = "".join(
        " " if ord(character) < 32 or ord(character) == 127 or character in PATH_SEPARATORS
        else character
        for character in str(raw)
    ).strip()
    return cleaned[:MAX_FILENAME_LENGTH] or "unnamed"


def _filename(part) -> str:
    raw = part.get_filename()
    if not raw:
        return "unnamed"
    try:
        decoded = str(make_header(decode_header(raw)))
    except Exception:
        decoded = raw
    return safe_filename(decoded)


def extract_text(content_type: str, data: bytes, filename: str = "") -> str:
    """Deep text and table extraction with mime-type & extension resolution."""
    normalized_mime = content_type.lower().split(";")[0].strip()
    extractor = _EXTRACTORS.get(normalized_mime)

    # If generic binary or unknown mime-type, infer from filename extension
    if not extractor and filename:
        _, ext = os.path.splitext(filename.lower())
        fallback_mime = _EXT_TO_MIME.get(ext)
        if fallback_mime:
            extractor = _EXTRACTORS.get(fallback_mime)

    if not extractor:
        return ""
    try:
        return extractor(data)[:MAX_TEXT_PER_ATTACHMENT]
    except Exception as exc:
        logger.info("Could not extract %s attachment text: %s", content_type, exc)
        return ""


def extract_attachments_from_message(msg) -> list[dict]:
    """Return [{filename, content_type, size, text, data_b64, content_id}] per attachment part."""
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
        fname = _filename(part)
        attachments.append({
            "filename": fname,
            "content_type": content_type,
            "size": len(payload),
            "text": extract_text(content_type, payload, filename=fname),
            "data_b64": base64.b64encode(payload).decode("ascii"),
            "content_id": (part.get("Content-ID") or "").strip().strip("<>").strip(),
        })
    return attachments
