"""
Document loaders for the RAG Hallucination Detection system.

Supports PDF, plain text, Markdown, DOCX, and CSV files.
Extracts text, headings/sections, structured table representations, content
hashes, and source/page metadata for full evidence traceability.
"""

import csv
import hashlib
import io
import logging
import re
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def validate_file_content(raw_bytes: bytes, extension: str, filename: str = "file") -> None:
    """
    Verify actual file header/content matches declared extension to block disguised
    executables or binary payloads (Priority 6 security check).
    """
    ext = (extension or "").lower().strip()
    head = raw_bytes[:4096]
    if ext == ".pdf":
        if b"%PDF-" not in head[:1024]:
            raise ValueError(f"{filename}: file header does not match valid PDF signature (`%PDF-`).")
    elif ext == ".docx":
        if not head.startswith(b"PK\x03\x04"):
            raise ValueError(f"{filename}: file header does not match valid DOCX ZIP signature.")
    elif ext in (".txt", ".md", ".csv"):
        if b"\x00" in head:
            raise ValueError(f"{filename}: binary null bytes detected inside text/markdown/CSV upload.")


def _validate_file(file_path: Path, max_size_mb: int = 50) -> None:
    """Validate that a regular file exists, is non-empty, and is within size limits."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Path is not a regular file: {file_path.name}")
    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"File {file_path.name} is empty (0 bytes).")
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > max_size_mb:
        raise ValueError(
            f"File {file_path.name} is {size_mb:.1f} MB, "
            f"exceeding the {max_size_mb} MB limit."
        )
    with open(file_path, "rb") as fh:
        head = fh.read(4096)
    validate_file_content(head, file_path.suffix.lower(), file_path.name)


def compute_content_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_document_id(source_name: str, content_hash: Optional[str] = None) -> str:
    """Generate a stable document ID derived from name (and content hash when supplied)."""
    raw = f"{source_name}::{content_hash}" if content_hash else source_name
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_NUM_HEADING_RE = re.compile(
    r"^(?:(?:section|chapter|part)\s+\d+(?:\.\d+)*[:.\s-]+|\d+(?:\.\d+)*\.?\s+)"
    r"([A-Za-z][^\n]{1,75})$",
    re.IGNORECASE,
)


def detect_headings_and_sections(
    text: str,
    is_markdown: bool = False,
) -> tuple[list[dict], Optional[str]]:
    """
    Detect headings and section spans in extracted text.

    Returns:
        Tuple of (headings_list, first_section_title).
        Each heading entry has keys: title, level, char_start, char_end.
    """
    if not text or not text.strip():
        return [], None

    headings: list[dict] = []
    offset = 0
    lines = text.splitlines(keepends=True)

    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        line_start = offset
        line_end = offset + len(raw_line)
        offset = line_end

        if not stripped or len(stripped) > 90:
            continue

        md_match = _MD_HEADING_RE.match(stripped)
        if md_match:
            level = len(md_match.group(1))
            title = md_match.group(2).strip()
            if title:
                headings.append({
                    "title": title,
                    "level": level,
                    "char_start": line_start,
                    "char_end": line_end,
                })
            continue

        if stripped.startswith("[Table"):
            continue

        num_match = _NUM_HEADING_RE.match(stripped)
        if num_match and not stripped.endswith((".", "?", ";", ",")):
            headings.append({
                "title": stripped,
                "level": 2 if "." in stripped.split()[0] else 1,
                "char_start": line_start,
                "char_end": line_end,
            })
            continue

        # Short all-caps or title-like standalone line surrounded by whitespace/boundaries
        prev_blank = idx == 0 or not lines[idx - 1].strip()
        next_blank = idx == len(lines) - 1 or not lines[idx + 1].strip()
        if (
            not is_markdown
            and prev_blank
            and next_blank
            and 3 <= len(stripped) <= 65
            and not stripped.endswith((".", "?", "!", ",", ";"))
            and "|" not in stripped
            and any(c.isalpha() for c in stripped)
            and (stripped.isupper() or stripped.istitle())
        ):
            headings.append({
                "title": stripped,
                "level": 1 if stripped.isupper() else 2,
                "char_start": line_start,
                "char_end": line_end,
            })

    first_section = headings[0]["title"] if headings else None
    return headings, first_section


def _extract_markdown_tables(text: str) -> list[dict]:
    """Extract contiguous pipe-delimited table blocks from text."""
    tables: list[dict] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if "|" in lines[i]:
            block: list[str] = []
            while i < len(lines) and "|" in lines[i]:
                block.append(lines[i].strip())
                i += 1
            if len(block) >= 2:
                headers = [c.strip() for c in block[0].strip("|").split("|") if c.strip()]
                tables.append({
                    "row_count": len(block),
                    "headers": headers,
                    "text": "\n".join(block),
                })
        else:
            i += 1
    return tables


def _extract_pdf_column_tables(text: str) -> tuple[str, list[dict]]:
    """
    Detect whitespace-aligned tabular blocks inside PDF page text and add
    structured pipe metadata without altering original text prose unnecessarily.
    """
    lines = text.splitlines()
    tables: list[dict] = []
    i = 0
    while i < len(lines):
        # Heuristic: 2+ consecutive lines containing 2+ columns separated by >=3 spaces
        cols = [c.strip() for c in re.split(r"\s{3,}", lines[i].strip()) if c.strip()]
        if len(cols) >= 3:
            block_rows = [cols]
            j = i + 1
            while j < len(lines):
                next_cols = [c.strip() for c in re.split(r"\s{3,}", lines[j].strip()) if c.strip()]
                if len(next_cols) >= 2 and abs(len(next_cols) - len(cols)) <= 1:
                    block_rows.append(next_cols)
                    j += 1
                else:
                    break
            if len(block_rows) >= 2:
                table_text = "\n".join(" | ".join(r) for r in block_rows)
                tables.append({
                    "row_count": len(block_rows),
                    "headers": block_rows[0],
                    "text": table_text,
                })
                i = j
                continue
        i += 1
    return text, tables


def _order_pymupdf_blocks_reading_order(blocks: list[tuple], page_width: float) -> str:
    """
    Order PyMuPDF text blocks into natural reading order, handling both
    single-column pages and two-column academic papers cleanly.

    Full-width blocks (titles, abstracts, wide figures/tables, banners) act as
    horizontal separators; within each band between full-width blocks, left-column
    blocks are emitted top-to-bottom before right-column blocks when two columns
    actually co-exist in that band.
    """
    text_blocks = [
        b for b in blocks
        if len(b) >= 5 and (len(b) < 7 or b[6] == 0) and str(b[4]).strip()
    ]
    if not text_blocks:
        return ""

    mid = page_width * 0.5
    # Identify wide blocks spanning across the vertical midline
    def _is_wide(b: tuple) -> bool:
        return (b[0] < mid * 0.80 and b[2] > mid * 1.20) or ((b[2] - b[0]) > page_width * 0.62)

    sorted_y = sorted(text_blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
    bands: list[list[tuple]] = []
    current_band: list[tuple] = []

    for blk in sorted_y:
        if _is_wide(blk):
            if current_band:
                bands.append(current_band)
                current_band = []
            bands.append([blk])
        else:
            current_band.append(blk)
    if current_band:
        bands.append(current_band)

    ordered_texts: list[str] = []
    for band in bands:
        if len(band) == 1:
            ordered_texts.append(str(band[0][4]).strip())
            continue
        left_col = [b for b in band if ((b[0] + b[2]) * 0.5) < mid]
        right_col = [b for b in band if ((b[0] + b[2]) * 0.5) >= mid]
        if left_col and right_col:
            # Verify genuine vertical overlap between columns so narrow staggered single-col blocks stay y-sorted
            l_top, l_bot = min(b[1] for b in left_col), max(b[3] for b in left_col)
            r_top, r_bot = min(b[1] for b in right_col), max(b[3] for b in right_col)
            if min(l_bot, r_bot) > max(l_top, r_top) + 10.0:
                left_sorted = sorted(left_col, key=lambda b: (b[1], b[0]))
                right_sorted = sorted(right_col, key=lambda b: (b[1], b[0]))
                for b in left_sorted + right_sorted:
                    ordered_texts.append(str(b[4]).strip())
                continue
        for b in sorted(band, key=lambda b: (b[1], b[0])):
            ordered_texts.append(str(b[4]).strip())

    return "\n\n".join(t for t in ordered_texts if t)


def _extract_pymupdf_boxed_tables(page) -> list[dict]:
    """Extract structured tables detected via PyMuPDF geometric table finding."""
    tables: list[dict] = []
    try:
        finder = page.find_tables()
        for tbl in getattr(finder, "tables", []) or []:
            raw_rows = tbl.extract() or []
            norm_rows: list[list[str]] = []
            for row in raw_rows:
                cleaned_cells = [re.sub(r"\s+", " ", (c or "").strip()) for c in row]
                if any(cleaned_cells):
                    norm_rows.append(cleaned_cells)
            if len(norm_rows) >= 2:
                table_text = "\n".join(" | ".join(r) for r in norm_rows)
                tables.append({
                    "row_count": len(norm_rows),
                    "headers": norm_rows[0],
                    "text": table_text,
                })
    except Exception as exc:
        logger.debug("PyMuPDF find_tables failed cleanly: %s", exc)
    return tables


def _try_ocr_pymupdf_page(page, page_num: int, source_name: str) -> tuple[str, Optional[str]]:
    """
    Attempt OCR on a low-text PDF page ONLY when pytesseract and the tesseract
    binary are both genuinely installed. Never fabricates OCR output.
    """
    if shutil.which("tesseract") is None:
        return "", (
            f"{source_name} page {page_num}: insufficient extractable text (scanned/image page); "
            "OCR skipped because local 'tesseract' binary is unavailable."
        )
    try:
        import importlib
        pytesseract = importlib.import_module("pytesseract")
        from PIL import Image
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        ocr_text = (pytesseract.image_to_string(img) or "").strip()
        if ocr_text:
            return ocr_text, f"{source_name} page {page_num}: text extracted via OCR fallback."
        return "", f"{source_name} page {page_num}: OCR attempted but produced no text."
    except Exception as exc:
        return "", f"{source_name} page {page_num}: OCR failed ({type(exc).__name__}: {exc})."


def load_pdf(file_path: Path) -> list[dict]:
    """
    Extract text from a PDF file, one entry per page with layout-aware
    multi-column ordering, table extraction, section metadata, and honest
    scanned-page / OCR reporting.

    Prefers PyMuPDF (``pymupdf``) for superior multi-column & table extraction
    and falls back to ``pypdf`` / ``PyPDF2`` when unavailable.
    """
    _validate_file(file_path)

    content_hash = compute_content_hash(file_path)
    document_id = compute_document_id(file_path.name, content_hash)

    pages: list[dict] = []
    last_section: Optional[str] = None

    try:
        import pymupdf
        doc = pymupdf.open(str(file_path))
        total_pdf_pages = len(doc)
        try:
            for i, page in enumerate(doc):
                page_num = i + 1
                blocks = page.get_text("blocks") or []
                raw_text = _order_pymupdf_blocks_reading_order(blocks, float(page.rect.width))
                if not raw_text.strip():
                    raw_text = (page.get_text("text", sort=True) or "").strip()

                boxed_tables = _extract_pymupdf_boxed_tables(page)
                page_warning: Optional[str] = None
                ocr_applied = False

                if len(raw_text.strip()) < 40:
                    has_images = bool(page.get_images())
                    ocr_text, ocr_msg = _try_ocr_pymupdf_page(page, page_num, file_path.name)
                    if ocr_text:
                        raw_text = ocr_text
                        ocr_applied = True
                    if ocr_msg and (has_images or not raw_text.strip()):
                        page_warning = ocr_msg
                        logger.warning(ocr_msg)

                if raw_text and raw_text.strip():
                    text, col_tables = _extract_pdf_column_tables(raw_text)
                    all_tables = boxed_tables + col_tables
                    if boxed_tables:
                        extra_table_blocks: list[str] = []
                        norm_body = re.sub(r"\s+", " ", text).lower()
                        for bt in boxed_tables:
                            first_hdr = " ".join(bt["headers"][:2]).strip().lower()
                            if first_hdr and first_hdr not in norm_body:
                                extra_table_blocks.append(f"[Table]\n{bt['text']}")
                            elif "[Table]" not in text:
                                extra_table_blocks.append(f"[Table]\n{bt['text']}")
                        if extra_table_blocks:
                            text = text + "\n\n" + "\n\n".join(extra_table_blocks)

                    headings, first_sec = detect_headings_and_sections(text, is_markdown=False)
                    section = first_sec or last_section
                    if headings:
                        last_section = headings[-1]["title"]
                    page_entry = {
                        "text": text,
                        "page_number": page_num,
                        "total_pages": total_pdf_pages,
                        "source_name": file_path.name,
                        "document_id": document_id,
                        "content_hash": content_hash,
                        "file_format": ".pdf",
                        "section": section,
                        "headings": headings,
                        "tables": all_tables,
                        "ocr_applied": ocr_applied,
                    }
                    if page_warning:
                        page_entry["extraction_warning"] = page_warning
                    pages.append(page_entry)
                elif page_warning:
                    pages.append({
                        "text": f"[Extraction Warning — Page {page_num}: {page_warning}]",
                        "page_number": page_num,
                        "total_pages": total_pdf_pages,
                        "source_name": file_path.name,
                        "document_id": document_id,
                        "content_hash": content_hash,
                        "file_format": ".pdf",
                        "section": last_section,
                        "headings": [],
                        "tables": [],
                        "ocr_applied": False,
                        "is_scanned_placeholder": True,
                        "extraction_warning": page_warning,
                    })
        finally:
            doc.close()

        if not pages:
            logger.warning("No text extracted from PDF: %s", file_path.name)
        return pages
    except ImportError:
        pass

    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            import importlib
            pypdf2 = importlib.import_module("PyPDF2")
            PdfReader = pypdf2.PdfReader
        except ImportError:
            raise ImportError("Neither 'pymupdf', 'pypdf', nor 'PyPDF2' is installed.")

    reader = PdfReader(str(file_path))
    total_pdf_pages = len(reader.pages)
    for i, page in enumerate(reader.pages):
        raw_text = page.extract_text()
        if raw_text and raw_text.strip():
            text, tables = _extract_pdf_column_tables(raw_text)
            headings, first_sec = detect_headings_and_sections(text, is_markdown=False)
            section = first_sec or last_section
            if headings:
                last_section = headings[-1]["title"]
            pages.append({
                "text": text,
                "page_number": i + 1,
                "total_pages": total_pdf_pages,
                "source_name": file_path.name,
                "document_id": document_id,
                "content_hash": content_hash,
                "file_format": ".pdf",
                "section": section,
                "headings": headings,
                "tables": tables,
                "ocr_applied": False,
            })
    if not pages:
        logger.warning("No text extracted from PDF: %s", file_path.name)
    return pages


def load_text(file_path: Path) -> list[dict]:
    """
    Load a plain-text or Markdown file with heading/section and table metadata.
    """
    _validate_file(file_path)
    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes[:4096]:
        raise ValueError(f"File {file_path.name} appears to be binary rather than valid text.")

    text = raw_bytes.decode("utf-8", errors="replace")
    if not text.strip():
        logger.warning("Empty text file: %s", file_path.name)
        return []

    ext = file_path.suffix.lower() or ".txt"
    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    document_id = compute_document_id(file_path.name, content_hash)
    is_md = ext == ".md"
    headings, first_sec = detect_headings_and_sections(text, is_markdown=is_md)
    tables = _extract_markdown_tables(text)

    return [{
        "text": text,
        "page_number": 1,
        "source_name": file_path.name,
        "document_id": document_id,
        "content_hash": content_hash,
        "file_format": ext,
        "section": first_sec,
        "headings": headings,
        "tables": tables,
    }]


def load_docx(file_path: Path) -> list[dict]:
    """
    Extract paragraphs (preserving headings/sections) and tables from a DOCX file.
    """
    _validate_file(file_path)

    try:
        import importlib
        docx_mod = importlib.import_module("docx")
        Document = docx_mod.Document
    except ImportError:
        raise ImportError("python-docx is required to read .docx files. Please install python-docx.")

    content_hash = compute_content_hash(file_path)
    document_id = compute_document_id(file_path.name, content_hash)

    doc = Document(str(file_path))
    parts: list[str] = []
    tables_meta: list[dict] = []

    para_map = {p._p: p for p in doc.paragraphs}
    table_map = {t._tbl: t for t in getattr(doc, "tables", [])}

    # Walk body elements in true document order so headings remain aligned with tables/text
    body = getattr(getattr(doc, "element", None), "body", None)
    if body is not None:
        for child in body:
            if child in para_map:
                p = para_map[child]
                txt = (p.text or "").strip()
                if not txt:
                    continue
                style_name = str(getattr(getattr(p, "style", None), "name", "") or "")
                if style_name.lower().startswith("heading"):
                    digits = re.findall(r"\d+", style_name)
                    lvl = min(int(digits[0]), 6) if digits else 1
                    parts.append(f"{'#' * lvl} {txt}")
                elif style_name.lower() == "title":
                    parts.append(f"# {txt}")
                else:
                    parts.append(txt)
            elif child in table_map:
                table = table_map[child]
                row_lines: list[str] = []
                for row in table.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        row_lines.append(" | ".join(cells))
                if row_lines:
                    block = "\n".join(row_lines)
                    parts.append(f"[Table]\n{block}")
                    headers = [c.strip() for c in row_lines[0].split("|") if c.strip()]
                    tables_meta.append({
                        "row_count": len(row_lines),
                        "headers": headers,
                        "text": block,
                    })
    else:
        for p in doc.paragraphs:
            if p.text and p.text.strip():
                parts.append(p.text.strip())
        for table in getattr(doc, "tables", []):
            row_lines = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    row_lines.append(" | ".join(cells))
            if row_lines:
                block = "\n".join(row_lines)
                parts.append(f"[Table]\n{block}")
                headers = [c.strip() for c in row_lines[0].split("|") if c.strip()]
                tables_meta.append({
                    "row_count": len(row_lines),
                    "headers": headers,
                    "text": block,
                })

    text = "\n\n".join(parts)
    if not text.strip():
        logger.warning("No text extracted from DOCX: %s", file_path.name)
        return []

    headings, first_sec = detect_headings_and_sections(text, is_markdown=True)
    return [{
        "text": text,
        "page_number": 1,
        "source_name": file_path.name,
        "document_id": document_id,
        "content_hash": content_hash,
        "file_format": ".docx",
        "section": first_sec,
        "headings": headings,
        "tables": tables_meta,
    }]


def load_csv(file_path: Path, rows_per_section: int = 25) -> list[dict]:
    """
    Load a CSV file into structured table-aware sections preserving column headers.

    Large CSVs are grouped into row batches (`rows_per_section`) so each chunk
    retains the column header context and traceability.
    """
    _validate_file(file_path)
    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes[:4096]:
        raise ValueError(f"CSV file {file_path.name} appears to contain binary data.")

    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    document_id = compute_document_id(file_path.name, content_hash)
    decoded = raw_bytes.decode("utf-8-sig", errors="replace")

    reader = csv.reader(io.StringIO(decoded))
    rows = [
        [cell.strip() for cell in row]
        for row in reader
        if any(cell.strip() for cell in row)
    ]
    if not rows:
        logger.warning("CSV file has no non-empty rows: %s", file_path.name)
        return []

    headers = rows[0]
    data_rows = rows[1:]
    if not data_rows:
        # Header-only CSV still preserved explicitly
        header_line = " | ".join(headers)
        return [{
            "text": f"[Table: {file_path.name}]\n{header_line}",
            "page_number": 1,
            "source_name": file_path.name,
            "document_id": document_id,
            "content_hash": content_hash,
            "file_format": ".csv",
            "section": f"Rows 0-0 ({file_path.name})",
            "headings": [{"title": file_path.name, "level": 1, "char_start": 0, "char_end": len(file_path.name) + 9}],
            "tables": [{"row_count": 1, "headers": headers, "text": header_line}],
        }]

    header_line = " | ".join(headers)
    pages: list[dict] = []
    for batch_idx, start_row in enumerate(range(0, len(data_rows), max(rows_per_section, 1))):
        batch = data_rows[start_row:start_row + max(rows_per_section, 1)]
        row_start_num = start_row + 1
        row_end_num = start_row + len(batch)
        section_title = f"Rows {row_start_num}-{row_end_num}"

        table_lines = [header_line]
        for r in batch:
            padded = r + [""] * max(0, len(headers) - len(r))
            table_lines.append(" | ".join(padded[:len(headers)]))
        table_body = "\n".join(table_lines)
        text = f"# {file_path.name} ({section_title})\n[Table]\n{table_body}"

        pages.append({
            "text": text,
            "page_number": batch_idx + 1,
            "source_name": file_path.name,
            "document_id": document_id,
            "content_hash": content_hash,
            "file_format": ".csv",
            "section": section_title,
            "headings": [{"title": f"{file_path.name} ({section_title})", "level": 1, "char_start": 0, "char_end": 0}],
            "tables": [{"row_count": len(table_lines), "headers": headers, "text": table_body}],
        })

    return pages


# Mapping from file extension to loader function
_LOADERS = {
    ".pdf": load_pdf,
    ".txt": load_text,
    ".md": load_text,
    ".docx": load_docx,
    ".csv": load_csv,
}


def load_document(file_path: Path, max_size_mb: int = 50) -> list[dict]:
    """
    Load a document and return its pages/sections with metadata.

    Args:
        file_path: Path to the document file.
        max_size_mb: Maximum allowed file size in MB.

    Returns:
        List of dicts, each with keys: text, page_number, source_name,
        plus Phase 3 metadata (document_id, content_hash, file_format, section, headings, tables).
    """
    file_path = Path(file_path)
    _validate_file(file_path, max_size_mb)

    ext = file_path.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(
            f"Unsupported file format: {ext}. "
            f"Supported formats: {', '.join(_LOADERS.keys())}"
        )

    logger.info("Loading document: %s (format: %s)", file_path.name, ext)
    pages = loader(file_path)
    logger.info(
        "Extracted %d page(s) from %s", len(pages), file_path.name
    )
    return pages


def load_directory_with_report(
    dir_path: Path,
    supported_formats: Optional[tuple[str, ...]] = None,
    max_size_mb: int = 50,
    deduplicate: bool = True,
) -> dict:
    """
    Load all supported documents from a directory, detect duplicate contents,
    and track per-file errors.

    Returns:
        Dict with keys:
            pages, files_attempted, files_loaded, file_errors, warnings,
            duplicates, file_hashes.
    """
    dir_path = Path(dir_path)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    if supported_formats is None:
        supported_formats = tuple(_LOADERS.keys())

    all_pages: list[dict] = []
    files_attempted: list[str] = []
    files_loaded: list[str] = []
    file_errors: list[dict] = []
    warnings: list[str] = []
    duplicates: list[dict] = []
    file_hashes: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}

    all_entries = sorted(f for f in dir_path.iterdir() if f.is_file())
    supported_files = [
        f for f in all_entries if f.suffix.lower() in supported_formats
    ]
    unsupported_files = [
        f for f in all_entries if f.suffix.lower() not in supported_formats
    ]

    for uf in unsupported_files:
        msg = f"Skipped unsupported file format '{uf.suffix or '(none)'}': {uf.name}"
        logger.warning(msg)
        warnings.append(msg)

    if not supported_files:
        logger.warning("No supported documents found in %s", dir_path)
        return {
            "pages": all_pages,
            "files_attempted": files_attempted,
            "files_loaded": files_loaded,
            "file_errors": file_errors,
            "warnings": warnings,
            "duplicates": duplicates,
            "file_hashes": file_hashes,
        }

    for file_path in supported_files:
        files_attempted.append(file_path.name)
        try:
            content_hash = compute_content_hash(file_path)
            file_hashes[file_path.name] = content_hash

            if content_hash in seen_hashes:
                original_file = seen_hashes[content_hash]
                dup_info = {
                    "file": file_path.name,
                    "duplicate_of": original_file,
                    "content_hash": content_hash[:16],
                }
                duplicates.append(dup_info)
                warn_msg = (
                    f"Duplicate document detected: '{file_path.name}' matches "
                    f"'{original_file}' (sha256:{content_hash[:12]})."
                )
                logger.warning(warn_msg)
                warnings.append(warn_msg)
                if deduplicate:
                    continue

            pages = load_document(file_path, max_size_mb)
            if not pages:
                err_msg = f"No extractable text found in {file_path.name}."
                logger.warning(err_msg)
                file_errors.append({"file": file_path.name, "error": err_msg})
                continue

            seen_hashes.setdefault(content_hash, file_path.name)
            for pg in pages:
                w = pg.get("extraction_warning")
                if w and w not in warnings:
                    warnings.append(w)
            all_pages.extend(pages)
            files_loaded.append(file_path.name)
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            logger.exception("Failed to load %s: %s", file_path.name, err_msg)
            file_errors.append({"file": file_path.name, "error": err_msg})

    logger.info(
        "Loaded %d page(s) from %d/%d file(s) in %s (%d error(s), %d duplicate(s))",
        len(all_pages), len(files_loaded), len(files_attempted), dir_path, len(file_errors), len(duplicates),
    )
    return {
        "pages": all_pages,
        "files_attempted": files_attempted,
        "files_loaded": files_loaded,
        "file_errors": file_errors,
        "warnings": warnings,
        "duplicates": duplicates,
        "file_hashes": file_hashes,
    }


def load_directory(
    dir_path: Path,
    supported_formats: Optional[tuple[str, ...]] = None,
    max_size_mb: int = 50,
) -> list[dict]:
    """Load all supported documents from a directory and return extracted page dicts."""
    return load_directory_with_report(
        dir_path=dir_path,
        supported_formats=supported_formats,
        max_size_mb=max_size_mb,
    )["pages"]
