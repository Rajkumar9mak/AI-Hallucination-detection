"""
Structure-aware text chunking module for the RAG Hallucination Detection system.

Splits cleaned document text along heading, paragraph, table-row, and sentence
boundaries while preserving document ID, source name, page number, section, and
character offset metadata for full evidence traceability.
"""

import hashlib
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


def _generate_chunk_id(document_id: str, index: int, page_number: Optional[int] = None) -> str:
    """Generate a deterministic, unique chunk ID from document ID, page, and index."""
    page_str = f"p{page_number}::" if page_number is not None else ""
    raw = f"{document_id}::{page_str}chunk_{index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _generate_document_id(source_name: str) -> str:
    """Generate a deterministic document ID from the source file name."""
    return hashlib.sha256(source_name.encode()).hexdigest()[:12]


_HEADING_LINE_RE = re.compile(
    r"^(?:#{1,6}\s+.+|(?:section|chapter|part)\s+\d+(?:\.\d+)*[:.\s-]+[A-Za-z].+|\d+(?:\.\d+)*\.?\s+[A-Za-z][^\n]{1,75})$",
    re.IGNORECASE,
)


def _is_heading_line(line: str) -> Optional[str]:
    """Return normalized heading title if a line looks like a section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return None
    if stripped.startswith("#"):
        title = stripped.lstrip("#").strip()
        return title or None
    if _HEADING_LINE_RE.match(stripped) and not stripped.endswith((".", "?", ";", ",")):
        return stripped
    return None


def _split_long_text_units(
    text: str,
    base_offset: int,
    max_len: int,
    overlap: int,
) -> list[dict]:
    """
    Split an oversized prose paragraph along sentence/word boundaries with overlap,
    tracking exact character offsets relative to the page text.
    """
    units: list[dict] = []
    n = len(text)
    if n <= max_len:
        return [{"text": text, "char_start": base_offset, "char_end": base_offset + n}]

    start = 0
    step_min = max(1, max_len - overlap)
    lookback = max(min(20, max_len // 2), int(max_len * 0.25))
    while start < n:
        end = min(n, start + max_len)
        if end < n:
            # Look back within bounded window for sentence break, else space/whitespace
            window_floor = max(start + 1, end - lookback)
            best_sentence = -1
            for idx in range(end, window_floor - 1, -1):
                if text[idx - 1] in ".!?\n":
                    best_sentence = idx
                    break
            if best_sentence > start:
                end = best_sentence
            else:
                space_pos = max(text.rfind(" ", window_floor, end), text.rfind("\t", window_floor, end))
                if space_pos > start:
                    end = space_pos

        raw_slice = text[start:end]
        seg = raw_slice.strip()
        if seg:
            lead_trim = len(raw_slice) - len(raw_slice.lstrip())
            trail_trim = len(raw_slice) - len(raw_slice.rstrip())
            seg_start = base_offset + start + lead_trim
            seg_end = base_offset + end - trail_trim
            units.append({
                "text": seg,
                "char_start": seg_start,
                "char_end": seg_end,
            })

        if end >= n:
            break

        next_start = end - overlap
        # Align overlap start forward to a clean word boundary without skipping past `end`
        if overlap > 0 and start < next_start < end and text[next_start - 1] not in " \t\n":
            ws = text.find(" ", next_start, end)
            if ws != -1 and (end - ws) >= max(10, overlap // 3):
                next_start = ws + 1
        # Forward-progress guard (never exceed `end` and always advance past `start`)
        if next_start <= start:
            next_start = min(end, start + step_min)
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return units


def _split_table_block(
    block_text: str,
    base_offset: int,
    max_len: int,
) -> list[dict]:
    """
    Keep table blocks intact whenever <= max_len; otherwise split on row
    boundaries while repeating the column header row for context continuity.
    """
    if len(block_text) <= max_len:
        return [{
            "text": block_text,
            "char_start": base_offset,
            "char_end": base_offset + len(block_text),
            "chunk_type": "table",
        }]

    raw_lines = block_text.splitlines()
    prefix_lines: list[str] = []
    data_start_idx = 0
    if raw_lines and raw_lines[0].strip().startswith("[Table"):
        prefix_lines.append(raw_lines[0].strip())
        data_start_idx = 1
    if data_start_idx < len(raw_lines):
        prefix_lines.append(raw_lines[data_start_idx])
        data_start_idx += 1

    header_block = "\n".join(prefix_lines)
    rows = raw_lines[data_start_idx:]
    if not rows:
        # Single header line longer than max_len: fall back cleanly to line slice
        return [{
            "text": piece["text"],
            "char_start": piece["char_start"],
            "char_end": piece["char_end"],
            "chunk_type": "table",
        } for piece in _split_long_text_units(block_text, base_offset, max_len, overlap=0)]

    chunks: list[dict] = []
    cur_lines = list(prefix_lines)
    approx_offset = base_offset

    for row in rows:
        candidate = "\n".join(cur_lines + [row])
        if len(candidate) <= max_len:
            cur_lines.append(row)
        else:
            emitted = "\n".join(cur_lines)
            if emitted.strip():
                chunks.append({
                    "text": emitted,
                    "char_start": approx_offset,
                    "char_end": min(base_offset + len(block_text), approx_offset + len(emitted)),
                    "chunk_type": "table",
                })
                approx_offset += len(emitted) + 1
            # Start continuation chunk with header repeated if it fits
            if len(header_block) + 1 + len(row) <= max_len:
                cur_lines = list(prefix_lines) + [row]
            else:
                cur_lines = [row[:max_len]]

    if len(cur_lines) > len(prefix_lines) or not chunks:
        emitted = "\n".join(cur_lines)
        if emitted.strip():
            chunks.append({
                "text": emitted,
                "char_start": approx_offset,
                "char_end": min(base_offset + len(block_text), approx_offset + len(emitted)),
                "chunk_type": "table",
            })
    return chunks


def _extract_structural_blocks(text: str, initial_section: Optional[str] = None) -> list[dict]:
    """
    Parse text into ordered structural blocks (headings attached to content,
    table blocks, and prose paragraphs) with character spans and active section.
    """
    blocks: list[dict] = []
    current_section = initial_section
    n = len(text)
    pos = 0

    # Walk paragraph chunks delimited by blank lines, keeping contiguous pipe/table blocks grouped
    raw_paras = re.split(r"(\n\s*\n)", text)
    for part in raw_paras:
        part_len = len(part)
        if not part.strip():
            pos += part_len
            continue

        stripped = part.strip()
        lead_ws = len(part) - len(part.lstrip())
        b_start = pos + lead_ws
        b_end = b_start + len(stripped)
        pos += part_len

        lines = stripped.splitlines()
        first_heading = _is_heading_line(lines[0]) if lines else None
        if first_heading:
            current_section = first_heading

        # Check if this block contains a structured table
        is_table = (
            stripped.startswith("[Table")
            or (len(lines) >= 2 and all("|" in ln for ln in lines[:min(len(lines), 4)]))
        )
        blocks.append({
            "text": stripped,
            "char_start": b_start,
            "char_end": b_end,
            "section": current_section,
            "is_heading_only": bool(first_heading and len(lines) == 1),
            "is_table": is_table,
        })

    # Attach heading-only blocks to their following sibling block so headings stay with context
    merged_blocks: list[dict] = []
    i = 0
    while i < len(blocks):
        blk = blocks[i]
        if blk["is_heading_only"] and i + 1 < len(blocks):
            nxt = blocks[i + 1]
            combined_text = f"{blk['text']}\n{nxt['text']}"
            merged_blocks.append({
                "text": combined_text,
                "char_start": blk["char_start"],
                "char_end": nxt["char_end"],
                "section": blk["section"] or nxt["section"],
                "is_heading_only": False,
                "is_table": nxt["is_table"],
            })
            i += 2
        else:
            merged_blocks.append(blk)
            i += 1

    return merged_blocks


def _legacy_sliding_window_chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    source_name: str = "unknown",
    page_number: Optional[int] = None,
    document_id: Optional[str] = None,
    section: Optional[str] = None,
) -> list[dict]:
    """Legacy character sliding-window chunker kept for fallback comparison."""
    doc_id = document_id or _generate_document_id(source_name)
    chunks: list[dict] = []
    n = len(text)
    step_fallback = max(1, chunk_size - chunk_overlap)
    start = 0
    chunk_index = 0

    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            search_start = max(start + 1, end - int(chunk_size * 0.2))
            best_break = -1
            for i in range(end, search_start - 1, -1):
                if text[i - 1] in ".!?\n":
                    best_break = i
                    break
            if best_break > start:
                end = best_break

        raw_slice = text[start:end]
        chunk_text_content = raw_slice.strip()
        if chunk_text_content:
            lead_trim = len(raw_slice) - len(raw_slice.lstrip())
            trail_trim = len(raw_slice) - len(raw_slice.rstrip())
            char_start = start + lead_trim
            char_end = end - trail_trim
            chunks.append({
                "chunk_id": _generate_chunk_id(doc_id, chunk_index, page_number),
                "document_id": doc_id,
                "source_name": source_name,
                "page_number": page_number,
                "section": section,
                "text": chunk_text_content,
                "metadata": {
                    "chunk_index": chunk_index,
                    "char_start": char_start,
                    "char_end": char_end,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "section": section,
                    "chunk_type": "prose",
                    "chunking_strategy": "sliding_window",
                },
            })
            chunk_index += 1

        if end >= n:
            break

        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = min(end, start + step_fallback)
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return chunks


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    source_name: str = "unknown",
    page_number: Optional[int] = None,
    document_id: Optional[str] = None,
    section: Optional[str] = None,
    strategy: str = "structure_aware",
) -> list[dict]:
    """
    Split text into overlapping, structure-aware chunks with full metadata.

    Preserves heading/section continuity, keeps tables intact where possible (or
    splits on row boundaries with repeated headers), respects paragraph and
    sentence boundaries, avoids orphan micro-chunks, and records exact offsets.
    """
    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than "
            f"chunk_size ({chunk_size})"
        )

    doc_id = document_id or _generate_document_id(source_name)

    if strategy == "sliding_window":
        return _legacy_sliding_window_chunk_text(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source_name=source_name,
            page_number=page_number,
            document_id=doc_id,
            section=section,
        )

    structural_blocks = _extract_structural_blocks(text, initial_section=section)
    if not structural_blocks:
        return []

    # Expand oversized blocks without breaking table rows or mid-sentence where avoidable
    atomic_units: list[dict] = []
    for blk in structural_blocks:
        if blk["is_table"]:
            for sub in _split_table_block(blk["text"], blk["char_start"], chunk_size):
                atomic_units.append({
                    **sub,
                    "section": blk["section"],
                })
        elif len(blk["text"]) > chunk_size:
            for sub in _split_long_text_units(blk["text"], blk["char_start"], chunk_size, chunk_overlap):
                atomic_units.append({
                    **sub,
                    "section": blk["section"],
                    "chunk_type": "prose",
                })
        else:
            atomic_units.append({
                "text": blk["text"],
                "char_start": blk["char_start"],
                "char_end": blk["char_end"],
                "section": blk["section"],
                "chunk_type": "prose",
            })

    # Pack adjacent units into chunks within the same section when they fit in chunk_size
    packed: list[dict] = []
    for unit in atomic_units:
        if not packed:
            packed.append(dict(unit))
            continue

        prev = packed[-1]
        same_section = prev["section"] == unit["section"]
        neither_table = prev["chunk_type"] != "table" and unit["chunk_type"] != "table"
        combined_len = len(prev["text"]) + 2 + len(unit["text"])

        if same_section and neither_table and combined_len <= chunk_size:
            prev["text"] = f"{prev['text']}\n\n{unit['text']}"
            prev["char_end"] = unit["char_end"]
            continue

        # Merge tiny trailing fragment into previous chunk if it still fits within chunk_size
        min_fragment = min(60, max(20, chunk_size // 6))
        if (
            len(unit["text"]) < min_fragment
            and neither_table
            and combined_len <= chunk_size
        ):
            prev["text"] = f"{prev['text']}\n\n{unit['text']}"
            prev["char_end"] = unit["char_end"]
            if not prev["section"] and unit["section"]:
                prev["section"] = unit["section"]
            continue

        packed.append(dict(unit))

    # Apply word-aligned boundary overlap across consecutive unmerged prose blocks within the same section
    if chunk_overlap > 0 and len(packed) > 1:
        overlapped: list[dict] = [packed[0]]
        for idx in range(1, len(packed)):
            prev_item = packed[idx - 1]
            prev_text = prev_item["text"]
            cur = dict(packed[idx])
            already_overlapping = cur["char_start"] < prev_item["char_end"]
            if (
                not already_overlapping
                and cur["chunk_type"] != "table"
                and prev_item["chunk_type"] != "table"
                and cur["section"] == prev_item["section"]
                and len(prev_text) > chunk_overlap
            ):
                tail = prev_text[-chunk_overlap:].lstrip()
                ws = tail.find(" ")
                if ws > 0:
                    tail = tail[ws + 1:].strip()
                if tail and not cur["text"].startswith(tail) and len(tail) + 1 + len(cur["text"]) <= chunk_size:
                    cur["text"] = f"{tail}\n{cur['text']}"
                    tail_pos = text.rfind(tail, prev_item["char_start"], prev_item["char_end"])
                    if tail_pos != -1:
                        cur["char_start"] = tail_pos
            overlapped.append(cur)
        packed = overlapped

    chunks: list[dict] = []
    for chunk_index, item in enumerate(packed):
        chunk_text_content = item["text"].strip()
        if not chunk_text_content:
            continue
        chunk_id = _generate_chunk_id(doc_id, chunk_index, page_number)
        chunks.append({
            "chunk_id": chunk_id,
            "document_id": doc_id,
            "source_name": source_name,
            "page_number": page_number,
            "section": item.get("section"),
            "text": chunk_text_content,
            "metadata": {
                "chunk_index": chunk_index,
                "char_start": item["char_start"],
                "char_end": item["char_end"],
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "section": item.get("section"),
                "chunk_type": item.get("chunk_type", "prose"),
                "chunking_strategy": "structure_aware",
            },
        })

    logger.debug(
        "Created %d structure-aware chunk(s) from %s (page %s), chunk_size=%d, overlap=%d",
        len(chunks), source_name, page_number, chunk_size, chunk_overlap,
    )
    return chunks


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    strategy: str = "structure_aware",
) -> list[dict]:
    """
    Chunk a list of page dicts (from document loaders/cleaning).

    Each page is chunked independently while preserving document_id, source_name,
    page_number, section, and character offsets.
    """
    all_chunks: list[dict] = []

    for page in pages:
        source_name = page.get("source_name", "unknown")
        page_number = page.get("page_number")
        text = page.get("text", "")
        document_id = page.get("document_id")
        section = page.get("section")

        page_chunks = chunk_text(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source_name=source_name,
            page_number=page_number,
            document_id=document_id,
            section=section,
            strategy=strategy,
        )
        all_chunks.extend(page_chunks)

    logger.info(
        "Chunked %d page(s) into %d chunk(s) (size=%d, overlap=%d, strategy=%s)",
        len(pages), len(all_chunks), chunk_size, chunk_overlap, strategy,
    )
    return all_chunks
