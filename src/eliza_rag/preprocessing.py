from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .models import ChunkRecord, FilingMetadata

HEADER_PATTERN = re.compile(r"^([^:\n]+):\s*(.+)$")
ITEM_MARKER_PATTERN = re.compile(r"(?i)(?<![A-Za-z])item\s+(?P<item>\d+[a-zA-Z]?)\.\s*")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
WHITESPACE_PATTERN = re.compile(r"\s+")
XBRL_TOKEN_PATTERN = re.compile(r"(http://fasb\.org/[^\s]+|iso4217:[A-Z]{3}|xbrli:[\w:]+)")
STANDARD_SECTION_TITLES = {
    "1": "Business",
    "1a": "Risk Factors",
    "1c": "Cybersecurity",
    "2": "Management's Discussion and Analysis",
    "3": "Legal Proceedings",
    "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7a": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
}


@dataclass(slots=True)
class FilingDocument:
    metadata: FilingMetadata
    clean_text: str


def parse_filename_metadata(path: Path) -> dict[str, str]:
    stem = path.stem
    parts = stem.split("_")
    metadata = {
        "ticker": parts[0] if len(parts) > 0 else "UNKNOWN",
        "filing_type": parts[1] if len(parts) > 1 else "UNKNOWN",
        "quarter": parts[2] if len(parts) > 2 else "",
        "filing_date": parts[3] if len(parts) > 3 else "",
    }
    return metadata


def extract_header_and_body(raw_text: str) -> tuple[dict[str, str], str]:
    header: dict[str, str] = {}
    body_lines: list[str] = []
    in_header = True
    for line in raw_text.splitlines():
        stripped = line.strip()
        if in_header and not stripped:
            continue
        if in_header and set(stripped) == {"="}:
            in_header = False
            continue
        if in_header:
            match = HEADER_PATTERN.match(stripped)
            if match:
                header[match.group(1).strip().lower()] = match.group(2).strip()
                continue
            in_header = False
        body_lines.append(line)
    return header, "\n".join(body_lines)


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_xbrl_noise(text: str) -> str:
    text = XBRL_TOKEN_PATTERN.sub(" ", text)
    text = re.sub(r"(?:[a-z]{2,}:[A-Za-z0-9_.-]+\s*){4,}", " ", text)
    text = re.sub(r"(?:https?://\S+\s*){3,}", " ", text)
    return normalize_text(text)


def trim_to_business_content(text: str) -> str:
    if len(text) < 3000:
        return text

    anchors = [
        "TABLE OF CONTENTS",
        "This Annual Report on Form 10-K",
        "This Quarterly Report on Form 10-Q",
        "PART I",
        "Item 1.",
    ]
    positions = [text.find(anchor) for anchor in anchors if text.find(anchor) >= 0]
    if positions:
        start = min(positions)
        if start > 1000:
            text = text[start:]
    return normalize_text(text)


def load_filing(path: Path) -> FilingDocument:
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    filename_meta = parse_filename_metadata(path)
    header, body = extract_header_and_body(raw_text)
    clean_body = trim_to_business_content(strip_xbrl_noise(body))

    metadata = FilingMetadata(
        ticker=header.get("ticker", filename_meta["ticker"]),
        company=header.get("company", filename_meta["ticker"]),
        filing_type=header.get("filing type", filename_meta["filing_type"]),
        filing_date=header.get("filing date", filename_meta["filing_date"]),
        report_period=header.get("report period", ""),
        cik=header.get("cik"),
        source_url=header.get("url"),
        source_filename=path.name,
    )
    return FilingDocument(metadata=metadata, clean_text=clean_body)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def filing_year(report_period: str, filing_date: str) -> int | None:
    raw = report_period or filing_date
    match = re.search(r"(20\d{2})", raw or "")
    return int(match.group(1)) if match else None


def section_key_for_title(title: str | None) -> str | None:
    if not title:
        return None
    lowered = title.lower()
    if "risk factor" in lowered:
        return "risk_factors"
    if "management" in lowered or "results of operations" in lowered:
        return "mda"
    if "business" in lowered:
        return "business"
    if "legal" in lowered:
        return "legal"
    if "cybersecurity" in lowered:
        return "cybersecurity"
    if "market risk" in lowered:
        return "market_risk"
    return re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")


def split_into_sections(text: str) -> list[tuple[str | None, str]]:
    matches = list(ITEM_MARKER_PATTERN.finditer(text))
    if not matches:
        return [(None, text)]

    sections: list[tuple[str | None, str]] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        title = infer_section_title(match.group("item"), text[match.end(): end])
        section_text = text[start:end].strip()
        if len(section_text) < 80:
            continue
        sections.append((title, section_text))

    return sections or [(None, text)]


def infer_section_title(item: str, section_slice: str) -> str:
    normalized = normalize_text(section_slice[:180]).replace("|", " ")
    normalized = re.sub(r"\s+", " ", normalized)
    known_titles = [
        "Risk Factors",
        "Business",
        "Cybersecurity",
        "Legal Proceedings",
        "Management's Discussion and Analysis of Financial Condition and Results of Operations",
        "Management’s Discussion and Analysis of Financial Condition and Results of Operations",
        "Management's Discussion and Analysis",
        "Management’s Discussion and Analysis",
        "Quantitative and Qualitative Disclosures About Market Risk",
        "Financial Statements and Supplementary Data",
        "Financial Statements",
        "[Reserved]",
    ]
    lowered = normalized.lower()
    for title in known_titles:
        if lowered.startswith(title.lower()):
            return title.replace("’", "'")
    return STANDARD_SECTION_TITLES.get(item.lower(), f"Item {item.upper()}")


def chunk_text(text: str, max_chars: int, overlap_chars: int = 180) -> list[str]:
    if len(text) <= max_chars:
        return [text.strip()]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        boundary = text.rfind("\n", start + int(max_chars * 0.6), end)
        if boundary == -1:
            boundary = text.rfind(". ", start + int(max_chars * 0.6), end)
            if boundary != -1:
                boundary += 1
        if boundary == -1 or boundary <= start:
            boundary = end
        chunk = text[start:boundary].strip()
        if chunk:
            chunks.append(chunk)
        if boundary >= len(text):
            break
        start = max(boundary - overlap_chars, start + 1)
    return chunks


def build_chunks_for_filing(path: Path, max_chunk_chars: int) -> list[ChunkRecord]:
    filing = load_filing(path)
    year = filing_year(filing.metadata.report_period, filing.metadata.filing_date)
    sections = split_into_sections(filing.clean_text)

    records: list[ChunkRecord] = []
    section_counter = 0
    for title, section_text in sections:
        section_counter += 1
        key = section_key_for_title(title)
        for chunk_index, chunk_text_value in enumerate(chunk_text(section_text, max_chunk_chars), start=1):
            metadata_payload = filing.metadata.to_dict()
            metadata_payload["section_title"] = title
            metadata = FilingMetadata(**metadata_payload)
            chunk_id = (
                f"{filing.metadata.source_filename}::section-{section_counter}"
                f"::chunk-{chunk_index}"
            )
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    text=WHITESPACE_PATTERN.sub(" ", chunk_text_value).strip(),
                    tokenized_text=tokenize(chunk_text_value),
                    metadata=metadata,
                    section_key=key,
                    filing_year=year,
                )
            )
    return records
