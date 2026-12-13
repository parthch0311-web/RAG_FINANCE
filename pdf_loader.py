"""
load_pdfs.py  --  Day 1: raw PDFs  ->  clean, page-wise JSON  (+ metadata.csv)

Expected layout:
    rag-finance/
      src/load_pdfs.py                      <- this file
      data/raw/<COMPANY>/<transcripts|annual_reports|presentations>/*.pdf
      data/processed/                       <- output goes here

Run (from anywhere):
    python src/load_pdfs.py

DSA used (see comments tagged [DSA]):
    1. Sorting                -> deterministic file order
    2. Hash function (SHA-256)-> content fingerprint
    3. Hash set / hash map    -> O(1) duplicate detection, O(1) doc_id lookup
    4. Frequency counting     -> find repeating headers/footers (Counter)
    5. Edge-zone window       -> only look at first/last few lines of a page
    6. Regex (pattern match)  -> company / quarter / FY from file name
"""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pymupdf  # pip install pymupdf

# ------------------------------ settings ------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"

HEAD_LINES = 4    # header zone  = first 4 lines of a page
TAIL_LINES = 3    # footer zone  = last 3 lines of a page
MIN_SHARE = 0.4   # boilerplate  = line sits in the edge zone of >= 40% of pages
MIN_PAGES = 3     # ...and on at least 3 pages (protects very short PDFs)
MAX_BOILERPLATE_LEN = 100   

PERIOD_OVERRIDES = {
    "Presentation_for_RIL_Analyst_Meeting_Q1.pdf": "Q1FY26",
    "Presentation_for_RIL_Analyst_Meeting-Q2.pdf": "Q2FY26",
    "Presentation_for_RIL_Analyst_Meeting_Q4.pdf": "Q4FY26",
}# real headers/footers are short; long lines are body text

FOLDER_TO_DOC_TYPE = {
    "transcripts": "transcript",
    "annual_reports": "annual_report",
    "presentations": "presentation",
}

# ------------------------------ regex ------------------------------
# "Q1FY2026", "Q2_FY2026", "Q1 FY '26"
P_QFY = re.compile(r"Q([1-4])[\s_\-]*FY[\s_\-]*['’]?\s*(\d{4}|\d{2})", re.I)
# "Q1 2025-26", "Q1 2026-27"
P_QYR = re.compile(r"Q([1-4])[\s_\-]*(\d{4})\s*-\s*(\d{2})", re.I)
# "2025-26", "2025-2026"  (annual reports)
P_YEAR = re.compile(r"(\d{4})\s*-\s*(\d{2,4})")
# "Q1" alone (year unknown)
P_Q = re.compile(r"Q([1-4])", re.I)


# ------------------------------ step 1: find files ------------------------------
def discover_pdfs(raw_dir: Path) -> List[Path]:
    """[DSA] Sorting: O(N log N). Same order every run -> reproducible results."""
    return sorted(raw_dir.rglob("*.pdf"))


# ------------------------------ step 2: fingerprint ------------------------------
def file_sha256(path: Path, block_size: int = 1 << 20) -> str:
    """
    [DSA] Hashing. Same content -> same hash, even if the file NAME is different.
    Read in 1 MB blocks so a 300-page annual report never sits fully in memory.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(block_size):
            h.update(block)
    return h.hexdigest()


# ------------------------------ step 3: metadata ------------------------------
def parse_location(path: Path) -> Tuple[str, str]:
    """data/raw/TCS/transcripts/x.pdf -> ('TCS', 'transcript')"""
    parts = path.relative_to(RAW_DIR).parts          # ('TCS', 'transcripts', 'x.pdf')
    company = parts[0]
    folder = parts[1] if len(parts) > 2 else ""
    return company, FOLDER_TO_DOC_TYPE.get(folder, "unknown")


def period_from_filename(name: str) -> Optional[str]:
    """[DSA] Regex = pattern matching. Order matters: most specific pattern first."""
    m = P_QFY.search(name)
    if m:
        return f"Q{m.group(1)}FY{m.group(2)[-2:]}"
    m = P_QYR.search(name)
    if m:
        return f"Q{m.group(1)}FY{m.group(3)}"
    m = P_YEAR.search(name)
    if m:
        return f"FY{m.group(2)[-2:]}"
    m = P_Q.search(name)
    if m:
        return f"Q{m.group(1)}FYUNK"      # quarter known, year unknown
    return None


def period_from_first_pages(pages: List[str]) -> Optional[str]:
    """Transcripts say 'Q1 FY '26 Earnings Conference Call' near the top. Trust the document."""
    for text in pages[:2]:
        m = P_QFY.search(text)
        if m:
            return f"Q{m.group(1)}FY{m.group(2)[-2:]}"
    return None


# ------------------------------ step 4: read + clean ------------------------------
def extract_pages(path: Path) -> List[str]:
    """Page-wise text (a list, so page numbers survive for citations)."""
    with pymupdf.open(path) as doc:
        return [page.get_text() for page in doc]


def normalize_line(line: str) -> str:
    """'Page 3 of 28' and 'Page 17 of 28' both become 'page # of #' -> same key."""
    line = re.sub(r"\s+", " ", line.strip().lower())
    return re.sub(r"\d+", "#", line)


def find_boilerplate(lines_per_page: List[List[str]]) -> Set[str]:
    """
    [DSA] Frequency counting with a hash map (Counter) + edge-zone window.
    For every page we count each edge line ONCE (set), so a line repeated inside
    one page cannot fake popularity. Lines seen on many pages = header/footer.
    Time: O(total lines).  Space: O(unique edge lines).
    """
    counter: Counter = Counter()
    for lines in lines_per_page:
        edge = lines[:HEAD_LINES] + lines[-TAIL_LINES:]
        counter.update(
            {normalize_line(l) for l in edge if l.strip() and len(l) <= MAX_BOILERPLATE_LEN}
        )

    threshold = max(MIN_PAGES, int(len(lines_per_page) * MIN_SHARE))
    return {key for key, count in counter.items() if count >= threshold}


def clean_pages(raw_pages: List[str]) -> Tuple[List[str], Counter]:
    lines_per_page = [text.splitlines() for text in raw_pages]
    boilerplate = find_boilerplate(lines_per_page)      # O(1) membership checks below

    cleaned: List[str] = []
    removed: Counter = Counter()
    for lines in lines_per_page:
        n = len(lines)
        kept: List[str] = []
        for i, line in enumerate(lines):
            in_edge_zone = i < HEAD_LINES or i >= n - TAIL_LINES
            key = normalize_line(line)
            # only strip from the edge zone: a body line like "Moderator:" stays safe
            if in_edge_zone and key in boilerplate:
                removed[key] += 1
                continue
            kept.append(line.rstrip())
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        cleaned.append(text)
    return cleaned, removed


# ------------------------------ step 5: build one record ------------------------------
def build_record(path: Path, digest: str) -> dict:
    company, doc_type = parse_location(path)
    pages_clean, removed = clean_pages(extract_pages(path))

    p_name = period_from_filename(path.name)
    p_text = period_from_first_pages(pages_clean) if doc_type == "transcript" else None
    #period = p_text or p_name or "UNKNOWN"
    period = PERIOD_OVERRIDES.get(path.name) or p_text or p_name or "UNKNOWN"

    warnings: List[str] = []
    if p_text and p_name and "UNK" not in p_name and p_text != p_name:
        warnings.append(f"file name says {p_name} but document text says {p_text}")
    if period == "UNKNOWN" or "UNK" in period:
        warnings.append("financial year could not be detected")

    empty_pages = sum(1 for t in pages_clean if len(t) < 20)
    if pages_clean and empty_pages / len(pages_clean) > 0.3:
        warnings.append(f"{empty_pages}/{len(pages_clean)} pages have almost no text (scanned/image?)")

    return {
        "doc_id": f"{company}_{doc_type}_{period}",
        "company": company,
        "doc_type": doc_type,
        "period": period,
        "period_from_filename": p_name,
        "period_from_text": p_text,
        "source_file": path.relative_to(BASE_DIR).as_posix(),
        "sha256": digest,
        "num_pages": len(pages_clean),
        "empty_pages": empty_pages,
        "boilerplate_removed": removed.most_common(5),   # so you can eyeball what was cut
        "warnings": warnings,
        "pages": [{"page": i, "text": t} for i, t in enumerate(pages_clean, start=1)],
    }


# ------------------------------ step 6: run everything ------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = discover_pdfs(RAW_DIR)
    print(f"Found {len(pdfs)} PDF files under {RAW_DIR}\n")

    seen_hash: Dict[str, str] = {}      # [DSA] hash map : content hash -> file name
    used_ids: Set[str] = set()          # [DSA] hash set : doc_ids already taken
    meta_rows: List[dict] = []
    problems: List[str] = []

    for path in pdfs:
        try:
            digest = file_sha256(path)
            if digest in seen_hash:                                  # O(1) lookup
                msg = f"[DUP ] {path.name}  ==  {seen_hash[digest]}  (skipped)"
                print(msg)
                problems.append(msg)
                continue
            seen_hash[digest] = path.name

            record = build_record(path, digest)

            if record["doc_id"] in used_ids:                         # O(1) lookup
                record["doc_id"] += f"_{digest[:6]}"                 # avoid overwriting
            used_ids.add(record["doc_id"])

            out_file = OUT_DIR / f"{record['doc_id']}.json"
            out_file.write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            print(f"[OK  ] {record['doc_id']:<42} pages={record['num_pages']:<4} "
                  f"empty={record['empty_pages']}")
            for w in record["warnings"]:
                msg = f"[WARN] {path.name}: {w}"
                print("       " + msg)
                problems.append(msg)

            meta_rows.append({k: record[k] for k in (
                "doc_id", "company", "doc_type", "period",
                "num_pages", "empty_pages", "source_file")})

        except Exception as e:                                       # one bad PDF must not stop the batch
            msg = f"[FAIL] {path.name}: {e}"
            print(msg)
            problems.append(msg)

    if meta_rows:
        with open(OUT_DIR / "metadata.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meta_rows)

    print(f"\nDone. {len(meta_rows)} documents saved to {OUT_DIR}")
    if problems:
        print(f"\n{len(problems)} thing(s) need your attention:")
        for p in problems:
            print("  " + p)


if __name__ == "__main__":
    main()