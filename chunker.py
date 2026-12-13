"""
chunker.py  --  Day 2: clean page-wise JSON  ->  chunks.jsonl

Reads  : data/processed/*.json      (made by pdf_loader.py)
Writes : data/chunks/chunks.jsonl   (one chunk per line, with metadata)

Strategy per document type
    transcript    -> speaker turns; Q&A grouped as one exchange (question + answers)
    presentation  -> one slide (page) = one unit
    annual_report -> whole document as one text stream, split by sentence windows

Every unit is then cut with a sliding window of sentences (MAX_WORDS, OVERLAP_WORDS).

DSA used (see tags [DSA]):
    1. Hash map (Counter)        -> which "Label:" lines are real speakers
    2. State machine             -> prepared_remarks -> qa -> closing_remarks
    3. Prefix offsets + bisect   -> character offset -> page number / speaker (binary search)
    4. Sliding window + overlap  -> cut long text into chunks (two pointers)
    5. Greedy packing            -> fill each window up to MAX_WORDS
    6. Hash set                  -> drop duplicate chunks inside one document

Run:  python chunker.py     (save it next to pdf_loader.py, inside rag-finance/)
"""
import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

# ------------------------------ settings ------------------------------
BASE_DIR = Path(__file__).resolve().parent          # use .parent.parent if this file lives in src/
IN_DIR = BASE_DIR / "data" / "processed"
OUT_DIR = BASE_DIR / "data" / "chunks"

MAX_WORDS = 250        # ~330-400 tokens; safe for bge-base (512 token limit)
OVERLAP_WORDS = 40     # tail of chunk N is repeated at the head of chunk N+1
MIN_WORDS = 15         # smaller chunks ("Hello, everyone.") are noise
MIN_SPEAKER_TURNS = 2  # a "Label:" must appear >= 2 times to count as a speaker
EXTRA_SPEAKERS: Set[str] = set()   # add one-turn speakers here after reading the report
MODERATORS = {"moderator", "operator"}

# ------------------------------ regex ------------------------------
SPEAKER_RE = re.compile(r"^([A-Z][A-Za-z.'’\-]*(?: [A-Za-z.'’\-]+){0,3}):\s*(.*)$")
NOTE_RE = re.compile(r"^note:\s*this transcript", re.I)
QA_NEW_RE = re.compile(r"question from the line of|next question|first question", re.I)
CLOSING_RE = re.compile(r"last question|closing comments|closing remarks", re.I)
ASKED_BY_RE = re.compile(r"line of (?P<name>.+?) from (?P<firm>.+?)\.\s*Please", re.I)
SENT_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“‘'₹$(])")
ABBREVIATIONS = ["Mr.", "Ms.", "Mrs.", "Dr.", "vs.", "Inc.", "Ltd.", "Rs."]
DOT = "\u2024"   # same length as ".", so character offsets never shift


@dataclass
class Turn:
    speaker: str
    lines: List[Tuple[int, str]] = field(default_factory=list)          # (page, text)


@dataclass
class Unit:
    section: str
    lines: List[Tuple[int, str, str]]                                   # (page, text, speaker)
    asked_by: str = ""


# =====================================================================
# Part A: text -> sentences -> sliding windows
# =====================================================================
def build_text(lines: List[Tuple[int, str, str]]):
    """
    [DSA] Prefix offsets. Glue all lines into one string and remember where each line
    starts. Later, bisect (binary search) tells us which line/page any offset belongs to.
    """
    parts: List[str] = []
    starts: List[int] = []
    pages: List[int] = []
    speakers: List[str] = []
    length = 0
    for page, text, speaker in lines:
        # a line ending with "-" followed by a lowercase line is one word ("year-" + "on-year")
        if parts and not (parts[-1].endswith("-") and text[:1].islower()):
            parts.append(" ")
            length += 1
        starts.append(length)
        pages.append(page)
        speakers.append(speaker)
        parts.append(text)
        length += len(text)
    return "".join(parts), starts, pages, speakers


def split_sentences(text: str) -> List[Tuple[int, str]]:
    """Returns [(start_offset, sentence)]. 'Mr. K Krithivasan' must not be cut after 'Mr.'"""
    protected = text
    for abbr in ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", DOT))
    out: List[Tuple[int, str]] = []
    start = 0
    for m in SENT_END_RE.finditer(protected):
        piece = text[start:m.start()]
        if piece.strip():
            out.append((start, piece.strip()))
        start = m.end()
    tail = text[start:]
    if tail.strip():
        out.append((start, tail.strip()))
    return out


def window_chunks(sentences: List[Tuple[int, str]], max_words: int, overlap: int):
    """
    [DSA] Sliding window (two pointers) + greedy packing.
      right pointer 'end' : keep adding sentences while total words <= max_words (greedy)
      left pointer 'start': next window begins a few sentences back (the overlap)
    Each element is (offset, text, n_words). Time O(S): every sentence is visited a
    bounded number of times because the overlap is small.
    """
    flat: List[Tuple[int, str, int]] = []
    for off, sent in sentences:
        words = list(re.finditer(r"\S+", sent))
        if len(words) <= max_words:
            flat.append((off, sent, len(words)))
        else:   # one giant "sentence" (table row soup, no punctuation): hard-split by words
            for k in range(0, len(words), max_words):
                group = words[k:k + max_words]
                flat.append((off + group[0].start(),
                             sent[group[0].start():group[-1].end()], len(group)))

    windows = []
    start, n = 0, len(flat)
    while start < n:
        end, total = start, 0
        while end < n and (end == start or total + flat[end][2] <= max_words):
            total += flat[end][2]
            end += 1
        windows.append(flat[start:end])
        if end >= n:
            break
        back, kept = end, 0                       # walk back to build the overlap
        while back - 1 > start and kept + flat[back - 1][2] <= overlap:
            back -= 1
            kept += flat[back][2]
        start = back                              # always > old start -> loop always ends
    return windows


def chunk_lines(lines: List[Tuple[int, str, str]]) -> List[dict]:
    text, starts, pages, speakers = build_text(lines)
    chunks = []
    for window in window_chunks(split_sentences(text), MAX_WORDS, OVERLAP_WORDS):
        first_off = window[0][0]
        last_off = window[-1][0] + len(window[-1][1]) - 1
        i = bisect_right(starts, first_off) - 1                # [DSA] binary search, O(log L)
        j = max(i, bisect_right(starts, last_off) - 1)
        body = " ".join(s for _, s, _ in window)
        chunks.append({
            "text": body,
            "n_words": len(body.split()),
            "page_start": pages[i],
            "page_end": pages[j],
            "speakers": list(dict.fromkeys(s for s in speakers[i:j + 1] if s)),
        })
    return chunks


# =====================================================================
# Part B: transcripts  (speakers, state machine, Q&A exchanges)
# =====================================================================
def parse_turns(pages: List[dict], info: dict) -> List[Turn]:
    stream: List[Tuple[int, str]] = []
    for p in pages:
        for line in p["text"].splitlines():
            if line.strip():
                stream.append((p["page"], line.strip()))

    # [DSA] Hash map: count every "Label:" -> real speakers repeat, headings like "BFSI:" do not
    counts: Counter = Counter()
    for _, line in stream:
        m = SPEAKER_RE.match(line)
        if m:
            counts[m.group(1).strip()] += 1
    valid = {lab for lab, c in counts.items()
             if c >= MIN_SPEAKER_TURNS or lab.lower() in MODERATORS or lab in EXTRA_SPEAKERS}
    info["rejected"] = sorted(((l, c) for l, c in counts.items() if l not in valid),
                              key=lambda x: -x[1])[:10]

    turns: List[Turn] = []
    cur = None
    for page, line in stream:
        if NOTE_RE.match(line):                      # "Note: This transcript has been edited..."
            break
        m = SPEAKER_RE.match(line)
        if m and m.group(1).strip() in valid:
            cur = Turn(speaker=m.group(1).strip())
            turns.append(cur)
            rest = m.group(2).strip()
            if rest:
                cur.lines.append((page, rest))
        elif cur is not None:                        # lines before 1st speaker = cover letter, ignored
            cur.lines.append((page, line))
    return [t for t in turns if t.lines]


def transcript_units(pages: List[dict], info: dict) -> List[Unit]:
    """
    [DSA] State machine:  prepared_remarks --(moderator: "first question...")--> qa
                          qa --(moderator: "last question / closing comments")--> closing_remarks
    Inside qa, every moderator intro ("next question from the line of X") starts a new exchange.
    """
    turns = parse_turns(pages, info)
    info["speakers"] = Counter(t.speaker for t in turns)

    units: List[Unit] = []
    state = "prepared_remarks"
    exchange = None

    def flush():
        nonlocal exchange
        if exchange and exchange.lines:
            units.append(exchange)
        exchange = None

    for t in turns:
        text = " ".join(x for _, x in t.lines)
        if t.speaker.lower() in MODERATORS:           # moderator talk is steering, never a chunk
            if state == "qa" and CLOSING_RE.search(text):
                flush()
                state = "closing_remarks"
            elif QA_NEW_RE.search(text) and state != "closing_remarks":
                flush()
                state = "qa"
                m = ASKED_BY_RE.search(text)
                exchange = Unit("qa", [], f"{m.group('name')} ({m.group('firm')})" if m else "")
            continue

        labelled = [(t.lines[0][0], f"{t.speaker}:", t.speaker)] + \
                   [(p, x, t.speaker) for p, x in t.lines]
        if state == "qa":
            if exchange is None:
                exchange = Unit("qa", [])
            exchange.lines.extend(labelled)           # question + answers stay together
        else:
            units.append(Unit(state, [(p, x, t.speaker) for p, x in t.lines]))
    flush()
    return units


# =====================================================================
# Part C: other document types
# =====================================================================
def page_lines(page: dict) -> List[Tuple[int, str, str]]:
    return [(page["page"], ln.strip(), "") for ln in page["text"].splitlines() if ln.strip()]


def flat_units(pages: List[dict], section: str) -> List[Unit]:
    lines: List[Tuple[int, str, str]] = []
    for p in pages:
        lines.extend(page_lines(p))
    return [Unit(section, lines)] if lines else []


def slide_units(pages: List[dict]) -> List[Unit]:
    units = []
    for p in pages:
        lines = page_lines(p)
        if sum(len(t.split()) for _, t, _ in lines) >= MIN_WORDS:
            units.append(Unit("slide", lines))
    return units


# =====================================================================
# Part D: one document -> chunks
# =====================================================================
def make_embed_text(rec: dict, unit: Unit, speakers: List[str], text: str) -> str:
    head = [rec["company"], rec["period"], rec["doc_type"].replace("_", " "),
            unit.section.replace("_", " ")]
    if speakers and unit.section != "qa":
        head.append("speaker: " + ", ".join(speakers))
    if unit.asked_by:
        head.append("analyst: " + unit.asked_by)
    return " | ".join(head) + "\n" + text


def chunk_document(rec: dict) -> Tuple[List[dict], dict]:
    info = {"speakers": Counter(), "rejected": [], "dups": 0, "note": ""}
    dtype = rec["doc_type"]
    if dtype == "transcript":
        units = transcript_units(rec["pages"], info)
        if not units:
            info["note"] = "no speakers found -> treated as plain text"
            units = flat_units(rec["pages"], "document")
    elif dtype == "presentation":
        units = slide_units(rec["pages"])
    else:
        units = flat_units(rec["pages"], "report")

    seen: Set[str] = set()                            # [DSA] hash set of chunk fingerprints
    chunks: List[dict] = []
    for unit in units:
        for c in chunk_lines(unit.lines):
            if c["n_words"] < MIN_WORDS:
                continue
            key = hashlib.md5(re.sub(r"\W+", " ", c["text"].lower()).strip().encode()).hexdigest()
            if key in seen:                           # O(1) check
                info["dups"] += 1
                continue
            seen.add(key)
            alpha = sum(ch.isalpha() for ch in c["text"])
            non_space = sum(not ch.isspace() for ch in c["text"])
            chunks.append({
                "chunk_id": f"{rec['doc_id']}::{len(chunks) + 1:04d}",
                "doc_id": rec["doc_id"],
                "company": rec["company"],
                "doc_type": rec["doc_type"],
                "period": rec["period"],
                "section": unit.section,
                "speakers": c["speakers"],
                "asked_by": unit.asked_by,
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "n_words": c["n_words"],
                "table_like": alpha / max(1, non_space) < 0.5,   # mostly digits -> table soup
                "text": c["text"],
                "embed_text": make_embed_text(rec, unit, c["speakers"], c["text"]),
            })
    return chunks, info


# =====================================================================
# Part E: run
# =====================================================================
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(IN_DIR.glob("*.json"))
    print(f"Found {len(files)} processed documents in {IN_DIR}\n")

    all_chunks: List[dict] = []
    sample = None
    for f in files:
        rec = json.loads(f.read_text(encoding="utf-8"))
        chunks, info = chunk_document(rec)
        all_chunks.extend(chunks)

        words = [c["n_words"] for c in chunks] or [0]
        table = sum(c["table_like"] for c in chunks)
        print(f"[OK] {rec['doc_id']:<36} chunks={len(chunks):<5} avg_words={sum(words)//len(words):<4} "
              f"max={max(words):<4} table_like={table:<4} dups_removed={info['dups']}")
        if info["note"]:
            print(f"     [WARN] {info['note']}")
        if rec["doc_type"] == "transcript":
            top = ", ".join(f"{s}({n})" for s, n in info["speakers"].most_common(8))
            print(f"     speakers : {top}")
            if info["rejected"]:
                rej = ", ".join(f"{l}({c})" for l, c in info["rejected"][:6])
                print(f"     rejected : {rej}   <- headings? if one is a real speaker, add to EXTRA_SPEAKERS")
            if sample is None:
                sample = next((c for c in chunks if c["section"] == "qa"), None)

    with open(OUT_DIR / "chunks.jsonl", "w", encoding="utf-8") as out:
        for c in all_chunks:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"\nDone. {len(all_chunks)} chunks saved to {OUT_DIR / 'chunks.jsonl'}")
    if sample:
        print("\n--- sample Q&A chunk (eyeball this) ---")
        print(sample["embed_text"][:600])


if __name__ == "__main__":
    main()