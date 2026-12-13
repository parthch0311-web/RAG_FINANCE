import argparse
import hashlib
import heapq
import json
import pickle
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

import chromadb
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_FILE = BASE_DIR / "data" / "chunks" / "chunks.jsonl"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
BM25_FILE = BASE_DIR / "data" / "bm25_index.pkl"

COLLECTION_NAME = "filings"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ENCODE_BATCH = 32
UPSERT_BATCH = 128
PAGE_SIZE = 1000
MAX_TOKENS = 512
FILTER_FIELDS = ("company", "period", "doc_type")
TOKEN_RE = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*%?")


def read_chunks(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fingerprint(chunk: dict) -> str:
    return hashlib.sha1(chunk["embed_text"].encode("utf-8")).hexdigest()[:16]


def batched(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def to_metadata(chunk: dict, fp: str) -> dict:
    return {
        "company": chunk["company"],
        "period": chunk["period"],
        "doc_type": chunk["doc_type"],
        "section": chunk["section"],
        "speakers": ", ".join(chunk["speakers"]),
        "asked_by": chunk.get("asked_by", ""),
        "topic": chunk.get("topic", ""),
        "page_start": chunk["page_start"],
        "page_end": chunk["page_end"],
        "n_words": chunk["n_words"],
        "table_like": chunk["table_like"],
        "fp": fp,
    }


def open_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


@lru_cache(maxsize=1)
def load_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = MAX_TOKENS
    return model


def encode(model, texts: Sequence[str]) -> List[List[float]]:
    vectors = model.encode(
        list(texts),
        batch_size=ENCODE_BATCH,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def count_over_limit(model, texts: Sequence[str]) -> int:
    ids = model.tokenizer(list(texts), add_special_tokens=True, truncation=False)["input_ids"]
    return sum(len(x) > MAX_TOKENS for x in ids)


def stored_fingerprints(collection) -> Dict[str, str]:
    stored: Dict[str, str] = {}
    offset = 0
    while True:
        page = collection.get(include=["metadatas"], limit=PAGE_SIZE, offset=offset)
        if not page["ids"]:
            return stored
        for chunk_id, meta in zip(page["ids"], page["metadatas"]):
            stored[chunk_id] = meta.get("fp", "")
        offset += PAGE_SIZE


def plan_sync(chunks: List[dict], stored: Dict[str, str]):
    incoming = {c["chunk_id"]: fingerprint(c) for c in chunks}
    pending = [c for c in chunks if stored.get(c["chunk_id"]) != incoming[c["chunk_id"]]]
    stale = sorted(stored.keys() - incoming.keys())
    return pending, stale, incoming


def sync_chroma(collection, chunks: List[dict]) -> dict:
    pending, stale, incoming = plan_sync(chunks, stored_fingerprints(collection))
    over_limit = 0
    if pending:
        model = load_model()
        done = 0
        for batch in batched(pending, UPSERT_BATCH):
            texts = [c["embed_text"] for c in batch]
            over_limit += count_over_limit(model, texts)
            collection.upsert(
                ids=[c["chunk_id"] for c in batch],
                embeddings=encode(model, texts),
                documents=[c["text"] for c in batch],
                metadatas=[to_metadata(c, incoming[c["chunk_id"]]) for c in batch],
            )
            done += len(batch)
            print(f"embedded {done}/{len(pending)}")
    for batch in batched(stale, UPSERT_BATCH):
        collection.delete(ids=list(batch))
    return {
        "embedded": len(pending),
        "skipped": len(chunks) - len(pending),
        "deleted": len(stale),
        "over_limit": over_limit,
    }


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def build_bm25(chunks: List[dict]) -> int:
    payload = {
        "ids": [c["chunk_id"] for c in chunks],
        "meta": [{k: c[k] for k in FILTER_FIELDS} for c in chunks],
        "tokens": [tokenize(c["embed_text"]) for c in chunks],
    }
    with open(BM25_FILE, "wb") as f:
        pickle.dump(payload, f)
    return len(chunks)


def matches(meta: dict, filters: dict) -> bool:
    return all(meta.get(k) == v for k, v in filters.items())


def bm25_search(query: str, k: int, filters: dict):
    with open(BM25_FILE, "rb") as f:
        payload = pickle.load(f)
    scores = BM25Okapi(payload["tokens"]).get_scores(tokenize(query))
    candidates = [i for i, meta in enumerate(payload["meta"]) if matches(meta, filters)]
    top = heapq.nlargest(k, candidates, key=scores.__getitem__)
    return [(payload["ids"][i], float(scores[i])) for i in top]


def build_where(filters: dict):
    conditions = [{k: v} for k, v in filters.items()]
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def vector_search(collection, query: str, k: int, filters: dict):
    vector = encode(load_model(), [QUERY_PREFIX + query])
    result = collection.query(
        query_embeddings=vector,
        n_results=k,
        where=build_where(filters),
        include=["metadatas", "documents", "distances"],
    )
    return [
        (cid, 1.0 - dist, meta, doc)
        for cid, dist, meta, doc in zip(
            result["ids"][0], result["distances"][0], result["metadatas"][0], result["documents"][0]
        )
    ]


def hydrate(collection, ranked: List[tuple]):
    if not ranked:
        return []
    got = collection.get(ids=[cid for cid, _ in ranked], include=["metadatas", "documents"])
    by_id = {cid: (meta, doc) for cid, meta, doc in zip(got["ids"], got["metadatas"], got["documents"])}
    return [(cid, score, *by_id[cid]) for cid, score in ranked]


def show(title: str, rows: List[tuple]) -> None:
    print(f"\n=== {title} ===")
    for rank, (cid, score, meta, doc) in enumerate(rows, start=1):
        who = meta.get("speakers") or meta.get("topic") or ""
        print(
            f"{rank}. [{score:.3f}] {meta['company']} {meta['period']} "
            f"{meta['doc_type']}/{meta['section']} p{meta['page_start']}-{meta['page_end']} {who}"
        )
        print("   " + " ".join(doc.split())[:200])


def build_index(collection) -> None:
    if not CHUNKS_FILE.exists():
        sys.exit(f"missing {CHUNKS_FILE} - run chunker.py first")
    chunks = read_chunks(CHUNKS_FILE)
    stats = sync_chroma(collection, chunks)
    bm25_docs = build_bm25(chunks)
    print(
        f"\nchunks in file : {len(chunks)}"
        f"\nembedded now   : {stats['embedded']}"
        f"\nskipped (same) : {stats['skipped']}"
        f"\ndeleted (gone) : {stats['deleted']}"
        f"\nover {MAX_TOKENS} tokens : {stats['over_limit']}"
        f"\nchroma count   : {collection.count()}"
        f"\nbm25 docs      : {bm25_docs}"
    )


def run_search(collection, args) -> None:
    if collection.count() == 0 or not BM25_FILE.exists():
        sys.exit("index is empty - first run: python .\\embed_index.py")
    filters = {k: getattr(args, k) for k in FILTER_FIELDS if getattr(args, k)}
    show("VECTOR (meaning)", vector_search(collection, args.query, args.k, filters))
    show("BM25 (keywords)", hydrate(collection, bm25_search(args.query, args.k, filters)))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--company")
    parser.add_argument("--period")
    parser.add_argument("--doc-type", dest="doc_type")
    args = parser.parse_args()

    collection = open_collection()
    if args.query:
        run_search(collection, args)
    else:
        build_index(collection)


if __name__ == "__main__":
    main()
