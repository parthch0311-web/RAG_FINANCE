
"""
retrieval.py: Retrieve the most relevant chunks for a given query.

Flow: Filter (company/quarter) -> BM25 + vector search -> RRF fusion -> reranker -> top 5

Run:
    python retrieval.py "What did TCS say about deal wins in Q1 FY26?"
    python retrieval.py "..." --mode vector --no-rerank --no-filter   # baseline
"""
import argparse
import re
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CANDIDATES = 30      # Number of candidates to retrieve from each search method
TOP_K = 5            # Number of final results to return
RRF_K = 60           # Standard constant used for Reciprocal Rank Fusion
MIN_SCORE = 0.02     # Reranker scores below this threshold are treated as "no answer found" (tune using evaluation results)

COMPANY_WORDS = {
    "TCS": ["tcs", "tata consultancy"],
    "RELIANCE": ["reliance", "ril"],
}


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize(text):
    """Normalize values such as 'Q1 FY26' and 'q1_fy26' to 'Q1FY26'."""
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def find_chroma_dir():
    root = Path(__file__).resolve().parent
    for base in (root, root.parent):
        found = sorted(base.rglob("chroma.sqlite3"))
        if len(found) == 1:
            return found[0].parent
        if found:
            raise SystemExit(f"Multiple Chroma databases found. Specify one using --db: {found}")
    raise SystemExit("Chroma database not found. Run embed_index.py first or specify --db.")


def detect_filters(query):
    """Extract company names and financial quarters from the query."""
    q = query.lower()
    companies = [
        name for name, words in COMPANY_WORDS.items()
        if any(re.search(rf"\b{w}\b", q) for w in words)
    ]
    quarters = [
        f"Q{n}FY{year[-2:]}"
        for n, year in re.findall(r"\bq([1-4])\s*[-_]?\s*fy\s*'?(\d{4}|\d{2})\b", q)
    ]
    return companies, quarters


class Retriever:
    def __init__(self, db_path=None, collection=None, use_rerank=True):
        client = chromadb.PersistentClient(path=str(db_path or find_chroma_dir()))
        if not collection:
            names = [getattr(c, "name", c) for c in client.list_collections()]
            if len(names) != 1:
                raise SystemExit(f"Specify a collection name using --collection. Found: {names}")
            collection = names[0]

        data = client.get_collection(collection).get(
            include=["documents", "metadatas", "embeddings"]
        )
        self.ids = data["ids"]
        if not self.ids:
            raise SystemExit("The collection is empty. Run embed_index.py first.")
        self.texts = data["documents"]
        self.metas = [m or {} for m in data["metadatas"]]

        vectors = np.array(data["embeddings"], dtype=np.float32)
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        # Create a searchable label for each chunk using its ID and metadata for filtering.
        self.labels = [
            normalize(i + " " + " ".join(str(v) for v in m.values()))
            for i, m in zip(self.ids, self.metas)
        ]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL, max_length=512) if use_rerank else None

    def allowed_indexes(self, companies, quarters):
        everyone = list(range(len(self.ids)))
        picked = everyone
        for wanted in (companies, quarters):
            if not wanted:
                continue
            narrowed = [i for i in picked if any(w in self.labels[i] for w in wanted)]
            if narrowed:
                picked = narrowed
            else:
                print(f"[note] No chunks found for {wanted}; skipping this filter.")
        return picked

    def vector_search(self, query, allowed):
        q = self.embedder.encode(QUERY_PREFIX + query, normalize_embeddings=True)
        scores = self.vectors[allowed] @ q
        order = np.argsort(-scores)[:CANDIDATES]
        return [allowed[i] for i in order]

    def keyword_search(self, query, allowed):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(allowed, key=lambda i: scores[i], reverse=True)
        return [i for i in ranked[:CANDIDATES] if scores[i] != 0]

    @staticmethod
    def fuse(*rankings):
        """Reciprocal Rank Fusion: Prioritize chunks that rank highly across both result lists."""
        total = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, start=1):
                total[i] = total.get(i, 0) + 1 / (RRF_K + rank)
        return sorted(total.items(), key=lambda x: x[1], reverse=True)

    def search(self, query, top_k=TOP_K, mode="hybrid", use_filter=True):
        companies, quarters = detect_filters(query) if use_filter else ([], [])
        allowed = self.allowed_indexes(companies, quarters)

        rankings = [self.vector_search(query, allowed)]
        if mode == "hybrid":
            rankings.append(self.keyword_search(query, allowed))
        results = self.fuse(*rankings)[:CANDIDATES]

        if self.reranker:
            pairs = [(query, self.texts[i]) for i, _ in results]
            scores = self.reranker.predict(pairs)
            results = sorted(
                ((i, float(s)) for (i, _), s in zip(results, scores) if s >= MIN_SCORE),
                key=lambda x: x[1], reverse=True,
            )

        return [
            {"id": self.ids[i], "score": s, "text": self.texts[i], "metadata": self.metas[i]}
            for i, s in results[:top_k]
        ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--db", help="Path to the Chroma database directory")
    p.add_argument("--collection")
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--mode", choices=["hybrid", "vector"], default="hybrid")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--no-filter", action="store_true")
    args = p.parse_args()

    retriever = Retriever(args.db, args.collection, use_rerank=not args.no_rerank)
    hits = retriever.search(args.query, args.top_k, args.mode, not args.no_filter)

    if not hits:
        print("No relevant answer found.")
    for n, hit in enumerate(hits, 1):
        print(f"\n--- {n}. score={hit['score']:.3f} | {hit['id']}")
        print(hit["metadata"])
        print(hit["text"][:500])


if __name__ == "__main__":
    main()
