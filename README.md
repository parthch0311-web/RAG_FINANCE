# RAG Finance: Q&A over TCS and Reliance Filings

Ask a question in plain English and get an answer drawn from company earnings call transcripts and investor documents, with a source for every claim.

## The problem

Finding one number or one management comment means reading through many long PDFs. This project retrieves the relevant passages and writes a short, cited answer, so the reader can verify it quickly.

The current pilot covers **TCS** and **Reliance**.

## How it works

```mermaid
flowchart TD
    A[PDFs] --> B[Clean JSON] --> C[Chunks] --> D[(ChromaDB index)]
    Q[Question] --> F[Company and quarter filter]
    D --> F
    F --> H[BM25 + vector search] --> R[Rank fusion] --> K[Reranker] --> G[Gemini] --> ANS[Cited answer]
```

- **Speaker-aware chunking** for transcripts
- **Hybrid search:** BM25 for exact words, embeddings for meaning, combined with Reciprocal Rank Fusion
- **Reranking** to pick the best passages
- **Grounded answers:** Gemini is instructed to use only the retrieved sources and to say when the answer is not there

## Tech stack

| Part | Tool |
|---|---|
| PDF parsing | PyMuPDF |
| Embeddings | `BAAI/bge-base-en-v1.5` |
| Vector database | ChromaDB (local) |
| Keyword search | `rank_bm25` |
| Reranker | `BAAI/bge-reranker-base` |
| Answer generation | Gemini (`gemini-3.5-flash-lite`) |
| UI | Streamlit |

## Project files

| File | Purpose |
|---|---|
| `setup_folders.py` | Creates the data folders |
| `pdf_loader.py` | Converts PDFs to clean JSON |
| `chunker.py` | Splits the JSON into chunks |
| `embed_index.py` | Builds the search index |
| `retrieval.py` | Finds the most relevant chunks |
| `answer.py` | Writes a cited answer |
| `app.py` | Streamlit web app |

## Setup

```powershell
git clone https://github.com/parthch0311-web/RAG_FINANCE.git
cd RAG_FINANCE
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python setup_folders.py
```

The source documents are not included in this repository. Download them from the BSE, NSE or company investor relations websites and place them here:

```text
data/raw/<COMPANY>/transcripts/
data/raw/<COMPANY>/annual_reports/
data/raw/<COMPANY>/presentations/
```

Name each file as `{SYMBOL}_{doc_type}_{quarter}.pdf`.

## Run

Build the index:

```powershell
python pdf_loader.py
python chunker.py
python embed_index.py
```

Set your Gemini API key, then ask from the terminal or open the app:

```powershell
$env:GEMINI_API_KEY="your_key"
python answer.py "What did TCS management say about margins in Q1 FY26?"
streamlit run app.py
```

The first run downloads the embedding and reranker models.

## Example questions

- What did TCS say about operating margin in Q1 FY26?
- How did Jio and Reliance Retail perform in Q1 FY26?

## Limitations and next steps

- Only two companies are covered.
- Questions should be asked in English.
- Citations should be checked against the source text.
- Answer quality has not been measured yet. A RAGAS evaluation on a fixed question set is the next step.

This project is for learning purposes and is not investment advice.

## License

See [LICENSE](LICENSE).
