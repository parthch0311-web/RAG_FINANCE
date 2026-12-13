from pathlib import Path

companies = ["TCS", "INFY", "HDFCBANK", "ITC", "RELIANCE"]
doc_types = ["transcripts", "annual_reports", "presentations"]

base = Path("rag-finance")

for company in companies:
    for doc_type in doc_types:
        (base / "data" / "raw" / company / doc_type).mkdir(parents=True, exist_ok=True)

for folder in ["data/processed", "src", "eval"]:
    (base / folder).mkdir(parents=True, exist_ok=True)

print("Folders ban gaye!")