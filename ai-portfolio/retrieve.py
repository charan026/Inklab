"""Explainable lexical retrieval and extractive QA with citations."""
import argparse
import json
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEMO = {
    "authentication.txt": "Access tokens expire after 30 minutes. Rotate refresh tokens after every use. Never store passwords as plain text.",
    "database.txt": "Database backups run nightly at 02:00 UTC. Restore tests run monthly. Transactions must be atomic.",
    "deployment.txt": "Deploy to staging before production. Run the automated smoke tests after a release. Roll back when health checks fail.",
    "monitoring.txt": "Track request latency, error rate and throughput. Alert when the error rate exceeds five percent for five minutes.",
    "accessibility.txt": "Every interactive control needs a visible focus indicator. Images need descriptive alternative text."
}


class SearchIndex:
    def __init__(self, documents):
        self.chunks = []
        for source, body in sorted(documents.items()):
            for i, phrase in enumerate(re.split(r"(?<=[.!?])\s+|\n+", body.strip())):
                if phrase.strip():
                    self.chunks.append({"source": source, "passage": i+1, "text": phrase.strip()})
        if not self.chunks:
            raise ValueError("Index requires at least one nonempty document")
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([x["text"] for x in self.chunks])

    def search(self, query, k=3, threshold=0.14):
        if not query.strip() or k < 1 or not 0 <= threshold <= 1:
            raise ValueError("Provide a question, k >= 1 and threshold in [0, 1]")
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        matches = [{**self.chunks[i], "similarity": round(float(scores[i]), 4)}
                   for i in ranked if scores[i] > 0 and scores[i] >= threshold][:k]
        return {"question": query, "answer": matches[0]["text"] if matches else None,
                "status": "retrieved" if matches else "insufficient_evidence", "citations": matches}


def evaluate():
    index = SearchIndex(DEMO)
    queries = [("When do access tokens expire?", "authentication.txt"),
               ("How often do backups run?", "database.txt"),
               ("What should happen when health checks fail?", "deployment.txt"),
               ("What error rate triggers alerts?", "monitoring.txt"),
               ("What alternative text do images need?", "accessibility.txt"),
               ("What is the orbital velocity of Mars?", None)]
    results = [index.search(q) for q, _ in queries]
    correct = sum((r["citations"][0]["source"] if r["citations"] else None) == expected
                  for r, (_, expected) in zip(results, queries))
    return {"queries": len(queries), "correct_top_source_or_abstention": correct,
            "accuracy": correct/len(queries), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="When do access tokens expire?")
    parser.add_argument("--docs", type=Path, help="Folder of UTF-8 .txt and .md documents")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        print(json.dumps(evaluate(), indent=2))
        return
    docs = DEMO if args.docs is None else {str(p.relative_to(args.docs)):p.read_text(encoding="utf-8")
            for p in args.docs.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}}
    print(json.dumps(SearchIndex(docs).search(args.query), indent=2))


if __name__ == "__main__":
    main()
