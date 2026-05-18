from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default="data/processed/scientific_papers_split/queries.jsonl")
    parser.add_argument("--corpus", default="data/processed/scientific_papers_split/corpus.jsonl")
    parser.add_argument("--out", default="results/manual_query_candidates.jsonl")
    parser.add_argument("--n", type=int, default=25)
    args = parser.parse_args()

    queries = {}
    with open(args.queries, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[row["id"]] = row["text"]

    docs = {}
    with open(args.corpus, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs[row["id"]] = row["text"]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for i in range(args.n):
            qid = f"q{i}"
            did = f"d{i}"
            row = {
                "manual_query_id": f"mq{i}",
                "positive_doc_id": did,
                "original_abstract_snippet": queries.get(qid, "")[:1000],
                "positive_doc_snippet": docs.get(did, "")[:1000],
                "manual_query": ""
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
