from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


OUT_DIR = Path("data/processed/scientific_papers_eval")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    return " ".join((text or "").replace("\n", " ").split())


def first_chunk(text: str, max_words: int = 220) -> str:
    words = text.split()
    return " ".join(words[:max_words]).strip()


def main() -> None:
    max_pairs = 1000

    data_files = {
        "train": [
            "hf://datasets/armanc/scientific_papers@refs/convert/parquet/arxiv/partial-train/*.parquet"
        ]
    }

    ds = load_dataset(
        "parquet",
        data_files=data_files,
        split="train",
        streaming=True,
    )

    queries_path = OUT_DIR / "queries.jsonl"
    corpus_path = OUT_DIR / "corpus.jsonl"
    qrels_path = OUT_DIR / "qrels.tsv"

    written = 0

    with queries_path.open("w", encoding="utf-8") as fq, \
         corpus_path.open("w", encoding="utf-8") as fc, \
         qrels_path.open("w", encoding="utf-8") as fr:

        fr.write("query_id\tcorpus_id\tscore\n")

        for idx, row in enumerate(tqdm(ds, desc="Building scientific retrieval eval")):
            abstract = clean_text(row.get("abstract", ""))
            article = clean_text(row.get("article", ""))

            if len(abstract.split()) < 30:
                continue
            if len(article.split()) < 80:
                continue

            query_id = f"q{written}"
            doc_id = f"d{written}"

            query_text = abstract
            doc_text = first_chunk(article)

            if len(doc_text.split()) < 80:
                continue

            fq.write(json.dumps({"id": query_id, "text": query_text}, ensure_ascii=False) + "\n")
            fc.write(json.dumps({"id": doc_id, "text": doc_text}, ensure_ascii=False) + "\n")
            fr.write(f"{query_id}\t{doc_id}\t1\n")

            written += 1
            if written >= max_pairs:
                break

    print(f"Wrote {written} retrieval pairs to {OUT_DIR}")


if __name__ == "__main__":
    main()
