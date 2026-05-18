from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


OUT_DIR = Path("data/processed/scifact")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_id(x) -> str:
    return str(x)


def main() -> None:
    print("Loading SciFact corpus...")
    corpus_ds = load_dataset("BeIR/scifact", "corpus", split="corpus")

    print("Loading SciFact queries...")
    queries_ds = load_dataset("BeIR/scifact", "queries", split="queries")

    print("Loading SciFact qrels...")
    qrels_train = load_dataset("BeIR/scifact-qrels", split="train")
    qrels_test = load_dataset("BeIR/scifact-qrels", split="test")

    corpus: dict[str, str] = {}
    corpus_rows: list[dict] = []

    for row in tqdm(corpus_ds, desc="Processing corpus"):
        doc_id = normalize_id(row["_id"])
        title = row.get("title") or ""
        text = row.get("text") or ""

        full_text = (title.strip() + "\n" + text.strip()).strip()
        if not full_text:
            continue

        corpus[doc_id] = full_text
        corpus_rows.append(
            {
                "id": doc_id,
                "text": full_text,
            }
        )

    queries: dict[str, str] = {}
    query_rows: list[dict] = []

    for row in tqdm(queries_ds, desc="Processing queries"):
        query_id = normalize_id(row["_id"])
        text = row.get("text") or ""

        text = text.strip()
        if not text:
            continue

        queries[query_id] = text
        query_rows.append(
            {
                "id": query_id,
                "text": text,
            }
        )

    def qrels_to_rows(qrels_ds) -> list[tuple[str, str, int]]:
        rows: list[tuple[str, str, int]] = []
        for row in qrels_ds:
            query_id = normalize_id(row["query-id"])
            corpus_id = normalize_id(row["corpus-id"])
            score = int(row["score"])

            if score <= 0:
                continue
            if query_id not in queries:
                continue
            if corpus_id not in corpus:
                continue

            rows.append((query_id, corpus_id, score))
        return rows

    train_qrels = qrels_to_rows(qrels_train)
    test_qrels = qrels_to_rows(qrels_test)

    contrastive_rows: list[dict] = []
    for query_id, corpus_id, _score in train_qrels:
        contrastive_rows.append(
            {
                "anchor": queries[query_id],
                "positive": corpus[corpus_id],
            }
        )

    print(f"Corpus docs: {len(corpus_rows)}")
    print(f"Queries: {len(query_rows)}")
    print(f"Train qrels: {len(train_qrels)}")
    print(f"Test qrels: {len(test_qrels)}")
    print(f"Contrastive train pairs: {len(contrastive_rows)}")

    write_jsonl(OUT_DIR / "corpus.jsonl", corpus_rows)
    write_jsonl(OUT_DIR / "queries.jsonl", query_rows)
    write_jsonl(OUT_DIR / "contrastive_train.jsonl", contrastive_rows)

    with (OUT_DIR / "qrels_train.tsv").open("w", encoding="utf-8") as f:
        f.write("query_id\tcorpus_id\tscore\n")
        for query_id, corpus_id, score in train_qrels:
            f.write(f"{query_id}\t{corpus_id}\t{score}\n")

    with (OUT_DIR / "qrels_test.tsv").open("w", encoding="utf-8") as f:
        f.write("query_id\tcorpus_id\tscore\n")
        for query_id, corpus_id, score in test_qrels:
            f.write(f"{query_id}\t{corpus_id}\t{score}\n")


if __name__ == "__main__":
    main()
