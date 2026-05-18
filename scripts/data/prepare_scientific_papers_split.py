from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tqdm import tqdm


DEFAULT_PARQUET_FILES = [
    "hf://datasets/armanc/scientific_papers@refs/convert/parquet/arxiv/partial-train/*.parquet"
]


def clean_text(text: str) -> str:
    return " ".join((text or "").replace("\n", " ").split())


def stable_hash_score(key: str) -> float:
    """
    Deterministic pseudo-random score in [0, 1), based on content.
    This avoids relying on stream order.
    """
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    value = int(digest[:12], 16)
    return value / float(16**12)


def paper_key(row: dict[str, Any]) -> str:
    """
    Prefer an explicit id if available. Otherwise hash text content.
    The split must be paper-level, not chunk-level.
    """
    for field in ("id", "paper_id", "_id"):
        if field in row and row[field]:
            return str(row[field])

    abstract = clean_text(row.get("abstract", ""))
    article = clean_text(row.get("article", ""))
    return hashlib.sha1((abstract + "\n" + article[:2000]).encode("utf-8")).hexdigest()


def chunk_text(text: str, max_words: int, min_words: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []

    for start in range(0, len(words), max_words):
        chunk = " ".join(words[start : start + max_words]).strip()
        if len(chunk.split()) >= min_words:
            chunks.append(chunk)

    return chunks


def first_chunk(text: str, max_words: int, min_words: int) -> str | None:
    words = text.split()
    chunk = " ".join(words[:max_words]).strip()
    if len(chunk.split()) < min_words:
        return None
    return chunk


def write_jsonl_row(handle, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="data/processed/scientific_papers_split",
    )
    parser.add_argument("--max-mlm-chunks", type=int, default=100_000)
    parser.add_argument("--max-eval-pairs", type=int, default=1_000)
    parser.add_argument("--eval-fraction", type=float, default=0.05)
    parser.add_argument("--chunk-words", type=int, default=180)
    parser.add_argument("--eval-doc-words", type=int, default=220)
    parser.add_argument("--min-train-words", type=int, default=40)
    parser.add_argument("--min-eval-query-words", type=int, default=30)
    parser.add_argument("--min-eval-doc-words", type=int, default=80)
    args = parser.parse_args()

    if not 0.0 < args.eval_fraction < 1.0:
        raise ValueError("--eval-fraction must be between 0 and 1")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mlm_path = out_dir / "mlm_train_100k.jsonl"
    queries_path = out_dir / "queries.jsonl"
    corpus_path = out_dir / "corpus.jsonl"
    qrels_path = out_dir / "qrels.tsv"
    manifest_path = out_dir / "manifest.json"

    ds = load_dataset(
        "parquet",
        data_files={"train": DEFAULT_PARQUET_FILES},
        split="train",
        streaming=True,
    )

    mlm_chunks = 0
    eval_pairs = 0
    train_papers = 0
    eval_papers = 0
    skipped = 0
    seen_papers = set()

    with mlm_path.open("w", encoding="utf-8") as f_mlm, \
         queries_path.open("w", encoding="utf-8") as f_queries, \
         corpus_path.open("w", encoding="utf-8") as f_corpus, \
         qrels_path.open("w", encoding="utf-8") as f_qrels:

        f_qrels.write("query_id\tcorpus_id\tscore\n")

        for row in tqdm(ds, desc="Building split scientific_papers dataset"):
            key = paper_key(row)
            if key in seen_papers:
                continue
            seen_papers.add(key)

            abstract = clean_text(row.get("abstract", ""))
            article = clean_text(row.get("article", ""))

            if not article or not abstract:
                skipped += 1
                continue

            score = stable_hash_score(key)
            is_eval = score < args.eval_fraction

            if is_eval:
                if eval_pairs >= args.max_eval_pairs:
                    continue

                query_text = abstract
                doc_text = first_chunk(
                    article,
                    max_words=args.eval_doc_words,
                    min_words=args.min_eval_doc_words,
                )

                if doc_text is None:
                    skipped += 1
                    continue

                if len(query_text.split()) < args.min_eval_query_words:
                    skipped += 1
                    continue

                query_id = f"q{eval_pairs}"
                doc_id = f"d{eval_pairs}"

                write_jsonl_row(f_queries, {"id": query_id, "text": query_text})
                write_jsonl_row(f_corpus, {"id": doc_id, "text": doc_text})
                f_qrels.write(f"{query_id}\t{doc_id}\t1\n")

                eval_pairs += 1
                eval_papers += 1

            else:
                if mlm_chunks >= args.max_mlm_chunks:
                    continue

                chunks = chunk_text(
                    article,
                    max_words=args.chunk_words,
                    min_words=args.min_train_words,
                )

                if not chunks:
                    skipped += 1
                    continue

                train_papers += 1

                for chunk in chunks:
                    if mlm_chunks >= args.max_mlm_chunks:
                        break
                    write_jsonl_row(f_mlm, {"text": chunk})
                    mlm_chunks += 1

            if mlm_chunks >= args.max_mlm_chunks and eval_pairs >= args.max_eval_pairs:
                break

    manifest = {
        "mlm_chunks": mlm_chunks,
        "eval_pairs": eval_pairs,
        "train_papers_used": train_papers,
        "eval_papers_used": eval_papers,
        "skipped_rows": skipped,
        "eval_fraction": args.eval_fraction,
        "split_method": "paper-level deterministic SHA1 split",
        "mlm_path": str(mlm_path),
        "queries_path": str(queries_path),
        "corpus_path": str(corpus_path),
        "qrels_path": str(qrels_path),
        "note": "Train/eval disjointness is enforced at paper-key level.",
    }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
