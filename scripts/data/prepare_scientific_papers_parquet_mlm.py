from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


OUT_PATH = Path("data/processed/scientific_papers/mlm_train_100k.jsonl")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    return " ".join((text or "").replace("\n", " ").split())


def simple_chunks(text: str, max_words: int = 180) -> list[str]:
    words = text.split()
    chunks: list[str] = []

    for start in range(0, len(words), max_words):
        chunk = " ".join(words[start : start + max_words]).strip()
        if len(chunk.split()) >= 40:
            chunks.append(chunk)

    return chunks


def main() -> None:
    max_chunks = 100_000
    written = 0

    # Start with arXiv converted Parquet. PubMed may also exist under pubmed/*.parquet.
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

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in tqdm(ds, desc="Preparing scientific_papers Parquet MLM"):
            # For first serious run, use article body. If too slow/noisy, switch to abstract.
            article = clean_text(row.get("article", ""))
            abstract = clean_text(row.get("abstract", ""))

            text = article if article else abstract
            if not text:
                continue

            for chunk in simple_chunks(text):
                f.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
                written += 1

                if written >= max_chunks:
                    print(f"Wrote {written} chunks to {OUT_PATH}")
                    return

    print(f"Wrote {written} chunks to {OUT_PATH}")


if __name__ == "__main__":
    main()