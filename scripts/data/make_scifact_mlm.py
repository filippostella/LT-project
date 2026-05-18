from __future__ import annotations

import json
from pathlib import Path


IN_PATH = Path("data/processed/scifact/corpus.jsonl")
OUT_PATH = Path("data/processed/scifact/mlm_train.jsonl")


def simple_chunks(text: str, max_words: int = 180) -> list[str]:
    words = text.split()
    chunks = []
    for start in range(0, len(words), max_words):
        chunk = " ".join(words[start : start + max_words]).strip()
        if len(chunk.split()) >= 20:
            chunks.append(chunk)
    return chunks


def main() -> None:
    count = 0
    with IN_PATH.open("r", encoding="utf-8") as fin, OUT_PATH.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            row = json.loads(line)
            text = row["text"]
            for chunk in simple_chunks(text):
                fout.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
                count += 1

    print(f"Wrote {count} MLM chunks to {OUT_PATH}")


if __name__ == "__main__":
    main()