"""
Dataset for retrieval fine-tuning with positive pairs.

Expected file format: JSONL where each line contains an `anchor` and a
`positive` field. The dataset returns small dicts and lets the collator
handle tokenization and padding for anchors and positives independently.
"""

from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset


class RetrievalPairDataset(Dataset):
    """Dataset returning (anchor, positive) text pairs."""

    def __init__(self, path: str):
        self.samples = self._load_jsonl(path)

    @staticmethod
    def _load_jsonl(path: str) -> list[tuple[str, str]]:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Retrieval dataset file not found: {file_path}")

        samples: list[tuple[str, str]] = []
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                anchor = row.get("anchor", "")
                positive = row.get("positive", "")
                # Skip incomplete pairs to avoid errors downstream.
                if anchor and positive:
                    samples.append((anchor, positive))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, str]:
        anchor, positive = self.samples[index]
        return {"anchor": anchor, "positive": positive}
