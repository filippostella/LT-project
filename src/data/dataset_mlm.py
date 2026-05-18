"""
Dataset for masked language modeling.

Expected file format: JSONL where each line is a JSON object with a
`text` field. The dataset is intentionally minimal: it only loads text
strings into memory and defers tokenization/masking to the collator, which
keeps dataset and collator responsibilities separated for clarity and
memory efficiency.
"""

from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset


class MLMDataset(Dataset):
    """Simple text chunk dataset for MLM pretraining."""

    def __init__(self, path: str):
        self.samples = self._load_jsonl(path)

    @staticmethod
    def _load_jsonl(path: str) -> list[str]:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"MLM dataset file not found: {file_path}")

        samples: list[str] = []
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                # Retrieve the `text` field if present; ignore otherwise.
                text = row.get("text", "")
                if text:
                    samples.append(text)
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, str]:
        return {"text": self.samples[index]}
