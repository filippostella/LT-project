"""
Inference helpers for batched embedding export.

Exports embeddings in shards to avoid loading the full corpus into memory.
The functions here provide small Dataset/Collator utilities and a helper
that runs the model in evaluation mode and writes per-shard files with
ids and embeddings. The output format is intentionally simple (PyTorch
pt files) so shards can be streamed during ranking without large memory
pressure.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.models.pooling import masked_mean_pool


class TextIdDataset(Dataset):
    """Dataset that stores (id, text) pairs from JSONL."""

    def __init__(self, path: str):
        self.rows = self._load_jsonl(path)

    @staticmethod
    def _load_jsonl(path: str) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rid = str(obj["id"])
                text = str(obj["text"])
                rows.append((rid, text))
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, str]:
        rid, text = self.rows[index]
        return {"id": rid, "text": text}


class TextCollator:
    """Dynamic-padding collator for text-id batches."""

    def __init__(self, tokenizer, max_length: int, pad_to_multiple_of: int | None = 8):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: list[dict[str, str]]) -> dict[str, torch.Tensor | list[str]]:
        ids = [x["id"] for x in batch]
        texts = [x["text"] for x in batch]
        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        return {
            "ids": ids,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }


def build_text_loader(path: str, tokenizer, batch_size: int, max_length: int, num_workers: int) -> DataLoader:
    """Build dataloader for query/corpus embedding export."""
    ds = TextIdDataset(path)
    collator = TextCollator(tokenizer=tokenizer, max_length=max_length)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )


def export_embedding_shards(
    model,
    model_type: str,
    structured_similarity_mode: str,
    data_loader: DataLoader,
    device: torch.device,
    output_dir: str | Path,
    prefix: str,
) -> list[Path]:
    """Export embeddings in shards so the full corpus is never kept in memory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model.eval()
    shard_paths: list[Path] = []

    with torch.no_grad():
        for idx, batch in enumerate(data_loader):
            ids = batch["ids"]
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            hidden = model(input_ids=input_ids, attention_mask=attention_mask)
            if model_type == "baseline":
                emb = model.get_chunk_embedding(hidden, attention_mask).cpu()
                payload = {"ids": ids, "u": emb}
            else:
                if structured_similarity_mode == "structured_state_cosine":
                    # Diagnostic mode: pool the full structured state (4*d_s)
                    # and compare via cosine, without using u-only or M.
                    emb = masked_mean_pool(hidden, attention_mask).cpu()
                    payload = {"ids": ids, "u": emb}
                else:
                    u, m = model.get_chunk_structured_repr(hidden, attention_mask)
                    payload = {"ids": ids, "u": u.cpu(), "m": m.cpu()}

            shard_path = out / f"{prefix}_shard_{idx:06d}.pt"
            torch.save(payload, shard_path)
            shard_paths.append(shard_path)

    return shard_paths
