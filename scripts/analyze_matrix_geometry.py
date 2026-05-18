from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.config import load_config
from src.data.tokenizer import TokenizerFactory
from src.evaluation.inference import build_text_loader
from src.training.checkpointing import load_checkpoint
from src.training.model_factory import build_model
from src.utils import get_device


def flatten_matrices(m: torch.Tensor) -> torch.Tensor:
    return m.reshape(-1, m.shape[-2], m.shape[-1])


def relative_orthogonality_error(m: torch.Tensor) -> torch.Tensor:
    """
    m: [N, d, d]
    returns: [N]
    """
    m = m.float()
    n, d, _ = m.shape
    eye = torch.eye(d, device=m.device, dtype=m.dtype).unsqueeze(0).expand(n, d, d)
    mtm = torch.matmul(m.transpose(-1, -2), m)
    err = torch.linalg.matrix_norm(mtm - eye, ord="fro", dim=(-2, -1))
    denom = torch.linalg.matrix_norm(eye, ord="fro", dim=(-2, -1)).clamp_min(1e-8)
    return err / denom


def matrix_stats(m: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    m: [N, d, d]
    """
    m = m.float()
    s = torch.linalg.svdvals(m)
    frob = torch.linalg.matrix_norm(m, ord="fro", dim=(-2, -1))

    return {
        "orthogonality_error_rel": relative_orthogonality_error(m),
        "frobenius_norm": frob,
        "singular_value_mean": s.mean(dim=-1),
        "singular_value_std": s.std(dim=-1),
        "singular_value_min": s.min(dim=-1).values,
        "singular_value_max": s.max(dim=-1).values,
        "singular_value_abs_dev_from_1": (s - 1.0).abs().mean(dim=-1),
    }


def summarize(values: list[float]) -> tuple[float, float, int]:
    x = torch.tensor(values, dtype=torch.float32)
    return float(x.mean()), float(x.std(unbiased=False)), int(x.numel())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text-path", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--max-batches", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--level",
        choices=["token", "chunk"],
        default="token",
        help="Analyze token-level matrices when available; otherwise use chunk matrices.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg.model.model_type != "structured":
        raise ValueError("This script requires a structured model config.")

    device = get_device()

    tokenizer = TokenizerFactory.build(
        cfg.data.tokenizer_name,
        max_length=cfg.data.max_sequence_length,
    )

    loader = build_text_loader(
        path=args.text_path,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_length=cfg.data.max_sequence_length,
        num_workers=0,
    )

    model = build_model(cfg).to(device)
    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    collected: dict[str, list[float]] = {
        "orthogonality_error_rel": [],
        "frobenius_norm": [],
        "singular_value_mean": [],
        "singular_value_std": [],
        "singular_value_min": [],
        "singular_value_max": [],
        "singular_value_abs_dev_from_1": [],
    }

    used_level = args.level

    with torch.inference_mode():
        for batch_idx, batch in enumerate(tqdm(loader, desc="matrix geometry")):
            if batch_idx >= args.max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            hidden = model(input_ids=input_ids, attention_mask=attention_mask)

            if args.level == "token" and hasattr(model, "token_matrices_from_state"):
                # token-level M: [B, T, d_s, d_s]
                m = model.token_matrices_from_state(hidden)
                m = m[attention_mask.bool()]
                used_level = "token"
            else:
                # fallback: chunk-level pooled M: [B, d_s, d_s]
                _, m = model.get_chunk_structured_repr(hidden, attention_mask)
                used_level = "chunk"

            if m.numel() == 0:
                continue

            m = flatten_matrices(m)
            stats = matrix_stats(m)

            for key, val in stats.items():
                collected[key].extend(val.detach().cpu().tolist())

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "metric",
                "mean",
                "std",
                "n",
                "matrix_level",
                "config",
                "checkpoint",
                "text_path",
            ],
        )
        writer.writeheader()

        for metric, values in collected.items():
            mean, std, n = summarize(values)
            writer.writerow(
                {
                    "metric": metric,
                    "mean": mean,
                    "std": std,
                    "n": n,
                    "matrix_level": used_level,
                    "config": args.config,
                    "checkpoint": args.checkpoint,
                    "text_path": args.text_path,
                }
            )

    print(f"Wrote {out}")
    print(f"matrix_level={used_level}")


if __name__ == "__main__":
    main()
