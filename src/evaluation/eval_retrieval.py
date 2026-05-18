"""
CLI entrypoint for retrieval evaluation using batched embedding shards.

This script follows a scheduler-friendly pattern: read a YAML config,
create a deterministic run directory, load a model checkpoint, export
query and corpus embeddings in shards, compute per-query top-k candidates
by streaming through corpus shards, and finally compute standard metrics
(Recall@k, MRR, nDCG). The design avoids loading the entire corpus into
memory during ranking.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from src.config import load_config
from src.data.tokenizer import TokenizerFactory
from src.evaluation.inference import build_text_loader, export_embedding_shards
from src.evaluation.metrics import mrr, ndcg_at_k, recall_at_k
from src.evaluation.retrieval import (
    baseline_similarity,
    doc_operator_similarity,
    finalize_rankings,
    symmetric_operator_similarity,
    structured_similarity,
    update_topk_heaps,
)
from src.training.checkpointing import load_checkpoint
from src.training.model_factory import build_model
from src.utils import get_device, make_run_dir, save_config_snapshot, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval model")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    return parser.parse_args()


def load_qrels(path: str) -> dict[str, dict[str, int]]:
    """Load qrels TSV/CSV: query_id doc_id rel."""
    qrels: dict[str, dict[str, int]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split(",")
            if len(parts) < 3:
                continue
            qid, did = parts[0], parts[1]
            try:
                rel = int(parts[2])
            except ValueError:
                # Skip header rows such as: query_id corpus_id score
                if parts[2].lower() in {"score", "rel", "relevance"}:
                    continue
                raise
            qrels.setdefault(qid, {})[did] = rel
    return qrels


def load_shards(paths: list[Path]):
    for path in paths:
        yield torch.load(path, map_location="cpu")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    run_dir = make_run_dir(
        cfg.training.output_dir,
        cfg.training.run_name,
        cfg.model.model_type,
        "eval",
    )
    logger = setup_logging(run_dir, logger_name="eval_retrieval")
    save_config_snapshot(cfg, run_dir)

    device = get_device()

    tokenizer = TokenizerFactory.build(
        cfg.data.tokenizer_name,
        max_length=cfg.data.max_sequence_length,
    )
    query_loader = build_text_loader(
        cfg.evaluation.query_path,
        tokenizer,
        batch_size=cfg.evaluation.batch_size,
        max_length=cfg.data.max_sequence_length,
        num_workers=cfg.data.num_workers,
    )
    corpus_loader = build_text_loader(
        cfg.evaluation.corpus_path,
        tokenizer,
        batch_size=cfg.evaluation.batch_size,
        max_length=cfg.data.max_sequence_length,
        num_workers=cfg.data.num_workers,
    )

    model = build_model(cfg).to(device)
    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    mode = cfg.evaluation.structured_similarity_mode or cfg.evaluation.structured_eval_mode
    structured_state_cosine = (
        cfg.model.model_type == "structured"
        and mode == "structured_state_cosine"
    )
    if cfg.model.model_type == "structured":
        logger.info("Structured similarity mode: %s", mode)

    query_shards = export_embedding_shards(
        model=model,
        model_type=cfg.model.model_type,
        structured_similarity_mode=mode,
        data_loader=query_loader,
        device=device,
        output_dir=run_dir / "embeddings",
        prefix="query",
    )
    corpus_shards = export_embedding_shards(
        model=model,
        model_type=cfg.model.model_type,
        structured_similarity_mode=mode,
        data_loader=corpus_loader,
        device=device,
        output_dir=run_dir / "embeddings",
        prefix="corpus",
    )

    # Query set is usually much smaller; we load query shards once.
    q_ids: list[str] = []
    q_u = []
    q_m = []
    for shard in load_shards(query_shards):
        q_ids.extend(shard["ids"])
        q_u.append(shard["u"])
        if cfg.model.model_type == "structured" and not structured_state_cosine:
            q_m.append(shard["m"])

    query_u = torch.cat(q_u, dim=0)
    query_m = torch.cat(q_m, dim=0) if q_m else None

    topk = max(cfg.evaluation.recall_ks)
    heaps: dict[str, list[tuple[float, str]]] = {}

    for shard in load_shards(corpus_shards):
        c_ids = shard["ids"]
        c_u = shard["u"]
        if cfg.model.model_type == "baseline" or structured_state_cosine:
            sim = baseline_similarity(query_u, c_u)
        elif mode == "doc_operator":
            c_m = shard["m"]
            sim = doc_operator_similarity(query_u, c_m)
        elif mode == "symmetric_operator":
            c_m = shard["m"]
            sim = symmetric_operator_similarity(query_u, query_m, c_u, c_m)
        else:
            c_m = shard["m"]
            sim = structured_similarity(
                query_u,
                query_m,
                c_u,
                c_m,
                lam=cfg.model.retrieval_lambda,
            )

        update_topk_heaps(heaps, q_ids, c_ids, sim, k=topk)

    rankings = finalize_rankings(heaps)
    qrels = load_qrels(cfg.evaluation.qrels_path)

    metrics_rows = []
    for k in cfg.evaluation.recall_ks:
        metrics_rows.append((f"recall@{k}", recall_at_k(rankings, qrels, k)))
    metrics_rows.append(("mrr", mrr(rankings, qrels)))
    metrics_rows.append((f"ndcg@{topk}", ndcg_at_k(rankings, qrels, topk)))

    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for name, value in metrics_rows:
            writer.writerow([name, value])
            logger.info("%s=%.6f", name, value)


if __name__ == "__main__":
    main()
