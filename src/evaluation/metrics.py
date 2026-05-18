"""Retrieval metrics: Recall@k, MRR, nDCG."""

from __future__ import annotations

import math


def recall_at_k(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int) -> float:
    """Compute Recall@k over all queries with at least one relevant doc."""
    hits = 0
    total = 0
    for qid, rels in qrels.items():
        relevant = {doc_id for doc_id, rel in rels.items() if rel > 0}
        if not relevant:
            continue
        total += 1
        predicted = rankings.get(qid, [])[:k]
        if any(doc_id in relevant for doc_id in predicted):
            hits += 1
    return 0.0 if total == 0 else hits / total


def mrr(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> float:
    """Compute Mean Reciprocal Rank."""
    total_rr = 0.0
    count = 0
    for qid, rels in qrels.items():
        relevant = {doc_id for doc_id, rel in rels.items() if rel > 0}
        if not relevant:
            continue
        count += 1
        rr = 0.0
        for rank_idx, doc_id in enumerate(rankings.get(qid, []), start=1):
            if doc_id in relevant:
                rr = 1.0 / rank_idx
                break
        total_rr += rr
    return 0.0 if count == 0 else total_rr / count


def ndcg_at_k(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int) -> float:
    """Compute nDCG@k with graded relevance from qrels."""
    total = 0.0
    count = 0

    for qid, rels in qrels.items():
        if not rels:
            continue

        predicted = rankings.get(qid, [])[:k]
        dcg = 0.0
        for i, doc_id in enumerate(predicted, start=1):
            rel = rels.get(doc_id, 0)
            if rel > 0:
                dcg += (2**rel - 1) / math.log2(i + 1)

        ideal_rels = sorted([r for r in rels.values() if r > 0], reverse=True)[:k]
        idcg = 0.0
        for i, rel in enumerate(ideal_rels, start=1):
            idcg += (2**rel - 1) / math.log2(i + 1)

        if idcg > 0:
            total += dcg / idcg
            count += 1

    return 0.0 if count == 0 else total / count
