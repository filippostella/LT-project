"""
CLI entrypoint for contrastive retrieval fine-tuning.

This script fine-tunes a model checkpoint (typically from MLM pretraining)
using a contrastive loss on retrieval pairs. Like train_mlm.py, it is
scheduler-friendly and supports:
- configuration via YAML
- logging to stdout and file
- checkpoint resumption with full state restoration
- graceful interrupt handling
- mixed precision training
- gradient accumulation
- peak memory reporting

The contrastive loss uses in-batch negatives: for each anchor-positive pair,
the positive examples from other batch items serve as negatives. The loss
encourages the diagonal of the similarity matrix to dominate its rows.

Optional: a model can be initialized from an MLM checkpoint via --init-checkpoint
rather than starting from random weights. This is the typical workflow.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data.collate import RetrievalCollator
from src.data.dataset_retrieval import RetrievalPairDataset
from src.data.tokenizer import TokenizerFactory
from src.seed import capture_rng_state, restore_rng_state, set_seed
from src.training.checkpointing import load_checkpoint, save_checkpoint
from src.training.losses import (
    contrastive_inbatch_ce,
    pairwise_cosine_similarity,
    pairwise_structured_similarity,
)
from src.training.model_factory import build_model
from src.training.optimizer import build_adamw
from src.training.scheduler import build_linear_warmup_decay_scheduler
from src.utils import (
    get_device,
    get_peak_memory_mb,
    install_signal_handlers,
    make_run_dir,
    resolve_precision,
    reset_peak_memory,
    save_config_snapshot,
    setup_logging,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train contrastive retrieval model")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Optional MLM checkpoint used to initialize the model",
    )
    parser.add_argument(
        "--resume-checkpoint",
        default="",
        help="Optional checkpoint used to resume full contrastive training state",
    )
    return parser.parse_args()


def main() -> None:
    # Parse CLI arguments and load YAML config.
    args = parse_args()
    cfg = load_config(args.config)

    resume_path = args.resume_checkpoint or cfg.training.resume_from

    if args.init_checkpoint and resume_path:
        raise ValueError(
            "Use either --init-checkpoint or --resume-checkpoint/cfg.training.resume_from, not both. "
            "--init-checkpoint is for starting contrastive fine-tuning from an MLM checkpoint; "
            "--resume-checkpoint is for continuing an interrupted contrastive run."
        )

    # Set seeds for reproducibility.
    set_seed(cfg.training.seed)

    # Create timestamped run directory and setup logging.
    run_dir = make_run_dir(
        cfg.training.output_dir,
        cfg.training.run_name,
        cfg.model.model_type,
        "contrastive",
    )
    logger = setup_logging(run_dir, logger_name="train_contrastive")
    save_config_snapshot(cfg, run_dir)

    # Detect device and resolve mixed precision.
    device = get_device()
    amp_dtype, use_scaler = resolve_precision(cfg.training.precision)
    scaler = torch.amp.GradScaler(device.type, enabled=(use_scaler and device.type == "cuda"))

    logger.info("Starting contrastive training")
    logger.info("device=%s precision=%s scaler=%s", device, amp_dtype, use_scaler)

    # Build dataset, collator, and dataloader for retrieval pairs.
    tokenizer = TokenizerFactory.build(
        cfg.data.tokenizer_name,
        max_length=cfg.data.max_sequence_length,
    )
    dataset = RetrievalPairDataset(cfg.data.retrieval_train_path)
    collator = RetrievalCollator(
        tokenizer=tokenizer,
        max_length=cfg.data.max_sequence_length,
        pad_to_multiple_of=cfg.data.pad_to_multiple_of,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.training.per_device_batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    # Build or initialize model.
    model = build_model(cfg).to(device)

    # Optionally load MLM checkpoint as initialization (warm-start).
    if args.init_checkpoint:
        ckpt = load_checkpoint(args.init_checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["model_state"], strict=True)
        logger.info("Loaded initialization checkpoint: %s", args.init_checkpoint)

    # Build optimizer and scheduler.
    optimizer = build_adamw(model, lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    scheduler = build_linear_warmup_decay_scheduler(optimizer, cfg.training.warmup_steps, cfg.training.max_steps)

    # Track training state and signal handling.
    global_step = 0
    stop_requested = False

    def _request_stop() -> None:
        nonlocal stop_requested
        stop_requested = True
        logger.info("Stop requested by signal. Will save checkpoint and exit cleanly.")

    install_signal_handlers(_request_stop)

    if resume_path:
        ckpt = load_checkpoint(resume_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        restore_rng_state(ckpt["rng_state"])
        global_step = int(ckpt["global_step"])
        logger.info("Resumed from checkpoint at global_step=%d", global_step)

    # Helper for autocast context.
    def get_autocast_context():
        if device.type == "cuda" and amp_dtype != torch.float32:
            return torch.autocast(device_type="cuda", dtype=amp_dtype)
        return nullcontext()

    data_iter = iter(loader)
    reset_peak_memory()

    # Main training loop.
    pbar = tqdm(total=cfg.training.max_steps, initial=global_step, desc="contrastive_steps")
    while global_step < cfg.training.max_steps and not stop_requested:
        # Zero gradients and accumulate over gradient_accum_steps micro-batches.
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(cfg.training.grad_accum_steps):
            # Fetch next batch from anchor-positive pair dataset.
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            # Extract and move anchor and positive batch to device.
            a_ids = batch["anchor_input_ids"].to(device, non_blocking=True)
            a_mask = batch["anchor_attention_mask"].to(device, non_blocking=True)
            p_ids = batch["positive_input_ids"].to(device, non_blocking=True)
            p_mask = batch["positive_attention_mask"].to(device, non_blocking=True)

            # Forward pass on both anchors and positives with mixed precision.
            with get_autocast_context():
                # Get anchor and positive hidden states.
                a_state = model(input_ids=a_ids, attention_mask=a_mask)
                p_state = model(input_ids=p_ids, attention_mask=p_mask)

                # Extract representations based on model type.
                if cfg.model.model_type == "baseline":
                    # Baseline: pool and normalize the final hidden states.
                    a_repr = model.get_chunk_embedding(a_state, a_mask)
                    p_repr = model.get_chunk_embedding(p_state, p_mask)
                    sim = pairwise_cosine_similarity(a_repr, p_repr)
                else:
                    # Structured: extract vector and matrix components.
                    a_u, a_m = model.get_chunk_structured_repr(a_state, a_mask)
                    p_u, p_m = model.get_chunk_structured_repr(p_state, p_mask)
                    sim = pairwise_structured_similarity(
                        a_u,
                        a_m,
                        p_u,
                        p_m,
                        lam=cfg.model.retrieval_lambda,
                    )

                # Compute contrastive loss (in-batch negatives, diagonal positives).
                loss = contrastive_inbatch_ce(sim, temperature=cfg.training.temperature)
                loss = loss / cfg.training.grad_accum_steps

            step_loss += float(loss.detach().item())
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        # Optimizer step with gradient clipping.
        if use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
            optimizer.step()

        # Step learning rate scheduler.
        scheduler.step()
        global_step += 1
        pbar.update(1)

        # Log metrics at regular intervals.
        if global_step % cfg.training.log_steps == 0:
            peak_mem = get_peak_memory_mb()
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                "step=%d loss=%.6f lr=%.6e peak_mem_mb=%.2f",
                global_step,
                step_loss,
                lr,
                peak_mem,
            )

        # Save checkpoints at regular intervals or when interrupted.
        if global_step % cfg.training.save_steps == 0 or stop_requested:
            save_checkpoint(
                run_dir / "checkpoints" / f"step_{global_step:08d}.pt",
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict() if use_scaler else None,
                    "global_step": global_step,
                    "rng_state": capture_rng_state(),
                },
            )
            logger.info("Checkpoint saved at step=%d", global_step)

    pbar.close()

    # Save final checkpoint when training completes.
    save_checkpoint(
        run_dir / "checkpoints" / "last.pt",
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if use_scaler else None,
            "global_step": global_step,
            "rng_state": capture_rng_state(),
        },
    )
    logger.info("Training finished at step=%d", global_step)


if __name__ == "__main__":
    main()
