"""
CLI entrypoint for MLM pretraining.

This is the main training loop for masked language modeling. It is designed
to be scheduler-friendly:
- reads all configuration from a single YAML file passed via --config
- logs both to stdout and to run_dir/logs.txt for HPC scheduler access
- supports resuming from a checkpoint (restores model, optimizer, scheduler, RNG)
- handles SIGINT/SIGTERM to save a checkpoint before exiting
- uses mixed precision (bf16 preferred, fallback fp16) to fit GPU memory
- supports gradient accumulation to simulate larger batch sizes on limited GPUs
- reports peak GPU memory usage at each logging checkpoint

The script loops until max_steps is reached or interrupted. At regular intervals
it saves checkpoints and logs metrics. The checkpoint format includes full
training state (model weights, optimizer, scheduler, RNG) so resumption is exact.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data.collate import MLMCollator
from src.data.dataset_mlm import MLMDataset
from src.data.tokenizer import TokenizerFactory
from src.seed import capture_rng_state, restore_rng_state, set_seed
from src.training.checkpointing import load_checkpoint, save_checkpoint
from src.training.losses import mlm_cross_entropy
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
    parser = argparse.ArgumentParser(description="Train MLM model")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--resume-checkpoint",
        default="",
        help="Optional checkpoint used to resume full MLM training state",
    )
    return parser.parse_args()


def main() -> None:
    # Parse command-line arguments and load the YAML config.
    args = parse_args()
    cfg = load_config(args.config)

    # Set seeds for reproducibility across Python, NumPy, and PyTorch.
    set_seed(cfg.training.seed)

    # Create a deterministic run directory with timestamp and model/stage name.
    run_dir = make_run_dir(
        cfg.training.output_dir,
        cfg.training.run_name,
        cfg.model.model_type,
        cfg.training.stage,
    )
    # Setup logging to both console and run_dir/logs.txt.
    logger = setup_logging(run_dir, logger_name="train_mlm")
    # Save a snapshot of the resolved config for reproducibility.
    save_config_snapshot(cfg, run_dir)

    # Detect device (CUDA or CPU) and resolve mixed precision settings.
    device = get_device()
    amp_dtype, use_scaler = resolve_precision(cfg.training.precision)
    # Create a gradient scaler for fp16 if needed; bf16 doesn't need scaling.
    scaler = torch.amp.GradScaler(device.type, enabled=(use_scaler and device.type == "cuda"))

    logger.info("Starting MLM training")
    logger.info("device=%s precision=%s scaler=%s", device, amp_dtype, use_scaler)

    # Build dataset and dataloader with dynamic padding and masking.
    tokenizer = TokenizerFactory.build(
        cfg.data.tokenizer_name,
        max_length=cfg.data.max_sequence_length,
    )
    dataset = MLMDataset(cfg.data.train_path)
    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=cfg.data.max_sequence_length,
        mlm_probability=cfg.data.mlm_probability,
        mask_replace_prob=cfg.data.mask_replace_prob,
        random_replace_prob=cfg.data.random_replace_prob,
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

    # Instantiate the model (baseline or structured based on config).
    model = build_model(cfg).to(device)
    # Build optimizer with weight decay on non-bias/norm params.
    optimizer = build_adamw(model, lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    # Linear warmup then linear decay schedule.
    scheduler = build_linear_warmup_decay_scheduler(optimizer, cfg.training.warmup_steps, cfg.training.max_steps)

    # Track global step and handle graceful shutdown.
    global_step = 0
    stop_requested = False

    def _request_stop() -> None:
        nonlocal stop_requested
        stop_requested = True
        logger.info("Stop requested by signal. Will save checkpoint and exit cleanly.")

    # Install SIGINT/SIGTERM handlers to allow clean interrupt.
    install_signal_handlers(_request_stop)

    # Resume from checkpoint if provided in config.
    # Resume from checkpoint if provided by CLI or config.
    resume_path = args.resume_checkpoint or cfg.training.resume_from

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

    # Helper to select appropriate autocast context based on device and precision.
    def get_autocast_context():
        if device.type == "cuda" and amp_dtype != torch.float32:
            return torch.autocast(device_type="cuda", dtype=amp_dtype)
        return nullcontext()

    # Initialize data iterator and reset peak memory stats.
    data_iter = iter(loader)
    reset_peak_memory()

    # Main training loop with progress bar.
    pbar = tqdm(total=cfg.training.max_steps, initial=global_step, desc="mlm_steps")
    while global_step < cfg.training.max_steps and not stop_requested:
        # Zero gradients and accumulate loss over multiple micro-batches.
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(cfg.training.grad_accum_steps):
            # Fetch next batch; cycle dataloader if needed.
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            # Move batch to device (non_blocking for background transfer).
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["mlm_labels"].to(device, non_blocking=True)

            # Forward pass with mixed precision if enabled.
            with get_autocast_context():
                hidden = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = model.mlm_logits(hidden)
                loss = mlm_cross_entropy(logits, labels)
                # Scale loss for gradient accumulation.
                loss = loss / cfg.training.grad_accum_steps

            # Accumulate loss for reporting.
            step_loss += float(loss.detach().item())
            # Backward pass with appropriate scaling if using fp16.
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

        # Log metrics and peak memory at regular intervals.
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

        # Save checkpoints at regular intervals or on interrupt request.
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
