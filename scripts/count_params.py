from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as "python scripts/count_params.py --config ...".
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.training.model_factory import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count model parameters from config")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    model = build_model(cfg)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    m = cfg.model
    print(f"config={args.config}")
    print(f"model_type={m.model_type}")
    print(f"total_parameters={total_params}")
    print(f"trainable_parameters={trainable_params}")
    print(
        "arch_fields="
        f"d_model:{m.d_model}, "
        f"num_layers:{m.num_layers}, "
        f"d_ff:{m.d_ff}, "
        f"vocab_size:{m.vocab_size}, "
        f"max_position_embeddings:{m.max_position_embeddings}"
    )
    if m.model_type == "baseline":
        print(f"baseline_fields=num_heads:{m.num_heads}")
    else:
        print(
            "structured_fields="
            f"d_s:{m.d_s}, "
            f"d_v:{m.d_v}, "
            f"d_readout:{m.d_readout}, "
            f"alpha:{m.alpha}, "
            f"retrieval_lambda:{m.retrieval_lambda}, "
            f"structured_num_attention_sublayers:{m.structured_num_attention_sublayers}, "
            f"structured_ffn_after_every:{m.structured_ffn_after_every}"
        )


if __name__ == "__main__":
    main()
