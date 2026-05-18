# LP Structured Retrieval

PyTorch implementation for:
- Baseline encoder-only Transformer
- Structured encoder with token matrices for attention and retrieval

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
bash scripts/run_train_mlm_baseline.sh
bash scripts/run_train_mlm_structured.sh
```

## Testing

```bash
pytest -q
```
