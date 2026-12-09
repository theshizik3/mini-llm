# Quartz

Small Russian language model (~67M parameters), written in PyTorch from scratch.

Decoder-only transformer: 16 layers, d_model 512, context 1024, vocab 32768. Attention is GQA (8 heads, 4 KV heads). FFN is SwiGLU. RoPE, RMSNorm, embedding tied with the LM head.

You download datasets from Hugging Face, extract text, clean it (pretrain only), train a tokenizer, tokenize, then pretrain, then SFT.

## Install

Python 3.12 and an NVIDIA GPU (torch wheels are CUDA 12.6).

```bash
uv sync
cp .env.example .env
```

Put your Hugging Face token in `.env` as `HF_TOKEN=...`. Fetch needs it.

After that you get these commands: `fetch`, `extract`, `clean`, `train_tokenizer`, `tokenize`, `train`. Run them with `uv run`, for example `uv run fetch pretrain`.

## Configs

Everything you would tweak is YAML in `configs/`. Edit the file, run the same command again. There are almost no CLI flags for training settings.

- `configs/model.yaml` — size of the model. Used for both pretrain and SFT.
- `configs/tokenizer.yaml` — vocab size and where to save the tokenizer.
- `configs/pretrain/` — which datasets to download, how many rows to keep, cleaning thresholds, tokenize split, batch size, lr, paths.
- `configs/sft/` — same idea, but no clean step. The train yaml also points at the tokenizer.

Train yamls also set `device`, `compile`, how often to validate/save, and folders under `data/` and `artifacts/`. Extract and clean have DuckDB memory/temp limits in their yaml.

## Pretrain

```bash
uv run fetch pretrain
uv run extract pretrain
uv run clean pretrain
uv run train_tokenizer
uv run tokenize pretrain
uv run train pretrain
```

To continue from a checkpoint:

```bash
uv run train pretrain --resume artifacts/checkpoints/pretrain/step_<N>.pt
```

Logs go to `artifacts/logs/pretrain`. Checkpoints every 10k steps to `artifacts/checkpoints/pretrain`. The tokenizer is trained on the cleaned pretrain data and saved to `artifacts/tokenizer`.

## SFT

You need a pretrain checkpoint and the tokenizer from the previous step.

```bash
uv run fetch sft
uv run extract sft
uv run tokenize sft
uv run train sft --init-ckpt artifacts/checkpoints/pretrain/step_<N>.pt
```

To continue SFT, use `--resume` and do not pass `--init-ckpt` at the same time:

```bash
uv run train sft --resume artifacts/checkpoints/sft/step_<N>.pt
```

Logs: `artifacts/logs/sft`. Checkpoints every 500 steps.

License: [GPL-3.0](LICENSE).
