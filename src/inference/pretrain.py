import torch
from transformers import AutoTokenizer

from src.inference.common import load_model
from src.inference.generate import generate


def run_generate_pretrain(ckpt, tokenizer_path, prompt, device, max_tokens, temp, penalty):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model, model_cfg = load_model(ckpt, device)

    ids = [tokenizer.bos_token_id] + tokenizer(prompt, add_special_tokens=False)["input_ids"]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    generated = generate(
        model,
        idx,
        max_tokens,
        model_cfg.context,
        temp,
        penalty,
        {tokenizer.eos_token_id}
    )

    print(prompt + tokenizer.decode(generated))
