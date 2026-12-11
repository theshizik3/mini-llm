import torch
from transformers import AutoTokenizer

from src.inference.common import load_model
from src.inference.generate import generate


def run_generate_sft(ckpt, tokenizer_path, prompt, system, device, max_tokens, temp, penalty):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model, model_cfg = load_model(ckpt, device)

    messages = [{"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})

    enc = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        add_generation_prompt=True
    )
    idx = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)

    generated = generate(
        model,
        idx,
        max_tokens,
        model_cfg.context,
        temp,
        penalty,
        {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id}
    )

    print(tokenizer.decode(generated, skip_special_tokens=True))
