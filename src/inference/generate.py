import torch


def apply_penalty(logits, tokens, penalty):
    if penalty == 1.0:
        return logits

    tokens = torch.unique(tokens)
    values = logits[tokens]
    logits = logits.clone()
    logits[tokens] = torch.where(values > 0, values / penalty, values * penalty)
    return logits


def sample(logits, temp):
    if temp <= 0:
        return logits.argmax().item()

    probs = torch.softmax(logits / temp, dim=-1)
    return torch.multinomial(probs, 1).item()


def generate(model, idx, max_tokens, context, temp, penalty, stop_tokens):
    generated = []

    for _ in range(max_tokens):
        idx = idx[:, -context:]

        with torch.inference_mode():
            logits = model(idx)[:, -1, :].float()[0]

        logits = apply_penalty(logits, idx[0], penalty)
        token = sample(logits, temp)

        if token in stop_tokens:
            break

        generated.append(token)
        idx = torch.cat([idx, torch.tensor([[token]], dtype=torch.long, device=idx.device)], dim=1)

    return generated
