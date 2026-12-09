import torch
import torch.nn.functional as F


def validate(model, batches, device):
    model.eval()
    loss = 0.0
    n_batches = len(batches)
    with torch.inference_mode():
        for x, y in batches:
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = model(x)
            batch_loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
            batch_loss = batch_loss / n_batches
            loss += batch_loss.item()
    return loss
