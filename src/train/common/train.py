import torch
import torch.nn.functional as F


def train_step(model, device, it, optimizer):
    optimizer.zero_grad(set_to_none=True)

    x, y = next(it)
    
    x = x.to(device)
    y = y.to(device)
    
    with torch.autocast(device, dtype=torch.bfloat16):
        logits = model(x)
    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
    loss.backward()
    
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    return loss.item(), grad_norm
