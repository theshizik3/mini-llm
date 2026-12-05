import numpy as np
import torch
import random
import torch.nn.functional as F
import math


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
def train_step(model, device, it, optimizer):
    optimizer.zero_grad(set_to_none=True)

    x, y = next(it)
    
    x = x.to(device)
    y = y.to(device)
    
    with torch.autocast(device, dtype=torch.bfloat16):
        logits = model(x)
    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
    loss.backward()
    
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    return loss.item()

def make_lambdalr_fn(min_rate, warmup, training):
    def lambdalr(step):
        if step < warmup:
            return step / warmup
        else:
            cos = math.cos(math.pi * min((step - warmup) / (training - warmup), 1))
            return min_rate + 0.5 * (1 - min_rate) * (1 + cos)
    return lambdalr
    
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
    
def save_ckpt(path, model, optimizer, sched, step, seed):
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "sched": sched.state_dict(),
        "step": step,
        "seed": seed
    }
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)

def load_ckpt(path, device, model=None, optimizer=None, sched=None):
    ckpt = torch.load(path, map_location=device)
    if model:
        model.load_state_dict(ckpt["model"])
    if optimizer:
        optimizer.load_state_dict(ckpt["optimizer"])
    if sched:
        sched.load_state_dict(ckpt["sched"])
    return ckpt
    