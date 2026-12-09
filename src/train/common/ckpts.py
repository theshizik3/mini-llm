import torch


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
