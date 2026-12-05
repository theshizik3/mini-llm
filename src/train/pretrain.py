import torch
import torch.nn.functional as F
import webdataset as wds
import math
import random
import numpy as np

from pathlib import Path
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter
from itertools import islice

from src.model import build_model


def make_collate_fn(batch_size, seq_len):
    def collate(source):
        buf = []
        batch_len = batch_size * seq_len
        for sample in source:
            buf.extend(sample["ids.npy"].tolist())
            while len(buf) > batch_len:
                x = torch.tensor(buf[:batch_len], dtype=torch.long).reshape(batch_size, seq_len)
                y = torch.tensor(buf[1:batch_len + 1], dtype=torch.long).reshape(batch_size, seq_len)
                del buf[:batch_len]
                yield x, y
    return collate

def step(model, device, it, optimizer):
    optimizer.zero_grad(set_to_none=True)

    x, y = next(it)

    x = x.to(device)
    y = y.to(device)

    with torch.autocast(device, dtype=torch.bfloat16):
        logits = model(x)
        
    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    return loss.item()

def run_pretrain(model_cfg, train_cfg):
    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    torch.cuda.manual_seed_all(train_cfg.seed)
    
    ckpts_path = Path(train_cfg.checkpoints_dir)
    ckpts_path.mkdir(parents=True, exist_ok=True)
    
    logs_dir = Path(train_cfg.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_dir = Path(train_cfg.dataset_dir)

    model = build_model(
        vocab=model_cfg.vocab_size,
        hidden_layer=model_cfg.hidden_layer,
        intermediate_size=model_cfg.intermediate_size,
        context=model_cfg.context,
        heads=model_cfg.heads,
        kv_heads=model_cfg.kv_heads,
        n_layers=model_cfg.layers,
        device=train_cfg.device,
        compile_=train_cfg.compile,
        init_ckpt=train_cfg.init_ckpt
    )
    
    writer = SummaryWriter(log_dir=str(logs_dir))
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr)
    w = train_cfg.warmup_steps
    t = train_cfg.sched_steps
    sched = LambdaLR(optimizer, lambda step: (
        step / w if step < w
        else train_cfg.min_lr_rate + 0.5 * (1 - train_cfg.min_lr_rate) * (1 + math.cos(math.pi * min((step - w) / (t - w), 1)))
    ))

    urls = sorted(map(str, dataset_dir.rglob("*.tar")))
    dataset = iter(
        wds.WebDataset(
            urls=urls, 
            shardshuffle=len(urls),
            seed=train_cfg.seed
        )
        .shuffle(400_000, seed=train_cfg.seed)
        .decode()
        .compose(
            make_collate_fn(
                train_cfg.batch_size, 
                model_cfg.context
            )
        )
    )

    val_data = [(x.to(train_cfg.device), y.to(train_cfg.device)) for x, y in islice(dataset, train_cfg.val_batches)]

    step = 0

    while True:
        sched.step()

        try:
            train_loss = step(
                model=model,
                device=train_cfg.device,
                it=dataset,
                optimizer=optimizer
            )
        except StopIteration:
            torch.save(model.state_dict(), ckpts_path / f"step_{step}.pt")
            print(f"completed at step: {step}")
            break

        step += 1

        writer.add_scalar("Loss/train", train_loss, step)
        writer.add_scalar("PPL/train", math.exp(train_loss), step)
        writer.add_scalar("Metrics/lr", sched.get_last_lr()[0], step)
        
        if step % train_cfg.val_every == 0:
            model.eval()
            val_loss = 0.0
            with torch.inference_mode():
                for x, y in val_data:
                    with torch.autocast(train_cfg.device, dtype=torch.bfloat16):
                        logits = model(x)
                    val_batch_loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                    val_batch_loss = val_batch_loss / train_cfg.val_batches
                    val_loss += val_batch_loss.item()
            writer.add_scalar("Loss/val", val_loss, step)
            model.train()

        if step % train_cfg.save_every == 0:
            torch.save(model.state_dict(), ckpts_path / f"step_{step}.pt")
            print(f"saved checkpoint: step_{step}.pt")

    writer.close()
