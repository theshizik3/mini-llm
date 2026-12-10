import torch
import webdataset as wds
import math
import json

from pathlib import Path
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter

from src.model import LLM
from src.train.common import (
    make_lambdalr_fn, 
    train_step, 
    set_seed, 
    validate,
    save_ckpt,
    load_ckpt
)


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

def run_pretrain(model_cfg, train_cfg, resume_ckpt=""):    
    set_seed(train_cfg.seed)
    
    ckpts_path = Path(train_cfg.checkpoints_dir)
    ckpts_path.mkdir(parents=True, exist_ok=True)
    
    logs_dir = Path(train_cfg.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    train_data_dir = Path(train_cfg.train_data_dir)
    val_data_dir = Path(train_cfg.val_data_dir)

    model = LLM(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.hidden_layer,
        intermediate_size=model_cfg.intermediate_size,
        seq_len=model_cfg.context,
        n_heads=model_cfg.heads,
        n_kv_heads=model_cfg.kv_heads,
        n_layers=model_cfg.layers,
        rope_base=model_cfg.rope_base
    )
    model.to(train_cfg.device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr)

    with open(train_data_dir / "stats.json" , 'r') as f:
        train_ds_stats = json.load(f)
    steps = (train_ds_stats["tokens"] - 1) // (train_cfg.batch_size * model_cfg.context)
    sched = LambdaLR(optimizer, make_lambdalr_fn(train_cfg.min_lr_rate, steps//100, steps))

    if resume_ckpt:
        ckpt = load_ckpt(resume_ckpt, train_cfg.device, model, optimizer, sched)
        step = ckpt["step"]
        assert ckpt["seed"] == train_cfg.seed
    else:
        step = 0
    
    if train_cfg.compile:
        model = torch.compile(model)
    
    writer = SummaryWriter(log_dir=str(logs_dir))

    train_urls = sorted(map(str, train_data_dir.rglob("*.tar")))
    dataset = iter(
        wds.WebDataset(
            urls=train_urls, 
            shardshuffle=len(train_urls),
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

    val_urls = sorted(map(str, val_data_dir.rglob("*.tar")))
    val_samples = [
        (x.to(train_cfg.device), 
         y.to(train_cfg.device))
        for x, y in (
            wds.WebDataset(
                urls=val_urls, 
                shardshuffle=False
            )
            .decode()
            .compose(
                make_collate_fn(
                    train_cfg.batch_size,
                    model_cfg.context
                )
            )
        )
    ]

    for _ in range(step): next(dataset)
    
    model.train()
    for _ in range(step, steps):
        sched.step()

        train_loss, grad_norm = train_step(model, train_cfg.device, dataset, optimizer)

        step += 1

        writer.add_scalar("Loss/train", train_loss, step)
        writer.add_scalar("PPL/train", math.exp(train_loss), step)
        writer.add_scalar("Metrics/lr", sched.get_last_lr()[0], step)
        writer.add_scalar("Metrics/grad_norm", grad_norm, step)
        
        if step % train_cfg.val_every == 0:
            val_loss = validate(model, val_samples, train_cfg.device)
            model.train()
            writer.add_scalar("Loss/val", val_loss, step)
            writer.add_scalar("PPL/val", math.exp(val_loss), step)

        if step % train_cfg.save_every == 0:
            save_ckpt(ckpts_path / f"step_{step}.pt", model, optimizer, sched, step, train_cfg.seed)
            print(f"saved checkpoint: step_{step}.pt")
            
    save_ckpt(ckpts_path / f"step_{step}.pt", model, optimizer, sched, step, train_cfg.seed)
    print(f"completed at step: {step}")

    writer.close()
