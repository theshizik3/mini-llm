import torch
import json
import math

from torch.optim.lr_scheduler import LambdaLR
from pathlib import Path
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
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


def make_collate_fn(pad_id, seq_len):
    def collate(batch):
        seqs, labs = [], []
        for ex in batch:
            ids = ex["input_ids"]
            m = ex["assistant_mask"]
            if len(ids) > seq_len + 1:
                ids = ids[-seq_len - 1:]
                m = m[-seq_len - 1:]
            lab = [t if keep else -100 for t, keep in zip(ids, m)]

            seqs.append(ids)
            labs.append(lab)

        B = len(seqs)
        x = torch.full((B, seq_len + 1), pad_id, dtype=torch.long)
        y = torch.full((B, seq_len + 1), -100, dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            x[i, :len(s)] = torch.tensor(s)
            y[i, :len(s)] = torch.tensor(l)

        return x[:, :-1], y[:, 1:]

    return collate

def run_sft(model_cfg, train_cfg, resume_ckpt="", init_ckpt=""):
    if resume_ckpt and init_ckpt:
        raise ValueError("The --resume and --init-ckpt options are mutually exclusive.")
        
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
    steps = train_ds_stats["samples"] // train_cfg.batch_size
    sched = LambdaLR(optimizer, make_lambdalr_fn(train_cfg.min_lr_rate, steps//100, steps))

    if resume_ckpt:
        ckpt = load_ckpt(resume_ckpt, train_cfg.device, model, optimizer, sched)
        assert ckpt["seed"] == train_cfg.seed
        step = ckpt["step"]
    else:
        assert init_ckpt, "sft requires --init-ckpt"
        load_ckpt(init_ckpt, train_cfg.device, model)
        step = 0
    
    if train_cfg.compile:
        model = torch.compile(model)
        
    writer = SummaryWriter(log_dir=str(logs_dir))
    
    tokenizer = AutoTokenizer.from_pretrained(train_cfg.tokenizer)
    
    pad_id = tokenizer.pad_token_id
    
    train_ds = load_from_disk(train_data_dir)
    train_loader = iter(
        DataLoader(
            dataset=train_ds, 
            batch_size=train_cfg.batch_size, 
            shuffle=True,
            num_workers=4, 
            collate_fn=make_collate_fn(
                pad_id=pad_id,
                seq_len=model_cfg.context
            ),
            generator=torch.Generator().manual_seed(train_cfg.seed)
        )
    )

    val_ds = load_from_disk(val_data_dir)
    val_samples = [
        (x.to(train_cfg.device), 
         y.to(train_cfg.device))
        for x, y in (
            DataLoader(
                dataset=val_ds,
                batch_size=train_cfg.batch_size,
                shuffle=False,
                collate_fn=make_collate_fn(
                    pad_id=pad_id,
                    seq_len=model_cfg.context
                ),
            )
        )
    ]
    
    for _ in range(step): next(train_loader)

    model.train()
    for _ in range(step, steps):
        sched.step()

        train_loss, grad_norm = train_step(model, train_cfg.device, train_loader, optimizer)
        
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
    