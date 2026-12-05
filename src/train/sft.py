import torch
import json

from torch.optim.lr_scheduler import LambdaLR
from pathlib import Path
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from torch.utils.tensorboard import SummaryWriter
from itertools import islice

from src.model import LLM
from src.tokenizer import IM_END_TOKEN
from src.train.common import (
    make_lambdalr_fn, 
    train_step, 
    set_seed, 
    validate,
    save_ckpt,
    load_ckpt
)


def make_collate_fn(pad_id, eot_id, seq_len):
    def collate(batch):
        seqs, labs = [], []
        for ex in batch:
            ids = ex["input_ids"]
            m = ex["assistant_mask"]
            if len(ids) > seq_len + 1:
                ids = ids[-seq_len:] + [eot_id]
                m = m[-seq_len:] + [True]
            lab = [t if keep else -100 for t, keep in zip(ids, m)]

            seqs.append(ids)
            labs.append(lab)

        L = max(len(s) for s in seqs)
        B = len(seqs)
        x = torch.full((B, L), pad_id, dtype=torch.long)
        y = torch.full((B, L), -100, dtype=torch.long)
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
    
    dataset_dir = Path(train_cfg.dataset_dir)
    
    model = LLM(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.hidden_layer,
        intermediate_size=model_cfg.intermediate_size,
        seq_len=model_cfg.context,
        n_heads=model_cfg.heads,
        n_kv_heads=model_cfg.kv_heads,
        n_layers=model_cfg.layers
    )
    model.to(train_cfg.device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr)

    with open(dataset_dir / "stats.json" , 'r') as f:
        ds_stats = json.load(f)
    steps = ds_stats["samples"] // train_cfg.batch_size - train_cfg.val_batches 
    sched = LambdaLR(optimizer, make_lambdalr_fn(train_cfg.min_lr_rate, steps//100, steps))

    if resume_ckpt:
        ckpt = load_ckpt(resume_ckpt, train_cfg.device, model, optimizer, sched)
        step = ckpt["step"]
        assert ckpt["seed"] == train_cfg.seed
    else:
        if init_ckpt:
            load_ckpt(init_ckpt, train_cfg.device, model)
        step = 0
    
    if train_cfg.compile:
        model = torch.compile(model)
        
    writer = SummaryWriter(log_dir=str(logs_dir))
    
    tokenizer = AutoTokenizer.from_pretrained(train_cfg.tokenizer)
    
    pad_id = tokenizer.pad_token_id
    eot_id = tokenizer.convert_tokens_to_ids(IM_END_TOKEN)
    
    ds = load_from_disk(train_cfg.dataset_dir)
    loader = iter(
        DataLoader(
            dataset=ds, 
            batch_size=train_cfg.batch_size, 
            shuffle=True,
            num_workers=4, 
            collate_fn=make_collate_fn(
                pad_id=pad_id, 
                eot_id=eot_id, 
                seq_len=model_cfg.context
            ),
            generator=torch.Generator().manual_seed(train_cfg.seed)
        )
    )

    val_samples = [(x.to(train_cfg.device), y.to(train_cfg.device)) 
                   for x, y in islice(loader, train_cfg.val_batches)]
    
    for _ in range(step): next(loader)

    model.train()
    for _ in range(step, steps):
        sched.step()

        train_loss = train_step(model, train_cfg.device, loader, optimizer)
        
        step += 1
        
        writer.add_scalar("Loss/train", train_loss, step)
        writer.add_scalar("Metrics/lr", sched.get_last_lr()[0], step)
        
        if step % train_cfg.val_every == 0:
            val_loss = validate(model, val_samples, train_cfg.device)
            model.train()
            writer.add_scalar("Loss/val", val_loss, step)

        if step % train_cfg.save_every == 0:
            save_ckpt(ckpts_path / f"step_{step}.pt", model, optimizer, sched, step, train_cfg.seed)
            print(f"saved checkpoint: step_{step}.pt")
    
    save_ckpt(ckpts_path / f"step_{step}.pt", model, optimizer, sched, step, train_cfg.seed)
    print(f"completed at step: {step}")
    
    writer.close()
    