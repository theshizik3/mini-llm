import math
import torch
import torch.nn.functional as F
import random
import numpy as np

from torch.optim.lr_scheduler import LambdaLR
from pathlib import Path
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from torch.utils.tensorboard import SummaryWriter
from itertools import islice

from src.tokenizer import IM_END_TOKEN
from src.model import build_model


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

def step(model, device, it, optimizer):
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

def run_sft(model_cfg, train_cfg):
    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    torch.cuda.manual_seed_all(train_cfg.seed)
    
    ckpts_path = Path(train_cfg.checkpoints_dir)
    ckpts_path.mkdir(parents=True, exist_ok=True)
    
    logs_dir = Path(train_cfg.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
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
    
    tokenizer = AutoTokenizer.from_pretrained(train_cfg.tokenizer)
    
    pad_id = tokenizer.pad_token_id
    eot_id = tokenizer.convert_tokens_to_ids(IM_END_TOKEN)

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr)
    
    w = train_cfg.warmup_steps
    t = train_cfg.sched_steps
    
    sched = LambdaLR(optimizer, lambda step: (
        step / w if step < w
        else train_cfg.min_lr_rate + 0.5 * (1 - train_cfg.min_lr_rate) * (1 + math.cos(math.pi * min((step - w) / (t - w), 1)))
    ))
    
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

    val_data = [(x.to(train_cfg.device), y.to(train_cfg.device)) for x, y in islice(loader, train_cfg.val_batches)]

    step = 0

    while True:
        sched.step()

        try:
            train_loss = step(model, train_cfg.device, loader, optimizer)
        except StopIteration:
            torch.save(model.state_dict(), ckpts_path / f"step_{step}.pt")
            print(f"completed at step: {step}")
            break
        
        step += 1
        
        writer.add_scalar("Loss/train", train_loss, step)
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
    