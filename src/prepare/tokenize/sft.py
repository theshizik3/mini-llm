from datasets import Dataset, Features, Sequence, Value
from transformers import AutoTokenizer
from pathlib import Path

import pyarrow.compute as pc
import duckdb
import json


FEATURES = Features({
    "input_ids":      Sequence(Value("int32")),
    "assistant_mask": Sequence(Value("bool")),
    "source": Value("string"),
})

def save_stats(path, ds):
    stats = {"tokens": 0, "samples": 0, "supervised": 0}
    for batch in ds.with_format("arrow").iter(batch_size=4096):
        stats["samples"] += batch.num_rows
        stats["tokens"] += pc.sum(pc.list_value_length(batch["input_ids"])).as_py()
        stats["supervised"] += pc.sum(pc.list_flatten(batch["assistant_mask"])).as_py() or 0
    
    with open(Path(path) / "stats.json", 'w') as f:
        json.dump(stats, f)

def iter_samples(input_dir, tokenizer):
    rel = duckdb.sql("SELECT text, src FROM read_parquet(?)", params=[input_dir+"/**/*.parquet"])
    
    eos = tokenizer.eos_token_id
    bos = tokenizer.bos_token_id
    
    for batch in rel.fetch_record_batch(10_000):
        for conv, src in zip(batch.column("text").to_pylist(), batch.column("src").to_pylist()):
            messages = [{"role": m["role"], "content": m["content"]} for m in conv]
            enc = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                add_generation_prompt=False,
            )
            if not any(enc["assistant_masks"]):
                continue
            enc["input_ids"] = [bos] + enc["input_ids"] + [eos]
            enc["assistant_masks"] = [True] + enc["assistant_masks"] + [True]
            yield {
                "input_ids": enc["input_ids"],
                "assistant_mask": enc["assistant_masks"],
                "source": src
            }

def run_tokenize_sft(cfg):    
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)
    ds = Dataset.from_generator(
        generator=iter_samples, 
        features=FEATURES, 
        gen_kwargs={
            "input_dir": cfg.input_dir, 
            "tokenizer": tokenizer
        }
    )
    
    split_ds = ds.train_test_split(test_size=cfg.val_ratio, seed=cfg.seed)
    
    split_ds["train"].save_to_disk(cfg.train_output_dir, max_shard_size=cfg.shard_size)
    split_ds["test"].save_to_disk(cfg.val_output_dir, max_shard_size=cfg.shard_size)
    
    save_stats(cfg.train_output_dir, split_ds["train"])
    save_stats(cfg.val_output_dir, split_ds["test"])
